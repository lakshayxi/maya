import time
from typing import Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

from src.training.metrics import compute_perplexity


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        pad_idx: int,
        clip_grad_norm: float,
        unk_idx: int = 1,
        label_smoothing: float = 0.0,
        scheduler_cfg: Optional[str] = None,
        epochs: int = 30,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.pad_idx = pad_idx
        self.unk_idx = unk_idx
        self.clip_grad_norm = clip_grad_norm

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            label_smoothing=label_smoothing,
        )

        if scheduler_cfg == "cosine":
            self.scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        elif scheduler_cfg == "step":
            self.scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
        else:
            self.scheduler = None

    def _detach_hidden(self, hidden):
        if hidden is None:
            return None
        if isinstance(hidden, torch.Tensor):
            return hidden.detach()
        return tuple(h.detach() for h in hidden)

    def _mask_unk_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Replace UNK targets with PAD so CrossEntropyLoss ignores them."""
        masked = targets.clone()
        masked[masked == self.unk_idx] = self.pad_idx
        return masked

    def _batch_metrics(self, logits_flat: torch.Tensor, targets_flat: torch.Tensor, running: dict) -> None:
        """Accumulate top-1/3/5 counts in-place, excluding PAD and UNK targets."""
        mask = (targets_flat != self.pad_idx) & (targets_flat != self.unk_idx)
        n = mask.sum().item()
        if n == 0:
            return

        preds = logits_flat.argmax(dim=-1)
        running["correct1"] += ((preds == targets_flat) & mask).sum().item()

        k = min(5, logits_flat.size(-1))
        top5 = torch.topk(logits_flat, k=k, dim=-1).indices   # (N, k)
        tgt_exp = targets_flat.unsqueeze(-1).expand_as(top5)
        in_topk = (top5 == tgt_exp)
        running["correct3"] += (in_topk[:, :3].any(dim=-1) & mask).sum().item()
        running["correct5"] += (in_topk.any(dim=-1) & mask).sum().item()
        running["total"] += n

    def _running_to_metrics(self, avg_loss: float, running: dict) -> dict[str, float]:
        total = max(running["total"], 1)
        return {
            "loss": avg_loss,
            "accuracy": running["correct1"] / total,
            "top3_accuracy": running["correct3"] / total,
            "top5_accuracy": running["correct5"] / total,
            "perplexity": compute_perplexity(avg_loss),
        }

    def train_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        running = {"correct1": 0, "correct3": 0, "correct5": 0, "total": 0}

        for inputs, targets, lengths, _ in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            batch_size = inputs.size(0)
            hidden = self.model.init_hidden(batch_size, self.device)
            hidden = self._detach_hidden(hidden)

            logits, _ = self.model(inputs, lengths, hidden)

            B, T, V = logits.shape
            logits_flat = logits.reshape(B * T, V)
            targets_flat = targets.reshape(B * T)
            targets_for_loss = self._mask_unk_targets(targets_flat)

            loss = self.criterion(logits_flat, targets_for_loss)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.optimizer.step()

            total_loss += loss.item()
            with torch.no_grad():
                self._batch_metrics(logits_flat.detach(), targets_flat.detach(), running)
            n_batches += 1

            if self.device.type == "mps":
                torch.mps.empty_cache()

        if self.scheduler is not None:
            self.scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)
        return self._running_to_metrics(avg_loss, running)

    @torch.no_grad()
    def eval_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        running = {"correct1": 0, "correct3": 0, "correct5": 0, "total": 0}

        for inputs, targets, lengths, _ in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            batch_size = inputs.size(0)
            hidden = self.model.init_hidden(batch_size, self.device)

            logits, _ = self.model(inputs, lengths, hidden)

            B, T, V = logits.shape
            logits_flat = logits.reshape(B * T, V)
            targets_flat = targets.reshape(B * T)
            targets_for_loss = self._mask_unk_targets(targets_flat)

            loss = self.criterion(logits_flat, targets_for_loss)
            total_loss += loss.item()
            self._batch_metrics(logits_flat, targets_flat, running)
            n_batches += 1

            if self.device.type == "mps":
                torch.mps.empty_cache()

        avg_loss = total_loss / max(n_batches, 1)
        return self._running_to_metrics(avg_loss, running)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        save_dir: str,
        experiment_name: str,
        log_every: int = 5,
        early_stopping_patience: int = 5,
    ) -> dict:
        import os
        import json

        os.makedirs(save_dir, exist_ok=True)
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        history = {"train": [], "val": []}
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.eval_epoch(val_loader)

            history["train"].append(train_metrics)
            history["val"].append(val_metrics)

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                epochs_without_improvement = 0
                ckpt_path = os.path.join(save_dir, f"{experiment_name}_best.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": best_val_loss,
                    },
                    ckpt_path,
                )
            else:
                epochs_without_improvement += 1

            if epoch % log_every == 0 or epoch == 1 or epoch == epochs:
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"train_loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.3f} | "
                    f"val_loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.3f} ppl={val_metrics['perplexity']:.1f}"
                )

            if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch} (no val improvement for {early_stopping_patience} epochs)")
                history["stopped_epoch"] = epoch
                break

        total_time = time.time() - start_time
        history["train_time_s"] = total_time
        return history
