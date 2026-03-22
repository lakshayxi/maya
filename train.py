"""
Train a single model for a single seed.
Usage: python train.py --config configs/lstm.yaml --seed 42
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.vocabulary import Vocabulary
from src.data.dataset import HindiTextDataset, make_collate_fn
from src.models import build_model
from src.models.bigram import BigramModel
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.device import get_device, make_contiguous


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_sentences(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.seed = args.seed

    set_seed(cfg.seed)
    device = get_device(force_cpu=cfg.training.force_cpu)
    print(f"Device: {device}")

    # Experiment name includes seed
    exp_name = f"{cfg.experiment_name}_seed{cfg.seed}"

    # Load or build vocabulary
    vocab = Vocabulary()
    if os.path.exists(cfg.data.vocab_path):
        print(f"Loading vocab from {cfg.data.vocab_path}")
        vocab.load(cfg.data.vocab_path)
    else:
        print(f"Building vocab from {cfg.data.train_path}")
        train_sents = load_sentences(cfg.data.train_path)
        vocab.build(train_sents, min_freq=cfg.data.min_freq)
        vocab.save(cfg.data.vocab_path)
        print(f"Vocab size: {vocab.size}")

    # Load sentences
    train_sents = load_sentences(cfg.data.train_path)
    val_sents = load_sentences(cfg.data.val_path)

    # Build datasets
    train_dataset = HindiTextDataset(
        train_sents, vocab,
        mode=cfg.data.dataset_mode,
        window_size=cfg.data.window_size,
    )
    val_dataset = HindiTextDataset(
        val_sents, vocab,
        mode=cfg.data.dataset_mode,
        window_size=cfg.data.window_size,
    )

    collate = make_collate_fn(pad_idx=Vocabulary.PAD_IDX)
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.training.batch_size,
        shuffle=True, collate_fn=collate, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.training.batch_size,
        shuffle=False, collate_fn=collate, num_workers=0,
    )

    # Build model
    model = build_model(cfg, vocab_size=vocab.size)
    print(f"Model: {cfg.model.type} | vocab_size={vocab.size}")

    # ── Bigram branch ──────────────────────────────────────────────────────────
    if isinstance(model, BigramModel):
        ckpt_path = os.path.join(cfg.checkpointing.save_dir, f"{cfg.experiment_name}.pt")
        os.makedirs(cfg.checkpointing.save_dir, exist_ok=True)

        if os.path.exists(ckpt_path):
            print(f"Bigram checkpoint found at {ckpt_path}, loading.")
            model.load(ckpt_path)
        else:
            print("Fitting bigram model …")
            model.fit(train_dataset)
            model.save(ckpt_path)
            print(f"Saved → {ckpt_path}")

        # Symlink/copy for each seed
        seed_path = os.path.join(cfg.checkpointing.save_dir, f"{cfg.experiment_name}_seed{cfg.seed}.pt")
        if not os.path.exists(seed_path):
            import shutil
            shutil.copy2(ckpt_path, seed_path)

        print("Evaluating bigram on val …")
        metrics = model.evaluate(val_loader, pad_idx=Vocabulary.PAD_IDX)
        print(f"Val metrics: {metrics}")

        results_dir = cfg.logging.results_dir
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, f"{exp_name}_val_metrics.json"), "w") as f:
            json.dump({"val": metrics}, f, indent=2)
        return

    # ── Neural branch ──────────────────────────────────────────────────────────
    model = model.to(device)
    make_contiguous(model)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    if cfg.training.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            momentum=0.9,
        )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        pad_idx=Vocabulary.PAD_IDX,
        unk_idx=Vocabulary.UNK_IDX,
        clip_grad_norm=cfg.training.clip_grad_norm,
        label_smoothing=cfg.training.label_smoothing,
        scheduler_cfg=cfg.training.scheduler,
        epochs=cfg.training.epochs,
    )

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.training.epochs,
        save_dir=cfg.checkpointing.save_dir,
        experiment_name=exp_name,
        log_every=cfg.logging.log_every_n_epochs,
        early_stopping_patience=cfg.training.early_stopping_patience,
    )

    history["n_params"] = n_params
    history["model_type"] = cfg.model.type
    history["seed"] = cfg.seed

    results_dir = cfg.logging.results_dir
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{exp_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val checkpoint: checkpoints/{exp_name}_best.pt")


if __name__ == "__main__":
    main()
