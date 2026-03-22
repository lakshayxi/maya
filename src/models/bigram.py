import math
import torch
from torch.utils.data import DataLoader

from src.data.vocabulary import Vocabulary


class BigramModel:
    is_neural: bool = False

    def __init__(self, vocab_size: int, smoothing: bool = True) -> None:
        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.log_probs: dict[int, torch.Tensor] = {}
        self._uniform_logprob = torch.full(
            (vocab_size,), math.log(1.0 / vocab_size), dtype=torch.float32
        )

    def fit(self, dataset) -> None:
        """Build bigram counts from a HindiTextDataset."""
        pad_idx = Vocabulary.PAD_IDX
        counts: dict[int, dict[int, int]] = {}

        for inp, tgt in dataset:
            # inp and tgt are both 1-D tensors
            for ctx_id, next_id in zip(inp.tolist(), tgt.tolist()):
                if ctx_id == pad_idx or next_id == pad_idx:
                    continue
                if ctx_id not in counts:
                    counts[ctx_id] = {}
                counts[ctx_id][next_id] = counts[ctx_id].get(next_id, 0) + 1

        for ctx_id, next_counts in counts.items():
            row = torch.zeros(self.vocab_size, dtype=torch.float32)
            for next_id, cnt in next_counts.items():
                row[next_id] = float(cnt)

            if self.smoothing:
                row += 1.0  # Laplace add-1

            row_sum = row.sum()
            if row_sum > 0:
                self.log_probs[ctx_id] = torch.log(row / row_sum)
            else:
                self.log_probs[ctx_id] = self._uniform_logprob.clone()

    def predict_logits(self, context: list[int]) -> torch.Tensor:
        last_token = context[-1]
        return self.log_probs.get(last_token, self._uniform_logprob)

    def evaluate(self, dataloader: DataLoader, pad_idx: int, unk_idx: int = 1) -> dict[str, float]:
        total, correct1, correct3, correct5 = 0, 0, 0, 0
        total_nll = 0.0

        for inputs, targets, lengths, _ in dataloader:
            B, T = inputs.shape
            for b in range(B):
                seq_len = lengths[b].item()
                for t in range(seq_len):
                    ctx = inputs[b, : t + 1].tolist()
                    tgt_id = targets[b, t].item()
                    if tgt_id == pad_idx or tgt_id == unk_idx:
                        continue

                    log_p = self.predict_logits(ctx)
                    total_nll += -log_p[tgt_id].item()
                    total += 1

                    top5 = torch.topk(log_p, k=min(5, self.vocab_size)).indices.tolist()
                    if tgt_id == top5[0]:
                        correct1 += 1
                    if tgt_id in top5[:3]:
                        correct3 += 1
                    if tgt_id in top5:
                        correct5 += 1

        if total == 0:
            return {"accuracy": 0.0, "top3_accuracy": 0.0, "top5_accuracy": 0.0, "perplexity": float("inf")}

        avg_nll = total_nll / total
        return {
            "accuracy": correct1 / total,
            "top3_accuracy": correct3 / total,
            "top5_accuracy": correct5 / total,
            "perplexity": math.exp(min(avg_nll, 100)),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "vocab_size": self.vocab_size,
                "smoothing": self.smoothing,
                "log_probs": self.log_probs,
                "uniform_logprob": self._uniform_logprob,
            },
            path,
        )

    def load(self, path: str) -> None:
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab_size = data["vocab_size"]
        self.smoothing = data["smoothing"]
        self.log_probs = data["log_probs"]
        self._uniform_logprob = data["uniform_logprob"]
