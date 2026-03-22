import math
import torch
from torch import Tensor


def compute_accuracy(logits: Tensor, targets: Tensor, pad_idx: int = 0) -> float:
    """Top-1 accuracy, excluding PAD positions."""
    preds = logits.argmax(dim=-1)
    mask = targets != pad_idx
    if mask.sum() == 0:
        return 0.0
    correct = (preds == targets) & mask
    return correct.sum().item() / mask.sum().item()


def compute_topk_accuracy(logits: Tensor, targets: Tensor, k: int, pad_idx: int = 0) -> float:
    """Top-k accuracy, excluding PAD positions."""
    mask = targets != pad_idx
    if mask.sum() == 0:
        return 0.0
    topk = torch.topk(logits, k=min(k, logits.size(-1)), dim=-1).indices  # (B*T, k)
    targets_expanded = targets.unsqueeze(-1).expand_as(topk)
    in_topk = (topk == targets_expanded).any(dim=-1)
    correct = in_topk & mask
    return correct.sum().item() / mask.sum().item()


def compute_perplexity(avg_loss: float) -> float:
    return math.exp(min(avg_loss, 100))
