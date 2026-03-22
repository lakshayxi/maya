import math
import torch
import pytest

from src.training.metrics import compute_accuracy, compute_topk_accuracy, compute_perplexity


def test_top1_accuracy_perfect():
    logits = torch.eye(5)           # 5 tokens, each row has 1.0 at correct position
    targets = torch.arange(5)
    acc = compute_accuracy(logits, targets, pad_idx=0)
    # position 0 is PAD — excluded; 4 correct out of 4 non-PAD
    assert abs(acc - 1.0) < 1e-6


def test_top1_accuracy_excludes_pad():
    V = 4
    logits = torch.zeros(6, V)
    targets = torch.tensor([0, 1, 2, 3, 1, 0])  # positions 0 and 5 are PAD
    # Make model always predict token 1
    logits[:, 1] = 10.0

    acc = compute_accuracy(logits, targets, pad_idx=0)
    # non-PAD positions: indices 1,2,3,4 → targets 1,2,3,1
    # predicted 1: positions 1 and 4 are correct → 2/4 = 0.5
    assert abs(acc - 0.5) < 1e-6


def test_topk_accuracy_excludes_pad():
    V = 10
    logits = torch.zeros(4, V)
    targets = torch.tensor([0, 2, 3, 4])   # position 0 is PAD
    # Make top-3 = [1, 2, 3]
    logits[:, 1] = 3.0
    logits[:, 2] = 2.0
    logits[:, 3] = 1.0

    acc3 = compute_topk_accuracy(logits, targets, k=3, pad_idx=0)
    # non-PAD positions: 1,2,3 → targets 2,3,4
    # top-3 predictions: [1,2,3] → targets 2 and 3 are in top-3, 4 is not → 2/3
    assert abs(acc3 - 2 / 3) < 1e-6


def test_all_pad_returns_zero():
    logits = torch.zeros(3, 5)
    targets = torch.zeros(3, dtype=torch.long)
    acc = compute_accuracy(logits, targets, pad_idx=0)
    assert acc == 0.0


def test_perplexity_finite():
    ppl = compute_perplexity(3.0)
    assert math.isfinite(ppl)
    assert ppl > 1.0


def test_perplexity_overflow_guard():
    # loss=200 would overflow exp() — should be clamped
    ppl = compute_perplexity(200.0)
    assert math.isfinite(ppl)
    assert ppl == math.exp(100)


def test_perplexity_zero_loss():
    ppl = compute_perplexity(0.0)
    assert abs(ppl - 1.0) < 1e-6
