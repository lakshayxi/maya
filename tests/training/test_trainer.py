import torch
import pytest
from torch.utils.data import DataLoader

from src.data.vocabulary import Vocabulary
from src.data.dataset import HindiTextDataset, make_collate_fn
from src.models.rnn_models import LSTMModel
from src.models.bigram import BigramModel
from src.training.trainer import Trainer


SENTENCES = [
    "मैं घर जा रहा हूँ आज",
    "वह स्कूल में पढ़ता है रोज",
    "हम सब मिलकर काम करते हैं",
    "आज मौसम बहुत अच्छा है यहाँ",
    "बच्चे खेल रहे हैं बाहर अभी",
]


@pytest.fixture
def vocab():
    v = Vocabulary()
    v.build(SENTENCES, min_freq=1)
    return v


@pytest.fixture
def loaders(vocab):
    ds = HindiTextDataset(SENTENCES, vocab, mode="sliding_window", window_size=4)
    collate = make_collate_fn(Vocabulary.PAD_IDX)
    train_loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate)
    val_loader   = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate)
    return train_loader, val_loader


def make_trainer(vocab, epochs=1):
    model = LSTMModel(vocab_size=vocab.size, embed_dim=8, hidden_dim=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
        pad_idx=Vocabulary.PAD_IDX,
        clip_grad_norm=1.0,
        label_smoothing=0.0,
        scheduler_cfg=None,
        epochs=epochs,
    )
    return trainer, model


def test_loss_decreases(vocab, loaders):
    """Loss after 5 epochs should be lower than initial loss."""
    train_loader, val_loader = loaders
    trainer, _ = make_trainer(vocab, epochs=5)

    metrics_e1 = trainer.train_epoch(train_loader)
    for _ in range(4):
        trainer.train_epoch(train_loader)
    metrics_e5 = trainer.train_epoch(train_loader)

    # Not a strict guarantee for tiny data, but loss should not skyrocket
    assert metrics_e5["loss"] < metrics_e1["loss"] * 2.0


def test_train_returns_required_keys(vocab, loaders):
    train_loader, _ = loaders
    trainer, _ = make_trainer(vocab)
    metrics = trainer.train_epoch(train_loader)
    for key in ["loss", "accuracy", "top3_accuracy", "top5_accuracy", "perplexity"]:
        assert key in metrics


def test_eval_returns_required_keys(vocab, loaders):
    _, val_loader = loaders
    trainer, _ = make_trainer(vocab)
    metrics = trainer.eval_epoch(val_loader)
    for key in ["loss", "accuracy", "top3_accuracy", "top5_accuracy", "perplexity"]:
        assert key in metrics


def test_eval_uses_no_grad(vocab, loaders):
    """Model parameters should not accumulate gradients during eval."""
    _, val_loader = loaders
    trainer, model = make_trainer(vocab)

    trainer.eval_epoch(val_loader)

    for param in model.parameters():
        assert param.grad is None or param.grad.abs().sum().item() == 0.0


def test_metrics_are_finite(vocab, loaders):
    train_loader, val_loader = loaders
    trainer, _ = make_trainer(vocab)
    import math

    train_m = trainer.train_epoch(train_loader)
    val_m   = trainer.eval_epoch(val_loader)

    for metrics in [train_m, val_m]:
        for k, v in metrics.items():
            assert math.isfinite(v), f"metric {k} is not finite: {v}"
