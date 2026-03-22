import math
import torch
import pytest

from src.data.vocabulary import Vocabulary
from src.data.dataset import HindiTextDataset, make_collate_fn
from src.models.bigram import BigramModel
from src.models.rnn_models import VanillaRNN, LSTMModel, BiLSTMModel
from torch.utils.data import DataLoader


SENTENCES = [
    "मैं घर जा रहा हूँ आज",
    "वह स्कूल में पढ़ता है रोज",
    "हम सब मिलकर काम करते हैं",
    "आज मौसम बहुत अच्छा है",
]


@pytest.fixture
def vocab():
    v = Vocabulary()
    v.build(SENTENCES, min_freq=1)
    return v


@pytest.fixture
def tiny_dataset(vocab):
    return HindiTextDataset(SENTENCES, vocab, mode="sliding_window", window_size=3)


@pytest.fixture
def tiny_loader(vocab, tiny_dataset):
    return DataLoader(
        tiny_dataset, batch_size=4,
        collate_fn=make_collate_fn(Vocabulary.PAD_IDX),
        shuffle=False,
    )


# ── Neural model tests ──────────────────────────────────────────────────────

MODEL_CLASSES = [
    ("vanilla_rnn", VanillaRNN,  {"embed_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0}),
    ("lstm_1l",     LSTMModel,   {"embed_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0}),
    ("lstm_2l",     LSTMModel,   {"embed_dim": 8, "hidden_dim": 16, "num_layers": 2, "dropout": 0.1}),
    ("bilstm",      BiLSTMModel, {"embed_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0}),
]


@pytest.mark.parametrize("name,cls,kwargs", MODEL_CLASSES, ids=[m[0] for m in MODEL_CLASSES])
def test_output_shape(name, cls, kwargs, vocab, tiny_loader):
    model = cls(vocab_size=vocab.size, **kwargs)
    model.eval()
    device = torch.device("cpu")

    for inputs, targets, lengths, _ in tiny_loader:
        B, T = inputs.shape
        hidden = model.init_hidden(B, device)
        with torch.no_grad():
            logits, new_hidden = model(inputs, lengths, hidden)
        assert logits.shape == (B, T, vocab.size), \
            f"{name}: expected ({B}, {T}, {vocab.size}), got {logits.shape}"
        break


@pytest.mark.parametrize("name,cls,kwargs", MODEL_CLASSES, ids=[m[0] for m in MODEL_CLASSES])
def test_no_nan(name, cls, kwargs, vocab, tiny_loader):
    model = cls(vocab_size=vocab.size, **kwargs)
    model.eval()
    device = torch.device("cpu")

    for inputs, targets, lengths, _ in tiny_loader:
        hidden = model.init_hidden(inputs.size(0), device)
        with torch.no_grad():
            logits, _ = model(inputs, lengths, hidden)
        assert not torch.isnan(logits).any(), f"{name}: NaN in logits"
        assert not torch.isinf(logits).any(), f"{name}: Inf in logits"
        break


@pytest.mark.parametrize("name,cls,kwargs", MODEL_CLASSES, ids=[m[0] for m in MODEL_CLASSES])
def test_init_hidden_shape(name, cls, kwargs, vocab):
    model = cls(vocab_size=vocab.size, **kwargs)
    B = 4
    device = torch.device("cpu")
    hidden = model.init_hidden(B, device)

    if name == "vanilla_rnn":
        assert isinstance(hidden, torch.Tensor)
        assert hidden.shape == (kwargs["num_layers"], B, kwargs["hidden_dim"])
    elif "bilstm" in name:
        h, c = hidden
        assert h.shape == (kwargs["num_layers"] * 2, B, kwargs["hidden_dim"])
        assert c.shape == (kwargs["num_layers"] * 2, B, kwargs["hidden_dim"])
    else:  # lstm
        h, c = hidden
        assert h.shape == (kwargs["num_layers"], B, kwargs["hidden_dim"])
        assert c.shape == (kwargs["num_layers"], B, kwargs["hidden_dim"])


# ── Bigram model tests ──────────────────────────────────────────────────────

def test_bigram_log_probs_sum_to_one(vocab, tiny_dataset):
    model = BigramModel(vocab_size=vocab.size, smoothing=True)
    model.fit(tiny_dataset)

    for ctx_id, log_probs in model.log_probs.items():
        total = log_probs.exp().sum().item()
        assert abs(total - 1.0) < 1e-4, f"context {ctx_id}: probs sum to {total}"


def test_bigram_uniform_fallback(vocab):
    model = BigramModel(vocab_size=vocab.size, smoothing=True)
    # Don't fit — unseen context should return uniform
    log_p = model.predict_logits([999])
    total = log_p.exp().sum().item()
    assert abs(total - 1.0) < 1e-4


def test_bigram_evaluate_keys(vocab, tiny_dataset, tiny_loader):
    model = BigramModel(vocab_size=vocab.size, smoothing=True)
    model.fit(tiny_dataset)
    metrics = model.evaluate(tiny_loader, pad_idx=Vocabulary.PAD_IDX)

    for key in ["accuracy", "top3_accuracy", "top5_accuracy", "perplexity"]:
        assert key in metrics, f"Missing key: {key}"
        assert math.isfinite(metrics[key]), f"{key} is not finite: {metrics[key]}"


def test_bigram_save_load(vocab, tiny_dataset, tmp_path):
    model = BigramModel(vocab_size=vocab.size, smoothing=True)
    model.fit(tiny_dataset)

    path = str(tmp_path / "bigram.pt")
    model.save(path)

    model2 = BigramModel(vocab_size=vocab.size)
    model2.load(path)

    # Same predictions for a seen context
    ctx = [Vocabulary.BOS_IDX]
    p1 = model.predict_logits(ctx)
    p2 = model2.predict_logits(ctx)
    assert torch.allclose(p1, p2)
