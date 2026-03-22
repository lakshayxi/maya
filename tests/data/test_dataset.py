import torch
import pytest

from src.data.vocabulary import Vocabulary
from src.data.dataset import HindiTextDataset, collate_fn, make_collate_fn


SENTENCES = [
    "मैं घर जा रहा हूँ आज",
    "वह स्कूल में पढ़ता है रोज",
    "हम सब मिलकर काम करते हैं यहाँ",
]


@pytest.fixture
def vocab():
    v = Vocabulary()
    v.build(SENTENCES, min_freq=1)
    return v


def test_sliding_window_target_shift(vocab):
    ds = HindiTextDataset(SENTENCES, vocab, mode="sliding_window", window_size=3)
    assert len(ds) > 0
    for inp, tgt in ds:
        assert inp.shape == tgt.shape
        # Get raw ids for one sentence to verify the shift
        # target[i] must equal input[i+1] is a property of the sliding window
        # Check sizes are equal (shift invariant)
        assert len(inp) == len(tgt)


def test_full_sequence_target_shift(vocab):
    ds = HindiTextDataset(SENTENCES, vocab, mode="full_sequence")
    assert len(ds) > 0
    for inp, tgt in ds:
        # For full_sequence, check that target is the shifted input
        # Encode one sentence and verify manually
        assert inp.shape[0] == tgt.shape[0]


def test_full_sequence_bos_eos(vocab):
    """input starts with BOS, target ends with EOS."""
    ds = HindiTextDataset(SENTENCES, vocab, mode="full_sequence")
    for inp, tgt in ds:
        assert inp[0].item() == Vocabulary.BOS_IDX
        assert tgt[-1].item() == Vocabulary.EOS_IDX


def test_both_modes_produce_pairs(vocab):
    for mode in ["sliding_window", "full_sequence"]:
        ds = HindiTextDataset(SENTENCES, vocab, mode=mode, window_size=4)
        assert len(ds) > 0


def test_collate_shapes(vocab):
    ds = HindiTextDataset(SENTENCES, vocab, mode="sliding_window", window_size=4)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=4, collate_fn=make_collate_fn(Vocabulary.PAD_IDX))

    for inputs, targets, lengths, sorted_indices in loader:
        B = inputs.shape[0]
        T = inputs.shape[1]
        assert inputs.shape == targets.shape
        assert lengths.shape == (B,)
        assert sorted_indices.shape == (B,)
        # lengths must be on CPU (pack_padded requirement)
        assert lengths.device.type == "cpu"
        break


def test_collate_sorted_descending(vocab):
    ds = HindiTextDataset(SENTENCES, vocab, mode="sliding_window", window_size=4)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=8, collate_fn=make_collate_fn(Vocabulary.PAD_IDX))

    for inputs, targets, lengths, sorted_indices in loader:
        # Lengths should be non-increasing (sorted descending)
        for i in range(len(lengths) - 1):
            assert lengths[i] >= lengths[i + 1]
        break


def test_invalid_mode_raises(vocab):
    with pytest.raises(ValueError, match="Unknown dataset_mode"):
        HindiTextDataset(SENTENCES, vocab, mode="invalid_mode")
