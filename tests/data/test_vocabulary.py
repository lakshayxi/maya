import json
import os
import tempfile

import pytest
from src.data.vocabulary import Vocabulary


SENTENCES = [
    "मैं घर जा रहा हूँ",
    "वह घर में है",
    "हम घर पर हैं",
    "आज का दिन अच्छा है",
]


def test_build_basic():
    vocab = Vocabulary()
    vocab.build(SENTENCES, min_freq=1)
    # All specials present
    assert vocab._token2idx[Vocabulary.PAD_TOKEN] == Vocabulary.PAD_IDX
    assert vocab._token2idx[Vocabulary.UNK_TOKEN] == Vocabulary.UNK_IDX
    assert vocab._token2idx[Vocabulary.BOS_TOKEN] == Vocabulary.BOS_IDX
    assert vocab._token2idx[Vocabulary.EOS_TOKEN] == Vocabulary.EOS_IDX
    assert vocab.size > 4


def test_min_freq():
    vocab = Vocabulary()
    vocab.build(SENTENCES, min_freq=2)
    # "घर" appears 3 times → in vocab
    assert "घर" in vocab
    # "रहा" appears 1 time → excluded at min_freq=2
    assert "रहा" not in vocab


def test_encode_decode():
    vocab = Vocabulary()
    vocab.build(SENTENCES, min_freq=1)
    sentence = "मैं घर जा रहा हूँ"
    ids = vocab.encode(sentence, add_bos=True, add_eos=True)
    assert ids[0] == Vocabulary.BOS_IDX
    assert ids[-1] == Vocabulary.EOS_IDX
    tokens = vocab.decode(ids)
    assert tokens[0] == Vocabulary.BOS_TOKEN
    assert tokens[-1] == Vocabulary.EOS_TOKEN
    # Round-trip for known words
    middle = ids[1:-1]
    assert vocab.decode(middle) == sentence.split()


def test_oov_maps_to_unk():
    vocab = Vocabulary()
    vocab.build(SENTENCES, min_freq=1)
    ids = vocab.encode("अज्ञात शब्द", add_bos=False, add_eos=False)
    for idx in ids:
        assert idx == Vocabulary.UNK_IDX


def test_save_load(tmp_path):
    vocab = Vocabulary()
    vocab.build(SENTENCES, min_freq=1)
    path = str(tmp_path / "vocab.json")
    vocab.save(path)

    vocab2 = Vocabulary()
    vocab2.load(path)
    assert vocab2.size == vocab.size
    assert vocab2._token2idx == vocab._token2idx

    # Encode same sentence with both
    s = "मैं घर"
    assert vocab.encode(s) == vocab2.encode(s)


def test_size_property():
    vocab = Vocabulary()
    vocab.build(SENTENCES, min_freq=1)
    assert vocab.size == len(vocab._token2idx)
