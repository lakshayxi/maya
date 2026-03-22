import pytest
from src.data.vocabulary import Vocabulary


TINY_SENTENCES = [
    "मैं घर जा रहा हूँ",
    "वह स्कूल में पढ़ता है",
    "हम सब मिलकर काम करते हैं",
    "आज मौसम बहुत अच्छा है",
    "बच्चे खेल रहे हैं बाहर",
    "उसने किताब पढ़ी और समझा",
    "भारत एक महान देश है",
    "नदी के किनारे बैठे थे",
    "खाना बना लिया है मैंने",
    "वे लोग बाजार से आए हैं",
]


@pytest.fixture
def tiny_vocab():
    vocab = Vocabulary()
    vocab.build(TINY_SENTENCES, min_freq=1)
    return vocab


@pytest.fixture
def tiny_sentences():
    return TINY_SENTENCES


MODEL_CONFIGS = [
    {"type": "vanilla_rnn", "embed_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
    {"type": "lstm",        "embed_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
    {"type": "lstm",        "embed_dim": 8, "hidden_dim": 16, "num_layers": 2, "dropout": 0.1},
    {"type": "bilstm",      "embed_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
]


@pytest.fixture(params=MODEL_CONFIGS, ids=["vanilla_rnn", "lstm_1l", "lstm_2l", "bilstm"])
def model_config(request):
    return request.param
