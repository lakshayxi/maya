from src.models.bigram import BigramModel
from src.models.rnn_models import VanillaRNN, LSTMModel, BiLSTMModel

MODEL_REGISTRY = {
    "bigram": BigramModel,
    "vanilla_rnn": VanillaRNN,
    "lstm": LSTMModel,
    "bilstm": BiLSTMModel,
}


def build_model(cfg, vocab_size: int):
    """
    Build a model from config. Returns BigramModel or a BaseLanguageModel subclass.
    """
    model_type = cfg.model.type.lower()
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type: {model_type!r}. Choose from {list(MODEL_REGISTRY)}")

    if model_type == "bigram":
        return BigramModel(vocab_size=vocab_size, smoothing=cfg.model.smoothing)

    cls = MODEL_REGISTRY[model_type]
    tie_weights = getattr(cfg.model, "tie_weights", True)

    return cls(
        vocab_size=vocab_size,
        embed_dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        tie_weights=tie_weights,
    )
