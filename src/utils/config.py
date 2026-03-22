import yaml
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataConfig:
    train_path: str = "data/train.txt"
    val_path: str = "data/val.txt"
    test_path: str = "data/test.txt"
    vocab_path: str = "data/vocab.json"
    min_freq: int = 2
    dataset_mode: str = "sliding_window"
    window_size: int = 5


@dataclass
class ModelConfig:
    type: str = "lstm"
    embed_dim: int = 64
    hidden_dim: int = 256
    num_layers: int = 1
    dropout: float = 0.0
    smoothing: bool = False


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 0.001
    clip_grad_norm: float = 1.0
    optimizer: str = "adam"
    weight_decay: float = 1e-4
    packed_sequences: bool = True
    force_cpu: bool = False
    scheduler: Optional[str] = "cosine"
    label_smoothing: float = 0.0
    early_stopping_patience: int = 5


@dataclass
class CheckpointingConfig:
    save_dir: str = "checkpoints/"
    monitor: str = "val_loss"


@dataclass
class LoggingConfig:
    log_every_n_epochs: int = 5
    results_dir: str = "results/"


@dataclass
class EvaluationConfig:
    topk_values: list = field(default_factory=lambda: [1, 3, 5])
    generate_examples: int = 3


@dataclass
class Config:
    experiment_name: str = "experiment"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    checkpointing: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = Config()
    cfg.experiment_name = raw.get("experiment_name", cfg.experiment_name)
    cfg.seed = raw.get("seed", cfg.seed)

    if "data" in raw:
        for k, v in raw["data"].items():
            setattr(cfg.data, k, v)

    if "model" in raw:
        for k, v in raw["model"].items():
            setattr(cfg.model, k, v)

    if "training" in raw:
        for k, v in raw["training"].items():
            setattr(cfg.training, k, v)

    if "checkpointing" in raw:
        for k, v in raw["checkpointing"].items():
            setattr(cfg.checkpointing, k, v)

    if "logging" in raw:
        for k, v in raw["logging"].items():
            setattr(cfg.logging, k, v)

    if "evaluation" in raw:
        for k, v in raw["evaluation"].items():
            setattr(cfg.evaluation, k, v)

    return cfg
