"""
Integration smoke test: train all neural models for 2 epochs on CPU.
Checks that results files are created with expected keys.
"""
import json
import os
import subprocess
import sys
import tempfile
import shutil

import pytest
import yaml


CONFIGS = [
    "configs/vanilla_rnn.yaml",
    "configs/lstm.yaml",
]

REQUIRED_TRAIN_KEYS = {"train", "val", "n_params", "model_type", "seed"}
REQUIRED_METRIC_KEYS = {"loss", "accuracy", "top3_accuracy", "top5_accuracy", "perplexity"}


@pytest.fixture(scope="module")
def data_available():
    """Skip integration tests if data splits don't exist yet."""
    for path in ["data/train.txt", "data/val.txt", "data/test.txt", "data/vocab.json"]:
        if not os.path.exists(path):
            pytest.skip(f"Data not found: {path} — run preprocess.py first")


@pytest.mark.integration
def test_train_smoke(data_available, tmp_path):
    """Train lstm for 2 epochs on CPU and verify output structure."""
    config_path = "configs/lstm.yaml"

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    raw["training"]["epochs"] = 2
    raw["training"]["force_cpu"] = True
    raw["training"]["batch_size"] = 16
    raw["checkpointing"]["save_dir"] = str(tmp_path / "checkpoints")
    raw["logging"]["results_dir"] = str(tmp_path / "results")

    tmp_config = tmp_path / "lstm_smoke.yaml"
    with open(tmp_config, "w") as f:
        yaml.dump(raw, f)

    result = subprocess.run(
        [sys.executable, "train.py", "--config", str(tmp_config), "--seed", "42"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"train.py failed:\n{result.stderr}"

    # Check history file
    results_dir = tmp_path / "results"
    history_files = list(results_dir.glob("*_history.json"))
    assert len(history_files) >= 1, "No history file written"

    with open(history_files[0]) as f:
        hist = json.load(f)

    for key in REQUIRED_TRAIN_KEYS:
        assert key in hist, f"Missing key in history: {key}"

    # Check train/val metrics have required keys
    assert len(hist["train"]) == 2
    assert len(hist["val"]) == 2
    for metrics in hist["train"] + hist["val"]:
        for k in REQUIRED_METRIC_KEYS:
            assert k in metrics, f"Missing metric key: {k}"
            assert isinstance(metrics[k], float), f"{k} is not float"


@pytest.mark.integration
def test_bigram_smoke(data_available, tmp_path):
    """Fit bigram model and verify checkpoint + metrics."""
    config_path = "configs/bigram.yaml"

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    raw["checkpointing"]["save_dir"] = str(tmp_path / "checkpoints")
    raw["logging"]["results_dir"] = str(tmp_path / "results")

    tmp_config = tmp_path / "bigram_smoke.yaml"
    with open(tmp_config, "w") as f:
        yaml.dump(raw, f)

    result = subprocess.run(
        [sys.executable, "train.py", "--config", str(tmp_config), "--seed", "42"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"train.py (bigram) failed:\n{result.stderr}"

    # Check metrics file
    results_dir = tmp_path / "results"
    metric_files = list(results_dir.glob("*_val_metrics.json"))
    assert len(metric_files) >= 1

    with open(metric_files[0]) as f:
        data = json.load(f)
    metrics = data.get("val", data)
    for k in ["accuracy", "top3_accuracy", "top5_accuracy", "perplexity"]:
        assert k in metrics
