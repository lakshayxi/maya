"""
Side-by-side generation table from all trained models.
Usage: python scripts/generate_samples.py --n 10
"""
import argparse
import os
import sys

import torch

from src.data.vocabulary import Vocabulary
from src.models import build_model
from src.models.bigram import BigramModel
from src.utils.config import load_config
from src.utils.device import get_device
from evaluate import greedy_generate


CONFIGS = {
    "Bigram":      ("configs/bigram.yaml",         "checkpoints/bigram_seed42.pt"),
    "VanillaRNN":  ("configs/vanilla_rnn.yaml",    "checkpoints/vanilla_rnn_seed42_best.pt"),
    "LSTM":        ("configs/lstm.yaml",            "checkpoints/lstm_seed42_best.pt"),
    "LSTM+Drop":   ("configs/lstm_dropout.yaml",    "checkpoints/lstm_dropout_seed42_best.pt"),
    "StackedLSTM": ("configs/stacked_lstm.yaml",    "checkpoints/stacked_lstm_seed42_best.pt"),
    "BiLSTM*":     ("configs/bilstm_noncausal.yaml","checkpoints/bilstm_noncausal_seed42_best.pt"),
}


def load_model_from_config(config_path: str, ckpt_path: str, vocab: Vocabulary, device):
    cfg = load_config(config_path)
    model = build_model(cfg, vocab_size=vocab.size)

    if isinstance(model, BigramModel):
        if os.path.exists(ckpt_path):
            model.load(ckpt_path)
        return model, device

    if not os.path.exists(ckpt_path):
        return None, device

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Number of test sentences to show")
    parser.add_argument("--prefix_words", type=int, default=3, help="Words to use as prefix")
    parser.add_argument("--max_new", type=int, default=5, help="Max tokens to generate")
    parser.add_argument("--test_path", type=str, default="data/test.txt")
    parser.add_argument("--vocab_path", type=str, default="data/vocab.json")
    args = parser.parse_args()

    device = get_device(force_cpu=False)

    vocab = Vocabulary()
    vocab.load(args.vocab_path)

    with open(args.test_path, encoding="utf-8") as f:
        test_sents = [line.strip() for line in f if line.strip()]

    # Load all models
    models = {}
    for label, (cfg_path, ckpt_path) in CONFIGS.items():
        model, dev = load_model_from_config(cfg_path, ckpt_path, vocab, device)
        if model is not None:
            models[label] = (model, dev)
        else:
            print(f"WARNING: Skipping {label} — checkpoint not found at {ckpt_path}")

    col_w = 18
    model_labels = list(models.keys())
    header_parts = ["Input prefix".ljust(20), "Ground truth".ljust(col_w)]
    header_parts += [lbl.ljust(col_w) for lbl in model_labels]
    separator = "─" * (20 + col_w + col_w * len(model_labels) + len(model_labels) * 2)

    print("\n" + separator)
    print(" | ".join(header_parts))
    print(separator)

    for sent in test_sents[: args.n]:
        words = sent.split()
        if len(words) <= args.prefix_words:
            continue
        prefix = " ".join(words[: args.prefix_words])
        truth = " ".join(words[args.prefix_words : args.prefix_words + args.max_new])

        row_parts = [prefix.ljust(20), truth.ljust(col_w)]
        for label, (model, dev) in models.items():
            gen = greedy_generate(model, vocab, prefix, max_new=args.max_new, device=dev)
            row_parts.append(gen.ljust(col_w))

        print(" | ".join(row_parts))

    print(separator)
    print("* BiLSTM: NON-CAUSAL reference — future tokens visible, accuracy inflated.")


if __name__ == "__main__":
    main()
