"""
Generate bar chart and perplexity comparison plots → results/*.png
Usage: python scripts/plot_results.py
"""
import json
import os
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = [
    "bigram",
    "vanilla_rnn",
    "lstm",
    "lstm_dropout",
    "stacked_lstm",
    "bilstm_noncausal",
]

LABELS = {
    "bigram": "Bigram",
    "vanilla_rnn": "VanillaRNN",
    "lstm": "LSTM",
    "lstm_dropout": "LSTM+Drop",
    "stacked_lstm": "Stacked LSTM",
    "bilstm_noncausal": "BiLSTM*",
}


def load_summary(results_dir: str = "results/") -> dict:
    path = os.path.join(results_dir, "comparison_summary.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run scripts/compare_models.py first to generate {path}")
    with open(path) as f:
        return json.load(f)


def load_histories(results_dir: str = "results/") -> dict:
    """Load training histories keyed by model name."""
    histories = {}
    for path in glob.glob(os.path.join(results_dir, "*_history.json")):
        import re
        fname = os.path.basename(path).replace("_history.json", "")
        model_name = re.sub(r"_seed\d+$", "", fname)
        with open(path) as f:
            hist = json.load(f)
        if model_name not in histories:
            histories[model_name] = []
        histories[model_name].append(hist)
    return histories


def plot_accuracy_bar(summary: dict, results_dir: str) -> None:
    models = [m for m in MODEL_ORDER if m in summary]
    labels = [LABELS.get(m, m) for m in models]
    acc1 = [summary[m].get("accuracy_mean", 0) * 100 for m in models]
    acc3 = [summary[m].get("top3_accuracy_mean", 0) * 100 for m in models]
    acc5 = [summary[m].get("top5_accuracy_mean", 0) * 100 for m in models]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, acc1, width, label="Top-1 Accuracy", color="#2196F3")
    bars3 = ax.bar(x, acc3, width, label="Top-3 Accuracy", color="#4CAF50")
    bars5 = ax.bar(x + width, acc5, width, label="Top-5 Accuracy", color="#FF9800")

    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Hindi Next-Word Prediction — Accuracy Comparison\n(* BiLSTM: non-causal, inflated)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 100)

    for bar in [*bars1, *bars3, *bars5]:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(results_dir, "accuracy_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved → {out_path}")


def plot_perplexity_bar(summary: dict, results_dir: str) -> None:
    models = [m for m in MODEL_ORDER if m in summary]
    labels = [LABELS.get(m, m) for m in models]
    ppl = [summary[m].get("perplexity_mean", 0) for m in models]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#9C27B0"] * len(models)
    bars = ax.bar(labels, ppl, color=colors)

    ax.set_xlabel("Model")
    ax.set_ylabel("Perplexity (lower is better)")
    ax.set_title("Hindi Next-Word Prediction — Perplexity Comparison\n(* BiLSTM: non-causal)")
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.0f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    out_path = os.path.join(results_dir, "perplexity_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved → {out_path}")


def plot_learning_curves(histories: dict, results_dir: str) -> None:
    """Plot val loss curves for neural models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for model_name, hist_list in histories.items():
        label = LABELS.get(model_name, model_name)
        # Average across seeds
        max_epochs = max(len(h.get("val", [])) for h in hist_list)
        if max_epochs == 0:
            continue

        losses = np.array([
            [ep["loss"] for ep in h.get("val", [])]
            for h in hist_list if len(h.get("val", [])) == max_epochs
        ])
        accs = np.array([
            [ep["accuracy"] for ep in h.get("val", [])]
            for h in hist_list if len(h.get("val", [])) == max_epochs
        ])

        if losses.shape[0] == 0:
            continue

        epochs = range(1, max_epochs + 1)
        mean_loss = losses.mean(axis=0)
        mean_acc = accs.mean(axis=0)

        axes[0].plot(epochs, mean_loss, label=label, linewidth=2)
        axes[1].plot(epochs, mean_acc, label=label, linewidth=2)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Loss")
    axes[0].set_title("Validation Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Accuracy")
    axes[1].set_title("Validation Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.suptitle("Hindi Next-Word Prediction — Learning Curves\n(* BiLSTM: non-causal)")
    plt.tight_layout()
    out_path = os.path.join(results_dir, "learning_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved → {out_path}")


def main():
    results_dir = "results/"
    os.makedirs(results_dir, exist_ok=True)

    summary = load_summary(results_dir)
    plot_accuracy_bar(summary, results_dir)
    plot_perplexity_bar(summary, results_dir)

    histories = load_histories(results_dir)
    if histories:
        plot_learning_curves(histories, results_dir)

    print("Done.")


if __name__ == "__main__":
    main()
