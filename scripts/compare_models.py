"""
Aggregate results across seeds and print a comparison table.
Usage: python scripts/compare_models.py
"""
import json
import os
import glob

import numpy as np


MODEL_ORDER = [
    "bigram",
    "vanilla_rnn",
    "lstm",
    "lstm_dropout",
    "stacked_lstm",
    "bilstm_noncausal",
]

METRICS = ["accuracy", "top3_accuracy", "top5_accuracy", "perplexity"]


def load_results(results_dir: str = "results/") -> dict:
    """Load all *_test_metrics.json or *_val_metrics.json files."""
    data = {}  # model_name → list of metric dicts

    for path in glob.glob(os.path.join(results_dir, "*_metrics.json")):
        fname = os.path.basename(path)
        # parse experiment name (strip _seed<N>_test/val_metrics.json)
        parts = fname.replace("_test_metrics.json", "").replace("_val_metrics.json", "")
        # Remove _seed<N> suffix
        import re
        model_name = re.sub(r"_seed\d+$", "", parts)

        with open(path) as f:
            raw = json.load(f)

        # Support both {"val": {...}} and flat dict
        if "val" in raw:
            metrics = raw["val"]
        elif "test" in raw:
            metrics = raw["test"]
        else:
            metrics = raw

        if model_name not in data:
            data[model_name] = []
        data[model_name].append(metrics)

    return data


def load_param_counts(results_dir: str = "results/") -> dict:
    """Extract n_params from history files."""
    params = {}
    for path in glob.glob(os.path.join(results_dir, "*_history.json")):
        import re
        fname = os.path.basename(path).replace("_history.json", "")
        model_name = re.sub(r"_seed\d+$", "", fname)
        with open(path) as f:
            hist = json.load(f)
        if "n_params" in hist:
            params[model_name] = hist["n_params"]
    return params


def load_train_times(results_dir: str = "results/") -> dict:
    """Extract training time from history files."""
    times = {}
    for path in glob.glob(os.path.join(results_dir, "*_history.json")):
        import re
        fname = os.path.basename(path).replace("_history.json", "")
        model_name = re.sub(r"_seed\d+$", "", fname)
        with open(path) as f:
            hist = json.load(f)
        if "train_time_s" in hist:
            if model_name not in times:
                times[model_name] = []
            times[model_name].append(hist["train_time_s"])
    return {k: np.mean(v) for k, v in times.items()}


def format_mean_std(values: list, key: str, pct: bool = False) -> str:
    vals = [v[key] for v in values if key in v]
    if not vals:
        return "N/A"
    mean = np.mean(vals)
    std = np.std(vals)
    if pct:
        return f"{mean*100:.1f}±{std*100:.1f}%"
    return f"{mean:.1f}±{std:.1f}"


def main():
    results_dir = "results/"
    data = load_results(results_dir)
    params = load_param_counts(results_dir)
    times = load_train_times(results_dir)

    if not data:
        print(f"No result files found in {results_dir}. Run experiments first.")
        return

    # Header
    header = f"{'Model':<20} {'Acc (top-1)':<18} {'Acc (top-3)':<18} {'Acc (top-5)':<18} {'Perplexity':<18} {'#Params':<12} {'Time(s)':<10}"
    print("\n" + "="*len(header))
    print("Hindi Next-Word Prediction — Model Comparison (mean ± std across seeds)")
    print("="*len(header))
    print(header)
    print("-"*len(header))

    for model_name in MODEL_ORDER:
        if model_name not in data:
            continue
        values = data[model_name]
        label = model_name
        if model_name == "bilstm_noncausal":
            label += " *"

        acc1 = format_mean_std(values, "accuracy", pct=True)
        acc3 = format_mean_std(values, "top3_accuracy", pct=True)
        acc5 = format_mean_std(values, "top5_accuracy", pct=True)
        ppl = format_mean_std(values, "perplexity")

        n_params = params.get(model_name, "N/A")
        n_params_str = f"{n_params:,}" if isinstance(n_params, int) else "N/A"

        train_time = times.get(model_name, None)
        time_str = f"{train_time:.0f}s" if train_time else "N/A"

        print(f"{label:<20} {acc1:<18} {acc3:<18} {acc5:<18} {ppl:<18} {n_params_str:<12} {time_str:<10}")

    print("="*len(header))
    print("* BiLSTM: NON-CAUSAL reference — future tokens visible, accuracy inflated.")

    # Also save as JSON
    summary = {}
    for model_name, values in data.items():
        summary[model_name] = {
            "n_seeds": len(values),
            "accuracy_mean": float(np.mean([v["accuracy"] for v in values if "accuracy" in v])),
            "accuracy_std": float(np.std([v["accuracy"] for v in values if "accuracy" in v])),
            "top3_accuracy_mean": float(np.mean([v.get("top3_accuracy", 0) for v in values])),
            "top5_accuracy_mean": float(np.mean([v.get("top5_accuracy", 0) for v in values])),
            "perplexity_mean": float(np.mean([v.get("perplexity", 0) for v in values])),
        }
        if model_name in params:
            summary[model_name]["n_params"] = params[model_name]
        if model_name in times:
            summary[model_name]["train_time_s"] = times[model_name]

    out_path = os.path.join(results_dir, "comparison_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary → {out_path}")


if __name__ == "__main__":
    main()
