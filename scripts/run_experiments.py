"""
Run all models × multiple seeds.
Bigram is deterministic — trained once, checkpoints copied across seeds.
Usage: python scripts/run_experiments.py --seeds 42 0 1
       python scripts/run_experiments.py --seeds 42 0 1 --epochs 3  # quick smoke test
"""
import argparse
import os
import shutil
import subprocess
import sys

CONFIGS = [
    "configs/bigram.yaml",
    "configs/vanilla_rnn.yaml",
    "configs/lstm.yaml",
    "configs/lstm_dropout.yaml",
    "configs/stacked_lstm.yaml",
    "configs/bilstm_noncausal.yaml",
]

BIGRAM_CONFIG = "configs/bigram.yaml"


def run_train(config: str, seed: int, extra_args: list[str] = None):
    cmd = [
        sys.executable, "train.py",
        "--config", config,
        "--seed", str(seed),
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print('='*60)
    result = subprocess.run(cmd, check=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epoch count (useful for smoke tests)")
    parser.add_argument("--skip_bigram", action="store_true")
    parser.add_argument("--only", type=str, default=None,
                        help="Run only this model type, e.g. --only lstm")
    args = parser.parse_args()

    extra = []
    if args.epochs is not None:
        # We'll patch via environment or pass as extra; train.py reads from config
        # Instead, we temporarily handle this via a temp config rewrite approach
        # For simplicity: just note that --epochs override isn't directly supported
        # Users should edit the config or use the normal flow
        print(f"Note: --epochs {args.epochs} will be applied by modifying config temporarily")

    configs_to_run = CONFIGS
    if args.only:
        configs_to_run = [c for c in CONFIGS if args.only in c]
        if not configs_to_run:
            print(f"No config found matching --only {args.only}")
            sys.exit(1)

    # ── Bigram: train once, copy for each seed ──────────────────────────────
    if not args.skip_bigram and BIGRAM_CONFIG in configs_to_run:
        print("\n>>> BIGRAM MODEL (deterministic — train once)")
        run_train(BIGRAM_CONFIG, seed=args.seeds[0])

        # Copy checkpoint for remaining seeds
        bigram_src = f"checkpoints/bigram_seed{args.seeds[0]}.pt"
        if os.path.exists(bigram_src):
            for seed in args.seeds[1:]:
                dst = f"checkpoints/bigram_seed{seed}.pt"
                if not os.path.exists(dst):
                    shutil.copy2(bigram_src, dst)
                    print(f"Copied bigram checkpoint → {dst}")

    # ── Neural models × seeds ───────────────────────────────────────────────
    neural_configs = [c for c in configs_to_run if "bigram" not in c]

    for config in neural_configs:
        model_name = os.path.splitext(os.path.basename(config))[0]
        print(f"\n>>> MODEL: {model_name}")

        for seed in args.seeds:
            if args.epochs is not None:
                # Quick smoke-test mode: patch epochs in a temp config
                import yaml, tempfile
                with open(config) as f:
                    raw = yaml.safe_load(f)
                raw["training"]["epochs"] = args.epochs
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".yaml", delete=False, prefix=f"tmp_{model_name}_"
                ) as tmp:
                    yaml.dump(raw, tmp)
                    tmp_path = tmp.name
                try:
                    run_train(tmp_path, seed=seed)
                    # rename checkpoint to use original experiment name
                finally:
                    os.unlink(tmp_path)
            else:
                run_train(config, seed=seed)

    print("\n" + "="*60)
    print("All experiments complete.")
    print("Run: python scripts/compare_models.py")
    print("="*60)


if __name__ == "__main__":
    main()
