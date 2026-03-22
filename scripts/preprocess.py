"""
Stream CC-100 Hindi (.xz or .txt) → train/val/test splits.
Uses reservoir sampling — no full decompression to disk.
"""
import argparse
import lzma
import os
import random
import re
import unicodedata
from collections import Counter


DEVANAGARI_RE = re.compile(r'^[\u0900-\u097F\s]+$')


def open_file(path: str):
    if path.endswith('.xz'):
        return lzma.open(path, 'rt', encoding='utf-8')
    return open(path, 'r', encoding='utf-8')


def is_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.match(text))


def reservoir_sample(stream, k: int, min_words: int, max_words: int, seed: int) -> list[str]:
    """Knuth Algorithm R — single pass, O(k) memory."""
    rng = random.Random(seed)
    reservoir = []
    n = 0

    for line in stream:
        line = unicodedata.normalize('NFC', line.strip())
        if not line:
            continue
        words = line.split()
        if len(words) < min_words or len(words) > max_words:
            continue
        if not is_devanagari(line):
            continue

        n += 1
        if len(reservoir) < k:
            reservoir.append(line)
        else:
            j = rng.randint(0, n - 1)
            if j < k:
                reservoir[j] = line

    return reservoir


def compute_vocab_stats(sentences: list[str]) -> dict:
    counter: Counter = Counter()
    lengths = []
    for s in sentences:
        words = s.split()
        counter.update(words)
        lengths.append(len(words))

    total_tokens = sum(lengths)
    unique_tokens = len(counter)
    avg_len = total_tokens / len(lengths) if lengths else 0

    return {
        "total_sentences": len(sentences),
        "total_tokens": total_tokens,
        "unique_tokens": unique_tokens,
        "avg_length": avg_len,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
    }


def estimate_oov(train_sentences: list[str], eval_sentences: list[str], min_freq: int = 2) -> float:
    """Estimate OOV rate of eval given train vocabulary (min_freq cutoff)."""
    train_counter: Counter = Counter()
    for s in train_sentences:
        train_counter.update(s.split())

    vocab = {w for w, c in train_counter.items() if c >= min_freq}

    total, oov = 0, 0
    for s in eval_sentences:
        for w in s.split():
            total += 1
            if w not in vocab:
                oov += 1

    return oov / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Preprocess CC-100 Hindi into train/val/test splits")
    parser.add_argument("--input", required=True, help="Path to hi.txt.xz or hi.txt")
    parser.add_argument("--out_dir", required=True, help="Output directory (data/)")
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--val", type=int, default=2000)
    parser.add_argument("--test", type=int, default=2000)
    parser.add_argument("--min_words", type=int, default=6)
    parser.add_argument("--max_words", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    total_needed = args.train + args.val + args.test
    print(f"Reservoir sampling {total_needed} sentences from {args.input} ...")
    print(f"  Filter: {args.min_words}–{args.max_words} words, Devanagari only")

    with open_file(args.input) as f:
        sentences = reservoir_sample(f, total_needed, args.min_words, args.max_words, args.seed)

    if len(sentences) < total_needed:
        print(f"WARNING: Only found {len(sentences)} qualifying sentences (needed {total_needed})")

    # Final shuffle for clean randomness
    rng = random.Random(args.seed + 1)
    rng.shuffle(sentences)

    train = sentences[: args.train]
    val = sentences[args.train : args.train + args.val]
    test = sentences[args.train + args.val : args.train + args.val + args.test]

    os.makedirs(args.out_dir, exist_ok=True)

    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        out_path = os.path.join(args.out_dir, f"{split_name}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for s in split_data:
                f.write(s + "\n")
        print(f"  Wrote {len(split_data)} sentences → {out_path}")

    # Stats
    print("\n=== Dataset Statistics ===")
    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        stats = compute_vocab_stats(split_data)
        print(f"\n{split_name.upper()} ({stats['total_sentences']} sentences):")
        print(f"  Tokens: {stats['total_tokens']:,} total | {stats['unique_tokens']:,} unique")
        print(f"  Length: avg={stats['avg_length']:.1f}, min={stats['min_length']}, max={stats['max_length']}")

    val_oov = estimate_oov(train, val)
    test_oov = estimate_oov(train, test)
    print(f"\nEstimated OOV rate (min_freq=2): val={val_oov:.1%}, test={test_oov:.1%}")
    if val_oov > 0.15 or test_oov > 0.15:
        print("WARNING: OOV rate > 15%. Consider lowering --min_words or increasing data size.")

    print("\nDone. Run vocabulary.py or train.py to build vocab.json.")


if __name__ == "__main__":
    main()
