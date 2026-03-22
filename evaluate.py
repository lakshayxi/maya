"""
Evaluate a trained model on the test set.
Usage: python evaluate.py --config configs/lstm.yaml --checkpoint checkpoints/lstm_seed42_best.pt
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.data.vocabulary import Vocabulary
from src.data.dataset import HindiTextDataset, make_collate_fn
from src.models import build_model
from src.models.bigram import BigramModel
from src.training.metrics import compute_perplexity
from src.utils.config import load_config
from src.utils.device import get_device


def load_sentences(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


@torch.no_grad()
def greedy_generate(model, vocab: Vocabulary, prefix: str, max_new: int = 10, device=None) -> str:
    """Generate next tokens greedily from a prefix string."""
    if isinstance(model, BigramModel):
        ids = vocab.encode(prefix, add_bos=True, add_eos=False)
        generated = []
        for _ in range(max_new):
            log_p = model.predict_logits(ids).clone()
            log_p[Vocabulary.UNK_IDX] = float("-inf")
            log_p[Vocabulary.PAD_IDX] = float("-inf")
            next_id = log_p.argmax().item()
            if next_id in (Vocabulary.EOS_IDX, Vocabulary.PAD_IDX):
                break
            generated.append(next_id)
            ids.append(next_id)
        return " ".join(vocab.decode(generated))

    model.eval()
    ids = vocab.encode(prefix, add_bos=True, add_eos=False)
    input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(ids)], dtype=torch.long)

    hidden = model.init_hidden(1, device)
    generated = []
    for _ in range(max_new):
        logits, hidden = model(input_tensor, lengths, hidden)
        next_logits = logits[0, -1, :].clone()
        # Block special tokens from being generated
        next_logits[Vocabulary.UNK_IDX] = float("-inf")
        next_logits[Vocabulary.PAD_IDX] = float("-inf")
        next_id = next_logits.argmax().item()
        if next_id in (Vocabulary.EOS_IDX, Vocabulary.PAD_IDX):
            break
        generated.append(next_id)
        input_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        lengths = torch.tensor([1], dtype=torch.long)

    return " ".join(vocab.decode(generated))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.seed = args.seed

    device = get_device(force_cpu=cfg.training.force_cpu)

    # BiLSTM non-causal warning
    if cfg.model.type == "bilstm":
        print("=" * 60)
        print("NON-CAUSAL REFERENCE — future tokens visible during prediction")
        print("Accuracy is inflated. Do not compare directly to causal models.")
        print("=" * 60)

    # Load vocabulary
    vocab = Vocabulary()
    vocab.load(cfg.data.vocab_path)
    print(f"Vocab size: {vocab.size}")

    # Test dataset
    test_sents = load_sentences(cfg.data.test_path)
    test_dataset = HindiTextDataset(
        test_sents, vocab,
        mode=cfg.data.dataset_mode,
        window_size=cfg.data.window_size,
    )
    collate = make_collate_fn(pad_idx=Vocabulary.PAD_IDX)
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.training.batch_size,
        shuffle=False, collate_fn=collate, num_workers=0,
    )

    # Load model
    model = build_model(cfg, vocab_size=vocab.size)

    if isinstance(model, BigramModel):
        model.load(args.checkpoint)
        print("Evaluating bigram on test set …")
        metrics = model.evaluate(test_loader, pad_idx=Vocabulary.PAD_IDX)
    else:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        model.eval()

        print("Evaluating on test set …")
        import torch.nn as nn
        import math

        # Loss ignores both PAD and UNK targets
        PAD, UNK = Vocabulary.PAD_IDX, Vocabulary.UNK_IDX
        criterion = nn.CrossEntropyLoss(ignore_index=PAD)
        total_loss = 0.0
        n_batches = 0
        correct1 = correct3 = correct5 = total_tok = 0

        with torch.no_grad():
            for inputs, targets, lengths, _ in test_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                hidden = model.init_hidden(inputs.size(0), device)
                logits, _ = model(inputs, lengths, hidden)
                B, T, V = logits.shape
                lf = logits.reshape(B * T, V)
                tf = targets.reshape(B * T)

                # Mask UNK targets to PAD for loss
                tf_loss = tf.clone()
                tf_loss[tf_loss == UNK] = PAD
                loss = criterion(lf, tf_loss)
                total_loss += loss.item()
                n_batches += 1

                # Metrics: exclude both PAD and UNK targets
                mask = (tf != PAD) & (tf != UNK)
                n = mask.sum().item()
                if n == 0:
                    continue
                preds = lf.argmax(dim=-1)
                correct1 += ((preds == tf) & mask).sum().item()
                k = min(5, V)
                top5 = torch.topk(lf, k=k, dim=-1).indices
                te = tf.unsqueeze(-1).expand_as(top5)
                in_topk = top5 == te
                correct3 += (in_topk[:, :3].any(dim=-1) & mask).sum().item()
                correct5 += (in_topk.any(dim=-1) & mask).sum().item()
                total_tok += n

        avg_loss = total_loss / max(n_batches, 1)
        total_tok = max(total_tok, 1)
        metrics = {
            "loss": avg_loss,
            "accuracy": correct1 / total_tok,
            "top3_accuracy": correct3 / total_tok,
            "top5_accuracy": correct5 / total_tok,
            "perplexity": math.exp(min(avg_loss, 100)),
        }

    print("\n=== Test Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Generation examples
    print(f"\n=== Generation Examples ({cfg.evaluation.generate_examples} samples) ===")
    for sent in test_sents[: cfg.evaluation.generate_examples]:
        words = sent.split()
        prefix = " ".join(words[:3])
        ground_truth = " ".join(words[3:])
        generated = greedy_generate(model, vocab, prefix, max_new=5, device=device)
        print(f"  Input:  {prefix}")
        print(f"  Truth:  {ground_truth}")
        print(f"  Model:  {generated}")
        print()

    # Save results
    exp_name = f"{cfg.experiment_name}_seed{cfg.seed}"
    results_dir = cfg.logging.results_dir
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"{exp_name}_test_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved test metrics → {out_path}")


if __name__ == "__main__":
    main()
