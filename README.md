# Hindi Next-Word Prediction

A comparative study of language models for Hindi next-word prediction, built with PyTorch. Trains and evaluates five architectures — from a count-based bigram baseline to stacked LSTMs — on CC-100 Hindi text. Includes a non-causal BiLSTM as a reference ceiling.

---

## Models

| Model | Description | Causal |
|---|---|---|
| Bigram | Count-based with Laplace smoothing | Yes |
| VanillaRNN | Single-layer Elman RNN | Yes |
| LSTM | Single-layer LSTM with weight tying | Yes |
| LSTM + Dropout | LSTM with 0.3 dropout regularization | Yes |
| Stacked LSTM | 2-layer LSTM with dropout | Yes |
| BiLSTM* | Bidirectional LSTM | **No** |

*\* BiLSTM sees future tokens — metrics are inflated and not comparable to causal models. Included as a reference ceiling only.*

---

## Results

Evaluated on 2,000 held-out Hindi sentences from CC-100. Metrics averaged over 3 random seeds (except where noted). UNK tokens are excluded from all accuracy calculations.

| Model | Top-1 Acc | Top-3 Acc | Top-5 Acc | Perplexity | Params |
|---|---|---|---|---|---|
| Bigram | 12.8% | 24.6% | 31.5% | 1245.9 | — |
| VanillaRNN | **18.7%** | **31.1%** | **37.8%** | **218.0** | 285K |
| LSTM | 15.4% | 26.8% | 33.4% | 301.7 | 859K |
| LSTM + Dropout | 16.4% | 28.6% | 35.4% | 249.0 | 859K |
| Stacked LSTM | 16.3% | 28.3% | 34.9% | 261.3 | 1.4M |
| BiLSTM* | 83.9% | 86.4% | 87.8% | 2.9 | 1.2M |

**Key finding:** VanillaRNN outperforms all LSTM variants on this dataset size. With only 10k training sentences, the simpler model generalizes better — LSTM's additional capacity leads to overfitting. Dropout recovers some of LSTM's performance but doesn't surpass VanillaRNN.

Result plots are saved in `results/`:

![Accuracy Comparison](results/accuracy_comparison.png)
![Perplexity Comparison](results/perplexity_comparison.png)
![Learning Curves](results/learning_curves.png)

---

## Project Structure

```
maya/
├── src/
│   ├── data/
│   │   ├── vocabulary.py       # Vocab: build, encode, decode, save/load
│   │   └── dataset.py          # HindiTextDataset + collate_fn
│   ├── models/
│   │   ├── __init__.py         # MODEL_REGISTRY + build_model()
│   │   ├── bigram.py           # Count-based bigram model
│   │   └── rnn_models.py       # VanillaRNN, LSTMModel, BiLSTMModel
│   ├── training/
│   │   ├── trainer.py          # Training loop, early stopping, scheduler
│   │   └── metrics.py          # Top-k accuracy, perplexity
│   └── utils/
│       ├── config.py           # YAML config → dataclass
│       └── device.py           # MPS/CPU device selection
├── configs/
│   ├── bigram.yaml
│   ├── vanilla_rnn.yaml
│   ├── lstm.yaml
│   ├── lstm_dropout.yaml
│   ├── stacked_lstm.yaml
│   └── bilstm_noncausal.yaml
├── scripts/
│   ├── preprocess.py           # CC-100 → train/val/test splits
│   ├── run_experiments.py      # Train all models × N seeds
│   ├── compare_models.py       # Mean ± std comparison table
│   ├── generate_samples.py     # Side-by-side generation table
│   └── plot_results.py         # Bar charts + learning curves → PNG
├── tests/                      # Pytest test suite (41 tests)
├── results/                    # Metrics JSON + PNG plots
├── train.py                    # Train a single model + seed
└── evaluate.py                 # Evaluate a checkpoint on test set
```

---

## Setup

### Requirements

- Python 3.11+
- PyTorch 2.x (with MPS support for Apple Silicon)
- conda or venv

### Install

```bash
conda create -n hindi-lm python=3.11
conda activate hindi-lm
pip install torch torchvision torchaudio
pip install numpy pyyaml matplotlib pytest
```

---

## Data

This project uses the [CC-100 Hindi corpus](https://data.statmt.org/cc-100/) (`hi.txt.xz`, ~2.4 GB compressed). The raw file is not included in the repository.

### Preprocessing

Stream and sample directly from the `.xz` file — no decompression to disk needed:

```bash
python scripts/preprocess.py \
    --input data/raw/hi.txt.xz \
    --out_dir data/ \
    --train 10000 --val 2000 --test 2000 \
    --min_words 6 --max_words 50
```

This produces:
- `data/train.txt` — 10,000 sentences
- `data/val.txt` — 2,000 sentences
- `data/test.txt` — 2,000 sentences

The vocabulary (`data/vocab.json`) is built automatically on the first training run.

**Corpus statistics:**
- Vocabulary size: ~7,892 tokens (min_freq=2)
- Average sentence length: ~13.3 words
- OOV rate on val/test: ~10.5%

---

## Training

### Single model

```bash
python train.py --config configs/lstm.yaml --seed 42
```

The checkpoint is saved to `checkpoints/<experiment_name>_seed42_best.pt`.

### All models × multiple seeds

```bash
python scripts/run_experiments.py --seeds 42 0 1
```

Bigram is deterministic and trained once; its checkpoint is reused across seeds. Neural models run sequentially per seed.

---

## Evaluation

```bash
python evaluate.py \
    --config configs/lstm.yaml \
    --checkpoint checkpoints/lstm_seed42_best.pt
```

Prints test metrics and greedy generation examples. Results saved to `results/<experiment_name>_test_metrics.json`.

---

## Results Pipeline

After all experiments complete:

```bash
# Mean ± std table across seeds
python scripts/compare_models.py

# Side-by-side generation from all models
python scripts/generate_samples.py

# Bar charts + learning curves → results/*.png
python scripts/plot_results.py
```

---

## Tests

```bash
python -m pytest tests/ -v          # run all 41 tests
python -m pytest tests/ -v -x       # stop on first failure
```

Tests cover vocabulary, dataset, all model architectures, training metrics, and an end-to-end integration smoke test.

---

## Config Reference

All hyperparameters live in YAML config files. Key fields:

```yaml
experiment_name: "lstm_baseline"
seed: 42

data:
  train_path: "data/train.txt"
  val_path: "data/val.txt"
  test_path: "data/test.txt"
  vocab_path: "data/vocab.json"
  min_freq: 2
  dataset_mode: "sliding_window"   # or "full_sequence"
  window_size: 5

model:
  type: "lstm"       # bigram | vanilla_rnn | lstm | bilstm
  embed_dim: 64
  hidden_dim: 256
  num_layers: 1
  dropout: 0.0
  tie_weights: true  # share embedding and output projection weights

training:
  epochs: 30
  batch_size: 64
  learning_rate: 0.001
  clip_grad_norm: 1.0
  optimizer: "adam"
  weight_decay: 1.0e-4
  scheduler: "cosine"
  label_smoothing: 0.0
  early_stopping_patience: 5
  force_cpu: false
```

---

## Implementation Notes

- **Weight tying:** The output projection shares weights with the embedding matrix, reducing parameters. For models where `hidden_dim ≠ embed_dim`, a linear projection (`hidden_dim → embed_dim`) is applied before the tied output.
- **UNK handling:** UNK tokens are excluded from loss computation and accuracy metrics. During generation, UNK is blocked (logit set to −∞) so the model always produces real words.
- **Packed sequences:** Uses `pack_padded_sequence` / `pad_packed_sequence` for efficient handling of variable-length sequences. Lengths tensor stays on CPU regardless of model device (MPS requirement).
- **MPS support:** Tested on Apple M4 (macOS). Falls back to CPU if MPS is unavailable. `torch.mps.empty_cache()` called after each batch to prevent memory fragmentation.
- **Early stopping:** Monitors validation loss with configurable patience (default: 5 epochs). Best checkpoint is saved automatically.
