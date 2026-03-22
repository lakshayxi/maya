import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from src.data.vocabulary import Vocabulary


class HindiTextDataset(Dataset):
    """
    Parameters
    ----------
    sentences : list of raw sentence strings
    vocab : built Vocabulary
    mode : "sliding_window" | "full_sequence"
    window_size : used only in sliding_window mode
    """

    def __init__(
        self,
        sentences: list[str],
        vocab: Vocabulary,
        mode: str = "sliding_window",
        window_size: int = 5,
    ) -> None:
        self.vocab = vocab
        self.mode = mode
        self.window_size = window_size
        self.pairs: list[tuple[list[int], list[int]]] = []

        if mode == "sliding_window":
            self._build_sliding_window(sentences)
        elif mode == "full_sequence":
            self._build_full_sequence(sentences)
        else:
            raise ValueError(f"Unknown dataset_mode: {mode!r}")

    def _build_sliding_window(self, sentences: list[str]) -> None:
        W = self.window_size
        for sentence in sentences:
            ids = self.vocab.encode(sentence, add_bos=True, add_eos=True)
            for i in range(len(ids) - W):
                inp = ids[i : i + W]
                tgt = ids[i + 1 : i + W + 1]
                self.pairs.append((inp, tgt))

    def _build_full_sequence(self, sentences: list[str]) -> None:
        for sentence in sentences:
            ids = self.vocab.encode(sentence, add_bos=True, add_eos=True)
            if len(ids) < 2:
                continue
            inp = ids[:-1]   # BOS … w_{n-1}
            tgt = ids[1:]    # w_1 … EOS
            self.pairs.append((inp, tgt))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        inp, tgt = self.pairs[idx]
        return torch.tensor(inp, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def collate_fn(
    batch: list[tuple[Tensor, Tensor]],
    pad_idx: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Sort by descending length (required for pack_padded_sequence).

    Returns
    -------
    inputs         : (B, T_max)  — padded
    targets        : (B, T_max)  — padded
    lengths        : (B,)  CPU LongTensor (pack_padded requirement)
    sorted_indices : (B,)  original-position mapping for potential unsorting
    """
    inputs, targets = zip(*batch)
    lengths = torch.tensor([x.size(0) for x in inputs], dtype=torch.long)
    sorted_indices = torch.argsort(lengths, descending=True)

    inputs = [inputs[i] for i in sorted_indices]
    targets = [targets[i] for i in sorted_indices]
    lengths = lengths[sorted_indices]

    inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=pad_idx)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=pad_idx)

    # lengths stays on CPU — pack_padded_sequence requirement
    return inputs_padded, targets_padded, lengths.cpu(), sorted_indices


def make_collate_fn(pad_idx: int):
    def _fn(batch):
        return collate_fn(batch, pad_idx=pad_idx)
    return _fn
