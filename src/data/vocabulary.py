import json
from collections import Counter


class Vocabulary:
    PAD_IDX = 0
    UNK_IDX = 1
    BOS_IDX = 2
    EOS_IDX = 3

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    def __init__(self) -> None:
        self._token2idx: dict[str, int] = {}
        self._idx2token: dict[int, str] = {}
        self._built = False

    def build(self, sentences: list[str], min_freq: int = 2) -> None:
        counter: Counter = Counter()
        for sentence in sentences:
            counter.update(sentence.strip().split())

        specials = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        self._token2idx = {tok: i for i, tok in enumerate(specials)}
        self._idx2token = {i: tok for tok, i in self._token2idx.items()}

        idx = len(specials)
        for token, freq in counter.most_common():
            if freq >= min_freq:
                self._token2idx[token] = idx
                self._idx2token[idx] = token
                idx += 1

        self._built = True

    def encode(self, sentence: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        tokens = sentence.strip().split()
        indices = [self._token2idx.get(t, self.UNK_IDX) for t in tokens]
        if add_bos:
            indices = [self.BOS_IDX] + indices
        if add_eos:
            indices = indices + [self.EOS_IDX]
        return indices

    def decode(self, indices: list[int]) -> list[str]:
        return [self._idx2token.get(i, self.UNK_TOKEN) for i in indices]

    def save(self, path: str) -> None:
        data = {"token2idx": self._token2idx}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._token2idx = data["token2idx"]
        self._idx2token = {int(v): k for k, v in self._token2idx.items()}
        self._built = True

    @property
    def size(self) -> int:
        return len(self._token2idx)

    def __contains__(self, token: str) -> bool:
        return token in self._token2idx
