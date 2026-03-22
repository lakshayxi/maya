from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.data.vocabulary import Vocabulary


class BaseLanguageModel(nn.Module, ABC):
    is_neural: bool = True

    @abstractmethod
    def init_hidden(self, batch_size: int, device: torch.device) -> Any:
        """Initialize hidden state to zeros."""

    @abstractmethod
    def forward(self, x: Tensor, lengths: Tensor, hidden=None) -> tuple[Tensor, Any]:
        """
        Parameters
        ----------
        x       : (B, T) token indices
        lengths : (B,) sequence lengths, CPU tensor
        hidden  : optional previous hidden state

        Returns
        -------
        logits : (B, T, vocab_size)
        hidden : new hidden state
        """


def _tie_weights(model: nn.Module, proj: nn.Linear, embedding: nn.Embedding) -> None:
    """Tie the output projection to the embedding weights.

    Output path: hidden → proj → (embed_dim,) → matmul with embedding.weight → (vocab,)
    The final Linear layer shares its weight with the embedding, so we replace
    the separate fc layer with proj + a tied linear.
    """
    # proj.weight has shape (embed_dim, hidden_dim)
    # embedding.weight has shape (vocab_size, embed_dim)
    # We'll use F.linear(proj_output, embedding.weight) in forward
    pass  # actual tying done in forward


class VanillaRNN(BaseLanguageModel):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tie_weights = tie_weights

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD_IDX)
        self.dropout_emb = nn.Dropout(dropout)
        self.rnn = nn.RNN(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout_out = nn.Dropout(dropout)

        if tie_weights:
            self.proj = nn.Linear(hidden_dim, embed_dim, bias=False)
            self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)

    def forward(self, x: Tensor, lengths: Tensor, hidden=None) -> tuple[Tensor, Tensor]:
        emb = self.dropout_emb(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=True)
        out_packed, hidden = self.rnn(packed, hidden)
        out, _ = pad_packed_sequence(out_packed, batch_first=True)
        out = self.dropout_out(out)

        if self.tie_weights:
            out = self.proj(out)  # (B, T, embed_dim)
            logits = nn.functional.linear(out, self.embedding.weight, self.out_bias)
        else:
            logits = self.fc(out)
        return logits, hidden


class LSTMModel(BaseLanguageModel):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tie_weights = tie_weights

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD_IDX)
        self.dropout_emb = nn.Dropout(dropout)
        self.rnn = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout_out = nn.Dropout(dropout)

        if tie_weights:
            self.proj = nn.Linear(hidden_dim, embed_dim, bias=False)
            self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return h, c

    def forward(self, x: Tensor, lengths: Tensor, hidden=None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        emb = self.dropout_emb(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=True)
        out_packed, hidden = self.rnn(packed, hidden)
        out, _ = pad_packed_sequence(out_packed, batch_first=True)
        out = self.dropout_out(out)

        if self.tie_weights:
            out = self.proj(out)
            logits = nn.functional.linear(out, self.embedding.weight, self.out_bias)
        else:
            logits = self.fc(out)
        return logits, hidden


class BiLSTMModel(BaseLanguageModel):
    """
    Non-causal bidirectional LSTM — future tokens visible during prediction.
    Accuracy is inflated relative to causal models.
    """
    is_neural: bool = True

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tie_weights = tie_weights

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD_IDX)
        self.dropout_emb = nn.Dropout(dropout)
        self.rnn = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout_out = nn.Dropout(dropout)

        if tie_weights:
            self.proj = nn.Linear(hidden_dim * 2, embed_dim, bias=False)
            self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def init_hidden(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        h = torch.zeros(self.num_layers * 2, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers * 2, batch_size, self.hidden_dim, device=device)
        return h, c

    def forward(self, x: Tensor, lengths: Tensor, hidden=None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        emb = self.dropout_emb(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=True)
        out_packed, hidden = self.rnn(packed, hidden)
        out, _ = pad_packed_sequence(out_packed, batch_first=True)
        out = self.dropout_out(out)

        if self.tie_weights:
            out = self.proj(out)
            logits = nn.functional.linear(out, self.embedding.weight, self.out_bias)
        else:
            logits = self.fc(out)
        return logits, hidden
