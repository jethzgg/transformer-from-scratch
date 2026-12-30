"""Token identity and position contribute separate signals."""

from math import log, sqrt

import torch
from torch import Tensor, nn

from .data import PAD


def sinusoidal_positions(length: int, d_model: int) -> Tensor:
    """Alternate sin and cos channels, including a final sine for odd widths."""
    positions = torch.arange(length, dtype=torch.float32)[:, None]
    frequencies = torch.exp(torch.arange(0, d_model, 2) * (-log(10000.0) / d_model))
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :d_model]


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.lookup = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.lookup.weight, std=1 / sqrt(d_model))
        with torch.no_grad():
            self.lookup.weight[PAD].zero_()
        self.scale = sqrt(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.lookup(tokens) * self.scale
        return self.dropout(x + sinusoidal_positions(x.size(1), x.size(2)).to(x))
