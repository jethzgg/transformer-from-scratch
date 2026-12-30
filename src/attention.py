"""Multi-head attention with explicit masking and inspectable probabilities."""

from math import sqrt

import torch
from torch import Tensor, nn


def masked_softmax(scores: Tensor, allowed: Tensor | None) -> Tensor:
    """True entries are visible. Empty rows produce zeros with finite gradients."""
    if allowed is None:
        return scores.softmax(dim=-1)
    masked = scores.masked_fill(~allowed, -torch.inf)
    # Feeding an all-infinite row to softmax would poison its backward pass.
    safe = masked.masked_fill(~allowed.any(dim=-1, keepdim=True), 0.0)
    return safe.softmax(dim=-1).masked_fill(~allowed, 0.0)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if heads <= 0 or d_model <= 0 or d_model % heads:
            raise ValueError("d_model must be a positive multiple of heads")
        self.heads = heads
        self.width = d_model // heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def split(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.width).transpose(1, 2)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, allowed: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Attend from Q positions to K keys with a mask broadcastable to [B,H,Q,K]."""
        q = self.split(self.q_proj(query))
        k = self.split(self.k_proj(key))
        v = self.split(self.v_proj(value))
        scores = q @ k.transpose(-2, -1) / sqrt(self.width)
        weights = masked_softmax(scores, allowed)
        mixed = self.dropout(weights) @ v
        joined = mixed.transpose(1, 2).flatten(2)
        return self.out_proj(joined), weights
