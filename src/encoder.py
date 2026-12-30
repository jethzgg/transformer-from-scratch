"""Encoder block with a residual connection before each normalization."""

from torch import Tensor, nn

from .attention import MultiHeadAttention
from .layers import FeedForward, LayerNorm


class EncoderLayer(nn.Module):
    def __init__(
        self, d_model: int, heads: int, d_ff: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, source_mask: Tensor) -> Tensor:
        attended, _ = self.attention(x, x, x, source_mask)
        x = self.norm1(x + self.dropout(attended))
        return self.norm2(x + self.dropout(self.ffn(x)))
