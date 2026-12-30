"""Decoder queries the source after mixing the visible target prefix."""

from torch import Tensor, nn

from .attention import MultiHeadAttention
from .layers import FeedForward, LayerNorm


class DecoderLayer(nn.Module):
    def __init__(
        self, d_model: int, heads: int, d_ff: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, memory: Tensor, source_mask: Tensor, target_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        history, _ = self.self_attention(x, x, x, target_mask)
        x = self.norm1(x + self.dropout(history))
        context, weights = self.cross_attention(x, memory, memory, source_mask)
        x = self.norm2(x + self.dropout(context))
        return self.norm3(x + self.dropout(self.ffn(x))), weights
