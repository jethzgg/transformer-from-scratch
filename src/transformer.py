"""A batch-first encoder–decoder. True means an attention key is visible."""

import torch
from torch import Tensor, nn

from .data import PAD
from .decoder import DecoderLayer
from .embedding import InputEmbedding
from .encoder import EncoderLayer


def key_mask(tokens: Tensor) -> Tensor:
    return tokens[:, None, None, :] != PAD


def target_mask(tokens: Tensor) -> Tensor:
    length = tokens.size(1)
    causal = torch.ones(length, length, device=tokens.device, dtype=torch.bool).tril()
    return key_mask(tokens) & causal


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 32,
        heads: int = 4,
        layers: int = 2,
        d_ff: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("At least one layer is required")
        self.source = InputEmbedding(src_vocab, d_model, dropout)
        self.target = InputEmbedding(tgt_vocab, d_model, dropout)
        self.encoder = nn.ModuleList(
            EncoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers)
        )
        self.decoder = nn.ModuleList(
            DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers)
        )
        self.output = nn.Linear(d_model, tgt_vocab)

    def forward(self, src: Tensor, tgt_in: Tensor) -> tuple[Tensor, Tensor]:
        """Return next-token logits and the last layer's cross-attention map."""
        visible = key_mask(src)
        memory = self.source(src)
        for block in self.encoder:
            memory = block(memory, visible)

        history = target_mask(tgt_in)
        x = self.target(tgt_in)
        for layer in self.decoder:
            x, weights = layer(x, memory, visible, history)
        return self.output(x), weights
