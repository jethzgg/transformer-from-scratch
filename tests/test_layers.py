import torch

from src.embedding import InputEmbedding, sinusoidal_positions
from src.layers import FeedForward, LayerNorm


def test_position_zero_and_first_frequency() -> None:
    pos = sinusoidal_positions(4, 5)
    torch.testing.assert_close(pos[0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(pos[:, 0], torch.arange(4.0).sin())


def test_embedding_scale_and_position() -> None:
    embedding = InputEmbedding(8, 4)
    tokens = torch.tensor([[3, 3]])
    expected = 2 * embedding.lookup(tokens) + sinusoidal_positions(2, 4)
    torch.testing.assert_close(embedding(tokens), expected)


def test_constant_and_nonconstant_tokens_normalize_independently() -> None:
    x = torch.tensor([[[4.0, 4.0], [2.0, 6.0]]])
    norm = LayerNorm(2)
    expected = torch.tensor([[[0.0, 0.0], [-1.0, 1.0]]])
    torch.testing.assert_close(norm(x), expected)


def test_feed_forward_is_position_wise() -> None:
    net = FeedForward(4, 12)
    x = torch.randn(2, 3, 4)
    before = net(x)
    x[:, 1] += 7
    assert before.shape == x.shape
    torch.testing.assert_close(net(x)[:, [0, 2]], before[:, [0, 2]])
