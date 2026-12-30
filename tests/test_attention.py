import numpy as np
import pytest
import torch

from src.attention import MultiHeadAttention
from src.numpy_attention import attention, backward


def test_uniform_masked_and_empty_rows() -> None:
    allowed = np.array([[1, 1], [0, 1], [0, 0]], dtype=bool)
    v = np.array([[4.0], [8.0]])
    out, weights = attention(np.zeros((3, 2)), np.eye(2), v, allowed)
    np.testing.assert_allclose(weights, [[0.5, 0.5], [0, 1], [0, 0]])
    np.testing.assert_allclose(out[:, 0], [6, 8, 0])


def test_softmax_handles_large_scores() -> None:
    out, weights = attention(np.array([[1e4]]), np.array([[1.0], [2.0]]), np.eye(2))
    np.testing.assert_allclose(out, [[0, 1]])
    assert np.isfinite(weights).all()


def test_gradients_match_autograd_and_central_differences() -> None:
    rng = np.random.default_rng(7)
    arrays = [rng.normal(size=s) for s in [(3, 4), (5, 4), (5, 2)]]
    allowed = np.array([[1, 1, 0, 1, 1], [1, 0, 1, 0, 1], [0, 0, 0, 0, 0]], dtype=bool)
    upstream = rng.normal(size=(3, 2))
    _, weights = attention(*arrays, allowed)
    grads = backward(*arrays, weights, upstream)

    q, k, v = [torch.tensor(x, requires_grad=True) for x in arrays]
    # Empty rows contribute exactly zero to this scalar objective.
    scores = (q[:2] @ k.T / 2).masked_fill(~torch.tensor(allowed[:2]), -torch.inf)
    result = scores.softmax(-1) @ v
    (result * torch.tensor(upstream[:2])).sum().backward()
    for x, g, ref in zip(arrays, grads, (q, k, v), strict=True):
        np.testing.assert_allclose(g, ref.grad.numpy(), atol=1e-10, rtol=0)
        numeric = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            original = x[idx]
            x[idx] = original + 1e-6
            plus = attention(*arrays, allowed)[0]
            x[idx] = original - 1e-6
            minus = attention(*arrays, allowed)[0]
            x[idx] = original
            numeric[idx] = np.sum(upstream * (plus - minus)) / 2e-6
        np.testing.assert_allclose(g, numeric, atol=1e-6, rtol=0)


def test_identity_projection_matches_numpy() -> None:
    layer = MultiHeadAttention(4, 1).double()
    for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj):
        torch.nn.init.eye_(proj.weight)
    q, k, v = [torch.randn(1, n, 4, dtype=torch.float64) for n in (3, 5, 5)]
    out, weights = layer(q, k, v)
    expected, probs = attention(q[0].numpy(), k[0].numpy(), v[0].numpy())
    np.testing.assert_allclose(out.detach()[0], expected, atol=1e-12)
    np.testing.assert_allclose(weights.detach()[0, 0], probs, atol=1e-12)


def test_multiple_heads_and_fully_hidden_query() -> None:
    layer = MultiHeadAttention(8, 2)
    q, k, v = [torch.randn(2, n, 8, requires_grad=True) for n in (3, 5, 5)]
    allowed = torch.ones(2, 1, 3, 5, dtype=torch.bool)
    allowed[0, :, 1] = False
    out, weights = layer(q, k, v, allowed)
    out.sum().backward()
    assert weights.shape == (2, 2, 3, 5)
    assert torch.count_nonzero(out[0, 1]) == torch.count_nonzero(weights[0, :, 1]) == 0
    assert all(torch.isfinite(x.grad).all() for x in (q, k, v))
    assert q.grad[0, 1].count_nonzero() == 0


def test_invalid_head_count() -> None:
    with pytest.raises(ValueError):
        MultiHeadAttention(7, 2)
