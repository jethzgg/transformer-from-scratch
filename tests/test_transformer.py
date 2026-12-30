import pytest
import torch

from src.transformer import Transformer, target_mask


def test_forward_backward_with_padding() -> None:
    model = Transformer(12, 14)
    src = torch.tensor([[1, 4, 6, 2, 0], [1, 5, 2, 0, 0]])
    tgt = torch.tensor([[1, 6, 3], [1, 2, 0]])
    logits, weights = model(src, tgt)
    logits.square().mean().backward()
    assert logits.shape == (2, 3, 14)
    assert weights.shape == (2, 4, 3, 5)
    assert weights[1, :, :, 3:].count_nonzero() == 0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_source_padding_and_future_tokens_cannot_change_prefix() -> None:
    torch.manual_seed(5)
    model = Transformer(11, 11, dropout=0.2).eval()
    prefix = torch.tensor([[1, 4, 7]])
    initial, _ = model(torch.tensor([[1, 6, 2]]), prefix)
    changed, _ = model(torch.tensor([[1, 6, 2, 0, 0]]), torch.tensor([[1, 4, 5]]))
    torch.testing.assert_close(initial[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)


def test_decoder_hides_pad_keys_even_before_current_step() -> None:
    mask = target_mask(torch.tensor([[1, 0, 5]]))
    assert mask.tolist() == [
        [[[True, False, False], [True, False, False], [True, False, True]]]
    ]


def test_reject_empty_stack() -> None:
    with pytest.raises(ValueError):
        Transformer(10, 10, layers=0)
