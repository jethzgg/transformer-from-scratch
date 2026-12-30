import pytest
import torch

from src.data import Vocabulary, batch, make_pairs
from src.training import evaluate, greedy_decode, shift, token_loss, train_epoch
from src.transformer import Transformer


def test_teacher_forcing_predicts_next_token() -> None:
    inputs, labels = shift(torch.tensor([[1, 8, 6, 2, 0]]))
    assert inputs.tolist() == [[1, 8, 6, 2]]
    assert labels.tolist() == [[8, 6, 2, 0]]


def test_padding_has_zero_loss_contribution() -> None:
    scores = torch.zeros(1, 2, 4, requires_grad=True)
    loss = token_loss(scores, torch.tensor([[2, 0]]))
    loss.backward()
    assert loss.item() == pytest.approx(1.38629436)
    assert scores.grad[0, 1].count_nonzero() == 0


@pytest.mark.parametrize(("winner", "expected"), [(2, [1, 2]), (4, [1, 4, 4, 4])])
def test_generation_stops_at_eos_or_limit(winner: int, expected: list[int]) -> None:
    model = Transformer(8, 8)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.bias[winner] = 10
    src = torch.tensor([[1, 4, 2]])
    assert greedy_decode(model, src, max_steps=3).tolist() == [expected]
    assert model.training


def test_learn_four_pairs() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    pairs = make_pairs()[0][:4]
    en = Vocabulary(s for s, _ in pairs)
    vi = Vocabulary(t for _, t in pairs)
    examples = batch(pairs, en, vi)
    model = Transformer(len(en), len(vi))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = [train_epoch(model, [examples], optimizer) for _ in range(100)]
    assert losses[-1] < losses[0] * 0.1
    assert evaluate(model, examples) == (4, 4)
