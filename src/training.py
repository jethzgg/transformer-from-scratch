"""CPU training and greedy translation on the small bilingual corpus."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .data import BOS, EOS, PAD, Batch, Pair, Vocabulary, batch, make_pairs
from .transformer import Transformer


def shift(target: Tensor) -> Batch:
    """At each position the label is the token immediately to its right."""
    return target[:, :-1], target[:, 1:]


def token_loss(logits: Tensor, labels: Tensor) -> Tensor:
    return nn.functional.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), ignore_index=PAD
    )


def train_epoch(
    model: Transformer, batches: Iterable[Batch], optimizer: Optimizer
) -> float:
    """Compute a mean over tokens, so short batches have the right weight."""
    model.train()
    total = 0.0
    tokens = 0
    for src, target in batches:
        inputs, labels = shift(target)
        optimizer.zero_grad()
        logits, _ = model(src, inputs)
        loss = token_loss(logits, labels)
        loss.backward()
        optimizer.step()
        count = int((labels != PAD).sum())
        total += loss.item() * count
        tokens += count
    return total / tokens


@torch.no_grad()
def greedy_decode(model: Transformer, src: Tensor, max_steps: int = 16) -> Tensor:
    """Include BOS and any generated EOS. Pad completed rows while others finish."""
    was_training = model.training
    model.eval()
    try:
        ids = src.new_full((src.size(0), 1), BOS)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_steps):
            logits, _ = model(src, ids)
            next_token = logits[:, -1].argmax(dim=-1).masked_fill(done, PAD)
            ids = torch.cat((ids, next_token[:, None]), dim=1)
            done |= next_token == EOS
            if done.all():
                break
        return ids
    finally:
        model.train(was_training)


def exact_matches(predictions: Tensor, targets: Tensor) -> Tensor:
    """Compare complete sequences, including EOS, ignoring trailing padding."""
    width = max(predictions.size(1), targets.size(1))

    def extend(ids: Tensor) -> Tensor:
        return nn.functional.pad(ids, (0, width - ids.size(1)), value=PAD)

    return (extend(predictions) == extend(targets)).all(dim=1)


def evaluate(model: Transformer, examples: Batch) -> tuple[int, int]:
    src, target = examples
    correct = exact_matches(greedy_decode(model, src), target)
    return int(correct.sum()), src.size(0)


def minibatches(examples: Batch, size: int = 16) -> Iterator[Batch]:
    src, target = examples
    for indices in torch.randperm(len(src)).split(size):
        yield src[indices], target[indices]


@dataclass(frozen=True)
class Run:
    model: Transformer
    source: Vocabulary
    target: Vocabulary
    held: list[Pair]
    losses: list[float]


def train_demo(epochs: int = 30, seed: int = 42) -> Run:
    """Keep the held-out sentences out of vocabulary building and optimization."""
    train, held = make_pairs(seed)
    source = Vocabulary(s for s, _ in train)
    target = Vocabulary(t for _, t in train)
    examples = batch(train, source, target)
    torch.manual_seed(seed)
    model = Transformer(len(source), len(target))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = [
        train_epoch(model, minibatches(examples), optimizer) for _ in range(epochs)
    ]
    return Run(model.eval(), source, target, held, losses)


def main() -> None:
    torch.set_num_threads(1)
    run = train_demo()
    for epoch, loss in enumerate(run.losses, start=1):
        print(f"Epoch {epoch:02d}   training loss {loss:.5f}")
    src, targets = batch(run.held, run.source, run.target)
    guesses = greedy_decode(run.model, src)
    correct = exact_matches(guesses, targets)
    print(f"Held-out exact match   {int(correct.sum())}/{len(correct)}")
    for i, (english, reference) in enumerate(run.held):
        if i < 2 or not correct[i]:
            print(
                f"{english} → {run.target.decode(guesses[i].tolist())}  (expected {reference})"
            )


if __name__ == "__main__":
    main()
