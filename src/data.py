"""Generate a closed vocabulary task where translation changes word order."""

from collections.abc import Iterable
from itertools import product

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

Pair = tuple[str, str]
Batch = tuple[Tensor, Tensor]
PAD, BOS, EOS, UNK = range(4)


def make_pairs(seed: int = 42) -> tuple[list[Pair], list[Pair]]:
    """Hold out combinations of familiar words, with no duplicate sentences."""
    subjects = {"i": "tôi", "you": "bạn", "we": "chúng tôi", "they": "họ"}
    verbs = {"see": "thấy", "like": "thích", "draw": "vẽ"}
    colors = {"red": "đỏ", "black": "đen", "white": "trắng", "blue": "xanh"}
    animals = {"cat": "mèo", "dog": "chó", "bird": "chim", "fish": "cá"}
    pairs = [
        (
            f"{s} {v} a {c} {a}",
            f"{subjects[s]} {verbs[v]} một con {animals[a]} {colors[c]}",
        )
        for s, v, c, a in product(subjects, verbs, colors, animals)
    ]
    np.random.default_rng(seed).shuffle(pairs)
    return pairs[:160], pairs[160:]


class Vocabulary:
    """Assign deterministic IDs to lowercased whitespace tokens."""

    def __init__(self, sentences: Iterable[str]) -> None:
        words = {word for line in sentences for word in line.lower().split()}
        special = ["<pad>", "<bos>", "<eos>", "<unk>"]
        self.tokens = special + sorted(words.difference(special))
        self.ids = {word: index for index, word in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        words = text.lower().split()
        return [BOS, *(self.ids.get(w, UNK) for w in words), EOS]

    def decode(self, ids: list[int]) -> str:
        words = []
        for idx in ids:
            if idx == EOS:
                break
            if idx not in (PAD, BOS):
                words.append(self.tokens[idx])
        return " ".join(words)


def batch(pairs: list[Pair], source: Vocabulary, target: Vocabulary) -> Batch:
    """Pad the two languages separately because lengths can differ."""

    def padded(side: int, vocab: Vocabulary) -> Tensor:
        rows = [torch.tensor(vocab.encode(pair[side])) for pair in pairs]
        return pad_sequence(rows, batch_first=True, padding_value=PAD)

    return padded(0, source), padded(1, target)
