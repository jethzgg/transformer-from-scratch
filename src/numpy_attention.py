"""One attention head. Rows are tokens, columns are features."""

from math import sqrt

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]


def attention(
    q: Matrix, k: Matrix, v: Matrix, allowed: NDArray[np.bool_] | None = None
) -> tuple[Matrix, Matrix]:
    """Return the value mixture and the probabilities used to produce it."""
    scores = (q @ k.T) / sqrt(q.shape[-1])
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    peak = scores.max(axis=-1, keepdims=True)
    # Empty rows have no finite maximum. Subtract zero and give them no mass.
    mass = np.exp(scores - np.where(np.isneginf(peak), 0.0, peak))
    total = mass.sum(axis=-1, keepdims=True)
    weights = mass / np.where(total == 0, 1.0, total)
    return weights @ v, weights


def backward(
    q: Matrix, k: Matrix, v: Matrix, weights: Matrix, grad_output: Matrix
) -> tuple[Matrix, Matrix, Matrix]:
    """Differentiate the attention output using the saved softmax probabilities."""
    grad_v = weights.T @ grad_output
    grad_weights = grad_output @ v.T
    # The row-wise softmax Jacobian is diag(p) - p pᵀ.
    average = (grad_weights * weights).sum(axis=-1, keepdims=True)
    grad_scores = weights * (grad_weights - average)
    scaled = grad_scores / sqrt(q.shape[-1])
    return scaled @ k, scaled.T @ q, grad_v
