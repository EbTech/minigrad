"""Neural network layers and loss functions built from Tensor operations."""

import numpy as np
from beartype import beartype
from jaxtyping import Float64, Integer, jaxtyped

from .module import Module, Parameter
from .tensor import Indices, Tensor, einsum


class Linear(Module):
    """Compute Y = X @ W.T + b with one example per row of X.

    Given G = dL/dY, the backward rule for einsum gives dL/dW = G.T @ X
    and dL/dX = G @ W. All rows share the same bias, so dL/db = G.sum(axis=0).
    """

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator) -> None:
        if d_in <= 0 or d_out <= 0:
            raise ValueError("Linear requires positive input and output sizes")
        std = 1 / np.sqrt(d_in)
        self.weights = Parameter(rng.normal(scale=std, size=(d_out, d_in)))
        self.bias = Parameter(np.zeros(d_out))

    def __repr__(self) -> str:
        d_out, d_in = self.weights.shape
        return f"Linear({d_in}, {d_out})"

    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float64[Tensor, "batch {self.weights.shape[1]}"]) -> Tensor:
        y = einsum(self.weights, x, "d_out d_in, batch d_in -> batch d_out")
        return y + self.bias


@jaxtyped(typechecker=beartype)
def cross_entropy(
    logits: Float64[Tensor, "*samples classes"],
    targets: Integer[Indices, "*samples"],
) -> Float64[Tensor, "*samples"]:
    """Return each target's negative log probability (surprisal).

    The result has the same shape as targets. Use .mean() for the average
    loss or .sum() for the total negative log-likelihood.

    Consider one example with three classes and target index 1. Indexing
    sends [0, -1, 0] back to log_softmax. For softmax probabilities p,
    the gradient with respect to the logits is [p0, p1 - 1, p2], the
    multiclass analogue of sigmoid(z) - y in the binary classifier.
    """
    if targets.size == 0:
        raise ValueError("Cross-entropy needs at least one example")
    if np.any((targets < 0) | (targets >= logits.shape[-1])):
        raise ValueError("Each target must be a valid zero-based class index")

    log_p = logits.log_softmax()
    # For a batch of sequences, select log_p[b, t, targets[b, t]] at each (b, t).
    positions = np.indices(targets.shape, sparse=True)
    return -log_p[*positions, targets]
