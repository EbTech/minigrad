"""Neural network layers and loss functions built from Tensor operations."""

import numpy as np
from beartype import beartype
from jaxtyping import Float64, Integer, jaxtyped

from .tensor import Indices, Tensor, einsum

Labels = Integer[Indices, "samples"]


class Linear:
    """Compute Y = X @ W.T + b with one example per row of X.

    Given G = dL/dY, the backward rule for einsum gives dL/dW = G.T @ X
    and dL/dX = G @ W. All rows share the same bias, so dL/db = G.sum(axis=0).
    """

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator) -> None:
        self.weights = Tensor(rng.normal(scale=1 / np.sqrt(d_in), size=(d_out, d_in)))
        self.bias = Tensor(np.zeros(d_out))

    def __repr__(self) -> str:
        d_out, d_in = self.weights.shape
        return f"Linear({d_in}, {d_out})"

    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float64[Tensor, "batch {self.weights.shape[1]}"]) -> Tensor:
        y = einsum(self.weights, x, "d_out d_in, batch d_in -> batch d_out")
        return y + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weights, self.bias]


@jaxtyped(typechecker=beartype)
def cross_entropy(
    logits: Float64[Tensor, "samples classes"],
    targets: Labels,
) -> Float64[Tensor, ""]:
    """Average the negative log probability of the target class over the batch.

    Consider one example with three classes and target index 1. Indexing
    sends [0, -1, 0] back to log_softmax. For softmax probabilities p,
    the gradient with respect to the logits is [p0, p1 - 1, p2], the
    multiclass analogue of sigmoid(z) - y in the binary classifier.
    Averaging over N examples divides each row's gradient by N.
    """
    if len(targets) == 0:
        raise ValueError("Cross-entropy needs at least one example")
    if np.any((targets < 0) | (targets >= logits.shape[1])):
        raise ValueError("Each target must be a valid zero-based class index")

    log_p = logits.log_softmax()
    target_log_p = log_p[np.arange(len(targets)), targets]
    return -target_log_p.mean()
