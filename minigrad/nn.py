"""Neural network layers and loss functions built from Tensor operations."""

import numpy as np
from beartype import beartype
from jaxtyping import Float64, Integer, jaxtyped

from .tensor import Indices, Tensor, einsum

Labels = Integer[Indices, "samples"]


class Linear:
    """Y = X @ W.T + b. Given G = dL/dY, einsum computes dW = G.T @ X and dX = G @ W.

    The batch shares one bias vector, so unbroadcast sums G over rows for db.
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
    """Mean negative log probability of the correct class in each row.

    For one example with target 1, indexing sends [0, -1, 0] back to log_softmax.
    Its backward rule gives [p0, p1 - 1, p2], the multiclass analogue of sigmoid(z) - y.
    Averaging over N examples divides each gradient by N.
    """
    if len(targets) == 0:
        raise ValueError("Cross-entropy needs at least one example")
    if np.any((targets < 0) | (targets >= logits.shape[1])):
        raise ValueError("Each target must be a valid zero-based class index")

    log_p = logits.log_softmax()
    target_log_p = log_p[np.arange(len(targets)), targets]
    return -target_log_p.mean()
