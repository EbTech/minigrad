"""Train a two-layer NumPy classifier with stochastic gradient descent (SGD).

    x (batch, features) -> Linear -> ReLU -> Linear -> logits (batch, 1)

The model outputs one raw score (logit) per example. Applying sigmoid
turns each score into the probability of class 1. For a loss L, each
layer's `backward` takes dL/d(output) and returns dL/d(input). Calling
these methods in reverse order applies the chain rule.
"""

from typing import Any, Protocol

import numpy as np
from beartype import beartype
from einops import einsum
from jaxtyping import Float64, jaxtyped

# ty checks the dtype statically. @jaxtyped checks shapes and dtypes at runtime.
type Array = np.ndarray[tuple[Any, ...], np.dtype[np.float64]]


def sigmoid(z: Array) -> Array:
    """Compute 1 / (1 + exp(-z)) without overflowing for large negative z."""
    return np.exp(-np.logaddexp(0, -z))


# The shared "batch" name requires the same number of logits and targets.
# With flat targets of shape (batch,), NumPy would pair every logit with
# every target, producing a (batch, batch) array.
@jaxtyped(typechecker=beartype)
def bce_loss(
    logits: Float64[Array, "batch 1"],
    targets: Float64[Array, "batch 1"],
) -> float:
    """Mean binary cross-entropy, computed from logits.

    For p = sigmoid(z), the loss -[y log(p) + (1 - y) log(1 - p)] equals
    log(1 + exp(z)) - y*z. Using logaddexp avoids taking log(0) when
    the computed probability rounds to 0 or 1.
    """
    return float(np.mean(np.logaddexp(0, logits) - targets * logits))


@jaxtyped(typechecker=beartype)
def bce_grad(
    logits: Float64[Array, "batch 1"],
    targets: Float64[Array, "batch 1"],
) -> Float64[Array, "batch 1"]:
    """Return the gradient of the mean loss with respect to the logits.

    Differentiating log(1 + exp(z)) - y*z gives sigmoid(z) - y per example.
    Taking the mean over N examples divides each logit's gradient by N.
    """
    return (sigmoid(logits) - targets) / len(logits)


class Layer(Protocol):
    def forward(self, x: Array) -> Array: ...
    def backward(self, grad_output: Array) -> Array: ...
    def step(self, learning_rate: float) -> None: ...


class Linear:
    """Each row of X is one example, so the batch output is Y = X @ W.T."""

    _x: Array  # saved by forward, used by backward
    _grad: Array  # saved by backward, used by step

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator) -> None:
        self.weights: Array = rng.normal(scale=1 / np.sqrt(d_in), size=(d_out, d_in))

    def forward(self, x: Array) -> Array:
        self._x = x
        return einsum(self.weights, x, "d_out d_in, batch d_in -> batch d_out")

    def backward(self, grad_output: Array) -> Array:
        # With G = dL/dY, each example contributes an outer product to dL/dW.
        # Summing over the batch gives dL/dW = G.T @ X.
        self._grad = einsum(
            grad_output, self._x, "batch d_out, batch d_in -> d_out d_in"
        )
        # Each input affects every output, so dL/dX = G @ W sums over d_out.
        return einsum(
            grad_output, self.weights, "batch d_out, d_out d_in -> batch d_in"
        )

    def step(self, learning_rate: float) -> None:
        self.weights -= learning_rate * self._grad


class ReLU:
    """Apply max(0, x) elementwise and use a derivative of zero at x = 0."""

    _x: Array  # saved by forward, used by backward

    def forward(self, x: Array) -> Array:
        self._x = x
        return np.maximum(0, x)

    def backward(self, grad_output: Array) -> Array:
        return grad_output * (self._x > 0)

    def step(self, learning_rate: float) -> None:
        pass  # no weights to update


class MLP:
    def __init__(self, d_in: int, d_hidden: int, rng: np.random.Generator) -> None:
        self.d_in = d_in
        self.layers: list[Layer] = [
            Linear(d_in, d_hidden, rng),
            ReLU(),
            Linear(d_hidden, 1, rng),
        ]

    def forward(self, x: Array) -> Array:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad: Array) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def step(self, learning_rate: float) -> None:
        for layer in self.layers:
            layer.step(learning_rate)


@jaxtyped(typechecker=beartype)
def train(
    model: MLP,
    x: Float64[Array, "samples {model.d_in}"],
    y: Float64[Array, "samples 1"],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    rng: np.random.Generator,
) -> None:
    """Shuffle the examples each epoch and update the weights once per minibatch."""
    log_every = max(1, epochs // 10)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            indices = order[start : start + batch_size]
            logits = model.forward(x[indices])
            model.backward(bce_grad(logits, y[indices]))
            model.step(learning_rate)

        if epoch in (1, epochs) or epoch % log_every == 0:
            loss = bce_loss(model.forward(x), y)
            print(f"epoch {epoch:>5}  loss {loss:.6f}")


def main() -> None:
    # No straight line separates the horizontal pair (0) from the vertical pair (1).
    x = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.float64)
    y = np.array([[0], [1], [0], [1]], dtype=np.float64)  # (batch, 1), like the logits

    rng = np.random.default_rng(seed=0)
    model = MLP(d_in=x.shape[1], d_hidden=16, rng=rng)
    train(model, x, y, epochs=1000, batch_size=2, learning_rate=0.1, rng=rng)

    probabilities = sigmoid(model.forward(x))
    for features, label, p in zip(x, y, probabilities, strict=True):
        print(f"{features} -> {p.item():.4f} (label {label.item():.0f})")


if __name__ == "__main__":
    main()
