"""Reverse-mode autodiff for NumPy arrays, inspired by micrograd.

Each operation records its inputs and a rule for passing gradients back to them.
Tensor.backward walks the resulting graph from the loss back to the leaves.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import einops
import numpy as np
from numpy.typing import ArrayLike

type Array = np.ndarray[tuple[Any, ...], np.dtype[np.float64]]
type Indices = np.ndarray[tuple[Any, ...], np.dtype[np.integer[Any]]]
type GradFn = Callable[[Array], tuple[Array, ...]]  # dL/d(output) -> dL/d(each input)


@dataclass(frozen=True)
class Operation:
    """Record an operation's inputs and how to pass gradients back to them.

    For z = x * y, grad_fn takes g = dL/dz and returns (g * y, g * x) in input
    order. Together with unbroadcast, it computes the vector-Jacobian product.

    Backward rules read tensors and indices by reference. Keep their data
    unchanged until backward() finishes.
    """

    inputs: tuple[Tensor, *tuple[Tensor, ...]]  # one or more tensors
    grad_fn: GradFn


class Tensor:
    """An array that remembers how it was computed.

    Each call to a layer creates new tensors with their own records, so
    multiple calls can contribute to the gradient of the same weights.
    """

    def __init__(self, data: ArrayLike, op: Operation | None = None) -> None:
        self.data: Array = np.asarray(data, dtype=np.float64)
        self.grad: Array | None = None  # backward() accumulates gradients on leaves
        self._op = op  # None for leaves such as weights and input data

    def __repr__(self) -> str:
        return f"Tensor(data={self.data}, grad={self.grad})"

    # Expose the array metadata so jaxtyping can check a Tensor directly.
    @property
    def shape(self) -> tuple[int, ...]:
        return np.shape(self.data)

    @property
    def dtype(self) -> np.dtype[np.float64]:
        return self.data.dtype

    def __neg__(self) -> Tensor:
        return Tensor(-self.data, Operation((self,), lambda g: (-g,)))

    def __add__(self, other: Tensor) -> Tensor:
        op = Operation((self, other), lambda g: (g, g))
        return Tensor(self.data + other.data, op)

    def __sub__(self, other: Tensor) -> Tensor:
        op = Operation((self, other), lambda g: (g, -g))
        return Tensor(self.data - other.data, op)

    def __mul__(self, other: Tensor) -> Tensor:
        op = Operation((self, other), lambda g: (g * other.data, g * self.data))
        return Tensor(self.data * other.data, op)

    def relu(self) -> Tensor:
        op = Operation((self,), lambda g: (g * (self.data > 0),))
        return Tensor(np.maximum(0, self.data), op)

    def mean(self) -> Tensor:
        op = Operation(
            (self,), lambda g: (np.full_like(self.data, g / self.data.size),)
        )
        return Tensor(self.data.mean(), op)

    def log_softmax(self) -> Tensor:
        """Compute z - log(sum(exp(z))) along the last axis."""
        # Subtract the maximum first to preserve precision for large, similar logits.
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        log_normalizer = np.logaddexp.reduce(shifted, axis=-1, keepdims=True)
        log_p = shifted - log_normalizer

        # Each log probability subtracts logsumexp(z), so dL/d(logsumexp(z)) = -sum(g).
        # The gradient of logsumexp(z) is softmax(z) = exp(log_p).
        op = Operation(
            (self,), lambda g: (g - np.exp(log_p) * g.sum(axis=-1, keepdims=True),)
        )
        return Tensor(log_p, op)

    def __getitem__(
        self, index: int | Indices | tuple[int, ...] | tuple[Indices, ...]
    ) -> Tensor:
        """Select entries. Backward sends each gradient to its original position."""

        def scatter_add(g: Array) -> tuple[Array]:
            grad = np.zeros_like(self.data)
            np.add.at(grad, index, g)  # Repeated indices must accumulate.
            return (grad,)

        return Tensor(self.data[index], Operation((self,), scatter_add))

    def backward(self) -> None:
        """Accumulate gradients on leaves. Intermediate gradients are temporary.

        Start with dL/dL = 1. Visit each tensor only after summing the
        gradient contributions from all paths to the loss.
        """
        if self.data.size != 1:
            raise ValueError(f"loss must be a single value, got {self.data.shape}")

        grads: dict[Tensor, Array] = {self: np.ones_like(self.data)}
        for tensor in self._outputs_first():
            grad = grads.pop(tensor)
            op = tensor._op
            if op is None:
                tensor.grad = accumulate(tensor.grad, grad)
                continue
            for source, g in zip(op.inputs, op.grad_fn(grad), strict=True):
                g = unbroadcast(g, source.shape)
                # A tensor used more than once gets the sum of its gradients.
                grads[source] = accumulate(grads.get(source), g)

    def _outputs_first(self) -> Iterator[Tensor]:
        """Reverse depth-first postorder so shared tensors get all gradients first."""
        seen: set[Tensor] = set()
        order: list[Tensor] = []
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            tensor, expanded = stack.pop()
            if expanded:
                order.append(tensor)
            elif tensor not in seen:
                seen.add(tensor)
                # Revisit the result after visiting all its inputs.
                stack.append((tensor, True))
                if tensor._op is not None:
                    stack.extend((x, False) for x in tensor._op.inputs)
        return reversed(order)


def einsum(a: Tensor, b: Tensor, pattern: str) -> Tensor:
    """Contract two tensors with named axes, as in nn.Linear.

    Each gradient swaps one input with the output in the pattern. This assumes
    each axis appears in at least two of the three lists and at most once per list.
    """
    inputs, out = pattern.split("->")
    axes_a, axes_b = inputs.split(",")
    op = Operation(
        (a, b),
        lambda g: (
            einops.einsum(g, b.data, f"{out}, {axes_b} -> {axes_a}"),
            einops.einsum(g, a.data, f"{out}, {axes_a} -> {axes_b}"),
        ),
    )
    return Tensor(einops.einsum(a.data, b.data, pattern), op)


def accumulate(previous: Array | None, grad: Array) -> Array:
    """Sum contributions, keeping scalar gradients as 0-D arrays for einops."""
    return np.asarray(grad if previous is None else previous + grad)


def unbroadcast(grad: Array, shape: tuple[int, ...]) -> Array:
    """Sum away added axes, then sum stretched axes back to size one.

    For an input of shape (2, 1), a gradient of shape (4, 2, 3) becomes
    (2, 3) after the first loop and (2, 1) after the second.
    """
    if grad.shape == shape:
        return np.copy(grad)  # The two inputs of x + y need independent gradients.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis in range(-grad.ndim, 0):
        if shape[axis] == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    # An axis contracted by einsum may need to expand back to its original size.
    return np.broadcast_to(grad, shape).copy()
