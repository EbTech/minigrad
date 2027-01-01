"""Reverse-mode autodiff for NumPy arrays, inspired by micrograd.

By default, each operation records its inputs and a rule for passing gradients back.
Tensor.backward walks the resulting graph from the loss back to the leaves.
"""

from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, SupportsIndex

import einops
import einops.array_api
import numpy as np
from numpy.typing import ArrayLike

# Spell out np.ndarray so jaxtyping can resolve the array class at runtime.
type Array = np.ndarray[tuple[Any, ...], np.dtype[np.float64]]
type Indices = np.ndarray[tuple[Any, ...], np.dtype[np.integer[Any]]]
type _Index = SupportsIndex | Indices
type Axis = int | tuple[int, ...] | None
type _GradFn = Callable[[Array], tuple[Array, ...]]


_recording = ContextVar("_recording", default=True)


@contextmanager
def no_grad() -> Generator[None]:
    """Skip graph recording for inference. Results act as fresh leaves."""
    with _recording.set(False):
        yield


@dataclass(frozen=True)
class _Operation:
    """Record an operation's inputs and how to pass gradients back to them.

    For z = x * y, grad_fn takes g = dL/dz and returns (g * y, g * x) in
    input order. If an input was broadcast, _unbroadcast sums over its
    copies. Together these steps compute the vector-Jacobian product (VJP).

    Treat incoming gradients as read-only. Several paths can share one array.
    """

    name: str
    inputs: tuple[Tensor, *tuple[Tensor, ...]]  # one or more tensors
    grad_fn: _GradFn  # One contribution per input.


class Tensor:
    """An array that remembers how it was computed.

    Weights and input data are leaves. By default, each operation records
    its inputs so gradients from multiple uses of a weight all reach it.
    Use no_grad() during inference to skip recording.
    """

    def __init__(self, data: ArrayLike, op: _Operation | None = None) -> None:
        self.data: Array = np.asarray(data, dtype=np.float64)
        self.grad: Array | None = None  # backward() accumulates gradients on leaves
        self._op = op if _recording.get() else None

    def __repr__(self) -> str:
        op = self._op.name if self._op is not None else None
        return (
            f"{type(self).__name__}(shape={self.shape}, op={op!r}, "
            f"data={self.data}, grad={self.grad})"
        )

    # Let jaxtyping and einops read the array metadata directly.
    @property
    def shape(self) -> tuple[int, ...]:
        return np.shape(self.data)

    @property
    def dtype(self) -> np.dtype[np.float64]:
        return self.data.dtype

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def __array_namespace__(self, *, api_version: str | None = None) -> type[Tensor]:
        """Support the small subset of the Array API used by einops.

        For "b t (h d) -> b h t d", einops calls reshape to split the last
        axis, then permute_dims to swap time and heads. Each call records
        its own backward rule.
        """
        if api_version is not None:
            raise ValueError("minigrad does not implement a full Array API version")
        return type(self)

    def reshape(self, shape: Sequence[int]) -> Tensor:
        op = _Operation("reshape", (self,), lambda g: (g.reshape(self.shape),))
        return Tensor(self.data.reshape(tuple(shape)), op)

    def expand_dims(self, axis: int) -> Tensor:
        op = _Operation("expand_dims", (self,), lambda g: (g.squeeze(axis),))
        return Tensor(np.expand_dims(self.data, axis), op)

    def broadcast_to(self, shape: Sequence[int]) -> Tensor:
        # _unbroadcast already sums the gradients of all copies.
        op = _Operation("broadcast_to", (self,), lambda g: (g,))
        return Tensor(np.broadcast_to(self.data, shape), op)

    def permute_dims(self, axes: Sequence[int]) -> Tensor:
        # Output axis i came from input axis axes[i]. Move it back there.
        axes = tuple(axes)
        vjp: _GradFn = lambda g: (np.moveaxis(g, range(g.ndim), axes),)
        op = _Operation("permute_dims", (self,), vjp)
        return Tensor(self.data.transpose(axes), op)

    def __neg__(self) -> Tensor:
        return Tensor(-self.data, _Operation("neg", (self,), lambda g: (-g,)))

    def __add__(self, other: Tensor) -> Tensor:
        op = _Operation("add", (self, other), lambda g: (g, g))
        return Tensor(self.data + other.data, op)

    def __sub__(self, other: Tensor) -> Tensor:
        op = _Operation("sub", (self, other), lambda g: (g, -g))
        return Tensor(self.data - other.data, op)

    def __mul__(self, other: Tensor) -> Tensor:
        op = _Operation("mul", (self, other), lambda g: (g * other.data, g * self.data))
        return Tensor(self.data * other.data, op)

    def relu(self) -> Tensor:
        op = _Operation("relu", (self,), lambda g: (g * (self.data > 0),))
        return Tensor(np.maximum(0, self.data), op)

    def sum(self, axis: Axis = None, *, keepdims: bool = False) -> Tensor:
        # Restore singleton axes in backward so _unbroadcast can expand g.
        result = self.data.sum(axis=axis, keepdims=True)
        op = _Operation("sum", (self,), lambda g: (g.reshape(result.shape),))
        return Tensor(result if keepdims else result.squeeze(axis), op)

    def mean(self, axis: Axis = None, *, keepdims: bool = False) -> Tensor:
        # Divide each output gradient among its inputs. Empty inputs need no scaling.
        result = self.data.mean(axis=axis, keepdims=True)
        count = self.data.size // result.size if self.data.size else 1
        op = _Operation("mean", (self,), lambda g: (g.reshape(result.shape) / count,))
        return Tensor(result if keepdims else result.squeeze(axis), op)

    def log_softmax(self) -> Tensor:
        """Compute z - log(sum(exp(z))) along the last axis."""
        # Subtract the maximum first to preserve precision for large, similar logits.
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        log_normalizer = np.logaddexp.reduce(shifted, axis=-1, keepdims=True)
        log_p = shifted - log_normalizer

        # Each log probability subtracts logsumexp(z), so dL/d(logsumexp(z)) = -sum(g).
        # The gradient of logsumexp(z) is softmax(z) = exp(log_p).
        vjp: _GradFn = lambda g: (g - np.exp(log_p) * g.sum(axis=-1, keepdims=True),)
        op = _Operation("log_softmax", (self,), vjp)
        return Tensor(log_p, op)

    def __getitem__(self, index: _Index | tuple[_Index, ...]) -> Tensor:
        """Select entries. Gradients for repeated indices add at the same position."""

        def scatter_add(g: Array) -> tuple[Array]:
            grad = np.zeros_like(self.data)
            # NumPy's add.at stubs omit mixed tuples such as (row, columns).
            np.add.at(grad, index, g)  # ty: ignore[invalid-argument-type]
            return (grad,)

        return Tensor(self.data[index], _Operation("index", (self,), scatter_add))

    def backward(self) -> None:
        """Backpropagate from a loss containing a single value.

        Start with dL/dL = 1. Process each tensor once all paths to the loss
        have contributed to its gradient. Only leaves retain a .grad array,
        which accumulates contributions across calls to backward().

        Backward reads tensors and indices by reference. Keep their values
        unchanged from the forward pass until backward() finishes. Run a
        fresh forward pass after each optimizer step.
        """
        if self.data.size != 1:
            raise ValueError(f"loss must be a single value, got {self.data.shape}")

        grads: dict[Tensor, Array] = {self: np.ones_like(self.data)}
        for tensor in self._outputs_first():
            grad = grads.pop(tensor)
            op = tensor._op
            if op is None:
                # Temporary gradients may share memory. Each leaf needs its own array.
                if tensor.grad is None:
                    tensor.grad = grad.copy()
                else:
                    tensor.grad = np.asarray(tensor.grad + grad)
                continue
            for source, g in zip(op.inputs, op.grad_fn(grad), strict=True):
                g = _unbroadcast(g, source.shape)
                # A tensor used more than once gets the sum of its gradients.
                if source in grads:
                    g = grads[source] + g
                grads[source] = np.asarray(g)  # Keep scalars as 0-D arrays for einops.

    def _outputs_first(self) -> Iterator[Tensor]:
        """Reverse depth-first postorder so each result precedes its inputs."""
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


def rearrange(tensor: Tensor, pattern: str, **axes_lengths: int) -> Tensor:
    """Split, combine or reorder axes, e.g. rearrange(x, "b t (h d) -> b h t d", h=4)."""
    return einops.array_api.rearrange(tensor, pattern, **axes_lengths)


def repeat(tensor: Tensor, pattern: str, **axes_lengths: int) -> Tensor:
    """Repeat values along new axes, e.g. repeat(x, "h d -> (h copies) d", copies=2)."""
    return einops.array_api.repeat(tensor, pattern, **axes_lengths)


def reduce(
    tensor: Tensor, pattern: str, reduction: Literal["sum", "mean"], **axes_lengths: int
) -> Tensor:
    """Sum or average the omitted axes. Use 1 to retain a singleton dimension."""
    if reduction not in ("sum", "mean"):
        raise ValueError("minigrad supports only sum and mean reductions")
    return einops.array_api.reduce(tensor, pattern, reduction, **axes_lengths)


def einsum(a: Tensor, b: Tensor, pattern: str) -> Tensor:
    """Contract two tensors with named axes, as in nn.Linear.

    For a's gradient, swap its axes with the output's. For "i k, k j -> i j",
    apply "i j, k j -> i k" to the incoming gradient and b.

    Use each axis name in at least two terms and at most once per term.
    Violations may surface only in backward(). If used, ... must lead
    all three terms. Size-1 axes broadcast even when contracted.
    """
    pattern = pattern.replace("…", "...")
    inputs, out = pattern.split("->")
    axes_a, axes_b = inputs.split(",")
    terms = (axes_a, axes_b, out)
    if "..." in pattern and not all(t.lstrip().startswith("...") for t in terms):
        raise ValueError("Name all axes or start each einsum term with ...")

    vjp: _GradFn = lambda g: (
        einops.einsum(g, b.data, f"{out}, {axes_b} -> {axes_a}"),
        einops.einsum(g, a.data, f"{out}, {axes_a} -> {axes_b}"),
    )
    op = _Operation("einsum", (a, b), vjp)
    return Tensor(einops.einsum(a.data, b.data, pattern), op)


def _unbroadcast(grad: Array, shape: tuple[int, ...]) -> Array:
    """Restore an input's shape by summing broadcast axes and expanding reduced ones.

    For an input broadcast from (2, 1) to (4, 2, 3), sum over the added
    leading axis to get (2, 3), then over the last axis to recover (2, 1).
    """
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis in range(-grad.ndim, 0):
        if shape[axis] == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    # A reduction or einsum can leave a singleton axis to expand back to full size.
    return np.broadcast_to(grad, shape)
