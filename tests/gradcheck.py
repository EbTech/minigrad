"""Compare backpropagation with centered finite differences on small inputs."""

from collections.abc import Callable

import numpy as np

from minigrad import Tensor, no_grad
from minigrad.tensor import Array


def gradient(tensor: Tensor) -> Array:
    """Return a leaf's gradient or fail the test if backward missed it."""
    if tensor.grad is None:
        raise AssertionError(f"Missing gradient for {tensor}")
    return tensor.grad


@no_grad()
def _numerical_gradient(values: Array, loss: Callable[[], float]) -> Array:
    """Estimate each partial derivative while holding the other entries fixed."""
    h = 1e-5
    estimate = np.empty_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        try:
            values[index] = original + h
            plus = loss()
            values[index] = original - h
            minus = loss()
        finally:
            values[index] = original
        estimate[index] = (plus - minus) / (2 * h)
    return estimate


def check_grad(
    loss: Callable[[], Tensor],
    *leaves: Tensor,
    reference: Callable[[], float] | None = None,
) -> None:
    """Check a deterministic scalar loss at a smooth point.

    Rebuild the loss on each call, e.g. check_grad(lambda: (x * x).mean(), x).
    Pass a separate reference to check the forward value and use that
    function for the finite differences.
    """
    if not leaves:
        raise ValueError("Specify at least one tensor to check")

    def value() -> float:
        return loss().data.item() if reference is None else reference()

    result = loss()
    if reference is not None:
        np.testing.assert_allclose(result.data.item(), reference(), equal_nan=False)

    # Backward also touches leaves the caller didn't ask us to check.
    saved = {t: t.grad for t in result._outputs_first()}
    try:
        for tensor in saved:
            tensor.grad = None
        result.backward()
        for i, leaf in enumerate(leaves):
            if leaf not in saved or leaf.grad is None:
                raise AssertionError(f"Missing gradient for input {i}")
            expected = _numerical_gradient(leaf.data, value)
            np.testing.assert_allclose(
                leaf.grad,
                expected,
                atol=1e-8,
                strict=True,
                equal_nan=False,
                err_msg=f"Gradient for input {i}",
            )
    finally:
        for tensor, grad in saved.items():
            tensor.grad = grad
