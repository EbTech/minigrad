"""Small examples whose gradients can be checked by hand."""

import unittest

import numpy as np

from minigrad.tensor import Array, Tensor, einsum, unbroadcast


def gradient(tensor: Tensor) -> Array:
    if tensor.grad is None:
        raise AssertionError(f"Missing gradient for {tensor}")
    return tensor.grad


class TestTensor(unittest.TestCase):
    def test_shared_intermediate(self) -> None:
        """Both branches contribute before the square passes its gradient on."""
        x = Tensor(2.0)
        square = x * x
        loss = (square + x) * (square - x)
        loss.backward()
        # d(x^4 - x^2)/dx = 4x^3 - 2x
        self.assertEqual(gradient(x).item(), 28.0)
        self.assertIsNone(square.grad)

    def test_scalar_accumulation(self) -> None:
        x = Tensor(3.0)
        (-x).backward()
        (-x).backward()
        grad = gradient(x)
        self.assertIsInstance(grad, np.ndarray)
        self.assertEqual(grad.shape, ())
        self.assertEqual(grad.item(), -2.0)

    def test_independent_leaf_gradients(self) -> None:
        x, y = Tensor([1.0, 2.0]), Tensor([3.0, 4.0])
        (x + y).mean().backward()
        gradient(x).fill(0)
        np.testing.assert_array_equal(gradient(y), [0.5, 0.5])

    def test_unbroadcast(self) -> None:
        """Sum over added leading axes and any stretched singleton axes."""
        g = np.arange(24, dtype=np.float64).reshape(4, 2, 3)
        np.testing.assert_array_equal(unbroadcast(g, (3,)), g.sum(axis=(0, 1)))
        np.testing.assert_array_equal(
            unbroadcast(g, (2, 1)), g.sum(axis=(0, 2))[:, None]
        )
        np.testing.assert_array_equal(unbroadcast(g, ()), g.sum())

    def test_repeated_indices(self) -> None:
        """Selecting a value twice contributes twice to its gradient."""
        x = Tensor([2.0, 3.0, 5.0])
        x[np.array([2, 0, 2])].mean().backward()
        np.testing.assert_allclose(gradient(x), [1 / 3, 0, 2 / 3])

    def test_shared_dot_product(self) -> None:
        x, w = Tensor([2.0, 3.0]), Tensor([1.0, 4.0])
        score = einsum(x, w, "i, i ->")
        (score + score).backward()
        np.testing.assert_array_equal(gradient(x), 2 * w.data)
        np.testing.assert_array_equal(gradient(w), 2 * x.data)

    def test_broadcast_contraction(self) -> None:
        """Summing all pairwise products gives sum(row) * sum(column)."""
        row = Tensor([[1.0, 2.0, 3.0]])
        column = Tensor([[4.0], [5.0]])
        total = einsum(row, column, "i j, i j ->")
        self.assertEqual(total.data.item(), 54.0)
        total.backward()
        np.testing.assert_array_equal(gradient(row), [[9.0, 9.0, 9.0]])
        np.testing.assert_array_equal(gradient(column), [[6.0], [6.0]])

    def test_log_softmax(self) -> None:
        """The two rows have probabilities [1/2, 1/2] and [1, 0] to machine precision."""
        x = Tensor([[1e20, 1e20], [1000.0, -1000.0]])
        log_p = x.log_softmax()
        np.testing.assert_allclose(log_p.data, [[-np.log(2), -np.log(2)], [0, -2000]])

        weights = Tensor([[1.0, 3.0], [4.0, 2.0]])
        (weights * log_p).mean().backward()
        # Subtract each row's total weight times its probabilities, then divide by 4.
        np.testing.assert_allclose(gradient(x), np.array([[-1, 1], [-2, 2]]) / 4)
