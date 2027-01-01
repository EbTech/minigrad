"""Check tensor gradients by hand and with finite differences."""

import unittest

import numpy as np

from minigrad import Tensor, einsum, no_grad, rearrange, reduce, repeat
from minigrad.tensor import Array
from tests.gradcheck import check_grad, gradient


class TestTensor(unittest.TestCase):
    def test_repr_shows_shape_and_operation(self) -> None:
        x = Tensor([1.0, 2.0])
        self.assertIn("shape=(2,), op=None", repr(x))
        self.assertIn("shape=(), op='sum'", repr(x.sum()))

    def test_backward_requires_one_value(self) -> None:
        with self.assertRaises(ValueError):
            Tensor([1.0, 2.0]).backward()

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

    def test_shared_gradient_accumulation(self) -> None:
        """Adding a second contribution to x must leave y's gradient unchanged."""
        x, y = Tensor([1.0, 2.0]), Tensor([3.0, 4.0])
        z = x + y + x
        (z * Tensor([2.0, -3.0])).sum().backward()
        np.testing.assert_array_equal(gradient(x), [4.0, -6.0])
        np.testing.assert_array_equal(gradient(y), [2.0, -3.0])

    def test_no_grad_is_scoped(self) -> None:
        x = Tensor(2.0)
        with no_grad():
            with no_grad():
                y = x * x
            z = y + x
        self.assertEqual(z.data.item(), 6.0)
        # Outside the block, y and z contribute as constants with respect to x.
        (x * z + y).backward()
        self.assertEqual(gradient(x).item(), 6.0)

    def test_check_grad_catches_a_broken_path(self) -> None:
        """Wrapping x.data in a new tensor loses the second path back to x."""
        x, y = Tensor(2.0), Tensor(3.0)
        (x * y).backward()
        with self.assertRaisesRegex(AssertionError, "Gradient for input 0"):
            check_grad(lambda: x * y + Tensor(x.data), x)
        self.assertEqual(gradient(x).item(), 3.0)
        self.assertEqual(gradient(y).item(), 2.0)

    def test_broadcast_product(self) -> None:
        """Each input broadcasts over a different axis and x contributes twice."""
        x = Tensor([[1.0], [-2.0]])
        y = Tensor([0.5, 1.0, 3.0])
        check_grad(lambda: (x * y + x).mean(), x, y)

    def test_relu_uses_zero_gradient_at_zero(self) -> None:
        x = Tensor([-1.0, 0.0, 1.0])
        x.relu().sum().backward()
        np.testing.assert_array_equal(gradient(x), [0.0, 0.0, 1.0])

    def test_unbroadcast(self) -> None:
        """Sum over added leading axes and any stretched singleton axes."""
        g = np.arange(24, dtype=np.float64).reshape(4, 2, 3)
        for shape, expected in (
            ((3,), g.sum(axis=(0, 1))),
            ((2, 1), g.sum(axis=(0, 2))[:, None]),
            ((), g.sum()),
        ):
            with self.subTest(shape=shape):
                x = Tensor(np.ones(shape))
                (x.broadcast_to(g.shape) * Tensor(g)).sum().backward()
                np.testing.assert_array_equal(gradient(x), expected, strict=True)

    def test_empty_batch(self) -> None:
        x = Tensor(np.empty((0, 4)))
        reduce(x, "b c -> b", "mean").sum().backward()
        self.assertEqual(gradient(x).shape, (0, 4))

    def test_axis_reductions(self) -> None:
        x = Tensor(np.arange(24).reshape(2, 3, 4))
        y = x.mean(axis=(0, -1), keepdims=True)
        np.testing.assert_allclose(y.data, x.data.mean(axis=(0, -1), keepdims=True))
        y.sum(axis=1).backward()
        np.testing.assert_allclose(gradient(x), np.full(x.shape, 1 / 8))

    def test_inverse_permutation(self) -> None:
        """A three-cycle needs a different permutation on the way back."""
        x = Tensor(np.arange(24).reshape(2, 3, 4))
        weights = np.arange(24.0).reshape(3, 4, 2)
        (x.permute_dims((1, -1, 0)) * Tensor(weights)).sum().backward()
        np.testing.assert_array_equal(gradient(x), weights.transpose(2, 0, 1))

    def test_repeated_indices(self) -> None:
        """Selecting a value twice contributes twice to its gradient."""
        x = Tensor([2.0, 3.0, 5.0])
        x[np.array([2, 0, 2])].mean().backward()
        np.testing.assert_allclose(gradient(x), [1 / 3, 0, 2 / 3])

    def test_mixed_indices(self) -> None:
        """Pick one row and count both contributions to its last column."""
        columns = np.array([2, 0, 2], dtype=np.intp)
        for row in (1, np.int64(1)):
            with self.subTest(row=row):
                x = Tensor(np.arange(6).reshape(2, 3))
                selected = x[row, columns]
                np.testing.assert_array_equal(selected.data, [5, 3, 5])
                (selected * Tensor([1, 2, 3])).sum().backward()
                np.testing.assert_array_equal(gradient(x), [[0, 0, 0], [2, 0, 4]])

    def test_log_softmax(self) -> None:
        """The two rows have probabilities [1/2, 1/2] and [1, 0] to machine precision."""
        x = Tensor([[1e20, 1e20], [1000.0, -1000.0]])
        log_p = x.log_softmax()
        np.testing.assert_allclose(log_p.data, [[-np.log(2), -np.log(2)], [0, -2000]])

        weights = Tensor([[1.0, 3.0], [4.0, 2.0]])
        (weights * log_p).mean().backward()
        # Subtract each row's total weight times its probabilities, then divide by 4.
        np.testing.assert_allclose(gradient(x), np.array([[-1, 1], [-2, 2]]) / 4)


class TestEinops(unittest.TestCase):
    def test_split_attention_heads(self) -> None:
        """Split channels into heads, then move the head axis before time."""
        x = Tensor(np.arange(24).reshape(2, 3, 4))
        heads = rearrange(x, "b t (h d) -> b h t d", h=2)
        expected = x.data.reshape(2, 3, 2, 2).swapaxes(1, 2)
        np.testing.assert_array_equal(heads.data, expected)

        weights = np.arange(24.0).reshape(2, 2, 3, 2)
        (heads * Tensor(weights)).sum().backward()
        np.testing.assert_array_equal(
            gradient(x), weights.swapaxes(1, 2).reshape(x.shape)
        )

    def test_center_each_token(self) -> None:
        """A trailing singleton keeps the mean broadcastable over features."""
        x = Tensor(np.arange(24).reshape(2, 3, 4))
        centered = x - reduce(x, "... features -> ... 1", "mean")
        expected = x.data - x.data.mean(axis=-1, keepdims=True)
        np.testing.assert_allclose(centered.data, expected)
        # Since centered sums to zero per token, sum(centered * x) = sum(centered**2).
        (centered * x).sum().backward()
        np.testing.assert_allclose(gradient(x), 2 * expected)

    def test_sum_and_reorder(self) -> None:
        x = Tensor(np.arange(24).reshape(2, 3, 4))
        totals = reduce(x, "b t c -> c b", "sum")
        np.testing.assert_array_equal(totals.data, x.data.sum(axis=1).T)
        weights = np.arange(8.0).reshape(4, 2)
        (totals * Tensor(weights)).sum().backward()
        expected = np.broadcast_to(weights.T[:, None, :], x.shape)
        np.testing.assert_array_equal(gradient(x), expected)

    def test_grouped_mean(self) -> None:
        x = Tensor([1.0, 3.0, 7.0, 9.0])
        means = reduce(x, "(group width) -> group", "mean", width=2)
        np.testing.assert_array_equal(means.data, [2.0, 8.0])
        (means * Tensor([2.0, 6.0])).sum().backward()
        np.testing.assert_array_equal(gradient(x), [1.0, 1.0, 3.0, 3.0])

    def test_repeat_heads(self) -> None:
        """Each original head gets the sum of its copies' gradients."""
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        heads = repeat(x, "head d -> (head copies) d", copies=3)
        np.testing.assert_array_equal(heads.data, np.repeat(x.data, 3, axis=0))
        weights = np.arange(12.0).reshape(6, 2)
        (heads * Tensor(weights)).sum().backward()
        expected = weights.reshape(2, 3, 2).sum(axis=1)
        np.testing.assert_array_equal(gradient(x), expected)

    def test_einsum_gradients(self) -> None:
        """Unequal output weights expose axis swaps that a plain sum could hide."""
        rng = np.random.default_rng(0)

        def check(pattern: str, a: Array, b: Array, expected: Array) -> None:
            with self.subTest(pattern=pattern):
                x, y = Tensor(a), Tensor(b)
                np.testing.assert_allclose(einsum(x, y, pattern).data, expected)
                weights = Tensor(rng.normal(size=expected.shape))
                check_grad(lambda: (einsum(x, y, pattern) * weights).sum(), x, y)

        a, b = rng.normal(size=(2, 3)), rng.normal(size=(3, 4))
        check("i k, k j -> i j", a, b, a @ b)
        check("k i, j k -> j i", a.T, b.T, (a @ b).T)
        check("i, j -> i j", a[0], b[0], np.outer(a[0], b[0]))

        # Identical output shapes can hide a broadcast along the wrong axis.
        b = rng.normal(size=(2, 2, 3))
        check("i j, i k j -> i k j", a, b, a[:, None, :] * b)
        check("... i j, ... i j -> ... i j", a, b, a * b)

        # Broadcast a singleton batch axis on the left and a missing one on the right.
        a, b = rng.normal(size=(2, 1, 2, 3)), rng.normal(size=(3, 3, 2))
        check("... i k, ... k j -> ... i j", a, b, a @ b)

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

    def test_einsum_rejects_nonleading_ellipsis(self) -> None:
        x = Tensor(np.ones((2, 3)))
        y = Tensor(np.arange(12).reshape(2, 2, 3))
        for pattern in ("i ... j, i ... j -> i ... j", "i … j, i … j -> i … j"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                einsum(x, y, pattern)
