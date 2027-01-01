"""Check the classifier against independent NumPy calculations and train it."""

import unittest
from unittest.mock import patch

import numpy as np
from jaxtyping import TypeCheckError
from pydantic import ValidationError

from minigrad import Tensor
from minigrad.mlp import MLP
from minigrad.nn import Linear, cross_entropy
from minigrad.optim import SGD, Adam
from tests.gradcheck import check_grad, gradient
from train_mlp import ExperimentConfig, demo_data, train


class TestMLP(unittest.TestCase):
    def test_invalid_layer_sizes(self) -> None:
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            MLP([2], rng)
        for d_in, d_out in ((0, 2), (2, 0), (-1, 2)):
            with self.subTest(d_in=d_in, d_out=d_out), self.assertRaises(ValueError):
                Linear(d_in, d_out, rng)

    def test_linear_rejects_broadcasting_the_input_width(self) -> None:
        layer = Linear(2, 3, np.random.default_rng(0))
        with self.assertRaises(TypeCheckError):
            layer(Tensor([[1.0]]))

    def test_parameter_names_and_shapes(self) -> None:
        model = MLP([2, 16, 3], np.random.default_rng(0))
        expected = [
            ("layers.0.weights", (16, 2)),
            ("layers.0.bias", (16,)),
            ("layers.1.weights", (3, 16)),
            ("layers.1.bias", (3,)),
        ]
        actual = [(name, p.shape) for name, p in model.named_parameters()]
        self.assertEqual(actual, expected)

    def test_parameter_gradients(self) -> None:
        """Compare every weight and bias gradient with centered differences."""
        x, y = demo_data()
        model = MLP([2, 16, 3], np.random.default_rng(0))
        first, last = model.layers
        params = [first.weights, first.bias, last.weights, last.bias]
        self.assertEqual(list(model.parameters()), params)

        def reference_loss() -> float:
            hidden = np.maximum(0, x @ first.weights.data.T + first.bias.data)
            logits = hidden @ last.weights.data.T + last.bias.data
            scores = np.exp(logits)
            p = scores / scores.sum(axis=1, keepdims=True)
            return float(-np.log(p[np.arange(len(y)), y]).mean())

        check_grad(
            lambda: cross_entropy(model(Tensor(x)), y).mean(),
            *params,
            reference=reference_loss,
        )

    def test_shared_layer(self) -> None:
        """Both calls contribute gradients, then SGD updates each parameter once."""
        model = MLP([1, 1, 1], np.random.default_rng(0))
        layer = model.layers[0]
        model.layers[1] = layer
        layer.weights.data.fill(2.0)
        self.assertEqual(list(model.parameters()), [layer.weights, layer.bias])
        optimizer = SGD(model.parameters(), learning_rate=0.1)

        # At w=2 and b=0, ReLU passes 3w + b through unchanged.
        # Locally y = w * (3w + b) + b, so dy/dw = 12 and dy/db = 3.
        model(Tensor([[3.0]])).backward()
        optimizer.step()
        np.testing.assert_allclose(layer.weights.data, [[0.8]])
        np.testing.assert_allclose(layer.bias.data, [-0.3])
        optimizer.zero_grad()
        self.assertIsNone(layer.weights.grad)
        self.assertIsNone(layer.bias.grad)


class TestCrossEntropy(unittest.TestCase):
    def test_single_example(self) -> None:
        logits = Tensor([0.0, 0.0])
        loss = cross_entropy(logits, np.array(1))
        self.assertEqual(loss.shape, ())
        loss.backward()
        np.testing.assert_allclose(gradient(logits), [0.5, -0.5])

    def test_extreme_logits(self) -> None:
        logits = Tensor([[1000.0, 0.0, -1000.0], [1e20, 1e20, 1e20]])
        losses = cross_entropy(logits, np.array([2, 0]))
        np.testing.assert_allclose(losses.data, [2000.0, np.log(3)], strict=True)
        losses.mean().backward()
        np.testing.assert_allclose(
            gradient(logits), [[0.5, 0, -0.5], [-1 / 3, 1 / 6, 1 / 6]]
        )

    def test_preserves_sample_alignment(self) -> None:
        logits = Tensor(np.random.default_rng(0).normal(size=(2, 3, 4)))
        y = np.array([[0, 2, 1], [1, 0, 3]])
        one_hot = np.eye(4)[y]
        # Distinct weights expose any permutation of the losses.
        weights = Tensor([[1, 0, 2], [3, 4, 5]])

        def reference_loss() -> float:
            scores = np.exp(logits.data)
            p = scores / scores.sum(axis=-1, keepdims=True)
            losses = -(one_hot * np.log(p)).sum(axis=-1)
            return float((losses * weights.data).sum())

        check_grad(
            lambda: (cross_entropy(logits, y) * weights).sum(),
            logits,
            reference=reference_loss,
        )
        # Matching sample counts alone cannot catch a swapped pair of axes.
        with self.assertRaises(TypeCheckError):
            cross_entropy(logits, y.T)

    def test_invalid_targets(self) -> None:
        logits = Tensor(np.zeros((2, 3)))
        for y in (np.array([[0], [1]]), np.array([0]), np.array([0.0, 1.0])):
            with self.subTest(targets=y), self.assertRaises(TypeCheckError):
                cross_entropy(logits, y)
        for y in (np.array([0, -1]), np.array([0, 3])):
            with self.subTest(targets=y), self.assertRaises(ValueError):
                cross_entropy(logits, y)
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.empty((0, 3))), np.array([], dtype=int))


class TestTraining(unittest.TestCase):
    def test_invalid_config(self) -> None:
        for invalid in (
            {"epochs": 0},
            {"batch_size": -1},
            {"batch_size": True},
            {"log_every": 0},
            {"hidden_sizes": (8, 0)},
            {"learning_rate": float("inf")},
            {"lr": 0.1},  # Misspelled field would silently leave the default in place.
        ):
            with self.subTest(config=invalid), self.assertRaises(ValidationError):
                ExperimentConfig.model_validate(invalid)

    def test_mismatched_samples_fail_before_training(self) -> None:
        x, y = demo_data()
        rng = np.random.default_rng(0)
        model = MLP([2, 3], rng)
        optimizer = SGD(model.parameters(), learning_rate=0.1)
        # Minibatch indexing alone would never visit the extra label.
        extra = np.append(y, 0)
        with patch.object(optimizer, "step") as step:
            with self.assertRaises(TypeCheckError):
                train(model, optimizer, x, extra, epochs=1, batch_size=2, rng=rng)
            step.assert_not_called()

    def test_accumulation_over_unequal_batches(self) -> None:
        """Weight each batch mean by its fraction of the six examples."""
        x, y = demo_data()
        model = MLP([2, 4, 3], np.random.default_rng(0))
        params = list(model.parameters())
        optimizer = SGD(params, learning_rate=0.1)

        cross_entropy(model(Tensor(x)), y).mean().backward()
        full = [gradient(p).copy() for p in params]
        optimizer.zero_grad()
        for batch in (slice(0, 4), slice(4, None)):
            loss = cross_entropy(model(Tensor(x[batch])), y[batch]).mean()
            (loss * Tensor(len(y[batch]) / len(y))).backward()

        for p, expected in zip(params, full, strict=True):
            np.testing.assert_allclose(gradient(p), expected, atol=1e-14)

    def test_two_sgd_steps(self) -> None:
        """Two identical samples make both minibatch updates easy to check."""
        rng = np.random.default_rng(0)
        model = MLP([1, 2], rng)
        (layer,) = model.layers
        layer.weights.data.fill(0.0)
        optimizer = SGD(model.parameters(), learning_rate=0.1)
        x = np.ones((2, 1))
        y = np.ones(2, dtype=np.intp)
        with patch("builtins.print"):
            train(model, optimizer, x, y, epochs=1, batch_size=1, rng=rng)

        # With x=1, weights and biases get the same updates. After step one,
        # logits are [-0.1, 0.1], so P(class 0) drops from 0.5 to 1/(1+exp(0.2)).
        change = 0.1 * (0.5 + 1 / (1 + np.exp(0.2)))
        expected = [-change, change]
        np.testing.assert_allclose(layer.weights.data[:, 0], expected)
        np.testing.assert_allclose(layer.bias.data, expected)

    def test_sgd_skips_unused_parameters(self) -> None:
        p, q = Tensor(1.0), Tensor(2.0)
        q.backward()
        SGD([p, q], learning_rate=0.5).step()
        self.assertEqual(p.data.item(), 1.0)
        self.assertEqual(q.data.item(), 1.5)

    def test_adam_counts_updates_per_parameter(self) -> None:
        p, q = Tensor(0.0), Tensor(0.0)
        optimizer = Adam([p, p, q], learning_rate=0.1)
        p.grad = np.array(2.0)
        optimizer.step()
        first = -0.1 * 2 / (2 + 1e-8)
        self.assertAlmostEqual(p.data.item(), first, places=12)
        self.assertEqual(q.data.item(), 0.0)

        p.grad = np.array(-1.0)
        q.grad = np.array(2.0)
        optimizer.step()
        # At step two, the previous and current gradients have weights beta and 1.
        mean = (0.9 * 2 - 1) / (0.9 + 1)
        mean_square = (0.999 * 4 + 1) / (0.999 + 1)
        expected = first - 0.1 * mean / (np.sqrt(mean_square) + 1e-8)
        self.assertAlmostEqual(p.data.item(), expected, places=12)
        self.assertAlmostEqual(q.data.item(), first, places=12)

    def test_training_traps_overflow_and_restores_numpy_settings(self) -> None:
        rng = np.random.default_rng(0)
        model = MLP([1, 2], rng)
        model.layers[0].weights.data.fill(0.0)
        # Equal logits give weight gradients of ±2. Only the SGD update overflows.
        x, y = np.array([[4.0]]), np.array([1])
        optimizer = SGD(model.parameters(), learning_rate=1e308)
        with np.errstate(over="ignore"):
            with self.assertRaisesRegex(FloatingPointError, "overflow"):
                train(model, optimizer, x, y, epochs=1, batch_size=1, rng=rng)
            self.assertEqual(np.geterr()["over"], "ignore")

    def test_training_with_partial_minibatches(self) -> None:
        """Six samples give one batch of four and one of two every epoch."""
        x, y = demo_data()
        for optimizer_type, learning_rate in ((SGD, 0.1), (Adam, 0.01)):
            with self.subTest(optimizer=optimizer_type.__name__):
                rng = np.random.default_rng(0)
                model = MLP([2, 16, 3], rng)
                optimizer = optimizer_type(model.parameters(), learning_rate)
                with (
                    patch("builtins.print"),
                    patch.object(optimizer, "step", wraps=optimizer.step) as step,
                ):
                    train(model, optimizer, x, y, epochs=50, batch_size=4, rng=rng)
                self.assertEqual(step.call_count, 100)
                np.testing.assert_array_equal(model(Tensor(x)).data.argmax(axis=1), y)
