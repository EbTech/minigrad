"""Check the classifier against independent NumPy calculations and train it."""

import unittest
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
from jaxtyping import TypeCheckError

from minigrad.mlp import MLP
from minigrad.nn import Linear, cross_entropy
from minigrad.optim import SGD
from minigrad.tensor import Array, Tensor
from train_mlp import demo_data, train


def numerical_gradient(values: Array, loss: Callable[[], float]) -> Array:
    """Estimate each derivative by nudging one parameter in both directions."""
    h = 1e-5
    gradient = np.empty_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + h
        plus = loss()
        values[index] = original - h
        minus = loss()
        values[index] = original
        gradient[index] = (plus - minus) / (2 * h)
    return gradient


class TestMLP(unittest.TestCase):
    def test_parameter_gradients(self) -> None:
        """Compare every weight and bias gradient with centered differences."""
        x, y = demo_data()
        model = MLP([2, 16, 3], np.random.default_rng(0))
        first, last = model.layers

        def reference_loss() -> float:
            hidden = np.maximum(0, x @ first.weights.data.T + first.bias.data)
            logits = hidden @ last.weights.data.T + last.bias.data
            scores = np.exp(logits)
            p = scores / scores.sum(axis=1, keepdims=True)
            return float(-np.log(p[np.arange(len(y)), y]).mean())

        loss = cross_entropy(model(Tensor(x)), y)
        self.assertAlmostEqual(loss.data.item(), reference_loss())
        loss.backward()
        for param in model.parameters():
            if param.grad is None:
                self.fail("Missing parameter gradient")
            expected = numerical_gradient(param.data, reference_loss)
            np.testing.assert_allclose(param.grad, expected, atol=1e-8)

    def test_shared_layer(self) -> None:
        """Both calls contribute gradients, then SGD updates each parameter once."""
        model = MLP([1, 1, 1], np.random.default_rng(0))
        layer = model.layers[0]
        model.layers[1] = layer
        layer.weights.data.fill(2.0)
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

    def test_cross_entropy_extremes(self) -> None:
        logits = Tensor([[1000.0, 0.0, -1000.0], [1e20, 1e20, 1e20]])
        loss = cross_entropy(logits, np.array([2, 0]))
        self.assertAlmostEqual(loss.data.item(), (2000 + np.log(3)) / 2)
        loss.backward()
        if logits.grad is None:
            self.fail("Missing logit gradient")
        np.testing.assert_allclose(
            logits.grad, [[0.5, 0, -0.5], [-1 / 3, 1 / 6, 1 / 6]]
        )

    def test_shapes_and_labels(self) -> None:
        layer = Linear(2, 3, np.random.default_rng(0))
        with self.assertRaises(TypeCheckError):
            layer(Tensor([[1.0]]))
        logits = Tensor(np.zeros((2, 3)))
        for y in (np.array([[0], [1]]), np.array([0]), np.array([0.0, 1.0])):
            with self.assertRaises(TypeCheckError):
                cross_entropy(logits, y)
        for y in (np.array([0, -1]), np.array([0, 3])):
            with self.assertRaises(ValueError):
                cross_entropy(logits, y)
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.empty((0, 3))), np.array([], dtype=int))

    def test_training_with_partial_minibatches(self) -> None:
        """Six samples give one batch of four and one of two every epoch."""
        x, y = demo_data()
        rng = np.random.default_rng(0)
        model = MLP([2, 16, 3], rng)
        optimizer = SGD(model.parameters(), learning_rate=0.1)
        with (
            patch("builtins.print"),
            patch.object(optimizer, "step", wraps=optimizer.step) as step,
        ):
            train(model, optimizer, x, y, epochs=50, batch_size=4, rng=rng)
        self.assertEqual(step.call_count, 100)
        np.testing.assert_array_equal(model(Tensor(x)).data.argmax(axis=1), y)
