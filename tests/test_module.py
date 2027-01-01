"""Check shared parameters and weight files."""

import unittest
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from minigrad import Module, Parameter, Tensor
from minigrad.mlp import MLP
from minigrad.nn import Linear


class TestModule(unittest.TestCase):
    def test_discovery_skips_plain_tensors(self) -> None:
        class Model(Module):
            def __init__(self) -> None:
                self.layer = Linear(2, 1, np.random.default_rng(0))
                self.scales = (Tensor(1.0), Parameter(2.0))
                self.cached = self.scales[0] * self.scales[1]

        model = Model()
        model.cached.backward()
        self.assertIsNotNone(model.scales[0].grad)
        self.assertEqual(
            list(model.named_parameters()),
            [
                ("layer.weights", model.layer.weights),
                ("layer.bias", model.layer.bias),
                ("scales.1", model.scales[1]),
            ],
        )

    def test_shared_weights_have_one_name(self) -> None:
        model = MLP([2, 2, 2], np.random.default_rng(0))
        first, last = model.layers
        last.weights = first.weights
        expected = [
            ("layers.0.weights", first.weights),
            ("layers.0.bias", first.bias),
            ("layers.1.bias", last.bias),
        ]
        self.assertEqual(list(model.named_parameters()), expected)
        self.assertEqual(list(model.parameters()), [p for _, p in expected])

    def test_load_into_fresh_mlp(self) -> None:
        rng = np.random.default_rng(0)
        source = MLP([2, 3, 2], rng)
        source.layers[1].bias.data[:] = [0.5, -0.5]
        target = MLP([2, 3, 2], rng)
        # Loading must preserve both the parameter objects and their backing arrays.
        arrays = {p: p.data for p in target.parameters()}
        x = Tensor([[1.0, -1.0]])
        target(x).sum().backward()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            source.save_weights(path)
            target.load_weights(path)

        self.assertEqual(list(target.parameters()), list(arrays))
        for p, original in zip(arrays, source.parameters(), strict=True):
            self.assertIs(p.data, arrays[p])
            self.assertIsNone(p.grad)
            np.testing.assert_array_equal(p.data, original.data)
        np.testing.assert_array_equal(target(x).data, source(x).data)

    def test_ambiguous_names_fail_before_overwriting_weights(self) -> None:
        class Ambiguous(Module):
            def _members(self) -> Iterator[tuple[str, Tensor]]:
                yield "x", Tensor(1.0)
                yield "x.npy", Tensor(2.0)  # Also the filename NumPy uses for x.

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            path.write_bytes(b"original")
            with self.assertRaisesRegex(ValueError, r"x\.npy"):
                Ambiguous().save_weights(path)
            self.assertEqual(path.read_bytes(), b"original")

    def test_invalid_bias_leaves_weights_unchanged(self) -> None:
        layer = Linear(2, 3, np.random.default_rng(0))
        before = layer.weights.data.copy()
        weights = np.zeros_like(before)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "layer.npz"
            for invalid in (
                {"b": np.zeros(3)},
                {"bias": np.zeros((1, 3))},
                {"bias": np.arange(3)},
            ):
                np.savez(path, allow_pickle=False, weights=weights, **invalid)
                with self.assertRaises(ValueError):
                    layer.load_weights(path)
                np.testing.assert_array_equal(layer.weights.data, before)
