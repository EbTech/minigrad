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


class TestWeightFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(self.enterContext(TemporaryDirectory())) / "model.npz"

    def test_load_into_fresh_mlp(self) -> None:
        rng = np.random.default_rng(0)
        source = MLP([2, 3, 2], rng)
        source.layers[1].bias.data[:] = [0.5, -0.5]
        target = MLP([2, 3, 2], rng)
        # Loading must preserve both the parameter objects and their backing arrays.
        arrays = {p: p.data for p in target.parameters()}
        x = Tensor([[1.0, -1.0]])
        target(x).sum().backward()

        source.save_weights(self.path)
        target.load_weights(self.path)

        self.assertEqual(list(target.parameters()), list(arrays))
        for p, original in zip(arrays, source.parameters(), strict=True):
            self.assertIs(p.data, arrays[p])
            self.assertIsNone(p.grad)
            np.testing.assert_array_equal(p.data, original.data)
        np.testing.assert_array_equal(target(x).data, source(x).data)

    def test_invalid_names_preserve_existing_file(self) -> None:
        class Ambiguous(Module):
            def __init__(self, name: str) -> None:
                self.name = name

            def _members(self) -> Iterator[tuple[str, Tensor]]:
                yield "x", Tensor(1.0)
                yield self.name, Tensor(2.0)

        # NumPy stores x as x.npy and reserves two keyword arguments.
        self.path.write_bytes(b"original")
        for name in ("x", "x.npy", "file", "allow_pickle"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as error:
                    Ambiguous(name).save_weights(self.path)
                self.assertIn(name, str(error.exception))
                self.assertEqual(self.path.read_bytes(), b"original")

    def test_invalid_bias_leaves_weights_unchanged(self) -> None:
        layer = Linear(2, 3, np.random.default_rng(0))
        before = layer.weights.data.copy()
        weights = np.zeros_like(before)
        for invalid in (
            {"b": np.zeros(3)},
            {"bias": np.zeros((1, 3))},
            {"bias": np.arange(3)},
        ):
            with self.subTest(invalid=invalid):
                np.savez(self.path, allow_pickle=False, weights=weights, **invalid)
                with self.assertRaises(ValueError):
                    layer.load_weights(self.path)
                np.testing.assert_array_equal(layer.weights.data, before)

    def test_read_only_bias_prevents_partial_load(self) -> None:
        layer = Linear(2, 3, np.random.default_rng(0))
        layer.save_weights(self.path)
        layer.weights.data.fill(0.0)
        layer.bias.data.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "read-only"):
            layer.load_weights(self.path)
        np.testing.assert_array_equal(layer.weights.data, 0.0)
