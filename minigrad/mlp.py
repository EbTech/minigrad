"""A fully connected classifier with one output logit per class."""

from collections.abc import Iterator, Sequence
from itertools import pairwise

import numpy as np

from .module import Module
from .nn import Linear
from .tensor import Tensor


class MLP(Module):
    """Linear layers with ReLU between them.

    Sizes [2, 16, 3] give two input features, 16 hidden units and three logits.
    """

    def __init__(self, sizes: Sequence[int], rng: np.random.Generator) -> None:
        if len(sizes) < 2:
            raise ValueError("MLP requires at least an input and an output size")
        self.d_in = sizes[0]
        self.layers = [Linear(d_in, d_out, rng) for d_in, d_out in pairwise(sizes)]

    def __repr__(self) -> str:
        layers = " -> ReLU -> ".join(map(repr, self.layers))
        return f"MLP({layers})"

    def __call__(self, x: Tensor) -> Tensor:
        *hidden, last = self.layers
        for layer in hidden:
            x = layer(x).relu()
        return last(x)

    def _members(self) -> Iterator[tuple[str, Linear]]:
        for i, layer in enumerate(self.layers):
            yield f"layers.{i}", layer
