"""A fully connected classifier with one output logit per class."""

from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from .nn import Linear
from .tensor import Tensor


class MLP:
    """Linear layers with ReLU between them.

    Sizes [2, 16, 3] give two input features, 16 hidden units and three logits.
    """

    def __init__(self, sizes: Sequence[int], rng: np.random.Generator) -> None:
        if len(sizes) < 2 or any(size <= 0 for size in sizes):
            raise ValueError("Provide at least an input and output size, all positive")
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

    def parameters(self) -> list[Tensor]:
        return [p for layer in self.layers for p in layer.parameters()]
