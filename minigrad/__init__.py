"""Small neural networks built on NumPy and reverse-mode autodiff."""

from .tensor import Tensor, einsum, rearrange, reduce, repeat

__all__ = ["Tensor", "einsum", "rearrange", "reduce", "repeat"]
