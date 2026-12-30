"""Small neural networks built on NumPy and reverse-mode autodiff."""

from .tensor import Tensor, einsum

__all__ = ["Tensor", "einsum"]
