"""Optimizers update model parameters using their accumulated gradients."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

from .tensor import Tensor


class Optimizer(ABC):
    """Update the parameters supplied at construction.

    The optimizer consumes the iterable once and keeps references to the tensors.
    Finish assembling the model and tying weights before creating the optimizer.
    Rebuild it if you add, remove, or replace parameters.
    """

    def __init__(self, parameters: Iterable[Tensor], learning_rate: float) -> None:
        # A shared tensor collects gradients from every use. Update it once.
        self.parameters = list(dict.fromkeys(parameters))
        self.learning_rate = learning_rate

    def zero_grad(self) -> None:
        """Clear parameter gradients before the next batch.

        If you split N examples across several backward passes, clear once
        at the start. For each group of n examples with mean loss L, call
        (L * Tensor(n / N)).backward() so all examples carry equal weight.
        """
        for p in self.parameters:
            p.grad = None

    @abstractmethod
    def step(self) -> None:
        """Update parameters using their accumulated gradients."""


class SGD(Optimizer):
    """Stochastic gradient descent."""

    def step(self) -> None:
        """Subtract learning_rate * grad from each parameter that has a gradient."""
        for p in self.parameters:
            if p.grad is not None:
                p.data -= self.learning_rate * p.grad


class Adam(Optimizer):
    """Scale each update using moving averages of gradients and their squares."""

    def __init__(
        self, parameters: Iterable[Tensor], learning_rate: float = 0.001
    ) -> None:
        super().__init__(parameters, learning_rate)
        self._state = {
            p: (0, np.zeros_like(p.data), np.zeros_like(p.data))
            for p in self.parameters
        }

    def step(self) -> None:
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for p in self.parameters:
            g = p.grad
            if g is None:
                continue
            # Each parameter counts only the steps that supplied a gradient.
            t, m, v = self._state[p]
            t += 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g**2
            self._state[p] = t, m, v

            # Correct for starting both averages at zero.
            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            p.data -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
