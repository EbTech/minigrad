"""Optimizers update model parameters using their accumulated gradients."""

from collections.abc import Iterable

from .tensor import Tensor


class SGD:
    """Stochastic gradient descent updates each parameter using its gradient."""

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

    def step(self) -> None:
        """Subtract learning_rate * grad from each parameter that has a gradient."""
        for p in self.parameters:
            if p.grad is not None:
                p.data -= self.learning_rate * p.grad
