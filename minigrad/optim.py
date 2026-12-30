"""Optimizers update model parameters using their accumulated gradients."""

from collections.abc import Iterable

from .tensor import Tensor


class SGD:
    """SGD only needs the parameters and their gradients. You can swap in
    another optimizer such as Adam without changing the layers.
    """

    def __init__(self, parameters: Iterable[Tensor], learning_rate: float) -> None:
        # A shared tensor collects gradients from every use. Update it once.
        self.parameters = list(dict.fromkeys(parameters))
        self.learning_rate = learning_rate

    def zero_grad(self) -> None:
        """Clear accumulated gradients once per optimizer step.

        To split one batch across several backward passes, scale each microbatch's
        mean loss by its share of the examples before calling backward().
        """
        for p in self.parameters:
            p.grad = None

    def step(self) -> None:
        for p in self.parameters:
            if p.grad is not None:
                p.data -= self.learning_rate * p.grad
