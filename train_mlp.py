"""Train a small MLP to classify six points in the plane."""

import numpy as np
from beartype import beartype
from jaxtyping import Float64, Integer, jaxtyped
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt

from minigrad import Tensor, no_grad
from minigrad.mlp import MLP
from minigrad.nn import cross_entropy
from minigrad.optim import SGD, Optimizer
from minigrad.tensor import Array, Indices


class ExperimentConfig(BaseModel):
    """Validate the hyperparameters once, before creating the model or optimizer."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
    )

    seed: NonNegativeInt = 0
    hidden_sizes: tuple[PositiveInt, ...] = (16,)
    learning_rate: PositiveFloat = 0.1
    epochs: PositiveInt = 1000
    batch_size: PositiveInt = 2
    log_every: PositiveInt = 100


# The leading space in " samples" keeps Ruff from reading it as a type name.
def demo_data() -> tuple[Float64[Array, "samples 2"], Integer[Indices, " samples"]]:
    # Each opposite pair shares a class. All three pairs have the same midpoint,
    # so a linear classifier cannot separate them.
    x = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, -1]], dtype=np.float64)
    y = np.array([0, 1, 0, 1, 2, 2])
    return x, y


@np.errstate(over="raise", invalid="raise", divide="raise")
@jaxtyped(typechecker=beartype)
def train(
    model: MLP,
    optimizer: Optimizer,
    x: Float64[Array, "samples {model.d_in}"],
    y: Integer[Indices, " samples"],
    *,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    log_every: int = 100,
) -> None:
    """Build a fresh computation graph for each minibatch and take one optimizer step."""
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            indices = order[start : start + batch_size]
            logits = model(Tensor(x[indices]))
            loss = cross_entropy(logits, y[indices]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch in (1, epochs) or epoch % log_every == 0:
            with no_grad():
                loss = cross_entropy(model(Tensor(x)), y).mean()
            print(f"epoch {epoch:>5}  loss {loss.data:.6f}")


def main(config: ExperimentConfig | None = None) -> None:
    if config is None:
        config = ExperimentConfig()

    x, y = demo_data()
    rng = np.random.default_rng(seed=config.seed)
    n_classes = int(y.max()) + 1
    model = MLP([x.shape[1], *config.hidden_sizes, n_classes], rng)
    optimizer = SGD(model.parameters(), learning_rate=config.learning_rate)
    train(
        model,
        optimizer,
        x,
        y,
        epochs=config.epochs,
        batch_size=config.batch_size,
        rng=rng,
        log_every=config.log_every,
    )

    with no_grad():
        probabilities = np.exp(model(Tensor(x)).log_softmax().data)
    with np.printoptions(precision=4, suppress=True):
        for features, label, p in zip(x, y, probabilities, strict=True):
            print(f"{features} -> {p.argmax()} (label {label}, probabilities {p})")


if __name__ == "__main__":
    main()
