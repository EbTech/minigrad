# minigrad

Build a three-class neural network from scratch and follow each gradient
back to the weights. The autodiff engine operates on NumPy arrays, so a
single node in the computation graph can hold a whole batch of activations.

## Run the example

Use Python 3.14 and [uv](https://docs.astral.sh/uv/) from the root of this
checkout. The first run creates a local `.venv` and installs the dependencies
pinned in `uv.lock`. The [package named minigrad on PyPI](https://pypi.org/project/minigrad/)
is a separate project.

```sh
uv run --locked python train_mlp.py
uv run --locked python -m unittest -v
```

The six points form three opposite pairs. Each pair has the same midpoint,
so a linear classifier cannot separate all three classes. With seed 0, the
multilayer perceptron (MLP) learns all six labels and finishes at a training
loss of about 0.0022.

The default `hidden_sizes=(16,)` gives one hidden layer with 16 units.
To try a linear classifier on the same data, run this in a Python session
from the project directory.

```python
from train_mlp import ExperimentConfig, main

main(ExperimentConfig(hidden_sizes=()))
```

## Follow one training step

Start in [train_mlp.py](train_mlp.py). The model and loss build a fresh
computation graph for each minibatch. Follow `loss.backward()` to see how
the optimizer gets the gradients it needs.

```python
logits = model(Tensor(x[indices]))
loss = cross_entropy(logits, y[indices])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

| File | What to look for |
| --- | --- |
| [minigrad/mlp.py](minigrad/mlp.py) | How the model puts ReLU between linear layers and returns logits |
| [minigrad/nn.py](minigrad/nn.py) | How a linear layer and cross-entropy use differentiable tensor operations |
| [minigrad/tensor.py](minigrad/tensor.py) | How each operation records a backward rule and how shared paths contribute to a gradient |
| [minigrad/optim.py](minigrad/optim.py) | How SGD clears gradients and updates each shared parameter once |
| [tests/](tests/) | Small hand-computed examples, finite differences for every weight and bias, and training with a short final batch |

The graph keeps references to tensor data and indices. Leave them unchanged
until `backward()` finishes. Leaf gradients accumulate across backward passes
until you clear them.

## Rearrange, reduce and repeat by name

Use `rearrange` to split each token's feature vector into attention heads
and put the head axis before the time axis. Use `reduce` to sum or average
over the axes you leave out. A `1` keeps a singleton axis for broadcasting.

```python
import numpy as np

from minigrad import Tensor, rearrange, reduce

x = Tensor(np.arange(48).reshape(2, 3, 8))  # batch, time, features
heads = rearrange(x, "b t (h d) -> b h t d", h=2)  # (2, 2, 3, 4)
centered = heads - reduce(heads, "... d -> ... 1", "mean")
(centered * centered).mean().backward()
assert x.grad is not None and x.grad.shape == x.shape
```

Use `repeat` to share values across a new axis. During backpropagation,
the gradient of each original value is the sum over its copies.

```python
from minigrad import Tensor, repeat

x = Tensor([1.0, 2.0])
copies = repeat(x, "d -> batch d", batch=3)
copies.sum().backward()
print(x.grad)  # [3. 3.]
```

The helpers use [einops](https://einops.rocks/) to interpret the patterns.
Each step runs on a `Tensor`, so gradients flow through the whole expression.
For simple reductions, you can also use `heads.mean(axis=-1, keepdims=True)`
or `heads.sum()`.

## Building another model

A future language model can live alongside `minigrad/mlp.py` with a separate
training script for token sequences. A good first addition is an embedding
layer. Looking up a token is already a differentiable indexing operation, and
`test_repeated_indices` shows how repeated tokens contribute to the same row.
To apply the existing `Linear` layer to every token, flatten the batch and
time axes with `rearrange(x, "b t c -> (b t) c")`. Restore them after the
layer with `rearrange(y, "(b t) c -> b t c", b=x.shape[0])`.

## Run the GitHub checks locally

From the repository root, paste this block into Bash or Zsh. It runs the
same four checks as [GitHub Actions](.github/workflows/ci.yml) using Python
3.14 and the versions in `uv.lock`. The command stops at the first failure.

```sh
uv run --locked --python 3.14 sh -ec '
  ruff check .
  ruff format --check .
  ty check --error-on-warning .
  python -m unittest -v
'
```

To rerun one check, prefix its line with `uv run --locked`. For example,
`uv run --locked ty check --error-on-warning .` runs just the type checker.

## Acknowledgments

Andrej Karpathy’s [micrograd](https://github.com/karpathy/micrograd) inspired
this project’s approach to teaching backpropagation. Its scalar engine shows
how each operation can record a backward rule. Minigrad applies the same
idea to operations on arrays.

Aram Ebtekar guided the design and reviewed the implementation. OpenAI Codex
and Anthropic’s Claude Code assisted with development. Codex helped compare
designs, wrote much of the code and documentation, and developed and ran
the test suite.

## License

[MIT](LICENSE)
