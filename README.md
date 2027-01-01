# minigrad

Minigrad implements reverse-mode automatic differentiation for NumPy arrays.
By default, [Tensor](minigrad/tensor.py) records each operation's inputs
and a rule for passing gradients back to them.

## Train a multilayer perceptron two ways

Run both examples from the repository root with Python 3.14 and
[uv](https://docs.astral.sh/uv/).

```sh
uv run --locked python examples/manual_mlp.py
uv run --locked python train_mlp.py
```

1. [manual_mlp.py](examples/manual_mlp.py) is a minimal, self-contained MLP.
   Each layer implements its own backward pass.
2. [train_mlp.py](train_mlp.py) uses minigrad's full autograd engine.
   `loss.backward()` computes gradients for the whole network.

Compare `Linear.backward` with `einsum` in [tensor.py](minigrad/tensor.py).
For `Y = X @ W.T` and `G = dL/dY`, both compute `G.T @ X` for the weights
and `G @ W` for the inputs. Minigrad derives both from the forward pattern.

## How autograd works

For a sum of squared scores, the manual classifier would call
`model.backward(2 * logits)`. Minigrad derives the same gradient from
multiplication and summation.

```python
from minigrad import Tensor

x = Tensor([2.0, -3.0])
(x * x).sum().backward()
print(x.grad)  # [ 4. -6.]
```

The sum sends a gradient of one to each product. Each occurrence of `x`
contributes `x`, so the two paths add up to twice its value. Only **leaves**
such as `x` and model weights accumulate gradients in `.grad`. The training
loop calls `optimizer.zero_grad()` to clear parameter gradients between batches.

The [tensor tests](tests/test_tensor.py) cover repeated indices and
[einops](https://einops.rocks/) patterns. [check_grad](tests/gradcheck.py)
compares gradients with finite differences.

## Models and weights

A [Module](minigrad/module.py) discovers `Parameter` objects and child modules
in its attributes and in flat lists and tuples. Plain tensors can still receive
gradients, but discovery skips them. To share a weight, reuse the same
`Parameter`. `model.named_parameters()` yields each parameter once, under
its first name (e.g. `layers.0.weights`).

Pass `model.parameters()` to [SGD or Adam](minigrad/optim.py) after tying
weights. The optimizer keeps references to those tensors, so rebuild it
if you replace them.

`model.save_weights("model.npz")` stores weights and biases only. Call
`model.load_weights("model.npz")` on a model with the same architecture and
weight sharing. Use a fresh optimizer for training or `with no_grad():` to
skip graph recording during inference.

## Run the [GitHub checks](.github/workflows/ci.yml) locally

```sh
uv run --locked --python 3.14 sh -ec '
  ruff check .
  ruff format --check .
  ty check --error-on-warning .
  python -m unittest -v
'
```

## Acknowledgments

Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) inspired
this project. Aram Ebtekar guided the design and reviewed the implementation.
OpenAI Codex wrote much of the code, tests and documentation. Anthropic's
Claude Code also assisted with development.

The [minigrad package on PyPI](https://pypi.org/project/minigrad/) is a separate project.

[MIT License](LICENSE)
