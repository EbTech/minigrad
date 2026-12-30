# minigrad

Minigrad implements reverse-mode automatic differentiation for NumPy arrays.
In [minigrad/tensor.py](minigrad/tensor.py), each operation records its
inputs and a rule for passing gradients back to them.

## Train a multilayer perceptron two ways

Run both examples from the repository root with Python 3.14 and
[uv](https://docs.astral.sh/uv/).

```sh
uv run --locked python examples/manual_mlp.py
uv run --locked python train_mlp.py
```

1. [manual_mlp.py](examples/manual_mlp.py) is a minimal, self-contained MLP.
   Each layer spells out its own backward pass in NumPy.
2. [train_mlp.py](train_mlp.py) uses minigrad's full autograd engine.
   `loss.backward()` computes gradients from the operations recorded during
   the forward pass.

Compare `Linear.backward` in the first example with `einsum` in
[tensor.py](minigrad/tensor.py). For `Y = X @ W.T` and `G = dL/dY`, both
compute `G.T @ X` for the weights and `G @ W` for the inputs. Minigrad
derives both formulas from the forward `einsum` pattern.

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

The sum sends a gradient of one to each product. For `a * b`, the derivative
with respect to `a` is `b` and vice versa. Here both inputs are `x`, so the
contributions add up to `2 * x`. Only **leaves** (tensors created directly,
like `x` and the model's weights) retain `.grad` after backpropagation.

The [tensor tests](tests/test_tensor.py) show how gradients flow through
repeated indices and [einops](https://einops.rocks/) patterns for
`rearrange`, `reduce` and `repeat`.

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
