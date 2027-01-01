"""Named parameters and NumPy weight files for layers and models."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .tensor import Tensor


class Parameter(Tensor):
    """A tensor marked for automatic discovery by Module.

    Reuse the same Parameter to share a weight. Two Parameters built from
    the same float64 array can share storage but receive separate updates.
    Use Parameter(values.copy()) for an independent weight.
    """


class Module:
    """A layer or model that discovers parameters and child modules.

    Store them as instance attributes or in a flat list or tuple.
    Attribute names and indices form weight keys such as layers.0.weights.
    """

    def _members(self) -> Iterator[tuple[str, Tensor | Module]]:
        """Yield local members. Override for custom names or other containers."""
        for name, value in vars(self).items():
            if isinstance(value, (Parameter, Module)):
                yield name, value
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, (Parameter, Module)):
                        yield f"{name}.{i}", item

    def named_parameters(self) -> Iterator[tuple[str, Tensor]]:
        """Yield each parameter once, under the first path to it."""
        seen: set[Tensor | Module] = {self}

        def visit(module: Module, prefix: str) -> Iterator[tuple[str, Tensor]]:
            for name, member in module._members():
                if member in seen:
                    continue
                seen.add(member)
                if isinstance(member, Tensor):
                    yield prefix + name, member
                else:
                    yield from visit(member, prefix + name + ".")

        yield from visit(self, "")

    def parameters(self) -> Iterator[Tensor]:
        """Yield each parameter once. Call again for a fresh iterator."""
        for _, p in self.named_parameters():
            yield p

    def _weight_map(self) -> dict[str, Tensor]:
        params: dict[str, Tensor] = {}
        for name, p in self.named_parameters():
            if name in params:
                raise ValueError(f"Duplicate parameter name {name!r}")
            # np.savez reserves two keywords. np.load can confuse x and x.npy.
            if name in {"file", "allow_pickle"} or name.endswith(".npy"):
                raise ValueError(f"Reserved NumPy name {name!r}")
            params[name] = p
        return params

    def save_weights(self, path: str | Path) -> None:
        """Write the named parameter arrays to an .npz file."""
        arrays = {name: p.data for name, p in self._weight_map().items()}
        with Path(path).open("wb") as file:
            np.savez(file, allow_pickle=False, **arrays)

    def load_weights(self, path: str | Path) -> None:
        """Restore weights in place and clear gradients.

        The file contains no optimizer state. Use a fresh optimizer for training.
        """
        params = self._weight_map()
        with np.load(path, allow_pickle=False) as archive:
            if sorted(archive.files) != sorted(params):
                raise ValueError("Parameter names do not match")
            arrays = dict(archive)

        # A mismatch in the last layer should leave the first layer untouched.
        for name, p in params.items():
            array = arrays[name]
            if array.shape != p.shape or array.dtype != p.dtype:
                raise ValueError(
                    f"Expected {name} to be {p.dtype}{p.shape}, "
                    f"got {array.dtype}{array.shape}"
                )
            if not p.data.flags.writeable:
                raise ValueError(f"Cannot update read-only parameter {name}")

        for name, p in params.items():
            p.data[...] = arrays[name]
            p.grad = None
