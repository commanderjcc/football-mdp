"""Read trusted explainable joblib files without changing predictive imports.

The locked joblib version supplies numpy-aware decoding. Only this loader maps
pre-integration explainable class paths; joblib.load remains untouched globally.
This is executable serialization, not a sandbox for untrusted files.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

from joblib.numpy_pickle import NumpyUnpickler, _validate_fileobject_and_memmap

# These are the model-bearing modules from the original explainable branch.
LEGACY_MODULES = frozenset({
    "models", "context_models", "field_goal", "kicker_ability", "kernel", "mdp",
})


class _ExplainableUnpickler(NumpyUnpickler):
    def find_class(self, module: str, name: str) -> Any:
        prefix = "football_transition."
        if module.startswith(prefix) and module[len(prefix):] in LEGACY_MODULES:
            module = f"football_transition.explainable.{module[len(prefix):]}"
        if module.startswith("football_transition.") and not module.startswith("football_transition.explainable."):
            raise ValueError(f"Not an explainable artifact class: {module}.{name}")
        if module.startswith("football_transition.explainable."):
            return getattr(import_module(module), name)
        return super().find_class(module, name)


def load_model(path: Path) -> Any:
    """Load current or original explainable artifacts, including compression."""
    path = Path(path)
    with (path.open("rb") as stream,
          _validate_fileobject_and_memmap(stream, str(path), None) as (handle, _)):
        if isinstance(handle, str):
            raise TypeError("Unsupported pre-joblib-0.10 serialization")
        return _ExplainableUnpickler(str(path), handle, ensure_native_byte_order=True).load()
