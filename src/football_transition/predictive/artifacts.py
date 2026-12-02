"""Read trusted predictive joblib files without changing explainable imports.

The locked joblib version supplies numpy-aware decoding. Only this loader maps
pre-integration predictive class paths; joblib.load remains untouched globally.
This is executable serialization, not a sandbox for untrusted files.
"""
from __future__ import annotations

import pathlib
from importlib import import_module
from pathlib import Path
from typing import Any

from joblib.numpy_pickle import NumpyUnpickler, _validate_fileobject_and_memmap

# These are the model-bearing modules from the original predictive branch.
LEGACY_MODULES = frozenset({
    "models", "sampling", "v2_models", "v2_candidate", "timing_v4_models",
    "timing_v4_artifact", "timing_v4_portfolio", "exact_yards", "exact_yards_portfolio",
    "support_repair", "support_repair_artifact",
})


class _PredictiveUnpickler(NumpyUnpickler):
    def find_class(self, module: str, name: str) -> Any:
        # Python 3.13+ pickles use pathlib's private module. Original kernels
        # contain a raw-data Path; decode that path on the supported Python 3.12.
        if module == "pathlib._local" and name in {"Path", "PosixPath", "WindowsPath"}:
            return getattr(pathlib, name)
        prefix = "football_transition."
        if module.startswith(prefix) and module[len(prefix):] in LEGACY_MODULES:
            module = f"football_transition.predictive.{module[len(prefix):]}"
        if module.startswith("football_transition.") and not module.startswith("football_transition.predictive."):
            raise ValueError(f"Not a predictive artifact class: {module}.{name}")
        if module.startswith("football_transition.predictive."):
            return getattr(import_module(module), name)
        return super().find_class(module, name)


def load_model(path: Path) -> Any:
    """Load current or original predictive artifacts, including compression."""
    path = Path(path)
    with (path.open("rb") as stream,
          _validate_fileobject_and_memmap(stream, str(path), None) as (handle, _)):
        if isinstance(handle, str):
            raise TypeError("Unsupported pre-joblib-0.10 serialization")
        return _PredictiveUnpickler(str(path), handle, ensure_native_byte_order=True).load()
