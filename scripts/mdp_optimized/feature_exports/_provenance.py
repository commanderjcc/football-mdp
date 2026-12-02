"""Shared helpers for exporting feature tables from a feature branch's checkout.

Exporters run with ``PYTHONPATH=<feature checkout>/src`` so they import that
branch's code. They cannot import this branch's package, so this helper stays a
plain sibling module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import ModuleType

import pandas as pd

SEASONS = (2021, 2022, 2023, 2024)
KEYS = ["game_id", "play_id"]


def parser(description: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--source-tree", type=Path, required=True, help="Checkout of the feature branch")
    result.add_argument("--source-ref", required=True, help="Branch or ref the checkout was made from")
    result.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--note", default=None)
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


def source(tree: Path, ref: str, module: ModuleType) -> dict:
    """Prove the imported feature code came from a clean checkout of ``ref``."""
    tree = tree.resolve()
    if not Path(module.__file__).resolve().is_relative_to(tree):
        raise RuntimeError(f"{module.__name__} imported from {module.__file__}, not {tree}; set PYTHONPATH")
    head = _git(tree, "rev-parse", "HEAD")
    if _git(tree, "rev-parse", f"{ref}^{{commit}}") != head:
        raise RuntimeError(f"{tree} is not checked out at {ref}")
    if _git(tree, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{tree} has uncommitted changes")
    return {"ref": ref, "sha": head, "module": str(Path(module.__file__).resolve().relative_to(tree))}


def raw_paths(raw_dir: Path) -> list[Path]:
    return [raw_dir / f"play_by_play_{season}.parquet" for season in SEASONS]


def write(frame: pd.DataFrame, args: argparse.Namespace, provenance: dict, inputs: list[Path]) -> None:
    if frame.duplicated(KEYS).any():
        raise ValueError("Feature rows must have unique game_id/play_id keys")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    sidecar = {"source": provenance, "inputs": {path.name: sha256(path) for path in inputs},
               "rows": len(frame), "columns": [c for c in frame.columns if c not in KEYS],
               "note": args.note}
    args.output.with_suffix(".source.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(json.dumps(sidecar, indent=2))
