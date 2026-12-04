"""Turn NUTS draws into cell laws and fit the conjugate components.

uv run --group bayes python scripts/kernel/build.py --posterior data/kernel/posterior_train.npz --out data/kernel
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from football_transition.kernel import conjugate, data
from football_transition.kernel.model import cell_probabilities


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset/scrimmage.parquet")
    ap.add_argument("--posterior", type=Path, default=Path("data/kernel/posterior_train.npz"))
    ap.add_argument("--seasons", type=int, nargs="+", default=list(data.SPLITS["train"]))
    ap.add_argument("--out", type=Path, default=Path("data/kernel"))
    args = ap.parse_args()

    with np.load(args.posterior) as f:
        samples = {k: f[k] for k in f.files}
    cells = cell_probabilities(samples)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "cells.npz", **{k: v.astype(np.float32) for k, v in cells.items()})
    df = data.load(args.dataset, tuple(args.seasons))
    conjugate.fit(df).save(args.out / "conjugate.npz")
    print({k: v.shape for k, v in cells.items()})


if __name__ == "__main__":
    main()
