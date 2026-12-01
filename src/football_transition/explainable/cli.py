"""Inspect and sample a verified explainable kernel."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .kernel import TransitionKernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--action", required=True)
    parser.add_argument("--yardline", required=True, type=float, help="Yards from opponent goal")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy", action="store_true", help="Read the original explainable workspace layout")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    loader = TransitionKernel.load_legacy if args.legacy else TransitionKernel.load
    kernel = loader(args.root, args.run_id)
    rng = np.random.default_rng(args.seed)
    print(json.dumps({
        "family": "explainable",
        "explanation": kernel.explain(args.action, args.yardline),
        "samples": [asdict(kernel.sample(args.action, args.yardline, rng)) for _ in range(args.n)],
    }, indent=2))


if __name__ == "__main__":
    main()
