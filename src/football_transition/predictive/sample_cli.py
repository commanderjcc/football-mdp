"""MDP-facing joint physical-outcome sampler. Tactical inputs are rejected."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--context', required=True, help='JSON object of physical state and chosen action')
    parser.add_argument('--n', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    path = args.model
    if path is None:
        if Path('reports/chronology-v3/supersession.json').exists():
            parser.error('Default v1/v2 kernels are superseded by corrected chronology. '
                         'Specify --model from reports/chronology-v3/candidate.json for the corrected research kernel, '
                         'or an explicit historical model path for intentional reproduction.')
        manifest = Path('reports/deployment.json')
        if not manifest.exists():
            manifest = Path('reports/evaluated_model.json')
        path = Path(json.loads(manifest.read_text())['kernel_path'])
    # joblib is trusted-local only: never load untrusted downloaded model files.
    kernel = load_model(path)
    print(json.dumps(kernel.sample(json.loads(args.context), args.n, seed=args.seed), indent=2))


if __name__ == '__main__':
    main()
