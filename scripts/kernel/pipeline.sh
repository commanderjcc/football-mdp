#!/usr/bin/env bash
# Fit, build, evaluate and validate the Bayesian scrimmage kernel end to end.
# Usage: bash scripts/kernel/pipeline.sh   (from the repository root; ~1 hour on 4 cores)
set -euo pipefail
run() { uv run --group bayes python "$@"; }
mkdir -p data/kernel
run scripts/kernel/fit.py --warmup 1000 --samples 1000 --chains 4 --seed 1 > data/kernel/fit_train.log 2>&1
run scripts/kernel/build.py > data/kernel/build.log 2>&1
run scripts/kernel/evaluate.py > data/kernel/eval_val.log 2>&1
run scripts/kernel/evaluate.py --holdout 2025 --out reports/kernel/test-2025 > data/kernel/eval_test.log 2>&1
run scripts/kernel/identifiability.py --replicates 5 > data/kernel/ident.log 2>&1
run scripts/transition/validate_drives.py --kernel bayes --policy empirical --draws 20 --reps 2 \
  > data/kernel/drives.log 2>&1
echo PIPELINE_DONE
