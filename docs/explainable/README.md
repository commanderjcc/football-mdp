<img src="assets/icon.svg" width="64" height="64" alt="">

# Explainable NFL transition models

This project estimates **a distribution of play mechanisms and enforced field
movement given the chosen broad action and field position**. It separates that
learned outcome kernel from the NFL rules that update downs, possession, scores,
and the clock. Down, distance to gain, game clock, score, timeouts, and team
identifiers never enter the learned model.

The first benchmark uses public nflverse 2018–2025 play-by-play with exact source
provenance, and audits 2023–2025 FTN participation labels. It compares smoothed
field-zone tables, shallow honest trees, spline multinomial curves, and explicit
mechanism → gain factorization. A validation-selected portfolio can use a different
transparent family for each action. Physical constraints remove impossible gains
and fix scoring endpoints before any evaluation or sampling.

See [data and provenance](data.md), the [MDP contract](mdp.md), and the
[benchmark report](model_report.md) for the measured result and its limits.
The [review guide](review_guide.md) summarizes the retained recommendation,
follow-up evidence, artifact availability and integration limitations.

## Run

Python 3.12 or newer and `uv` are required.

```sh
uv sync --locked
uv run python scripts/explainable/download_data.py --seasons 2018 2019 2020 2021 2022 2023 2024 2025 --sources pbp
uv run python scripts/explainable/download_data.py --seasons 2023 2024 2025 --sources pbp_participation
uv run football-explainable-data
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run football-explainable-train
uv run python scripts/explainable/report_results.py
uv run football-explainable-exp compare --metric validation_nll
uv run football-explainable-exp verify
uv run pytest -q
uv run ruff check .
```

The downloader preserves upstream bytes and writes retrieval/hash sidecars.
Existing files are retained; `--force` deliberately replaces them. Mutable upstream
URLs do not guarantee the same dataset on a later download. Preserve the recorded
raw bytes and experiment directories for exact reproduction.

`football-explainable-train --quick` exercises data preparation and two validation candidates
without evaluating the test season. The full search selects using 2024 only,
freezes its choices, refits those structures on 2018–2024, then evaluates 2025 once
within that invocation. Repeatedly tuning against this report's 2025 results would
invalidate its holdout interpretation. Run artifacts preserve the source bytes,
dataset identity, parameters, split protocol, metrics, and model hashes.

For the original measured model, use `TransitionKernel.load_legacy` against its
original workspace. See [artifact migration](../model-families.md). Historical
JSON and HTML evidence keeps original workspace-relative paths and hashes.

## Use the outcome kernel

The report identifies the final evaluation run. Load only trusted local artifacts;
`joblib` is executable Python serialization. Loading verifies registered hashes.

```python
from pathlib import Path
import numpy as np
from football_transition.explainable.kernel import TransitionKernel
from football_transition.explainable.mdp import GameState, apply_outcome, model_features

kernel = TransitionKernel.load(Path.cwd(), "YOUR_NEW_EXPLAINABLE_RUN_ID")
state = GameState("KC", "BUF", yardline_100=70, down=4, yards_to_go=1)
features = model_features(state, "run")  # action and field position only
probabilities = kernel.distribution(**features)
explanation = kernel.explain(**features)
sample = kernel.sample(**features, rng=np.random.default_rng(42))
if not sample.requires_external_rules:
    # Live-play time must come from a separate timing model/input.
    next_state = apply_outcome(state, "run", sample.outcome, elapsed_seconds=4)
```

Selectable actions are run, dropback (including sacks and scrambles), punt,
field goal, extra point, kickoff, kneel, spike, and run/pass two-point tries.
A kickoff's actor is the kicking team. Each sampled empirical outcome retains
its original season/game/play keys. Within-bin exact-yard resampling is a stated
simulation completion; held-out scores validate the **joint mechanism × gain-bin
distribution**, rather than an exact-yard or duration density.

## Scope

This is a measured **partial outcome kernel**, not yet a complete NFL game
simulator. Deployment still needs live-play timing, reliable attribution or an
exogenous model for nullifying penalties, full penalty enforcement and rare-rule
administration, overtime, and explicit handling of changing kickoff rules.
Unattributed penalty rows remain auditable diagnostics and cannot be selected by
a controller; they are excluded from primary controllable-action scores.

FTN participation includes charted defensive coverage and routes, but these are
realized post-play annotations, not guaranteed intended calls. This benchmark
averages over historical defenses and team strengths. Its observational
conditionals do not identify counterfactual outcomes under an arbitrary offensive
and defensive policy. It cannot distinguish inside runs/deep-pass designs or
accept a chosen Cover 0/drop-eight call yet. These limitations matter before using
a controller to optimize against it; omitted strategic state can still confound
observational action effects even when it is excluded from the predictors.

## Experiment tracking

The local tracker has no service dependency:

```python
from pathlib import Path
from football_transition.explainable.tracking import Run, register_dataset

root = Path.cwd()
dataset = register_dataset(
    root, [root / "data/explainable/plays.parquet"],
    sources=[{"url": "https://example.org/plays.parquet", "retrieved_at": "...",
              "attribution": "...", "license": "..."}],
    recipe={"version": 1, "filters": "..."},
    destination=root / "data/explainable/manifest.json",
)
with Run(root, name="baseline", dataset=dataset, config={"seed": 42},
         splits={"train": [2022, 2023], "validation": [2024], "test": [2025]},
         features=["action", "yardline_100"]) as run:
    run.log_metrics({"validation_nll": 2.3})
```

Each `experiments/explainable/<run-id>/run.json` records exact dataset hashes, source provenance,
configuration, features, splits, package versions, timestamps, metrics, status,
and registered artifact hashes. `source.zip` preserves actual source bytes,
including dirty and untracked files. Secrets in `.env*`, data, experiments,
symlinks, and ignored files are excluded. Follow normal source/config secret hygiene.

```sh
uv run football-explainable-exp list
uv run football-explainable-exp show RUN_ID
uv run football-explainable-exp compare --metric validation_nll
uv run football-explainable-exp verify RUN_ID
```

`compare` requires identical dataset identities and split protocols and ranks
completed runs by the requested metric (lower is better). `verify` checks the
source archive, dataset files, and registered artifacts. Failed runs are retained.
Data and run artifacts are Git-ignored; archive them separately for long-term
retention. Dataset identity includes file content and transformation recipes;
retrieval timestamps and attribution are preserved as provenance.

After running multiple studies, pass explicit compatible run IDs to `compare`;
the global comparison intentionally rejects mixed cohorts and split protocols.
Exact deployment/report artifact references are in
[the artifact index](artifact_index.json). Raw data and saved weights must be
restored separately; the PR contains their hashes and reproduction instructions.

## Pre-snap feature development

A separate [pre-snap report](presnap_report.md) tests normalized formation,
personnel, box density and explicit interactions on identical covered run/dropback
plays. It uses retrospective pre-2025 rolling validation, retains the first
benchmark and its saved portfolio, and records useful negative results. The
matched-estimator control isolates a small box/personnel contribution from changes
to smoothing. New results do not claim an untouched 2025 test.

```sh
uv run python scripts/explainable/download_data.py --sources pbp_participation --seasons 2020 2021 2022
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.context_experiments
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/explainable/control_presnap.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/explainable/report_presnap.py
```

## Report provenance

The field-goal, kicker, convergence, and penalty report scripts accept
`--legacy-root /path/to/original-explainable-workspace`. Keep archived runs
under that workspace's `experiments/<run_id>/` and keep its recorded input
paths, such as `data/raw/`. The scripts verify archived manifests against that
root and compare the preserved reports under `docs/explainable/` with the hashes
recorded by the original audits.

`--root` points to the integrated workspace containing the report batch in
`experiments/explainable/` and `data/explainable/`. Report commands write to
`docs/explainable/`, so use a disposable integrated checkout with the
committed report copies in place when verifying historical inputs. To query
the measured model, use [the legacy kernel loader](../model-families.md#explainable).

## Field-goal environment research

The [field-goal report](field_goal_report.md) compares monotone distance curves
with roof and recorded outdoor wind/temperature on matched pre-2025 samples. The
fields are audited game-level proxies, with no verified kick-time availability;
no missing weather or headwind is invented. The bounded batch found no clear
proper-score gain and retains the incumbent. Its conditional clean, unblocked
make/miss target does not replace the richer transition distribution.

```sh
uv run python scripts/explainable/download_fg_dictionary.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.field_goal_experiments
uv run python scripts/explainable/report_field_goal.py --legacy-root /path/to/original-explainable-workspace
```

## Dropback spline convergence study

The [convergence report](convergence_report.md) diagnoses the saved dropback
spline's 300-iteration cap. Exact field/target count aggregation preserves the
original objective while making a bounded larger-budget comparison inexpensive.
It records objective/gradient checks, conditioning, probability sensitivity,
rolling pre-2025 proper scores and calibration. Numerical improvement and small
development gains are kept separate from replacing the saved portfolio; the
examined 2025 artifacts remain unchanged.

```sh
timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.convergence_experiments
uv run python scripts/explainable/report_convergence.py --legacy-root /path/to/original-explainable-workspace
```

## Nullifying-penalty completeness audit

The [penalty identification report](penalty_report.md) retains all raw
pre-2025 rows and separates live nullifications, no-snap evidence, declined and
offsetting/compound cases. Narrative recovered labels are outcome-audit evidence,
not predictors. The source does not identify the complete intended-action and
ready-for-play exposure denominator, so no unbiased full penalty hazard is fitted.
Missing-action allocation scenarios and exact data/explainable/code hashes are preserved.

A future controller can call `assess_penalty_support` from
`football_transition.explainable.penalty_contract`. It flags missing population hazard even
on an ordinary sampled outcome; explicit scenario acknowledgements do not turn
unknown probability into zero or clear data-coverage blockers. Individual fouls
also need adjudication. The saved kernel and examined 2025 artifacts are retained.

```sh
timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.penalty_experiments
uv run python scripts/explainable/report_penalties.py --legacy-root /path/to/original-explainable-workspace
```

## Historical kicker ability research

The [kicker report](kicker_report.md) compares the same monotone distance
curve with two partially pooled player offsets. Ratings use strictly earlier
game dates, with every game's estimates frozen before its date's outcomes enter
history. The caller must supply the intended kicker before the attempt; omitted
or unseen actors use the population curve exactly. Small average improvements
do not clear the declared uncertainty rule, so the simpler control and saved
joint portfolio are retained. No new 2025 forecasts are made.

```sh
timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.kicker_experiments
uv run python scripts/explainable/report_kicker.py --legacy-root /path/to/original-explainable-workspace
```
