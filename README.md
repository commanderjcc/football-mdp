<img src="assets/icon.svg" width="64" height="64" alt="">

# NFL transition models

Two model families estimate physical play outcomes for a future football-game
controller. Choose **explainable** for coach-readable probability calculations,
or **predictive** for flexible boosted models and ensembles. Both are installed
by the same `uv sync --locked --python 3.12` command and can be imported together.

| | Explainable | Predictive |
| --- | --- | --- |
| Approach | Smoothed tables, shallow trees, additive spline curves | LightGBM, CatBoost, calibrated action-specific ensembles |
| Public Python API | `football_transition.explainable` | `football_transition.predictive` |
| Commands | `football-explainable-*` | `football-predictive-*` |
| Data | `data/explainable/` | `data/raw/`, `data/processed/`, `data/objects/` |
| Runs | `experiments/explainable/<run-id>/` | `experiments/<run-id>/` |
| Guides and evidence | [Explainable guide](docs/explainable/README.md), [review guide](docs/explainable/review_guide.md) | [Predictive guide](docs/predictive.md), [corrected results](reports/chronology-v3/results.md) |

Source, tests, and scripts use matching `explainable/` and `predictive/` folders:

```text
src/football_transition/
  explainable/   # coach-readable models, fitting, evaluation, artifact loader
  predictive/    # boosted/ensemble models, fitting, evaluation, artifact loader
tests/{explainable,predictive}/
scripts/{explainable,predictive}/
```

The data layouts preserve the predictive family's historical artifact paths. New
explainable artifacts have their own namespace and store. Existing unprefixed
`football-data`, `football-train`, `football-sample`, and `football-exp` commands
are compatibility aliases for the **predictive** family. Prefer the explicit
family commands in new scripts.

The MDP-optimized model is in development under
[`football_transition.mdp_optimized`](src/football_transition/mdp_optimized/).
That package contains the reduced play call labels, pregame strength ratings,
ordinary-play outcome preparation, and weather and stadium features. The
individual feature studies are linked from the
[MDP-optimized guide](docs/mdp_optimized.md).

## Start here

```sh
uv sync --locked --python 3.12
uv run football-explainable-data --help
uv run football-explainable-train --help
uv run football-explainable-sample --help
uv run football-predictive-data --help
uv run football-predictive-train --help
uv run football-predictive-sample --help
```

These help commands do not download data or fit models. See each guide for the
family's acquisition and reproduction workflow. Raw data and trained weights are
local archives, excluded from Git; installation alone does not supply a trained
model. [Artifact loading and migration](docs/model-families.md) explains how to
use the measured models without replacing historical evidence.

```python
from football_transition.explainable.kernel import TransitionKernel
from football_transition.predictive import Kernel

# Separate implementations, available in one Python process.
# See docs/model-families.md for loading verified local artifacts.
```

## Choose an outcome contract

The explainable portfolio predicts **mechanism × gain-bin** probabilities and
exposes its counts, splits, and additive contributions. Its donor-based exact-yard
completion has a different validation scope from its scored bin probabilities.

The predictive portfolio has corrected coarse event/bin distributions plus
separately named research candidates for supported clock-stop timing and clean
run/dropback exact endpoints. [The endpoint study](docs/exact-yards-v5.md) and
[support repair](docs/support-repair-v6.md) document those candidates and their
limits. No single candidate certifies a full joint NFL transition law.

Both exclude tactical down, distance-to-gain, score, clock, and post-snap observations
from kernel predictors. The controller chooses actions; external rules administer
downs, possession, scoring, and clock policy. Penalty intended-action/exposure
identification, live-play timing, and counterfactual policy transport remain
limitations. Family scores use different cohorts and target schemas and cannot
be ranked directly from their historical headline numbers. The 2025 results have
already been examined; further selection needs a declared development protocol.

## Development

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -q
uv run ruff check .
```

Both families run in the same CI job, including integration checks for import,
artifact, and experiment-store isolation. Study reports and recorded source/data
hashes remain historical evidence; this integration performs no training or new
season assessment.
