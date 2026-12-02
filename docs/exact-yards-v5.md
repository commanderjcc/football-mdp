# Exact-yard completion study

This separate research batch evaluates the exact-yard law consumed by the sampler,
using corrected chronology and pre-2025 chronological development folds. It
preserves every v1–v4 dataset, report, tracked model and bundle. The already examined
2025 season is excluded from training, calibration and assessment.

The cohort contains clean run/dropback records with observed integer physical
displacement, valid integer field position, and consistent event/geometry labels.
Penalty/offsetting, review/replay/challenge, aborted/deleted and no-play records
are excluded. Missing turnover endpoints stay missing. Offense touchdowns end at
the opponent goal; defense touchdowns and safeties at the actor goal; incompletions
are zero. These rule endpoints override a different recorded yards-gained mark.
The coverage report retains every exclusion and transformation. Nonfixed outcomes
require 20 training labels per action/event; deterministic rule endpoints do not.
No observation is excluded because its predicted probability is small or zero.

The exact baseline analytically reconstructs the unchanged sampler's donor pools,
its feasibility-if-any filtering, its two successive timing preferences, its
eight-yard exponential field weights and its fallback interpolation. The
timestamp preferences are reproduced as sampler behavior; they do not establish
validated timing. Integer field spots and copied donor yards give a finite
integer support; feasibility masks guarantee an integer fallback. Scoring
endpoints use query geometry. The law is calculated without Monte Carlo error;
separate simulations check agreement with the actual sampler.

All candidates use identical corrected-v3 event/bin forecasts from training-only
models and earlier-calibration action weights. CRPS requires a complete yard law,
so forecasts explicitly condition on the clean scrimmage event set, recording the
removed penalty probability. Relative clean event/bin probabilities stay fixed.
This is not a full intended-action transition distribution or a penalty model.
Selection and observed-endpoint missingness may be informative.

Compare the analytic donor baseline with two simple training-only completions:
an action/bin to action/event/bin hierarchy, and the same hierarchy with ten-yard
field buckets. The action parent has half a count at every possible integer in
the bin, event cells shrink by 20 pseudo-plays, and field cells by 50. Each law is
restricted and renormalized to the selected bin and query field geometry. Fixed
mechanisms are unchanged. No feature grid or new completion calibration search
is used. The existing earlier-season calibration fixes mechanism weights only.

Train2021/calibrate2022/assess2023 and train2021–2022/calibrate2023/assess2024.
All donors and completion counts come from the training years. One CPU thread,
seed42. Scores use exact integer-yard marginal CRPS and discrete joint
event/exact-yard log loss. A zero assigned mass yields infinite log loss; JSON
stores null with an explicit infinite flag/count rather than clipping or dropping
that observation. Threshold/tail calibration and game-clustered intervals accompany
the scores. The protocol fixes promotion guards before fitting.

Synthetic yard draws must identify the trained artifact; they are not copied
historical outcomes. Any research interface supplies only event/endpoint/score
geometry with explicit missing timing, out-of-bounds and recovery-chain marks;
it does not pair a new yard draw with an unrelated donor's marks. The MDP still
needs the separate rules/controller and penalty/timing boundaries.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.exact_yards_data
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.exact_yards_research declare
# Commit the declared protocol before fitting.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.exact_yards_research run
```

Binary data, fitted models and forecasts live in the existing local tracker;
reproduction requires their exact manifest bytes, not only Git or a source URL.

The [completed results](../reports/exact-yards-v5/results.md) retain the donor
baseline under the declared material-improvement guard. The hierarchy improves
CRPS by approximately 0.000075 yards, with a game-bootstrap interval excluding
zero, but below the declared 0.005-yard promotion threshold. Both completions
resolve 196 zero-probability event/exact-yard outcomes; the unsmoothed baseline
therefore has infinite joint log loss. These are different findings: retaining
the CRPS benchmark does not certify its discrete support as adequate. The field
extension adds no benefit. No existing sampler is automatically replaced.

```python
import json
from pathlib import Path
from football_transition.predictive import load_model

metadata = json.loads(Path('reports/exact-yards-v5/candidate.json').read_text())
portfolio = load_model(metadata['path'])  # trusted local artifact only
forecast = portfolio.predict({'action': 'run', 'yardline_100': 50})
sample = portfolio.sample({'action': 'dropback', 'yardline_100': 50}, seed=42)[0]
```

This interface always conditions on a clean mechanism. It is an endpoint-only
research artifact, not a complete intended-action transition. Samples cite the
trained distribution artifact and have no historical donor identity. Timing and
out-of-bounds stay unknown; turnover recovery/possession chains need rules and
are explicitly unresolved. Non-run/dropback actions, noninteger field spots,
outcome labels and tactical inputs are rejected. All three trained laws and their
exact assessment forecasts are retained in the separately versioned bundle.

After completing the declared study, the report, reference-sampler checks,
fresh-process artifact verification and bundle are produced with:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.exact_yards_report
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.exact_yards_validate
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.exact_yards_package
```

Reporting and packaging refuse to overwrite their saved outputs. The six actual
sampler comparisons use 5,000 draws per context with a simultaneous 99% DKW
envelope; all scoring uses the analytic distribution. The package also records
which zero-mass observations were absent from donor support and which were
removed by the sampler's timing preferences.
