# Exact-yard support repair

This is a separately declared support-repair study. V5 found 196 zero-probability
observed legal event/yard outcomes, including 89 removed by timing-donor
preferences. Its original report and CRPS promotion decision remain unchanged.
Negligible CRPS differences do not establish discrete predictive-support adequacy.

The repair mixes the exact donor law with the existing training-only hierarchical
completion inside the same mechanism/bin/field geometry. A fixed 1% mixture is a
control. A second repair chooses one coefficient per fold on the earlier
calibration season by convex discrete joint-log-score minimization, bounded to
0.1%–25% completion mass. It retains at least 75% of the donor law and gives every
feasible integer yard positive mass. The baseline and full hierarchy are reference
controls. There is no new feature or capacity sweep.

Targets, eligibility and training support are identical to v5. All eligible
matched assessment rows remain, including zero-probability baseline observations.
Missing targets and unclean records remain counted. Models/donor pools use only
training years; the scalar coefficient and existing mechanism weights use the
earlier calibration year. Assessment is later and unchanged. The folds are
2021/2022/2023 and 2021–2022/2023/2024, with train/calibrate/assess roles respectively.
These are retrospective pre-2025 development comparisons. No 2025 observations
are modeled or assessed, and no new untouched test is claimed.

Event/bin probabilities, action/event legality, scoring goal endpoints and
incomplete zero remain fixed. Nonfixed yards stay strictly inside goal lines and
inside their selected bin. There is no score-time probability floor: a positive
mixture is part of the actual forecast and sampler. Any remaining zero probability
is counted and makes log loss infinite. Support is checked exhaustively across
both actions, every integer field spot, and all allowed clean event/bin cells.

The new promotion rule prioritizes full legal support and finite joint log loss,
with a CRPS noninferiority bound of +0.005 yards and threshold/tail guards. It does
not reinterpret v5 as having passed its different improvement guard. Earlier-
calibrated repair is preferred only with later-fold log-score gains over the fixed
1% repair in both folds and a negative pooled upper game-bootstrap bound. Otherwise
the fixed repair may be retained if its support/sharpness/calibration gates pass.
The declared protocol records every gate before fitting.

This remains a clean, observed run/dropback endpoint distribution. Clean-record
selection and missing endpoints may be informative; it does not identify full
intended-action/penalty hazards or transport to arbitrary play-calling policies.
Synthetic samples cite their trained distribution artifact, with no copied donor
timing, out-of-bounds or recovery marks. Timing remains unknown and joint marks need
separate resolution. No existing sampler or historical artifact is replaced.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.support_repair_research declare
# Commit the protocol before running calibration/assessment.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.support_repair_research run
```

Exact data/raw/code hashes, eligibility, coefficient bounds, seeds, folds,
forecasts, artifacts and negative outcomes use the existing tracker. The newly
registered study inputs reuse v5's exact target bytes; labels are not changed.
Ignored binary inputs and fitted artifacts require separate retention from Git.

The [completed results](../reports/support-repair-v6/results.md) qualify the
earlier-calibrated repair. Both earlier calibration seasons choose the declared
25% cap; the cap is preserved after assessment. On 67,707 matched later plays,
all 196 baseline support failures are repaired. Joint log loss is 3.167180 versus
3.181676 for the fixed 1% repair, and both exact-yard CRPS noninferiority and tail
guards pass. The full hierarchy remains better at 3.159918. This is a bounded,
baseline-anchored repair, not a claim of an unrestricted optimum or that v5 passed
its original promotion rule.

The [support verification](../reports/support-repair-v6/support-verification.json)
checks 11,263 legal cells and 69,300 feasible integer endpoint values per fold.
Reported minimum joint probabilities refer to the scanned default optional
context; the positive field-prior component establishes coarse support for other
optional contexts. Formal support is not empirical calibration of rare tails.
All 196 observed zero-mass cases and their causes remain individually recorded.

```python
import json
from pathlib import Path
from football_transition.predictive import load_model

metadata = json.loads(Path('reports/support-repair-v6/candidate.json').read_text())
portfolio = load_model(metadata['path'])  # trusted local artifacts only
forecast = portfolio.predict({'action': 'run', 'yardline_100': 50})
sample = portfolio.sample({'action': 'dropback', 'yardline_100': 50}, seed=42)[0]
assert sample['source'] is None
assert sample['requires_joint_marks_resolution']
```

The candidate has a distinct name and path and does not replace a historical
sampler. It supports clean run/dropback endpoints at integer field spots. Event,
bin and yard are generated internally; outcome/tactical inputs are rejected.
`yard_model_provenance` identifies the trained mixture and earlier coefficient
calibration. Timing, elapsed duration, between-play runoff and out-of-bounds remain
`None`; turnover recovery chains remain explicitly unresolved. No copied donor's
marks are presented as observations for a synthetic endpoint.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.support_repair_report
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.support_repair_artifact
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.support_repair_package
```

These stages preserve completed outputs and refuse overwrite. The bundle retains
calibration and assessment forecasts, coefficient traces, support/zero-case
audits, the verified candidate, exact source snapshots and negative controls.
