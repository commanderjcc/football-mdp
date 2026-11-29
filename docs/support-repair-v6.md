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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.support_repair_research declare
# Commit the protocol before running calibration/assessment.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.support_repair_research run
```

Exact data/raw/code hashes, eligibility, coefficient bounds, seeds, folds,
forecasts, artifacts and negative outcomes use the existing tracker. The newly
registered study inputs reuse v5's exact target bytes; labels are not changed.
Ignored binary inputs and fitted artifacts require separate retention from Git.
