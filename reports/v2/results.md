# Bounded second batch: retrospective chronological development

**Unshrunk action control clears the development guards.** This is a candidate for later validation; v1 deployment has not been replaced and no new untouched final test exists.

The 2025 outcomes and v1 test report had already been examined before this batch.
No 2025 rows are read by this study. These folds provide **retrospective development
evidence**, not an independent final-test result. V1 source snapshots, reported
results, selected weights, and the packaged kernels retain their exact hashes.

## Declared design

- Fold A: train 2021, calibrate mixture weights on 2022, assess 2023.
- Fold B: train 2021–2022, calibrate on 2023, assess 2024.
- Base models stay fixed between calibration and assessment. CatBoost uses the
  v1-selected 260 trees/depth5, LightGBM uses 220 trees/12 leaves. No early stopping
  on assessment or calibration; seed42. Fits run sequentially with one CPU thread.
- The historical v1 architecture was itself selected on 2024; this hindsight is
  another reason these assessments cannot be called untouched tests.
- All candidates use the same 89,904 assessment plays.
  The common pre-snap coverage slice contains 73,364 run/dropback plays. It is
  determined only from personnel/box availability, never outcome availability.
- [The protocol](protocol.json) was committed before training. Source/data hashes,
  package versions, seeds, complete forecasts and fitted artifacts are registered
  under each base and assessment run in the existing experiment tracker.

## Proper scores

Joint event/yard-bin NLL is lower-is-better. Paired deltas are candidate minus the
fixed v1 architecture under the same fold. Intervals use a game-cluster bootstrap,
2,000 resamples, seed42; they do not adjust for multiple candidate comparisons.

| Candidate | 2023 NLL | 2024 NLL | Pooled NLL | Paired delta [95% CI] | Common-coverage delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shrunk action weights | 2.34005 | 2.31468 | 2.32742 | -0.02763 [-0.02950, -0.02576] | -0.00014 |
| Unshrunk action control | 2.31682 | 2.31304 | 2.31494 | -0.04011 [-0.04163, -0.03867] | -0.00096 |
| Fixed 10% empirical prior | 2.34369 | 2.35329 | 2.34847 | -0.00658 [-0.00677, -0.00638] | -0.00026 |
| Geometry ablation | 2.35168 | 2.35184 | 2.35176 | -0.00329 [-0.00378, -0.00278] | +0.00036 |
| Earlier global calibration | 2.34671 | 2.31792 | 2.33237 | -0.02268 [-0.02463, -0.02067] | +0.00172 |
| Personnel/box interactions | 2.34423 | 2.36506 | 2.35461 | -0.00044 [-0.00101, +0.00012] | +0.00006 |
| Personnel main effects | 2.39035 | 2.39365 | 2.39199 | +0.03694 [+0.03627, +0.03764] | -0.00017 |
| Fixed v1 blend | 2.34966 | 2.36048 | 2.35505 | +0.00000 [+0.00000, +0.00000] | +0.00000 |

## Calibration and ablations

Global weights minimize summed earlier-calibration negative log likelihood plus
`(200/2) * sum((weights - [.5,.5,0])**2)` over LightGBM/CatBoost/empirical
components. Action-specific weights use the same objective with L2 strength 500
toward those global weights; actions
with fewer than 100 calibration plays inherit the global mixture. An unshrunk
control uses the same minimum support. Fixed 10% prior mixing is a smoothing
control. All weights and support counts are in each fold report.

The geometry ablation adds own-goal distance, inverse opponent-goal distance,
nearest-goal distance and action-gated field-goal distance. The personnel main
effects ablation adds numeric normalized RB+FB, TE, WR, DB and front counts. The
interaction ablation adds three box/personnel proxies to that main-effects
control. It does **not** infer actual blocking assignments. Every feature ablation
uses the same tree count, depth, regularization, prior smoothing, training keys,
and fixed 50/50 blend as its corresponding control. Tactical state, post-snap
pressure, realized pass depth, and observed coverage remain excluded.

[Per-action and clustered uncertainty](uncertainty.json), [coverage](coverage.json),
[2023 assessment](assess_2023.json) and [2024 assessment](assess_2024.json) provide
all comparisons, reliability bins, rare-event scores and the interaction-versus-
main-effects paired ablation. Rare-event Brier intervals also cluster by game.
The `turnover_event` diagnostic is the canonical label group of interception,
lost fumble and opponent touchdown (including kick returns); it is not a complete
rules-level possession-change label. Tail metrics condition on nonpenalty
scrimmage outcomes with known displacement;
terminal scoring geometry is accounted for. They do not assess the complete
donor-return or penalty distribution.

| Candidate | Event/tail | Observed count | Expected count | Brier ↓ |
| --- | --- | ---: | ---: | ---: |
| Shrunk action weights | turnover_event | 1364 | 1439.6 | 0.014849 |
| Shrunk action weights | offense_touchdown | 2648 | 2721.3 | 0.022569 |
| Shrunk action weights | blocked_kick | 45 | 52.1 | 0.000494 |
| Shrunk action weights | gain_at_least_20 | 4228 | 4103.1 | 0.055570 |
| Shrunk action weights | gain_negative | 6439 | 6017.6 | 0.084114 |
| Unshrunk action control | turnover_event | 1364 | 1356.7 | 0.014835 |
| Unshrunk action control | offense_touchdown | 2648 | 2678.3 | 0.022551 |
| Unshrunk action control | blocked_kick | 45 | 45.6 | 0.000495 |
| Unshrunk action control | gain_at_least_20 | 4228 | 4074.0 | 0.055551 |
| Unshrunk action control | gain_negative | 6439 | 5973.0 | 0.084104 |
| Fixed 10% empirical prior | turnover_event | 1364 | 1572.1 | 0.014879 |
| Fixed 10% empirical prior | offense_touchdown | 2648 | 2777.5 | 0.022574 |
| Fixed 10% empirical prior | blocked_kick | 45 | 80.5 | 0.000503 |
| Fixed 10% empirical prior | gain_at_least_20 | 4228 | 4095.6 | 0.055569 |
| Fixed 10% empirical prior | gain_negative | 6439 | 5989.0 | 0.084116 |
| Geometry ablation | turnover_event | 1364 | 1594.5 | 0.014895 |
| Geometry ablation | offense_touchdown | 2648 | 2800.8 | 0.022587 |
| Geometry ablation | blocked_kick | 45 | 92.8 | 0.000508 |
| Geometry ablation | gain_at_least_20 | 4228 | 4107.2 | 0.055567 |
| Geometry ablation | gain_negative | 6439 | 5958.8 | 0.084131 |
| Earlier global calibration | turnover_event | 1364 | 1462.8 | 0.014857 |
| Earlier global calibration | offense_touchdown | 2648 | 2728.2 | 0.022590 |
| Earlier global calibration | blocked_kick | 45 | 53.0 | 0.000494 |
| Earlier global calibration | gain_at_least_20 | 4228 | 4141.7 | 0.055605 |
| Earlier global calibration | gain_negative | 6439 | 6059.3 | 0.084138 |
| Personnel/box interactions | turnover_event | 1364 | 1558.0 | 0.014875 |
| Personnel/box interactions | offense_touchdown | 2648 | 2776.3 | 0.022579 |
| Personnel/box interactions | blocked_kick | 45 | 70.2 | 0.000499 |
| Personnel/box interactions | gain_at_least_20 | 4228 | 4081.9 | 0.055574 |
| Personnel/box interactions | gain_negative | 6439 | 5965.5 | 0.084120 |
| Personnel main effects | turnover_event | 1364 | 1714.2 | 0.014971 |
| Personnel main effects | offense_touchdown | 2648 | 2877.3 | 0.022637 |
| Personnel main effects | blocked_kick | 45 | 82.9 | 0.000499 |
| Personnel main effects | gain_at_least_20 | 4228 | 4085.7 | 0.055574 |
| Personnel main effects | gain_negative | 6439 | 5980.3 | 0.084121 |
| Fixed v1 blend | turnover_event | 1364 | 1592.9 | 0.014890 |
| Fixed v1 blend | offense_touchdown | 2648 | 2794.2 | 0.022581 |
| Fixed v1 blend | blocked_kick | 45 | 83.9 | 0.000505 |
| Fixed v1 blend | gain_at_least_20 | 4228 | 4081.4 | 0.055564 |
| Fixed v1 blend | gain_negative | 6439 | 5964.3 | 0.084124 |

## Retention rule and limits

A candidate must improve both folds, have a pooled paired NLL interval with upper
endpoint below -0.002, and avoid >5% relative rare-event/tail Brier degradation in
any fold metric with at least 50 observed events. This is a fixed development
screen, not a proof of superiority. Rare actions and rare events remain uncertain;
2024 kickoff changes introduce a genuine chronological shift. A useful aggregate
gain can coexist with a loss for particular actions. No v2 score is reported on
2025, no v1 artifact is overwritten, and no candidate becomes the deployed model
automatically.

A forecast-replayed latest-fold kernel is available through [candidate metadata](candidate.json). It retains the exact earlier training and calibration years; it is a development artifact, not a new deployment or final test.

Reproduce from the repository root with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.v2_research run`
and `uv run python -m football_transition.v2_report`. The declared protocol and
source definitions are checked before reuse; completed runs and native training
checkpoints support restart. Exact local fitted artifacts remain in `experiments/`.
