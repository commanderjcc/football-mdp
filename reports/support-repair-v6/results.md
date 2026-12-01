# Separately declared exact-yard support repair

**Qualified research candidate: calibrated_repair.** This is a new support-
repair decision. [V5's report](../exact-yards-v5/results.md), original promotion
decision, models and all earlier artifacts remain unchanged. Small CRPS changes
alone do not establish discrete predictive support.

The repair uses the actual forecast law
`(1-alpha) * exact_donor + alpha * training_hierarchy` inside each fixed
event/bin/field-support cell. It is not a log-score floor. Every feasible integer
receives positive mass; impossible events/bins/yards remain zero. Incompletions
and scoring goal endpoints remain deterministic. The baseline's field weights,
hard timing preferences and fallback law are preserved as the donor component.

One bounded coefficient is fitted on each earlier calibration season, using
convex minimization of actual joint event/yard negative log likelihood over
`0.001<=alpha<=0.25`. Both folds choose **alpha=0.25 at the declared upper bound**.
The cap is not expanded after assessment. A fixed1% mixture is the minimal repair
control; the unchanged full hierarchy is a reference, not a newly fitted model.
The calibrated repair retains75% of the original donor law.

Train2021/calibrate2022/assess2023 and train2021–2022/calibrate2023/assess2024.
Donors and completion counts are training-only; old mechanism weights and the new
coefficient use the earlier calibration season. The exact v5 clean/observed cohort,
targets, support and assessment keys are preserved. All67,707 assessment
plays remain, including every zero-probability baseline case. Exclusions, missing
targets and per-action/event availability appear in [coverage](coverage.json).
Clean-record selection and missing endpoints may be informative.

| Law | Joint exact-yard NLL ↓ | Zero observed mass | Exact yard CRPS ↓ | CRPS change vs donor [95% game CI] |
| --- | ---: | ---: | ---: | --- |
| donor_exact | infinite | 196 | 4.02163315 | +0.00000000 [+0.00000000, +0.00000000] |
| hierarchical_control | 3.159918 | 0 | 4.02155829 | -0.00007486 [-0.00013531, -0.00001695] |
| fixed_repair | 3.181676 | 0 | 4.02163194 | -0.00000121 [-0.00000182, -0.00000063] |
| calibrated_repair | 3.167180 | 0 | 4.02160570 | -0.00002745 [-0.00004261, -0.00001297] |

The baseline's full-cohort joint NLL is infinite, serialized as JSONnull with an
explicit infinite flag and count. No floor, low-probability filtering or finite-
subset replacement is used. [Every zero-support case](zero-support-audit.csv) is
retained:107 lacked that exact yard in the action/event/bin donor pool;89 had
matching donors removed by timing preferences. Both repairs give all196 positive
mass. Their full-cohort losses are finite in calibration and both assessments.

Calibrated minus fixed1% joint NLL is -0.014496, with paired game-bootstrap
95% interval[-0.015994,-0.013099].
The calibrated repair improves this log score in each later fold. Its sharpness
tradeoff passes the separately declared +0.005-yard CRPS noninferiority bound and
threshold Brier guards. [All gates and negative results](summary.json) are retained.
The full hierarchy's log score remains better than the bounded repair: calibrated
minus hierarchy+0.007262 [+0.006305,+0.008174].
Thus this is a qualified baseline-anchored repair, not a claim of an unrestricted
optimum. Active coefficient bounds and this comparison are not hidden.

Scores use analytic finite-support PMFs, not bin midpoints or Monte Carlo score
estimates. [Exhaustive support checks](support-verification.json) cover both
training folds, both actions, every integer field spot1..99 and every allowed
clean event/bin/feasible integer. The positive field-prior component preserves
coarse support; the completion component preserves within-bin support. All
impossible cells stay at exactly zero. [Per-action/event/field calibration](group-calibration.json)
and [pooled calibration](calibration.json) retain threshold/tail Brier scores,
randomized PIT, discrete observed versus forecast-implied interval coverage,
widths and predictive entropy. Intervals use2000 paired game-cluster resamples,
seed42; they do not adjust for repeated historical development or model selection.
Rare/unobserved tails are not established by a support guarantee.

The separate candidate first generates event/bin, then the repaired endpoint.
It has no historical donor identity. Timing, elapsed duration, out-of-bounds and
between-play runoff remain unknown, joint marks explicitly require resolution,
and turnover recovery/possession chains remain unresolved. This does not silently
attach an unrelated donor's marks to a synthetic endpoint or identify their joint
distribution. It is not a complete intended-action/penalty/timing law, and does
not establish counterfactual policy transport.

All historical v1–v5 artifacts are hash-preserved; the existing sampler is not
replaced or deployed. No2025 observations are modeled or assessed, and the already
examined2025 boundary remains historical. Exact source/raw/dataset hashes,
configurations, coefficient fits, seeds, folds, forecasts and negative outcomes
are tracked. See [protocol](protocol.json), [dataset manifest](dataset-manifest.json),
[2023 fold](assess_2023.json), [2024 fold](assess_2024.json), and the
[usage/reproduction guide](../../docs/support-repair-v6.md).
