# Exact-yard completion on corrected chronology

**Selected by the predeclared guards: donor_exact.** This is a conditional
clean run/dropback endpoint study, not a full MDP transition or new untouched test.
All v1–v4 artifacts remain preserved; no2025 rows are modeled or assessed.

The actual baseline sampler has an analytically reconstructed finite yard PMF.
It includes feasibility-if-any filtering, conditional donor pools/backoffs,
successive timing preferences, exp(-field distance/8) weights and integer-uniform
fallback mass. Fixed incomplete/scoring marks use query geometry, not bin
midpoints. The old timing preferences are reproduced as sampler behavior only.
No Monte Carlo approximation is used in any score.

All three candidates keep the same event/bin probabilities, explicitly
conditioned on clean mechanisms and renormalized after removing penalty mass.
Training-only completions use a smoothed action/event/bin hierarchy and a modest
ten-yard field-bucket extension. Missing targets and unclean records are counted
in [coverage](coverage.json); zero-probability observations are never omitted.
Nonfixed action/event support requires20 training labels; rule endpoints remain
deterministic. All67,707 assessed labels use identical rows.

| Law | Exact yard CRPS ↓ | Discrete joint event/yard NLL ↓ | Zero joint mass rows | CRPS delta vs donor [95% game CI] |
| --- | ---: | ---: | ---: | --- |
| donor_exact | 4.021633 | infinite | 196 | +0.000000 [+0.000000, +0.000000] |
| hierarchical | 4.021558 | 3.159918 | 0 | -0.000075 [-0.000135, -0.000017] |
| field_shrunk | 4.021601 | 3.162748 | 0 | -0.000032 [-0.000084, +0.000020] |

An unsmoothed donor law can assign exactly zero probability to an observed yard
within an otherwise supported event/bin. That makes its full-cohort joint log
loss infinite. [Every such observation](zero-mass-observations.csv) is retained;
the JSON reports null plus explicit infinite flags/counts, with no probability
floor or finite-subset score presented as a replacement. A finite NLL for a
completion resolves those support holes; it does not by itself satisfy the
predeclared CRPS promotion rule. The declared rule retains the baseline unless
both-fold CRPS improvements, a pooled upper95% bound below-.005 yards and tail
guards pass. Field complexity additionally needs an upper bound below-.002 yards
versus the hierarchy. [All positive/negative checks](summary.json) are retained.

The folds train2021/calibrate2022/assess2023 and train2021–2022/calibrate2023/
assess2024. Only the existing mechanism weights use earlier calibration; new
completion parameters were fixed before fitting. Confidence intervals use2000
paired game-cluster resamples, seed42, and do not adjust for selection. Per-action,
event and field-bucket results, threshold Brier scores, randomized PIT and
discrete forecast-implied interval coverage appear in [group calibration](group-calibration.json)
and [pooled calibration](calibration.json). Missingness and clean-record selection
may be informative. Extreme-field/rare outcomes and unobserved tails remain limited.

Scores condition on clean event probability; removed penalty mass is reported
per fold, not silently assigned a yard. This cannot estimate missing intended
actions or solve penalty hazards. Endpoint draws do not identify duration,
out-of-bounds, recovery chains or controller runoff. Synthetic endpoint samples
must cite the trained distribution artifact, with no invented historical donor
identity or attached donor marks. Existing kernels remain unchanged.

Exact source snapshots, raw/parent/dataset hashes, seeds, configuration, folds,
forecasts, trained laws and negative outcomes are retained in the tracker.
See [protocol](protocol.json), [manifest](dataset-manifest.json),
[2023 assessment](assess_2023.json), [2024 assessment](assess_2024.json),
and the [reproduction guide](../../docs/exact-yards-v5.md).
