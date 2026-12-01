# Historical kicker ability: bounded development study

**Retain the distance-only research control and the saved joint transition portfolio.** Two strictly historical, partially pooled kicker offsets improve average development scores slightly, but neither meets the declared uncertainty rule. This is useful weak/negative evidence, not proof that kickers have equal ability.

## Caller and target contract

The physical actor input is the **intended kicker supplied by the caller before the attempt**. The retrospective benchmark assumes the recorded kicker was available as that input; the source does not establish a live intended-player feed. The API never automatically reads a realized `kicker_player_id` from a query frame. Unspecified, missing and unseen actors use the population distance curve exactly.

```python
snapshot = model.snapshot("2024-10-01")
p = snapshot.predict_proba(frame, intended_kicker_ids=[intended_kicker_id])
explanation = snapshot.explain(35, intended_kicker_id=intended_kicker_id)
```

The target is P(make | clean, penalty-free, unblocked ordinary attempt). Blocked, ambiguous, deleted and fair-catch free kicks remain outside this binary cohort. This probability cannot be used as unconditional three-point scoring probability or replace the joint mechanism/field-position transition. Conditioning on clean/unblocked outcomes may itself select the sample.

## Explainable model and history

The population log-odds curve uses four clipped linear ramps of snap-to-goal distance, with knots at 0, 15, 30, 45 and 100 yards. Nonpositive slopes preserve monotonicity. Each fold fits this curve once, with slope L2 precision 1, and reuses identical coefficients for all candidates. Distance is `yardline_100`, not realized kick distance; it omits the holder's exact placement. A constant actor offset preserves the shape.

```text
logit P(make | distance d, intended kicker k) = f_train(d) + b_k
b_k = argmin_b sum_prior_dates[log(1 + exp(f_train(d_i)+b)) - y_i*(f_train(d_i)+b)] + lambda*b*b/2
lambda = 4 or 16; prior standard deviation = 0.5 or 0.25 log-odds
```

This is a fixed-prior MAP model, partially pooling each kicker toward the population. There is no learned player-rating coefficient or future season-total feature. The scalar root uses Brent's method (`xtol=1e-11`, `rtol=1e-12`). The population curve uses bounded L-BFGS-B, at most 500 iterations, `ftol=1e-12`, `gtol=1e-7`; all three population fits converged (28–29 iterations). No tactical down, yards-to-go, clock, score, team, weather or post-snap predictor is added.

At the start of every validation date, the offset uses only games with a strictly earlier recorded date. Every attempt in every game that date is forecast before any of its outcomes enters history. Earlier validation dates may update later dates; the population curve stays frozen through the training fold. This evaluates a declared sequential update policy. Current-game, same-date and future outcomes never enter a forecast. Dates are game-date proxies, without finalized-stat publication timestamps; deployment needs an as-of feed of completed prior games. History starts in 2018, so 'new' means unseen here, not necessarily an NFL debut.

Explanations expose the distance contributions, shrunk offset, prior attempt/miss counts, last history date, historical distance range, distance-bin support, and conditional Laplace standard error. That approximation conditions on the population curve and chosen prior; it is not a validated skill or predictive interval. The offset can absorb holder, line, stadium, weather, team selection and era effects, so it is not a causal estimate of intrinsic kicker skill.

## Provenance, cohort and splits

The study joins raw nflverse/nflfastR `game_date` and `kicker_player_id` by unique game/play keys to the previous immutable ordinary-FG cohort. Source URLs, retrieval times and exact raw/derived SHA-256 hashes are in [the dataset manifest](kicker_dataset.json). No actor-completeness filter is applied. All 7,214 retained attempts have dates and recorded actors. The previous 7,333-row cohort remains unchanged; the new strict calendar cutoff excludes its 119 season-2024 attempts dated in 2025. The final validation subset ends 2024-12-30. Raw season files contain later rows, which are excluded before fitting or forecasting.

| Training seasons | Validation season | Training attempts | Validation attempts | Games |
| --- | --- | ---: | ---: | ---: |
| 2018–2021 | 2022 | 4,033 | 1,075 | 282 |
| 2018–2022 | 2023 | 5,108 | 1,083 | 281 |
| 2018–2023 | 2024 | 6,191 | 1,023 | 253 |

The same rows, targets, distance capacity and historical support apply to all three specifications. These are retrospective chronological development folds, not fresh final tests. The 2025 holdout was examined previously; this batch creates no new calendar-2025 or season-2025 forecasts and makes no untouched-test claim. The fixed batch used three population fits and nine saved model runs, one CPU/BLAS thread, seed 42 and a 600-second wall budget. No further candidates were added.

## Proper scores and uncertainty

Pooled validation: **3,181 attempts in 816 games; 421 misses**. Lower NLL and Brier are better. Intervals resample paired game clusters (2,000 replicates, seed 42). They are nominal, unadjusted for the two candidates, and do not capture cross-game dependence from recurring actors or sequential history updates.

| Model | NLL | Brier | ΔNLL versus distance [95% interval] | ΔBrier [95% interval] |
| --- | ---: | ---: | --- | --- |
| Distance only | 0.335858 | 0.103391 | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| Kicker offset, precision 4 | 0.334557 | 0.102700 | -0.001300 [-0.004211, +0.001666] | -0.000691 [-0.001662, +0.000334] |
| Kicker offset, precision 16 | 0.334584 | 0.102863 | -0.001273 [-0.002748, +0.000328] | -0.000529 [-0.001052, +0.000036] |

The frozen rule required a pooled paired-NLL 95% upper bound below zero and improvement in at least two of three folds. Precision 4 improves two folds and precision 16 improves all three, but both upper bounds exceed zero. Neither qualifies.

| Validation season | Distance NLL | Precision 4 NLL | Precision 16 NLL |
| --- | ---: | ---: | ---: |
| 2022 | 0.326549 | 0.326758 | 0.325792 |
| 2023 | 0.317827 | 0.315544 | 0.316465 |
| 2024 | 0.364728 | 0.362882 | 0.363006 |

## Calibration and support

| Model | Observed make rate | Mean predicted make rate | Expected misses | Observed misses |
| --- | ---: | ---: | ---: | ---: |
| Distance only | 86.77% | 84.70% | 486.6 | 421 |
| Kicker offset, precision 4 | 86.77% | 85.88% | 449.3 | 421 |
| Kicker offset, precision 16 | 86.77% | 85.42% | 463.7 | 421 |

All models underpredict pooled makes. Actor offsets reduce this aggregate gap, which can also reflect population drift rather than stable player heterogeneity. Complete per-fold and pooled probability-bin reliability counts and scores are in [the benchmark JSON](kicker_benchmark.json). The following overlapping groups show support and paired ΔNLL; they are descriptive, not separate selection tests.

| Group | Attempts | Games | Precision 4 ΔNLL [95% interval] | Precision 16 ΔNLL [95% interval] |
| --- | ---: | ---: | --- | --- |
| Known actor, prior ≥1 | 3134 | 812 | -0.001320 [-0.004168, +0.001678] | -0.001292 [-0.002740, +0.000333] |
| Unseen actor | 47 | 19 | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| Prior 1–9 | 122 | 53 | +0.000426 [-0.008009, +0.009793] | -0.000098 [-0.002518, +0.002599] |
| Prior ≥30 | 2756 | 782 | -0.000860 [-0.003805, +0.002188] | -0.001167 [-0.002769, +0.000460] |
| Current distance bin: prior <5 | 244 | 127 | +0.001979 [-0.006386, +0.010466] | +0.001110 [-0.002027, +0.004426] |
| Snap-to-goal ≥35 yards | 394 | 302 | -0.002567 [-0.013437, +0.008473] | -0.002085 [-0.007824, +0.004042] |
| Snap-to-goal ≥45 yards | 10 | 10 | +0.072637 [-0.045904, +0.174730] | +0.040739 [-0.014870, +0.089111] |

All 47 unseen-actor attempts (19 games, two misses) fall back exactly; this small group cannot establish new-kicker calibration. Sparse distance-bin support does not improve on average with either offset. At snap-to-goal ≥45 yards there are only ten attempts and eight misses; both offsets worsen point NLL. This is insufficient evidence for extreme-distance actor effects. Distance bins use boundaries 0/15/30/45/100 yards and are not official kick-distance categories.

| Model | Predicted P(make) ≥.98: attempts | Observed misses | Expected misses |
| --- | ---: | ---: | ---: |
| Distance only | 563 | 7 | 6.16 |
| Kicker offset, precision 4 | 604 | 10 | 6.26 |
| Kicker offset, precision 16 | 593 | 8 | 6.34 |

These high-confidence bins are model-dependent subsets; changing membership prevents a direct same-row causal comparison. Rare-miss and extreme-distance calibration remains uncertain.

## Tracking and retained limitation

Dataset ID: `367b675cfcf0d45769826ae4c3d787ffdf023a159012cb82b8e2529c3063d2d0`. The benchmark JSON records each run ID, source snapshot, model and prediction-ledger hash, exact curve coefficients, solver settings and seed. Each saved model contains training history only; the ledger records the actual game-start posterior and history cutoff used in validation. No end-of-validation player rating is deployed. The report audit checks all nine runs, matched rows/labels/support and identical population curves, same-date freezes, zero temporal violations and exact unseen fallback. It also verifies the original deployment and prior report/cohort hashes.

The most valuable remaining limitation for the full MDP is the penalty intended-action/exposure identification gap documented in [the penalty audit](penalty_report.md). A controller must inspect that support contract and surface unresolved probability/enforcement, rather than treating unsupported transitions as zero probability. For kicker-specific deployment, additional data must establish pre-attempt intended identity and prior-game stat availability; more extreme-distance attempts are also needed. This study retains the simpler model and adds no full-kernel performance claim.
