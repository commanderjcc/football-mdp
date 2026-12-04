# Team-strength strategies on the 2024 holdout

Issue #17 asked whether pregame strength built from betting lines, expected
points or rare-event rates beats PR #11's yards-per-play ratings once the
transition outcome is the target. The [protocol](protocol.md) was committed
before any 2024 play was scored.

## Answer

Every strategy improves the event and gain-bin kernel over the field-band-only
league model. **None beats PR #11 under the fixed rule**, so the
recommendation is to keep `yards_ridge`.

- **Market lines** are the best on every pooled metric. They improve joint NLL
  over league by 1.92 mnats per play [1.20, 2.65], against 1.48 [0.64, 2.25]
  for PR #11. The paired gain over PR #11 is 0.45 mnats [−0.22, 1.13], an
  interval that includes zero.
- **EPA and success-rate ridges** match PR #11. Their differences are within
  ±0.11 mnats, and every interval includes zero. Swapping the target does not
  reduce the noise that capped PR #11.
- **Rare-event rates** beat league, but they are the weakest strategy against
  PR #11 on joint NLL: +0.34 mnats [−0.25, +0.89].

These gains are small. 1.5 mnats is about 0.06% of the 2.507-nat baseline.
Pregame team strength explains little of the per-play outcome once field
position is known.

## Pooled results

34,358 plays across 285 games, September 5, 2024 through February 9, 2025,
including the postseason. History at the first forecast ended February 11,
2024. Every scored team role had ridge support. The matched cohort drops 9
of PR #11's 34,367 holdout plays that lack an explainable target or whose
action label disagrees.


| Strategy | Joint NLL (nats) | Event NLL (nats) | RMSE (yards) |
| --- | ---: | ---: | ---: |
| league | 2.5071 | 0.6794 | 8.5504 |
| yards_ridge | 2.5056 | 0.6792 | 8.5397 |
| epa_ridge | 2.5057 | 0.6792 | 8.5405 |
| success_ridge | 2.5055 | 0.6789 | 8.5425 |
| market_implied | 2.5052 | 0.6787 | 8.5363 |
| rare_event_rates | 2.5060 | 0.6789 | 8.5419 |
| yards_ridge_native | — | — | 8.5401 |

| Comparison | Δ joint NLL, mnats (95% CI) | Δ event NLL, mnats (95% CI) | Δ MSE, yards² (95% CI) |
| --- | ---: | ---: | ---: |
| yards_ridge − league | -1.48 [-2.25, -0.64] | -0.28 [-0.78, +0.25] | -0.1821 [-0.2847, -0.0826] |
| epa_ridge − league | -1.36 [-2.07, -0.64] | -0.24 [-0.73, +0.29] | -0.1689 [-0.2543, -0.0837] |
| success_ridge − league | -1.57 [-2.28, -0.88] | -0.55 [-1.11, +0.01] | -0.1339 [-0.2135, -0.0542] |
| market_implied − league | -1.92 [-2.65, -1.20] | -0.74 [-1.19, -0.28] | -0.2396 [-0.3359, -0.1460] |
| rare_event_rates − league | -1.14 [-1.93, -0.30] | -0.58 [-1.12, -0.02] | -0.1449 [-0.2266, -0.0673] |
| epa_ridge − yards_ridge | +0.11 [-0.31, +0.56] | +0.04 [-0.21, +0.31] | +0.0132 [-0.0308, +0.0606] |
| success_ridge − yards_ridge | -0.09 [-0.62, +0.43] | -0.27 [-0.66, +0.08] | +0.0483 [-0.0071, +0.1019] |
| market_implied − yards_ridge | -0.45 [-1.13, +0.22] | -0.46 [-0.89, -0.03] | -0.0575 [-0.1303, +0.0130] |
| rare_event_rates − yards_ridge | +0.34 [-0.25, +0.89] | -0.30 [-0.73, +0.14] | +0.0373 [-0.0074, +0.0838] |
| yards_ridge_native − league | — | — | -0.1752 [-0.2782, -0.0741] |

Differences are per play, and negative favors the first strategy. Joint and
event NLL differences are in millinats (mnats). Intervals are 95% percentile
intervals from 2,000 whole-game resamples (seed 20241201), with the fitted
models held fixed. They are unadjusted for the five comparisons.

`yards_ridge_native` is PR #11's own forecast, league + offense − defense.
On this cohort it reproduces PR #11's reported RMSE of 8.540 against 8.550
for league. The other RMSE rows use an OLS map of each strategy's features,
fit on 2022–2023. On yards, too, the market lines are best, and their gain
over PR #11 is not significant: −0.058 yd² [−0.130, +0.013].

## By action (descriptive)

### run (13,642 plays, 285 games)

| Strategy | Joint NLL (nats) | Event NLL (nats) | RMSE (yards) |
| --- | ---: | ---: | ---: |
| league | 2.4670 | 0.1459 | 6.3382 |
| yards_ridge | 2.4658 | 0.1458 | 6.3309 |
| epa_ridge | 2.4658 | 0.1462 | 6.3316 |
| success_ridge | 2.4655 | 0.1460 | 6.3327 |
| market_implied | 2.4654 | 0.1458 | 6.3322 |
| rare_event_rates | 2.4665 | 0.1457 | 6.3334 |
| yards_ridge_native | — | — | 6.3300 |

| Comparison | Δ joint NLL, mnats (95% CI) | Δ event NLL, mnats (95% CI) | Δ MSE, yards² (95% CI) |
| --- | ---: | ---: | ---: |
| yards_ridge − league | -1.16 [-2.11, -0.16] | -0.15 [-0.66, +0.37] | -0.0926 [-0.1463, -0.0347] |
| epa_ridge − league | -1.19 [-2.13, -0.17] | +0.22 [-0.25, +0.68] | -0.0840 [-0.1294, -0.0367] |
| success_ridge − league | -1.45 [-2.43, -0.52] | +0.04 [-0.23, +0.31] | -0.0694 [-0.1123, -0.0256] |
| market_implied − league | -1.56 [-2.40, -0.76] | -0.17 [-0.34, -0.00] | -0.0766 [-0.1147, -0.0383] |
| rare_event_rates − league | -0.48 [-1.47, +0.51] | -0.25 [-0.90, +0.40] | -0.0611 [-0.1064, -0.0153] |
| epa_ridge − yards_ridge | -0.03 [-0.73, +0.67] | +0.36 [+0.04, +0.71] | +0.0085 [-0.0231, +0.0424] |
| success_ridge − yards_ridge | -0.30 [-1.15, +0.53] | +0.18 [-0.23, +0.61] | +0.0232 [-0.0159, +0.0629] |
| market_implied − yards_ridge | -0.41 [-1.42, +0.58] | -0.03 [-0.48, +0.47] | +0.0160 [-0.0337, +0.0640] |
| rare_event_rates − yards_ridge | +0.68 [-0.02, +1.31] | -0.11 [-0.53, +0.30] | +0.0315 [-0.0016, +0.0651] |
| yards_ridge_native − league | — | — | -0.1038 [-0.1714, -0.0306] |

### dropback (20,716 plays, 285 games)

| Strategy | Joint NLL (nats) | Event NLL (nats) | RMSE (yards) |
| --- | ---: | ---: | ---: |
| league | 2.5335 | 1.0308 | 9.7364 |
| yards_ridge | 2.5318 | 1.0304 | 9.7240 |
| epa_ridge | 2.5320 | 1.0302 | 9.7249 |
| success_ridge | 2.5319 | 1.0298 | 9.7274 |
| market_implied | 2.5314 | 1.0297 | 9.7186 |
| rare_event_rates | 2.5319 | 1.0300 | 9.7261 |
| yards_ridge_native | — | — | 9.7250 |

| Comparison | Δ joint NLL, mnats (95% CI) | Δ event NLL, mnats (95% CI) | Δ MSE, yards² (95% CI) |
| --- | ---: | ---: | ---: |
| yards_ridge − league | -1.69 [-2.85, -0.50] | -0.37 [-1.17, +0.49] | -0.2411 [-0.4050, -0.0855] |
| epa_ridge − league | -1.48 [-2.52, -0.45] | -0.54 [-1.32, +0.28] | -0.2248 [-0.3667, -0.0895] |
| success_ridge − league | -1.64 [-2.67, -0.59] | -0.94 [-1.84, -0.03] | -0.1763 [-0.3054, -0.0514] |
| market_implied − league | -2.16 [-3.24, -1.12] | -1.12 [-1.86, -0.35] | -0.3471 [-0.5062, -0.1898] |
| rare_event_rates − league | -1.57 [-2.75, -0.35] | -0.79 [-1.62, +0.02] | -0.2000 [-0.3335, -0.0696] |
| epa_ridge − yards_ridge | +0.21 [-0.31, +0.75] | -0.17 [-0.51, +0.20] | +0.0163 [-0.0530, +0.0895] |
| success_ridge − yards_ridge | +0.05 [-0.65, +0.69] | -0.58 [-1.15, -0.06] | +0.0648 [-0.0219, +0.1501] |
| market_implied − yards_ridge | -0.47 [-1.36, +0.45] | -0.75 [-1.43, -0.07] | -0.1059 [-0.2239, +0.0129] |
| rare_event_rates − yards_ridge | +0.12 [-0.74, +0.94] | -0.42 [-1.07, +0.23] | +0.0411 [-0.0290, +0.1140] |
| yards_ridge_native − league | — | — | -0.2222 [-0.3875, -0.0641] |

The market lines' edge over PR #11 is mostly in dropback event probabilities:
−0.75 mnats [−1.43, −0.07]. That is consistent with lines pricing QB quality
and pass protection. Under the protocol, action and event splits are
descriptive and do not change the recommendation.

## Addendum: game-dominance rating (descriptive)

Added after this holdout had been scored. See the [protocol addendum](protocol.md#addendum-game-dominance-rating-added-after-2024-was-scored).
The rerun scored the same 34,358 plays and reproduced the displayed
preregistered results and recommendation.

| Group | Joint NLL (nats) | Δ joint vs league, mnats | Δ joint vs yards_ridge, mnats | Δ event vs yards_ridge, mnats | RMSE (yards) |
| --- | ---: | ---: | ---: | ---: | ---: |
| pooled | 2.5066 | -0.53 [-1.12, +0.06] | +0.95 [+0.34, +1.57] | +0.51 [+0.12, +0.91] | 8.5433 |
| run | 2.4668 | -0.16 [-0.81, +0.51] | +0.99 [+0.01, +1.97] | +0.48 [-0.00, +0.96] | 6.3352 |
| dropback | 2.5327 | -0.77 [-1.64, +0.09] | +0.92 [+0.14, +1.76] | +0.53 [-0.04, +1.15] | 9.7274 |

The rating is the weakest strategy on joint NLL. It would not clear league
under the protocol's rule, and it is worse than PR #11 by 0.95 mnats
[0.34, 1.57]. It reduces yards error against league by 0.121 yd²
[0.053, 0.193]. The fitted signs are as expected. Offenses gain more yards
when their own rating is higher and fewer when the opponent's rating is
higher. In the 269 games with a regulation winner, the pregame rating picks
the winner 66.9% of the time, against 54.3% for always picking the home team.
Its forecast correlates 0.38 with the game's logit dominance over all 285 games (0.39 over the 269 with a regulation winner).
One game-level number per team carries less per-play information
than play-level ridges or market lines. It needs no betting data, so it is
still available as a candidate feature where lines are missing.

## Notes

- **QB adjustment skipped.** The cached play-by-play has no pregame starter.
  Reading the starter from in-game plays leaks benchings and injuries, and a
  clean version needs depth-chart or injury data. The market lines already
  price announced QB changes, and they are the strongest strategy here.
- **Market features are matchup-level.** One game line cannot split a team's
  offense from its opponent's defense. The features are the offense's implied
  points for and against in that game. nflverse gives one closing
  `spread_line` and `total_line` per game. All 1,139 games from 2021 to 2024
  had both.
- **Design choice on non-holdout data.** On a 2022 → 2023 development split,
  a single 150-class multinomial with free per-class strength coefficients
  made every strategy worse in joint NLL while improving event NLL. The
  protocol's factorized kernel (event logit × field-band gain table with a
  one-coefficient tilt per feature and event) replaced it before 2024 was
  scored.
- 2024 has served as validation elsewhere, so this is a feature holdout, not
  a final test. No 2025 data is read.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python \
  scripts/mdp_optimized/report_team_strength_strategies.py --raw-dir data/raw
```

The rerun used Linux x86_64, Python 3.12.16, uv 0.13.9, NumPy 2.5.5,
pandas 3.1.2, PyArrow 26.0.1, SciPy 1.18.1, and scikit-learn 1.9.1.
NumPy and SciPy used the Haswell OpenBLAS kernels with one thread each.
The game bootstrap used 2,000 replicates with seed 20241201.

[Benchmark JSON](benchmark.json) records the SHA-256 and source URL of each
nflverse play-by-play file, cohort counts, the gain-tilt and yards coefficients, and every
aggregate score. Only aggregate evidence is committed. The nflverse and
nflfastR terms apply: [nflverse data terms](https://nflverse.nflverse.com/#data).
