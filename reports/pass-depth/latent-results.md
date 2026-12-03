# Latent short/deep pass calls

The tables below record the original latent audit. The December 2026 owner
decision added a [timing rule](nonthrow-timing.md) for sacks and scrambles.
The current export includes both the original probabilities and the timing labels.

## Findings

The default assigns 29.0% deep mass across 98,103 candidate dropbacks at the
15-yard cut. First-read and designed-target anchors are 27.0% deep, unanchored
throws receive 30.3% deep mass, sacks receive 27.5%, and scrambles receive
27.6%.
The earlier unconstrained fit assigned 51.4% deep mass overall. Adding read
evidence to the revised fit gives 31.8% overall and 98.0% on throwaways,
illustrating how strongly read can drive assignments where no labels are
available.

At the 15-yard cut, transferring the throw trajectory likelihood changes
individual sack and scramble probabilities by up to 49.0 percentage points
and moves 616 of 2,180 nonthrows between 2022 film-sampling terciles.
In the longest elapsed-time bin (over 5 seconds), the transfer uses 282
tracked throws with 12 proxy anchors and applies to 195 sacks and scrambles.

At 15 yards, pooled prior shifts move total deep mass from 21.5% to 38.0%.
Halving nonthrow odds puts both the deep sack rate and the deep scramble rate
below their short counterparts in every season. Doubling those odds reverses
both comparisons in every season. The same reversals hold at 20 yards.

On 9,880 held-out 2024 first-read throws, the 15-yard fit scores 0.524 log loss,
an improvement of 0.068 nats over the training prevalence (95% whole-game
bootstrap interval 0.058 to 0.078). Its mean probability is 21.8% against 27.8%
observed deep. Revealing tracking on the 2022 first-read holdout improves log
loss by 0.007 nats at 15 yards and 0.004 at 20 yards. These checks score the
throw proxy. The weights remain experimental pending film validation under #55.

## Method

Fit a binary latent call model to clean NFL dropbacks in 2021–2025, including
postseason games present in the archive. The [action definition](../../docs/pass-depth.md)
uses a provisional FTN code-1-or-DES air-yard proxy and keeps known screens and
RPOs outside the binary fit. The input covers pass plays, sacks, scrambles and
other plays marked as dropbacks, excluding deleted and aborted plays, flagged
penalties, spikes, kneels, tries and special teams. Screen/RPO status is
unverified wherever charting is absent. The original study required verified
FTN eligibility for its portable cohort, so its denominators differ.

The logistic call prior uses down, distance, field position, shotgun, offensive
formation and parsed personnel. The only team-history term is the offense's
realized deep-throw fraction at the current cut through the previous date,
shrunk toward 15% with 30 pseudo-attempts. Same-day plays are excluded.
Numeric features are standardized on the training anchors, with missing values
set to the training mean on the standardized scale. Formation uses one-hot
coding. The prior uses an L2 penalty of 1 on coefficients other than the
intercept and stays fixed during EM.

On training throws, the E step estimates call probabilities from the prior,
throw timing and tracked depth. The M step updates the evidence tables with
posterior responsibilities, keeping anchors at their observed proxy label.
Evidence tables have one pseudo-observation in each cell. The default uses
read information to select proxy anchors. The read-included sensitivity refits
the throw likelihoods with first, designed, later, checkdown, scramble drill,
throwaway and unresolved categories as additional evidence. Both fits omit
missing evidence and retain the same prior and anchor labels.

BDB tracking measures the second-deepest offensive WR/TE/RB/FB from the
snap ball position at 1.5 or 2.5 seconds, using the latest complete landmark
strictly before the outcome endpoint. The roster-position set comes from
players tracked at the snap, and it can include blockers. It is available
even when route charting is absent. Roster position alone defines the tracked skill group.
The timing and trajectory signals are distinct. Elapsed time uses BDB
event markers for release, sack or scramble start where compatible, and
participation time-to-throw as a fallback on throws. Sack and scramble
timing is available only in BDB and selects the trajectory context for the
transfer sensitivity. Timing bins start at 1.5, 2.5, 3.5
and 5.0 seconds, and trajectory bins start at 2, 5, 8 and 12 yards. A
landmark is unavailable if the required endpoint is missing or ambiguous,
or if a play stopped before the landmark. BDB is limited to 2022 weeks 1–9.

Each holdout masks the air-yard label on first-read throws. The 2022
evaluation trains through Week 6 and scores Weeks 7–9. The 2024 evaluation
trains through 2023. The test plays' other evidence is retained. Log loss
is in nats. The prevalence baseline uses training anchors. Masking
trajectory tests its contribution under the same fitted model. Reliability
and log-loss intervals use 2,000 whole-game bootstrap samples with the fit
held fixed.

The full-cohort fits supply the export and the sensitivity audit. The pooled
prior sensitivity multiplies deep-call prior odds by 0.5 or 2 on all
unanchored rows, holding evidence likelihoods fixed. The nonthrow stress test
multiplies posterior odds by the same factors on sacks and scrambles alone.
The deep-mass table averages posterior weights within each displayed group.
Checkdowns and throwaways are subsets of unanchored throws. Each short or deep
event rate divides the event's assigned mass by the total candidate mass
assigned to that call in the corresponding cohort.

## Identification

The only depth labels come from eligible first-read or designed-target
throws (FTN `1` or `DES`). Air yards are a proxy for the primary concept on
those plays. The prior is trained on those throws alone. That selection may
bias it if a quarterback's chance of throwing to the primary target differs
by called depth, even after accounting for the pre-snap features. The labels
also depend on the provisional interpretation of the FTN codes.

The data have no depth labels for later reads, checkdowns, scramble drills,
throwaways, sacks or scrambles. EM can assign those plays to a call category
and then learn evidence that reinforces the same assignment. We leave read
out of the default likelihood and set the outcome and nonthrow timing
likelihood ratios to one. These terms add zero to the log odds for either call
because the data offer no labeled basis for learning call-specific sack or
scramble rates or timing distributions. Nonthrows also stay out of the
evidence fit.

The default assigns sacks and scrambles their fixed pre-snap probabilities,
including plays with receiver tracking. The trajectory-transfer sensitivity
applies the throw likelihood at the same landmark and elapsed-time bin to
sacks and scrambles with tracking. It compares absolute probability and
percentile-rank shifts with the default and counts changes in film-sampling
tercile. Ranks include all 2022 sacks and scrambles within each outcome, so a
play can move when other plays in its group change. The tracking window covers
2022 weeks 1–9, and the tracking ablation scores first-read throws only. Film
labels under #55 are needed to establish how well these weights recover called
depth on nonthrows and other unanchored plays.

## Reproduction and film review

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/mdp_optimized/audit_latent_pass_depth.py \
  --pbp-root "$PBP_ROOT" --ftn-root "$FTN_ROOT" --bdb-root "$BDB_ROOT" \
  --players "$BDB_PLAYERS"
```

Use the archived nflverse PBP and participation parquet for 2021–2025,
FTN charting parquet for 2022–2024, and BDB games, plays and tracking for
2022 weeks 1–9. The BDB player-position file was available in the
Prevent film worktree. Pass `--players` if it is stored separately from
the BDB archive. The BDB input hashes match the archived
[offensive-action manifest](../offensive-actions/inputs.json). FTN charting is credited to FTN Data via nflverse under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Tracking is from the [NFL Big Data Bowl 2025](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025).

The ignored `data/pass-depth-film/posteriors.parquet` includes play IDs,
eligibility, proxy anchor, evidence flags, timing source, landmark and
`p_deep` / `p_deep_20` for every eligible candidate. Known screens and RPOs
have null short/deep probabilities. The full fit includes the holdout
seasons, so use the separate chronological scores to assess generalization.

The ignored `data/pass-depth-film/blinded.csv` is sorted by game and play
ID. One sack and one scramble are drawn from each within-outcome pre-snap prior
tercile in each season, for 30 plays. For each play, ask **Were the primary
routes designed deep (15+ yards) or short?** Record “unclear” when film
cannot distinguish the primary concept. The unblinding file is
`data/pass-depth-film/key.csv`. The committed list contains IDs only.
Independent charting of throws and checkdowns and resolution of the FTN
read mapping were part of the original #55 film plan.

## Coverage

| Season | Clean | Known screen | Known RPO | Candidate | Unknown screen/RPO | Anchors | Charted read | Throw timing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 21505 | 0 | 0 | 21505 | 21505 | 0 | 0 | 19301 |
| 2022 | 20959 | 1496 | 1053 | 18410 | 0 | 9168 | 16230 | 16230 |
| 2023 | 21422 | 1891 | 562 | 18969 | 0 | 9552 | 16525 | 16444 |
| 2024 | 20723 | 1596 | 369 | 18758 | 0 | 10121 | 16310 | 16260 |
| 2025 | 20461 | 0 | 0 | 20461 | 20461 | 0 | 0 | 17972 |

| 2022 weeks 1–9 | Candidate | Tracked timing | Latest 1.5 s | Latest 2.5 s |
| --- | --- | --- | --- | --- |
| sack | 625 | 513 | 11 | 502 |
| scramble | 409 | 362 | 36 | 326 |
| throw | 7662 | 7234 | 2938 | 4158 |

## 15-yard cut

### Chronological first-read calibration

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 2022 weeks 7–9 | 1263 | 42 | 20.8% | 26.8% | 0.508 [0.460, 0.554] | 0.074 [0.046, 0.102] | 0.007 [0.000, 0.014] | 105 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 701 | 6.0% | 12.3% [9.9%, 14.7%] |
| 0.1–0.2 | 64 | 13.8% | 15.6% [8.3%, 23.3%] |
| 0.2–0.3 | 88 | 24.6% | 33.0% [22.5%, 43.5%] |
| 0.3–0.4 | 176 | 36.1% | 46.0% [38.3%, 54.0%] |
| 0.4–0.5 | 115 | 43.9% | 51.3% [42.5%, 61.0%] |
| 0.5–0.6 | 52 | 54.5% | 51.9% [39.6%, 64.8%] |
| 0.6–0.7 | 30 | 65.1% | 60.0% [44.8%, 75.0%] |
| 0.7–0.8 | 26 | 74.6% | 76.9% [57.1%, 93.8%] |
| 0.8–0.9 | 11 | 82.0% | 81.8% [50.0%, 100.0%] |

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 2024 season | 9880 | 284 | 21.8% | 27.8% | 0.524 [0.510, 0.538] | 0.068 [0.058, 0.078] | 0.000 [0.000, 0.000] | 63 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 3951 | 7.0% | 14.1% [13.0%, 15.3%] |
| 0.1–0.2 | 2373 | 12.3% | 15.8% [14.3%, 17.3%] |
| 0.2–0.3 | 305 | 25.1% | 24.6% [19.8%, 29.7%] |
| 0.3–0.4 | 1249 | 35.7% | 50.6% [47.3%, 53.5%] |
| 0.4–0.5 | 840 | 43.9% | 50.6% [47.1%, 54.1%] |
| 0.5–0.6 | 756 | 55.3% | 54.5% [50.8%, 58.2%] |
| 0.6–0.7 | 226 | 63.5% | 64.6% [57.7%, 71.3%] |
| 0.7–0.8 | 171 | 74.2% | 70.2% [63.0%, 77.3%] |
| 0.8–0.9 | 9 | 82.9% | 66.7% [33.3%, 100.0%] |

### Full-cohort fits and prior-odds sensitivity

Default EM converged after 72 iterations.

Read included EM converged after 50 iterations.

In a diagnostic refit using only anchors for the throw timing and trajectory tables, deep mass rose from 29.0% to 34.0%.

| Fit or sensitivity | Deep mass | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- |
| Default | 29.0% | 7.0% | 6.5% | 5.2% | 4.8% |
| Read included | 31.8% | 7.3% | 6.0% | 5.4% | 4.4% |
| Prior odds ×0.5 | 21.5% | 7.4% | 5.2% | 5.4% | 3.8% |
| Prior odds ×2 | 38.0% | 6.4% | 7.7% | 4.7% | 5.7% |

### Nonthrow trajectory-transfer sensitivity

| 2022 outcome | N | With trajectory | Default deep mass | Transfer deep mass | Max probability shift (pp) | Median rank shift (pp) | Max rank shift (pp) | Changed tercile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sack | 1301 | 513 | 27.1% | 27.1% | 49.0 | 5.6 | 87.3 | 368 |
| scramble | 879 | 362 | 26.5% | 26.0% | 49.0 | 6.0 | 92.3 | 248 |

### Nonthrow-only allocation stress by season

| Cut | Season | Nonthrow odds | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 2021 | 0.5 | 7.0% | 3.4% | 4.8% | 2.4% |
| 15 | 2021 | 1.0 | 6.2% | 5.7% | 4.3% | 3.9% |
| 15 | 2021 | 2.0 | 5.1% | 8.5% | 3.5% | 5.8% |
| 15 | 2022 | 0.5 | 8.4% | 3.9% | 5.7% | 2.6% |
| 15 | 2022 | 1.0 | 7.4% | 6.4% | 5.0% | 4.2% |
| 15 | 2022 | 2.0 | 6.0% | 9.3% | 4.1% | 6.2% |
| 15 | 2023 | 0.5 | 8.8% | 4.4% | 6.3% | 3.0% |
| 15 | 2023 | 1.0 | 7.7% | 7.1% | 5.5% | 4.9% |
| 15 | 2023 | 2.0 | 6.3% | 10.2% | 4.5% | 7.1% |
| 15 | 2024 | 0.5 | 8.7% | 4.1% | 6.7% | 3.3% |
| 15 | 2024 | 1.0 | 7.6% | 6.7% | 5.9% | 5.3% |
| 15 | 2024 | 2.0 | 6.2% | 9.7% | 4.7% | 7.7% |
| 15 | 2025 | 0.5 | 7.3% | 4.3% | 5.9% | 3.6% |
| 15 | 2025 | 1.0 | 6.4% | 6.9% | 5.2% | 5.7% |
| 15 | 2025 | 2.0 | 5.2% | 10.0% | 4.2% | 8.2% |

### Deep mass by season and outcome

Deep mass is mean posterior probability within each group. A dash means no plays.

| Season | Fit or sensitivity | All | Anchored throws | Unanchored throws | Checkdowns | Throwaways | Sacks | Scrambles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | Default | 29.0% | 27.0% | 30.3% | 35.7% | 35.3% | 27.5% | 27.6% |
| All | Read included | 31.8% | 27.0% | 35.1% | 27.8% | 98.0% | 27.5% | 27.6% |
| All | Prior odds ×0.5 | 21.5% | 27.0% | 19.8% | 23.6% | 23.7% | 16.2% | 16.2% |
| All | Prior odds ×2 | 38.0% | 27.0% | 42.6% | 49.2% | 48.3% | 42.7% | 42.7% |
| All | Nonthrow odds ×0.5 | 27.7% | 27.0% | 30.3% | 35.7% | 35.3% | 16.2% | 16.2% |
| All | Nonthrow odds ×2 | 30.8% | 27.0% | 30.3% | 35.7% | 35.3% | 42.7% | 42.7% |
| 2021 | Default | 27.6% | — | 27.8% | — | — | 25.8% | 25.8% |
| 2021 | Read included | 28.7% | — | 29.0% | — | — | 25.8% | 25.8% |
| 2021 | Prior odds ×0.5 | 17.6% | — | 17.9% | — | — | 15.0% | 15.0% |
| 2021 | Prior odds ×2 | 39.8% | — | 39.7% | — | — | 40.6% | 40.4% |
| 2021 | Nonthrow odds ×0.5 | 26.5% | — | 27.8% | — | — | 15.0% | 15.0% |
| 2021 | Nonthrow odds ×2 | 29.1% | — | 27.8% | — | — | 40.6% | 40.4% |
| 2022 | Default | 30.2% | 26.2% | 36.3% | 36.8% | 34.0% | 27.1% | 26.5% |
| 2022 | Read included | 33.9% | 26.2% | 46.0% | 29.0% | 98.5% | 27.1% | 26.5% |
| 2022 | Prior odds ×0.5 | 24.2% | 26.2% | 24.2% | 24.4% | 22.8% | 15.9% | 15.5% |
| 2022 | Prior odds ×2 | 37.1% | 26.2% | 49.8% | 50.5% | 46.4% | 42.2% | 41.4% |
| 2022 | Nonthrow odds ×0.5 | 28.9% | 26.2% | 36.3% | 36.8% | 34.0% | 15.9% | 15.5% |
| 2022 | Nonthrow odds ×2 | 32.0% | 26.2% | 36.3% | 36.8% | 34.0% | 42.2% | 41.4% |
| 2023 | Default | 30.0% | 27.4% | 34.4% | 33.7% | 35.7% | 28.1% | 27.5% |
| 2023 | Read included | 34.3% | 27.4% | 46.1% | 26.1% | 97.6% | 28.1% | 27.5% |
| 2023 | Prior odds ×0.5 | 24.3% | 27.4% | 22.8% | 22.2% | 24.0% | 16.6% | 16.2% |
| 2023 | Prior odds ×2 | 36.8% | 27.4% | 47.6% | 46.8% | 48.8% | 43.4% | 42.7% |
| 2023 | Nonthrow odds ×0.5 | 28.6% | 27.4% | 34.4% | 33.7% | 35.7% | 16.6% | 16.2% |
| 2023 | Nonthrow odds ×2 | 32.0% | 27.4% | 34.4% | 33.7% | 35.7% | 43.4% | 42.7% |
| 2024 | Default | 30.6% | 27.3% | 37.0% | 36.7% | 36.3% | 27.8% | 28.6% |
| 2024 | Read included | 35.0% | 27.3% | 50.4% | 28.5% | 97.9% | 27.8% | 28.6% |
| 2024 | Prior odds ×0.5 | 25.0% | 27.3% | 24.6% | 24.3% | 24.3% | 16.4% | 16.9% |
| 2024 | Prior odds ×2 | 37.1% | 27.3% | 50.6% | 50.5% | 49.6% | 43.1% | 43.9% |
| 2024 | Nonthrow odds ×0.5 | 29.1% | 27.3% | 37.0% | 36.7% | 36.3% | 16.4% | 16.9% |
| 2024 | Nonthrow odds ×2 | 32.6% | 27.3% | 37.0% | 36.7% | 36.3% | 43.1% | 43.9% |
| 2025 | Default | 27.1% | — | 26.9% | — | — | 28.5% | 28.9% |
| 2025 | Read included | 28.0% | — | 27.9% | — | — | 28.5% | 28.9% |
| 2025 | Prior odds ×0.5 | 17.4% | — | 17.4% | — | — | 16.8% | 17.2% |
| 2025 | Prior odds ×2 | 38.8% | — | 38.1% | — | — | 43.9% | 44.2% |
| 2025 | Nonthrow odds ×0.5 | 25.7% | — | 26.9% | — | — | 16.8% | 17.2% |
| 2025 | Nonthrow odds ×2 | 28.9% | — | 26.9% | — | — | 43.9% | 44.2% |

## 20-yard cut

### Chronological first-read calibration

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 2022 weeks 7–9 | 1263 | 42 | 11.7% | 15.4% | 0.386 [0.343, 0.430] | 0.043 [0.020, 0.067] | 0.004 [0.001, 0.007] | 76 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 750 | 3.4% | 6.5% [4.8%, 8.3%] |
| 0.1–0.2 | 209 | 15.8% | 20.1% [15.3%, 25.1%] |
| 0.2–0.3 | 218 | 24.1% | 31.2% [25.5%, 37.1%] |
| 0.3–0.4 | 35 | 34.2% | 17.1% [3.6%, 31.0%] |
| 0.4–0.5 | 34 | 45.3% | 58.8% [40.0%, 79.3%] |
| 0.5–0.6 | 13 | 54.5% | 46.2% [16.7%, 75.0%] |
| 0.6–0.7 | 3 | 67.0% | 66.7% [0.0%, 100.0%] |
| 0.7–0.8 | 1 | 70.2% | 100.0% [100.0%, 100.0%] |

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 2024 season | 9880 | 284 | 12.2% | 15.8% | 0.398 [0.382, 0.415] | 0.038 [0.031, 0.046] | 0.000 [0.000, 0.000] | 53 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 6382 | 4.7% | 7.9% [7.2%, 8.7%] |
| 0.1–0.2 | 904 | 16.8% | 24.8% [22.0%, 27.7%] |
| 0.2–0.3 | 1708 | 24.3% | 28.7% [26.5%, 30.9%] |
| 0.3–0.4 | 609 | 33.8% | 34.8% [31.0%, 38.7%] |
| 0.4–0.5 | 207 | 44.9% | 48.3% [41.1%, 55.2%] |
| 0.5–0.6 | 62 | 52.6% | 43.5% [30.4%, 57.1%] |
| 0.6–0.7 | 8 | 64.3% | 37.5% [0.0%, 75.0%] |

### Full-cohort fits and prior-odds sensitivity

Default EM converged after 61 iterations.

Read included EM converged after 45 iterations.

| Fit or sensitivity | Deep mass | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- |
| Default | 17.1% | 7.0% | 6.5% | 5.1% | 4.7% |
| Read included | 19.5% | 7.2% | 5.7% | 5.3% | 4.2% |
| Prior odds ×0.5 | 11.8% | 7.1% | 5.1% | 5.2% | 3.8% |
| Prior odds ×2 | 24.5% | 6.6% | 7.7% | 4.9% | 5.6% |

### Nonthrow trajectory-transfer sensitivity

| 2022 outcome | N | With trajectory | Default deep mass | Transfer deep mass | Max probability shift (pp) | Median rank shift (pp) | Max rank shift (pp) | Changed tercile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sack | 1301 | 513 | 16.0% | 15.9% | 47.9 | 6.8 | 90.5 | 336 |
| scramble | 879 | 362 | 15.5% | 15.1% | 47.9 | 7.3 | 92.6 | 236 |

### Nonthrow-only allocation stress by season

| Cut | Season | Nonthrow odds | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | 2021 | 0.5 | 6.6% | 3.2% | 4.6% | 2.2% |
| 20 | 2021 | 1.0 | 6.2% | 5.7% | 4.2% | 3.9% |
| 20 | 2021 | 2.0 | 5.4% | 9.0% | 3.7% | 6.3% |
| 20 | 2022 | 0.5 | 7.8% | 3.6% | 5.3% | 2.4% |
| 20 | 2022 | 1.0 | 7.2% | 6.3% | 4.9% | 4.1% |
| 20 | 2022 | 2.0 | 6.4% | 10.0% | 4.3% | 6.6% |
| 20 | 2023 | 0.5 | 8.2% | 4.0% | 5.9% | 2.8% |
| 20 | 2023 | 1.0 | 7.7% | 7.0% | 5.5% | 4.8% |
| 20 | 2023 | 2.0 | 6.7% | 10.9% | 4.8% | 7.6% |
| 20 | 2024 | 0.5 | 8.1% | 3.9% | 6.2% | 3.1% |
| 20 | 2024 | 1.0 | 7.5% | 6.7% | 5.8% | 5.3% |
| 20 | 2024 | 2.0 | 6.6% | 10.5% | 5.1% | 8.3% |
| 20 | 2025 | 0.5 | 7.0% | 4.0% | 5.7% | 3.3% |
| 20 | 2025 | 1.0 | 6.5% | 6.9% | 5.3% | 5.7% |
| 20 | 2025 | 2.0 | 5.7% | 10.9% | 4.6% | 8.8% |

### Deep mass by season and outcome

Deep mass is mean posterior probability within each group. A dash means no plays.

| Season | Fit or sensitivity | All | Anchored throws | Unanchored throws | Checkdowns | Throwaways | Sacks | Scrambles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | Default | 17.1% | 15.6% | 18.0% | 20.8% | 21.7% | 16.1% | 16.0% |
| All | Read included | 19.5% | 15.6% | 22.2% | 6.9% | 91.2% | 16.1% | 16.0% |
| All | Prior odds ×0.5 | 11.8% | 15.6% | 10.5% | 12.3% | 12.9% | 8.8% | 8.8% |
| All | Prior odds ×2 | 24.5% | 15.6% | 28.4% | 32.6% | 33.6% | 27.5% | 27.4% |
| All | Nonthrow odds ×0.5 | 16.2% | 15.6% | 18.0% | 20.8% | 21.7% | 8.8% | 8.8% |
| All | Nonthrow odds ×2 | 18.4% | 15.6% | 18.0% | 20.8% | 21.7% | 27.5% | 27.4% |
| 2021 | Default | 16.8% | — | 16.9% | — | — | 15.6% | 15.7% |
| 2021 | Read included | 17.5% | — | 17.7% | — | — | 15.6% | 15.7% |
| 2021 | Prior odds ×0.5 | 9.7% | — | 9.9% | — | — | 8.6% | 8.6% |
| 2021 | Prior odds ×2 | 26.9% | — | 26.9% | — | — | 26.7% | 26.9% |
| 2021 | Nonthrow odds ×0.5 | 16.1% | — | 16.9% | — | — | 8.6% | 8.6% |
| 2021 | Nonthrow odds ×2 | 17.9% | — | 16.9% | — | — | 26.7% | 26.9% |
| 2022 | Default | 17.9% | 15.5% | 21.8% | 21.7% | 21.1% | 16.0% | 15.5% |
| 2022 | Read included | 20.7% | 15.5% | 28.9% | 7.3% | 93.0% | 16.0% | 15.5% |
| 2022 | Prior odds ×0.5 | 13.7% | 15.5% | 12.9% | 12.8% | 12.6% | 8.8% | 8.5% |
| 2022 | Prior odds ×2 | 23.9% | 15.5% | 33.8% | 33.8% | 32.6% | 27.4% | 26.6% |
| 2022 | Nonthrow odds ×0.5 | 17.1% | 15.5% | 21.8% | 21.7% | 21.1% | 8.8% | 8.5% |
| 2022 | Nonthrow odds ×2 | 19.3% | 15.5% | 21.8% | 21.7% | 21.1% | 27.4% | 26.6% |
| 2023 | Default | 17.7% | 15.9% | 20.6% | 19.7% | 21.9% | 16.3% | 15.9% |
| 2023 | Read included | 21.6% | 15.9% | 31.2% | 6.4% | 90.1% | 16.3% | 15.9% |
| 2023 | Prior odds ×0.5 | 13.6% | 15.9% | 12.1% | 11.5% | 13.0% | 9.0% | 8.7% |
| 2023 | Prior odds ×2 | 23.4% | 15.9% | 32.1% | 30.9% | 34.0% | 27.8% | 27.3% |
| 2023 | Nonthrow odds ×0.5 | 16.7% | 15.9% | 20.6% | 19.7% | 21.9% | 9.0% | 8.7% |
| 2023 | Nonthrow odds ×2 | 19.1% | 15.9% | 20.6% | 19.7% | 21.9% | 27.8% | 27.3% |
| 2024 | Default | 17.7% | 15.5% | 22.0% | 21.3% | 22.0% | 16.1% | 16.5% |
| 2024 | Read included | 22.0% | 15.5% | 35.0% | 7.1% | 90.7% | 16.1% | 16.5% |
| 2024 | Prior odds ×0.5 | 13.8% | 15.5% | 13.0% | 12.5% | 13.0% | 8.8% | 9.1% |
| 2024 | Prior odds ×2 | 23.2% | 15.5% | 34.2% | 33.3% | 34.2% | 27.5% | 28.1% |
| 2024 | Nonthrow odds ×0.5 | 16.8% | 15.5% | 22.0% | 21.3% | 22.0% | 8.8% | 9.1% |
| 2024 | Nonthrow odds ×2 | 19.2% | 15.5% | 22.0% | 21.3% | 22.0% | 27.5% | 28.1% |
| 2025 | Default | 15.5% | — | 15.4% | — | — | 16.3% | 16.4% |
| 2025 | Read included | 16.4% | — | 16.4% | — | — | 16.3% | 16.4% |
| 2025 | Prior odds ×0.5 | 8.9% | — | 8.9% | — | — | 9.0% | 9.0% |
| 2025 | Prior odds ×2 | 24.9% | — | 24.5% | — | — | 27.9% | 27.9% |
| 2025 | Nonthrow odds ×0.5 | 14.6% | — | 15.4% | — | — | 9.0% | 9.0% |
| 2025 | Nonthrow odds ×2 | 16.9% | — | 15.4% | — | — | 27.9% | 27.9% |
