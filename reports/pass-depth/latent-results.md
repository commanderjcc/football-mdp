# Latent short/deep pass calls

## Findings

The model assigns short/deep probabilities to 98,103 candidate dropbacks.
The data still leave called depth on sacks and scrambles unverified. The
15-yard fit keeps the deep sack rate above the short sack rate in every
season under the tested odds shifts. The scramble ordering reverses when
the deep odds for nonthrows are halved in 2021 and 2023. The 15-yard fit
assigns 51.4% of candidate mass to deep calls at baseline, moving from
44.5% to 57.8% under the pooled prior shifts. At 20 yards both
nonthrow outcomes are ordered the same way across the tested shifts,
though the rates still move materially.

On 9,880 held-out 2024 first-read throws, the 15-yard model scores 0.535
log loss, an improvement of 0.056 nats over the training prevalence
(95% whole-game bootstrap interval 0.044 to 0.069). Its mean probability
is 22.4% against 27.8% observed deep, and reliability varies across bins.
On the 2022 holdout, the gains from revealing tracking trajectory are
small and the intervals reach zero at both cuts. These scores evaluate
a charted throw proxy. The timing and outcome likelihoods that drive
nonthrow weights rely on pooled assumptions across pre-snap contexts
and seasons. The current checks support keeping the weights
experimental until independent film labels establish their accuracy
on nonthrows.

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
Numeric features are standardized on the training fold, with missing values
set to the training mean on the standardized scale. Formation uses one-hot
coding. The prior uses an L2 penalty of 1 on coefficients other than the
intercept.

The E step estimates each play's call from that prior and categorical
likelihoods for outcome, read on charted throws, event time given outcome,
and tracked depth given outcome, event-time bin and landmark. An anchor
contributes its observed proxy label. Other observations contribute their
posterior responsibilities in the M step. Evidence tables have one
pseudo-observation in each cell. Read evidence distinguishes first, designed,
later, checkdown, scramble drill, throwaway and unresolved. Missing evidence
omits the corresponding likelihood term. These modeling choices assume the
observed evidence within each modeled context transports to unobserved rows.
The playbook, primary-route availability and actual offensive intent stay latent.

BDB tracking measures the second-deepest offensive WR/TE/RB/FB from the
snap ball position at 1.5 or 2.5 seconds, using the latest complete landmark
strictly before the outcome endpoint. The roster-position set comes from
players tracked at the snap, and it can include blockers. It is available
even when route charting is absent. Roster position alone defines the tracked skill group.
The timing and trajectory signals are distinct. Elapsed time uses BDB
event markers for release, sack or scramble start where compatible, and
participation time-to-throw as a fallback on throws. The sack/scramble
timing feature is absent outside BDB. Timing bins start at 1.5, 2.5, 3.5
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
prior sensitivity multiplies deep-call prior odds on all rows, holding
evidence likelihoods and anchors fixed. The seasonal stress test changes
the starting allocation on sacks and scrambles alone, reproducing the
prior study's test. The table uses all candidate rows as denominators and
reports the mass assigned to each call. These are retrospective,
model-conditional rates.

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
ID. One sack and one scramble are drawn from each within-outcome posterior
tercile in each season, for 30 plays. For each play, ask **Were the primary
routes designed deep (15+ yards) or short?** Record “unclear” when film
cannot distinguish the primary concept. The unblinding file is
`data/pass-depth-film/key.csv`. The committed list contains IDs only.
Independent charting of throws and checkdowns and resolution of the FTN
read mapping remain open under #55.

## Coverage

| Season | Clean | Known screen | Known RPO | Candidate | Unknown screen/RPO | Anchors | Read | Timing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 21505 | 0 | 0 | 21505 | 21505 | 0 | 0 | 19301 |
| 2022 | 20959 | 1496 | 1053 | 18410 | 0 | 9168 | 16230 | 17105 |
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
| 15 | 2022 weeks 7–9 | 1263 | 42 | 24.2% | 26.8% | 0.545 [0.496, 0.592] | 0.037 [-0.000, 0.074] | 0.006 [-0.000, 0.013] | 313 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 676 | 4.4% | 12.1% [9.8%, 14.6%] |
| 0.1–0.2 | 61 | 14.0% | 14.8% [4.7%, 25.3%] |
| 0.2–0.3 | 56 | 25.5% | 30.4% [17.5%, 43.4%] |
| 0.3–0.4 | 145 | 34.9% | 47.6% [39.1%, 55.5%] |
| 0.4–0.5 | 89 | 44.9% | 53.9% [42.3%, 65.6%] |
| 0.5–0.6 | 83 | 54.5% | 38.6% [28.0%, 51.2%] |
| 0.6–0.7 | 59 | 65.9% | 40.7% [29.3%, 53.5%] |
| 0.7–0.8 | 38 | 74.0% | 47.4% [29.0%, 66.7%] |
| 0.8–0.9 | 20 | 83.5% | 85.0% [66.7%, 100.0%] |
| 0.9–1.0 | 36 | 92.5% | 63.9% [47.9%, 80.0%] |

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 2024 season | 9880 | 284 | 22.4% | 27.8% | 0.535 [0.520, 0.552] | 0.056 [0.044, 0.069] | 0.000 [0.000, 0.000] | 417 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 5509 | 6.4% | 14.2% [13.2%, 15.2%] |
| 0.1–0.2 | 911 | 12.7% | 17.5% [14.8%, 20.0%] |
| 0.2–0.3 | 60 | 25.6% | 28.3% [16.9%, 40.8%] |
| 0.3–0.4 | 999 | 36.5% | 51.0% [47.4%, 54.4%] |
| 0.4–0.5 | 960 | 44.4% | 48.8% [45.7%, 51.8%] |
| 0.5–0.6 | 814 | 55.9% | 49.5% [46.0%, 52.9%] |
| 0.6–0.7 | 208 | 63.1% | 54.8% [47.6%, 62.1%] |
| 0.7–0.8 | 99 | 77.4% | 75.8% [66.7%, 84.4%] |
| 0.8–0.9 | 255 | 86.4% | 69.4% [63.6%, 75.6%] |
| 0.9–1.0 | 65 | 92.2% | 70.8% [59.1%, 81.5%] |

### Full-cohort fits and prior-odds sensitivity

EM iterations: 412. Converged: True.

| Prior odds | Deep mass | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 44.5% | 4.0% | 10.5% | 4.6% | 5.6% |
| 1.0 | 51.4% | 2.8% | 10.7% | 3.7% | 6.4% |
| 2.0 | 57.8% | 1.9% | 10.6% | 2.7% | 6.8% |

### Nonthrow-only allocation stress by season

| Cut | Season | Nonthrow odds | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 2021 | 0.5 | 4.0% | 8.1% | 4.4% | 4.0% |
| 15 | 2021 | 1.0 | 2.5% | 9.3% | 3.1% | 5.1% |
| 15 | 2021 | 2.0 | 1.4% | 10.1% | 2.0% | 6.1% |
| 15 | 2022 | 0.5 | 4.2% | 9.7% | 4.7% | 4.9% |
| 15 | 2022 | 1.0 | 3.0% | 10.7% | 3.6% | 5.8% |
| 15 | 2022 | 2.0 | 2.0% | 11.4% | 2.7% | 6.5% |
| 15 | 2023 | 0.5 | 4.9% | 10.2% | 5.6% | 5.2% |
| 15 | 2023 | 1.0 | 3.1% | 11.7% | 4.0% | 6.7% |
| 15 | 2023 | 2.0 | 1.8% | 12.6% | 2.5% | 7.9% |
| 15 | 2024 | 0.5 | 4.8% | 10.0% | 5.7% | 5.7% |
| 15 | 2024 | 1.0 | 3.0% | 11.5% | 4.0% | 7.3% |
| 15 | 2024 | 2.0 | 1.7% | 12.4% | 2.6% | 8.5% |
| 15 | 2025 | 0.5 | 4.0% | 9.4% | 5.1% | 5.6% |
| 15 | 2025 | 1.0 | 2.5% | 10.8% | 3.6% | 7.2% |
| 15 | 2025 | 2.0 | 1.4% | 11.6% | 2.2% | 8.4% |

## 20-yard cut

### Chronological first-read calibration

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 2022 weeks 7–9 | 1263 | 42 | 14.7% | 15.4% | 0.432 [0.382, 0.481] | -0.003 [-0.039, 0.032] | -0.001 [-0.004, 0.002] | 367 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 732 | 2.0% | 6.7% [4.9%, 8.5%] |
| 0.1–0.2 | 181 | 16.3% | 22.7% [16.8%, 28.1%] |
| 0.2–0.3 | 133 | 24.2% | 30.1% [23.1%, 37.7%] |
| 0.3–0.4 | 66 | 34.8% | 19.7% [9.5%, 33.3%] |
| 0.4–0.5 | 77 | 44.0% | 23.4% [14.7%, 32.9%] |
| 0.5–0.6 | 16 | 54.9% | 43.8% [17.6%, 71.4%] |
| 0.6–0.7 | 19 | 63.3% | 52.6% [31.2%, 75.0%] |
| 0.7–0.8 | 18 | 77.5% | 50.0% [25.0%, 76.9%] |
| 0.8–0.9 | 18 | 83.3% | 38.9% [18.2%, 62.5%] |
| 0.9–1.0 | 3 | 95.5% | 0.0% [0.0%, 0.0%] |

| Cut | Holdout | Anchors | Games | Mean p | Deep proxy | Log loss [95% CI] | Gain over training prevalence [95% CI] | Gain over masking trajectory [95% CI] | EM iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 2024 season | 9880 | 284 | 12.4% | 15.8% | 0.417 [0.399, 0.436] | 0.019 [0.009, 0.029] | 0.000 [0.000, 0.000] | 500 |

| Probability bin | N | Mean p | Observed deep [95% CI] |
| --- | --- | --- | --- |
| 0.0–0.1 | 6437 | 3.0% | 7.9% [7.2%, 8.6%] |
| 0.1–0.2 | 897 | 17.7% | 29.4% [26.5%, 32.3%] |
| 0.2–0.3 | 1462 | 24.7% | 28.0% [25.6%, 30.5%] |
| 0.3–0.4 | 636 | 32.8% | 26.7% [23.3%, 30.2%] |
| 0.4–0.5 | 37 | 43.4% | 43.2% [27.3%, 60.7%] |
| 0.5–0.6 | 73 | 57.6% | 54.8% [42.5%, 67.2%] |
| 0.6–0.7 | 109 | 64.3% | 45.0% [36.1%, 54.6%] |
| 0.7–0.8 | 208 | 73.9% | 44.7% [37.9%, 51.3%] |
| 0.8–0.9 | 9 | 83.1% | 66.7% [33.3%, 100.0%] |
| 0.9–1.0 | 12 | 95.9% | 66.7% [40.0%, 91.7%] |

### Full-cohort fits and prior-odds sensitivity

EM iterations: 578. Converged: True.

| Prior odds | Deep mass | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 35.1% | 4.3% | 11.7% | 4.2% | 6.6% |
| 1.0 | 42.0% | 3.1% | 12.1% | 3.4% | 7.4% |
| 2.0 | 48.8% | 2.1% | 11.9% | 2.5% | 7.8% |

### Nonthrow-only allocation stress by season

| Cut | Season | Nonthrow odds | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | 2021 | 0.5 | 4.2% | 8.7% | 3.9% | 4.5% |
| 20 | 2021 | 1.0 | 2.7% | 10.4% | 2.8% | 6.0% |
| 20 | 2021 | 2.0 | 1.6% | 11.6% | 1.8% | 7.1% |
| 20 | 2022 | 0.5 | 4.7% | 10.3% | 4.2% | 5.6% |
| 20 | 2022 | 1.0 | 3.3% | 12.0% | 3.3% | 6.7% |
| 20 | 2022 | 2.0 | 2.2% | 13.1% | 2.5% | 7.6% |
| 20 | 2023 | 0.5 | 5.2% | 11.1% | 5.0% | 5.9% |
| 20 | 2023 | 1.0 | 3.4% | 13.2% | 3.6% | 7.7% |
| 20 | 2023 | 2.0 | 2.0% | 14.6% | 2.3% | 9.2% |
| 20 | 2024 | 0.5 | 5.0% | 10.9% | 5.1% | 6.6% |
| 20 | 2024 | 1.0 | 3.3% | 13.1% | 3.7% | 8.5% |
| 20 | 2024 | 2.0 | 2.0% | 14.5% | 2.4% | 10.1% |
| 20 | 2025 | 0.5 | 4.3% | 10.2% | 4.7% | 6.4% |
| 20 | 2025 | 1.0 | 2.8% | 12.2% | 3.4% | 8.3% |
| 20 | 2025 | 2.0 | 1.7% | 13.5% | 2.1% | 9.8% |
