# Why is Prevent hard?

**Question:** Can the weakest required defense action support an end-of-half controller?

**Answer:** The shipped training cohort has only 579 weighted Prevent snaps (0.83%), with 14 empty offense × field cells. Late-half behavior is already different among non-Prevent plays; the remaining Prevent contrast depends on the outcome and season. These descriptive contrasts cannot isolate a coverage effect.

Refs #36 and #77; run donor assumption #20. No model or shipped posterior is changed.

## Method

- Support uses the soft offense × defense weights in the current scrimmage parquet. Season tables include all clean snaps; training support and outcomes use the kernel’s known-endpoint filter and training years. Cell mass is fractional likelihood support, not an independent-sample count. JSON also supplies Kish ESS; correlated soft labels and pooling mean neither quantity is posterior information.
- Outcome groups: Prevent-labelled; known non-Prevent inside the label window; known non-Prevent outside it. Unknown Prevent flags are excluded. The window is the final 120 seconds of Q2 from at least 35 yards out, or Q4 with defense leading from at least 25 yards out. Outside controls retain these quarter, score and distance criteria and have more than 120 seconds remaining.
- Within each offense call, standardize all groups to the Prevent field-position distribution in common 5-yard strata. Re-estimate that distribution in each bootstrap. Offense labels remain fractional. No matching on down, distance, score margin or team; this is a situational sensitivity analysis, not adjustment sufficient for causal inference.
- Paired, season-stratified game-cluster bootstrap: 2,000 resamples, seed 36; percentile 95% CIs. Discard a replicate only if a positive target stratum lacks comparison support. JSON reports defined draws and retained masses; sparse run/screen contrasts are exploratory. Uncertainty conditions on the labels and common-support selection.
- Outcomes are snap-level indicators, raw PBP yards gained (including incompletions, sacks and turnovers), and weighted empirical yard quantiles. OOB uses the dataset flag on all snaps; live seconds uses observed durations, standardized to Prevent’s field mix among strata with live labels. Missing durations are excluded, never zero-filled in means. There are no live labels in 2021. Pooled live results therefore describe the available 2022–25 durations.
- Posterior uncertainty uses the shipped 4,000 draws at the same broad midfield band (51–80 yards to goal) as the existing contraction figure. Gain-tail probability is conditional on the play mechanism and latent uncensored gain, unlike the observed all-snap gain indicator. Credible intervals condition on the model and labels.

## Support

| Season | Snaps | Prevent mass (%) | Aggressive | Balanced man | Balanced zone |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 34,968 | 279 (0.80%) | 13869.7 | 4373.3 | 16446.0 |
| 2022 | 34,712 | 315 (0.91%) | 13541.8 | 4315.8 | 16539.5 |
| 2023 | 34,874 | 280 (0.80%) | 13249.9 | 4929.2 | 16415.0 |
| 2024 | 34,254 | 265 (0.77%) | 10302.4 | 5506.0 | 18180.7 |
| 2025 | 33,888 | 184 (0.54%) | 10053.8 | 5358.4 | 18291.8 |

Training: 69,545 known-endpoint snaps. Weighted Prevent support:

| Offense | 1–5 | 6–10 | 11–20 | 21–50 | 51–80 | 81–95 | 96–99 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| run | 0.0 | 0.0 | 0.0 | 5.0 | 26.0 | 5.0 | 0.0 | 36.0 |
| screen | 0.0 | 0.0 | 0.0 | 7.0 | 13.0 | 4.0 | 0.0 | 24.0 |
| short | 0.0 | 0.0 | 0.0 | 92.4 | 186.5 | 16.6 | 1.5 | 296.9 |
| deep | 0.0 | 0.0 | 0.0 | 56.6 | 140.5 | 20.4 | 4.5 | 222.1 |

Band labels are yards to goal. JSON contains every defense × offense × band for each season and the training cohort. Zero cells have no direct likelihood support; their predictions come entirely from ANOVA pooling and priors.

## Label ambiguity

Use the selected threshold-grid entry, not older legacy-rule summaries. Intervals below are the existing game-bootstrap intervals, not a new film review.

| Reference | TP / FP / FN | Precision %, 95% CI | Recall %, 95% CI |
| --- | ---: | ---: | ---: |
| film | 14 / 3 / 5 | 82.35 [58.33, 100.00] | 73.68 [50.00, 92.86] |
| ngs_2021 | 54 / 182 / 22 | 22.88 [16.18, 30.25] | 71.05 [60.25, 81.04] |
| pff_2022_weeks_1_9 | 27 / 142 / 16 | 15.98 [9.94, 22.94] | 62.79 [46.15, 77.08] |

Film: 40 owner-judged selected plays; thresholds were informed by these judgments, so agreement is optimistic. The sample is not representative prevalence validation. Charting under-records Prevent: measured precision against charting is a lower bound insofar as chart positives are correct. Provider recall is recall of that provider’s label, not all true Prevent.

## Situational comparisons

Differences below are percentage points [game-bootstrap 95% CI]. P − I compares Prevent to other defense inside the window; I − O compares non-Prevent inside to outside. Field mix is identical for all three groups.

| Cohort | Offense | OOB P − I | OOB I − O | Incomplete P − I | Gain ≥10 P − I |
| --- | --- | ---: | ---: | ---: | ---: |
| 2021–25 | short | -3.93 [-6.46, -1.17] | 4.76 [3.65, 5.89] | 4.72 [1.29, 7.95] | 3.36 [0.33, 6.65] |
| 2021–25 | deep | -0.72 [-3.61, 2.44] | 2.45 [1.15, 3.72] | 2.76 [-0.76, 6.42] | 5.01 [0.79, 8.91] |
| 2022–23 | short | -8.06 [-11.98, -4.00] | 5.98 [3.86, 8.03] | 8.18 [2.95, 13.58] | 0.83 [-3.73, 5.60] |
| 2022–23 | deep | -1.35 [-6.29, 3.26] | 3.64 [1.43, 6.04] | 4.75 [-1.02, 10.76] | 3.32 [-3.12, 9.87] |
| 2024 | short | 0.52 [-5.95, 7.62] | 2.85 [-0.26, 5.96] | 2.32 [-5.09, 10.19] | 3.40 [-4.58, 11.52] |
| 2024 | deep | 1.02 [-5.05, 7.08] | 0.21 [-2.67, 3.27] | -1.77 [-9.47, 6.24] | 4.88 [-4.47, 13.85] |
| 2025 | short | -6.62 [-11.82, -1.63] | 2.03 [-0.24, 4.78] | 10.97 [1.88, 20.01] | 3.41 [-3.92, 11.28] |
| 2025 | deep | -2.56 [-9.53, 5.26] | 0.76 [-2.24, 4.07] | 3.55 [-5.27, 12.27] | 7.20 [-2.25, 18.23] |

In the training years, short-pass sideline behavior is stronger for non-Prevent inside the window than outside; Prevent itself reduces OOB relative to the inside control. The pooled Prevent/outside contrast therefore hides opposing associations. No defensible fraction of a causal “Prevent effect” can be assigned to offense tempo from these data.

### Outcome profiles

All values have game-bootstrap 95% CIs in results.json. The compact profiles below show point estimates: rates in %, quantiles and live means in yards and seconds. Run/screen are retained as exploratory profiles because their Prevent support is thin.

| Cohort | Call | Group | Mass | Inc / sack / INT / ≥10 / OOB (%) | Yards q10 / q25 / median / q75 / q90 | Live s |
| --- | --- | --- | ---: | --- | --- | ---: |
| 2021–25 | run | Prevent | 78.0 | 1.3 / 0.0 / 0.0 / 33.3 / 6.4 | 2 / 4 / 7 / 12 / 17 | 5.05 |
| 2021–25 | run | Other, inside | 1777.0 | 0.3 / 0.1 / 0.0 / 13.7 / 5.4 | 0 / 2 / 4 / 7 / 11 | 4.48 |
| 2021–25 | run | Other, outside | 13854.0 | 0.6 / 0.1 / 0.0 / 12.0 / 6.3 | 0 / 1 / 3 / 6 / 11 | 4.58 |
| 2021–25 | screen | Prevent | 57.4 | 26.2 / 0.0 / 0.9 / 30.2 / 16.0 | 0 / 0 / 4 / 11 / 23 | 6.17 |
| 2021–25 | screen | Other, inside | 426.9 | 22.6 / 0.0 / 1.6 / 27.7 / 15.7 | 0 / 0 / 5 / 11 / 18 | 5.59 |
| 2021–25 | screen | Other, outside | 1953.0 | 21.6 / 0.1 / 1.5 / 26.4 / 12.2 | 0 / 0 / 5 / 10 / 17 | 5.51 |
| 2021–25 | short | Prevent | 701.6 | 35.2 / 2.7 / 1.8 / 30.2 / 15.4 | 0 / 0 / 5 / 11 / 17 | 5.67 |
| 2021–25 | short | Other, inside | 5873.2 | 30.4 / 2.7 / 2.1 / 26.8 / 19.3 | 0 / 0 / 5 / 10 / 16 | 5.18 |
| 2021–25 | short | Other, outside | 15966.7 | 27.7 / 2.7 / 1.8 / 28.0 / 14.6 | 0 / 0 / 5 / 10 / 17 | 5.28 |
| 2021–25 | deep | Prevent | 450.9 | 35.3 / 13.6 / 3.5 / 33.2 / 15.9 | -4 / 0 / 0 / 13 / 23 | 6.33 |
| 2021–25 | deep | Other, inside | 3155.9 | 32.6 / 15.1 / 2.8 / 28.2 / 16.6 | -6 / 0 / 0 / 11 / 22 | 5.77 |
| 2021–25 | deep | Other, outside | 9193.3 | 28.8 / 15.4 / 2.9 / 29.2 / 14.1 | -6 / 0 / 2 / 12 / 23 | 5.96 |
| 2022–23 | run | Prevent | 36.0 | 2.8 / 0.0 / 0.0 / 19.4 / 2.8 | 2 / 4 / 6 / 9 / 14 | 4.98 |
| 2022–23 | run | Other, inside | 670.0 | 0.7 / 0.2 / 0.0 / 14.6 / 5.9 | 0 / 2 / 4 / 7 / 11 | 4.51 |
| 2022–23 | run | Other, outside | 5607.0 | 1.4 / 0.2 / 0.0 / 12.6 / 7.0 | 0 / 1 / 3 / 6 / 11 | 4.60 |
| 2022–23 | screen | Prevent | 24.0 | 16.7 / 0.0 / 0.0 / 20.8 / 16.7 | -2 / 0 / 4 / 7 / 23 | 6.22 |
| 2022–23 | screen | Other, inside | 147.0 | 12.0 / 0.0 / 0.9 / 25.0 / 13.4 | -2 / 0 / 5 / 10 / 15 | 5.79 |
| 2022–23 | screen | Other, outside | 801.0 | 17.2 / 0.3 / 1.0 / 23.7 / 11.1 | 0 / 0 / 4 / 9 / 15 | 5.45 |
| 2022–23 | short | Prevent | 296.9 | 37.6 / 2.3 / 2.2 / 27.4 / 12.9 | 0 / 0 / 4 / 11 / 15 | 5.67 |
| 2022–23 | short | Other, inside | 2163.0 | 29.4 / 1.7 / 2.0 / 26.6 / 20.9 | 0 / 0 / 5 / 10 / 15 | 5.16 |
| 2022–23 | short | Other, outside | 6020.2 | 28.8 / 1.5 / 2.0 / 27.7 / 15.0 | 0 / 0 / 6 / 10 / 16 | 5.25 |
| 2022–23 | deep | Prevent | 222.1 | 36.2 / 14.5 / 5.2 / 32.2 / 16.1 | -5 / 0 / 0 / 14 / 24 | 6.40 |
| 2022–23 | deep | Other, inside | 1349.1 | 31.5 / 17.1 / 3.0 / 28.9 / 17.4 | -7 / 0 / 0 / 12 / 23 | 5.76 |
| 2022–23 | deep | Other, outside | 3869.0 | 30.2 / 16.6 / 3.4 / 29.0 / 13.8 | -6 / 0 / 0 / 12 / 24 | 5.99 |
| 2024 | run | Prevent | 11.0 | 0.0 / 0.0 / 0.0 / 54.5 / 0.0 | 2 / 3 / 11 / 13 / 19 | 5.24 |
| 2024 | run | Other, inside | 172.0 | 0.0 / 0.0 / 0.0 / 12.4 / 4.8 | 0 / 2 / 4 / 6 / 11 | 4.48 |
| 2024 | run | Other, outside | 1307.0 | 0.2 / 0.1 / 0.0 / 12.2 / 5.3 | 0 / 1 / 3 / 6 / 11 | 4.50 |
| 2024 | screen | Prevent | 7.0 | 14.3 / 0.0 / 0.0 / 42.9 / 14.3 | -1 / 0 / 6 / 15 / 39 | 5.95 |
| 2024 | screen | Other, inside | 38.0 | 15.9 / 0.0 / 0.0 / 30.4 / 10.0 | -2 / 0 / 5 / 13 / 18 | 5.38 |
| 2024 | screen | Other, outside | 140.0 | 17.4 / 0.0 / 2.0 / 29.2 / 13.3 | 0 / 0 / 5 / 11 / 18 | 5.46 |
| 2024 | short | Prevent | 136.8 | 31.9 / 2.8 / 2.0 / 29.6 / 18.5 | 0 / 0 / 7 / 11 / 15 | 5.64 |
| 2024 | short | Other, inside | 1052.9 | 29.6 / 0.9 / 2.4 / 26.2 / 18.0 | 0 / 0 / 5 / 10 / 14 | 5.13 |
| 2024 | short | Other, outside | 2928.9 | 24.7 / 1.6 / 1.5 / 29.6 / 15.1 | 0 / 0 / 6 / 11 / 16 | 5.29 |
| 2024 | deep | Prevent | 104.2 | 34.9 / 14.6 / 1.3 / 33.2 / 15.1 | -6 / 0 / 0 / 14 / 26 | 6.38 |
| 2024 | deep | Other, inside | 685.7 | 36.7 / 15.7 / 3.5 / 28.3 / 14.1 | -6 / 0 / 0 / 11 / 22 | 5.74 |
| 2024 | deep | Other, outside | 2020.0 | 29.2 / 16.9 / 3.1 / 30.1 / 13.8 | -6 / 0 / 1 / 13 / 25 | 5.93 |
| 2025 | run | Prevent | 17.0 | 0.0 / 0.0 / 0.0 / 35.3 / 23.5 | 2 / 4 / 6 / 12 / 17 | 4.98 |
| 2025 | run | Other, inside | 270.0 | 0.0 / 0.0 / 0.0 / 15.7 / 5.8 | 0 / 2 / 4 / 7 / 12 | 4.55 |
| 2025 | run | Other, outside | 1922.0 | 0.0 / 0.0 / 0.0 / 11.4 / 6.3 | 0 / 2 / 3 / 6 / 11 | 4.63 |
| 2025 | screen | Prevent | 9.5 | 52.8 / 0.0 / 0.6 / 31.7 / 9.7 | 0 / 0 / 0 / 13 / 22 | 6.06 |
| 2025 | screen | Other, inside | 85.5 | 36.4 / 0.0 / 1.9 / 29.1 / 16.5 | 0 / 0 / 5 / 11 / 19 | 5.39 |
| 2025 | screen | Other, outside | 302.2 | 31.0 / 0.0 / 2.0 / 29.2 / 14.7 | 0 / 0 / 5 / 11 / 19 | 5.53 |
| 2025 | short | Prevent | 94.0 | 46.3 / 2.2 / 1.1 / 31.1 / 9.8 | 0 / 0 / 1 / 12 / 21 | 5.76 |
| 2025 | short | Other, inside | 1247.3 | 35.3 / 1.9 / 1.7 / 27.7 / 16.4 | 0 / 0 / 5 / 10 / 18 | 5.22 |
| 2025 | short | Other, outside | 3218.6 | 29.9 / 1.4 / 2.0 / 27.6 / 14.4 | 0 / 0 / 5 / 11 / 18 | 5.33 |
| 2025 | deep | Prevent | 57.5 | 32.1 / 20.7 / 1.6 / 34.4 / 13.7 | -6 / 0 / 0 / 13 / 21 | 6.13 |
| 2025 | deep | Other, inside | 616.1 | 28.6 / 17.0 / 1.7 / 27.2 / 16.2 | -7 / 0 / 2 / 11 / 19 | 5.84 |
| 2025 | deep | Other, outside | 1824.2 | 24.6 / 17.8 / 1.7 / 25.8 / 15.5 | -7 / 0 / 3 / 10 / 19 | 5.95 |

## Posterior consequence

| Call | Defense | Weighted support, midfield | Incompletion SD (pp) | 90% CrI width (pp) |
| --- | --- | ---: | ---: | ---: |
| run | prevent | 26.0 | 0.44 | 1.31 |
| run | aggressive | 4884.1 | 0.15 | 0.49 |
| run | balanced_man | 1292.8 | 0.16 | 0.52 |
| run | balanced_zone | 6483.0 | 0.09 | 0.31 |
| screen | prevent | 13.0 | 4.00 | 13.13 |
| screen | aggressive | 619.4 | 1.20 | 3.91 |
| screen | balanced_man | 117.8 | 2.02 | 6.67 |
| screen | balanced_zone | 860.9 | 1.02 | 3.33 |
| short | prevent | 186.5 | 2.53 | 8.34 |
| short | aggressive | 3924.3 | 0.59 | 1.94 |
| short | balanced_man | 1329.5 | 0.90 | 2.93 |
| short | balanced_zone | 5729.6 | 0.49 | 1.60 |
| deep | prevent | 140.5 | 2.81 | 9.31 |
| deep | aggressive | 2697.0 | 0.75 | 2.44 |
| deep | balanced_man | 880.7 | 1.10 | 3.61 |
| deep | balanced_zone | 3590.9 | 0.64 | 2.12 |

Cross-check: the existing contraction analysis reports short/Prevent incompletion contraction of 0.9211 versus 0.9844 for short/balanced-zone (one minus posterior SD / prior SD). The wider Prevent intervals here agree with that weaker contraction; contraction is a prior-relative measure and is not identical to absolute posterior width. See [contraction.png](../kernel/figures/contraction.png).

## Why Prevent is hard — poster text

- **Rare:** 579 weighted training snaps; 14 empty cells.
- **Subjective definition:** film agreement is 82.35% precision and 73.68% recall on 40 selected owner judgments, with threshold-selection optimism.
- **Provider disagreement:** selected-rule precision is 22.88% against NGS 2021 and 15.98% against PFF 2022; under-charting makes those lower bounds under the chart-positive-correct assumption.
- **Situational confounding:** training short non-Prevent OOB rises by 5.98 pp [3.86, 8.03] inside the window; Prevent versus the same-window control is −8.06 pp [−11.98, −4.00]. These are associations, not effects.
- **Soft-label attenuation:** the existing synthetic recovery study recovers an incompletion contrast slope of 0.53 with soft labels versus 1.01 with known calls. That experiment excludes Prevent from its contrast and assumes conditional independence of labels and outcomes. It is a warning about the estimator, not a measured correction for real Prevent bias. Prevent defense flags here are binary; offense weights and other defense labels still mix evidence.
- **Runs rest on extrapolation:** only 36 weighted training runs and 6 film-confirmed runs overall. The #20 light-box balanced-zone donor was the original structural assumption, not a validated run/Prevent effect. The shipped kernel uses ANOVA pooling rather than that legacy donor estimator.

## Reproduce and checks

```sh
uv sync --locked
OPENBLAS_NUM_THREADS=1 uv run --with matplotlib python scripts/kernel/prevent_difficulty.py
```

Local read-only data paths may be symlinked into this worktree. No refit or NumPyro is needed. JSON stores input hashes and is deterministic. Figures are 240-dpi PNG plus vector PDF: [support](support.png), [label ambiguity](label-ambiguity.png), [confounding](confounding.png), [posterior support](posterior-support.png). The matching unit test reverses field composition while preserving conditional outcomes and checks that standardized paired differences vanish.

The script asserts exact agreement with both saved held-out evaluation cohorts and all observed calibration rates. This reproduces the rounded 2025 event rates in docs/kernel.md. No 2024/2025 thresholds are selected here.

## Limitations

Outcome-informed offense labels, imputed calls, provider drift, incomplete film coverage, residual situation selection and missing live labels remain. The current parquet differs from older detector snapshots: compare its support table to the saved grid’s season counts only as provenance, not an identity check. Bootstrap intervals omit label error and model misspecification; posterior intervals also omit uncertainty in the definition of Prevent. No new film review or controller sensitivity study is performed. The kernel’s OOB and duration components do not have a defense input, so their observed differences diagnose potential misspecification rather than demonstrating an estimated defense coefficient.
