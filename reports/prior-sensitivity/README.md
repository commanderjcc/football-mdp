# Which conclusions depend on the priors and imputed labels?

Aggregate 2024 MAP scoring is stable within ±0.001 nats/snap under the tested priors (largest absolute MAP change 0.0002). The run/Prevent advantage over zone is not established even under the shipped-prior refit’s 90% CrI, and the deep-over-short explosive-gain ordering survives that criterion. Pooled call imputations change conversion-interval widths by a median factor of 1.06 (cell range 0.98–1.27); these remain conditional on retrospective labels and omit Prevent detector error; they do not establish causal call effects.

Every prior and label allocation here is a criticisable conjecture, not a fact supplied by Bayesian notation. We try to refute them through implausible prior football, held-out proper scores, alternative regularization, and alternative call allocations. Adverse outcomes and sampling warnings remain in the report. Calling a prior weakly informative does not justify its football realism: that is a conjecture tested here. A claim that changes when arbitrary priors or label allocations change has not yet been forced by the data; passing these criticisms is evidence of stability, not proof of an explanation.

## Reproduce

```sh
uv sync --locked --group bayes
uv run python scripts/kernel/prior_sensitivity.py
```

Read-only inputs: `data/dataset/scrimmage.parquet`, `data/kernel/{cells,conjugate}.npz`. Symlink the archived data directory if needed. Seeds and input hashes are in `results.json`. The command fits once into ignored `experiments/prior-sensitivity/`, then regenerates the report. `--stage fit` and `--stage report` separate the expensive step. Cache provenance rejects changed datasets, model code or sampler settings. For an independent rerun use `--cache experiments/prior-sensitivity-repeat`; numerical `results.json` excludes wall time. Completed-fit and report runtimes, plus their sum (interrupted attempts excluded; overlapping fits counted separately), are in [runtime.json](runtime.json).

## Method and conjectures

- **Priors:** base Normal(0, 2.5), independent per-category block scales HalfNormal(σ), σ ∈ {0.25, 0.5, 1, 2.5}; a separate Normal(0, 10) base check keeps σ=1. All blocks, including band random-walk steps and sack blocks, change together. The conjecture is that regularization controls unsupported extrapolation without determining well-supported cell probabilities.
- **Intervals:** every configuration gets two NUTS chains, 500 warmup and 500 retained draws per chain. Held-out scores use MAP for consistent, economical comparison; their paired 95% intervals resample whole games, 2,000 times, conditional on each fitted MAP and the recorded held-out soft labels. All refits train on 2022–23 only; 2024 is validation and 2025 is information only. No configuration is selected on 2025.
- **Label conjecture:** fractional weights are useful allocations of otherwise unknown calls. Hard argmax changes both offense and defense. Charted-only keeps BDB chart/tracking defense snaps plus all Prevent detections, preserving their recorded offense and defense weights; detections are proxies, not independent film truth. This reduced cohort changes season, situation and sampling composition, so its shift cannot be attributed solely to labels.
- **Multiple imputation:** draw one offense and one defense call per snap independently from their fixed weights, keep every anchored call fixed, fit each of 8 completed tables with NUTS, and pool equal numbers of draws. This propagates allocation randomness under that conjecture; it does not refit the imputer, correct its calibration, model correlated labeling errors, or condition the call draws on the outcome. The pooled distribution changes the fractional-likelihood estimand, so its width difference is a sensitivity measure, not an exact additive decomposition of omitted uncertainty.
- **Coordinates and yards:** midfield is exactly yardline_100=50 (band 21–50), and 3rd & 5 uses own 35 (yardline_100=65), with the existing conversion formula. The shipped evaluation figure called band 51–80 midfield; do not compare those cells as if the locations were identical. The `poster_reference_band` JSON tables also retain all refit cell intervals, contrasts and pooled widths in that original band for direct poster comparisons. Expected yards caps at the goal lines, includes sack depth, and assigns turnovers zero; it is not expected possession value.

**An uncertainty this experiment cannot propagate:** all Prevent weights are binary (579 positive training snaps). Multiple imputation never moves snaps into or out of Prevent. Its Prevent-width changes reflect offense allocation and pooling through neighboring cells, not detector misclassification. These widths therefore cannot validate the detector or measure all Prevent label uncertainty.

## Prior predictive criticism

Sample 4,000 hierarchical parameter sets from the shipped prior, without conditioning on outcomes. The observed range is across offense×defense×season cells at yardlines 45–55 with at least 20 weighted denominator snaps; it is descriptive, not a sampling confidence band.

| Midfield quantity | Prior 5% / median / 95% | Observed 2022–23 cell range |
|---|---|---|
| incomplete | 0.000 / 0.047 / 0.955 | 0.004–0.560 |
| sack | 0.000 / 0.044 / 0.948 | 0.000–0.210 |
| gain_ge10_given_play | 0.004 / 0.264 / 0.969 | 0.114–0.706 |
| expected_yards | -6.197 / 0.004 / 5.332 | 4.169–7.957 |

The prior puts 7.66% of draw×cell combinations above 90% interception probability; 28.40% of parameter draws have at least one such cell. It therefore allows absurd football. The observed marginal ranges lie inside the prior's support, so this check finds no hard marginal exclusion of plausible football. Nonzero prior overlap with empirical ranges does not justify its tail mass or establish adequate joint support. This refutes a claim that the shipped prior is a realistic football generator, while leaving open whether it is a useful regularizer after observing data.

![Prior predictive criticism](prior_predictive.png)

## Prior refits

Higher log score is better; paired differences are alternative minus shipped (nats/snap). The `shipped` row is a fresh fit of the shipped prior on shipped soft labels; the archived posterior anchors independent reproduction checks.

| Prior | 2024 score | Δ vs shipped, 95% game CI | 2025 score (information) | Δ, 95% CI |
|---|---:|---|---:|---|
| shipped | -2.31649 | +0.00000 [+0.00000, +0.00000] | -2.34118 | +0.00000 [+0.00000, +0.00000] |
| sigma025 | -2.31653 | -0.00003 [-0.00031, +0.00027] | -2.34128 | -0.00010 [-0.00030, +0.00012] |
| sigma05 | -2.31643 | +0.00007 [-0.00006, +0.00020] | -2.34116 | +0.00002 [-0.00006, +0.00012] |
| sigma25 | -2.31672 | -0.00022 [-0.00042, -0.00005] | -2.34129 | -0.00011 [-0.00025, +0.00001] |
| base10 | -2.31652 | -0.00003 [-0.00008, +0.00001] | -2.34117 | +0.00001 [+0.00000, +0.00002] |

The aggregate stability margin is ±0.001 nats/snap: all paired 95% game-bootstrap intervals must lie inside it before the headline calls scoring stable. This is a practical sensitivity threshold, not a null-hypothesis test or a selection rule.


Shipped-prior MAP refit: -2.31649, versus the published -2.317 (predeclared tolerance 0.005 nats); the archived posterior predictive, using 40 draws, is -2.31664.

![Game-clustered prior comparison](prior_scores.png)

The `prior_cells_*.{png,pdf}` figures give Prevent and screen medians and 90% CrIs. The complete numeric cell tables, including every Prevent cell and screen cell, are under `fits.<name>.summaries` in `results.json`. `conversion_<configuration>.{png,pdf}` reproduces the full matrix for each alternative.

## What scales does the likelihood constrain?

Each `block_scales_*.{png,pdf}` overlays prior (dashed) and posterior (solid) densities for all prior alternatives. Posterior KDEs reflect at zero, and axes include the widest prior’s 99.5th percentile. Categories are pooled only for display; each category has its own scale and every category median/90% CrI is in `fits.<name>.scales`. These are scales of a redundant ANOVA parameterization, so they cannot by themselves identify causal defense importance. Cell probabilities are the observable objects.

Operationally, a scale category is flagged **prior-dominated / weakly updated** only with R̂≤1.05 and ESS≥100, when posterior SD exceeds 0.8× prior SD and its posterior mean moves by less than one prior SD. This diagnostic is descriptive, not a test establishing identifiability. Category indices are zero-based free logits (mechanism excludes play; gain excludes the zero-yard bin).

| Prior | Defense block | Weakly updated category indices |
|---|---|---|
| shipped | mech/def | none |
| shipped | mech/off_def | none |
| shipped | gain/def | [0] |
| shipped | gain/off_def | none |
| sigma025 | mech/def | [3] |
| sigma025 | mech/off_def | none |
| sigma025 | gain/def | [0, 1, 15] |
| sigma025 | gain/off_def | [0] |
| sigma05 | mech/def | none |
| sigma05 | mech/off_def | none |
| sigma05 | gain/def | [0] |
| sigma05 | gain/off_def | none |
| sigma25 | mech/def | none |
| sigma25 | mech/off_def | none |
| sigma25 | gain/def | none |
| sigma25 | gain/off_def | none |
| base10 | mech/def | none |
| base10 | mech/off_def | none |
| base10 | gain/def | [0] |
| base10 | gain/off_def | none |

## Imputation criticism

| Allocation | Training snaps | run/Prevent conversion [90% CrI] | screen/Prevent conversion [90% CrI] |
|---|---:|---|---|
| shipped | 69,545 | 0.440 [0.389, 0.503] | 0.499 [0.435, 0.562] |
| hard | 69,545 | 0.447 [0.388, 0.511] | 0.492 [0.432, 0.557] |
| charted | 15,375 | 0.473 [0.411, 0.538] | 0.512 [0.438, 0.582] |
| multiple_imputation | 69,545 | 0.448 [0.393, 0.510] | 0.500 [0.438, 0.565] |

Pooled/soft conversion CrI width ratio: median 1.062, range 0.983–1.269. Values below one mean narrowing; do not describe them as added uncertainty. The between/within variance tables and leave-one-imputation-out width check are retained in `multiple_imputation`; K=8 is a finite sensitivity exercise.

![Width changes](imputation_widths.png)

The deep-over-short explosive ordering uses labels partly constructed from realized first-read air yards; its stability is not independent validation of intended pre-snap calls. Defense contrasts against balanced zone, for every offense and headline quantity, are in `label_contrasts_*.{png,pdf}` and their numeric tables. These are associations under retrospective labels, not intervention effects.

## Conjugate pooling criticism

The conjecture is that pooled empirical-Bayes centers with fixed pseudo-counts stabilize sparse components without controlling predictions. Multiply OOB pseudo-snaps, live-time κ and ν, turnover Dirichlet concentration and turnover-TD pseudo-snaps together. The pooled centers are re-estimated on the same training cohort and stay fixed across multipliers. OOB is scored on labeled non-scoring plays; turnover loss scores defensive TD versus legal return endpoint bins, including the sampler’s touchback mapping. Live time integrates the NIG predictive (Student-t on log seconds), clipped at the kernel’s physical caps, with CRPS in seconds (CDF integration on a 0.05-second grid); coverage is central equal-tail predictive coverage. This integrates parameter uncertainty instead of using the sampler’s mean-parameter lognormal shortcut. No game-clock clipping is applied.

| Year | Multiplier | OOB loss | Turnover loss | Time CRPS (s) | 50% coverage | 90% coverage |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 0.25 | 0.3588 | 2.5863 | 0.6449 | 0.5233 | 0.9147 |
| 2024 | 1.0 | 0.3587 | 2.5483 | 0.6461 | 0.5241 | 0.9154 |
| 2024 | 4.0 | 0.3589 | 2.5431 | 0.6506 | 0.5242 | 0.9166 |
| 2025 | 0.25 | 0.3478 | 2.6814 | 0.6616 | 0.5291 | 0.9164 |
| 2025 | 1.0 | 0.3476 | 2.6389 | 0.6621 | 0.5293 | 0.9173 |
| 2025 | 4.0 | 0.3476 | 2.6130 | 0.6645 | 0.5299 | 0.9180 |

Every component mean and paired multiplier difference has a game-bootstrap 95% CI in `conjugate` in `results.json`. Coverage denominators include only available live labels; no assumptions about missing live-time labels are validated by this check.

![Conjugate pooling sensitivity](conjugate_sensitivity.png)

## What the data decide, and what they do not

| Quantity | Criticism / classification |
|---|---|
| Supported cell probabilities | Data-dominated only when SD contracts ≥90% and neither prior nor label/subset changes shift the median by >1 shipped posterior SD; pooled widths must also stay ≤1.25×. Complete flags are in `classification.cells`. |
| Defense contrasts / Prevent cells | Label/subset-sensitive when either allocation or the reduced charted cohort moves them; a cohort shift alone is not proof of label error. |
| Zero-support Prevent cells | Extrapolated by the ANOVA and its prior; a narrow interval or σ-insensitivity alone does not create direct support. |
| Censored goal-line bin splits | The existing Fisher audit identifies 21 unavailable directions. Only their touchdown sum is observed; prior variation cannot recover the individual directions. |
| Individual ANOVA block effects/scales | Priors regularize redundant decompositions; do not interpret block decomposition as separately measured physical mechanisms. |

The original contraction numbers from `reports/kernel/identifiability.json` are copied unchanged under `classification.identifiability_crosscheck`; that report uses the 51–80 band, so they are a cross-check of the pattern, not an exact y=50 equality test.

Actual classifications below count the sixteen offense×defense cells for each quantity. Flags overlap; the charted-subset column is kept separate from label sensitivity.

| Quantity | Data-dominated | Prior-sensitive | Label-sensitive | Charted-subset-sensitive |
|---|---:|---:|---:|---:|
| incomplete | 5 | 0 | 4 | 10 |
| sack | 3 | 0 | 6 | 12 |
| gain_ge10_given_play | 1 | 0 | 7 | 13 |
| expected_yards | 4 | 0 | 3 | 9 |
| third_and_5 | 0 | 0 | 5 | 9 |

Named data-dominated examples (under these operational criteria):

- incomplete: screen/balanced_zone, short/prevent, short/aggressive.
- sack: screen/prevent, screen/balanced_zone, deep/prevent.
- gain_ge10_given_play: short/prevent.
- expected_yards: run/prevent, short/prevent, short/balanced_zone.
- third_and_5: none.

**14 Prevent offense×band cells have zero direct training support:** run: 1–5, 6–10, 11–20, 96–99; screen: 1–5, 6–10, 11–20, 96–99; short: 1–5, 6–10, 11–20; deep: 1–5, 6–10, 11–20 (bands are yards to goal). Their predictions require cross-cell extrapolation; none of the tested label allocations supplies observations in those cells.

Recomputed training support agrees with `reports/prevent-difficulty/results.json`: maximum weighted-cell discrepancy 1.5e-11 snaps (tolerance 1e-08; PASS).

Repeating the original contraction audit with its original band, prior seed and draw count gives a maximum absolute discrepancy of 0.000050 (rounding tolerance 0.0001; PASS). This compares like coordinates using the archived posterior cells; it does not use the shorter refits to certify the old fit.

![Sensitivity classification](dominance.png)

Scale-update conclusions remain unresolved for these short-run block/category combinations: `{"base10": {"gain_sd_def": [3], "gain_sd_off_band": [10, 13, 15]}, "hard": {"gain_sd_band_step": [10], "gain_sd_off_band": [10, 14, 15]}, "mi0": {"gain_sd_off_band": [10, 13, 15]}, "mi1": {"gain_sd_off_band": [10, 15]}, "mi2": {"gain_sd_off_band": [10, 13, 15]}, "mi3": {"gain_sd_off_band": [13]}, "mi4": {"gain_sd_band_step": [10, 13], "gain_sd_off_band": [10, 11, 13, 15]}, "mi5": {"gain_sd_off_band": [11, 13]}, "mi6": {"gain_sd_off_band": [10, 11, 13, 14, 15]}, "mi7": {"gain_sd_off_band": [10, 11, 13, 15]}, "shipped": {"gain_sd_off_band": [10, 13, 15]}, "sigma025": {"gain_sd_off_band": [10]}, "sigma05": {"gain_sd_band_step": [10], "gain_sd_off_band": [10, 13, 14, 15]}, "sigma25": {"gain_sd_off_band": [10, 11, 13, 15]}}`. Their plotted densities and JSON quantiles are exploratory chain summaries, not validated precision. The weak-update classification excludes R̂>1.05 or ESS<100 categories; the defense block diagnostics are recorded separately from the problematic goal-line gain decomposition.

## Sampling checks and limitations

| Fit | Divergences | Max reported-functional R̂ | Min functional ESS | Max block-scale R̂ | Max all-band gain-bin R̂ |
|---|---:|---:|---:|---:|---:|
| shipped | 0 | 1.011 | 203.1 | 1.121 | 1.158 |
| sigma025 | 0 | 1.009 | 508.3 | 1.019 | 1.027 |
| sigma05 | 0 | 1.008 | 395.2 | 1.065 | 1.113 |
| sigma25 | 1 | 1.008 | 451.6 | 1.137 | 1.165 |
| base10 | 0 | 1.012 | 417.2 | 1.027 | 1.030 |
| hard | 0 | 1.006 | 528.7 | 1.073 | 1.084 |
| charted | 0 | 1.007 | 569.5 | 1.010 | 1.010 |
| mi0 | 0 | 1.011 | 428.1 | 1.126 | 1.153 |
| mi1 | 0 | 1.011 | 365.4 | 1.087 | 1.079 |
| mi2 | 0 | 1.008 | 315.2 | 1.097 | 1.140 |
| mi3 | 0 | 1.008 | 313.2 | 1.032 | 1.041 |
| mi4 | 0 | 1.009 | 308.3 | 1.252 | 1.282 |
| mi5 | 0 | 1.006 | 382.1 | 1.028 | 1.019 |
| mi6 | 0 | 1.011 | 419.4 | 1.079 | 1.114 |
| mi7 | 0 | 1.008 | 337.6 | 1.080 | 1.095 |

Reduced NUTS runs are exploratory. Maximum gain-bin R̂ can reflect unidentifiable goal-line splits, but this does not excuse poor mixing of any reported functional; consult the retained functional diagnostics before quoting interval widths. MAP predictive scores and NUTS interval summaries use different estimators intentionally. Imputer calibration, posterior imputer uncertainty, outcome-derived offense-label leakage and unmeasured team/situation effects remain outside this experiment. Prior and label alternatives are varied separately; their interactions are not tested. Stable aggregate score does not establish stable strategy or causal identification. No claim that defense attenuation must be conservative follows from these refits.

All figures have PNG (240 dpi) and vector PDF copies, nominal width 7.1 inches and fonts at least 17 pt. Refs #77, #36.
