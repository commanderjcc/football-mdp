# Field-goal environment refinement: bounded negative result

**Retain the incumbent portfolio.** Neither roof status nor recorded wind/temperature demonstrated a robust development improvement over an otherwise matched distance-only curve. The examined 2025 report, metrics and model were preserved byte-for-byte; no new 2025 predictions occurred.

Roof, L2 penalty 1: ΔNLL **-0.000329** nats/attempt (nominal game-bootstrap 95% interval [-0.001123, +0.000570]). Outdoor weather, penalty 1: **+0.000783** ([-0.000934, +0.002438]). Negative differences favor the environment model. The small roof effect changes sign across folds; weather is worse in two of three folds. Unsigned-wind×distance adds no consistent value. These are useful negative results for the tested proxy fields and sample, not proof that actual kick-time weather is irrelevant.

## Scope and environment audit

The target is **P(made | ordinary clean, unblocked field-goal attempt)**. Blocked attempts are excluded and counted, as are penalties, deleted/ambiguous records, missing physical position and fair-catch free kicks. This conditional binary probability is not the unconditional probability of scoring three points and is not a joint next-state model.

The archived [nflreadr PBP dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html) attributes roof, wind and temperature to Pro-Football-Reference. It defines roof as dome, closed, outdoors or open; wind is mph for outdoor/open venues. The weather-description field explicitly does not change during a game. The raw snapshots confirm at most one distinct nonmissing value per game for roof, wind, temperature and weather in every audited season.

The historical source provides **no kick-time measurement or known-before-decision publication timestamp**. Roof is physically observable in a live setting, but the historical label is game-level. Wind and Fahrenheit temperature here are game-level proxies, not verified pre-snap measurements. These comparisons therefore cannot establish a deployable decision-time weather predictor. A future live system needs an explicitly available source and separately validated measurement semantics.

Weather is never filled with invented physical values. Indoor games are not assigned zero wind or a room temperature. Roof and weather use separate fixed cohorts; weather requires both recorded numeric values at an outdoor/open venue. Recorded zero wind is retained when observed. No direction, headwind, crosswind, goal orientation, gust or snap-level weather is inferred, and the free-text weather description is not a predictor.

## Source support and missingness

| Season | Raw attempts | Clean unblocked | Blocked raw | Outdoor/open eligible | Weather-complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 989 | 977 | 11 | 743 | 716 |
| 2019 | 1,018 | 995 | 19 | 764 | 724 |
| 2020 | 1,015 | 1,002 | 13 | 624 | 624 |
| 2021 | 1,076 | 1,059 | 16 | 730 | 693 |
| 2022 | 1,105 | 1,075 | 28 | 738 | 402 |
| 2023 | 1,107 | 1,083 | 19 | 755 | 575 |
| 2024 | 1,166 | 1,142 | 19 | 730 | 704 |

All clean attempts in these snapshots have a known roof category. Numeric weather coverage is uneven, particularly in 2022, and open-roof records commonly lack numeric weather. Complete-case weather results apply only to recorded outdoor conditions; omission can reflect source/season/site patterns and is not assumed random. Exact row dispositions and excluded source keys, weather examples, numeric ranges, source retrieval metadata and hashes are retained in [field_goal_benchmark.json](field_goal_benchmark.json) and the [snapshot manifest](field_goal_dataset.json).

## Mechanics and matched development protocol

Predictors are physical pre-snap field position and the declared environment terms. Distance means `yardline_100`, the snap's yards to the opponent goal line; uprights are another 10 yards away. Holder depth is not supplied by these records. Actual annotated kick distance is retained for audit, not used as a supposedly pre-snap feature. Its difference from snap position is usually 17–19 yards, with one 20-yard discrepancy retained for audit. Two fair-catch free kicks have different mechanics and were excluded.

The make log odds use four clipped linear distance ramps with knots 0/15/30/45/100 yards. Nonpositive slope coefficients guarantee that success never increases with distance for fixed environment. Environment variants add only indoor status, or scalar wind speed/temperature, optionally unsigned-wind×distance. The interaction coefficient is constrained nonpositive to preserve the distance-monotonicity assumption. Roof, temperature and wind main effects are free associative coefficients; an unsigned wind effect is not interpreted as headwind or a causal aerodynamic law.

Every environment candidate has a distance-only control with exactly the same distance-basis capacity, slope regularization, optimizer budget and training/validation plays. L2 penalties 1 and 10 are declared in advance, intercept unpenalized. Additional environment terms deliberately add a few coefficients; no larger distance model or different smoothing is substituted for the control.

Three rolling folds: train 2018–2021 → validate 2022; train 2018–2022 → validate 2023; train 2018–2023 → validate 2024. Games never cross chronological partitions. These years have already informed prior work, so the protocol is retrospective development, not fresh independent testing. 2025 is excluded entirely. 10 small configurations × 3 folds (30 fits), one CPU/BLAS thread, seed 42, a fixed 500-iteration optimizer budget. All fits converged; monotonicity was also checked on 120,000 physical configurations across the saved models. No additional model search followed these results.

## Same-play proper scores

Compare environment against the distance-only row of the same cohort and penalty. Roof and weather scores use different samples and cannot be directly ranked as if they scored the same attempts. Lower Bernoulli log loss and Brier are better.

| Cohort / model | Penalty | Attempts | Misses | NLL | Brier | ΔNLL | Game-bootstrap 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| roof / none | 1 | 3,300 | 433 | 0.333814 | 0.102697 | +0.000000 | [+0.000000, +0.000000] |
| roof / roof | 1 | 3,300 | 433 | 0.333485 | 0.102493 | -0.000329 | [-0.001123, +0.000570] |
| roof / none | 10 | 3,300 | 433 | 0.334013 | 0.102595 | +0.000000 | [+0.000000, +0.000000] |
| roof / roof | 10 | 3,300 | 433 | 0.333693 | 0.102409 | -0.000321 | [-0.001029, +0.000478] |
| weather / none | 1 | 1,681 | 233 | 0.332635 | 0.103418 | +0.000000 | [+0.000000, +0.000000] |
| weather / weather | 1 | 1,681 | 233 | 0.333418 | 0.103852 | +0.000783 | [-0.000934, +0.002438] |
| weather / weather_interaction | 1 | 1,681 | 233 | 0.333418 | 0.103852 | +0.000783 | [-0.000934, +0.002438] |
| weather / none | 10 | 1,681 | 233 | 0.333866 | 0.103459 | +0.000000 | [+0.000000, +0.000000] |
| weather / weather | 10 | 1,681 | 233 | 0.334657 | 0.103892 | +0.000791 | [-0.000835, +0.002355] |
| weather / weather_interaction | 10 | 1,681 | 233 | 0.334958 | 0.103992 | +0.001092 | [-0.000739, +0.002828] |

Uncertainty resamples entire games, 2,000 paired draws, seed 42. The roof validation cohort has 844 games; the weather cohort 441 games. Intervals are nominal and not adjusted for multiple comparisons or selection. They quantify variation in these retrospective folds, not future roof/site/weather shifts.

## Miss calibration and long-distance support

Each fold stores probability reliability bins, miss counts and expected misses, physical distance bins, indoor/outdoor groups, wind ≥10/15 mph and temperature <40°F groups, plus counts outside each fitted model's training support. Sparse tail groups are reported explicitly rather than treated as precise evidence.

| Model (penalty 1) | Group | Attempts | Observed misses | Expected misses | Miss-rate gap 95% interval |
| --- | --- | ---: | ---: | ---: | --- |
| roof / roof | cold_under40F | 344 | 56 | 49.70 | [-0.0597, +0.0214] |
| roof / roof | distance35plus | 405 | 129 | 155.20 | [+0.0166, +0.1132] |
| roof / roof | distance45plus | 10 | 8 | 5.51 | [-0.4465, +0.0213] |
| roof / roof | wind15plus | 159 | 24 | 23.82 | [-0.0538, +0.0513] |
| weather / weather | cold_under40F | 344 | 56 | 48.35 | [-0.0629, +0.0170] |
| weather / weather | distance35plus | 174 | 67 | 74.33 | [-0.0287, +0.1128] |
| weather / weather | distance45plus | 6 | 5 | 3.79 | [-0.3821, +0.1109] |
| weather / weather | wind15plus | 159 | 24 | 27.30 | [-0.0351, +0.0767] |

The miss-rate gap is predicted minus observed miss probability; positive means overpredicting misses. Full paired overall Brier and subgroup NLL intervals, fold scores, fixed probability calibration bins, coefficients, convergence and training support are in the machine-readable results and each run. Some cold/high-wind/long-distance groups have very few misses or games; no tail improvement or aerodynamic conclusion is established. Historical kick selection, kicker quality, stadium/altitude and site effects are unmodeled confounders. A fitted coefficient's sign is not a physical law.

## Integration boundary and decision

The current joint kernel still distinguishes makes, misses, blocks, possession, returns, penalties and field movement. This binary study excludes blocked and ambiguous kicks and cannot supply their probability, enforced endpoint or clock consumption. It is not interchangeable with unconditional `P(next_state | state, action)`.

If a future binary refinement is used, it must enter a separately validated factorization such as `P(block or other event | physical context)` followed by `P(make | ordinary clean unblocked kick, physical context)` and conditional return/spot rules. Dataset/mechanism eligibility must match that factorization, and an environment value must be available at decision time. No such substitution was made in this batch.

Retain the incumbent. Roof offers an uncertain tiny gain, weather proxies slightly worsen proper scores, and additional distance×wind structure does not establish value. The negative result is preserved; no weather imputation, new 2025 evaluation, refit for deployment or controller integration was performed.

## Reproduce and inspect

```sh
uv run python scripts/explainable/download_fg_dictionary.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.field_goal_experiments
uv run python scripts/explainable/report_field_goal.py
uv run pytest -q
uv run ruff check .
```

Dataset ID: `349049c00fa3de5cb10efc05bb553c81f7bd9eb6697441b42f2362d383893c95`. The declared plan is `experiments/explainable/field_goal_plan.json`; the summary is `experiments/explainable/field_goal_summary.json`. The runner resumes completed exact-dataset/configuration/fold runs after hash verification. Each fit retains a source snapshot, source/dataset hashes, feature schema, configuration, seed, model, convergence diagnostics, exact additive explanations, scores and calibration. Preserve the recorded raw bytes and experiment directories; mutable URLs alone cannot recreate this snapshot. The [first benchmark](model_report.md) and [context study](presnap_report.md) remain separate.
