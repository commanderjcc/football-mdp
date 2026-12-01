# Pre-snap context: bounded development batch

Development choice: **tree-all**. The original deployment portfolio and its examined 2025 benchmark are retained unchanged. This batch tests whether observed pre-snap formation, normalized personnel and box density improve the physical outcome kernel; it does not establish new final-test performance.

## Data and declared protocol

Dataset `cf746764f847b1bcabc03561fa14de61f5b3e8e136525fe3828e0e01b2f2ed45` contains 172,724 fully covered run/dropback records from 2020–2024. [Snapshot hashes/provenance](presnap_dataset.json) include the original outcome table, raw PBP and participation bytes and feature-transform hash. Fresh 2020–2022 participation downloads have retrieval/hash sidecars; 2023–2024 use the retained snapshots.

Train 2020–2021 → validate 2022; train 2020–2022 → validate 2023; train 2020–2023 → validate 2024. Each split keeps complete games chronological and identical training/evaluation rows across every ablation. Leaf counts use training only; physical bins are declared in advance. 2025 is not joined or scored. 2024 and earlier have informed prior work, so all folds are retrospective development and not untouched holdouts.

13 configurations × 3 folds, one CPU/BLAS thread, seed 42. Candidates are a refit of the original field-only tree specification, a field-zone baseline, hierarchical backoff tables and shallow honest trees. No large hyperparameter sweep was launched.

The plan froze before fitting. Selection requires lower pooled joint NLL with nominal paired game-clustered 95% interval entirely below zero and improvement in at least 2/3 folds; otherwise the simpler field-only tree remains. These intervals describe paired development scores, are not adjusted for model selection/multiple comparisons, and do not certify future improvement.

| Season | Run/dropback rows | Fully covered | Coverage |
| --- | ---: | ---: | ---: |
| 2020 | 34,082 | 33,569 | 98.5% |
| 2021 | 35,590 | 35,285 | 99.1% |
| 2022 | 35,283 | 34,956 | 99.1% |
| 2023 | 35,455 | 34,941 | 98.6% |
| 2024 | 34,892 | 33,973 | 97.4% |

Complete-case eligibility is fixed across all feature ablations; results apply to these covered snaps. Eligibility and missingness are not learned predictors. Special teams and unattributed penalties are outside this batch, and their existing coverage limitations remain.

## Feature semantics and source shift

- Formation: PBP shotgun 0/1, with explicitly charted pistol as category 2. Old EMPTY/SINGLEBACK labels do not identify QB alignment; the PBP flag is used instead. Source disagreement counts are retained in the coverage audit. No taxonomy inferred from outcomes.
- Personnel: RB+FB, TE, WR, OL (C/G/T subtypes merged), and defensive DB (CB/S subtypes merged). Old grouped strings omit QB and usually OL; infer one QB and the remaining linemen only when the result is a valid 11-player offense with 5–7 OL. Require 11 defenders and reject unknown, mixed summary/subtype, special-team or inconsistent tokens. Recorded roster positions are not a guarantee of actual blocking/coverage alignment.
- Box count: integer 1–11 at the snap; zero and null are missing. Surplus is box defenders minus OL+TE, a potential-blocker count, not observed blocking assignments.
- Explicit interactions: box surplus×heavy personnel (≥2 TE or ≥6 OL), box surplus×compressed field (≤20 yards), WR−DB count. Hierarchical interaction keys also condition formation, box and heavy personnel on 20-yard physical zones.
- 2020–2022 NGS grouped personnel and 2023–2024 FTN roster-position strings have different measurement conventions. DL versus LB counts are deliberately collapsed to avoid treating roster-designated edge players as an unchanged alignment definition. 2023 validates across that source change; even count normalization does not prove provider invariance.
- Tactical state, team IDs, future state, pressure, realized pass rush, time to throw, routes, coverage and air yards are excluded. The displayed numbers are observable physical context, not causal effects of freely choosing an opponent's formation.

## Same-play rolling results

Pooled validation: 103,870 snaps across 854 games. Lower NLL is better. Each difference is candidate minus the same-play field-tree baseline.

| Candidate | Joint NLL | ΔNLL | Game-bootstrap 95% interval | Δ2022 | Δ2023 | Δ2024 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| tree-all | 2.516735 | -0.003347 | [-0.004382,-0.002246] | -0.00306 | -0.00303 | -0.00397 |
| tree-interactions | 2.516735 | -0.003347 | [-0.004382,-0.002246] | -0.00306 | -0.00303 | -0.00397 |
| tree-box | 2.516867 | -0.003215 | [-0.004236,-0.002132] | -0.00306 | -0.00263 | -0.00397 |
| tree-personnel | 2.517196 | -0.002886 | [-0.003900,-0.001881] | -0.00236 | -0.00253 | -0.00379 |
| tree-formation | 2.517354 | -0.002728 | [-0.003747,-0.001716] | -0.00236 | -0.00214 | -0.00371 |
| field-tree | 2.520082 | +0.000000 | [+0.000000,+0.000000] | +0.00000 | +0.00000 | +0.00000 |
| field-zones | 2.521913 | +0.001831 | [+0.000531,+0.003142] | -0.00037 | +0.00261 | +0.00329 |
| backoff-personnel | 2.528534 | +0.008452 | [+0.007076,+0.009833] | +0.00667 | +0.00887 | +0.00985 |
| backoff-box | 2.528632 | +0.008550 | [+0.007102,+0.010010] | +0.00519 | +0.00951 | +0.01102 |
| backoff-formation | 2.531139 | +0.011057 | [+0.009439,+0.012688] | +0.00815 | +0.01148 | +0.01361 |
| backoff-interactions-s2000 | 2.533902 | +0.013820 | [+0.012002,+0.015645] | +0.00864 | +0.01489 | +0.01805 |
| backoff-all | 2.547391 | +0.027309 | [+0.025106,+0.029604] | +0.02325 | +0.02792 | +0.03086 |
| backoff-interactions | 2.555602 | +0.035520 | [+0.033043,+0.038076] | +0.03172 | +0.03668 | +0.03824 |

The field-only tree is the existing `tree-d5-s150` specification refit on the same covered training rows, with the original fixed outcome support and geometry rules. The contextual tree selects thresholds on one half of historical games and estimates leaf counts on the other; counts shrink toward the field-only model. Backoff tables add formation, personnel and box levels sequentially, each shrunk toward the preceding field/context prediction. This makes negative results assessable: extra context is neither assumed beneficial nor silently used to change action frequencies or evaluation coverage.

## Per-action and rare-event/tail checks

| Candidate | Run ΔNLL | Dropback ΔNLL | Mechanism NLL | Mechanism Brier | Gain-bin RPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| tree-all | -0.001429 | -0.004589 | 0.747121 | 0.377713 | 0.118600 |
| tree-interactions | -0.001429 | -0.004589 | 0.747121 | 0.377713 | 0.118600 |
| tree-box | -0.001429 | -0.004372 | 0.747156 | 0.377716 | 0.118603 |
| tree-personnel | -0.000258 | -0.004589 | 0.746933 | 0.377709 | 0.118656 |
| tree-formation | -0.000190 | -0.004372 | 0.746979 | 0.377714 | 0.118659 |
| field-tree | +0.000000 | +0.000000 | 0.746540 | 0.377206 | 0.118563 |
| field-zones | +0.006023 | -0.000886 | 0.751500 | 0.380617 | 0.118908 |
| backoff-personnel | +0.007448 | +0.009102 | 0.756057 | 0.380689 | 0.118982 |
| backoff-box | +0.005407 | +0.010586 | 0.755088 | 0.380649 | 0.118872 |
| backoff-formation | +0.011670 | +0.010660 | 0.762796 | 0.383548 | 0.119349 |
| backoff-interactions-s2000 | +0.009247 | +0.016783 | 0.763357 | 0.383143 | 0.119178 |
| backoff-all | +0.024622 | +0.029049 | 0.770404 | 0.384901 | 0.119426 |
| backoff-interactions | +0.031985 | +0.037810 | 0.772182 | 0.385166 | 0.119433 |

Rare-event calibration for the strongest contextual candidate, **tree-all**, versus the field-only tree. These checks do not independently select a model. Physical gain tails include the target's net return/enforcement displacement, not just offensive statistical rushing/receiving yards. Intrinsic turnovers include non-scoring interceptions, lost fumbles and defensive TDs; turnover on downs remains a rule-layer event.

| Outcome | Observed | Candidate predicted | Field-tree predicted | ΔBrier 95% interval |
| --- | ---: | ---: | ---: | --- |
| explosive20 | 6600 (6.354%) | 6.243% | 6.203% | [-0.0000322,-0.0000029] |
| intrinsic_turnover | 1939 (1.867%) | 1.863% | 1.817% | [-0.0000024,+0.0000065] |
| loss | 9932 (9.562%) | 9.025% | 9.186% | [-0.0000158,+0.0000350] |
| offense_td | 3867 (3.723%) | 2.971% | 2.955% | [+0.0001908,+0.0003166] |
| sack | 3840 (3.697%) | 3.417% | 3.491% | [-0.0000160,+0.0000059] |
| safety | 35 (0.034%) | 0.008% | 0.015% | [+0.0000009,+0.0000043] |
| tail40 | 1076 (1.036%) | 1.014% | 1.042% | [-0.0000034,+0.0000011] |

Every fold stores per-action Bernoulli log loss/Brier scores and fixed low-probability reliability bins for turnovers, TDs, safety, sacks, 20+/40+ net gains and losses. Structural zero probabilities (sacks on designed runs) are scored correctly rather than clipped. Bootstrap resamples whole games, 2,000 draws with seed 42; safety/extreme-tail counts are small, and intervals should not be read as precise future calibration guarantees. Full metrics, per-action intervals and run/model/source hashes are in [presnap_benchmark.json](presnap_benchmark.json).

## Matched estimator control: isolate feature value

After the first fits, three additional field-only fits used the exact contextual-tree honest game partitions, depth, minimum leaf size and backoff strength. This single declared control isolates feature value from estimator changes; it is not another parameter search.

Matched field-only control: **2.517410** pooled joint NLL. The strongest contextual tree adds **-0.000675 nats/play** (nominal paired game-bootstrap 95% interval [-0.001178, -0.000154]). This small retrospective feature gain is much smaller than the initial comparison with the original field-tree specification suggested. It improves all three folds; it is not independent or causally identified evidence of future improvement.

| Candidate | ΔNLL vs matched control | 95% interval | Run ΔNLL | Dropback ΔNLL |
| --- | ---: | --- | ---: | ---: |
| tree-all | -0.000675 | [-0.001178, -0.000154] | -0.001380 | -0.000218 |
| tree-interactions | -0.000675 | [-0.001178, -0.000154] | -0.001380 | -0.000218 |
| tree-box | -0.000542 | [-0.001034, -0.000044] | -0.001380 | +0.000000 |
| tree-personnel | -0.000214 | [-0.000357, -0.000082] | -0.000208 | -0.000218 |
| tree-formation | -0.000055 | [-0.000092, -0.000018] | -0.000141 | +0.000000 |
| backoff-personnel | +0.011124 | [+0.009637, +0.012590] | +0.007498 | +0.013474 |
| backoff-box | +0.011222 | [+0.009668, +0.012857] | +0.005457 | +0.014957 |
| backoff-formation | +0.013729 | [+0.012216, +0.015292] | +0.011719 | +0.015031 |
| backoff-interactions-s2000 | +0.016492 | [+0.014858, +0.018169] | +0.009297 | +0.021154 |
| backoff-all | +0.029981 | [+0.027888, +0.032053] | +0.024671 | +0.033421 |
| backoff-interactions | +0.038192 | [+0.035741, +0.040619] | +0.032034 | +0.042182 |

Full trees use box count for runs in every fold and TE count for dropbacks in the 2023-validation fold; remaining splits use field position. Explicit interaction columns are never selected: tree-interactions is prediction-identical to tree-all. Formation adds little. The broader backoff tables worsen scores in every fold.

Calibration separates the same two effects. Against the original field tree, the new estimator worsens touchdown and safety Brier scores. Against the matched estimator, context modestly improves touchdown/sack Brier scores; turnover and 40-yard-tail intervals include zero. Every matched-control tail interval and actual split feature is retained in the machine-readable results. These small gains do not justify automatically replacing the saved deployment portfolio.

## Comparison with the saved incumbent

The saved original validation portfolio (`20261129T030118-36824f2d9e`, trained 2018–2023) scores **2.516718** joint NLL on the identical 33,973 covered 2024 snaps. It is a supplemental retrospective diagnostic, not ranked with the new rolling batch: it had broader 2018–2023 training and its component selection already used 2024. The original refit trained through 2024 was not scored on 2024, and no new 2025 evaluation occurred.

## Decision and reproducibility

The declared development rule chooses **tree-all**. The previously saved deployment portfolio is retained; no richer model automatically replaces it. A further feature/schema revision would be a new declared development batch, with a genuinely new external evaluation needed before claiming independent improvement. Timing, complete penalty hazard/enforcement, defensive-call identification and rare-rule gaps from the [first benchmark](model_report.md) remain.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.context_experiments
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/explainable/control_presnap.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/explainable/report_presnap.py
uv run pytest -q
uv run ruff check .
```

The runner resumes completed exact-dataset/configuration/fold runs after hash verification; it preserves failures. Its declared plan is `experiments/explainable/presnap_plan.json`, and the summary is `experiments/explainable/presnap_summary.json`. Every fit has a source.zip, dataset hashes, feature schema, configuration, seed, covered row counts, fitted model, proper scores, tail calibration and inspectable explanations in the existing tracker. Preserve raw data and experiments together. The versioned manifest contains hashes and provenance, not the source bytes themselves.
