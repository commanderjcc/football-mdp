# Experiment results

Selected on 2024 validation: **0.5 × lgbm_physical + 0.5 × catboost_normalized_onehot128** (joint event/yard-bin NLL **2.31231**).
Candidate selection used 2021–2023 training only. All model/ensemble choices were
fixed before the 2025 holdout. The selected configuration was then refitted on
2021–2024 for this test. Ensembles use a validation-only 0.25 weight grid among the
three best single candidates. Personnel-normalized candidates were added after
observing source notation drift on validation. Two unfinished CatBoost runs were
interrupted by a server restart and replaced by completed one-hot categorical
comparisons; failed experiments remain in the local registry.

## Independent 2025 test

- 44,129 held-out plays.
- Selected joint NLL: **2.33861**; action-only baseline: **2.39949**.
- Field-position empirical baseline NLL: **2.34639**. Paired selected-minus-field
  95% interval: [-0.00940, -0.00619].
- NLL reduction versus action-only: **2.54%**. This is a relative log-loss reduction, not accuracy.
- Paired selected-minus-baseline NLL: -0.06088;
  game-bootstrap 95% interval [-0.06432, -0.05783], 2,000 resamples, seed42.
- Event Brier score: 0.44805 (baseline 0.46184).
- Approximate nonpenalty scrimmage yard CRPS: 3.963
  yards (baseline 4.013); bins reconstructed at midpoints.
- Truth rows receiving only the numerical likelihood floor: 0.

| Action | Test plays | Selected NLL ↓ | Field baseline NLL ↓ | Action baseline NLL ↓ |
| --- | ---: | ---: | ---: | ---: |
| dropback | 21,973 | 2.69073 | 2.69599 | 2.76206 |
| extra_point | 1,330 | 0.24571 | 0.24924 | 0.25052 |
| field_goal | 1,140 | 0.45663 | 0.46400 | 0.51344 |
| kickoff | 2,927 | 1.87259 | 1.88986 | 1.88973 |
| kneel | 452 | 0.60336 | 0.56280 | 0.56933 |
| punt | 2,042 | 1.35572 | 1.34555 | 1.41469 |
| run | 14,055 | 2.46121 | 2.47565 | 2.52471 |
| spike | 80 | 0.01465 | 0.00359 | 0.00358 |
| two_point_pass | 98 | 0.86496 | 0.85685 | 0.85569 |
| two_point_run | 32 | 0.91792 | 0.98425 | 0.98196 |

## Validation leaderboard

The holdout was evaluated for the selected model and the two predefined baselines,
not used to rank these candidates. Negative log likelihood is lower-is-better.

| Candidate | 2024 validation NLL ↓ |
| --- | ---: |
| lgbm_physical:0.5+catboost_normalized_onehot128:0.5 | 2.31231 |
| catboost_normalized_onehot128:0.5+field_empirical_5:0.5 | 2.31312 |
| lgbm_physical:0.75+catboost_normalized_onehot128:0.25 | 2.31322 |
| lgbm_physical:0.25+catboost_normalized_onehot128:0.75 | 2.31350 |
| catboost_normalized_onehot128:0.75+field_empirical_5:0.25 | 2.31386 |
| catboost_normalized_onehot128:0.25+field_empirical_5:0.75 | 2.31455 |
| lgbm_physical:0.5+field_empirical_5:0.5 | 2.31540 |
| lgbm_physical:0.75+field_empirical_5:0.25 | 2.31540 |
| lgbm_physical:0.25+field_empirical_5:0.75 | 2.31642 |
| lgbm_physical | 2.31651 |
| catboost_normalized_onehot128 | 2.31745 |
| field_empirical_5 | 2.31943 |
| field_empirical_10 | 2.32167 |
| catboost_context_onehot | 2.32275 |
| lgbm_normalized | 2.32560 |
| action_empirical | 2.37403 |
| lgbm_context | 2.41725 |
| lgbm_flexible | 2.44503 |

## Data coverage

| Season | Retained plays | Raw rows | Unassigned penalty rows | Measured duration coverage |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 45,304 | 49,922 | 1,024 | 0.0% |
| 2022 | 44,876 | 49,434 | 985 | 81.5% |
| 2023 | 45,118 | 49,665 | 1,050 | 92.0% |
| 2024 | 44,786 | 49,492 | 1,134 | 92.3% |
| 2025 | 44,129 | 48,771 | 1,057 | 90.6% |

Dataset SHA-256 identity: `e034f77e4cb444b8b53f329fb1c104ab2b4fe87686004e33ef926122bd612f66`.
The committed [manifest](dataset-manifest.json) records original URLs, source terms,
retrieval/registration metadata, and hashes for every source and prepared file.
The [audit](data-audit.json) records exclusions and missingness.
The [timing audit](timing-audit.json) separates stopped-clock observations/zero-time
tries, wall-duration proxy fallbacks, and missing timing by action. Clock values
are target-only; no clock or tactical state enters the predictors.

## Artifacts and reproduction

- Evaluated kernel: `experiments/20261129T033205-ff3412de5f/kernel.joblib`.
- Evaluated run: `20261129T033205-ff3412de5f`. Its run manifest, source archive, model, and test
  forecast file are in `experiments/<run-id>/`.
- `evaluated_model.json` points to weights trained through2024. If present,
  `deployment.json` points to the later all-data refit; that exact artifact does
  **not** have an independent holdout season.
- Every run stores exact source bytes and dataset/artifact hashes. Interrupted
  preparation/model-development experiments remain recorded as failed runs.
- Reproduce with `uv sync --locked`, `uv run football-data`,
  `uv run football-train search`, `uv run football-train test` and optionally
  `uv run football-train deploy`. An existing selection/test report is protected
  against overwrite. In a fresh reproduction checkout, first archive the committed
  reference reports with `mkdir -p experiments` then
  `mv reports experiments/reference-reports`; rerun the pipeline to create a new
  report set. Do not treat repeated testing on this season as fresh evidence.

The model has a broad action space, not playbook/defensive-call granularity. It
requires the MDP to resolve rules, penalties, ambiguous kick recovery chains and
clock runoff. Durations and auxiliary donor marks are not independently selected
by the primary likelihood objective. New kickoff rules and sparse action/field
combinations remain limitations. See [the complete contract](../docs/model.md).
