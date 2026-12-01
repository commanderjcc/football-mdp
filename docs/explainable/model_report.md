# Explainable NFL outcome-kernel benchmark

Selected **action-portfolio** using 2024 validation joint negative log-likelihood (NLL). After freezing those choices and refitting on 2018–2024, the 2025 holdout score is **2.25505 nats/play**, versus **2.33490** for the identically refitted action-prior baseline. Lower is better. This is a **8.3% increase in geometric-mean probability assigned to the observed joint outcome**, not an accuracy percentage.

Selected-minus-baseline NLL is -0.07985; the paired game-cluster bootstrap 95% interval is [-0.08487, -0.07524] nats/play (285 games, 2,000 resamples, seed 42). This measures uncertainty within this held-out season, not robustness to future rules or policy changes.

These results validate a **coarse mechanism × enforced-gain-bin outcome distribution**. They do not validate exact-yard completion, live-play duration, penalty administration, or causal transitions under arbitrary offensive and defensive calls.

## Protocol and data

- Raw snapshots: 389,358 nflverse PBP rows across 2,227 games, 2018–2025; 2023–2025 FTN participation audited separately.
- Prepared: 360,420 outcomes, including 19,975 unattributed-penalty diagnostics. 674 candidate records with unresolved outcomes are quarantined; 28,264 administrative/unsupported records excluded.
- Search training: 2018–2023 (269,613 rows, including diagnostics; 254,884 controllable actions).
- Selection: 2024, 43,037 controllable actions in 285 games. 31 preregistered configurations plus the validation-selected action portfolio.
- Final structures/hyperparameters freeze before refitting on 2018–2024; no test-driven retuning.
- Holdout: 2025, 42,524 controllable actions in 285 games. Only selected and baseline models evaluated; test results did not select a family.
- Primary scores use natural observed controllable-action frequencies. Unattributed penalties cannot be selected and do not enter primary scores.
- Predictors: action and physical field position only. No down, yards to go, game clock, score, timeouts, quarter, team identifiers, future possession, EPA, WP, air yards, or realized coverage.
- Every candidate uses the same physical support rules and positive smoothing for unseen legal labels. Evaluation never drops a low-probability held-out outcome.

Dataset ID: `5b836a0f4ef7d5a5315ea22a80539b1895a333ac75f41d58e5dc0bc8699f2a9a`. The versioned [snapshot manifest](data_snapshot.json) contains source URLs, retrieval metadata, attribution, terms references, and exact hashes. See [data construction and audit](data.md) for bins, action classification, coverage, and exclusions.

## Selected mechanics

Each component is either a smoothed count table, a short field-position decision tree, or an additive spline curve on outcome log odds. The factorized variants first predict the mechanism, then the gain distribution conditional on that generated mechanism. All mechanisms are integrated at prediction time. Scoring endpoints and feasible gains are imposed explicitly, and the resulting distribution is normalized. Explanations expose the actual counts, backoff weights, thresholds or log-odds contributions, and physical normalization.

| Action | Validation-selected component |
| --- | --- |
| dropback | spline-k11-C10 |
| extra_point | spline-k7-C0.1 |
| field_goal | spline-k11-C10 |
| kickoff | tree-d3-s150 |
| kneel | spline-k11-C10 |
| punt | spline-k11-C1 |
| run | tree-d5-s150 |
| spike | tree-d3-s30 |
| two_point_pass | factorized-spline-k7-C1 |
| two_point_run | tree-d3-s30 |

Per-action selection uses the same validation season as the search. It can overfit rare actions; the independent holdout evaluates that selection optimism.

## Holdout scores

| Score | Selected | Action prior |
| --- | ---: | ---: |
| joint_nll | 2.255050 | 2.334897 |
| event_nll | 0.674564 | 0.749554 |
| joint_brier | 0.819610 | 0.830443 |
| event_brier | 0.340864 | 0.352242 |
| gain_rps | 0.100602 | 0.101692 |

All scores are lower-is-better. `gain_rps` is the mean squared gain-bin CDF error across ordered bin thresholds; it is not a yard-valued CRPS. Mechanism reliability bins are included in [the machine-readable results](benchmark.json).

| Action | Test plays | Selected joint NLL | Prior joint NLL | Difference |
| --- | ---: | ---: | ---: | ---: |
| dropback | 20,772 | 2.52877 | 2.63558 | -0.10680 |
| extra_point | 1,330 | 0.22892 | 0.23119 | -0.00227 |
| field_goal | 1,103 | 0.40696 | 0.44651 | -0.03954 |
| kickoff | 2,905 | 2.03969 | 2.03246 | +0.00723 |
| kneel | 452 | 0.54094 | 0.54483 | -0.00389 |
| punt | 2,038 | 1.34671 | 1.43285 | -0.08614 |
| run | 13,714 | 2.45028 | 2.52127 | -0.07100 |
| spike | 80 | 0.00479 | 0.00665 | -0.00186 |
| two_point_pass | 98 | 0.74130 | 0.74273 | -0.00144 |
| two_point_run | 32 | 0.69207 | 0.69284 | -0.00077 |

The 2024 dynamic kickoff and 2025 touchback-location changes break stationarity. Refitting includes 2024, but cannot learn the new 2025 rule from prior seasons. Kickoff performance is reported explicitly and needs rules-aware/current-regime modeling before deployment. Rare-action differences should not be interpreted as individually significant.

## Validation leaderboard

| Candidate | Joint NLL |
| --- | ---: |
| action-portfolio | 2.291665 |
| tree-d5-s150 | 2.293848 |
| tree-d3-s150 | 2.294320 |
| spline-k11-C10 | 2.295141 |
| tree-d3-s30 | 2.295287 |
| spline-k11-C1 | 2.296109 |
| factorized-spline-k7-C1 | 2.296157 |
| spline-k7-C10 | 2.296388 |
| tree-d5-s30 | 2.297983 |
| spline-k7-C1 | 2.298121 |
| factorized-zones-w5 | 2.299833 |
| spline-k4-C10 | 2.300032 |
| zones-w5-s500 | 2.300418 |
| tree-d7-s150 | 2.300590 |
| zones-w5-s100 | 2.301691 |
| spline-k11-C0.1 | 2.302316 |
| factorized-spline-k4-C1 | 2.302578 |
| spline-k4-C1 | 2.304175 |
| zones-w5-s20 | 2.304353 |
| factorized-spline-k7-C0.1 | 2.304372 |
| factorized-zones-w10 | 2.304602 |
| zones-w10-s500 | 2.304782 |
| zones-w10-s100 | 2.305197 |
| zones-w10-s20 | 2.306404 |
| spline-k7-C0.1 | 2.307017 |
| tree-d7-s30 | 2.310303 |
| factorized-spline-k4-C0.1 | 2.312356 |
| spline-k4-C0.1 | 2.315091 |
| zones-w20-s500 | 2.319304 |
| zones-w20-s100 | 2.319404 |
| zones-w20-s20 | 2.319818 |
| action-prior | 2.371818 |

Every NLL in this table uses the same 2024 outcomes and training years. The action prior is also conditioned on legal geometry, so improvements measure learned field dependence beyond deterministic field constraints.

## Optimization and verification

Spline fits have a recorded 300-iteration optimization budget. Some candidate components reach it; their actual fitted probabilities, rather than hypothetical converged optima, were scored. Per-component iteration diagnostics are retained in benchmark.json.

Final selected, actively used spline components reaching the cap: **1**. A zero count does not imply every discarded candidate converged.

Targeted tests cover probability normalization, unseen-label smoothing, predictor isolation, factorization, exact explanation calculations, field geometry, chronology corrections, scoring with penalties, intrinsic turnovers versus turnover on downs, source integrity, proper scores, clustered pairing, serialization and rule-adapter behavior. Every registered input, code snapshot and model artifact is hash-verified.

## Use and remaining boundaries

Final run: `20261129T030655-da3f20de6f`. Model: `experiments/explainable/20261129T030655-da3f20de6f/model.joblib`; the adjacent `donors.parquet`, `selection.json`, `test_metrics.json`, `test_prior_metrics.json`, `uncertainty.json`, `explanations.json`, `data_audit.json`, `source.zip`, and `run.json` are the retained local artifacts. Load through `TransitionKernel.load(root, run_id)`.

The train-only exact-yard sampler chooses an empirical donor within the sampled joint bin and prefers the nearest physical field position. It enforces exact scoring endpoints and reports a uniform feasible-integer fallback for smoothed labels with no donor. It never copies down-based first-down/possession decisions. Penalty metadata and source keys are retained, and outcomes needing adjudication are flagged.

Deployment gaps remain material: live-play timing is not identifiable from consecutive snap clocks; unattributed nullifying penalties mean selectable actions omit the full penalty hazard; full enforcement, rare kick rules and overtime need external administration. Actual defensive calls and detailed intended offensive designs are not identified by realized FTN coverage/target-route annotations. Team strength is averaged over. The model is conditional on historical action choices and defenses, not a causally identified response to arbitrary coaching policies. See [MDP integration details](mdp.md).

The dataset and experiment artifacts are Git-ignored. Preserve `data/explainable/` and `experiments/explainable/` together; versioned summaries and hashes alone cannot recreate mutable upstream bytes. Reproduce with the README commands and the retained snapshots. Repeatedly tuning on 2025 would require a new external holdout.
