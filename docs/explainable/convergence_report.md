# Dropback spline: numerical convergence versus predictive evidence

**The cap was a real optimization residual, rather than only a warning-label issue.** A bounded continuation reached the requested gradient tolerance with exactly the same spline, regularization, prior mixture and physical conditioning. Development NLL improved slightly across three rolling folds, but this does not establish a new independent deployment result. The saved portfolio and examined 2025 artifacts remain unchanged.

Pooled dropback development ΔNLL: **-0.0005491 nats/play**, nominal paired game-bootstrap 95% interval **[-0.0007155, -0.0003886]**. This is a small numerical refinement, not a reason to claim that numerical convergence alone resolves model limitations.

## Exact component and model

The original report's capped component is **dropback → spline-k11-C10**: a multinomial logistic curve over joint mechanism/gain-bin labels, 11 equally spaced knots over 0–100 yards, cubic B-splines without their final bias basis, an intercept, `C=10`, `tol=1e-5`, L-BFGS with 300 iterations, and a 1% training action-prior mixture. The shared field-geometry mask remains unchanged. At deployment refit this component saw 147,960 dropbacks from 2018–2024 and 94 observed classes, with fixed schema smoothing covering unseen legal labels.

Saved deployment run: `20261129T030655-da3f20de6f`. The new training-only probe is `20261129T043312-53e71cc6ef` and is never substituted into that artifact.

## Conditioning and optimizer diagnostics

The objective was checked directly using scikit-learn's multinomial convention:

```text
J(W,b) = weighted_mean[-log softmax(B(field)Wᵀ+b)[target]] + ||W||²/(2*C*N)
N = sum(sample_weights); intercept b is unpenalized
```

Finite-difference gradient tests and expanded-row versus weighted-objective tests verify this convention. Optimizer gradients are measured before the probability prior mixture and geometry mask; proper predictive scores are measured after both. These are different quantities and are reported separately.

The original weighted augmented design has full rank 13, but condition number **1309.9**. Its observed class counts range from **2 to 42,974**. Correlated spline/intercept directions and rare-class curvature plausibly explain slow first-order progress. This design condition number is not the full multinomial Hessian condition; softmax has a common-intercept gauge direction. No unverified condition-number correction or naive feature rescaling was presented as an equivalent regularized model.

| Saved component diagnostic | Original 300 | Additional 900 call |
| --- | ---: | ---: |
| Regularized objective | 2.5425649271 | 2.5414673194 |
| Raw training NLL | 2.5378896360 | 2.5364340811 |
| L2 penalty contribution | 0.0046752910 | 0.0050332383 |
| Gradient infinity norm | 0.00013375877 | 9.5345422e-06 |
| Iterations in call | 300 | 708 |

The original gradient was 13.4 times its requested tolerance. The continuation meets that tolerance without changing statistical regularization. The smaller L2 objective does not prove a global numerical error bound, exact optimizer invariance or future predictive superiority.

## Bounded comparison and exact aggregation

Three declared rolling folds: train 2018–2021 → validate 2022; train 2018–2022 → validate 2023; train 2018–2023 → validate 2024. Both budgets use identical train and validation dropbacks, with no down/distance/clock/score/team or post-snap predictor additions. These seasons have informed prior work, so they are retrospective chronological development, not untouched new final tests. 2025 outcomes are not loaded into the new fit frame or predicted.

Each pair is a cold 300-iteration fit and a same-parameter warm continuation with at most 900 additional iterations. Warm starts reset L-BFGS history and are not guaranteed to match the path of a single uninterrupted 1200-iteration call. One extra continuation starts directly from the actual saved deployment component on exactly its original 2018–2024 training rows; that probe uses training/physical-grid diagnostics only.

The plan caps optimization at 7 calls/4500 total possible iterations, one CPU/BLAS thread, and a 600-second shell deadline. No new feature combinations or regularization sweep was run. Original spline explanatory curves and additive log-odds calculations are retained.

Repeated observations at the same field position and target are grouped with their exact counts as sample weights. This preserves total likelihood, `C`, intercept treatment and the original parameterization; it is not subsampling or a change to the prior. It reduces the deployment training computation to 4,357 unique pairs rather than 147,960 expanded rows. Floating reduction order and line-search decisions can still change a finite-iteration fit, so a supplemental comparison against the original stored pre-2024 candidate is retained below.

## Development proper scores

| Validation season | Baseline 300 NLL | Continued NLL | ΔNLL | Paired 95% interval | Baseline gradient∞ | Continued gradient∞ |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 2022 | 2.5197054 | 2.5195467 | -0.0001586 | [-0.0003766, +0.0000545] | 8.838047e-05 | 8.832599e-06 |
| 2023 | 2.5580437 | 2.5574107 | -0.0006329 | [-0.0008929, -0.0003862] | 0.0005614768 | 9.907891e-06 |
| 2024 | 2.5428992 | 2.5420421 | -0.0008570 | [-0.0012211, -0.0004641] | 9.136646e-05 | 9.846918e-06 |

| Pooled score | Baseline 300 | Continued |
| --- | ---: | ---: |
| joint_nll | 2.54034091 | 2.53979179 |
| event_nll | 1.09765914 | 1.09714936 |
| joint_brier | 0.86339351 | 0.86321727 |
| event_brier | 0.56652858 | 0.56634955 |
| gain_rps | 0.13221440 | 0.13218559 |

Paired uncertainty resamples 854 whole games, 2000 draws, seed 42. It is nominal and conditional on these development folds, not independent evidence against the saved 2025 score. Each run preserves convergence warnings or their absence, solver/tolerance, iteration budget, weighted objective/gradient and predictive proper scores.

On the matched 2024 validation rows, the original unaggregated finite-budget candidate scores 2.54290037, grouped 300 scores 2.54289918, and continued scores 2.54204214. The stored reference check is `20261129T043654-d1f644d0a2`. These small baseline differences reflect finite-iteration numerical paths, not different likelihoods or training labels. The direct saved-model training probe independently confirms the original residual and its reduction.

## Probability stability and rare-event calibration

Validation mean total-variation shifts are small but nonzero:

| Validation season | Mean total variation | Maximum joint-cell change | Maximum field-grid total variation |
| --- | ---: | ---: | ---: |
| 2022 | 0.003070 | 0.009564 | 0.011410 |
| 2023 | 0.003493 | 0.016825 | 0.017935 |
| 2024 | 0.003956 | 0.019431 | 0.021822 |

For the actual saved deployment component, uniform 1–99 yard field-grid mean total variation is 0.005560, maximum 0.022853, at yardline_100=5; the largest joint-cell probability change is 0.021205. Uniform field-grid differences are a numerical sensitivity check, not game-frequency-weighted calibration or new held-out performance. The original cap is therefore not assumed harmless, especially near sparsely supported field boundaries.

| Outcome | Observed count | Observed rate | Baseline forecast | Continued forecast | ΔBrier 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| explosive20 | 5666 | 8.8556% | 8.9572% | 8.9686% | [+0.00000123, +0.00000664] |
| intrinsic_turnover | 1693 | 2.6461% | 2.7286% | 2.7244% | [-0.00000115, +0.00000066] |
| loss | 5792 | 9.0525% | 8.8937% | 8.8967% | [-0.00001004, -0.00000286] |
| offense_td | 2538 | 3.9667% | 3.3220% | 3.3360% | [-0.00013676, -0.00010063] |
| sack | 3902 | 6.0986% | 5.7932% | 5.7917% | [-0.00000358, +0.00000008] |
| safety | 24 | 0.0375% | 0.0194% | 0.0194% | [-0.00000073, +0.00000014] |
| tail40 | 882 | 1.3785% | 1.4736% | 1.4711% | [-0.00000133, -0.00000039] |

Longer optimization improves touchdown, loss and 40+ yard Brier scores, but 20+ yard gain Brier slightly worsens. Turnover/sack/safety intervals include zero, and the safety sample is small. Touchdown probability remains underpredicted on average; removing an optimization warning does not solve calibration/model misspecification. Full per-fold reliability bins, event-marginal proper scores, gradients and class support are in [convergence_benchmark.json](convergence_benchmark.json).

## Decision and most valuable remaining limitation

The numerical improvement is real and preserves coach-readable probability curves. For future training runs, exact count aggregation and an explicitly monitored larger budget are useful engineering changes. The saved deployment portfolio remains unchanged; this batch provides small retrospective predictive evidence, not a new untouched final evaluation or authorization to rewrite the historical benchmark.

**The most valuable remaining limitation is controller-valid transition completeness, particularly action attribution and enforcement for nullifying penalties.** A controller can exploit optimistic run/pass dynamics when a large part of the penalty hazard is outside selectable-action outcomes. Reliable intended-action/foul labels or an explicitly justified exogenous penalty mechanism are more valuable than another round of smooth-curve tuning. Independently measured live-play timing also remains necessary for timeout/clock decisions; observed start-to-next-start gaps include historical tempo and administration and cannot simply fill that role.

## Reproduce and preserve

```sh
timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.convergence_experiments
uv run python scripts/explainable/report_convergence.py
uv run pytest -q
uv run ruff check .
```

Dataset ID: `71363e3592423f4bbdd9f244fa6522eaf43be9f7d5df6686e7102fe318a6391b`; source/input hashes and original artifact references are in [convergence_dataset.json](convergence_dataset.json). Plan: `experiments/explainable/convergence_plan.json`; summary: `experiments/explainable/convergence_summary.json`. Each fit retains code snapshot, exact input identity, aggregation/solver settings, seed, model, warning outcomes, objective/gradient diagnostics, proper scores and calibration. The [original benchmark](model_report.md), [context](presnap_report.md) and [field-goal](field_goal_report.md) studies remain separate and unchanged.
