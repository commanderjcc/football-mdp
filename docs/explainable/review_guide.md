# Explainable transition portfolio: recommendation and review guide

Retain the measured action-specific portfolio of smoothed tables, shallow trees
and additive spline probability curves. Its inputs are broad action and physical
field position. A future controller supplies the action; deterministic rules
administer down, yards to gain, possession and scoring. Tactical down/distance,
clock, score and timeout state are excluded from learned predictors.

This family is integrated alongside the predictive family in PR #9. Their APIs,
commands and generated stores are isolated. See [the integration guide](../model-families.md)
for loading original artifacts and selecting a family. Historical JSON/HTML
reports retain original workspace-relative paths; Markdown examples use the new layout.

## Reading order

1. [Original benchmark](model_report.md): cohort, selected component for each
   action, coarse joint proper scores, calibration and examined 2025 results.
2. [MDP boundary](mdp.md): rules adapter, geometry, exact-yard completion and
   explicit external timing/penalty requirements.
3. [Source and dataset guide](data.md) and [snapshot](data_snapshot.json): exact
   source identities, retrieval metadata, exclusions and chronological ordering.
4. Follow-up reports below, which preserve the original deployment and test
   artifacts and use retrospective pre-2025 chronological development.
5. [Artifact index](artifact_index.json): immutable local run references and hashes
   for the deployment and report audits. Each benchmark JSON also retains the
   candidate/source/model identities for its own study.

## Evidence and retained decisions

| Study | Result | Recommendation |
| --- | --- | --- |
| [Original portfolio](model_report.md) | Examined 2025 joint mechanism/gain-bin NLL 2.25505 versus action-prior 2.33490; paired game-bootstrap delta −0.07985 [−0.08487, −0.07524] | Retain the saved action-specific portfolio as the measured reference |
| [Pre-snap formation/personnel/box](presnap_report.md) | Normalization and matched-estimator ablations do not establish a feature gain sufficient to replace the incumbent | Retain the simpler physical schema |
| [Field-goal environment](field_goal_report.md) | Recorded roof/weather proxies provide no clear matched proper-score improvement; kick-time availability is unverified | Retain the incumbent; never fabricate weather or headwind |
| [Spline convergence](convergence_report.md) | Same-objective continuation resolves a real dropback optimization residual and gives a small chronological development gain | Preserve the measured portfolio; expose the numerical refinement separately, without new 2025 selection |
| [Nullifying penalties](penalty_report.md) | Intended action and ready-for-play exposure are not fully identifiable; missing-action allocations can change comparisons | No invented action-conditioned hazard; use the explicit support/assumption contract |
| [Historical kicker ability](kicker_report.md) | Two shrunk offsets improve mean NLL slightly, but both paired intervals include zero | Retain distance-only research control and the joint portfolio; require caller-supplied intended actor for any offset |

The original 2025 report was examined. It is retained historical evaluation,
not an untouched test for the follow-up candidates. Packaging this PR fits no new
models and creates no predictions. The original final model still includes its
recorded finite-budget spline; the convergence study has not silently replaced it.

## What the controller may rely on

`TransitionKernel.distribution` exposes a normalized distribution over mechanisms
and enforced gain bins, with coach-readable counts, splits or additive log-odds
contributions. Geometry constrains gains and scoring endpoints. The sampler
retains donor source keys and flags outcomes needing external rules.

This is a partial transition kernel. The current empirical within-bin exact-yard
completion has not been independently scored as an exact-yard density. It does
not identify live-play duration; snap-to-next-snap differences also include the
historical controller's tempo, timeouts and administration. Supply timing
externally, and do not confuse elapsed live play with between-play runoff.

Many nullifying penalties lack intended-action attribution. Selectable run/pass
distributions therefore omit part of the penalty hazard. Calling
`assess_penalty_support` flags unresolved population hazard even for an ordinary
sampled outcome. `requires_external_rules` alone is not a completeness guarantee;
an unestimated hazard is not zero. Full enforcement, overtime, rare rules and
changing kickoff regimes remain external. Historical observational conditionals
also do not identify responses to arbitrary offensive/defensive play designs.

## Reproduction and artifact availability

The [README](README.md) supplies acquisition, training and per-study commands.
CI and unit tests use synthetic inputs and need no raw data or saved models:

```sh
uv sync --locked --python 3.12
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -q
uv run ruff check .
git diff --check
```

Data, experiment directories, model weights, donors and source archives remain
Git-ignored. The artifact index records their relative paths, exact byte sizes,
SHA-256 hashes and run-manifest identities. They are retained in the originating
workspace; this PR does not publish an artifact download endpoint. Use `TransitionKernel.load_legacy` against that original workspace or an exact
archive with its original `data/` and `experiments/` paths to load the measured deployment.
New runs use the isolated layout described in the integration guide. Model serialization is trusted-local `joblib` only.

A fresh download from mutable upstream URLs can produce different bytes. Source
and dataset hashes make that difference detectable; they cannot recreate missing
historical bytes. Verify restored artifacts with `football-explainable-exp verify RUN_ID`.
Run `football-explainable-exp compare RUN_ID ...` only for runs sharing the same dataset and
split protocol; the combined studies intentionally use different cohorts.

The full original training command evaluates 2025. Use it only to reproduce the
historical protocol, not to select new features against an allegedly untouched
holdout. Further development must keep a declared earlier chronological protocol
or obtain a genuinely new external evaluation period.
