# Kernel feature ablation protocol

Fixed before any feature was scored. The machine-readable copy is
[protocol.json](protocol.json). Its SHA-256 is recorded in every result.

## Question

Does a candidate per-play feature improve the #9 explainable transition kernel
on the kernel's own target? Every feature PR is scored by this harness with the
same cohort, target, split, model, bootstrap and decision rule.

## Cohort and target

- nflverse play-by-play 2021–2024, regular season and postseason. The harness
  rejects any other season. 2025 is never read.
- Outcomes come from the kernel's own labeler,
  `football_transition.explainable.data.prepare_frame`.
- Scored plays are the broad `run` and `dropback` actions with no penalty flag.
  This drops spikes, kneels, two-point tries, PATs, kickoffs, punts, field goals,
  and penalty-flagged plays. Sacks and scrambles stay in `dropback`, and
  interceptions and lost fumbles stay in the cohort.
- The target is the kernel's joint `event|gain-bin` label. The enforced endpoint
  includes turnover returns, and touchdowns and safeties end at the goal lines.
  The support is the kernel's fixed per-action support with the `penalty|*`
  labels removed, since the cohort has no penalty plays.

## Base kernel

Field position is part of the base. The base is #9's frozen per-action
portfolio choice: `run` uses `tree-d5-s150` and `dropback` uses
`spline-k11-C10`. Both are wrapped in #9's `PhysicalModel`, which zeroes
field-illegal outcomes. The base is refit on the 2021–2023 cohort. Its choices
are not re-tuned.

## How a feature enters the kernel

For each action, with base probabilities `p0(k | field)`:

`p(k | field, z) ∝ p0(k | field) · exp(φ(z) · β_k)`

This is a multinomial logistic model with the kernel's log probability as a
fixed offset. It matches the multinomial family used by the dropback spline. It
has three properties:

- With `β = 0` it reproduces the kernel exactly. A feature can only move
  probability that the data support moving.
- Outcomes the kernel marks as field-illegal have `p0 = 0`, so they stay at zero.
  Field-legal support is respected without a second mask.
- Every coefficient is specific to the action, because each action has its own
  model. Strength × action and weather × action are therefore built in.

`β` is fit on the 2021–2023 cohort by L-BFGS with an L2 penalty
`‖β‖² / (2C)` on the summed log loss, with `C = 1`. This is the same strength the
stadium and weather PRs used. There are no class intercepts, so the comparison
isolates the feature effect from any recalibration of the base.

Encoding of `φ(z)`, fit on training rows only:

- Numeric columns are standardized. A missing value is set to the training mean,
  and a `__missing` indicator is added when training rows have missing values.
- Categorical columns are one-hot encoded over the training levels, and missing
  becomes its own level. Levels unseen in training encode as all zeros.
- A term `a:b` is the elementwise product of the encoded columns of `a` and `b`.
  Columns may come from different feature tables, and `yardline_100` from the
  base may be used in interactions.
- The encoding is fit separately for each action, on that action's training
  rows, because each action has its own coefficients. Every final encoded
  column, including one-hot levels, missing indicators and interaction products,
  is centered on that action's training mean. Without this, a full one-hot block,
  an uncentered indicator, or a feature that differs only between actions spans
  a constant within an action and acts as a class intercept. That would let a
  feature recalibrate the base kernel. A feature that is constant within an
  action's training rows therefore encodes as zero for that action and leaves
  the kernel unchanged.

**Amendment after review.** The first scored run (harness commit `5517841`) left
one-hot blocks and missing indicators uncentered, contrary to the "no class
intercepts" statement above. Sol review round 1 found this. Round 2 found that
centering on pooled means still left a per-action constant. The encoding is now
fit and centered per action, and every variant was rescored. Nothing else in the
protocol changed.

## Variants

Each feature table is joined to the cohort on `game_id` and `play_id`. A play
missing from a table has missing features. Every variant scores the identical
2024 plays. The variants are `base`, then one per feature table, then the
declared interactions, then all main effects together.

| Variant | Terms |
| --- | --- |
| `strength` | #11 offense and defense rating for the play's action |
| `stadium` | #12 offense side, surface, roof |
| `weather` | #15 exposure, temperature, wind speed and compass components, rain, snow, sun position |
| `weather_x_roof` | weather + roof + roof × temperature + roof × wind |
| `strength_x_field` | strength + each rating × field position |
| `all_main_effects` | every strength, stadium and weather main effect |

Interactions that need features not yet exported here, such as offensive call ×
defensive call (#14, #16) and wind × pass depth, use the same `a:b` syntax.

## Scoring and decision rule

The primary score is mean 2024 joint `event|gain-bin` negative log likelihood,
in nats per play. Also reported are event NLL, joint and event Brier, and the
gain-bin ranked probability score, all from #9's `evaluate`.

Uncertainty is #9's paired game bootstrap. It resamples whole 2024 games with
2,000 replicates and seed 42. Every variant shares the same plays and games, so
each one is compared against `base` on identical resamples.

The rule: a variant **improves the kernel** only if the upper end of the 95%
interval for `variant − base` is below zero. It **worsens** the kernel if the
lower end is above zero. Otherwise it is **inconclusive**. Per-action intervals
and other variant contrasts are descriptive only. Six variants are compared
without a multiplicity correction, which should be kept in mind for any marginal
result.
