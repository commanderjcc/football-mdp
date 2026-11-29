# Timing feasibility and bounded conditional clock models

**A conditional game-clock head is useful on the labeled, supported stop cohort;
a full game timing law is not identified.** Selected development head: **geometry_boost**.
Elapsed live-play duration and between-play/controller runoff remain unavailable.
No original v1/v2/v3 kernel, bundle, source snapshot or report is overwritten.
The [separate portfolio metadata](candidate.json) identifies the verified research artifact.

## Separate quantities and source semantics

The [PBP dictionary](../chronology-v3/nflreadr-dictionary-pbp.csv) calls `time_of_day` a UTC time of play and `end_clock_time`
"game time at the end of a given play"; the actual latter values here are UTC
ISO timestamps. Neither field establishes exact snap/whistle semantics. The data
include a zero timestamp interval for a kickoff touchback (flight cannot take zero
elapsed time), a 112.713-second interval for a four-yard run, and a 72.470-second
interval for an incomplete pass whose observed stopped-clock difference is six
seconds. These are not interchangeable live-duration labels.

The old .25-second cutoff removes plausible fast kneels/spikes as well as dubious
near-zero records. The 40-second UTC cutoff removes five records, but those records
are not established legitimate live tails; they demonstrate source uncertainty.
This study preserves every raw interval and the negative/zero/short/long flags,
rather than relabeling them as zero or silently winsorizing. **No elapsed-live-play
model is fitted.**

Game-clock labels instead use corrected NFL ordering and immediate next-row clock
readings only where rules guarantee a stopped clock: clean incompletions,
turnovers/scoring and qualified kicks. Penalized/offsetting/review/aborted/deleted/
no-play records, non-stop outcomes, invalid clocks and period boundaries are
excluded explicitly. Positive punt distance establishes crossing evidence. Both
readings must lie in 0..900; the next reading must be positive, avoiding period-end
censoring. Nonnegative integer differences are retained, including two non-kick
zero readings at source clock resolution. They are not assertions of zero elapsed
live duration. Tries have deterministic zero **game-clock** consumption in a
separate branch; they are excluded from learned-head metrics.

No qualified pre-2025 observation exceeds 40 seconds, so removing the old upper
clock cap does not reveal an observed long tail here. That is not proof that
longer plays are impossible. Tail probabilities beyond available observations are
smoothing/model assumptions, not validated tail identification. Censoring and
missingness may be informative; these are conditional observed-cohort models.

| Season | Raw records | Clock labels | Rule-zero tries | UTC pairs | UTC (0,.25) | UTC >40 | Clock >40 | Non-kick zero clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 49,922 | 13,869 | 1,484 | 0 | 0 | 0 | 0 | 0 |
| 2022 | 49,434 | 13,701 | 1,385 | 36,679 | 8 | 2 | 0 | 1 |
| 2023 | 49,665 | 13,794 | 1,375 | 41,633 | 5 | 1 | 0 | 0 |
| 2024 | 49,492 | 13,317 | 1,456 | 41,441 | 6 | 2 | 0 | 1 |

[All source/label coverage](coverage.json), [timestamp examples](timestamp_filter_examples.csv),
and the [separately registered manifest](dataset-manifest.json) retain source hashes,
label definitions, exclusions and per-action/outcome availability. The parent
corrected file contains 2025 bytes in its provenance, but no 2025 rows are read into
this study or used for modeling/selection.

## Declared chronological development

Train 2021/calibrate 2022/assess 2023, then train 2021–2022/calibrate 2023/assess 2024.
Three heads: action-conditioned smoothed empirical distribution, mechanism-
conditioned hierarchical empirical distribution, and a small 160-tree/7-leaf
LightGBM with action, generated mechanism, field geometry and physical kickoff
rule. A five-value earlier-calibration mixture with the mechanism prior is the
only calibration search. Both folds select full boosted weight. Seed 42, one CPU
thread, no broad grid or assessment early stopping.

All heads are assessed on identical supported labels within each fold. Support
requires at least 50 training and 20 earlier-calibration labels per action/event
cell; kickoff rule regime must also have support. Thus the unseen 2024 kickoff
regime is **not claimed as covered**. The two folds assess 24,146 clock
labels; [evaluation coverage](evaluation-coverage.json) retains every unavailable
or excluded class count. Ordinary running-clock run/completion/sack outcomes have
no defensible clock-stop label and receive no timing prediction. Rare cells and
ambiguous mechanisms also remain unknown. The clock head does not fill the
separate intended-action/exposure denominator for a penalty hazard.

## Proper scores and calibration

The model is a distribution on integer seconds 0..900: one-second bins through 20,
then explicit wider tail bins with uniform integer mass inside each. Log loss is
the log probability of the observed integer second, including bin-width density.
CRPS is exact for this reconstructed forecast, in seconds. These are **conditional
timing-head scores**, not full-game joint-transition scores or elapsed-live scores.

| Head | Integer-second NLL ↓ | CRPS seconds ↓ |
| --- | ---: | ---: |
| action_empirical | 1.81534 | 1.01807 |
| mechanism_empirical | 1.70646 | 0.87491 |
| geometry_boost | 1.65245 | 0.81443 |
| calibrated_geometry | 1.65245 | 0.81443 |

Selected minus mechanism-empirical NLL: -0.05401
[-0.05897,-0.04948]. CRPS change:
-0.06048
[-0.06506,-0.05596]. Intervals use 2,000 paired game-cluster
resamples and do not adjust for model selection. Both folds improve both scores
and pass the fixed tail guard. The declared rule retains a simpler empirical head
unless stronger improvement clears these checks.

[Fold 2023](assess_2023.json), [fold 2024](assess_2024.json),
[per-action/outcome calibration](group-calibration.json),
[pooled calibration](pooled-calibration.json) and [clustered uncertainty](uncertainty.json)
record per-group scores, tail Brier/count checks, randomized PIT deciles and
interval coverage. Discrete interval coverage is compared with the forecast's
own implied coverage, not assumed equal to the nominal level when point masses
make that impossible. No examples above 40 establish calibration in that tail.

## Generative interface and identification boundary

The separate portfolio first samples the physical mechanism with the preserved
corrected-v3 kernel; then it draws conditional clock consumption. Callers supply
only the original pre-snap input allowlist. Teacher-forced observed outcomes are
used for head training/evaluation only, never required pre-snap at inference.
The mechanism source game/play is **not** the source of the new timing draw;
separate timing-model provenance is attached to each result.

The portfolio returns `game_clock_seconds=None` for unsupported cells, unseen
kickoff regimes, missing mechanism-quality evidence, unresolved outcomes and
unverified punt crossings. It never falls back to UTC intervals for game clock.
`live_seconds`, `elapsed_live_seconds` and `between_play_runoff` remain `None`.
A separately named unvalidated UTC proxy may be exposed for inspection. Tries
return game-clock zero through their rule branch. The MDP must supply external
clock/period rules and controller runoff; it must not silently substitute zero
for missing timing.

The saved head trains through 2022, calibrates on 2023 and is retrospectively
assessed on 2024. No new untouched test exists, no 2025 score is computed, and this
is a research artifact, not an automatic deployment. Even supported labels do not
prove transport to an arbitrary counterfactual play-calling policy or unobserved
field/rule combinations.

Exact data/code/configuration/seeds/folds, fitted heads, forecasts, failed/negative
outcomes and diagnostics are recorded in the existing tracker. [The protocol](protocol.json)
was committed before fitting. A cache-metadata normalization fix was repeated;
it reproduces identical scores and completed runs now replay without refitting.
A script-only wrapper serialization failure was recorded as a failed artifact; the
replacement uses a stable import path and passes a fresh-process load/sample check.
