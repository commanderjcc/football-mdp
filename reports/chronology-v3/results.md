# Chronology correction and bounded corrected-data refit

**V1/v2 preparation and performance conclusions are superseded by this correction.**
Their datasets, tracked models, bundles, source snapshots and reports remain intact.
The leading family is **action_unshrunk_control**, unchanged from the v2 study. This is retrospective development evidence; no new untouched test
exists and no corrected model is evaluated or selected on 2025.

## Root cause and policy

The [nflreadr dictionary](nflreadr-dictionary-pbp.csv) defines `order_sequence` as
"Column provided by NFL to fix out-of-order plays." `play_id` identifies a play;
it does not establish chronology. Both next-spot and clock-label preparation had
sorted on `play_id`.

Corrected preparation uses finite numeric `order_sequence` within each game.
Equal sequence values retain original source-row order without dropping distinct
play records. If any sequence is missing, nonnumeric or nonfinite, that entire
game uses original source order; other games still use valid sequence values.
Missing game/play keys and duplicate game/play keys raise errors. Clock or play-ID
sorting is never used as a fallback. Focused tests cover endpoint and clock
regressions, ties, whole-game fallback, invalid sequences and identifier failures.

All 2021–2025 source rows have valid sequences. Twelve 2021 rows tie across two games;
source order resolves these ties. No raw row is flagged deleted and no valid-spot
raw row lacks its half label in these snapshots. This audit fixes ordering; it
does **not** prove every complex penalty/recovery/endpoint assumption correct.

## Exact impact by game/play key

All retained keys, action labels, event labels, and predictor values are unchanged.
The next-coordinate column includes metadata for plays whose modeled displacement
continues to come from `yards_gained`; its change count is not a count of trained
yard-label changes. Changes to physical displacement can also be hidden by the
canonical zero mark used for scoring/penalty events.

| Season | Retained plays | Yard-bin changes | Physical displacement changes | Observed next-coordinate changes | Clock-label changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 45,304 | 9 | 16 | 101 | 36 |
| 2022 | 44,876 | 4 | 7 | 44 | 626 |
| 2023 | 45,118 | 1 | 1 | 20 | 668 |
| 2024 | 44,786 | 1 | 1 | 25 | 702 |
| 2025 | 44,129 | 1 | 1 | 3 | 687 |

Across 2021–2024 this is 15 changed yard bins, 25 displacements, 190 observed next
coordinates, and 2,032 clock labels. Action coverage and common pre-snap feature
coverage remain identical. The 2025 row is a data-correction audit only, with no
model-score assessment. [Impact details](impact.json), [all changed rows](changed_rows.csv),
[clock missingness/value changes](timing-impact.json), and
[preparation audit](preparation-audit.json) preserve exact affected keys and actions.

Reproduced examples: 2022_01_IND_HOU play 4120 punt −9→+37 yards;
2023_03_IND_BAL play 3909 kickoff −19→+55; 2024_18_CHI_GB play 4036 kickoff +15→+45.

Preparation schema/recipe version 2 writes to `data/processed/chronology-v3/` and
refuses to overwrite a registered destination. The [new manifest](dataset-manifest.json)
records the original raw source hashes plus preparation, chronology and timing
source hashes. New dataset identity: `9400fa9ac6b143dd4dbb3c9afb398c7ca060d697e76d114ff1abd6f5f59f7e9b`.
The old dataset remains at `data/processed/`, with content-addressed copies intact.

## Declared corrected-data comparison

Train 2021/calibrate 2022/assess 2023; train2021–2022/calibrate 2023/assess 2024.
Only the useful existing physical LightGBM, normalized context CatBoost and
field-position empirical prior are refitted. Hyperparameters, seeds and calibration
strengths match the preceding study. No new model/feature grid is searched. Base
models stay fixed between earlier calibration and later assessment. All five
mixtures share exactly the same corrected plays. Fits are sequential, one CPU
thread. The [protocol](protocol.json) was committed before refitting.

Joint event/yard-bin NLL is lower-is-better. Deltas and game-bootstrap intervals
compare corrected-data refits to the fixed 50/50 architecture on the same corrected
labels. The last column uses **old fitted weights** replayed on corrected labels;
it separates label rescoring from retraining/chronological row-order effects.
Intervals use 2,000 game-cluster resamples and do not adjust for model selection.

| Candidate | 2023 corrected NLL | 2024 corrected NLL | Pooled corrected NLL | Delta vs corrected fixed blend [95% CI] | Old weights / corrected labels NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1_fixed | 2.348178 | 2.360917 | 2.354524 | +0.000000 [+0.000000, +0.000000] | 2.354946 |
| fixed_prior10 | 2.342405 | 2.353655 | 2.348009 | -0.006515 [-0.006713, -0.006319] | 2.348371 |
| global_calibrated | 2.344300 | 2.317828 | 2.331113 | -0.023411 [-0.025354, -0.021422] | 2.332266 |
| action_shrunk | 2.337307 | 2.314612 | 2.326001 | -0.028523 [-0.030360, -0.026666] | 2.327314 |
| action_unshrunk_control | 2.315224 | 2.312995 | 2.314114 | -0.040410 [-0.041974, -0.038937] | 2.314832 |

[Legacy forecast replay](legacy-replay.json) includes every v2 forecast, including
negative feature experiments, rescored by exact corrected game/play keys. It is
**not** a refit of those rejected features. [2023](assess_2023.json) and
[2024](assess_2024.json) contain per-action scores, rare-event/tail proper scores,
reliability bins, common-coverage comparisons and paired uncertainty. The same
predeclared guards require both-fold improvement, a pooled interval upper bound
below −0.002, and no >5% rare/tail Brier deterioration where at least 50 events occur.
[Summary](summary.json) records guard outcomes. A passing candidate is still a
development artifact and does not become the deployment automatically.

## Preservation and supersession

158 original files are guarded by exact hashes, including original raw/
prepared data, v1/v2 reports, serialized weights, forecast artifacts, manifests,
source archives and the v1 bundle. The superseded numbers have not been edited.
Use [the supersession record](supersession.json) to identify affected historical
conclusions. The original 2025 assessment is historical and is not repeated as a
new untouched final test. The historical programs must be run from their archived
source snapshots if reproducing the old bug; live preparation uses corrected
chronology. The corrected candidate is packaged separately when available.

For the leading family, corrected refitting changes pooled NLL from 2.314832 (old weights, corrected labels) to 2.314114; paired delta -0.000718 [-0.000878, -0.000561].
