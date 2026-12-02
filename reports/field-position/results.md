# Field position and ordinary-play outcomes

Retain `yardline_100` as a pre-snap feature for the reduced transition model.
On 34,355 matched 2024 plays in 285 games, it lowered joint event/gain-bin NLL
from **2.63124 to 2.50062 nats/play**. The paired change was **−0.13062**
with a 95% game-bootstrap interval of **[−0.13591, −0.12541]**, meeting the
[fixed decision rule](protocol.md). Give turnover endpoints separate attention
when evaluating the eventual model. The lost-fumble subgroup scored worse.

## Dataset contract

`ordinary_play_outcomes(raw)` takes complete nflverse game records and returns
one row per eligible play plus a disposition and endpoint audit. Use
`game_id` and `play_id` to join features and inspect source rows. The adapter
uses the repository's chronology policy and explainable outcome preparer.

- `yardline_100` is the original offense's distance in yards to the opponent
  goal line. Own 1 is 99, midfield is 50, and the opponent 1 is 1. The
  end coordinate uses the same offense's perspective. Positive gain
  decreases that coordinate by the same number of yards.
- The observed broad action is run or dropback. Sacks and scrambles belong
  to dropback, and their source flags remain available alongside interception
  and lost-fumble flags. The data do not identify the intended play call.
  Kneels, spikes, tries, actual kicks, deleted plays, nullified/no-play
  records and penalty-flagged plays are outside the cohort.
- Normal scrimmage displacement uses `yards_gained`. An offensive touchdown
  ends at 0. A defensive touchdown or safety ends at 100. Fourth-down
  possession changes leave the physical event unchanged.
- A non-scoring interception or lost fumble uses the next confirmed
  opponent spot in the same game and half. If that offense starts with
  `yardline_100 = 65`, the original offense's end coordinate is 35. This
  official spot includes the return or touchback award. A subsequent
  nullified penalty record can supply its pre-play spot. Kickoffs, tries,
  missing spots, or a next possession by the original offense cannot
  establish a simple turnover endpoint. Raw return yards remain diagnostic.
- An unresolved event or endpoint yields a null joint target. The event and
  raw turnover indicators remain available when known, and compound
  non-scoring possession changes carry an unknown event.

### Checks on the archived games

| Season | Games | Raw records | Ordinary cohort | Complete joint targets | Unknown turnover spot | Unknown event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 285 | 49,922 | 35,074 | 35,053 | 14 | 7 |
| 2022 | 284 | 49,434 | 34,823 | 34,801 | 15 | 7 |
| 2023 | 285 | 49,665 | 34,969 | 34,950 | 14 | 5 |
| 2024 | 285 | 49,492 | 34,367 | 34,355 | 9 | 3 |

Every eligible start agreed with the offense-relative conversion of nflverse
`yrdln`, including all 34,367 in 2024. No games needed source-order fallback.
Sorting 2024 by NFL `order_sequence` put 4,258 raw records in different
positions than sorting by `play_id`. The 2024 dispositions excluded 4,937
nullified/no-play rows, 898 other penalty-flagged rows, 7,844 special-teams,
try, kneel or spike rows, and 1,446 other records. No deleted rows appeared
in that archive.

Of 631 holdout plays with an interception or lost-fumble flag, 574 have an
official next-spot label, 45 have a scoring endpoint and 12 have no joint
target. The 12 include seven interceptions and two lost fumbles with unknown
endpoints, plus three compound non-scoring turnovers. Of the 218 with positive
raw return yards, 182 have a next-spot label, 30 have a scoring endpoint and
six are unresolved. Of 42 flagged touchbacks on turnovers, 39 placed the
opponent at its own 20. A reversed touchback placed the opponent at its own 1.
Two remain unresolved, one at game end and one after the defense lost the ball
back through the end zone on its return. The raw touchback flag alone would
mislabel these cases.

## Retrospective holdout

Both tables fit the same 104,804 complete targets in 854 games from 2021–2023
and scored identical holdout plays in 2024. Both periods include the regular
season and playoffs. The 2025 season did not enter the study. Lower NLL is
better. The intervals resample entire 2024 games, with both losses paired.

| Holdout group | Matched / cohort | Games with matches | Action only | Action + field | Joint change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| All | 34,355 / 34,367 | 285 | 2.63124 | 2.50062 | −0.13062 | [−0.13591, −0.12541] |
| Runs | 13,641 / 13,642 | 285 | 2.58743 | 2.46074 | −0.12669 | [−0.13455, −0.11894] |
| Dropbacks | 20,714 / 20,725 | 285 | 2.66010 | 2.52689 | −0.13321 | [−0.14045, −0.12597] |
| Opponent 20 or closer | 5,294 / 5,294 | 285 | 3.02545 | 2.41321 | −0.61225 | [−0.63955, −0.58295] |
| Own 10 or closer | 926 / 926 | 247 | 2.54858 | 2.45861 | −0.08996 | [−0.11904, −0.05996] |
| Sacks | 1,380 / 1,382 | 280 | 4.26370 | 4.25296 | −0.01073 | [−0.03069, +0.00670] |
| Scrambles | 1,079 / 1,079 | 275 | 2.95990 | 2.83240 | −0.12750 | [−0.16487, −0.09304] |
| Interception flag | 383 / 391 | 210 | 6.58091 | 6.54684 | −0.03406 | [−0.09618, +0.04077] |
| Lost-fumble flag | 236 / 241 | 171 | 7.44482 | 7.66266 | +0.21784 | [+0.09344, +0.36147] |

Event-only NLL on the same matched plays fell from 0.74170 to 0.67896
nats/play, a change of −0.06274 [−0.06652, −0.05934]. The result includes both
event-frequency and displacement information. Field position also constrains
legal outcomes and changes the observed mix of calls. The comparison does
not identify a causal effect or measure the incremental gain over a model
already enforcing field-specific outcome support. The smoothed tables are a
diagnostic, with some mass on physically impossible event/gain pairs. The
game bootstrap measures holdout sampling variation conditional on the fixed
fitted tables. Outcome-based subgroups overlap and are descriptive.

## Reproduce

Run the frozen comparison in the repository's locked Python environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/mdp_optimized/report_field_position.py /path/to/data/raw
```

The inputs are the freely downloadable nflverse/nflfastR play-by-play
snapshots. The `pbp` release asset for each filename can be updated upstream.
The archive sidecars record that actual retrieval times are unknown. NFL data
belong to their respective owners and are governed by their terms. The MIT
license listed on the project site covers its R code. The repository carries
only aggregate results and the reproduction code.
[Release assets](https://github.com/nflverse/nflverse-data/releases/tag/pbp) ·
[Field dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html) ·
[Terms of use](https://nflverse.nflverse.com/#terms-of-use)

| Release filename | Archived SHA-256 |
| --- | --- |
| `play_by_play_2021.parquet` | `525f86e44e53ca39d51931816b464e76a3522491e295af957dc397ad458aa4e4` |
| `play_by_play_2022.parquet` | `4c5cb1a1659ee858fcef2fbe33f5cbf5de6c9a3e4d2cd9ed89209092ff0b4d63` |
| `play_by_play_2023.parquet` | `110cff7521eb00d6c93b9b9fce34676687158b069e917b93943518fd8b0db053` |
| `play_by_play_2024.parquet` | `01c6467c21672ef192dcd1cff42604be378dcda4fa7476f3d0f7c0e509775a3f` |

## Review and verification

The Sol loop completed one review round with GPT-6.1 Sol at medium effort
through Codex's shared model route. Its verdict was **APPROVE**, with no
findings. The reviewer independently ran the four feature tests and checked
the headline numbers against the runner output. No review fixes or declined
findings were needed. Account binding and token usage were not exposed.

An earlier Personal GPT-6.2 Sol attempt at high effort stopped at the usage
limit before returning a verdict. It was cancelled and verified terminal,
and was excluded from the completed round count. The user then selected
GPT-6.1 Sol at medium effort for the remaining work.

The behavior diff at review was five new files and 514 added lines.
Subsequent additions record review and verification only. The locked
Python 3.12 environment passed `ruff check .` and all 156 tests. The full
holdout runner completed using the archived hashes listed above.
