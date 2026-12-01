# Dataset and provenance

The benchmark uses public nflverse NFL play-by-play for seasons 2018–2025, including regular season and postseason. Raw upstream Parquet snapshots are retained unchanged. Participation snapshots for 2023–2025 are audited separately; they are not model predictors in this benchmark.

| Source | Local file | Attribution and terms |
| --- | --- | --- |
| [Play-by-play releases](https://github.com/nflverse/nflverse-data/explainable/releases/tag/pbp) | `data/explainable/raw/play_by_play_<season>.parquet` | nflverse / nflfastR; NFL data owners' terms apply. Do not infer a data license from the software license. See [nflverse's data notice](https://nflverse.nflverse.com/). |
| [Participation releases](https://github.com/nflverse/nflverse-data/explainable/releases/tag/pbp_participation) | `data/explainable/raw/pbp_participation_<season>.parquet` | FTN Data via nflverse, CC-BY-SA 4.0 for these seasons, as stated in the [participation documentation](https://nflreadr.nflverse.com/reference/load_participation.html). |

Each new download writes a `.provenance.json` sidecar with the requested source URL, retrieval time in UTC, SHA-256, HTTP ETag, and Last-Modified value. The prepared manifest embeds source metadata, attribution, and terms references and hashes every input snapshot plus the prepared output. Existing files without a sidecar have an explicitly unknown retrieval time; a registration timestamp is not presented as a retrieval time.

## Reproduce the data

Use Python 3.12 or newer and the repository's locked environment:

```sh
uv sync --locked
uv run python scripts/explainable/download_data.py --sources pbp --seasons 2018 2019 2020 2021 2022 2023 2024 2025
uv run python scripts/explainable/download_data.py --sources pbp_participation --seasons 2023 2024 2025
uv run python -m football_transition.explainable.data
```

The outputs are `data/explainable/processed/transitions.parquet`, `manifest.json`, and `audit.json`. The audit gives per-season row dispositions, action/event counts, source keys for quarantined outcomes, ordering checks, and participation coverage.

The source release URLs are mutable. Keeping already downloaded files preserves their bytes; `--force` replaces them and can invalidate old experiment manifests. Archive `data/explainable/` together with `experiments/explainable/` for long-term reproduction. Those directories are intentionally ignored by Git. The tracker snapshots source code independently for every experiment.

## Snapshot coverage

| Season | Raw records | Games | Prepared transitions | Role |
| --- | ---: | ---: | ---: | --- |
| 2018 | 47,109 | 267 | 43,573 | Training |
| 2019 | 47,260 | 267 | 43,812 | Training |
| 2020 | 47,705 | 269 | 44,233 | Training |
| 2021 | 49,922 | 285 | 46,199 | Training |
| 2022 | 49,434 | 284 | 45,729 | Training |
| 2023 | 49,665 | 285 | 46,067 | Training |
| 2024 | 49,492 | 285 | 45,773 | Validation |
| 2025 | 48,771 | 285 | 45,034 | Held-out test |
| Total | 389,358 | 2,227 | 360,420 | |

Of the raw rows, 28,264 are administrative or have unsupported play types. Another 582 candidate outcomes lack a reliable enforced endpoint, 83 have ambiguous blocked-kick recoveries, and nine have an unsupported action/event combination. These 674 candidate records are quarantined with source keys. No missing yardage is silently replaced with zero. The prepared table includes 19,975 unattributed penalties as a separate diagnostic class, which is not a controller-selectable action.

## Learned transition contract

The model predicts the joint distribution of a physical event and a yardage bin, using only `action` and `yardline_100` as predictors. Its target is `event|gain_bin`. Down, yards to go, score, game clock, quarter, timeouts, goal-to-go, team identities, and observed next possession are not predictors. Current down and distance belong in the deterministic MDP rules layer, which determines first downs and turnover on downs after a sampled physical result.

Broad observed actions are designed run, dropback, kneel, spike, punt, field goal, extra point, kickoff, two-point run, and two-point pass. Scrambles belong to dropbacks, together with sacks; selecting only completed passes or excluding sacks would condition on the outcome. `unattributed_penalty` represents accepted no-play penalties and other penalties whose intended action is unavailable. A no-play penalty can follow a real snap, such as pass interference nullifying a pass. It is not universally a false start or a no-snap event.

Events distinguish normal plays, incompletions, sacks, interceptions, lost fumbles, touchdowns by either side, safeties, penalties, made/missed/blocked/recovered kicks, and try results. Event support and yardage-bin boundaries are fixed before fitting and do not depend on validation or test labels. Bins are left-inclusive with edges `[-inf, -10, -5, -1, 0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 60, inf]`; for integer yards, the `[0,1)` bin is exactly zero.

### Field coordinates and endpoints

`yardline_100` is the acting team's distance to its opponent's goal. Gain is the enforced displacement toward that goal, after returns and accepted enforcement when an endpoint can be identified. Positive gain advances toward the opponent's goal. The next field position in the original actor's coordinates is `yardline_100 - gain`.

For kickoffs, nflverse's `posteam` is the receiving team, unlike punts. Preparation explicitly uses the kicking team as the actor, swaps the source team roles, and changes the kickoff starting coordinate to `100 - raw yardline_100`. An ordinary kickoff from the kicking 35 therefore starts at canonical distance 65. A receiving-team touchback at its own 30 ends at distance 30 from the kicking team's target goal, for gain 35.

Clean scrimmage plays use `yards_gained`; interceptions, fumbles with returns, penalties, punts, and missed/blocked kicks use the next physical record's start when reliable. Administrative records are skipped, but physical action records with missing fields are not skipped to a later outcome. Half/game boundaries and next kickoffs are not treated as physical endpoints. Offensive touchdowns have gain equal to the starting distance; defensive touchdowns and safeties have gain equal to starting distance minus 100. Made field goals and all try outcomes use zero displacement because they end a phase; a following kickoff is not their endpoint.

Chronology uses `order_sequence`, with original source row order for ties. `play_id` is an identifier, not a chronological ordering guarantee: corrected plays can appear out of numeric order. Missing order sequences fall back explicitly to original source order. Clock monotonicity within each half is audited. The snapshot has one clock correction, adding ten seconds at `2025_03_NYJ_TB` play 4808; observational gaps crossing such corrections are missing.

`possession_changed` describes intrinsic loss of possession, not turnover on downs. Kicking-team recoveries use explicit recovery flags/team fields or the last explicit recovery team in the source description. The next offensive team does not identify a physical recovery: an offense can recover its blocked kick and still lose possession on fourth down. Non-scoring blocked kicks whose recovery cannot be resolved are quarantined. Observed next possession is retained separately for diagnostics.

Successful official FG/XP/two-point results retain their scoring result when the record also contains a postplay or declined penalty. Penalty metadata remains attached. `first_down_penalty` is a conservative list of automatic defensive first-down penalty types, rather than nflverse's distance-dependent conversion flag; the latter is preserved as `observed_first_down_penalty`. Complex enforcement, multiple fouls, and postplay fouls still require a dedicated rules implementation.

Every prepared row retains its season, game/play key, source row and order sequence, gain source, and relevant scoring, recovery, kick, and penalty payload. Raw descriptions and the full source records remain available through those keys.

## Participation audit and available extensions

PBP `game_id` and `play_id` join participation `nflverse_game_id` and `play_id`. The preparation asserts unique keys in each source and uses a validated one-to-one join for its coverage audit. All prepared 2023–2025 records match participation in these snapshots.

| Season | Participation rows | Prepared matches | Charted coverage labels | Targeted receiver route labels |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 46,168 | 46,067 | 22,873 | 19,589 |
| 2024 | 45,919 | 45,773 | 22,356 | 19,068 |
| 2025 | 45,184 | 45,034 | 21,989 | 18,824 |

Coverage labels include Cover 0/1/2/3/4/6/9, two-man, combo, and blown coverage. Formation, personnel, box counts, and pass-rusher counts are also present. These are meaningful potential extensions; this benchmark does not claim defensive labels are absent. However, charted realized coverage is not necessarily the defensive call, a targeted receiver's route does not specify the offense's complete play, missing route labels depend on how the play developed, and observed pressure/pass-rusher outcomes are not pre-snap choices. In particular, air yards, pass length, and yards after catch are outcomes and must not be used as freely selectable action inputs. See the [PBP dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html) and [participation dictionary](https://nflreadr.nflverse.com/articles/dictionary_participation.html).

## Limits relevant to the MDP

The 2024 dynamic kickoff and 2025 touchback changes create a rules shift relative to 2018–2023 training. End-zone touchbacks generally moved from the receiving 25 to 30 in 2024 and 35 in 2025, with rule-specific exceptions. A stationary action/field-position model cannot learn a rule not present in training. Kickoff results must be reported separately and updated using the chosen rules and current-regime observations before deployment.

PBP's `end_clock_time` is a wall-clock timestamp, not a game-clock play-end measurement. The difference between consecutive record clocks contains live-play duration, offensive tempo, timeouts, and administrative effects. `observed_next_snap_seconds` is retained only as a policy-dependent diagnostic; it is not trained as a live-duration target. An MDP for timeout and clock decisions still needs independently measured play durations and an explicit rules/tempo model.

These observational data describe the mix of NFL policies that produced them. Excluding situational predictors does not make broad play calls randomized or eliminate unmeasured differences in personnel, play design, opponent response, or selection. Estimated transitions are therefore a reproducible empirical starting point, with a restricted action vocabulary; they are not identified causal effects of arbitrary coaching decisions.
