# Shared core for the MDP transition model

`football_transition.core` holds the pieces of PR #9 that the MDP model, its feature
studies (`mdp_optimized`) and the special-teams models (`kicking`) rely on. It does not
depend on the explainable or predictive model families, which stay unmerged on PR #9.

| Module | From PR #9 | Used by |
|---|---|---|
| `rules` | `explainable/mdp.py` (verbatim) | MDP rules: play outcome → next `GameState` |
| `plays` | `explainable/data.py` labels and `prepare_frame` (no dataset CLI) | field position, stadium, team-strength strategies |
| `presnap` | `explainable/presnap.py` personnel parsing (no dataset CLI) | defensive actions, tracking rushers, play-call imputation |
| `chronology` | `predictive/chronology.py` (verbatim) | field position, punts, kickoffs |
| `clock_evidence` | `predictive/timing_v4_data.evidence` | punts |
| `live_time` | new | MDP clock: live-play seconds, clock running at dead ball, `timeout_before` |
| `evaluation` | `explainable/evaluation.py` split and paired bootstrap | stadium, weather, kicking |
| `field_goal` | `explainable/field_goal.MonotoneFieldGoal` | kicking |

[Staged scrimmage penalties](../src/football_transition/penalty/README.md) use
`rules` for game-state updates and `evaluation` for the paired game bootstrap.

Experiment tracking (`digest`, `write_json`, `Run`) is `football_transition.tracking`, already on `main`.

## Clock contract

The MDP transition model predicts only game-clock time from snap to dead ball, plus
whether the clock is still running when the ball is dead. Time between the dead ball and
the next snap is a separate model, `transition.clock`
([report](../reports/between-play-clock/results.md)). `clock_evidence` labels snap-to-dead time only where
play-by-play identifies it: plays whose outcome stops the clock. On running-clock plays
the next-record clock difference includes between-play runoff, so those rows stay
unlabeled.

`live_time` labels every clean scrimmage snap from 2022 on with
`end_clock_time - time_of_day`, the NGS snap and end-of-play marks, which exclude
between-play runoff. It also gives the Rule 4 clock state at the dead ball
(`snap`, `ready` or `running`) and whether a charged timeout preceded the snap.
The validation and the plays it excludes are in
[`reports/live-play-timing/results.md`](../reports/live-play-timing/results.md).

## Rebuild the scrimmage dataset

The CLI produces a local, Git-ignored parquet, an Arrow schema, and an aggregate
[summary](../reports/dataset/summary.md). Run from the repository root with the local
snapshots in these example directories.

```sh
uv run --locked python scripts/mdp_optimized/build_core_dataset.py \
  --pbp-root data/raw \
  --ftn-root data/ftn \
  --bdb-root data/bdb2025 \
  --schedules data/weather/nflverse_games.csv \
  --weather-cache data/weather
```

- PBP and participation use `play_by_play_<year>.parquet` and
  `pbp_participation_<year>.parquet` for 2021–2025. FTN uses
  `ftn_charting_<year>.parquet` for 2022–2024.
- Stage the BDB inputs in one directory. The pinned inputs in the
  [offense audit manifest](../reports/offensive-actions/inputs.json) include
  `games.csv`, `plays.csv`, `player_play.csv`, `players.csv`, the nine
  tracking parquets, and `nflverse_players.parquet`. The existing offense
  exporter also expects `play_by_play_2022.parquet` and
  `ftn_charting_2022.parquet` under that directory. Symlinks to the PBP and
  FTN snapshots work. Supply `--player-crosswalk` for an alternate local
  nflverse players snapshot.
- The stadium/ASOS cache inputs are optional. The weather cache contains
  `gamebook_goals.csv` and the `iem/` station cache from the weather study.
  The CLI reads only cached data. It still builds game weather from PBP
  when the optional snapshot weather cache is absent.
- Default output is `data/dataset/scrimmage.parquet`. By default the CLI
  updates the committed reports in `reports/dataset/`. Use `--report-dir`
  to compare a repeat run with the committed reports.

### Cohort and columns

Each row is a run or dropback from the regular season or playoffs, including
overtime, with a unique `(game_id, play_id)`. Deleted, aborted, nullified,
penalty-flagged, kneel, spike, try and special-teams rows are excluded.
The builder uses complete game records for adjacency and timeouts, orders
games by date and game ID, and uses `core.chronology.order_plays` within
each game. The split is 2021–2023 train, 2024 validation and 2025 test,
consistent with `core.evaluation.chronological_split`.

The [Arrow schema](../reports/dataset/schema.json) records every parquet
column and type. `possession` and `defense_team` are team codes.
`yardline_100` is yards remaining to the offense's target goal line. Time is
in seconds and score differential is offense minus defense. Run and
dropback are observed families in `action`. `event` is the rules-engine
token and `outcome` separates normal runs, completions and scrambles for
fitting. A score, turnover or safety can take precedence over a play
mechanism. The `is_*` flags still identify sacks, scrambles, interceptions
and lost fumbles on those rows. `turnover` includes interceptions, lost
fumbles and nflverse's failed fourth downs. `possession_switched` reports
the team switch in the rules state, which also occurs for a defensive TD.

`yards_gained` is the nflverse box-score value. `gain` is net displacement
in the original offense's coordinates, including officially observed
return or touchback spots. `gain_bin` and `target` come from the physical
endpoint adapter. Filter to `endpoint_status == "known"` for joint
endpoint fitting. Unknown endpoints stay in the cohort so that event
coverage is visible and event-only fits can use known events.

The `next_*` fields describe the rules-engine dead-ball state. Next clocks
are null without live duration. Other next-state fields can still be
known, although near expiry the next phase is left null when duration
is missing. Overtime, untimed downs and unresolved events or endpoints
have explicit `next_state_status` values and null derived state. The
builder caps elapsed time at the quarter clock and carries pre-snap
timeout balances forward in the new acting team's order. Period advance,
timeout charges after the play, and time until the next snap belong to
the controller. `clock_restart` describes the Rule 4 label at the dead
ball, with `timeout_before` computed from the full game sequence.

### Call allocations

Each offense and defense vector sums to one. Offense precedence is
observed designed run, timing-labeled sack or scramble (with prior when
untimed), and then throw allocation. FTN charting decides known screens
on throws and the boosted-tree imputer supplies the missing screen mass.
The remaining throw mass uses the #64 15-yard short/deep posterior,
with the chart-trained depth imputer for known dropback RPOs and rows
outside the latent export. The #64 fits use training-season throws only.
Snap evidence on individual later-season plays is used for label assignment
under the same rules. `offense_label_source` records the branch.

The #65 tracking/portable detector supplies Prevent mass. An abstention
has zero assigned Prevent mass and remains visible in the nullable
`label_ctx_prevent_call`. For other defense calls the BDB chart and
tracking label takes precedence, followed by the three-class imputer.
Both imputation tiers use the design field set and BDB 2022 weeks 1–6.
They are applied per snap based on available FTN input.
`defense_label_source` identifies the branch. See the
[feature freeze](features.md) for fit eligibility and caveats.

`expand_weighted(df)` copies each snap into the 16 offense × defense
pairs and adds `offense_call`, `defense_call` and `weight = p_off × p_def`.
Select the targets, kernel covariates and eight weight columns before
expanding to reduce memory use. Drop zero-weight rows if the fitter
requires positive weights. Preserve original game IDs for clustered
uncertainty and use the weights for both numerator and denominator in
action-conditional rates. The intervals from a fixed weighted table
are conditional on the chosen allocations, as described in the
[pass-depth uncertainty notes](pass-depth.md#kernel-interface).
