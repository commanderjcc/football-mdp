# Scrimmage transition feature freeze

Use the two allocated calls and offense-relative field position for the base kernel. Use the
state fields for the rules adapter and controller. In particular, down, distance,
quarter, clock, score, timeouts, team IDs and the `label_ctx_*` fields are outside
the kernel design matrix. `BASE_KERNEL_FEATURES` in `core.dataset` is the base allowlist.
A banded field-position model can use `field_band` in place of continuous
`yardline_100`.

The [dataset summary](../reports/dataset/summary.md#candidate-feature-missingness)
reports per-column null rates by season on the exact parquet cohort. Coverage below
refers to the 2021–2025 build with the optional caches. The common ablation should
score the same endpoint targets and held-out plays using game-clustered comparisons.
Previous studies used different controls and scores. [#21](https://github.com/commanderjcc/test-football-model/issues/21)

| Feature or block | Source module | Seasons and missingness | Leakage status | Freeze decision |
| --- | --- | --- | --- | --- |
| Offense-relative yardline and field band | `field_position.chronological_endpoints`, `core.dataset` | 2021–2025, missing only for invalid starting spots | Known at snap and allowed by kernel scope | **Base kernel.** Field bands improved joint NLL against an action-only control. Lost-fumble NLL worsened by 0.218 nats per snap, so check event probability and recovery spot separately and compare pooling. [Report](../reports/field-position/results.md), [#40](https://github.com/commanderjcc/test-football-model/issues/40) |
| Yards ridge `yards_offense`, `yards_defense` | `team_strength.opponent_adjusted_rolling` | 2021–2025, shrinkage seed at cold starts | Strictly earlier game dates, with separate ratings for run and dropback | **Candidate for ablation.** Best-supported default if using a strength block. The strategy study found a small joint-NLL gain over league ratings. [Report](../reports/team-strength-strategies/results.md) |
| Pregame dominance ratings and home edge | `team_strength.game_dominance` | 2021–2025, shrinkage seed at cold starts | Strictly earlier game dates, using the fixed network trained through 2020 | **Candidate for ablation.** Weak joint-NLL evidence and worse than yards ridge, despite reduced yards error. [Report](../reports/team-strength-strategies/results.md#game-dominance-rating), [#59](https://github.com/commanderjcc/test-football-model/issues/59) |
| EPA and success ridge | `team_strength.epa_ridge` | 2021–2025, shrinkage seed at cold starts | Strictly earlier game dates. Current play EPA and success are absent from the feature block. | **Exclude.** Substituting either target did not improve materially on yards ridge. [Report](../reports/team-strength-strategies/results.md) |
| Market implied points for and against | `team_strength.market_implied` | 2021–2025, null when the spread or total is missing | Pregame market snapshot, with game-level team strength and expectations mixed | **Candidate for ablation.** Compare a limited dropback interaction. Pooled evidence is weaker than yards ridge. [Report](../reports/team-strength-strategies/results.md) |
| Sack, turnover and explosive-play strength | `team_strength.rare_event_rates` | 2021–2025, sack rates are structurally null on runs | Strictly earlier game dates, shrunk toward the date-specific league rate | **Candidate for ablation.** Overall joint score did not establish a gain over yards ridge. Test whether the event-specific rates help tail calibration. [Report](../reports/team-strength-strategies/results.md) |
| Possession side, surface type and roof status | `stadium.nflverse_schedule` | 2021–2025 where in the schedule cache, null for missing or unrecognized categories | Game-specific venue information. Schedule can carry retrospective corrections. | **Candidate for ablation.** The full stadium block worsened holdout joint NLL by 0.00188 nats per snap. Surface reporting can misclassify hybrid fields. [Report](../reports/stadium/README.md) |
| Weather exposure, temperature, wind speed and compass components, rain and snow | `weather.nflverse_game_weather`, `weather.nflverse_game_weather_study` | 2021–2025, outdoor reports and compass direction have partial coverage, sheltered values are null | Retrospective game reports. Confirm publish time for any prospective use. | **Exclude.** Neither game-weather comparison cleared the study's held-out integration rule. [Report](../reports/weather/results.md) |
| Solar direction and height, field-relative glare | `weather.nflverse_game_weather_study`, `weather.field_relative_wind_study` | 2021–2025 where venue coordinates, a dated snap stamp and an exposed field are known. Glare also requires field orientation. | Deterministic geometry at snap time. A forecast needs a planned wall-clock time. | **Exclude.** No validated gain for the weather blocks that used the solar proxies. [Report](../reports/weather/results.md) |
| Snap temperature and wind, along and cross wind, headwind, rain, snow and 15-minute precipitation | `weather.asos_minute_weather`, `weather.field_relative_wind_study` | Cache primarily covers 2021–2024. Null when station, exposure, sampled time or required bearing is missing. | Retrospective nearest observations can look past the snap. Airport values lack in-stadium validation. | **Exclude.** Snap weather worsened held-out joint NLL. [Report](../reports/weather/results.md), [#46](https://github.com/commanderjcc/test-football-model/issues/46) |
| Wind and precipitation feed resolution | `weather.asos_minute_weather` | Cache primarily covers 2021–2024. Null or unknown without a matched feed. | Coverage metadata depends on the retrospective match and archive availability. | **Exclude.** Use for weather coverage diagnostics. |
| Reduced offense call and depth | `offensive_actions`, `playcall_imputation.nflverse_ftn_boosted_trees` | 2021–2025. Source composition and timing coverage are in the summary. | Label may use realized throw depth or time to the QB event. Context and evidence stay out of the kernel inputs. | **Base kernel action.** Fit call-specific sack and scramble rates on **2022–2025 only**, maintaining the chronological split. The timing cutoff itself separates outcomes by call. Test sensitivity to timing misclassification before using rate gaps for strategy. [Definition](pass-depth.md), [#67](https://github.com/commanderjcc/test-football-model/issues/67) |
| Reduced defense call | `defensive_actions`, `playcall_imputation.nflverse_ftn_boosted_trees` | 2021–2025, sparse Prevent and BDB concentrated in 2022 | Prevent uses situational context at label time. NGS and FTN charting are retrospective. | **Base kernel action.** Assess cell support and pool sparse Prevent matchups. Check charted and imputed subsets separately because provider coverage shifts by season. [Prevent definition](prevent-definition.md), [Imputation report](../reports/playcall-imputation/results.md) |
| Snap state, prior label context and evidence | `core.dataset`, label modules | 2021–2025, charting and timing context vary by source | State is pre-snap. Other label context can use retrospective design and alignment measurements. | **Exclude.** Use in rules, source auditing and label rebuilding. |
| Live/play clock labels and timeout before snap | `core.live_time` | Durations in 2022–2025. Restart can sometimes be determined in 2021. | Live duration and restart are outcomes. Timeout is controller context. | **Exclude as inputs.** Fit the play-clock targets separately from between-snap runoff. [Timing report](../reports/live-play-timing/results.md) |

## Build decisions and data coverage

- Split: 2021–2023 train, 2024 validation, 2025 test. Rows are sorted by date and game.
- The parquet keeps every clean snap, including those with unknown endpoints or live time.
  Filter on `next_state_status` (`complete` is the rules-ready subset) and `live_label_status`.
  2021 has no live-time labels, so every 2021 row is `missing_live_time`. Fit sack and
  scramble rates by call, and anything needing `live_seconds`, on **2022–2025 only**.
- 2021 and 2025 have no FTN charting (FTN covers 2022–2024). Their screens are imputed
  (`imputed_screen+...` sources), so screen-vs-pass rates there are model-based.
  Defense labels are imputed outside 2022, where the BDB chart and tracking exist. FTN-charted
  2023–2024 snaps use the coverage-blind imputer tier because NGS coverage changed provider.
  Other snaps use the NGS-only tier, and 2022 charted snaps use the FTN tier. The tracking
  extra-rusher decision is blank on runs, so run snaps no longer inherit blitz labels.
  Prevent mass is 0.5–0.9% of snaps in every season (184 to 315 weighted snaps), so pool it
  in kernel fits. It uses the 120 s situational window.
- Known dropback RPOs (1,984 snaps, 1,053 in 2022) have all offense mass on `run`. They are
  source `known_rpo` unless a designed run. Sacks and scrambles flagged as screens keep
  `screen` mass. Charted RPO and screen nonthrows have no depth prior or timing label.
- Source composition (see the summary for per-season counts): the offense `ftn_screen` source
  covers 1,496 / 1,891 / 1,596 snaps in 2022 / 2023 / 2024, `known_rpo` covers 1,053 / 562 / 369,
  and no `imputed_depth` rows remain, since RPOs no longer need depth imputation.
- Next-state agreement: on 101,855 adjacent complete snaps (no intervening play in the raw
  feed, same next possession), down, distance, yard line and score agree with the following
  snap on 99.5% of rows. Quarter differs by one on 1.6%, at clock-roll boundaries.
- Snap-level ASOS weather columns are 100% null for 2025 because the local cache ends in 2024.
  Sack-rate columns are null on runs by construction (about 39% of rows).
- Surface type is null for 12.3% of 2023 rows in the local schedule snapshot.
- The pinned `nflverse_players.parquet` hash did not match the available local snapshot, so
  the build used `--player-crosswalk` with the defense-audit copy. It only maps player IDs.
