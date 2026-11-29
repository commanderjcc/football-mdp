# Data and feature guide

The [field inventory](data-fields.md) documents every column in the cached play-by-play, participation, and historical processed files. It lists observed categorical levels, missingness, physical types, numeric ranges, and when each field can be used in a dropback forecast.

## Sources and cohorts

| Dataset | Local cache | Coverage and use |
| --- | --- | --- |
| nflverse play-by-play | `data/raw/play_by_play_<season>.parquet` | 2021–2025 plus partial 2026. The 2026 cache contains week 11 rows, but the experiment uses completed weeks 1–10. Supplies context, target and cohort labels. |
| nflverse participation | `data/raw/pbp_participation_<season>.parquet` | 2021–2025. Join `nflverse_game_id, play_id` to `game_id, play_id`. The benchmark validates a one-to-one join and keeps rows without a participation match for the coverage-free evaluation. |
| Historical processed | `data/processed/{train,test,full}.parquet` | Train is 2021–22, test is 2023, and full combines the two. Includes runs and passes with supported coverage tags. The existing files predate the current rolling-quality calculation. |
| Coverage-free dropback experiment | Play-by-play records | Uses only play-by-play. Fits on 2023 and selects on 2024. Includes sacks and scrambles where nflverse marks a dropback. |

The current dropback cohort uses regular season (`REG`), `qb_dropback = 1`, and `play_type` in `pass, run`. It requires down 1–4, nonnegative yards to go, shotgun 0 or 1, field position 1–99, and observed integer yards within both goal lines. The cohort describes outcomes conditional on a dropback. If the play call is unknown at prediction time, a separate model would need to estimate the chance of a dropback. In the older cache, 2021–22 coverage tags omitted sacks while 2023 tags included them. Compare scores within a cohort and split.

## Feature timing

| Use | Fields and caveats |
| --- | --- |
| Current model inputs | `down` (1, 2, 3, 4), `ydstogo`, `yardline_100` (yards to opponent goal), `shotgun` (0, 1), `net_quality_z`. The contextual hurdle also uses `qtr` (1, 2, 3, 4, 5 in the cache), `half_seconds_remaining`, `score_differential`, and timeouts remaining for both teams. |
| Other pre-snap candidates | Team and opponent, pre-play score and clock, goal-to-go, roof, surface, and weather measurements where reliable. The field inventory records raw levels, including distinct surface values `"grass"` and `"grass "`. Defensive timeouts include a raw `-1`; audit its meaning before treating it as a count. |
| At-snap candidates | `no_huddle`, logged formation, on-field personnel, and defenders in the box. Confirm equivalent data availability at forecast time. Missing charting can vary by season and play type. |
| Retrospective inputs or outcomes | Logged coverage and man/zone, realized pass length and location, route, air yards, pressure, sack, player credited with the play, and same-play EPA. These can segment evaluation or support descriptive models. Any real-time classifier supplying coverage, intended play type, or personnel needs its own evaluation. |
| Keys and timestamps | `game_id` and `play_id` identify rows in the benchmark. Use games for paired bootstrap resampling and seasons for the chronological split. Resolve player identities against a roster known before the snap if testing a player effect. |
| Target | `yards_gained` is signed. The forecast is a PMF over integer yards. Each row's support is bounded by `yardline_100 - 100` and `yardline_100`. Reaching the opposing goal line is the benchmark's touchdown yardage proxy. |

### Derived variables

| Variable | Meaning and domain |
| --- | --- |
| `prior_off_epa` | Offense EPA per play calculated from earlier games in the same season, with a 150-play prior centered at zero. |
| `prior_def_epa` | Opponent defensive EPA allowed per play, computed from earlier games with the same prior. A higher value means the opponent allowed more EPA. |
| `net_quality` | Sum of the two ratings in the current implementation. Current-game EPA is excluded. |
| `net_quality_z` | Standardized `net_quality` using mean and sample standard deviation from training only. Historical processed caches and current experiment records use different training windows. |
| `coverage` | `Cover-0`, `Cover-1`, `Cover-2`, `Cover-3`, `Cover-4`, `Cover-6`, `2-Man`. Other raw values, including `BLOWN`, `COMBO`, `COVER_9` and `PREVENT`, do not map to these seven levels. |
| `play_category` | `Run`, `Pass-Deep`, `Pass-Short`. The historical generator maps a missing pass-length tag to `Pass-Short` for rows labeled `pass`. This derived field uses realized play information. |

[Play-by-play releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp) · [Participation releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation)
