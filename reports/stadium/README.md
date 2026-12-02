# Stadium context for NFL scrimmage transitions

The stadium-augmented probe performed worse than the field-position and action control on the 2024 retrospective holdout. Its joint negative log loss was **2.515554** versus **2.513672** nats/play on 34,358 identical plays in 285 games. The difference was **+0.001882** nats/play, with a paired game-bootstrap 95% interval of **[+0.001048, +0.002785]**. These results favor retaining the field-position and action control. The enrichment is available for further research, with documented limits on the accuracy of the reported surface.

## What the features describe

| Field | Definition |
| --- | --- |
| `offense_side` | The offense's game designation, `home` or `away`, when schedule `location` is `Home`. `Neutral` overrides both when the offense is one of the scheduled clubs. Missing game, location, or unresolvable offense gives `unknown`. |
| `surface_type` | `grass` for `grass` and reinforced natural `dessograss`. `turf` for the source's `a_turf`, `astroplay`, `astroturf`, `fieldturf`, `matrixturf`, and `sportturf` codes. Blank or unrecognized codes give `unknown`. |
| `roof_status` | Schedule `outdoors`, `dome`, `open`, `closed` map to `outdoors`, `dome`, `retractable_open`, `retractable_closed`. Blank or unrecognized codes give `unknown`. Use the status reported for that game. |

Join the native schedule by `game_id` and resolve the side using raw PBP `posteam`. One venue ID can host both clubs and a venue can change surfaces across seasons. The join uses the reported game row directly, with no surface fill from neighboring games, venue name, or home team. Roof status comes from the schedule and is available to the retrospective probe. Using a roof decision for a future matchup requires knowing it at prediction time. Venue names, IDs, geodata and weather were excluded from both fits.

## Source checks

The pinned `nflverse/nfldata` schedule matched all 1,139 archived nflverse PBP games across 2021–2024. Each schedule and PBP game record agreed on season, teams, location, stadium ID and roof after trimming and ignoring case. Surface agreed where present, and was missing on both sides for 43 games (0, 6, 35 and 2 respectively). Venue display names differed for 241 games, including Paul Brown Stadium versus Paycor Stadium. The PBP metadata and schedule agree closely and may share upstream sources. Agreement establishes reproducibility of the labels, with limited evidence of physical accuracy. The table and identifiers are described in the [nflreadr schedules dictionary](https://nflreadr.nflverse.com/articles/dictionary_schedules.html).

- The 2021-season Rams–Bengals Super Bowl (`2021_22_LA_CIN`) was flagged neutral at the Rams' own SoFi Stadium. The displaced Browns–Bills game (`2022_11_CLE_BUF`) was neutral at Ford Field. The 2024-season Vikings–Rams playoff game (`2024_19_MIN_LA`) was neutral at State Farm Stadium. Both offenses get `neutral` in each case.
- The Jets–Giants game at MetLife (`2023_08_NYJ_NYG`) was designated `Home` with the Giants nominally home. The distinction can encode crowd or game administration and does not measure distance traveled or stadium familiarity.
- Five stadium IDs had both open and closed retractable-roof games during 2021–2023. The schedule labels all 45 retractable-roof games in the 2024 slice as closed. There are no reported open-roof games in this holdout, so it cannot validate that category or how consistently game-day roof status was recorded in 2024.
- The two 2024 surface blanks are at Arena Corinthians (`2024_01_GB_PHI`) and Allianz Arena (`2024_10_NYG_CAR`). The probe scores both games with `unknown` surface.
- The schedule and PBP both report `grass` at Nissan Stadium (`NAS00`) for all 15 games with surface populated in 2023–2024. The Titans documented a switch to synthetic turf starting in 2023. This study evaluates the source-reported fields as supplied. A reliable physical-surface feature would need a game-level audit across venues and seasons. [Tennessee Titans](https://www.tennesseetitans.com/news/why-the-titans-are-switching-to-turf-at-nissan-stadium-starting-in-2023)

## Fixed retrospective comparison

Fit on 104,821 scored plays in 854 games from the 2021–2023 regular seasons and playoffs. Evaluate the single fixed comparison on the full 2024 regular season and playoffs. The 2025 data were not used. The field/action control is a separate L2-regularized multinomial logistic regression for each observed action, with one-hot yardline-to-go bands ending at 10, 20, 40, 60, 80 and 100. The comparison adds one-hot terms for the three stadium fields, using the same regularization (`C=1`) and bands. The outcome is the existing explainable event and enforced-gain-bin label. Both fits mix 0.1% uniform mass over the fixed non-penalty action support to score unseen outcomes. This is a small diagnostic probability model with coarse action labels, without the field-legal support mask used in a full transition kernel. The primary comparison uses mean joint NLL and a paired bootstrap of 2,000 game resamples with seed 42. Positive changes favor the control. The probe requires the upper interval bound below zero for evidence to promote stadium context.

The physical cohort is archived run/pass scrimmage records, excluding flagged or nullified penalties, deleted plays, kneels, spikes, tries and actual kicks or punts. The explainable labeler classifies scrambles under the observed dropback family. These broad labels do not identify the intended play call. Observed sacks, scrambles, interceptions and lost fumbles stay in the physical cohort. Scoring requires a supported observed endpoint. In 2024 the physical cohort had 34,367 plays, with 34,358 scored. The physical/scored counts were 1,382/1,381 sacks, 1,079/1,079 scrambles and 631/622 turnovers. Groups can overlap. Unusable endpoints were left unscored in both fits. Season-level counts and source fingerprints are in [results.json](results.json).

| 2024 subset | Fit plays / games | Holdout plays / games | Control NLL | Stadium NLL | Difference and 95% game interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All** | **104,821 / 854** | **34,358 / 285** | **2.513672** | **2.515554** | **+0.001882 [+0.001048, +0.002785]** |
| Run | 40,976 / 854 | 13,642 / 285 | 2.482849 | 2.484607 | +0.001758 [+0.000509, +0.002980] |
| Dropback | 63,845 / 854 | 20,716 / 285 | 2.533970 | 2.535934 | +0.001963 [+0.000757, +0.003192] |
| Home offense | 51,773 / 837 | 16,882 / 278 | 2.514049 | 2.515249 | +0.001199 [+0.000073, +0.002347] |
| Away offense | 50,986 / 837 | 16,626 / 278 | 2.513833 | 2.515906 | +0.002073 [+0.000953, +0.003202] |
| Neutral | 2,062 / 17 | 850 / 7 | 2.503040 | 2.514742 | +0.011702 [−0.000390, +0.024445] |
| Reported grass | 53,608 / 438 | 18,158 / 151 | 2.512569 | 2.514313 | +0.001744 [+0.000820, +0.002750] |
| Reported turf | 46,172 / 375 | 15,943 / 132 | 2.514875 | 2.516852 | +0.001978 [+0.000524, +0.003452] |
| Unknown surface | 5,041 / 41 | 257 / 2 | 2.516999 | 2.522700 | +0.005701 [+0.000144, +0.011215] |
| Outdoors | 69,301 / 567 | 22,466 / 187 | 2.510966 | 2.512553 | +0.001587 [+0.000836, +0.002365] |
| Dome | 19,523 / 158 | 6,411 / 53 | 2.513988 | 2.515977 | +0.001988 [−0.000414, +0.004609] |
| Retractable closed | 11,985 / 97 | 5,481 / 45 | 2.524395 | 2.527361 | +0.002966 [−0.000262, +0.006474] |
| Retractable open | 4,012 / 32 | 0 / 0 | — | — | — |

The subgroup rows describe the same joint model and overlap. These intervals are descriptive and unadjusted. The two unknown-surface games and seven neutral games offer limited coverage even with hundreds of plays. Team strength, opponents, travel, season changes and venue usage can all affect the comparison. The study measures incremental prediction with this simple control and cannot estimate causal effects of switching surface or roof, or identify effects within a finer action family.

## Reproduce

The free inputs are Lee Sharpe and nflverse's pinned [schedules CSV](https://raw.githubusercontent.com/nflverse/nfldata/81c60000ecd20918433c453517e32a9bbb7e3237/data/games.csv) and the nflverse [play-by-play release](https://github.com/nflverse/nflverse-data/releases/tag/pbp), using the archived `play_by_play_{2021,2022,2023,2024}.parquet` files. See the SHA-256 fingerprints in [results.json](results.json) to identify the exact snapshots. The nflverse-data repository declares [CC BY 4.0](https://github.com/nflverse/nflverse-data/blob/master/LICENSE.md). The pinned `nfldata` schedule repository did not declare an explicit license in the repository metadata at review time. nflverse directs users to the underlying data owners' terms. This report publishes aggregate results and code. [nflverse data terms](https://nflverse.nflverse.com/)

```sh
curl -fL https://raw.githubusercontent.com/nflverse/nfldata/81c60000ecd20918433c453517e32a9bbb7e3237/data/games.csv -o /tmp/nflverse-stadium-games.csv
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  -m football_transition.mdp_optimized.stadium.nflverse_schedule_probe \
  --raw-dir /path/to/nflverse/parquets --schedule /tmp/nflverse-stadium-games.csv
```
