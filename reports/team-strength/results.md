# Pregame offensive and defensive team strength

## Fixed protocol

The 2021–2023 nflverse seasons supply earlier-game history. The retrospective
holdout is all 2024 regular-season and postseason games, grouped by source
season. No 2025-season files enter the study. During the holdout, outcomes from
completed earlier dates update the ratings before the next date. Every play in
a game uses the same pregame snapshot. Games on the same calendar date cannot
inform each other because the source game date is not a verified end time.

Fit independent run and dropback ratings. Predict official offensive yards
gained with a rolling league mean per action as the primary control. With no
history, the fixed league seeds are 4.5 yards per run and 6.0 per dropback.
Weight earlier plays by a 180-day half-life to allow roster and coaching
changes to affect the rating. Estimate offensive yards added and defensive
yards prevented together by ridge regression around the rolling mean. Each
coefficient has a zero-offset prior with weight equal to 200 current-weight
plays. An unseen team or role starts at zero with zero support.

On the same plays, compare the league mean with offense only, defense only,
both adjusted offsets, and both unadjusted team offsets. The unadjusted
offsets use the same decay, shrinkage, and league mean but estimate each side
from marginal averages. The primary contrast is both adjusted versus league
on pooled mean squared error. Require the upper endpoint of a paired 95%
game-bootstrap interval for the difference to fall below zero to claim a
yardage improvement. Compare adjusted with unadjusted to assess whether the
opponent adjustment itself helps. Action splits and single-side ablations
are descriptive. Targets are official yards gained. They do not include
return displacement, so this study does not validate the transition kernel's
field-position or event probabilities.

## 2024 holdout

The probe scored 34,367 plays across 285 games from September 5, 2024 through
February 9, 2025, including the 2024 season's postseason. The latest eligible
game at the first forecast was February 11, 2024, in the 2023 season. All
34,367 plays had yards and both team labels. Every scored team role had
historical support. The initial three seasons supplied 104,866 history plays.

| Forecast | Overall RMSE (yards) | Run RMSE (yards) | Dropback RMSE (yards) | Overall MAE (yards) |
| --- | ---: | ---: | ---: | ---: |
| Rolling league | 8.5506 | 6.3382 | 9.7362 | 5.6789 |
| Adjusted offense only | 8.5386 | 6.3309 | 9.7218 | 5.6712 |
| Adjusted defense only | 8.5529 | 6.3371 | 9.7401 | 5.6779 |
| Both adjusted | 8.5403 | 6.3300 | 9.7248 | 5.6702 |
| Both unadjusted | 8.5407 | 6.3302 | 9.7253 | 5.6701 |

| Matched comparison | Overall Δ MSE (95% CI) | Run Δ MSE (95% CI) | Dropback Δ MSE (95% CI) |
| --- | ---: | ---: | ---: |
| Offense only vs league | −0.2053 [−0.2949, −0.1181] | −0.0925 [−0.1503, −0.0360] | −0.2796 [−0.4234, −0.1369] |
| Defense only vs league | +0.0398 [−0.0097, +0.0909] | −0.0142 [−0.0545, +0.0291] | +0.0753 [−0.0044, +0.1521] |
| Both adjusted vs league | −0.1756 [−0.2791, −0.0744] | −0.1038 [−0.1759, −0.0333] | −0.2229 [−0.3863, −0.0660] |
| Both unadjusted vs league | −0.1680 [−0.2728, −0.0677] | −0.1016 [−0.1757, −0.0288] | −0.2118 [−0.3739, −0.0544] |
| Both adjusted vs both unadjusted | −0.0076 [−0.0224, +0.0069] | −0.0022 [−0.0113, +0.0075] | −0.0111 [−0.0355, +0.0118] |

The paired differences are in squared yards per play, and negative favors the
first forecast. Intervals are percentile intervals from 2,000 resamples of
whole games (seed 42), with plays weighted equally and the forecasts kept fixed.
Each action appeared in all 285 games. The combined rating clears the fixed
threshold against the league control, and the offense-only point estimate has
the lowest pooled MSE. Defense alone has no clear gain. The comparison with
the unadjusted team baseline leaves the value of opponent adjustment uncertain.

| Holdout support | Run | Dropback |
| --- | ---: | ---: |
| Plays | 13,642 | 20,725 |
| Sacks | 0 | 1,382 |
| Scrambles | 0 | 1,079 |
| Interceptions | 0 | 391 |
| Lost fumbles | 100 | 141 |

The clean cohort uses source run and pass records, dropping structured penalty
flags and nullified or deleted records, kneels, spikes, tries, kickoffs, and
actual kicks and punts. Dropback includes sacks and scrambles. The cohort
retains turnovers and leaves unknown yardage missing. The broad action label
describes observed play type and provides no intended-call or defensive-call
label. The yards score covers observed play mixtures and can reflect field
position, game situation, roster, injuries, and scheme as well as team quality.
The study supports a small retrospective yardage signal. Whether the features
improve the existing field-conditioned kernel or event log loss remains open.

## Use and reproduction

`football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling.prepare_strength_plays` projects
nflverse records into the feature's history format. Use
`pregame_strengths(history, game_date)` once before the game and query
`snapshot.matchup(action, offense_team, defense_team)` for either broad action.
The component estimate is `league_yards + offense.strength - defense.strength`.
Positive defense strength means yards prevented. Both side ratings expose
recency-weighted play counts so neutral estimates with no support are visible.
Keep the same snapshot for every simulated state of the game.

```sh
uv run python scripts/mdp_optimized/report_team_strength.py --raw-dir data/raw
```

The benchmark JSON records the exact SHA-256 of each free public nflverse
play-by-play snapshot, its source URL, coverage, protocol, and all aggregate
scores. Actual download times for these local archives are unknown. The source
URLs are mutable. The nflverse and nflfastR play-by-play attribution and upstream
data-owner terms apply. Only aggregate evidence is included here.
[Benchmark JSON](benchmark.json) ·
[nflverse data terms](https://nflverse.nflverse.com/#data) ·
[nflverse play-by-play releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp)
