# Team-strength strategies: fixed comparison protocol

Written and committed before any 2024 play was scored. Issue #17 asks whether
pregame team-strength ratings built from betting lines, expected points or
rare-event rates beat PR #11's opponent-adjusted yards-per-play ratings, and
asks that they be judged on the transition outcome itself.

## Data and split

- nflverse play-by-play 2021–2024, regular season and postseason. No 2025
  file is read.
- 2021 is rating burn-in only. 2022–2023 plays train the outcome models.
  All 2024 plays are the retrospective holdout. 2024 has served as
  validation elsewhere in the project, so this is a feature holdout rather
  than a final test.
- Ratings are rolled forward through every season. Before each calendar date,
  every strategy is refit from plays on strictly earlier dates. Every play in
  a game uses the same pregame snapshot. Same-day games cannot inform each
  other. Completed 2024 dates update 2024 ratings, exactly as in PR #11.
- Cohort: PR #11's clean scrimmage cohort. That means runs and dropbacks
  (with sacks, scrambles and turnovers) and no penalty-flagged, deleted or
  nullified plays, kneels, spikes, tries, kickoffs or actual punts and field
  goals. A play is scored if it has known yards and both team labels, a
  market line, and an explainable event and gain-bin target. It also needs
  the explainable action label to agree with PR #11's broad action. Every
  strategy is scored on identical plays.

## Strategies

All features are pregame. Ratings use PR #11's 180-day half-life, and ridge
or rate shrinkage is worth 200 current-weight plays per team, role and
action.

| Name | Module | Per-play features |
| --- | --- | --- |
| `league` | — | none; field band only |
| `yards_ridge` (PR #11) | `opponent_adjusted_rolling` | offense and defense yards offsets |
| `epa_ridge` | `epa_ridge` | the same ridge on nflverse `epa` |
| `success_ridge` | `epa_ridge` | the same ridge on nflverse `success` |
| `market_implied` | `market_implied` | posteam implied points for and against: `(total_line ± spread_line) / 2` |
| `rare_event_rates` | `rare_event_rates` | offense and defense log-odds vs league of turnover and explosive play rates, plus sack rate for dropbacks |

Explosive means at least 10 yards on a run or 20 on a dropback. The rates
are marginal, not opponent-adjusted. A single game line cannot separate one
team's offense from its opponent's defense. The market features are therefore
the matchup's expected points scored and allowed by the offense.

A starting-QB adjustment is not included. The cached play-by-play has no
pregame starter declaration. The starter can only be read from in-game plays,
which breaks the strictly pregame rule when a QB is benched or hurt. A clean
version needs weekly depth-chart or injury data, which is a new source. The
market lines already price announced QB changes.

## Outcome model and metrics

Fit separately for runs and dropbacks, on 2022–2023 plays only, and frozen
before scoring 2024.

- **Joint target (primary).** The explainable `event|gain_bin` support without
  penalty events. P(event | band, x) is a multinomial logistic regression
  (scikit-learn, L2 with C = 1) on six field-band indicators plus the
  strategy's features standardized on the training rows. P(gain bin | event,
  band) is the training table per event and field band, pooled toward the
  event's table with 50 prior plays and pseudocount 0.5. It is then tilted by
  `exp((x·β_event) s_k)`, where `s_k` runs linearly from −1 to 1 over the 17
  gain bins. β is one ridge-penalized (λ = 1) coefficient per feature and
  event, fit by maximum likelihood. Field bands, in yards to the opponent end
  zone, are 1–5, 6–10, 11–20, 21–50, 51–80, 81–95 and 96–99. The final
  probability mixes 99% of this model with 1% of the action's smoothed joint
  table, so unseen classes stay finite. `league` is the same model with no
  strategy features.
- **Event NLL (secondary).** The same probabilities summed over gain bins.
- **Yards (secondary, PR #11's metric).** Official yards gained. The
  prediction is PR #11's rolling league mean plus an OLS map of the
  strategy's centered features onto the residual, fit on 2022–2023. PR #11's
  native forecast (league + offense − defense) is also reported.

These choices were set on a 2022 → 2023 development split before 2024 was
touched. That split showed that a single 150-class multinomial with free
per-class strength coefficients made every strategy worse in joint NLL
while improving event NLL. The factorized, tilt-based model replaced it.

## Inference and decision rule

- Paired per-play differences, aggregated by game. 95% percentile intervals
  come from 2,000 resamples of whole 2024 games (seed 20241201) with plays
  weighted equally and fitted models held fixed.
- A strategy **beats league** if the upper 95% limit of its pooled joint-NLL
  difference against `league` is below zero.
- A strategy **beats PR #11** if it beats league and the upper 95% limit of its
  pooled joint-NLL difference against `yards_ridge` is below zero.
- **Recommendation.** Take the lowest pooled joint NLL among strategies that
  beat PR #11. If none does, keep `yards_ridge` if it beats league.
  Otherwise recommend no team-strength feature for the kernel.
- Intervals are not adjusted for the five comparisons. Action splits, event
  NLL and yards results are descriptive and do not change the
  recommendation.

## Addendum: game-dominance rating (added after 2024 was scored)

`dominance_rating` (module `game_dominance`) was added on 2026-12-02, after
the results above were published. The 2024 holdout had already been scored,
so its result is descriptive only. It is excluded from the decision rule
(`PREREGISTERED` in the script), and the five pre-registered comparisons
and the recommendation are unchanged.

- **Per-game input.** Game dominance from [Arctic/dominance](https://forgejo.tail15dad5.ts.net/Arctic/dominance)
  at revision `0c6e4cb95d807e58ffbada9215786adae4efc69f`: 0.5
  plus the area of the lead the eventual winner never gave back, from an
  in-game home win-probability network, reported from the home side. Tied
  timestamps are spread independently within each game, including its final
  timestamp group.
- **Network.** Retrained with dominance's own trainer on 2016–2020 only, so
  no result from the 2021 season onward reaches it. The 2020 postseason
  ended on February 7, 2021, the latest training game date. Forecasts must
  be strictly later than that date.
- **Rating.** Before each calendar date, a weighted ridge fits
  `logit(dominance) ~ home_advantage + strength_home − strength_away` on
  games from strictly earlier dates, with the shared 180-day half-life, an
  unpenalized home term, and a penalty worth 4 current-weight games per team.
  These settings were chosen before any run and were not tuned.
- **Features.** The posteam's rating and its opponent's rating
  (`dominance_for`, `dominance_against`), scored by the same kernel.
- dominance's PyMC weekly strengths are not used. They are a full-season
  smoother, so a week's strength already reflects later games.
