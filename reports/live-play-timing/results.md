# Live-play timing labels

Run `20261203T045440-773f089fa1` (`experiments/`, Git-ignored), with a source snapshot of the
working tree based on `18090d7`, dataset `376fe819436b…`. Reproduce with
`uv run python reports/live-play-timing/validate.py`. Code:
`football_transition.core.live_time`. All tables are in the appendix. BDB-derived cells with
fewer than 10 plays are suppressed.

## Recommendation

**Yes: train the MDP clock model on the timestamp label, for 2022–2025 clean scrimmage snaps.**
That covers runs, passes (complete, incomplete, intercepted), sacks, scrambles, kneels, spikes,
punts and field goals with status `ok`. This is 137,895 snaps. Coverage is 90–94% for runs,
non-scoring passes and sacks. It is only 63–69% for touchdowns, interceptions and lost fumbles,
and 54–61% for punts and field goals. Those groups are also the least validated: BDB has no punts
or field goals, and they show the largest gap to the game clock.

- **Running-clock plays: use the timestamp label.** It is the only per-play measure of live time
  on these plays. The next-row game-clock difference is the wrong label here: it overshoots tracking
  by a median of 32–34 s of between-play runoff.
- **Calibration to game-clock seconds.** The game clock runs a median of about 0.25 s longer than
  the timestamp on clock-stopping plays, and 0.3 s longer than tracking. Because tracking shares
  the NGS marks, this measures scoreboard against NGS time. It cannot tell clock-operator lag apart
  from an NGS end mark that comes before the legal clock stop. Whole-second quantization only adds
  spread. To reproduce scoreboard seconds, apply an empirical calibration of about +0.25 s. It is
  estimated on clock-stopping plays, or per venue (+0.06 to +0.53 s), and is not a measured operator
  lag. For the strategic agent the raw label is the better quantity.
- **Fall back** to the game-clock difference (`clock_evidence`) on clock-stopping plays where the
  timestamp is missing. Missing timestamps are mainly 2021, 2022 (some venues), punts and field goals.
- **Exclude or model separately:**
  - **Tries.** No game clock runs on a try; `game_clock_seconds` is 0.
  - **Kickoffs.** The game clock starts on the touch, not the kick. The timestamp is the full
    kick-to-dead time, longer than the game-clock difference by a median of 3.3 s on returns and 4.2 s on
    touchbacks.
  - **Penalties and replay reviews.** Their timestamps match tracking as well as clean plays do.
    Their medians match tracking like clean plays (0.00 s), with slightly wider tails: 95–96%
    within 0.5 s, against 97%. They are excluded because clock administration (enforcement stops,
    10-second runoffs) needs the penalty branch, not because the live time is wrong.
  - **Deleted or aborted plays, missing timestamps, and nonpositive or >30 s durations.** There are 21 of the last two.
- **Caveat for turnovers, kicks and touchdown runs.** The timestamp is shorter than the game clock
  by a median of 0.89 s on lost fumbles. It is shorter by 0.44–0.45 s on interceptions, punts and
  run touchdowns, and by 0.38 s on 20+ yard returns. Incompletions sit at 0.19 s. The likely
  explanation is that on these plays the officials stop the clock later than the NGS end mark.
  Tracking cannot confirm it, because tracking shares the NGS marks. The gap is small next to the
  8–9 s these plays last, but it is a bias, not noise.

## Label definition

`live_seconds = end_clock_time − time_of_day` (UTC, nflverse play-by-play). It is set only where
`live_label_status == 'ok'`. Rows are ordered by `order_sequence` (`chronology.order_plays`).
`game_clock_seconds` is `min(live_seconds, quarter clock at the snap)` on `ok` rows and 0 on tries.

The status is the first matching reason:

1. `not_a_snap`
2. `try`
3. `kickoff`
4. `deleted_or_aborted`
5. `penalty`: penalty flag or PENALTY/offsetting text
6. `replay_review`: challenge or review
7. `missing_timestamp`
8. `nonpositive_duration`
9. `implausible_duration`: over 30 s
10. `ok`

`clock_restart` gives the dead-ball state in `rules.ClockRestart` terms. `clock_running_at_dead`
is true for `running`, false for `ready` and `snap`, and missing when the restart state is unknown.
The clock stops at the dead ball on `ready` plays and restarts on the ready-for-play signal.
In 2024 there are 2,756 `ready` plays with status `ok`. The rules apply in this order.

| Order | Condition | `clock_restart` |
|---|---|---|
| 1 | Not a snap | none |
| 2 | Try | `snap` |
| 3 | Penalty | none (unknown) |
| 4 | Kickoff | `snap` |
| 5 | Score (TD, safety, made FG) | `snap` |
| 6 | Change of possession (interception, lost fumble, failed 4th down, punt, missed or blocked FG) | `snap` |
| 7 | Incomplete pass or spike | `snap` |
| 8 | Duration unknown near a clock boundary | none (unknown) |
| 9 | Dead ball at 0:00 | `snap` (period expired) |
| 10 | Crosses 2:00 in Q2, Q4 or OT | `snap` (two-minute warning) |
| 11 | Fumble out of bounds | `ready`, even inside the windows (Rule 4-3) |
| 12 | Runner out of bounds inside the last 2:00 of Q2 or the last 5:00 of Q4/OT | `snap` |
| 13 | Runner out of bounds otherwise | `ready` (restarts on the ready-for-play signal) |
| 14 | Otherwise | `running` |

The dead-ball clock is the snap clock minus the timestamp duration. The snap clock has
whole-second resolution, so a play ending within about 1 s of a boundary can fall on either side.

`timeout_before` assigns a charged team timeout to the next snap in the same quarter. A pre-snap
foul such as a false start leaves the timeout pending. A snap nullified by a live-ball foul such
as pass interference consumes it, even on a `no_play` row. The flag comes from two kinds of record.

- Standalone `Timeout #n by X at m:ss` rows (`play_type` `no_play`, or a timeout flag with no play type).
- A timeout charged after a snap or a no-play penalty for an unsuccessful challenge (`timeout_after_play`).

`timeout_before_team` lists the teams that called them. nflverse has no two-minute-warning rows.

## What the data says

**What the timestamps are.** Both stamps sit on a 1/30 s grid; every millisecond value ends in 0, 3 or 7.
`time_of_day` follows the BDB tracking `ball_snap` frame by a median of +0.05 s (5th–95th
percentile 0.00–0.10 s), and is within 0.5 s for 99.3–99.8% of plays. `end_clock_time` matches the last play-ending tracking event within
0.5 s for about 97%. The stamps are NGS event marks, so **tracking is not independent ground truth
for this label**. It confirms that the label is NGS snap-to-end-event time, with errors of about
±0.08 s for 90% of plays. It cannot say whether that end mark is when the officials kill the clock.
The two independent checks are the game clock and the timeouts.

**Clock-stopping plays against the game clock (2022–2025, about 38k plays).**

| Play type | Median timestamp − game clock | Within 1 s |
|---|---|---|
| Incomplete passes | −0.19 s | 86% |
| All clock-stopping plays | about −0.25 s | 81–83% |

- MAE is 0.6–0.7 s. Some of that is unavoidable: the game-clock difference is two whole-second
  readings, and on incompletions the median difference swings from +0.20 to −0.61 s with the
  timestamp's fractional part.
- The game clock runs 0.30 s longer than tracking. The gap is scoreboard against NGS. Operator lag
  is one explanation; an NGS end mark that precedes the legal stop is another, and this data cannot
  separate them.
- Stable across seasons (−0.25 to −0.27), quarters and referees (−0.20 to −0.34).
- By home team the median runs from −0.06 (MIN) to −0.53 s (JAX). In BDB, every venue's
  timestamp-minus-tracking median is 0.00 ± 0.01 (2022 weeks 1–9 only). So the venue spread is a
  scoreboard-versus-NGS difference; this data does not say which side causes it. 169 of 1,118 games
  have a per-game median beyond ±0.5 s; 2 are beyond ±1 s.

**Running-clock plays (the plays the game clock cannot label).**

- **BDB.** Timestamp minus tracking has a median of 0.00 s and is within 0.5 s for 95–97% of
  plays, whether the play is a running-clock run (5.3k), a completion (3.7k), a sack (0.5k) or a
  clock-stopping play. Laterals do not change this. Plays with a fumble have a wider tail: 92%
  within 0.5 s, 5th percentile −0.76 s.
- **Obvious timeouts (all seasons, 3.3k plays).** A trailing or tied team calls the next record's
  timeout after an inbounds run, completion or sack, late in a half. The game clock to the timeout
  exceeds the timestamp by a median of 1.0 s when the defense calls it and 1.5 s when the offense
  does. That fits a reaction of about 1 s. The median stays between 1.04 and 1.38 s across
  live-time bins from under 3 s to over 8 s, so there is no scale error on long plays. The 5th
  percentile is −0.6 s for defense and −0.3 s for offense, within clock quantization. This 1 s
  is larger than the 0.25 s clock-stop lag because it includes the time to signal a timeout after
  the dead ball, not only the operator's reaction. Spread is wide: only 35–47% fall within 1 s. The right tail (offense 95th percentile
  40 s) is huddle timeouts, not immediate ones. Because a constant timestamp bias would look like
  reaction time, this check tests shape, not offset.

**Between-snap runoff.** Among 113,459 plays with a usable live-time label and an immediate
next scrimmage snap in the same quarter, more than 3 s elapsed between plays for 99.8% of
`running` plays and 99.7% of `ready` plays. For `snap` plays the share was 1.0%. This check
measures elapsed game-clock time before the next snap. Both `running` and `ready` can produce
runoff in that interval.

- By quarter, in-bounds plays with a running clock have a median of 34–35 s of runoff. Runner
  out-of-bounds plays that restart on ready have a median of 29–31 s.
- The runner out-of-bounds data show the switch at 2:00 in Q2 and 5:00 in Q4. The overtime
  2:00–5:00 bin has 12 plays and a median of 0.31 s of runoff.
- In BDB, the pbp out-of-bounds flag disagrees with the last tracking event on 1.3% of plays
  (185 of 13.9k). Those plays would flip between `running` and `ready`/`snap`.

**Coverage and missingness.**

- 2021 has no `end_clock_time`.
- Missing timestamps on runs and passes:

  | Season | Missing |
  |---|---|
  | 2022 | 10% |
  | 2023–2025 | 3–4% |

  They cluster by venue (2022: NE 64%, PHI 29%) and by kicks: punts and field goals are about 37%
  missing in 2022–2025.
- Missing is informative and not small for some plays. About a quarter of touchdowns and
  interceptions, and over a third of punts and field goals, lack timestamps. In 2023–2025,
  clock-stopping plays without timestamps differ in game-clock duration from those with them:
  - Interceptions and TD passes run longer: medians of 9 vs 8 s and 6 vs 5 s.
  - Punts run shorter: 8 vs 9 s.

  So the `ok` subset of these plays is not a random sample. Use the game-clock fallback for them,
  or weight them.
- Whole-second (manual) start stamps are 8–19% of starts but only 0.6% of `ok` rows. They are
  kept. Only one small check covers them: against the game clock on incompletions (n = 76) they
  match other rows. No tracking check isolates them.

**Edge cases.**

- **Plays ending at 0:00 (242 plays).** The game-clock difference is censored. 99.6% have next
  clock 0, and the timestamp runs a median of 2.5 s past the time left, by construction. Use
  `live_seconds` for the play and `game_clock_seconds` for the clock.
- **Midnight.** 186 games span UTC midnight. The 20 plays that cross it come out right, because the stamps carry the date.
- **Durations.** There are 14 nonpositive durations (10 are kneels) and 7 over 30 s. Both are excluded.
- **Kneels and spikes.** Live times are 0.8 s and 0.5 s. They agree with tracking, but a kneel's end mark is the kneel, before the whistle.
- **Slides.** The timestamp runs 0.29 s past the tracking `qb_slide` event on average (median 0.04 s, n = 51).
- **Fumbles and laterals.** See the caveat above. The tracking comparison cannot decide between the
  NGS end and the clock stop.

## Limitations

- BDB covers only 2022 weeks 1–9, and 2022 has the worst missingness. Tracking findings are
  extrapolated to 2023–2025 through the game-clock and timeout checks only.
- No independent source shows that the NGS end mark is when the clock legally stops.
- Runoff combines time from a clock that kept running and time after a ready-for-play restart.
  Observing the clock at the dead ball would require separate evidence. Overtime and the window edges have few plays.
- The game clock's own resolution (1 s) limits the independent check. Agreement better than about
  ±0.5 s per play can only be shown through tracking, which shares the NGS source.
- Some sources were copied from sibling worktrees with unknown download times: BDB 2025 and nflverse
  `games.csv` (referee). The run hashes their exact bytes.
- Penalty clock administration and injury stoppages are not modelled. Penalty plays get an unknown
  `clock_restart`.

## Appendix: all validation tables

#### Label status of snap rows by season

First matching reason in `STATUS_ORDER`. 2021 has no `end_clock_time`.

| live_label_status | 2021 | 2022 | 2023 | 2024 | 2025 | All |
|---|---|---|---|---|---|---|
| try | 1484 | 1385 | 1375 | 1456 | 1460 | 7160 |
| kickoff | 2914 | 2841 | 2838 | 2955 | 2927 | 14475 |
| deleted_or_aborted | 108 | 111 | 96 | 114 | 89 | 518 |
| penalty | 1059 | 1038 | 1097 | 1132 | 1149 | 5475 |
| replay_review | 271 | 279 | 316 | 319 | 314 | 1499 |
| missing_timestamp | 37914 | 6172 | 1740 | 1568 | 2126 | 49520 |
| nonpositive_duration | 0 | 4 | 5 | 1 | 4 | 14 |
| implausible_duration | 0 | 3 | 1 | 3 | 0 | 7 |
| ok | 0 | 31598 | 36201 | 35562 | 34534 | 137895 |
| All | 43750 | 43431 | 43669 | 43110 | 42603 | 216563 |

#### Usable-label share by action (scrimmage snaps, 2022-2025)

| action | n | share_ok | share_missing_ts |
|---|---|---|---|
| run_inbounds | 52721 | 94.3% | 3.1% |
| completion_inbounds | 34951 | 93.2% | 3.3% |
| incomplete_pass | 24719 | 92.3% | 3.7% |
| completion_out_of_bounds | 9992 | 93.0% | 2.6% |
| punt | 8807 | 54.0% | 37.2% |
| sack | 5213 | 92.7% | 3.8% |
| field_goal | 4518 | 61.2% | 37.6% |
| run_out_of_bounds | 4494 | 90.4% | 3.0% |
| pass_touchdown | 3292 | 68.6% | 24.6% |
| run_touchdown | 2091 | 67.1% | 27.8% |
| kneel | 1785 | 78.3% | 20.8% |
| interception | 1690 | 67.6% | 23.3% |
| fumble_lost | 1016 | 63.2% | 14.3% |
| spike | 287 | 83.6% | 16.0% |

#### Clock state at dead ball (all seasons)

| clock_stop_reason | ready | running | snap | unknown |
|---|---|---|---|---|
| change_of_possession | 0 | 0 | 15472 | 0 |
| fumble_out_of_bounds_restart_on_ready | 183 | 0 | 0 | 0 |
| in_bounds | 0 | 112689 | 0 | 0 |
| incomplete_pass | 0 | 0 | 29762 | 0 |
| kickoff | 0 | 0 | 13716 | 0 |
| out_of_bounds_in_window | 0 | 0 | 3248 | 0 |
| out_of_bounds_restart_on_ready | 14036 | 0 | 0 | 0 |
| penalty | 0 | 0 | 0 | 6257 |
| period_expired | 0 | 0 | 248 | 0 |
| score | 0 | 0 | 11597 | 0 |
| try | 0 | 0 | 7160 | 0 |
| two_minute_warning | 0 | 0 | 211 | 0 |
| unknown_dead_ball_clock | 0 | 0 | 0 | 1984 |

#### Timestamp resolution (snap rows)

Milliseconds ending in 0/3/7 = a 1/30 s (video frame) grid. A true 1/30 s grid has 1/30 = 3.3% of stamps on whole seconds; the excess whole-second starts sit almost entirely on rows missing end_clock_time (and 2022 punts/field goals), so few `ok` rows are affected.

| index | n_start | frac_start_whole_s | frac_end_whole_s | frac_ms_last_digit_037 | frac_start_ms_037 | frac_ok_rows_whole_s |
|---|---|---|---|---|---|---|
| 2022 | 43430 | 18.5% | 0.3% | 100.0% | 100.0% | 0.6% |
| 2023 | 43669 | 7.8% | 0.3% | 100.0% | 100.0% | 0.6% |
| 2024 | 43110 | 7.5% | 0.3% | 100.0% | 100.0% | 0.6% |
| 2025 | 42603 | 9.3% | 0.3% | 100.0% | 100.0% | 0.6% |

#### Incomplete passes: timestamp minus game clock by start-stamp resolution

| start_whole | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| False | 22726 | -0.19 | -0.23 | 0.57 | 0.90 | -1.40 | -0.63 | 0.23 | 0.81 | 56.1% | 86.3% | 97.9% |
| True | 76 | -0.23 | -0.30 | 0.64 | 0.82 | -1.74 | -0.71 | 0.27 | 0.68 | 48.7% | 86.8% | 94.7% |

#### Clock-stopping plays: timestamp label minus game-clock difference (d), by action

Clean `ok` rows whose outcome stops the clock until the snap; next record in the same quarter with clock > 0. Positive = timestamp longer. d is a difference, not label error: the game clock includes operator lag and whole-second quantization of two readings.

| action | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| completion_out_of_bounds | 2013 | -0.24 | -0.51 | 0.82 | 2.63 | -1.51 | -0.69 | 0.17 | 0.79 | 53.1% | 83.8% | 97.3% |
| field_goal | 2504 | -0.31 | -0.29 | 0.67 | 0.86 | -1.50 | -0.82 | 0.17 | 1.07 | 46.2% | 76.7% | 98.1% |
| fumble_lost | 621 | -0.89 | -1.16 | 1.50 | 1.90 | -4.05 | -1.86 | -0.14 | 1.08 | 26.1% | 49.6% | 75.5% |
| incomplete_pass | 22696 | -0.19 | -0.24 | 0.56 | 0.78 | -1.40 | -0.63 | 0.22 | 0.79 | 56.3% | 86.3% | 97.9% |
| interception | 1122 | -0.44 | -0.41 | 0.86 | 1.21 | -2.01 | -1.02 | 0.12 | 1.01 | 39.9% | 69.2% | 92.9% |
| pass_touchdown | 2244 | -0.29 | -0.34 | 0.63 | 0.77 | -1.66 | -0.76 | 0.15 | 0.74 | 51.3% | 81.7% | 97.1% |
| punt | 4717 | -0.45 | -0.51 | 0.78 | 0.99 | -1.99 | -0.99 | 0.04 | 0.76 | 43.2% | 72.7% | 94.5% |
| run_out_of_bounds | 487 | -0.23 | -0.62 | 0.90 | 3.12 | -1.54 | -0.73 | 0.16 | 0.71 | 55.4% | 84.2% | 96.9% |
| run_touchdown | 1398 | -0.45 | -0.61 | 0.83 | 1.14 | -2.45 | -1.00 | 0.02 | 0.65 | 44.8% | 73.7% | 93.1% |
| spike | 238 | -0.46 | -0.36 | 0.50 | 0.48 | -0.67 | -0.57 | -0.34 | 0.36 | 55.5% | 97.1% | 99.6% |

#### Clock-stopping plays by season

| season | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 7130 | -0.26 | -0.34 | 0.68 | 1.30 | -1.63 | -0.73 | 0.17 | 0.83 | 51.5% | 81.4% | 96.4% |
| 2023 | 10611 | -0.26 | -0.34 | 0.65 | 1.17 | -1.61 | -0.73 | 0.17 | 0.78 | 52.7% | 82.5% | 96.8% |
| 2024 | 10233 | -0.25 | -0.30 | 0.62 | 0.85 | -1.56 | -0.71 | 0.18 | 0.80 | 52.8% | 82.8% | 97.4% |
| 2025 | 10066 | -0.27 | -0.36 | 0.67 | 1.14 | -1.75 | -0.75 | 0.18 | 0.79 | 51.2% | 81.3% | 96.1% |

#### Clock-stopping plays by quarter

| qtr | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 7362 | -0.32 | -0.39 | 0.68 | 0.93 | -1.73 | -0.80 | 0.14 | 0.76 | 49.7% | 80.7% | 96.2% |
| 2.0 | 11799 | -0.23 | -0.29 | 0.63 | 1.02 | -1.56 | -0.69 | 0.21 | 0.84 | 52.9% | 83.2% | 97.2% |
| 3.0 | 7502 | -0.29 | -0.36 | 0.65 | 0.90 | -1.74 | -0.76 | 0.15 | 0.74 | 52.0% | 81.3% | 96.2% |
| 4.0 | 11165 | -0.23 | -0.33 | 0.66 | 1.37 | -1.58 | -0.71 | 0.18 | 0.81 | 53.1% | 82.4% | 96.8% |
| 5.0 | 212 | -0.29 | -0.57 | 0.92 | 2.73 | -1.83 | -0.80 | 0.20 | 0.86 | 45.8% | 81.1% | 95.8% |

#### Out-of-bounds plays inside the 2:00/5:00 windows, by quarter

| qtr | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 1263 | -0.19 | -0.34 | 0.67 | 1.81 | -1.39 | -0.63 | 0.23 | 0.80 | 54.9% | 86.2% | 98.4% |
| 3.0 | 1 | 0.27 | 0.27 | 0.27 |  | 0.27 | 0.27 | 0.27 | 0.27 | 100.0% | 100.0% | 100.0% |
| 4.0 | 1218 | -0.29 | -0.68 | 0.96 | 3.27 | -1.66 | -0.76 | 0.14 | 0.73 | 52.1% | 81.5% | 96.1% |
| 5.0 | 18 | -0.40 | -3.23 | 3.49 | 8.72 | -23.97 | -0.96 | 0.09 | 0.53 | 50.0% | 77.8% | 88.9% |

#### Clock-stopping plays by home team (stat crew / venue proxy), sorted by median

Home team operates the clock and the stat crew. Teams with < 100 plays omitted.

| venue | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| JAX | 1249 | -0.53 | -0.62 | 0.82 | 1.18 | -2.15 | -1.06 | -0.03 | 0.63 | 41.5% | 70.5% | 93.7% |
| LV | 1184 | -0.40 | -0.40 | 0.65 | 0.78 | -1.52 | -0.83 | 0.09 | 0.75 | 46.9% | 80.4% | 98.5% |
| PIT | 1200 | -0.39 | -0.42 | 0.68 | 0.94 | -1.56 | -0.83 | 0.05 | 0.65 | 47.7% | 79.2% | 97.3% |
| LA | 1191 | -0.38 | -0.42 | 0.67 | 0.83 | -1.71 | -0.83 | 0.05 | 0.67 | 48.4% | 79.7% | 96.1% |
| PHI | 1274 | -0.37 | -0.42 | 0.68 | 0.94 | -1.79 | -0.82 | 0.09 | 0.67 | 49.5% | 79.9% | 96.1% |
| DAL | 1215 | -0.36 | -0.37 | 0.66 | 0.81 | -1.59 | -0.82 | 0.10 | 0.80 | 48.1% | 81.1% | 96.9% |
| BUF | 1332 | -0.35 | -0.38 | 0.66 | 0.81 | -1.63 | -0.82 | 0.12 | 0.73 | 48.9% | 79.4% | 96.5% |
| CHI | 1213 | -0.35 | -0.41 | 0.65 | 0.99 | -1.62 | -0.80 | 0.10 | 0.71 | 50.5% | 81.7% | 97.7% |
| ATL | 1150 | -0.34 | -0.49 | 0.79 | 1.70 | -2.05 | -0.89 | 0.09 | 0.76 | 48.3% | 76.5% | 94.1% |
| CAR | 1106 | -0.34 | -0.44 | 0.69 | 1.47 | -1.66 | -0.79 | 0.04 | 0.68 | 50.1% | 81.7% | 96.7% |
| MIA | 1082 | -0.33 | -0.37 | 0.74 | 0.96 | -1.85 | -0.87 | 0.16 | 0.89 | 44.5% | 75.1% | 95.0% |
| HOU | 1231 | -0.33 | -0.37 | 0.67 | 1.04 | -1.65 | -0.76 | 0.14 | 0.79 | 50.4% | 80.2% | 96.9% |
| NYG | 1118 | -0.31 | -0.37 | 0.68 | 0.90 | -1.79 | -0.78 | 0.17 | 0.81 | 51.0% | 78.8% | 96.6% |
| NE | 1000 | -0.31 | -0.47 | 0.79 | 2.01 | -1.93 | -0.84 | 0.16 | 0.81 | 47.2% | 77.5% | 94.9% |
| KC | 1409 | -0.30 | -0.38 | 0.66 | 1.42 | -1.55 | -0.73 | 0.12 | 0.83 | 52.6% | 82.3% | 97.5% |
| DET | 1334 | -0.30 | -0.39 | 0.69 | 1.00 | -1.85 | -0.80 | 0.15 | 0.79 | 48.4% | 79.5% | 95.7% |
| NO | 1162 | -0.29 | -0.35 | 0.67 | 0.95 | -1.68 | -0.80 | 0.15 | 0.83 | 50.3% | 81.0% | 96.5% |
| IND | 1100 | -0.26 | -0.35 | 0.59 | 0.78 | -1.62 | -0.70 | 0.13 | 0.62 | 58.1% | 84.4% | 96.9% |
| ARI | 1111 | -0.23 | -0.32 | 0.61 | 0.85 | -1.62 | -0.70 | 0.15 | 0.74 | 55.0% | 83.3% | 96.7% |
| BAL | 1274 | -0.23 | -0.26 | 0.57 | 0.78 | -1.40 | -0.64 | 0.17 | 0.75 | 56.1% | 86.6% | 97.7% |
| CLE | 1224 | -0.23 | -0.33 | 0.63 | 1.20 | -1.64 | -0.61 | 0.20 | 0.77 | 58.1% | 85.4% | 96.7% |
| WAS | 1166 | -0.20 | -0.27 | 0.62 | 1.15 | -1.48 | -0.65 | 0.23 | 0.79 | 55.3% | 86.2% | 97.3% |
| TB | 1247 | -0.20 | -0.30 | 0.66 | 1.12 | -1.62 | -0.67 | 0.24 | 0.87 | 53.0% | 81.6% | 96.6% |
| SEA | 1251 | -0.19 | -0.25 | 0.57 | 1.09 | -1.35 | -0.62 | 0.18 | 0.74 | 58.0% | 87.1% | 97.5% |
| SF | 1194 | -0.18 | -0.29 | 0.69 | 1.76 | -1.61 | -0.67 | 0.29 | 0.86 | 52.0% | 83.6% | 96.6% |
| NYJ | 1174 | -0.16 | -0.26 | 0.64 | 1.21 | -1.56 | -0.59 | 0.28 | 0.88 | 57.0% | 84.5% | 96.0% |
| DEN | 1277 | -0.13 | -0.19 | 0.53 | 0.77 | -1.36 | -0.56 | 0.24 | 0.78 | 60.5% | 88.6% | 97.6% |
| GB | 1045 | -0.13 | -0.17 | 0.57 | 0.75 | -1.36 | -0.57 | 0.27 | 0.91 | 54.3% | 85.5% | 98.0% |
| LAC | 1212 | -0.13 | -0.17 | 0.58 | 1.01 | -1.43 | -0.56 | 0.27 | 0.83 | 56.5% | 87.8% | 97.4% |
| TEN | 1067 | -0.07 | -0.15 | 0.59 | 1.04 | -1.38 | -0.52 | 0.32 | 0.90 | 56.8% | 85.8% | 97.5% |
| CIN | 1096 | -0.06 | -0.12 | 0.60 | 1.09 | -1.37 | -0.49 | 0.37 | 0.95 | 57.4% | 86.5% | 97.2% |
| MIN | 1152 | -0.06 | -0.14 | 0.60 | 1.05 | -1.34 | -0.51 | 0.34 | 0.98 | 55.7% | 85.3% | 97.6% |

#### Clock-stopping plays by referee (officiating crew)

| referee | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Land Clark | 2135 | -0.34 | -0.41 | 0.71 | 1.14 | -1.79 | -0.82 | 0.13 | 0.79 | 48.9% | 79.5% | 96.1% |
| Brad Rogers | 2177 | -0.29 | -0.35 | 0.66 | 1.00 | -1.65 | -0.75 | 0.17 | 0.78 | 50.7% | 81.8% | 96.4% |
| John Hussey | 2263 | -0.28 | -0.36 | 0.67 | 1.15 | -1.64 | -0.73 | 0.17 | 0.77 | 52.6% | 82.1% | 96.5% |
| Bill Vinovich | 2168 | -0.28 | -0.36 | 0.66 | 1.08 | -1.72 | -0.73 | 0.17 | 0.77 | 51.6% | 82.2% | 96.3% |
| Carl Cheffers | 2265 | -0.27 | -0.37 | 0.69 | 1.14 | -1.76 | -0.73 | 0.17 | 0.79 | 52.1% | 81.5% | 95.8% |
| Alex Kemp | 2202 | -0.26 | -0.32 | 0.64 | 0.87 | -1.68 | -0.73 | 0.17 | 0.80 | 51.9% | 81.7% | 96.3% |
| Shawn Smith | 2298 | -0.26 | -0.35 | 0.66 | 1.37 | -1.56 | -0.72 | 0.17 | 0.76 | 51.7% | 81.7% | 97.3% |
| Scott Novak | 2169 | -0.26 | -0.31 | 0.65 | 0.96 | -1.59 | -0.73 | 0.17 | 0.84 | 52.2% | 82.1% | 96.9% |
| Ron Torbert | 2481 | -0.26 | -0.33 | 0.67 | 1.27 | -1.57 | -0.72 | 0.20 | 0.84 | 52.1% | 82.7% | 96.5% |
| Craig Wrolstad | 2303 | -0.26 | -0.37 | 0.69 | 1.67 | -1.60 | -0.76 | 0.17 | 0.77 | 51.4% | 81.5% | 96.9% |
| Alan Eck | 1821 | -0.26 | -0.29 | 0.63 | 0.83 | -1.59 | -0.71 | 0.19 | 0.83 | 51.9% | 82.4% | 97.0% |
| Clete Blakeman | 2335 | -0.25 | -0.32 | 0.63 | 0.89 | -1.62 | -0.73 | 0.17 | 0.80 | 53.2% | 81.7% | 96.7% |
| Tra Blake | 1574 | -0.25 | -0.31 | 0.60 | 0.78 | -1.55 | -0.72 | 0.17 | 0.74 | 53.4% | 84.0% | 97.5% |
| Jerome Boger | 422 | -0.24 | -0.22 | 0.67 | 1.04 | -1.50 | -0.66 | 0.21 | 0.84 | 51.4% | 82.2% | 95.7% |
| Clay Martin | 2255 | -0.24 | -0.32 | 0.63 | 0.87 | -1.61 | -0.75 | 0.20 | 0.77 | 51.0% | 81.8% | 97.2% |
| Adrian Hill | 2152 | -0.23 | -0.32 | 0.66 | 0.99 | -1.69 | -0.71 | 0.21 | 0.86 | 52.5% | 81.0% | 96.1% |
| Brad Allen | 2140 | -0.23 | -0.31 | 0.62 | 1.26 | -1.49 | -0.69 | 0.18 | 0.77 | 54.2% | 84.5% | 97.3% |
| Shawn Hochuli | 2390 | -0.22 | -0.29 | 0.62 | 0.92 | -1.68 | -0.67 | 0.20 | 0.81 | 54.5% | 83.1% | 97.1% |
| Alex Moore | 490 | -0.20 | -0.32 | 0.69 | 1.83 | -1.53 | -0.67 | 0.27 | 0.82 | 52.9% | 83.3% | 97.6% |

#### Per-game median difference (games with >= 15 clock-stopping plays)

| index | per_game_median_err |
|---|---|
| 0.01 | -0.80 |
| 0.05 | -0.64 |
| 0.25 | -0.40 |
| 0.5 | -0.26 |
| 0.75 | -0.11 |
| 0.95 | 0.07 |
| 0.99 | 0.20 |
| games | 1118.00 |
| games |median| > 0.5 s | 169.00 |
| games |median| > 1 s | 2.00 |

#### Incomplete passes: which integer of the timestamp equals the game-clock difference

Game clock is reported in whole seconds; a pure truncation of both readings gives a symmetric triangular error on (-1, 1) with MAE 1/3 s.

| index | floor | round | ceil | within_1s_any |
|---|---|---|---|---|
| share | 0.36 | 0.56 | 0.50 | 86.2% |

#### Incomplete passes: share where game clock = round(timestamp + delta)

Flat across +0.10..+0.25: the game-clock difference of two independently truncated readings does not identify a single offset. Only ~57% match exactly for any delta.

| index | -0.25 | +0.00 | +0.10 | +0.20 | +0.25 | +0.30 | +0.40 | +0.50 |
|---|---|---|---|---|---|---|---|---|
| share_exact | 0.48 | 0.56 | 0.57 | 0.57 | 0.57 | 0.56 | 0.54 | 0.50 |

#### Incomplete passes: difference by fractional part of the timestamp label

| frac_bin | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 2331 | 0.03 | -0.25 | 0.48 | 0.77 | -1.00 | -0.93 | 0.07 | 1.03 | 60.0% | 88.8% | 98.8% |
| 0.1 | 2181 | 0.11 | -0.24 | 0.52 | 0.71 | -0.90 | -0.83 | 0.16 | 0.20 | 58.0% | 91.0% | 98.7% |
| 0.2 | 2427 | 0.20 | -0.25 | 0.60 | 0.82 | -1.73 | -0.76 | 0.25 | 0.29 | 51.7% | 91.1% | 98.1% |
| 0.3 | 2197 | -0.61 | -0.25 | 0.62 | 0.76 | -1.63 | -0.66 | 0.34 | 0.39 | 45.4% | 91.5% | 98.3% |
| 0.4 | 2199 | -0.53 | -0.25 | 0.64 | 0.75 | -1.56 | -0.57 | 0.44 | 0.48 | 38.8% | 89.6% | 98.1% |
| 0.5 | 2275 | -0.43 | -0.23 | 0.64 | 0.84 | -1.47 | -0.48 | 0.52 | 0.58 | 57.0% | 88.8% | 97.6% |
| 0.6 | 2212 | -0.34 | -0.25 | 0.61 | 0.85 | -1.38 | -0.39 | 0.60 | 0.67 | 60.4% | 86.2% | 97.6% |
| 0.7 | 2317 | -0.25 | -0.22 | 0.59 | 0.85 | -1.29 | -0.29 | -0.21 | 0.77 | 61.6% | 82.6% | 97.0% |
| 0.8 | 2293 | -0.16 | -0.23 | 0.50 | 0.69 | -1.19 | -0.20 | -0.13 | 0.85 | 64.7% | 78.6% | 97.6% |
| 0.9 | 2264 | -0.06 | -0.22 | 0.45 | 0.76 | -1.10 | -0.10 | -0.03 | 0.95 | 64.4% | 75.4% | 96.7% |

#### Clock-stopping plays, 2023-2025: game-clock label by timestamp presence

If missing timestamps were random, game-clock durations would match across the two groups. Medians only; still confounded by venue.

| level_0 | level_1 | n | gc_median | gc_mean | gc_p90 |
|---|---|---|---|---|---|
| completion_out_of_bounds | missing | 44 | 6.00 | 8.02 | 11.70 |
| completion_out_of_bounds | present | 1508 | 6.00 | 6.05 | 8.00 |
| field_goal | missing | 644 | 4.00 | 3.84 | 5.00 |
| field_goal | present | 2409 | 4.00 | 4.07 | 5.00 |
| fumble_lost | missing | 44 | 8.00 | 8.55 | 13.00 |
| fumble_lost | present | 516 | 8.00 | 8.71 | 12.00 |
| incomplete_pass | missing | 449 | 5.00 | 5.11 | 7.00 |
| incomplete_pass | present | 17102 | 5.00 | 4.97 | 7.00 |
| interception | missing | 113 | 9.00 | 9.52 | 14.00 |
| interception | present | 997 | 8.00 | 8.34 | 12.00 |
| pass_touchdown | missing | 157 | 6.00 | 7.09 | 11.00 |
| pass_touchdown | present | 2152 | 5.00 | 5.69 | 8.00 |
| punt | missing | 1550 | 8.00 | 9.01 | 12.00 |
| punt | present | 4328 | 9.00 | 9.40 | 13.00 |
| run_out_of_bounds | missing | 9 | 6.00 | 6.78 | 8.40 |
| run_out_of_bounds | present | 366 | 7.00 | 7.53 | 9.00 |
| run_touchdown | missing | 142 | 5.00 | 6.02 | 10.00 |
| run_touchdown | present | 1341 | 5.00 | 5.05 | 8.00 |
| spike | missing | 31 | 1.00 | 1.00 | 1.00 |
| spike | present | 192 | 1.00 | 1.00 | 1.00 |

#### Run/pass plays missing end_clock_time: three worst home teams per season

Missingness is clustered by venue (stat crew), not by week or whole games.

| season | home_team | share_missing_end | season_share |
|---|---|---|---|
| 2022 | NE | 63.9% | 0.10 |
| 2022 | PHI | 28.6% | 0.10 |
| 2022 | ATL | 14.1% | 0.10 |
| 2023 | NE | 23.1% | 0.03 |
| 2023 | ATL | 6.0% | 0.03 |
| 2023 | PIT | 4.7% | 0.03 |
| 2024 | NE | 30.9% | 0.03 |
| 2024 | CHI | 3.8% | 0.03 |
| 2024 | ATL | 3.5% | 0.03 |
| 2025 | NE | 16.2% | 0.04 |
| 2025 | MIA | 10.0% | 0.04 |
| 2025 | NYJ | 7.9% | 0.04 |

#### Clock-stopping plays: missing-timestamp share by season

| season | missing_timestamp | ok |
|---|---|---|
| 2022 | 0.39 | 0.61 |
| 2023 | 0.09 | 0.91 |
| 2024 | 0.09 | 0.91 |
| 2025 | 0.10 | 0.90 |

#### Between-snap runoff by clock restart state (2022-2025)

excess = next-snap game-clock difference minus usable timestamp live time (status `ok`). It should be near zero for `snap` and measures between-play runoff for both `running` and `ready`. The next record must be a scrimmage snap in the same quarter with clock > 0.

| level_0 | level_1 | n | restart | median_excess | share_excess_gt_3s |
|---|---|---|---|---|---|
| change_of_possession | 1 | 1539 | snap | 0.56 | 3.0% |
| change_of_possession | 2 | 1984 | snap | 0.43 | 2.2% |
| change_of_possession | 3 | 1525 | snap | 0.49 | 2.1% |
| change_of_possession | 4 | 2074 | snap | 0.45 | 2.5% |
| change_of_possession | 5 | 34 | snap | 0.50 | 0.0% |
| fumble_out_of_bounds_restart_on_ready | 1 | 23 | ready | 30.84 | 100.0% |
| fumble_out_of_bounds_restart_on_ready | 2 | 34 | ready | 31.14 | 94.1% |
| fumble_out_of_bounds_restart_on_ready | 3 | 24 | ready | 30.81 | 100.0% |
| fumble_out_of_bounds_restart_on_ready | 4 | 22 | ready | 28.39 | 100.0% |
| in_bounds | 1 | 18265 | running | 34.26 | 100.0% |
| in_bounds | 2 | 18087 | running | 33.97 | 99.6% |
| in_bounds | 3 | 18008 | running | 34.55 | 100.0% |
| in_bounds | 4 | 18709 | running | 34.30 | 99.4% |
| in_bounds | 5 | 448 | running | 35.04 | 99.3% |
| incomplete_pass | 1 | 4282 | snap | 0.23 | 0.7% |
| incomplete_pass | 2 | 5873 | snap | 0.16 | 0.3% |
| incomplete_pass | 3 | 4306 | snap | 0.22 | 0.5% |
| incomplete_pass | 4 | 5586 | snap | 0.17 | 0.4% |
| incomplete_pass | 5 | 94 | snap | 0.22 | 0.0% |
| out_of_bounds_in_window | 2 | 1090 | snap | 0.19 | 0.7% |
| out_of_bounds_in_window | 4 | 1066 | snap | 0.31 | 2.0% |
| out_of_bounds_in_window | 5 | 16 | snap | 0.37 | 6.2% |
| out_of_bounds_restart_on_ready | 1 | 2823 | ready | 30.37 | 99.9% |
| out_of_bounds_restart_on_ready | 2 | 2428 | ready | 30.59 | 99.4% |
| out_of_bounds_restart_on_ready | 3 | 2695 | ready | 30.85 | 99.9% |
| out_of_bounds_restart_on_ready | 4 | 1875 | ready | 30.49 | 99.6% |
| out_of_bounds_restart_on_ready | 5 | 66 | ready | 29.07 | 100.0% |
| score | 1 | 2 | snap | -0.07 | 0.0% |
| score | 2 | 16 | snap | 0.06 | 0.0% |
| score | 3 | 73 | snap | 0.22 | 4.1% |
| score | 4 | 195 | snap | 0.37 | 1.5% |
| two_minute_warning | 2 | 85 | snap | 0.43 | 0.0% |
| two_minute_warning | 4 | 112 | snap | 0.44 | 0.0% |

#### Out of bounds: runoff by quarter and dead-ball clock (s)

Checks the 2:00 (Q2) / 5:00 (Q4) window edges and the overtime assumption (Q5 treated like Q4).

| level_0 | level_1 | n | median_excess | share_excess_gt_3s |
|---|---|---|---|---|
| 1 | (-1, 120] | 246 | 30.56 | 99.6% |
| 1 | (120, 300] | 547 | 30.63 | 100.0% |
| 1 | (300, 420] | 375 | 31.02 | 100.0% |
| 1 | (420, 900] | 1655 | 30.16 | 99.9% |
| 2 | (-1, 120] | 1090 | 0.19 | 0.7% |
| 2 | (120, 300] | 513 | 29.83 | 98.4% |
| 2 | (300, 420] | 386 | 30.64 | 99.7% |
| 2 | (420, 900] | 1529 | 30.79 | 99.7% |
| 3 | (-1, 120] | 275 | 30.26 | 100.0% |
| 3 | (120, 300] | 550 | 31.11 | 100.0% |
| 3 | (300, 420] | 376 | 31.14 | 99.7% |
| 3 | (420, 900] | 1494 | 30.81 | 99.8% |
| 4 | (-1, 120] | 466 | 0.19 | 0.2% |
| 4 | (120, 300] | 600 | 0.42 | 3.3% |
| 4 | (300, 420] | 343 | 30.26 | 100.0% |
| 4 | (420, 900] | 1532 | 30.58 | 99.5% |
| 5 | (-1, 120] | 4 | 0.60 | 0.0% |
| 5 | (120, 300] | 12 | 0.31 | 8.3% |
| 5 | (300, 420] | 23 | 25.33 | 100.0% |
| 5 | (420, 900] | 43 | 30.11 | 100.0% |

#### BDB 2025 (2022 weeks 1-9) coverage

Snap = first of ['ball_snap', 'snap_direct']. Dead ball = last of ['tackle', 'out_of_bounds', 'touchdown', 'pass_outcome_incomplete', 'pass_outcome_touchdown', 'autoevent_passinterrupted', 'qb_sack', 'qb_spike', 'safety', 'touchback'] after the snap, else last of ['qb_slide', 'qb_kneel']. `bdb_plays` counts tracked plays with a recognised snap event. BDB `playNullifiedByPenalty` is N on every play; penalties are excluded via the pbp status. Cells with n < 10 are suppressed in all BDB tables.

| index | plays |
|---|---|
| bdb_plays | 16117 |
| matched_to_pbp | 16117 |
| no_end_event | 13 |
| matched_ok_label | 13935 |

#### time_of_day minus tracking snap frame (s)

| category | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock_stopping | 3068 | 0.05 | 0.03 | 0.08 | 1.34 | 0.00 | 0.03 | 0.08 | 0.10 | 99.4% | 99.9% | 99.9% |
| out_of_bounds_restart_on_ready | 1241 | 0.05 | 0.05 | 0.06 | 0.05 | 0.00 | 0.03 | 0.08 | 0.10 | 99.8% | 100.0% | 100.0% |
| running_clock_completion | 3687 | 0.05 | 0.06 | 0.06 | 0.32 | 0.00 | 0.02 | 0.08 | 0.10 | 99.3% | 99.9% | 100.0% |
| running_clock_other | 118 | 0.05 | 0.08 | 0.08 | 0.15 | 0.00 | 0.03 | 0.09 | 0.19 | 97.5% | 99.2% | 100.0% |
| running_clock_run | 5314 | 0.05 | 0.06 | 0.06 | 0.54 | 0.00 | 0.03 | 0.08 | 0.10 | 99.5% | 99.9% | 100.0% |
| sack | 494 | 0.05 | 0.06 | 0.06 | 0.17 | 0.00 | 0.02 | 0.07 | 0.10 | 99.2% | 99.8% | 99.8% |

#### end_clock_time minus tracking dead-ball event (s)

| category | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock_stopping | 3068 | 0.05 | 0.07 | 0.14 | 1.57 | 0.00 | 0.02 | 0.08 | 0.11 | 97.1% | 98.5% | 99.0% |
| out_of_bounds_restart_on_ready | 1241 | 0.05 | 0.07 | 0.09 | 0.32 | 0.00 | 0.02 | 0.08 | 0.10 | 97.8% | 98.8% | 99.5% |
| running_clock_completion | 3687 | 0.05 | 0.09 | 0.11 | 0.44 | 0.00 | 0.02 | 0.08 | 0.20 | 96.6% | 98.2% | 99.3% |
| running_clock_other | 118 | 0.05 | 0.12 | 0.12 | 0.29 | 0.01 | 0.03 | 0.07 | 0.60 | 94.1% | 98.3% | 99.2% |
| running_clock_run | 5314 | 0.05 | 0.07 | 0.10 | 0.60 | 0.00 | 0.02 | 0.08 | 0.10 | 97.1% | 98.6% | 99.5% |
| sack | 494 | 0.05 | 0.07 | 0.13 | 0.41 | -0.07 | 0.02 | 0.07 | 0.10 | 95.5% | 97.4% | 98.8% |

#### Timestamp label minus tracking snap-to-dead-ball, by category

Tracking is 10 Hz (0.1 s); its "dead ball" is the event frame, not the whistle.

| category | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock_stopping | 3068 | 0.00 | 0.04 | 0.10 | 0.49 | -0.08 | -0.03 | 0.04 | 0.07 | 97.1% | 98.6% | 99.2% |
| out_of_bounds_restart_on_ready | 1241 | 0.00 | 0.02 | 0.08 | 0.32 | -0.08 | -0.03 | 0.04 | 0.07 | 97.6% | 98.8% | 99.5% |
| running_clock_completion | 3687 | 0.00 | 0.03 | 0.08 | 0.30 | -0.07 | -0.03 | 0.04 | 0.08 | 96.8% | 98.3% | 99.4% |
| running_clock_other | 118 | 0.00 | 0.04 | 0.09 | 0.27 | -0.07 | -0.03 | 0.03 | 0.25 | 94.1% | 98.3% | 99.2% |
| running_clock_run | 5314 | 0.00 | 0.01 | 0.08 | 0.27 | -0.08 | -0.03 | 0.04 | 0.08 | 97.1% | 98.6% | 99.6% |
| sack | 494 | 0.00 | 0.01 | 0.10 | 0.35 | -0.09 | -0.03 | 0.04 | 0.07 | 95.3% | 97.0% | 99.0% |

#### Timestamp label minus tracking duration, by action

| action | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| completion_inbounds | 3720 | 0.00 | 0.03 | 0.08 | 0.30 | -0.07 | -0.03 | 0.04 | 0.08 | 96.8% | 98.4% | 99.4% |
| completion_out_of_bounds | 1058 | 0.00 | 0.02 | 0.08 | 0.32 | -0.07 | -0.03 | 0.04 | 0.07 | 97.3% | 98.6% | 99.4% |
| fumble_lost | 50 | 0.01 | -0.06 | 0.10 | 0.48 | -0.06 | -0.03 | 0.02 | 0.08 | 98.0% | 98.0% | 98.0% |
| incomplete_pass | 2562 | 0.00 | 0.03 | 0.08 | 0.36 | -0.08 | -0.03 | 0.04 | 0.07 | 97.2% | 98.8% | 99.4% |
| interception | 58 | 0.01 | 0.13 | 0.47 | 1.81 | -0.09 | -0.02 | 0.04 | 0.43 | 93.1% | 93.1% | 94.8% |
| kneel | 119 | 0.00 | 0.12 | 0.18 | 0.93 | -0.07 | -0.03 | 0.03 | 0.53 | 93.3% | 97.5% | 98.3% |
| pass_touchdown | 40 | -0.00 | 0.06 | 0.09 | 0.24 | -0.06 | -0.03 | 0.01 | 0.40 | 95.0% | 97.5% | 100.0% |
| run_inbounds | 5344 | 0.00 | 0.01 | 0.08 | 0.29 | -0.08 | -0.03 | 0.04 | 0.08 | 97.1% | 98.6% | 99.6% |
| run_out_of_bounds | 427 | 0.00 | 0.00 | 0.06 | 0.24 | -0.09 | -0.03 | 0.04 | 0.07 | 98.8% | 99.5% | 99.8% |
| run_touchdown | 34 | 0.01 | 0.20 | 0.23 | 1.00 | -0.06 | -0.00 | 0.04 | 0.35 | 94.1% | 97.1% | 97.1% |
| sack | 494 | 0.00 | 0.01 | 0.10 | 0.35 | -0.09 | -0.03 | 0.04 | 0.07 | 95.3% | 97.0% | 99.0% |
| spike | 16 | 0.00 | 0.12 | 0.15 | 0.45 | -0.07 | -0.01 | 0.04 | 0.50 | 93.8% | 93.8% | 100.0% |

#### Timestamp label minus tracking duration, by tracking end event

| end_event | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| autoevent_passinterrupted | 120 | -0.06 | -0.07 | 0.11 | 0.15 | -0.31 | -0.10 | -0.03 | 0.05 | 98.3% | 100.0% | 100.0% |
| out_of_bounds | 1562 | 0.00 | 0.02 | 0.09 | 0.41 | -0.08 | -0.03 | 0.04 | 0.07 | 97.2% | 98.6% | 99.4% |
| pass_outcome_incomplete | 2445 | 0.00 | 0.04 | 0.08 | 0.37 | -0.07 | -0.03 | 0.04 | 0.07 | 97.2% | 98.7% | 99.3% |
| pass_outcome_touchdown | 20 | -0.02 | 0.05 | 0.09 | 0.19 | -0.05 | -0.03 | 0.01 | 0.40 | 95.0% | 100.0% | 100.0% |
| qb_kneel | 120 | 0.00 | 0.12 | 0.17 | 0.93 | -0.07 | -0.03 | 0.03 | 0.53 | 93.3% | 97.5% | 98.3% |
| qb_sack | 459 | 0.00 | 0.02 | 0.09 | 0.31 | -0.08 | -0.03 | 0.04 | 0.07 | 95.6% | 97.4% | 99.1% |
| qb_slide | 51 | 0.04 | 0.29 | 0.33 | 0.56 | -0.17 | 0.00 | 0.37 | 1.58 | 78.4% | 92.2% | 98.0% |
| qb_spike | 16 | 0.00 | 0.12 | 0.15 | 0.45 | -0.07 | -0.01 | 0.04 | 0.50 | 93.8% | 93.8% | 100.0% |
| tackle | 9059 | 0.00 | 0.01 | 0.08 | 0.31 | -0.07 | -0.03 | 0.04 | 0.08 | 97.1% | 98.5% | 99.5% |
| touchdown | 60 | 0.01 | 0.13 | 0.16 | 0.77 | -0.06 | -0.03 | 0.04 | 0.11 | 95.0% | 96.7% | 98.3% |

#### Laterals, fumbles and long returns vs tracking

| complication | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fumble | 132 | 0.00 | -0.02 | 0.25 | 0.91 | -0.76 | -0.03 | 0.03 | 0.08 | 91.7% | 92.4% | 96.2% |
| lateral | 48 | 0.00 | -0.03 | 0.08 | 0.29 | -0.08 | -0.03 | 0.03 | 0.08 | 97.9% | 97.9% | 100.0% |
| none | 13734 | 0.00 | 0.02 | 0.08 | 0.33 | -0.08 | -0.03 | 0.04 | 0.08 | 97.0% | 98.6% | 99.5% |

#### Timestamp minus tracking: spread across home teams (venues with >= 50 plays)

| index | venues | min_median | max_median | max_mae | min_within_0.5s |
|---|---|---|---|---|---|
| 0 | 32 | -0.00 | 0.01 | 0.14 | 0.94 |

#### Out-of-bounds flag: pbp vs last tracking end event (BDB, ok plays)

Disagreements would flip clock_restart between running and ready/snap.

| out_of_bounds | tracking_ends_oob | tracking_other |
|---|---|---|
| pbp_inbounds | 119 | 12294 |
| pbp_out_of_bounds | 1443 | 66 |

#### Running-clock plays: next-row game-clock difference minus tracking (runoff included)

| category | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| running_clock_completion | 3687 | 32.50 | 29.56 | 29.56 | 10.12 | 7.39 | 23.60 | 36.80 | 41.17 | 0.9% | 1.7% | 2.8% |
| running_clock_run | 5314 | 34.20 | 31.61 | 31.62 | 9.67 | 4.80 | 29.60 | 37.80 | 41.40 | 1.3% | 2.3% | 3.7% |

#### Clock-stopping plays in BDB: three-way comparison

| index | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| timestamp_minus_tracking | 3026.00 | 0.00 | 0.03 | 0.09 | 0.45 | -0.08 | -0.03 | 0.04 | 0.07 | 97.2% | 98.6% | 99.2% |
| gameclock_minus_tracking | 3026.00 | 0.30 | 0.39 | 0.66 | 1.32 | -0.80 | -0.10 | 0.70 | 1.70 | 56.0% | 83.6% | 96.7% |
| timestamp_minus_gameclock | 3026.00 | -0.26 | -0.36 | 0.69 | 1.39 | -1.66 | -0.73 | 0.17 | 0.81 | 51.6% | 81.9% | 96.1% |

#### Excluded-status plays (with timestamps) vs tracking

| live_label_status | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deleted_or_aborted | 42 | -0.02 | -0.06 | 0.11 | 0.35 | -0.08 | -0.03 | 0.03 | 0.07 | 97.6% | 97.6% | 97.6% |
| penalty | 343 | 0.00 | 0.04 | 0.13 | 0.74 | -0.09 | -0.03 | 0.03 | 0.09 | 95.6% | 98.0% | 99.1% |
| replay_review | 103 | 0.01 | -0.01 | 0.13 | 0.46 | -0.07 | -0.03 | 0.04 | 0.16 | 95.1% | 97.1% | 99.0% |

#### Obvious timeouts: game clock to the timeout minus timestamp live time (reaction)

Running-clock inbounds run / completion / sack, `ok` label, trailing-or-tied team calls the next record's timeout, Q4 dead clock <= 5:00 or Q2 <= 2:00. The next record being a timeout does not make it immediate: the right tail is huddle/pre-snap timeouts, so read medians. A constant timestamp bias is indistinguishable from reaction time; the live-time-bin table is the test.

| caller | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| defense | 2059 | 1.00 | 1.68 | 1.88 | 3.17 | -0.63 | 0.32 | 1.97 | 6.13 | 25.2% | 47.4% | 74.9% |
| offense | 1222 | 1.48 | 5.62 | 5.73 | 10.66 | -0.32 | 0.61 | 3.68 | 39.66 | 18.6% | 34.5% | 59.2% |

#### Obvious-timeout reaction by timestamp live-time bin (flat = no scale error)

| live_bin | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (0, 3] | 170 | 1.38 | 4.49 | 4.53 | 9.22 | 0.02 | 0.75 | 2.55 | 30.85 | 17.6% | 27.1% | 59.4% |
| (3, 4] | 841 | 1.20 | 2.90 | 2.96 | 6.56 | -0.29 | 0.49 | 2.20 | 11.92 | 23.4% | 41.1% | 70.7% |
| (4, 5] | 996 | 1.04 | 3.19 | 3.35 | 7.56 | -0.64 | 0.39 | 2.30 | 16.02 | 23.0% | 46.6% | 71.7% |
| (5, 6] | 696 | 1.09 | 2.79 | 2.98 | 6.49 | -0.61 | 0.36 | 2.42 | 11.83 | 23.0% | 43.8% | 69.7% |
| (6, 8] | 470 | 1.31 | 3.37 | 3.60 | 7.14 | -0.91 | 0.41 | 2.89 | 16.61 | 21.5% | 40.9% | 65.5% |
| (8, 30] | 108 | 1.08 | 4.01 | 4.71 | 9.72 | -1.53 | -0.01 | 2.80 | 29.94 | 25.9% | 39.8% | 59.3% |

#### Obvious-timeout reaction by season

| season | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 845 | 1.26 | 3.47 | 3.64 | 7.66 | -0.50 | 0.43 | 2.56 | 18.41 | 21.5% | 38.6% | 66.5% |
| 2023 | 791 | 1.15 | 3.06 | 3.23 | 6.91 | -0.57 | 0.46 | 2.41 | 14.17 | 22.5% | 43.1% | 68.8% |
| 2024 | 801 | 1.08 | 3.05 | 3.22 | 7.16 | -0.62 | 0.38 | 2.28 | 14.04 | 24.2% | 45.4% | 71.4% |
| 2025 | 844 | 1.12 | 3.01 | 3.16 | 7.15 | -0.57 | 0.41 | 2.45 | 11.32 | 22.6% | 43.2% | 69.8% |

#### Obvious-timeout reaction by quarter

| qtr | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 1371 | 1.34 | 3.38 | 3.52 | 7.05 | -0.42 | 0.51 | 2.72 | 15.90 | 20.4% | 37.9% | 64.9% |
| 4.0 | 1910 | 1.04 | 2.99 | 3.17 | 7.35 | -0.62 | 0.34 | 2.16 | 13.11 | 24.4% | 45.9% | 72.1% |

#### Obvious-timeout reaction by action

| action | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| completion_inbounds | 1061 | 1.41 | 3.24 | 3.38 | 6.61 | -0.41 | 0.56 | 2.84 | 13.73 | 19.7% | 36.6% | 62.1% |
| run_inbounds | 1928 | 0.99 | 3.01 | 3.18 | 7.47 | -0.63 | 0.32 | 2.01 | 15.56 | 25.8% | 48.3% | 74.4% |
| sack | 292 | 1.58 | 3.77 | 3.96 | 7.75 | -0.38 | 0.83 | 3.13 | 16.15 | 13.4% | 26.4% | 59.6% |

#### Obvious timeouts that are also in BDB tracking

| index | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gc_to_timeout_minus_tracking | 347.00 | 1.30 | 4.22 | 4.36 | 8.82 | -0.47 | 0.50 | 2.95 | 24.66 | 22.8% | 40.3% | 64.3% |
| timestamp_minus_tracking | 347.00 | 0.00 | 0.02 | 0.09 | 0.31 | -0.09 | -0.03 | 0.04 | 0.08 | 97.1% | 98.0% | 99.4% |

#### Plays whose timestamp live time reaches 0:00

The game-clock difference is censored at the time left; the timestamp observes the full live time.

| index | plays | median_live_minus_remaining | share_next_clock_zero |
|---|---|---|---|
| 0 | 242 | 2.47 | 99.6% |

#### Nonpositive and >30 s durations by action (2022-2025)

| action | nonpositive | implausible_gt_30s |
|---|---|---|
| completion_inbounds | 3 | 2 |
| fumble_lost | 0 | 1 |
| incomplete_pass | 0 | 1 |
| kneel | 10 | 1 |
| pass_touchdown | 1 | 0 |
| run_inbounds | 0 | 2 |

#### UTC midnight crossings

Full ISO timestamps carry the date, so durations are unaffected.

| index | plays_crossing_utc_midnight | their_median_seconds | games_spanning_utc_midnight |
|---|---|---|---|
| 0 | 20 | 5.74 | 186 |

#### Penalties on incomplete passes, and reviewed clock-stopping plays, vs game clock

Penalty plays often stop the clock for enforcement and the next record may be the replayed down.

| live_label_status | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| penalty | 598 | -0.19 | -0.79 | 1.16 | 3.02 | -2.94 | -0.77 | 0.24 | 0.78 | 51.8% | 80.3% | 92.5% |
| replay_review | 666 | 0.27 | -0.42 | 1.39 | 3.78 | -2.83 | -0.47 | 0.77 | 1.54 | 38.7% | 67.3% | 89.6% |

#### Kneels and spikes: live time

| action | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kneel | 1398 | 0.77 | 0.88 | 0.88 | 0.57 | 0.43 | 0.63 | 0.93 | 1.76 | 10.2% | 81.0% | 96.1% |
| spike | 240 | 0.54 | 0.64 | 0.64 | 0.48 | 0.33 | 0.43 | 0.66 | 1.34 | 42.5% | 92.5% | 97.1% |

#### Spikes vs game clock

| action | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spike | 238 | -0.46 | -0.36 | 0.50 | 0.48 | -0.67 | -0.57 | -0.34 | 0.36 | 55.5% | 97.1% | 99.6% |

#### Clock-stopping plays with laterals, fumbles or long returns vs game clock

| complication | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fumble | 890 | -0.75 | -0.98 | 1.35 | 1.77 | -3.67 | -1.61 | -0.04 | 1.05 | 28.9% | 53.6% | 79.3% |
| lateral | 13 | -0.16 | -0.12 | 0.63 | 0.83 | -1.51 | -0.39 | 0.31 | 0.93 | 53.8% | 84.6% | 92.3% |
| none | 36699 | -0.25 | -0.32 | 0.64 | 1.09 | -1.57 | -0.71 | 0.18 | 0.80 | 52.7% | 82.8% | 97.1% |
| return_20_plus | 438 | -0.38 | -0.43 | 0.68 | 0.87 | -1.68 | -0.89 | 0.09 | 0.73 | 47.9% | 77.2% | 97.3% |

#### Runs and completions: live time by yards gained (ok labels), sanity check

| yards | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (-100, 0] | 11267 | 4.11 | 4.26 | 4.26 | 1.19 | 2.68 | 3.44 | 4.90 | 6.34 | 0.0% | 0.0% | 0.5% |
| (0, 10] | 63416 | 4.61 | 4.82 | 4.82 | 1.27 | 3.20 | 3.94 | 5.49 | 7.16 | 0.0% | 0.0% | 0.4% |
| (10, 20] | 15494 | 5.77 | 5.98 | 5.98 | 1.37 | 4.18 | 5.00 | 6.72 | 8.48 | 0.0% | 0.0% | 0.0% |
| (20, 40] | 4808 | 6.97 | 7.21 | 7.21 | 1.65 | 5.09 | 6.07 | 8.08 | 10.12 | 0.0% | 0.0% | 0.0% |
| (40, 110] | 657 | 8.82 | 9.07 | 9.07 | 1.87 | 6.51 | 7.63 | 10.21 | 12.87 | 0.0% | 0.0% | 0.0% |

#### Kickoffs: timestamp minus game clock (clock starts on the touch)

| touchback | n | median | mean | mae | sd | p05 | p25 | p75 | p95 | within_0.5s | within_1s | within_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| returned | 4452 | 3.32 | 3.30 | 3.31 | 1.23 | 1.58 | 2.70 | 3.92 | 4.81 | 0.5% | 1.5% | 9.8% |
| touchback | 5962 | 4.20 | 4.36 | 4.36 | 0.94 | 3.56 | 3.94 | 4.66 | 5.53 | 0.0% | 0.0% | 0.1% |

#### `timeout_before` coverage (2022-2025)

| index | count |
|---|---|
| timeout_before_snaps | 8513 |
| timeout_before_nullified_snaps | 297 |
| charged_timeout_records | 8770 |
| charged_on_play_rows | 316 |
