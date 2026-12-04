# Between-play clock

Code: `football_transition.transition.clock`. Artifact:
`src/football_transition/transition/between_play_clock.json`, fitted on 2022–2023 with
`uv run python -m football_transition.transition.clock --raw-root data/raw`. Held-out checks:
`uv run python reports/between-play-clock/validate.py --raw-root data/raw`. That script checks
that the artifact matches a fresh fit. It writes [`metrics.json`](metrics.json), and the tables
below come from that file. 2021 is excluded because it has no `end_clock_time`, so its dead-ball
clock is unknown. 2024 is the validation season and 2025 the test season.

## Recommendation

**Use the empirical clock in place of the 30 s placeholder, and judge it on the end of each half.**
Downstream, the clock matters most in the final 3:00 of a half, and in Q4 when the offense is
down two or three scores. Coaches manage it there, so that is where the model is tuned and tested.

- **Final 3:00 of each half.** Simulating the policy and the clock from every held-out
  running-clock dead ball, the CRPS of game seconds used before the next snap, timeout,
  warning or period end is **4.46 s (2024) and 4.48 s (2025)**. The first version of this model,
  which used coarse situation tables, scored 5.40 and 5.57 on the same rows. The simulated mix
  of next events is within 0.02 of what happened.
- **Q4, offense down 14–21, before 3:00.** CRPS is 4.46 and 4.57, against 5.70 and 5.65.
- **All snaps.** Runoff CRPS is 2.99 s (2024) and 2.92 s (2025), against 5.99 and 6.08 for the
  placeholder. Its 50% and 90% intervals are calibrated.

| Runoff CRPS (s), all running- and ready-restart snaps | 2024 | 2025 |
|---|---|---|
| Snaps scored | 19,804 | 19,077 |
| Observed mean / median runoff | 32.5 / 34.1 | 33.2 / 34.6 |
| 30 s placeholder (absolute error) | 5.99 | 6.08 |
| One distribution per restart type | 3.50 | 3.37 |
| **Situational (shipped default)** | **2.99** | **2.92** |
| Situational − placeholder, game bootstrap 95% CI | −3.00 [−3.07, −2.92] | −3.16 [−3.24, −3.08] |
| Situational − restart-only, game bootstrap 95% CI | −0.50 [−0.55, −0.46] | −0.44 [−0.49, −0.40] |
| Central 50% / 90% interval coverage | 0.501 / 0.904 | 0.492 / 0.903 |
| Tempo log loss: model vs fixed 2022–23 shares | 0.934 vs 1.022 | 0.907 vs 0.995 |

"Situational" mixes the tempo runoff distributions with the `EmpiricalClockPolicy` tempo
probabilities. If the tempo of each snap were known, the CRPS would be 1.77 and 1.71. That is
optimistic, though, because drain and normal are split by the play clock the snap used.

## Transition

`BetweenPlayClock.advance(state, ClockDecision(tempo, timeout), rng)` maps the dead-ball state
from `step` to the state at the next snap:

| Dead-ball `clock_restart` | Game clock before the snap |
|---|---|
| `snap` (incompletion, change of possession, score, runner out of bounds inside the windows, two-minute warning) | none |
| `running` (in-bounds play) | runoff from the dead ball, drawn for the tempo |
| `ready` (runner out of bounds outside the windows) | runoff from the ready-for-play signal, drawn for the tempo |

- **Tempo** is the offense's choice:
  - `hurry`: no huddle.
  - `normal`: a huddle that snaps with more than 3 s left on the 40 s play clock.
  - `drain`: snapping with 3 s or less left.
- **Timeouts.** `GameState` carries `offense_timeouts` and `defense_timeouts`. They follow
  their teams on a change of possession and reset to three at halftime. A timeout called
  while the clock runs stops it after an empirical delay, drawn conditional on coming before
  2:00 or 0:00, as every observed timeout did. The clock then starts on the snap, and the
  caller loses one timeout. A timeout on a stopped clock costs no time.
- **Two-minute warning.** A running clock that reaches 2:00 in Q2 or Q4 stops at exactly
  2:00 and restarts on the snap. In 1,273 of 1,487 2022–2025 crossings the next snap is at
  2:00. A live play that runs through 2:00 now ends with `clock_restart == "snap"` in
  `rules.apply_outcome`, matching the `live_time` label (Rule 4-3).
- **Period end.** A runoff that reaches 0:00 ends the period, with `resume_phase` set to `scrimmage`.

## Model

**Runoff and delay tables.** These are quantile tables, keyed by restart and by tempo (runoff)
or caller (timeout delay). They are split into four zones, because the same tempo means
different things late in a half: the final minute, the final 2:00, Q2/Q4 2:40–2:00 (running
the clock to the warning), and earlier. Cells with less than 100 runoffs (30 delays) fall back
to the pooled cell for the restart, then to the `running` cell.

**Choice models.** `EmpiricalClockPolicy` draws the tempo from a multinomial logit and each
side's timeout from a binary logit, for a side that still has a timeout. All three use
one-hot features with a ridge penalty (C = 1, chosen on 2024 log loss):

- The quarter clock: Q1/Q3 together, and in Q2 and Q4 the buckets 0:30, 1:00, 2:00, 2:40,
  3:00, 5:00, 8:00, 10:00 and 15:00.
- The offense's score margin: trailing 17+, 9–16 or 1–8; tied; leading 1–8, 9–16 or 17+.
- The clock × margin interaction, shrunk toward the two main effects.
- The restart, and restart × clock.
- The timeouts the side holds, by zone, and the timeouts its opponent holds.

**Censored runoffs.** A dead ball where the warning or the period end came first is a
right-censored runoff of unknown tempo. The fit uses EM. Each such row is spread over the
tempos in proportion to P(tempo | situation) × P(runoff ≥ censoring point | tempo). The
weighted Kaplan–Meier tables and the tempo model are then refit, for 25 rounds. Between 25
and 50 rounds the mean tempo shares move by 0.001.

Policy examples, as hurry / normal / drain and P(timeout) for offense, defense, with 3 each:

| Situation | Tempo | Timeout (off, def) |
|---|---|---|
| Q2 0:40, tied | 0.86 / 0.04 / 0.10 | 0.60, 0.15 |
| Q2 1:40, tied | 0.55 / 0.36 / 0.10 | 0.05, 0.20 |
| Q2 2:30, tied | 0.10 / 0.03 / 0.87 | 0.01, 0.03 |
| Q4 1:40, up 4 | 0.01 / 0.42 / 0.57 | 0.11, 0.84 |
| Q4 1:40, up 21 | 0.01 / 0.29 / 0.70 | 0.10, 0.06 |
| Q4 1:40, down 4 | 0.69 / 0.20 / 0.10 | 0.17, 0.21 |
| Q4 1:40, down 4, no offensive timeouts | 0.93 / 0.06 / 0.02 | 0, 0.22 |
| Q4 6:00, down 14 | 0.55 / 0.33 / 0.12 | 0.01, 0.01 |
| Q4 10:00, tied | 0.13 / 0.40 / 0.47 | 0.02, 0.01 |
| Q4 10:00, down 21 | 0.61 / 0.30 / 0.10 | 0.01, 0.00 |

Runoff tables (running restart, game-clock seconds, 10th / 50th / 90th percentile):

| Tempo | Earlier | Q2/Q4 2:40–2:00 | Final 2:00 | Final minute |
|---|---|---|---|---|
| hurry | 16.7 / 22.2 / 31.4 | 13.9 / 19.0 / 26.1 | 13.4 / 16.8 / 23.5 | 8.6 / 14.4 / 20.6 |
| normal | 28.7 / 33.4 / 36.3 | 26.3 / 32.2 / 36.8 | 25.0 / 32.4 / 36.1 | 9.5 / 26.0 / 34.5 |
| drain | 37.1 / 38.9 / 41.4 | 38.7 / 40.0 / 40.0 | 37.5 / 39.8 / 41.4 | 39.0 / 41.7 / 43.5 |

After a ready restart the runoff is about 4.5 s shorter (normal median 28.8 s), because the
clock waits for the ball to be spotted. Timeout delays after a running-clock dead ball:

- **Defense:** median 1.0–1.5 s in every zone.
- **Offense, final minute:** median 1.3 s. It is stopping the clock.
- **Offense, earlier:** median 40.1 s. It is saving the play clock.
- **Offense, final 2:00:** a mix of the two, median 33.6 s.

## Labels

`clock_events` builds one row per clean regulation dead ball (`live_time` status `ok`, known
restart). The dead-ball clock is the snap clock minus `game_clock_seconds`. The first record
that follows in the same quarter sets the kind:

| Kind | Meaning | 2022–23 rows |
|---|---|---|
| `snap` | next snap, nothing in between; runoff = dead-ball clock − next snap clock | 54,057 |
| `timeout` | a `Timeout #n` record first; delay = dead-ball clock − the timeout's clock | 3,607 |
| `warning` | clock stopped at 2:00 by the warning; runoff right-censored at dead − 2:00 | 812 |
| `expired` | the period ended; runoff right-censored at the dead-ball clock | 1,431 |
| `other` | a foul, nullified snap, review, injury or administrative record first, or a stoppage: dropped | 7,447 |

Play clock used is the time from the dead ball (`end_clock_time`) to the next snap
(`time_of_day`). On running restarts it tracks the game-clock runoff (median difference
0.04 s). A gap over 45 s after a running or ready restart is longer than the play clock
allows. That means an unrecorded stoppage, such as an injury, so those 1,536 training snaps
are `other`. nflverse's `play_clock` column is always 0 in this snapshot.

## Final 3:00 of each half

Every running- or ready-restart dead ball in the final 3:00 of Q2 or Q4 is simulated 200
times with the policy and `advance`, and compared with what came next. "Seconds" is game
clock used until the next snap, timeout, warning or period end. CRPS scores that
distribution. v1 is the first version of this PR, which used coarse situation tables, scored
on the same rows.

| Clock (2024 / 2025) | n | Seconds: observed | v2 | v1 | CRPS v1 → v2 |
|---|---|---|---|---|---|
| All final 3:00 | 3,111 / 2,990 | 16.6 / 16.6 | 16.8 / 16.7 | 17.1 / 17.0 | 5.40 → 4.46 / 5.57 → 4.48 |
| Q2 1:00–0:00 | 706 / 698 | 7.5 / 7.1 | 8.1 / 8.1 | 11.4 / 11.3 | 4.62 → 4.00 / 4.56 → 3.75 |
| Q2 2:00–1:00 | 604 / 566 | 17.1 / 18.5 | 17.6 / 17.6 | 14.2 / 14.2 | 7.73 → 7.35 / 8.30 → 7.63 |
| Q2 3:00–2:00 | 332 / 342 | 24.9 / 24.5 | 23.6 / 23.8 | 24.5 / 24.7 | 1.72 → 1.77 / 2.10 → 2.16 |
| Q4 1:00–0:00 | 409 / 391 | 17.6 / 16.9 | 17.2 / 16.5 | 17.4 / 17.2 | 5.01 → 3.72 / 5.28 → 3.88 |
| Q4 2:00–1:00 | 593 / 556 | 21.1 / 21.2 | 21.0 / 21.4 | 19.3 / 19.6 | 6.63 → 4.52 / 6.80 → 4.77 |
| Q4 3:00–2:00 | 467 / 437 | 17.3 / 16.9 | 18.5 / 18.1 | 20.8 / 20.4 | 4.96 → 3.91 / 5.05 → 3.52 |

The biggest v1 errors were in timeout timing, which v2 fixes:

| Event share (2024; 2025 in brackets) | Observed | v2 | v1 |
|---|---|---|---|
| Q2 final minute: offensive timeout | 0.47 (0.45) | 0.47 (0.46) | 0.22 (0.21) |
| Q2 2:00–1:00: offensive timeout | 0.05 (0.06) | 0.06 (0.06) | 0.28 (0.28) |
| Q2 2:00–1:00: defensive timeout | 0.32 (0.30) | 0.28 (0.28) | 0.20 (0.20) |
| Q4 final 3:00, defense down 1–8: defensive timeout | 0.46 (0.48) | 0.43 (0.43) | 0.28 (0.27) |
| Q4 final 3:00, defense down 9+: defensive timeout | 0.13 (0.18) | 0.12 (0.16) | 0.27 (0.30) |
| Q4 final 3:00, offense down 17+: offensive timeout | 0.03 (0.02) | 0.04 (0.04) | 0.11 (0.10) |

By margin, Q4 final 3:00 (seconds observed / v2 / v1; CRPS v1 → v2):

| Offense | 2024 | 2025 |
|---|---|---|
| Leading 9+ | 28.2 / 26.8 / 22.2; 6.18 → 3.31 | 27.3 / 26.5 / 21.9; 6.83 → 3.64 |
| Leading 1–8 | 16.7 / 18.0 / 21.8; 5.70 → 3.78 | 16.2 / 18.0 / 22.2; 5.83 → 3.62 |
| Tied | 15.8 / 13.5 / 13.8; 6.42 → 5.99 | 11.9 / 13.2 / 14.5; 6.40 → 5.75 |
| Trailing 1–8 | 15.3 / 15.6 / 17.1; 5.52 → 4.77 | 14.5 / 15.0 / 16.4; 5.37 → 4.72 |
| Trailing 9–16 | 14.2 / 17.4 / 18.2; 4.01 → 3.41 | 16.1 / 16.8 / 18.6; 4.02 → 3.38 |
| Trailing 17+ | 21.9 / 20.9 / 17.8; 5.93 → 4.27 | 22.4 / 20.4 / 17.5; 5.76 → 4.20 |
| Trailing 14–21 | 18.7 / 19.2 / 18.1; 4.56 → 3.50 | 18.0 / 18.2 / 18.1; 4.63 → 3.76 |

In Q2, every margin improves by 0.2–0.8 s of CRPS. Seconds per dead ball stay within 1 s of observed.

The simulated intervals are a little wide here. 56–58% of outcomes land in the central 50% and
94–95% in the central 90% (v1: 55% and 92%).

## Q4 before 3:00, offense trailing

The clock also matters earlier in Q4 when the offense is down two or three scores. Those
offenses hurry: teams down 17+ go no-huddle on about half their snaps from 15:00 on, and teams
down 9–16 from about 8:00. v1 treated them like any other team.

| Q4 clock, offense | Seconds 2024: obs / v2 / v1 | CRPS v1 → v2 | Seconds 2025: obs / v2 / v1 | CRPS v1 → v2 |
|---|---|---|---|---|
| **15:00–3:00, down 14–21** | 26.4 / 28.4 / 31.6 | 5.70 → 4.46 | 26.8 / 28.4 / 31.5 | 5.65 → 4.57 |
| 5:00–3:00, down 14–21 | 23.4 / 26.4 / 29.2 | 5.41 → 4.11 | 23.8 / 26.1 / 29.2 | 5.91 → 4.86 |
| 8:00–5:00, down 14–21 | 24.6 / 26.8 / 31.9 | 7.00 → 4.67 | 25.1 / 26.9 / 31.9 | 7.04 → 5.00 |
| 15:00–8:00, down 14–21 | 28.1 / 29.8 / 32.2 | 5.22 → 4.49 | 28.7 / 29.8 / 32.1 | 4.93 → 4.27 |
| 5:00–3:00, down 9–16 | 21.5 / 26.0 / 29.3 | 6.44 → 4.56 | 22.4 / 25.9 / 29.3 | 6.40 → 4.91 |
| 5:00–3:00, down 17+ | 26.3 / 26.7 / 29.3 | 4.99 → 4.56 | 27.7 / 26.6 / 29.2 | 5.24 → 5.08 |
| 8:00–5:00, down 9–16 | 26.0 / 27.7 / 32.1 | 6.50 → 4.86 | 25.5 / 27.6 / 31.9 | 6.85 → 5.09 |
| 8:00–5:00, down 17+ | 26.4 / 26.5 / 32.0 | 6.21 → 4.67 | 26.6 / 26.5 / 31.9 | 6.32 → 4.92 |
| 15:00–8:00, down 9–16 | 30.2 / 31.5 / 32.2 | 4.22 → 4.10 | 31.6 / 31.2 / 32.1 | 3.66 → 3.61 |
| 15:00–8:00, down 17+ | 27.6 / 28.3 / 32.1 | 5.34 → 4.34 | 28.0 / 28.3 / 32.1 | 5.53 → 4.86 |

For the 14–21 slice from 15:00 to 3:00, the central 90% interval covers 0.87 and 0.86 of
outcomes (v1: 0.82 and 0.79). Offenses down 1–8 were already close. v2 keeps them within
1.9 s and improves CRPS by 0–0.45.

## Other held-out checks

**Runoff by clock segment.** This is the CRPS in seconds of snaps that happened. Near 2:00 that is
a selected sample, so the warning check below is the fairer test there.

| Segment | n (2024) | Placeholder | Restart-only | Situational | 50% / 90% coverage |
|---|---|---|---|---|---|
| Earlier | 17,829 | 5.58 | 3.03 | 2.89 | 0.50 / 0.90 |
| Q4 5:00–3:00 | 637 | 8.12 | 5.22 | 3.22 | 0.48 / 0.88 |
| Q2 3:00–2:00 | 120 | 5.76 | 3.15 | 3.29 | 0.51 / 0.89 |
| Q4 3:00–2:00 | 171 | 9.90 | 8.24 | 3.96 | 0.48 / 0.90 |
| Q2 final 2:00 | 542 | 11.24 | 10.38 | 4.94 | 0.52 / 0.90 |
| Q4 final 2:00 | 505 | 10.88 | 8.94 | 3.87 | 0.45 / 0.90 |

2025 is within ±0.25 s of these situational CRPS values.

**Two-minute warning.** For dead balls 0–40 s above 2:00, this compares the predicted chance
that the clock reaches the warning before the snap with how often it did (timeouts excluded):

| Seconds above 2:00 | Q2 2024 | Q2 2025 | Q4 2024 | Q4 2025 |
|---|---|---|---|---|
| 0–10 | 1.00 vs 1.00 | 1.00 vs 1.00 | 1.00 vs 1.00 | 1.00 vs 1.00 |
| 10–20 | 0.96 vs 1.00 | 0.97 vs 0.98 | 0.92 vs 0.85 | 0.91 vs 0.94 |
| 20–30 | 0.83 vs 0.92 | 0.85 vs 0.93 | 0.64 vs 0.66 | 0.66 vs 0.63 |
| 30–40 | 0.61 vs 0.81 | 0.71 vs 0.79 | 0.53 vs 0.55 | 0.51 vs 0.55 |

Each cell is predicted vs observed, with 44–73 dead balls per cell.

**Timeouts charged** (predicted vs observed). A chosen timeout's delay is drawn to land before
2:00 or 0:00, so every choice with time on the clock is charged.

| Caller, clock | 2024 | 2025 |
|---|---|---|
| Offense, earlier | 320 vs 328 | 307 vs 309 |
| Offense, Q4 5:00–3:00 | 27 vs 32 | 28 vs 33 |
| Offense, Q2 3:00–2:00 | 4 vs 7 | 5 vs 7 |
| Offense, Q4 3:00–2:00 | 13 vs 9 | 13 vs 6 |
| Offense, Q2 final 2:00 | 399 vs 391 | 386 vs 369 |
| Offense, Q4 final 2:00 | 157 vs 159 | 162 vs 127 |
| Defense, earlier | 126 vs 123 | 122 vs 125 |
| Defense, Q4 5:00–3:00 | 148 vs 146 | 144 vs 158 |
| Defense, Q2 3:00–2:00 | 9 vs 10 | 10 vs 16 |
| Defense, Q4 3:00–2:00 | 112 vs 107 | 106 vs 111 |
| Defense, Q2 final 2:00 | 301 vs 325 | 290 vs 318 |
| Defense, Q4 final 2:00 | 229 vs 222 | 212 vs 240 |

Timeout-delay central 90% intervals, from the same conditional draw `advance` makes, cover 0.88–0.97
of held-out timeouts in each caller × zone cell with 30 or more timeouts.

**Drives.** `scripts/transition/validate_drives.py --reps 2 --draws 20` on 2024 kickoff drives
gives the same result rates with this clock as with the 30 s placeholder. Every difference from
the empirical rate is within 0.009, and plays per drive are 7.13 against 7.16. Those drives
start in Q1 or Q3, where the clock rarely binds.

## Known gaps

- **Q4 offenses down 9–21 with 3:00–8:00 left are 1.7–4.5 s faster than predicted** in both
  held-out seasons. The model matches 2022–23. The no-huddle share of offenses down 9–16 at
  5:00–3:00 rose from 0.71 to 0.84 in 2024, so this looks like a trend.
- **In Q2, reaching the warning from 20–40 s out is under-predicted** by 0.1–0.2 (0.61–0.85
  predicted against 0.79–0.93).
- **Final minute of each half.** Q4 expiries are under-predicted (0.36/0.31 against
  0.42/0.38), and the Q2 final minute runs about 1 s long (8.1 against 7.1–7.5).
- **Timeout counts:**
  - Defensive timeouts are under-predicted by 7–9% in Q2's final 2:00, and in a tied Q4 final
    3:00 (0.27 against 0.31/0.44, n≈100).
  - Offensive timeouts in Q4's final 2:00 are over-predicted in 2025 (162 against 127).
- **Final-3:00 intervals are slightly wide**, covering 0.56–0.58 and 0.94–0.95 rather than 0.50 and 0.90.
- **Not in the features:** team tempo (about 1 s across-team SD in neutral situations, per
  public pace data) and down and distance.
- **Not modelled here:** 10-second runoffs inside 2:00 (penalty and injury administration),
  injury and replay stoppages, overtime (two timeouts in a regular-season period; the rules
  engine has no overtime), and the play clock as state. Delay of game belongs to the penalty
  model. Rule references: NFL Rule 4, Sections 3–7.
- **The empirical policy replays league behaviour.** Choosing tempo and timeouts to maximise
  win probability is the game-tree search's job; it passes its own `ClockDecision`.
