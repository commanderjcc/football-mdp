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
  warning or period end is **4.52 s in both seasons**. The first version of this model, which
  used coarse situation tables, scored 5.43 and 5.61. The simulated mix of next events is within
  0.04 of what happened.
- **All snaps.** Runoff CRPS is 3.20 s (2024) and 3.12 s (2025), against 6.14 and 6.20 for the
  placeholder. Its 50% and 90% intervals are calibrated.

| Runoff CRPS (s), all running- and ready-restart snaps | 2024 | 2025 |
|---|---|---|
| Snaps scored | 20,552 | 19,783 |
| Observed mean / median runoff | 32.4 / 33.9 | 33.0 / 34.5 |
| 30 s placeholder (absolute error) | 6.14 | 6.20 |
| One distribution per restart type | 3.68 | 3.54 |
| **Situational (shipped default)** | **3.20** | **3.12** |
| Observed tempo (decision known) | 2.15 | 2.08 |
| Situational − placeholder, game bootstrap 95% CI | −2.94 [−3.01, −2.86] | −3.08 [−3.15, −3.00] |
| Situational − restart-only, game bootstrap 95% CI | −0.47 [−0.52, −0.44] | −0.42 [−0.46, −0.38] |
| Central 50% / 90% interval coverage | 0.504 / 0.905 | 0.492 / 0.905 |

"Situational" mixes the tempo runoff distributions with the `EmpiricalClockPolicy` tempo
probabilities. "Observed tempo" uses the labelled tempo of the next snap. The gap between the
two rows is what a controller that chooses its own tempo gains over replaying league behaviour.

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
- **Timeouts.** `GameState` now carries `offense_timeouts` and `defense_timeouts`. They follow
  their teams on a change of possession and reset to three at halftime. A timeout called
  while the clock runs stops it after the empirical delay. The clock then starts on the
  snap, and the caller loses one timeout. A timeout on a stopped clock costs no time.
- **Two-minute warning.** A running clock that reaches 2:00 in Q2 or Q4 stops at exactly
  2:00 and restarts on the snap. In 1,273 of 1,487 2022–2025 crossings the next snap is at
  2:00. A timeout that would have come after the warning is not charged. A live play that
  runs through 2:00 now ends with `clock_restart == "snap"` in `rules.apply_outcome`,
  matching the `live_time` label (Rule 4-3).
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

The tempo log loss on 2024 is 0.926, against 1.030 for fixed tempo shares.

**Censored runoffs.** A dead ball where the warning or the period end came first is a
right-censored runoff of unknown tempo. The fit uses EM. Each such row is spread over the
tempos in proportion to P(tempo | situation) × P(runoff > censoring point | tempo). The
weighted Kaplan–Meier tables and the tempo model are then refit, for 25 rounds. Between 25
and 50 rounds the mean tempo shares move by 0.001.

Policy examples, as hurry / normal / drain and P(timeout) for offense, defense, with 3 each:

| Situation | Tempo | Timeout (off, def) |
|---|---|---|
| Q2 0:40, tied | 0.85 / 0.04 / 0.11 | 0.60, 0.13 |
| Q2 1:40, tied | 0.53 / 0.36 / 0.11 | 0.05, 0.20 |
| Q2 2:30, tied | 0.10 / 0.03 / 0.87 | 0.01, 0.03 |
| Q4 1:40, up 4 | 0.01 / 0.43 / 0.56 | 0.10, 0.84 |
| Q4 1:40, up 21 | 0.01 / 0.30 / 0.69 | 0.10, 0.05 |
| Q4 1:40, down 4 | 0.70 / 0.19 / 0.11 | 0.16, 0.20 |
| Q4 1:40, down 4, no offensive timeouts | 0.92 / 0.06 / 0.03 | 0, 0.21 |
| Q4 6:00, down 14 | 0.52 / 0.31 / 0.17 | 0.01, 0.01 |
| Q4 10:00, tied | 0.12 / 0.37 / 0.51 | 0.02, 0.01 |
| Q4 10:00, down 21 | 0.57 / 0.27 / 0.16 | 0.01, 0.00 |

Runoff tables (running restart, game-clock seconds, 10th / 50th / 90th percentile):

| Tempo | Earlier | Q2/Q4 2:40–2:00 | Final 2:00 | Final minute |
|---|---|---|---|---|
| hurry | 16.7 / 22.2 / 31.4 | 13.8 / 18.9 / 26.1 | 13.4 / 16.8 / 23.5 | 8.6 / 14.4 / 20.6 |
| normal | 28.7 / 33.4 / 36.3 | pooled | 25.0 / 32.4 / 36.1 | 9.5 / 26.0 / 34.5 |
| drain | 34.7 / 38.7 / 41.5 | 38.7 / 40.0 / 40.0 | 37.2 / 39.7 / 41.4 | 38.6 / 41.7 / 43.5 |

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
| `snap` | next snap, nothing in between; runoff = dead-ball clock − next snap clock | 55,593 |
| `timeout` | a `Timeout #n` record first; delay = dead-ball clock − the timeout's clock | 3,607 |
| `warning` | clock stopped at 2:00 by the warning; runoff right-censored at dead − 2:00 | 812 |
| `expired` | the period ended; runoff right-censored at the dead-ball clock | 1,431 |
| `other` | a foul, nullified snap, review, injury or administrative record first: dropped | 5,911 |

Play clock used is the time from the dead ball (`end_clock_time`) to the next snap
(`time_of_day`). On running restarts it tracks the game-clock runoff (median difference
0.04 s). nflverse's `play_clock` column is always 0 in this snapshot.

## Final 3:00 of each half

Every running- or ready-restart dead ball in the final 3:00 of Q2 or Q4 is simulated 200
times with the policy and `advance`, and compared with what came next. "Seconds" is game
clock used until the next snap, timeout, warning or period end. CRPS scores that
distribution. v1 is the first version of this PR, which used coarse situation tables.

| Clock (2024 / 2025) | n | Seconds: observed | v2 | v1 | CRPS v1 → v2 |
|---|---|---|---|---|---|
| All final 3:00 | 3,135 / 3,012 | 16.7 / 16.6 | 17.0 / 16.9 | 17.1 / 17.0 | 5.43 → 4.52 / 5.61 → 4.52 |
| Q2 1:00–0:00 | 706 / 698 | 7.5 / 7.1 | 8.6 / 8.6 | 11.4 / 11.4 | 4.62 → 4.01 / 4.54 → 3.81 |
| Q2 2:00–1:00 | 607 / 567 | 17.2 / 18.5 | 17.8 / 17.8 | 14.3 / 14.3 | 7.74 → 7.39 / 8.31 → 7.61 |
| Q2 3:00–2:00 | 339 / 348 | 25.0 / 24.4 | 23.7 / 23.7 | 24.7 / 24.6 | 1.92 → 1.98 / 2.15 → 2.21 |
| Q4 1:00–0:00 | 410 / 391 | 17.6 / 16.9 | 17.0 / 16.5 | 17.4 / 17.1 | 5.04 → 3.68 / 5.34 → 3.89 |
| Q4 2:00–1:00 | 598 / 558 | 21.3 / 21.3 | 21.1 / 21.3 | 19.3 / 19.5 | 6.66 → 4.63 / 6.95 → 4.83 |
| Q4 3:00–2:00 | 475 / 450 | 17.2 / 17.1 | 18.8 / 18.5 | 20.8 / 20.4 | 5.00 → 4.00 / 5.09 → 3.64 |

The biggest v1 errors were in timeout timing, which v2 fixes:

| Event share (2024; 2025 in brackets) | Observed | v2 | v1 |
|---|---|---|---|
| Q2 final minute: offensive timeout | 0.47 (0.45) | 0.43 (0.42) | 0.22 (0.21) |
| Q2 2:00–1:00: offensive timeout | 0.05 (0.06) | 0.06 (0.06) | 0.28 (0.28) |
| Q2 2:00–1:00: defensive timeout | 0.32 (0.30) | 0.27 (0.28) | 0.20 (0.20) |
| Q4 final 3:00, defense down 1–8: defensive timeout | 0.46 (0.48) | 0.42 (0.42) | 0.28 (0.27) |
| Q4 final 3:00, defense down 9+: defensive timeout | 0.13 (0.17) | 0.12 (0.16) | 0.27 (0.30) |
| Q4 final 3:00, offense down 17+: offensive timeout | 0.03 (0.02) | 0.04 (0.04) | 0.11 (0.10) |

By margin, Q4 final 3:00 (seconds observed / v2 / v1; CRPS v1 → v2):

| Offense | 2024 | 2025 |
|---|---|---|
| Leading 9+ | 28.4 / 26.4 / 22.1; 6.38 → 3.53 | 27.5 / 26.2 / 21.6; 7.14 → 3.74 |
| Leading 1–8 | 16.7 / 17.9 / 21.7; 5.67 → 3.79 | 16.2 / 17.9 / 22.1; 5.85 → 3.72 |
| Tied | 15.8 / 13.9 / 14.0; 6.50 → 6.08 | 11.9 / 13.4 / 14.6; 6.39 → 5.82 |
| Trailing 1–8 | 15.3 / 15.8 / 17.1; 5.46 → 4.74 | 14.5 / 15.2 / 16.4; 5.33 → 4.71 |
| Trailing 9–16 | 14.2 / 18.0 / 18.4; 4.19 → 3.61 | 16.1 / 17.6 / 18.9; 4.13 → 3.56 |
| Trailing 17+ | 21.9 / 21.3 / 17.8; 5.88 → 4.26 | 22.5 / 20.7 / 17.6; 5.88 → 4.20 |

In Q2 every margin improves by 0.2–0.9 s of CRPS. Seconds per dead ball stay within 1 s of observed.

## Q4 before 3:00, offense trailing

The clock also matters earlier in Q4 when the offense is down two or three scores. These
offenses hurry: those down 17+ go no-huddle on about half their snaps from 15:00 on, and those
down 9–16 from about 8:00. v1 treated them like any other team.

| Q4 clock, offense | Seconds 2024: obs / v2 / v1 | CRPS v1 → v2 | Seconds 2025: obs / v2 / v1 | CRPS v1 → v2 |
|---|---|---|---|---|
| 5:00–3:00, down 9–16 | 21.2 / 26.5 / 29.1 | 6.45 → 4.91 | 22.2 / 26.6 / 29.3 | 6.41 → 5.12 |
| 5:00–3:00, down 17+ | 26.2 / 27.0 / 29.2 | 5.22 → 4.74 | 27.6 / 26.9 / 29.3 | 5.18 → 4.98 |
| 8:00–5:00, down 9–16 | 25.6 / 28.1 / 32.1 | 6.74 → 5.02 | 25.3 / 28.0 / 31.9 | 7.06 → 5.30 |
| 8:00–5:00, down 17+ | 26.2 / 27.0 / 32.0 | 6.26 → 4.73 | 26.6 / 27.1 / 32.0 | 6.47 → 5.08 |
| 15:00–8:00, down 9–16 | 29.9 / 31.5 / 32.2 | 4.48 → 4.33 | 31.4 / 31.3 / 32.1 | 3.87 → 3.80 |
| 15:00–8:00, down 17+ | 27.4 / 28.6 / 32.1 | 5.51 → 4.45 | 27.8 / 28.6 / 32.0 | 5.55 → 4.80 |

Offenses down 1–8 were already close. v2 keeps them within 1.5 s and improves CRPS by 0–0.4.

## Other held-out checks

**Runoff by clock segment.** This is the CRPS in seconds of snaps that happened. Near 2:00 that is
a selected sample, so the warning check below is the fairer test there.

| Segment | n (2024) | Placeholder | Restart-only | Situational | 50% / 90% coverage |
|---|---|---|---|---|---|
| Earlier | 18,517 | 5.74 | 3.23 | 3.10 | 0.51 / 0.91 |
| Q4 5:00–3:00 | 673 | 8.29 | 5.39 | 3.50 | 0.50 / 0.88 |
| Q2 3:00–2:00 | 127 | 6.13 | 3.58 | 3.77 | 0.49 / 0.87 |
| Q4 3:00–2:00 | 179 | 10.15 | 8.40 | 4.46 | 0.47 / 0.87 |
| Q2 final 2:00 | 545 | 11.28 | 10.20 | 5.00 | 0.52 / 0.90 |
| Q4 final 2:00 | 511 | 11.01 | 8.90 | 3.97 | 0.47 / 0.90 |

2025 is within ±0.3 s of these situational CRPS values.

**Two-minute warning.** For dead balls 0–40 s above 2:00, this compares the predicted chance
that the clock reaches the warning before the snap with how often it did (timeouts excluded):

| Seconds above 2:00 | Q2 2024 | Q2 2025 | Q4 2024 | Q4 2025 |
|---|---|---|---|---|
| 0–10 | 0.99 vs 1.00 | 0.99 vs 0.96 | 1.00 vs 0.98 | 1.00 vs 0.97 |
| 10–20 | 0.96 vs 1.00 | 0.96 vs 0.98 | 0.92 vs 0.85 | 0.91 vs 0.94 |
| 20–30 | 0.82 vs 0.92 | 0.84 vs 0.93 | 0.65 vs 0.65 | 0.67 vs 0.62 |
| 30–40 | 0.60 vs 0.80 | 0.70 vs 0.79 | 0.52 vs 0.52 | 0.51 vs 0.53 |

Each cell is predicted vs observed, with 44–74 dead balls per cell.

**Timeouts charged** (predicted vs observed). The prediction is each choice probability times
the chance its delay ends before 2:00 (Q2/Q4) or 0:00, as `advance` applies.

| Caller, clock | 2024 | 2025 |
|---|---|---|
| Offense, earlier | 314 vs 328 | 301 vs 309 |
| Offense, Q4 5:00–3:00 | 28 vs 32 | 29 vs 33 |
| Offense, Q2 3:00–2:00 | 4 vs 7 | 4 vs 7 |
| Offense, Q4 3:00–2:00 | 12 vs 9 | 12 vs 6 |
| Offense, Q2 final 2:00 | 375 vs 391 | 362 vs 369 |
| Offense, Q4 final 2:00 | 155 vs 159 | 158 vs 127 |
| Defense, earlier | 124 vs 123 | 121 vs 125 |
| Defense, Q4 5:00–3:00 | 149 vs 146 | 143 vs 158 |
| Defense, Q2 3:00–2:00 | 9 vs 10 | 10 vs 16 |
| Defense, Q4 3:00–2:00 | 104 vs 107 | 101 vs 111 |
| Defense, Q2 final 2:00 | 301 vs 325 | 288 vs 318 |
| Defense, Q4 final 2:00 | 229 vs 222 | 212 vs 240 |

Timeout-delay central 90% intervals cover 0.88–0.97 of held-out timeouts in each caller × zone cell.

**Drives.** `scripts/transition/validate_drives.py --reps 2 --draws 20` on 2024 kickoff drives
gives the same result rates with this clock as with the 30 s placeholder. Every difference from
the empirical rate is within 0.009, and plays per drive are 7.13 against 7.16. Those drives
start in Q1 or Q3, where the clock rarely binds.

## Known gaps

- **Q4 offenses down 9–16 with 3:00–8:00 left are 2.5–4 s faster than predicted** in both
  held-out seasons. The model matches 2022–23. Their no-huddle share at 5:00–3:00 rose from
  0.71 to 0.84 in 2024, so this looks like a trend.
- **In Q2, reaching the warning from 20–40 s out is under-predicted** by 0.1–0.2 (0.60–0.84
  predicted against 0.79–0.93). The first version labelled every huddle there as drain and fit
  this band better, but it over-predicted the warning in Q4 by up to 0.2.
- **Final minute of each half.** Q4 expiries are under-predicted (0.36/0.32 against
  0.42/0.38). Q2 expiries are over-predicted (0.24 against 0.21/0.19), so the Q2 final minute
  runs about 1.5 s long.
- **Defensive timeouts:** under-predicted by 7–10% in Q2's final 2:00, and in a tied Q4 final
  3:00 (0.26 against 0.31/0.44, n≈100).
- **Not in the features:** team tempo (about 1 s across-team SD in neutral situations, per
  public pace data) and down and distance. Hurry runoffs are under-dispersed: their 90%
  intervals cover 0.86–0.87.
- **Not modelled here:** 10-second runoffs inside 2:00 (penalty and injury administration),
  injury and replay stoppages, overtime (two timeouts in a regular-season period; the rules
  engine has no overtime), and the play clock as state. Delay of game belongs to the penalty
  model. Rule references: NFL Rule 4, Sections 3–7.
- **The empirical policy replays league behaviour.** Choosing tempo and timeouts to maximise
  win probability is the game-tree search's job; it passes its own `ClockDecision`.
