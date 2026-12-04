# Between-play clock

Code: `football_transition.transition.clock`. Artifact:
`src/football_transition/transition/between_play_clock.json`, fitted on 2022–2023 with
`uv run python -m football_transition.transition.clock --raw-root data/raw`. Held-out checks:
`uv run python reports/between-play-clock/validate.py --raw-root data/raw`. That script checks
that the artifact matches a fresh fit. It writes [`metrics.json`](metrics.json), and the tables
below come from that file. 2021 is excluded because it has no `end_clock_time`, so its dead-ball
clock is unknown.

## Recommendation

**Use the empirical clock in place of the 30 s placeholder.** On held-out 2024 and 2025
running-clock and ready-restart snaps, the situational model roughly halves the error of the
placeholder. Its intervals are calibrated overall. It reproduces observed timeout counts
by clock window, and the chance of reaching the two-minute warning, to within the gaps
listed under "Known gaps".

| Runoff CRPS (s) | 2024 validation | 2025 test |
|---|---|---|
| Snaps scored | 20,552 | 19,783 |
| Observed mean / median runoff | 32.4 / 33.9 | 33.0 / 34.5 |
| 30 s placeholder (absolute error) | 6.14 | 6.20 |
| One distribution per restart type | 3.68 | 3.54 |
| **Situational (shipped default)** | **3.34** | **3.25** |
| Observed tempo (decision known) | 2.74 | 2.73 |
| Situational − placeholder, game bootstrap 95% CI | −2.80 [−2.87, −2.73] | −2.95 [−3.02, −2.88] |
| Situational − restart-only, game bootstrap 95% CI | −0.34 [−0.38, −0.31] | −0.29 [−0.32, −0.26] |
| Central 50% / 90% interval coverage | 0.499 / 0.902 | 0.493 / 0.901 |

"Situational" mixes the tempo runoff distributions with the `EmpiricalClockPolicy` tempo
frequencies for the clock window and score. "Observed tempo" uses the labelled tempo of the
next snap. The gap between the two rows is what a controller that chooses its tempo gains
over replaying league behaviour.

## Transition

`BetweenPlayClock.advance(state, ClockDecision(tempo, timeout), rng)` maps the dead-ball state
from `step` to the state at the next snap:

| Dead-ball `clock_restart` | Game clock before the snap |
|---|---|
| `snap` (incompletion, change of possession, score, runner out of bounds inside the windows, two-minute warning) | none |
| `running` (in-bounds play) | runoff from the dead ball, drawn for the tempo |
| `ready` (runner out of bounds outside the windows) | runoff from the ready-for-play signal, drawn for the tempo |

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

**Tempo** is the offense's decision for the next snap:

- `hurry`: nflverse `no_huddle`.
- `drain`: a huddle by a leading offense in the final 5:00 of Q4, or by any offense in Q2
  between 2:40 and 2:00. In that Q2 band, huddling teams let the clock run to the free
  stoppage: from 30–40 s out, 73% reach the warning.
- `normal`: any other snap.

nflverse's `play_clock` is always 0 in this snapshot, so it can't label drain directly.
After a warning or an expiry, the next snap shows nothing about the tempo before it, so
those rows are labelled by situation. Runoff quantiles are Kaplan–Meier estimates that treat
`warning` and `expired` rows as right-censored. Cells with fewer than 100 runoffs (30 delays)
fall back to the pooled late/early cell, then to the `running` cell.

## Fitted tables (2022–2023)

Runoff, game-clock seconds, 10th / 50th / 90th percentile. "Late" means the final 2:00 of Q2 or Q4.

| Restart | Tempo | Early | Late |
|---|---|---|---|
| running | hurry | 16.6 / 22.3 / 32.1 | 11.6 / 16.0 / 22.5 |
| running | normal | 29.0 / 35.0 / 39.9 | 24.8 / 33.7 / 40.0 |
| running | drain | 34.9 / 39.2 / 41.6 | 29.0 / 39.2 / 41.4 |
| ready | hurry | 13.3 / 19.8 / 29.8 | pooled |
| ready | normal | 24.1 / 30.4 / 35.7 | pooled |

The ready-restart runoff is about 4.5 s shorter, because the clock waits for the ball to be spotted.

Timeout delay after a running-clock dead ball:

- **Defense:** median 1.3 s, early or late.
- **Offense, late in a half:** median 1.7 s. It is stopping the clock.
- **Offense, earlier:** median 40.1 s. It is saving the play clock, so these timeouts cost the
  play clock rather than game time.

Tempo frequencies (hurry / normal / drain) by window and the offense's score:

| Window | Trailing | Tied | Leading |
|---|---|---|---|
| other | 0.16 / 0.84 / 0 | 0.09 / 0.91 / 0 | 0.08 / 0.92 / 0 |
| Q2 2:40–2:00 | 0.12 / 0 / 0.88 | 0.09 / 0 / 0.91 | 0.06 / 0 / 0.94 |
| Q2 final 2:00 | 0.71 / 0.29 / 0 | 0.59 / 0.41 / 0 | 0.63 / 0.37 / 0 |
| Q4 5:00–2:00 | 0.45 / 0.55 / 0 | 0.09 / 0.91 / 0 | 0.01 / 0 / 0.99 |
| Q4 final 2:00 | 0.78 / 0.22 / 0 | 0.53 / 0.47 / 0 | 0.01 / 0 / 0.99 |

Timeout rates are per dead ball, by restart × window × score × caller. They are conditional
on the caller having a timeout left, and shrunk toward the pooled restart × caller rate with
20 pseudo dead balls. Dead balls that run to the warning or expire count as no timeout.
A fit that cannot fill the pooled `running` runoff cell for each tempo, or the delay cell
for each caller, is rejected, so every lookup has a fallback.

## Held-out checks

**By window.** Runoff CRPS in seconds; coverage is for the situational model.

| Window | n (2024) | Placeholder | Restart-only | Situational | 50% / 90% coverage |
|---|---|---|---|---|---|
| other | 18,629 | 5.74 | 3.23 | 3.19 | 0.50 / 0.91 |
| Q2 final 2:00 | 545 | 11.28 | 10.20 | 5.23 | 0.48 / 0.90 |
| Q4 5:00–2:00 | 852 | 8.68 | 6.02 | 4.36 | 0.45 / 0.83 |
| Q4 final 2:00 | 511 | 11.01 | 8.90 | 4.55 | 0.47 / 0.89 |

2025 is within ±0.4 s of these CRPS values. The Q2 2:40–2:00 band has only 15–18 uncensored
snaps a season, and those are selected for being fast, so the warning check below scores it.

**Two-minute warning.** For running- or ready-restart dead balls 0–40 s above 2:00, this
compares the predicted chance that the clock reaches the warning before the snap with how
often it did. Timeouts are excluded.

| Seconds above 2:00 | Q2 2024 | Q2 2025 | Q4 2024 | Q4 2025 |
|---|---|---|---|---|
| 0–10 | 1.00 vs 1.00 | 1.00 vs 0.96 | 1.00 vs 0.98 | 1.00 vs 0.97 |
| 10–20 | 0.99 vs 1.00 | 0.99 vs 0.98 | 0.98 vs 0.85 | 0.97 vs 0.94 |
| 20–30 | 0.93 vs 0.93 | 0.93 vs 0.93 | 0.79 vs 0.65 | 0.80 vs 0.63 |
| 30–40 | 0.69 vs 0.80 | 0.77 vs 0.79 | 0.51 vs 0.52 | 0.49 vs 0.53 |

Each cell is predicted vs observed, with 44–74 dead balls per cell.

**Timeouts charged** (predicted vs observed):

| Caller, window | 2024 | 2025 |
|---|---|---|
| Offense, other | 317 vs 332 | 306 vs 315 |
| Offense, Q2 2:40–2:00 | 1.1 vs 3 | 0.8 vs 1 |
| Offense, Q2 final 2:00 | 359 vs 391 | 340 vs 369 |
| Offense, Q4 5:00–2:00 | 35 vs 41 | 34 vs 39 |
| Offense, Q4 final 2:00 | 151 vs 159 | 138 vs 127 |
| Defense, other | 125 vs 128 | 120 vs 130 |
| Defense, Q2 2:40–2:00 | 4.3 vs 5 | 4.9 vs 11 |
| Defense, Q2 final 2:00 | 288 vs 325 | 282 vs 318 |
| Defense, Q4 5:00–2:00 | 252 vs 253 | 250 vs 269 |
| Defense, Q4 final 2:00 | 226 vs 222 | 218 vs 240 |

The predicted count is the expected number the simulator charges on the same dead balls.
It is each policy rate times the chance that the drawn delay ends before 2:00 (Q2/Q4) or 0:00.
A delay that would cross either boundary cancels the timeout.

Timeout-delay central 90% intervals cover 0.90–0.96 of held-out timeouts in each caller × late cell.

**Drives.** `scripts/transition/validate_drives.py --reps 2 --draws 20` on 2024 kickoff drives
gives the same result rates with this clock as with the 30 s placeholder. Every difference from
the empirical rate is within 0.008 under both, and plays per drive are 7.14 against 7.16. Those
drives start in Q1 or Q3, where the clock rarely binds. They show that the clock does not
disturb the drive model; they do not test endgame behaviour.

## Known gaps

- **Timeouts in the final 2:00 of Q2 are under-charged** by 8–11% for both teams in both
  held-out seasons. The delay is drawn regardless of the time left: a play-clock-saving delay
  of about 40 s can cancel a timeout that a team short of time would call at once. Part of the
  gap may also be a trend after 2023.
- **In Q4, reaching the warning from 10–30 s out is over-predicted** by about 0.15. Some of
  those offenses snap early, perhaps because the defense still has timeouts. The cells hold
  50–75 dead balls.
- **Hurry and Q4 5:00–2:00 runoffs are under-dispersed.** Their 90% intervals cover 0.83–0.86.
  Team tempo (about 1 s across-team SD in neutral situations, per public pace data) and
  down/distance are not modelled.
- **Not modelled here:** 10-second runoffs inside 2:00 (penalty and injury administration),
  injury and replay stoppages, overtime (two timeouts in a regular-season period; the rules
  engine has no overtime), and the play clock as state. Delay of game belongs to the penalty
  model. Rule references: NFL Rule 4, Sections 3–7.
- **The empirical policy replays league behaviour.** Choosing tempo and timeouts to maximise
  win probability is the game-tree search's job; it passes its own `ClockDecision`.
