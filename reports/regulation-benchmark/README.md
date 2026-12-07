# Consecutive-possession benchmark (#76)

Can the composed transition (scrimmage kernel, penalties, punts, field goals, tries, kickoffs, between-play clock and an empirical play-calling policy) keep playing football after a drive ends? This benchmark seeds the simulator from every eligible real kickoff and compares the **next three possessions** with what actually happened in that game. It never resets simulated state to real data.

The two committed runs are the full-season baselines. The 2025 kickoff-start
comparison below uses a separate chronological split.

| File | Evaluation | Fit data | Seed | Independence |
| --- | --- | --- | --- | --- |
| `holdout_2025.json` | 2025 regular season, 272 games | every component ≤ 2024 (policy and tries refit on 2021–24) | receiving team's first snap after the real kick | **clean, game-disjoint holdout** with 2024 rules for later kickoffs |
| `developmental_2024.json` | 2024 regular season, 272 games | policy and tries refit on 2021–23 | the kickoff itself (kick simulated) | developmental: penalty, punt, kickoff and field-goal models include 2024; kernel and clock were selected on 2024 |
| 2025 kickoff-start comparison (#101) | 2025 regular-season weeks 10–18 | kickoff calibration on weeks 1–9, with a 2024 prior. Other components use the same inputs as the full-season holdout | the kickoff itself (kick simulated) | game-disjoint evaluation within 2025 |

## Reproduce

Inputs: nflverse play-by-play 2021–2025 in `data/raw`, `data/dataset/scrimmage.parquet` (see the repository's data instructions), and `cells.npz`/`conjugate.npz` from the `transition-kernel-2022-23` release in `data/kernel`. Each JSON records the SHA-256 of every input; current upstream files may differ.

```sh
uv sync --locked --python 3.12
uv run python scripts/transition/benchmark_76.py --raw-root data/raw \
  --dataset data/dataset/scrimmage.parquet --kernel-dir data/kernel \
  --season 2025 --fit-seasons 2021 2022 2023 2024 --seed-mode first_snap \
  --draws 10 --batches 4 --output reports/regulation-benchmark/holdout_2025.json   # ~13 min on 4 cores
uv run python scripts/transition/benchmark_76.py --raw-root data/raw \
  --dataset data/dataset/scrimmage.parquet --kernel-dir data/kernel \
  --season 2024 --fit-seasons 2021 2022 2023 --seed-mode kickoff \
  --draws 10 --batches 4 --output reports/regulation-benchmark/developmental_2024.json  # ~16 min
uv run python -m football_transition.kicking.train_kickoff --raw-root data/raw \
  --dynamic-2025 --output src/football_transition/kicking/kickoff_2025_model.json
uv run python scripts/transition/benchmark_76.py --raw-root data/raw \
  --dataset data/dataset/scrimmage.parquet --kernel-dir data/kernel \
  --season 2025 --fit-seasons 2021 2022 2023 2024 --seed-mode kickoff \
  --draws 10 --batches 4 --output /tmp/kickoff-2025-weeks-10-18.json
```

Seeds are deterministic: two identical invocations produce byte-identical JSON. The comparison is not optional. The script exits with an error if the observed cohort is empty or the simulations do not align with it.

## Method

* **Cohort** (`possession_paths.kickoff_cohort`): regular-season, regulation kickoffs from the 35. Every exclusion is counted in `paths.cohort.excluded_kickoffs`. In 2025 the exclusions were 298 kicks with any penalty (including offsetting-penalty no-plays), 47 onside kicks, 22 not from the 35, 22 in overtime, 133 postseason, and 28 with no receiving drive of their own (e.g. a kicking-team recovery).
* **Observed path** (`game_possessions`, `observed_path`): ordered scrimmage possessions from nflverse `fixed_drive`. Tries are not possessions. A punt muff recovered by the punting team continues the same possession. A drive ending in a punt is labelled `punt` even if the return scores, matching `simulate_drive`. The path is censored at the end of the half. Horizon scores are the score at the third possession's first snap, or at the last play of the half.
* **Simulated path** (`simulate_path`): plays the kick (kickoff mode), then drives, tries, kickoffs, period changes and the between-play clock until three possession starts or the end of the half. 40 simulations per seed (10 posterior kernel draws × 4 batches).
* **Comparison** (`compare_paths`):
  * Cohort means and quantiles for continuous metrics: start field position, elapsed game clock between possession starts (quarter-aware), and points for and against over the horizon. Each is also broken down by the seed's quarter.
  * Distributions for the categorical metrics: drive results, censoring, and whether the next start followed a kickoff.
  * Seed-level checks of each observed value against its own seed's simulations:
    * randomized PIT, the observation's rank among itself and its simulations, which should be uniform with mean 0.5 if calibrated
    * coverage of the 80% interval
    * a categorical log score next to the pooled-simulation log score
* **Drive length and timing** in `comparison.timing` uses physical snaps from scrimmage, including kneels, spikes, punts, field goals and live-ball penalties even when the result is nullified. Exclude pre-snap whistles, administration without a snap, tries and kickoffs. For nflverse `no_play` rows, use the live-time labeler's action text, penalty type and timestamps to identify evidence of a snap. Simulated steps use the sampled foul's stage. The original benchmark endpoints are preserved, so a pre-snap foul at a possession start can leave elapsed time before the first counted snap.
  * Use every interval that contributes to the headline elapsed mean on each side, with the same censoring and weighting. For each side, elapsed seconds equal time before the first snap, plus gaps per possession × mean seconds per gap, plus the time from the last snap to the next start. If no snap was counted, assign the entire interval to the first component.
  * Credit drive length at the mean of the two sides' seconds per gap, and credit the seconds-per-gap difference at their mean gaps per possession. Treat the gap after a flagged snap or containing a pre-snap/no-play penalty as penalty-associated. Then classify quarter boundaries separately and classify the remaining gaps by the preceding dead ball's restart (running, ready, snap or unknown). Restart contributions use seconds per **all** gaps so changes in both frequency and duration are counted. The JSON also reports seconds per gap within each restart category. The snap-to-snap intervals include the previous play's live time. The penalty row measures intervals associated with flags, which include any live time and do not identify a pure penalty runoff.
  * The last-snap tail is separated into special teams and other. The special-teams interval starts at the terminating punt or field-goal snap, or at the first subsequent free kick. It ends at the next possession start, so it measures the kick transition interval. The other tail includes the elapsed time on a terminating ordinary snap and any game time before a subsequent free kick.
* **Other endings** in `comparison.other_endings` splits the original Other category into missed field goal (including blocks), safety, half expiration and residual other. Half expiration includes the end of regulation. Field-goal range means a hypothetical attempt of 60 yards or less (the opponent's 42 or closer at the ending spot), using the simulated ending state and the observed final spot estimated from the last row's field position and gain or signed penalty yards on no-play rows and intentional grounding. Report missing or ambiguous spots separately. These are shares of all paths, matching the original drive-result denominator.
* **Variance** (`variance_split`): for batch-level means, within-draw (Monte Carlo) variance versus variance of draw means; `parameter_component` = between − within/batches.
* **Fourth down** (`fourth_down`):
  * Choice: observed go/punt/field-goal counts against the policy's exact expected counts in each distance × field-position stratum.
  * Conversion: every clean observed go attempt is replayed with go forced, 40 times, stratified by distance.

### Penalty clock fit (#99)

The fit uses 2022–23 regular-season and postseason scrimmage flags followed immediately by a clean snap by the same team in the same quarter. The flag description identifies the disposition and, with the existing live-time labels, distinguishes pre-snap whistles from nullified live snaps. A live play's end timestamp supplies the dead-ball wall time, and its timestamp duration is subtracted from the game clock at the snap to estimate the dead-ball game clock. A pre-snap flag uses the time and clock printed on the penalty row. The ready-for-play signal has no timestamp in nflverse, so the wall interval includes both administration and the wait for the snap.

| Disposition | Stage | Intervals | Median wall seconds | Mean game-clock runoff (s) | Ready-restart fit rows |
| --- | --- | ---: | ---: | ---: | ---: |
| Accepted | Live ball | 2,969 | 54.92 | 9.94 | 1,461 |
| Accepted | Pre-snap | 1,458 | 42.31 | 8.43 | 612 |
| Declined | Live ball | 491 | 52.09 | 9.85 | 291 |
| Declined | Pre-snap | 6 | 50.89 | 1.50 | — |
| Offsetting | Live ball | 75 | 76.74 | 8.35 | — |
| Offsetting | Pre-snap | 0 | — | — | — |

A snap restart consumes zero game time. The ready-restart fit uses plays whose clean outcome would allow the clock to run, such as in-bounds gains. It excludes warning-censored intervals and allows two seconds of measurement error above the applicable play-clock limit. The model draws from penalty-specific runoff distributions by tempo when the sample supports them, pooling across tempos otherwise. Accepted fouls normally use a 25-second play clock. Declined fouls keep a 40-second upper bound. [NFL Rule 4-3 and Rule 4-6](https://operations.nfl.com/the-rules/nfl-rulebook/)

The simulator treats a pre-snap whistle as occurring at the attempted snap and uses the clock status immediately before it. After the two-minute warning, a defensive pre-snap foul that stops a running clock uses the default ready-for-play restart and 40-second play clock. The sample has six eligible observations of that exception, so it uses the ordinary ready-restart timing and existing timeout policy. The offense's option to elect a snap restart is outside this model. The sampler generates single fouls and always accepts pre-snap fouls. Offsetting and declined pre-snap rows are descriptive. [NFL Rule 4-7](https://operations.nfl.com/the-rules/nfl-rulebook/)

The simulator still omits 10-second runoffs and untimed downs (#81). Explicitly described 10-second runoffs are excluded from the fit. A penalty restart can reach a warning or end a period through ordinary clock runoff. A live foul sampled on the final tick still leaves the clean play standing and is flagged as unadministered.

Refit the penalty tables with `uv run python -m football_transition.transition.clock --raw-root data/raw --penalty-only`.

## Results (2025 clean holdout)

| Metric | Observed (± s.e.) | Simulated | Seed PIT mean / 80% coverage |
| --- | --- | --- | --- |
| Points for receiving team, 3 possessions | 2.24 ± 0.06 | 2.14 | 0.51 / 0.96 |
| Points against | 2.03 ± 0.06 | 1.87 | 0.52 / 0.97 |
| 2nd start yardline, no kickoff before it | 71.4 ± 0.5 | 72.1 | 0.50 / 0.74 |
| 3rd start yardline, no kickoff before it | 70.6 ± 0.6 | 70.0 | 0.51 / 0.73 |
| Game seconds, 1st → 2nd start | 187.3 ± 2.4 | 175.5 | 0.53 / 0.76 |
| Game seconds, 2nd → 3rd start | 186.4 ± 2.6 | 174.6 | 0.53 / 0.76 |
| Half ends before 3rd possession | 17.1% | 17.1% | |
| 1st drive: TD / FG / punt / turnover | 23.6 / 16.1 / 35.1 / 10.6% | 22.9 / 14.0 / 36.0 / 10.6% | |
| 1st drive: downs / other | 7.3 / 7.4% | 5.2 / 11.3% | |

Seed-matched categorical scores beat the pooled simulated distribution (e.g. second drive result −1.52 vs −1.75 nats), so the simulator carries real information from the seed state into later possessions.

**Findings that need model work (adverse results are kept):**

1. **Simulated paths reach later possessions sooner.** The penalty clock fit reduced the 2025 shortfalls from 16.64 s and 15.26 s to 11.75 s and 11.73 s. The gap remains larger for Q1/Q3 seeds (13–19 s) than for Q2/Q4 seeds (1–7 s). Shorter drives account for 6.88 s of the first gap and 3.93 s of the second. Snap spacing accounts for 3.55 s and 6.56 s, including 0.53 s and 1.66 s from penalty-associated gaps. The kick-to-next-start intervals account for 1.16 s and 1.23 s. The 80% coverage remains below nominal (0.76).
2. **Fourth down: two separate gaps.**
   * Choice: 2025 teams went for it 860 times versus 765 expected from the 2021–24 policy, with the excess concentrated in short-yardage (≤3 yards) strata.
   * Turnover on downs is higher in real 2025 drives (7.3% vs 5.2%). The choice gap and the conversion gaps below both bear on it, and their individual contributions remain unmeasured.
   * In 2024, policy fit on 2021–23 matched choices (752 observed vs 744 expected), and forced-go conversion matched within 2 points for ≤1, 2–3, 4–6 and 7–10 yards.
   * In 2025 the simulator overstates ≤1-yard conversion (72.6% vs 65.9%, n = 349). At 11+ yards, the simulator understates conversion in both years (2025: 17.7% vs 24.1%, n = 54; 2024: 19.1% vs 25.5%, n = 47).
   * The policy has no time or score inputs, so late-game behaviour is not modelled.
3. **"Other" drive endings are too frequent in simulation.** First-drive Other is 11.25% simulated versus 7.40% observed. Drives expiring at the half account for 3.53 points of that 3.85-point excess, including 2.59 points from expiration in field-goal range. Missed or blocked field goals add 0.29 points and safeties add 0.03 points. Made field-goal drives remain less frequent in simulation (14.0% vs 16.1%).
4. **Kickoffs.**
   * In 2024, the second start after a kickoff averages 70.3 yards in simulation versus 69.8 observed, with 74% coverage.
   * The standalone kickoff study in `developmental_2024.json` still shows the action/rules baseline (joint log loss 2.062) beating the full endpoint model (2.099).
   * The full-season 2025 first-snap baseline uses 2024 rules for later kickoffs. Its second possession starts after a kickoff were off by 1.4 yards with 25% coverage. The separate split below evaluates the 2025 rule era.
5. **Tries** (2025): extra points 95.8% observed vs 94.8% predicted (n = 1,324); two-point tries 46.2% vs 48.2% (n = 130). Try counts include the postseason.

**Variance.** At this benchmark size, the 2025 first-to-second elapsed time has within-draw variance of 3.71 s² and a parameter component of 0.89 s². The standard deviation across draw means is 1.35 s, much smaller than the remaining 11.75 s shortfall.

### 2025 kickoff-start comparison (#101)

The kickoff fit uses 1,218 clean, resolved kicks from 135 regular-season games
in weeks 1–9, through November 3. Each kick type gets the equivalent of 20
kicks from the 2024 endpoint distribution, with the deep touchback moved from
the receiving 30 to the 35. A kick that first lands between the goal line and
the 20 and then goes into the end zone for a touchback still comes out to the
20. Short and out-of-bounds kick penalties remain outside the clean-kick fit.
Before the calibration is available for a game date, the model uses the
remapped 2024 distribution.

The simulator selects kickoff rules from the actual game date in weeks 10–18.
The policy and tries are fitted on 2021–24, and the other model artifacts are
the same as in the full-season baseline, including the penalty clock from
#105. The within-season split measures
kickoff performance on games that supplied no kickoff calibration data.

The run used 1,224 kickoff seeds from 137 games and 40 simulations per seed.
Field position is yards to the opponent's goal line. Coverage is the share of
observations inside their seed's central 80% simulated interval, scored where
at least five simulated paths reach the corresponding start. Gaps use the
unrounded means.

| Possession start | Observed starts | Observed mean | Simulated mean | Gap (sim. − obs.) | 80% interval coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| First start from kickoff seed (`start0_yardline`) | 1,220 | 68.49 | 69.60 | +1.11 | 83.8% |
| Second start after a kickoff (`start1_yardline_after_kickoff`) | 467 | 68.44 | 69.77 | +1.34 | 71.8% |
| Third start after a kickoff (`start2_yardline_after_kickoff`) | 415 | 68.71 | 69.82 | +1.11 | 71.2% |

Simulated starts are still 1.1–1.3 yards farther from the goal line on average.
The two later-start rows have coverage below 80%. The full-season baseline and
this run use different games and seed states, so their coverage estimates are
descriptive of each run.

### Drive length and elapsed time

Full #76 reruns compared with the committed pre-#99 runs. The headline shortfall is observed minus simulated game seconds between possession starts.

| Season | Starts | Observed penalty s/gap | Simulated penalty s/gap, before → after | Headline shortfall (s), before → after |
| --- | --- | ---: | ---: | ---: |
| 2025 | 1st → 2nd | 21.70 | 14.24 → 22.32 | 16.64 → 11.75 |
| 2025 | 2nd → 3rd | 22.49 | 14.28 → 22.18 | 15.26 → 11.73 |
| 2024 | 1st → 2nd | 21.16 | 14.40 → 22.34 | 10.97 → 6.98 |
| 2024 | 2nd → 3rd | 21.66 | 14.32 → 22.04 | 16.59 → 12.48 |

Running, ready-for-play, and snap restart means moved by at most 0.07 s per gap across both runs. The 2025 first-to-second quarter-boundary row moved farther from observed, from 18.51 to 18.07 s/gap against 21.93 observed. The 2024 Q2 first-to-second elapsed overshoot grew from 0.33 to 1.97 s. The standalone kickoff, try, and fourth-down results were identical.

Observed / simulated means for intervals that reached the next possession start.

| Season | Starts | Plays per possession | Seconds per snap gap | Last snap to next start (s) | Total elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 1st → 2nd | 7.05 / 6.82 | 29.45 / 28.85 | 9.06 / 7.74 | 187.27 / 175.52 |
| 2025 | 2nd → 3rd | 6.89 / 6.75 | 30.13 / 29.00 | 9.03 / 7.80 | 186.35 / 174.63 |
| 2024 | 1st → 2nd | 7.09 / 6.85 | 28.99 / 28.96 | 7.75 / 7.78 | 184.19 / 177.20 |
| 2024 | 2nd → 3rd | 7.03 / 6.76 | 29.75 / 28.94 | 7.73 / 7.82 | 186.98 / 174.50 |

Contributions below are simulated minus observed game seconds per possession-start interval. Values are rounded for display.

| Season | Starts | Seed quarter | Drive length | Snap spacing | Before first snap | Kick-to-start tail | Other tail | Total gap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 1st → 2nd | All | -6.88 | -3.55 | 0.00 | -1.16 | -0.16 | -11.75 |
| 2025 | 1st → 2nd | 1 | -8.83 | -8.19 | 0.00 | -2.04 | +0.39 | -18.67 |
| 2025 | 1st → 2nd | 2 | -5.32 | -0.95 | 0.00 | -1.15 | +0.09 | -7.33 |
| 2025 | 1st → 2nd | 3 | -7.23 | -7.55 | 0.00 | -1.24 | -0.27 | -16.30 |
| 2025 | 1st → 2nd | 4 | -5.71 | +5.45 | 0.00 | +0.18 | -1.04 | -1.11 |
| 2025 | 2nd → 3rd | All | -3.93 | -6.56 | 0.00 | -1.23 | 0.00 | -11.73 |
| 2025 | 2nd → 3rd | 1 | -7.92 | -9.64 | 0.00 | -1.73 | +0.17 | -19.12 |
| 2025 | 2nd → 3rd | 2 | -3.77 | +3.86 | 0.00 | -1.07 | +0.18 | -0.80 |
| 2025 | 2nd → 3rd | 3 | -2.47 | -9.04 | 0.00 | -1.36 | -0.08 | -12.95 |
| 2025 | 2nd → 3rd | 4 | +0.16 | -6.08 | 0.00 | -0.18 | -0.38 | -6.49 |
| 2024 | 1st → 2nd | All | -6.81 | -0.20 | 0.00 | +0.17 | -0.14 | -6.98 |
| 2024 | 1st → 2nd | 1 | -2.43 | -8.55 | 0.00 | -0.27 | +0.19 | -11.06 |
| 2024 | 1st → 2nd | 2 | -3.34 | +5.39 | 0.00 | -0.11 | +0.04 | +1.97 |
| 2024 | 1st → 2nd | 3 | -9.06 | -3.13 | 0.00 | +0.11 | -0.11 | -12.20 |
| 2024 | 1st → 2nd | 4 | -12.32 | +7.59 | 0.00 | +1.16 | -0.81 | -4.38 |
| 2024 | 2nd → 3rd | All | -7.85 | -4.72 | 0.00 | -0.01 | +0.11 | -12.48 |
| 2024 | 2nd → 3rd | 1 | -12.34 | -8.81 | 0.00 | -0.39 | +0.40 | -21.14 |
| 2024 | 2nd → 3rd | 2 | -7.86 | +5.42 | 0.00 | +0.16 | -0.01 | -2.29 |
| 2024 | 2nd → 3rd | 3 | -7.24 | -5.33 | 0.00 | -0.10 | +0.04 | -12.63 |
| 2024 | 2nd → 3rd | 4 | -1.86 | -7.02 | 0.00 | +0.62 | -0.16 | -8.43 |

The 2025 restart and penalty rows distinguish the observed / simulated seconds per gap in each category from its contribution to the total gap. Each contribution includes changes in frequency and duration.

| Snap-gap category | 1st → 2nd s/gap | 1st → 2nd contribution (s) | 2nd → 3rd s/gap | 2nd → 3rd contribution (s) |
| --- | ---: | ---: | ---: | ---: |
| Running | 36.81 / 36.58 | -1.49 | 37.24 / 36.92 | -3.98 |
| Ready for play | 36.58 / 34.29 | -1.11 | 36.96 / 34.62 | -0.63 |
| Stopped until snap | 5.12 / 4.78 | -0.09 | 5.15 / 4.78 | +0.29 |
| Penalty associated | 21.70 / 22.32 | -0.53 | 22.49 / 22.18 | -1.66 |
| Quarter boundary | 21.93 / 18.07 | -0.31 | 23.73 / 18.81 | -0.56 |
| Unknown restart | 6.00 / — | -0.02 | 8.83 / — | -0.03 |

### Other endings

Observed / simulated percentages of all paths at each drive position.

| Ending | 2025 1st drive | 2025 2nd drive | 2024 1st drive | 2024 2nd drive |
| --- | ---: | ---: | ---: | ---: |
| End of half, in FG range | 0.72% / 3.31% | 1.43% / 3.13% | 0.74% / 2.94% | 1.25% / 3.06% |
| End of half, outside FG range | 4.08% / 5.02% | 5.38% / 4.42% | 4.64% / 5.40% | 5.34% / 4.16% |
| End of half, range unknown | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Missed or blocked FG | 2.61% / 2.89% | 2.48% / 2.59% | 3.47% / 2.81% | 2.42% / 2.50% |
| Safety | 0.00% / 0.03% | 0.17% / 0.65% | 0.00% / 0.02% | 0.31% / 0.58% |
| Residual other | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Total Other | 7.40% / 11.25% | 9.47% / 10.78% | 8.85% / 11.18% | 9.32% / 10.31% |

## Component provenance for the 2025 holdout

| Component | Artifact | Fit | Selected on | Touches 2025? |
| --- | --- | --- | --- | --- |
| Scrimmage kernel | `data/kernel/*.npz` (release `transition-kernel-2022-23`) | 2022–23 | 2024 | no |
| Penalty | `penalty/penalty_model.json` | 2021–24 | 2024 | no |
| Punt | `kicking/punt_model.json` | 2021–24 | — | no |
| Field goal | `kicking/model.json` | 2018–24 | — | no |
| Kickoff | `kicking/kickoff_model.json` | 2021–24 | — | no; baseline uses `dynamic_2024` |
| Between-play clock and policy | `transition/between_play_clock.json` | 2022–23 | 2024 | no |
| Play-calling / 4th-down policy | `EmpiricalPolicy`, refit in-script | 2021–24 | — | no |
| Tries | `TryModel`, refit in-script (packaged counts include 2025 and are replaced) | 2021–24 | — | no |
| FG/kick timing constants | `transition/special_teams.py` | measured on 2021–25 | — | constants are unchanged on 2021–24 (made/blocked medians 4 s / 6 s) |

The full-season baseline uses the fixed prediction date 2025-09-07 to satisfy
the pre-2025 history cutoffs. The separate kickoff-start comparison uses the
games' actual dates and additionally loads the weeks 1–9 kickoff calibration
from `kicking/kickoff_2025_model.json`.

## Limits

Overtime, kick and try penalties, onside-kick decisions, defensive try returns and blocked-kick returns are outside the simulator (#80). The cohort filters apply to the **seed kick** only: seeds with a penalty, onside kick, overtime or postseason are excluded. The same events can still occur later inside an observed path (for example, 23 complete 2025 paths contain a later onside kick), where the simulator cannot reproduce them. Paths cover three possessions within a half, not full games. The empirical policy does not condition on clock or score.
