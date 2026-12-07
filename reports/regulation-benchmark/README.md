# Consecutive-possession benchmark (#76)

Can the composed transition (scrimmage kernel, penalties, punts, field goals, tries, kickoffs, between-play clock and an empirical play-calling policy) keep playing football after a drive ends? This benchmark seeds the simulator from every eligible real kickoff and compares the **next three possessions** with what actually happened in that game. It never resets simulated state to real data.

Two runs are committed:

| File | Evaluation | Fit data | Seed | Independence |
| --- | --- | --- | --- | --- |
| `holdout_2025.json` | 2025 regular season, 272 games | every component ≤ 2024 (policy and tries refit on 2021–24) | receiving team's first snap after the real kick | **clean, game-disjoint holdout**, except that later kickoffs use 2024 kickoff rules (see below) |
| `developmental_2024.json` | 2024 regular season, 272 games | policy and tries refit on 2021–23 | the kickoff itself (kick simulated) | developmental: penalty, punt, kickoff and field-goal models include 2024; kernel and clock were selected on 2024 |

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

## Results (2025 clean holdout)

| Metric | Observed (± s.e.) | Simulated | Seed PIT mean / 80% coverage |
| --- | --- | --- | --- |
| Points for receiving team, 3 possessions | 2.24 ± 0.06 | 2.12 | 0.51 / 0.95 |
| Points against | 2.03 ± 0.06 | 1.85 | 0.52 / 0.97 |
| 2nd start yardline, no kickoff before it | 71.4 ± 0.5 | 72.1 | 0.49 / 0.74 |
| 3rd start yardline, no kickoff before it | 70.6 ± 0.6 | 70.0 | 0.52 / 0.75 |
| Game seconds, 1st → 2nd start | 187.3 ± 2.4 | 170.6 | 0.55 / 0.76 |
| Game seconds, 2nd → 3rd start | 186.4 ± 2.6 | 171.1 | 0.54 / 0.76 |
| Half ends before 3rd possession | 17.1% | 16.9% | |
| 1st drive: TD / FG / punt / turnover | 23.6 / 16.1 / 35.1 / 10.6% | 22.7 / 13.9 / 36.3 / 10.5% | |
| 1st drive: downs / other | 7.3 / 7.4% | 5.2 / 11.4% | |

Seed-matched categorical scores beat the pooled simulated distribution (e.g. second drive result −1.53 vs −1.75 nats), so the simulator carries real information from the seed state into later possessions.

**Findings that need model work (adverse results are kept):**

1. **Simulated paths reach later possessions sooner.** Game time between possession starts is 15–17 s shorter in simulation, about 6 s.e., and the result repeats in 2024 (11–17 s). The gap is largest for Q1/Q3 seeds (16–25 s in 2025) and smaller for Q2/Q4 seeds (3–12 s). The between-draw standard deviation of the batch means is about 1.9 s, so posterior parameter uncertainty does not explain it. After matching the snap count, shorter drives account for 7.41 s of the first gap and 3.53 s of the second. Differences in snap spacing account for 7.92 s and 10.51 s, including 4.83 s and 5.76 s from penalty-associated gaps. The kick-to-next-start intervals account for 1.12 s and 1.19 s. The spacing estimates combine prior live-play time, restart mix, and between-play runoff. The 80% coverage remains below nominal (0.76).
2. **Fourth down: two separate gaps.**
   * Choice: 2025 teams went for it 860 times versus 765 expected from the 2021–24 policy, with the excess concentrated in short-yardage (≤3 yards) strata.
   * Turnover on downs is higher in real 2025 drives (7.3% vs 5.2%). The choice gap and the conversion gaps below both bear on it; this benchmark does not apportion the difference between them.
   * In 2024, policy fit on 2021–23 matched choices (752 observed vs 744 expected), and forced-go conversion matched within 2 points for ≤1, 2–3, 4–6 and 7–10 yards.
   * In 2025 the simulator overstates ≤1-yard conversion (72.6% vs 65.9%, n = 349). At 11+ yards, the simulator understates conversion in both years (2025: 17.7% vs 24.1%, n = 54; 2024: 19.1% vs 25.5%, n = 47).
   * The policy has no time or score inputs, so late-game behaviour is not modelled.
3. **"Other" drive endings are too frequent in simulation.** First-drive Other is 11.38% simulated versus 7.40% observed. Drives expiring at the half account for 3.46 points of that 3.97-point excess, including 2.54 points from expiration in field-goal range. Missed or blocked field goals add 0.45 points and safeties add 0.05 points. Made field-goal drives remain less frequent in simulation (13.9% vs 16.1%).
4. **Kickoffs.**
   * In 2024, simulated kickoff starts match (second start after a kickoff 70.3 vs 69.8, coverage 0.75).
   * The standalone kickoff study in `developmental_2024.json` still shows the action/rules baseline (joint log loss 2.062) beating the full endpoint model (2.099).
   * In 2025 the simulator cannot represent the new touchback at the 35. Post-kickoff starts are off by 1.4 yards with 28% coverage, and those rows are reported separately (`*_after_kickoff`). Adding a 2025 kickoff rule era is required before the 2025 holdout can cover kickoffs.
5. **Tries** (2025): extra points 95.8% observed vs 94.8% predicted (n = 1,324); two-point tries 46.2% vs 48.2% (n = 130). Try counts include the postseason.

**Variance.** For every batch statistic, Monte Carlo variance at this size exceeds the parameter component. For example, elapsed time between starts has within-draw variance 4.0 s² against a parameter component of 2.4 s², and the touchdown rate has 1e-4 against 2e-5. The observed-vs-simulated gaps above are an order of magnitude larger than either, so they are structural rather than posterior uncertainty.

### Drive length and elapsed time

Observed / simulated means for intervals that reached the next possession start.

| Season | Starts | Plays per possession | Seconds per snap gap | Last snap to next start (s) | Total elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 1st → 2nd | 7.05 / 6.79 | 29.45 / 28.11 | 9.06 / 7.75 | 187.27 / 170.63 |
| 2025 | 2nd → 3rd | 6.89 / 6.76 | 30.13 / 28.33 | 9.03 / 7.81 | 186.35 / 171.10 |
| 2024 | 1st → 2nd | 7.09 / 6.85 | 28.99 / 28.26 | 7.75 / 7.77 | 184.19 / 173.22 |
| 2024 | 2nd → 3rd | 7.03 / 6.74 | 29.75 / 28.31 | 7.73 / 7.82 | 186.98 / 170.39 |

Contributions below are simulated minus observed game seconds per possession-start interval. Values are rounded for display.

| Season | Starts | Seed quarter | Drive length | Snap spacing | Before first snap | Kick-to-start tail | Other tail | Total gap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 1st → 2nd | All | -7.41 | -7.92 | 0.00 | -1.12 | -0.19 | -16.64 |
| 2025 | 1st → 2nd | 1 | -9.91 | -13.58 | 0.00 | -2.00 | +0.35 | -25.14 |
| 2025 | 1st → 2nd | 2 | -6.22 | -4.85 | 0.00 | -1.17 | +0.12 | -12.12 |
| 2025 | 1st → 2nd | 3 | -7.02 | -12.97 | 0.00 | -1.13 | -0.33 | -21.45 |
| 2025 | 1st → 2nd | 4 | -6.08 | +3.54 | 0.00 | +0.20 | -1.07 | -3.41 |
| 2025 | 2nd → 3rd | All | -3.53 | -10.51 | 0.00 | -1.19 | -0.03 | -15.26 |
| 2025 | 2nd → 3rd | 1 | -8.12 | -14.97 | 0.00 | -1.68 | +0.12 | -24.65 |
| 2025 | 2nd → 3rd | 2 | -4.28 | +0.46 | 0.00 | -1.04 | +0.18 | -4.68 |
| 2025 | 2nd → 3rd | 3 | -0.96 | -13.90 | 0.00 | -1.34 | -0.07 | -16.27 |
| 2025 | 2nd → 3rd | 4 | +0.88 | -6.40 | 0.00 | -0.11 | -0.47 | -6.10 |
| 2024 | 1st → 2nd | All | -6.64 | -4.35 | 0.00 | +0.16 | -0.14 | -10.97 |
| 2024 | 1st → 2nd | 1 | -1.83 | -13.63 | 0.00 | -0.32 | +0.21 | -15.56 |
| 2024 | 1st → 2nd | 2 | -1.17 | +1.62 | 0.00 | -0.14 | +0.02 | +0.33 |
| 2024 | 1st → 2nd | 3 | -9.49 | -8.14 | 0.00 | +0.12 | -0.12 | -17.64 |
| 2024 | 1st → 2nd | 4 | -13.81 | +5.50 | 0.00 | +1.20 | -0.79 | -7.90 |
| 2024 | 2nd → 3rd | All | -8.25 | -8.44 | 0.00 | -0.03 | +0.13 | -16.59 |
| 2024 | 2nd → 3rd | 1 | -14.09 | -13.55 | 0.00 | -0.40 | +0.41 | -27.63 |
| 2024 | 2nd → 3rd | 2 | -8.40 | +2.60 | 0.00 | +0.18 | +0.01 | -5.61 |
| 2024 | 2nd → 3rd | 3 | -7.07 | -10.24 | 0.00 | -0.13 | +0.07 | -17.38 |
| 2024 | 2nd → 3rd | 4 | -1.12 | -7.58 | 0.00 | +0.57 | -0.13 | -8.26 |

The 2025 restart and penalty rows distinguish the observed / simulated seconds per gap in each category from its contribution to the total gap. Each contribution includes changes in frequency and duration.

| Snap-gap category | 1st → 2nd s/gap | 1st → 2nd contribution (s) | 2nd → 3rd s/gap | 2nd → 3rd contribution (s) |
| --- | ---: | ---: | ---: | ---: |
| Running | 36.81 / 36.56 | -1.56 | 37.24 / 36.95 | -3.95 |
| Ready for play | 36.58 / 34.24 | -1.17 | 36.96 / 34.68 | -0.47 |
| Stopped until snap | 5.12 / 4.77 | -0.08 | 5.15 / 4.77 | +0.28 |
| Penalty associated | 21.70 / 14.24 | -4.83 | 22.49 / 14.28 | -5.76 |
| Quarter boundary | 21.93 / 18.51 | -0.25 | 23.73 / 18.88 | -0.59 |
| Unknown restart | 6.00 / — | -0.02 | 8.83 / — | -0.03 |

### Other endings

Observed / simulated percentages of all paths at each drive position.

| Ending | 2025 1st drive | 2025 2nd drive | 2024 1st drive | 2024 2nd drive |
| --- | ---: | ---: | ---: | ---: |
| End of half, in FG range | 0.72% / 3.25% | 1.43% / 3.10% | 0.74% / 2.97% | 1.25% / 2.98% |
| End of half, outside FG range | 4.08% / 5.01% | 5.38% / 4.34% | 4.64% / 5.34% | 5.34% / 4.23% |
| End of half, range unknown | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Missed or blocked FG | 2.61% / 3.06% | 2.48% / 2.71% | 3.47% / 2.86% | 2.42% / 2.54% |
| Safety | 0.00% / 0.05% | 0.17% / 0.60% | 0.00% / 0.02% | 0.31% / 0.59% |
| Residual other | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Total Other | 7.40% / 11.38% | 9.47% / 10.75% | 8.85% / 11.19% | 9.32% / 10.34% |

## Component provenance for the 2025 holdout

| Component | Artifact | Fit | Selected on | Touches 2025? |
| --- | --- | --- | --- | --- |
| Scrimmage kernel | `data/kernel/*.npz` (release `transition-kernel-2022-23`) | 2022–23 | 2024 | no |
| Penalty | `penalty/penalty_model.json` | 2021–24 | 2024 | no |
| Punt | `kicking/punt_model.json` | 2021–24 | — | no |
| Field goal | `kicking/model.json` | 2018–24 | — | no |
| Kickoff | `kicking/kickoff_model.json` | 2021–24 | — | no; 2025 rules unsupported (`dynamic_2024` era used) |
| Between-play clock and policy | `transition/between_play_clock.json` | 2022–23 | 2024 | no |
| Play-calling / 4th-down policy | `EmpiricalPolicy`, refit in-script | 2021–24 | — | no |
| Tries | `TryModel`, refit in-script (packaged counts include 2025 and are replaced) | 2021–24 | — | no |
| FG/kick timing constants | `transition/special_teams.py` | measured on 2021–25 | — | constants are unchanged on 2021–24 (made/blocked medians 4 s / 6 s) |

`Models.game_date` defaults to 2025-09-07, which is used only to check that a date falls after the models' history cutoff of 2025-02-09.

## Limits

Overtime, kick and try penalties, onside-kick decisions, defensive try returns and blocked-kick returns are outside the simulator (#80). The cohort filters apply to the **seed kick** only: seeds with a penalty, onside kick, overtime or postseason are excluded. The same events can still occur later inside an observed path (for example, 23 complete 2025 paths contain a later onside kick), where the simulator cannot reproduce them. Paths cover three possessions within a half, not full games. The empirical policy does not condition on clock or score.
