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

1. **Simulated paths reach later possessions sooner.** Game time between possession starts is 15–17 s shorter in simulation, about 6 s.e., and the result repeats in 2024 (11–17 s). The gap is largest for Q1/Q3 seeds (16–25 s in 2025) and smaller for Q2/Q4 seeds (3–12 s). The between-draw standard deviation of the batch means is about 1.9 s, so posterior parameter uncertainty does not explain it. This benchmark measures the path-level gap only; it does not separate the between-play clock from drive length or play mix. The 80% coverage (0.76) is below nominal, which the mean bias alone could produce.
2. **Fourth down: two separate gaps.**
   * Choice: 2025 teams went for it 860 times versus 765 expected from the 2021–24 policy, with the excess concentrated in short-yardage (≤3 yards) strata.
   * Turnover on downs is higher in real 2025 drives (7.3% vs 5.2%). The choice gap and the conversion gaps below both bear on it; this benchmark does not apportion the difference between them.
   * In 2024, policy fit on 2021–23 matched choices (752 observed vs 744 expected), and forced-go conversion matched within 2 points for ≤1, 2–3, 4–6 and 7–10 yards.
   * In 2025 the simulator overstates ≤1-yard conversion (72.6% vs 65.9%, n = 349). At 11+ yards, the simulator understates conversion in both years (2025: 17.7% vs 24.1%, n = 54; 2024: 19.1% vs 25.5%, n = 47).
   * The policy has no time or score inputs, so late-game behaviour is not modelled.
3. **"Other" drive endings are too frequent in simulation** (missed field goals, end of half, safeties: 11.4% vs 7.4%), and field-goal drives are slightly too rare (13.9% vs 16.1%). The benchmark does not break "other" down by cause.
4. **Kickoffs.**
   * In 2024, simulated kickoff starts match (second start after a kickoff 70.3 vs 69.8, coverage 0.75).
   * The standalone kickoff study in `developmental_2024.json` still shows the action/rules baseline (joint log loss 2.062) beating the full endpoint model (2.099).
   * In 2025 the simulator cannot represent the new touchback at the 35. Post-kickoff starts are off by 1.4 yards with 28% coverage, and those rows are reported separately (`*_after_kickoff`). Adding a 2025 kickoff rule era is required before the 2025 holdout can cover kickoffs.
5. **Tries** (2025): extra points 95.8% observed vs 94.8% predicted (n = 1,324); two-point tries 46.2% vs 48.2% (n = 130). Try counts include the postseason.

**Variance.** For every batch statistic, Monte Carlo variance at this size exceeds the parameter component. For example, elapsed time between starts has within-draw variance 4.0 s² against a parameter component of 2.4 s², and the touchdown rate has 1e-4 against 2e-5. The observed-vs-simulated gaps above are an order of magnitude larger than either, so they are structural rather than posterior uncertainty.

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
