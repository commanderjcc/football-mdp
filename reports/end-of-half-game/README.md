# What does equilibrium coaching look like at the end of Q2 and Q4?

**Question.** Treat the last two minutes of a half as a game between two head coaches, each trying to win. What do equilibrium strategies look like, and how much do they gain over how NFL coaches actually behave?

**Approach.** This follows Melville, Mott, Grimsman and Archibald, *An Extensive Investigation of Strategies in Baseball* (MIT Sloan SSAC 2025). That paper models a game as a zero-sum stochastic game between managers, notes that it cannot be solved exactly, and builds several "AI managers" that approximate it. It then ranks them in a tournament of simulated games. This report does the same for the end of an NFL half. The simulator is the one shipped in this repository (kernel, penalties, special teams, tries and the between-play clock).

**Answer (2024 situations, full simulator, 2025 kickoff rules).** Equilibrium coaching gains about **4–7 percentage points of win probability** over replayed NFL behaviour. In Q2 the gain is measured on win probability at halftime. Solving the whole possession beats a one-snap lookahead in Q2. In Q4 the two cannot be told apart. The headline gain survives removing Prevent from the solver's defense. The strategy maps below show *how* the solver plays differently. A trailing two-minute drill throws short and then deep. The trailing offense hurries and saves its timeouts for the last 30–40 s. A trailing defense calls timeouts at once when the offense leads. A tied team attacks before halftime only from near midfield with 20–60 s left. A team that must score twice kicks onside when it has no timeouts. Relative to real coaches, the solver throws more screens before the half, throws deep more in Q4, spikes, and goes for two.

Everything here is conditional on the shipped transition model and on the win-probability leaf. Both are conjectures, and the next sections list the tests each has survived.

## The game

| Paper (baseball) | Here (football) |
| --- | --- |
| Players: home manager, away manager, chance | Two head coaches; chance is the shipped simulator (`transition.step`, `BetweenPlayClock.advance`) |
| Choice nodes alternate (batter, then pitcher) | Each snap is a **simultaneous** matrix game: offense run / screen / short / deep vs defense Prevent / aggressive / balanced man / balanced zone. Kneel, spike, field goal and punt are offense rows the defense call cannot change |
| Pinch hitters, relievers, intentional walks | Tempo (hurry, normal, drain) and timeouts at each running-clock dead ball (offense decides first, then the defense); extra point or two-point try; regular or onside kickoff |
| Utility: 1 if the home team wins | Q4: 1 for a win, ½ for a tie (overtime is out of scope), 0 for a loss. Q2: the leaf's win probability at the second-half kickoff |
| Lindsey's table HiW(l) | `game/value.py`: a win-probability model fit on 2021–24 play-by-play |
| (rules of the season) | Kickoffs follow the rules in force on the models' game date (the 2025 dynamic kickoff, #104), in both the simulator and the solver |

Penalties stay in the simulator. None of the solvers plan for them, so the tournament measures what ignoring them costs.

## AI coaches

| Coach | Paper analogue | How it decides |
| --- | --- | --- |
| **Empirical** | real managers | `EmpiricalPolicy` (observed calls and 4th-down choices by down, distance and field position) and `EmpiricalClockPolicy` (observed tempo and timeouts by clock, margin and timeouts left). It kneels out the clock when the remaining kneels outlast the defense's timeouts. It always kicks the extra point and never kicks onside |
| **Lindsey** | Lindsey strategy | One-snap lookahead. It scores the next snap, after the clock decision, with the leaf, and solves the resulting matrix game |
| **Possession solver** | pseudo-full-game manager | Exact backward induction over the current possession. Inside a possession the margin is fixed and every score or turnover ends it, so the state is just (clock second, yardline, down, distance, both teams' timeouts): 127k states per second × 121 seconds. Possession ends (try, kickoff, punt, turnover, field goal, end of half) are scored with the leaf; this is the paper's chance node for "the other half-inning" |

**Handling any number of yards.** The kernel's gain laws are categorical on an integer-yard grid, so the solver integrates them exactly instead of sampling. This covers every gain, first down, touchdown and safety tail, sack, interception and lost-fumble return, out-of-bounds clock stop and live-time law. The approximations are elsewhere:

- the clock moves on a 1-second grid, with each duration split between its floor and ceiling so the mean is preserved;
- yards to go are capped at 20;
- margins beyond ±16 (Q4) or ±14 (Q2) are planned as ±16 or ±14;
- kick-return and coverage touchdowns (under 1% of kicks) are scored with the leaf at a typical next start;
- the leaf never reaches 0 or 1. A new possession is therefore worth at least what four kneels guarantee the team with the ball: the probability they run out the clock times the end-of-half value. That probability is a lower bound on the simulator's, checked against simulated kneels (`Continuation.kneel_out`). Without this floor, the solver preferred a turnover on downs to a leader who could kneel, because the leaf still gave the trailing team a few percent.

Each snap's matrix game is solved exactly (Shapley–Snow kernels, `game/matrix.py`). Every solved table is reused across games. All 182 tables (2 coaches × Q4 margins −16..16 and Q2 margins −14..14 × who receives the second-half kickoff) take about 4 CPU-hours to compute.

## Tournament

Scenarios are the first scrimmage snap with two minutes or less left in Q2 or Q4 of each 2024 regular-season game. Q4 margins are within ±16 and Q2 margins within ±14 (240 Q2 and 193 Q4 situations). Then 100 per quarter are sampled (150 for the no-Prevent run, a separate draw). Each pairing plays every scenario 4 times from **both seats**, with the same seed for both seats. Coach X's score is ½[U_A(X as A) + 1 − U_A(Y as A)], where U_A is team A's end-of-half win probability. Above 0.500, X did better from identical situations. Intervals are 95% bootstrap intervals over scenarios. All 4,800 games completed, none unsupported.

| X vs Y | Q2 score [95% CI] | Q4 score [95% CI] |
| --- | --- | --- |
| Possession solver vs Empirical | **0.540** [0.533, 0.549] | **0.566** [0.545, 0.588] |
| Lindsey vs Empirical | 0.520 [0.513, 0.527] | 0.554 [0.532, 0.575] |
| Possession solver vs Lindsey | 0.517 [0.509, 0.524] | 0.506 [0.487, 0.526] |
| *No-Prevent solver vs Empirical (150 scenarios, 2 reps)* | 0.542 [0.533, 0.551] | 0.595 [0.568, 0.623] |

A score of 0.55 means that, from the same real situation, swapping in the solver for one team moves that team's end-of-half win probability by about 5 points on average, counting both seats.

As in the paper, deeper solving beats the depth-1 Lindsey baseline (Q2). Both approximations beat real behaviour by a wide margin. Here the gap between the two AI coaches is small: the paper's pseudo-full and half-game managers split 50.2–49.8, and possession solver vs Lindsey in Q4 here is 50.6.

## What equilibrium coaching does differently

All maps come from the possession solver's tables (`strategy_maps.json`). Choices whose values differ by less than about 0.1–0.3 points are effectively ties. Where a map flips back and forth from one second to the next, read it as a tie, not a rule.

**Two-minute drill** (`drill_mixtures.png`). Q4, down 3, 1st & 10 at the own 25, timeouts 2–3. The offense throws short until about 1:15, then deep (win probability 30.8% from 2:00). The equilibrium defense is Prevent throughout, which is the kernel artifact discussed below. Without Prevent, the offense's plan barely changes, the defense plays balanced man, and the offense's value rises to 32.9%. Tied in Q2 at the own 25 with 2:00 left, the possession is worth 50.06%: almost nothing to gain. The solver screens early, runs from about 1:20 to let the half end, and kneels in the last 10 s.

![Two-minute drill mixtures](drill_mixtures.png)

**Field goals, spikes and kneels** (`kick_and_kneel_maps.png`).
- Q4, down 3, 3rd down, no timeouts: with about 20 s or less left, the offense stops calling plays inside field-goal range and either kicks at once or spikes to kick on 4th down. The two are within 0.25 points of each other, so the stripes are ties.
- Tied in Q2 on 2nd down, the same switch comes only in the last 6 s.
- The right panel shows what a tied Q2 team gains by attacking instead of kneeling (1st & 10, timeouts 3–3). It peaks at 3.2 points near midfield with 20–30 s left. It is under 0.1 point in 18% of cells, mostly with less than 15 s left or deep in the team's own territory. There, kneeling costs nothing.

![Kick and kneel maps](kick_and_kneel_maps.png)

**Clock** (`clock_choices.png`). A running-clock dead ball at 2nd & 6 at the 50, timeouts 2–2, Q4.
- A trailing offense hurries. It calls its own timeouts only inside about 40 s (down 4 or more) or about 30 s (down 1–3).
- When the offense leads, the trailing defense stops the clock with a timeout at once. The exception is a defense down 5–8 with 15–45 s left, which lets the clock run (the offense drains it) and saves its timeouts for its own drive.
- The stripe of offense timeouts at 1:50 is a 0.1-point tie.

![Clock choices](clock_choices.png)

**Kickoffs** (`onside_gain` in the JSON; receiving team has 3 timeouts). A team trailing by 1–4 with no timeouts kicks onside for the rest of the half. A deep kick would let the receiver kneel out, and the onside kick is worth up to 4.1 points more at −1. With all three timeouts it kicks deep at −1 to −4 (an onside kick costs up to 4.4 points at −1). At −5 to −8 the two choices are within 0.4 points.

**Tries** (`two_point_gain`; Q4, timeouts 2–2, extra point 95.0%, two-point 47.9%). Going for two is right down 8 (worth up to 24 points) and down 4, and wrong up 1 (worth −3.9) or 2 after the score. Elsewhere the choice is driven by how the leaf separates adjacent margins, and that separation is not trustworthy. With 1:00 left and the opponent at its own 35, the leaf puts a 1-point lead at 46.7%, a 2-point lead at 69.2% and a 3-point lead at 73.4%. Football logic says the larger jump should be from 2 to 3 points, because a field goal beats a 1- or 2-point lead and only ties a 3-point lead. That is why the map says "kick" down 5. Read the try map as a property of the leaf; the tournament scores the tries in the full simulator.

**Decisions per half in the tournament** (`behaviour_per_half`; per team-half, counting both seats):

| | Q2 empirical | Q2 possession solver | Q4 empirical | Q4 possession solver |
| --- | --- | --- | --- | --- |
| Screens | 0.17 | 0.93 | 0.17 | 0.21 |
| Deep passes | 0.73 | 1.01 | 0.64 | 1.22 |
| Runs | 1.45 | 1.09 | 1.22 | 1.04 |
| Kneels | 0.47 | 0.13 | 0.59 | 0.71 |
| Spikes | 0 | 0.29 | 0 | 0.17 |
| Hurry-up dead balls | 0.68 | 1.12 | 0.71 | 0.73 |
| Timeouts | 0.91 | 0.70 | 0.72 | 0.67 |
| Two-point tries | 0 | 0.13 | 0 | 0.09 |
| Onside kicks | 0 | 0.01 | 0 | 0.05 |

The empirical coach never spikes, goes for two or kicks onside: its policies have no such actions.

## Tests the conjectures have survived (and where they are weakest)

**Win-probability leaf.** Fit on 2021–24 regular-season snaps (158,717) and scored on the untouched 2025 season (38,770 snaps):

| | log loss | Brier |
| --- | --- | --- |
| 2025, all snaps | 0.5044 | 0.1706 |
| 2025, final two minutes of a half | 0.4085 | 0.1367 |
| nflverse `wp` (no spread) on the same 2025 snaps | 0.5010 / 0.4134 late | 0.1689 / 0.1366 late |

The leaf is as good as nflverse's model and slightly better in the final two minutes, which is where it is used. Its weakest point is how it separates adjacent margins late in Q4 (see Tries above). The solver uses that separation at every possession end. Its calibration by decile is in `win_probability.json`. Monotone constraints encode what can never reverse: more lead, field position or own timeouts never hurt, opponent timeouts never help, and an earlier down or shorter distance never hurts. The down constraint was added after a test failed. Without it, the one-snap coach spiked away downs at 1st-and-goal, because the unconstrained fit barely separated 1st from 2nd down inside the 10. With it, the holdout score improved slightly (log loss 0.5048 → 0.5044).

**Planning model vs simulator.** The solver never sees penalties, plans on a 1-second clock and caps distance at 20. All three are tested at once by the tournament, which runs the full simulator. Despite them, the solver beats real behaviour from every quarter and seat. Planned timeout delays were checked directly against the simulator's conditional draw (test `test_timeout_delay_is_conditioned_below_the_boundary`).

**Prevent.** The shipped kernel makes Prevent nearly dominant for the defense in two-minute situations, so equilibrium defenses call it almost every snap. #106 and #108 show the Prevent cells rest on about 0.8% of snaps and are label-dependent. The no-Prevent row shows the offense-side gain does not depend on them. Defensive call mixtures below should still be read as "what the model's Prevent estimate implies", not advice.

**Not tested here.**

- Whether real coaches who play closer to the solver win more often. That would be the paper's Section 3 validation, and it needs mapping observed tempo and timeout decisions to the action set.
- Posterior uncertainty in the decisions. #108 does this for one-play games; repeating it per possession means solving the tables at many kernel draws.
- Overtime. A Q4 tie scores ½.
- Solving the opponent's next possession instead of scoring it with the leaf. That would remove both the kneel floor and the try-map artifact.

## Reproduce

```sh
uv run python scripts/game/fit_win_probability.py                   # leaf + win_probability.json (~15 s)
OMP_NUM_THREADS=1 uv run python scripts/game/tournament.py \
    --season 2024 --scenarios 100 --reps 4 --workers 6              # tables (~45 min on 6 workers, cached) + 4,800 games
OMP_NUM_THREADS=1 uv run python scripts/game/tournament.py --no-prevent --pairs "possession|empirical" \
    --reps 2 --workers 6 --output reports/end-of-half-game/tournament-no-prevent
OMP_NUM_THREADS=1 uv run --with matplotlib python scripts/game/strategy_maps.py
```

Solved tables are cached as half-precision snap values under `data/game/tables/<fingerprint>/` (about 30 MB each; Git-ignored). The fingerprint covers the kernel parameters, the leaf, the planning code and the models' context. On this VM, scikit-learn's histogram trees must run with one OpenMP thread (`value.py` pins it), or they run about 100 times slower.

Files: `tournament/` and `tournament-no-prevent/` (`summary.json`, every game in `games.jsonl`, `scenarios.csv`), `strategy_maps.json` and figures, `win_probability.json`.
