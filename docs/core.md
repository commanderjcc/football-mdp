# Shared core for the MDP transition model

`football_transition.core` holds the pieces of PR #9 that the MDP model, its feature
studies (`mdp_optimized`) and the special-teams models (`kicking`) rely on. It does not
depend on the explainable or predictive model families, which stay unmerged on PR #9.

| Module | From PR #9 | Used by |
|---|---|---|
| `rules` | `explainable/mdp.py` (verbatim) | MDP rules: play outcome → next `GameState` |
| `plays` | `explainable/data.py` labels and `prepare_frame` (no dataset CLI) | field position, stadium, team-strength strategies |
| `presnap` | `explainable/presnap.py` personnel parsing (no dataset CLI) | defensive actions, tracking rushers, play-call imputation |
| `chronology` | `predictive/chronology.py` (verbatim) | field position, punts, kickoffs |
| `clock_evidence` | `predictive/timing_v4_data.evidence` | punts |
| `live_time` | new | MDP clock: live-play seconds, clock running at dead ball, `timeout_before` |
| `evaluation` | `explainable/evaluation.py` split and paired bootstrap | stadium, weather, kicking |
| `field_goal` | `explainable/field_goal.MonotoneFieldGoal` | kicking |

[Staged scrimmage penalties](../src/football_transition/penalty/README.md) use
`rules` for game-state updates and `evaluation` for the paired game bootstrap.

Experiment tracking (`digest`, `write_json`, `Run`) is `football_transition.tracking`, already on `main`.

## Clock contract

The MDP transition model predicts only game-clock time from snap to dead ball, plus
whether the clock is still running when the ball is dead. Time between the dead ball and
the next snap is a separate model. `clock_evidence` labels snap-to-dead time only where
play-by-play identifies it: plays whose outcome stops the clock. On running-clock plays
the next-record clock difference includes between-play runoff, so those rows stay
unlabeled.

`live_time` labels every clean scrimmage snap from 2022 on with
`end_clock_time - time_of_day`, the NGS snap and end-of-play marks, which exclude
between-play runoff. It also gives the Rule 4 clock state at the dead ball
(`snap`, `ready` or `running`) and whether a charged timeout preceded the snap.
The validation and the plays it excludes are in
[`reports/live-play-timing/results.md`](../reports/live-play-timing/results.md).
