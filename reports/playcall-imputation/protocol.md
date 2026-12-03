# Protocol: probabilistic play-call labels for seasons without BDB charting (issue #22, option 2)

The [matchup and provider audit](matchup-provider-audit.md) describes the current joint scoring, defense tier by season, and exported Prevent probabilities.

> **2026-12-02** · This change collapsed the five offensive actions to `run`, `screen`, `short_pass`, and `long_pass` (deep pass). Legacy five-class models yield `p_run` by summing `p_interior_run` and `p_outside_run`. Current BDB exports use `run` for fitting and retain nullable `run_direction` and `run_design` as research attributes. The recorded design and results below use the original five classes. [PR #53](https://github.com/commanderjcc/test-football-model/pull/53)

Written before any model was fit or any holdout play was scored.

## Question

Play-call labels exist only for the 2025 Big Data Bowl sample (2022 weeks 1–9, 136 games). Can fields that exist every season estimate those labels well enough to give 2021–2024 plays a probability over each side's actions?

## Labels (targets)

Per-play labels are exported by running the labelers from temporary checkouts of the open label branches, with `scripts/mdp_optimized/export_bdb_playcall_labels.py`. The label code is not merged into this branch.

- Defense, 4 actions (prevent, aggressive, balanced_man, balanced_zone): PR #23 head `6efea521c979e55c338df1efc67d5f3200dbbb52`, tracking-settled actions.
- Offense, 5 actions (interior_run, outside_run, screen, short_pass, long_pass): PR #24 head `fd81feb217808c95a2482853cd31ba199a9b0d32`, composed from that PR's stated decisions. Runs use BDB run location, screens FTN, other throws and sacks tracked receiver depth, RPOs their post-snap result, and non-screen scrambles skill-player depth.

Plays whose label is unknown are not training or scoring rows. Their counts are reported.

## Inputs

Only fields present in every season 2021–2024 are used, from nflverse play-by-play and participation, plus FTN charting for 2022–2024. Before modeling, the fields are put on 2022's footing:

- Empty strings count as missing.
- NGS pass rushers are kept only on dropbacks. NGS supplies them on runs in 2023–2024 but not in 2022.
- Categorical values unseen in development weeks are missing.

Three input tiers are fixed now:

| Tier | Inputs | Use |
| --- | --- | --- |
| `design_ftn` | Game state (down, distance, field position, quarter, half clock, score margin, goal to go, shotgun, no huddle). Dropback flag. Offense personnel counts and formation. Defense DB count, box count, box minus OL and TE, NGS pass rushers, NGS man/zone and coverage type. FTN play action, screen, RPO, motion, QB sneak, blitzers, pass rushers, box, backfield count and QB location. | Primary model for 2022–2024 |
| `design` | `design_ftn` without FTN | Model for 2021, which has no FTN charting |
| `outcome_ftn` | `design_ftn` plus sack, scramble, pass attempt, pass length, air yards, run location, run gap and the targeted route | Diagnostic only, never applied |

### Which inputs a transition model can accept

The labels feed a transition model that predicts each play's outcome (yards, sack, turnover, clock) from the two actions and the state. An imputed label built from the outcome would carry that outcome into the model. The model would then learn that the action "causes" a result it was partly defined by. Sacks, scrambles, air yards, pass length, run gap or location, pass attempts and the targeted route record what happened after the snap. The targeted route exists only when a throw happened, so it also reveals "no sack". These fields are therefore excluded from the applied tiers.

The design tiers keep the dropback flag and the post-snap defensive descriptors (NGS rushers, man/zone, coverage type, FTN blitzers). They describe what each side did, not the result. The dropback flag is the offense's run/pass family and does not separate sacks or scrambles from throws.

The BDB labels themselves also leak outcome information, so excluding outcome inputs does not remove all leakage. Run direction is where the runner went. Short/long uses receiver depth when the ball crosses the line, and on sacks and scrambles the depth at the sack or scramble. RPOs are labeled by what happened. Defensive rushers and PFF man/zone are charted after the snap. The design tiers learn these labels without seeing the outcome fields, so the imputed probabilities blur that leakage but do not remove it. The `outcome_ftn` diagnostic measures how much the labels lean on outcome fields.

## Model

Each side and tier gets its own scikit-learn `HistGradientBoostingClassifier` (multinomial) with native missing values and categories. Its settings are fixed: learning rate 0.05, 15 leaf nodes, 40 minimum samples per leaf, L2 1.0, no early stopping and random state 0. The number of boosting iterations is chosen from {50, 100, 200, 400} by 5-fold game-grouped cross-validated log loss on development weeks 1–6 only. There is no post-hoc recalibration.

The baseline is the development class frequencies (base rate).

## Holdout scoring (weeks 7–9, scored once)

For each side and tier: mean log loss, accuracy of the most likely action, multiclass Brier score and top-label expected calibration error (ECE, 10 equal-width confidence bins). A reliability table and per-action predicted vs observed shares are also reported. Intervals resample the 42 holdout games, with 2,000 replicates and seed 22. The same draws are used for model and baseline.

## Decision rule

A design-tier model is accepted for its seasons (`design_ftn` for 2022–2024, `design` for 2021) only if both hold on the holdout:

1. The 95% game-bootstrap interval of the log-loss improvement over the base rate is entirely above zero.
2. Top-label ECE is at most 0.05.

A model that fails gets no imputed labels for its seasons. Those plays keep "unknown" and the report says so. `outcome_ftn` is not eligible, whatever it scores.

## Application to 2021–2024

Accepted models label every clean nflverse snap in the 2021–2024 regular and postseasons. A clean snap is a run or pass play type with no penalty flag, deleted or aborted play, kneel, spike, two-point try, PAT, kickoff, punt or field goal attempt. 2025 data is never read. Per-play probabilities stay in the ignored `data/` directory. The report gives, per season, games, plays, input availability, the mean predicted probability of each action, and the most-likely-action mix. Each is compared with the labeled BDB mix. A season whose mean predicted share of any action differs from the BDB labeled share by more than 10 points is flagged as shifted. That flag is descriptive and does not change the decision.

## Known limits, stated in advance

- One season's first nine weeks train every model. Later seasons may differ in play calling and in how NGS charts coverage.
- Each side is imputed separately. Treating the two probabilities as independent ignores correlated errors within a play.
- Unknown BDB labels are dropped, so training rows are not a random sample of snaps.
