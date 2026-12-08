# Transition model poster study guide

[Poster (PDF)](poster.pdf) · [Model and data](#model-and-data) · [Evidence and limits](#evidence-and-limits) · [Conjecture and criticism](#conjecture-and-criticism) · [Practice questions](#practice-questions) · [Sources](#sources)

## Rehearsal

### 30-second pitch

> To compare play calls at the end of a half, I built a model that predicts what happens next and how much time runs off. The rules handle the game state. A Bayesian model predicts play outcomes using inferred calls from both teams. On held-out data, the defensive labels add little predictive power. In four one-play tests, the offense's strategy holds up across posterior draws, but the defense's choice is sensitive, especially when Prevent is available.

### Two-minute poster walkthrough

Follow the five columns from left to right. Allow about 20 seconds per column.

1. **Problem Statement and Data.** To compare calls late in the half, I need to predict the next state and clock runoff for each offense–defense call pair. The dataset has 172,696 NFL snaps from 2021–25. I fit the scrimmage model on 2022–23, validated on 2024 and tested on 2025.
2. **Features and Yardage Model.** I assign each snap probabilities over the possible calls. Field position was the only candidate feature I kept. The model predicts the type of outcome first, then yards for an ordinary play. Sparse call pairs borrow strength from better-observed plays.
3. **Model Priors and Identifiability.** When I change priors and labels, deep passes still gain 10 or more yards more often than short passes on ordinary plays against Prevent at midfield. The apparent advantage of running against Prevent remains uncertain. In simulations with known calls, soft labels recover only 53–76% of the defense contrasts.
4. **Downstream Application and Calibration.** Across four one-play games, the offense gives up about 1.6 percentage points or less in 95% of draws by sticking to its reference strategy. The defense can lose more. In the final two minutes, the model predicts too few incompletions and, in Q2, too few out-of-bounds plays among ordinary plays.
5. **Prevent Coverage, Components and Conclusions.** Prevent accounts for just 579 weighted training snaps, and offenses already play differently late in a half. Rules and simpler fits handle most other transitions. My takeaway is to plan across posterior draws and restrict Prevent to situations represented in the data.

Point to the code QR in the top-right corner for the repository and reproduction guide.

## Model and data

### What a transition predicts

The state includes down, distance, field position, score, clock, timeouts and possession. On a scrimmage snap the offense picks **run, screen, short pass or deep pass**. The defense picks **Prevent, aggressive, balanced man or balanced zone**. The model predicts the next state and the time that elapses.

The scrimmage pipeline checks for a pre-snap foul, samples the play outcome from the **kernel**, checks for a live foul, applies the rules, then samples between-play clock runoff. A pre-snap foul replaces the play and uses zero live seconds. For a live foul, the non-offending team chooses the better result by score, possession, first down, then yards. The kernel is fit on penalty-free plays. Special teams have separate transitions.

The kernel sees the two calls and the field band. Down, distance, score and clock enter through the solver's choice of calls and through the rules. This design lets the solver ask what the fitted model predicts for a call outside its usual situation. Those predictions are associations under retrospective labels. The final-two-minute calibration check shows where leaving situation out can matter.

### How the calls are labelled

The dataset covers 1,424 games. FTN charting, Big Data Bowl tracking with PFF coverage, Next Gen Stats (NGS) and 40 film-reviewed plays provide partial evidence. A **soft label** is a probability distribution over calls for one snap.

- **Offense.** Designed runs include run-pass options. Screens use FTN flags or imputed probabilities. Short and deep use a latent first-read depth model with a 15-yard cutoff. Uncharted sacks and scrambles use timing to distinguish short (before 2.5 seconds) from deep. Realized air yards and time to the quarterback event inform these labels, so part of the measured offense gain comes from outcome information.
- **Defense.** A boosted-tree imputer uses inputs such as personnel, box count and NGS coverage where PFF coverage and tracking are unavailable. With FTN inputs, its log loss on held-out 2022 Big Data Bowl weeks 7–9 was 0.353 versus 0.958 for the base rate, with 85.8% accuracy. Prevent uses a separate detector.
- **Why drop 2021 from the kernel fit?** It lacks FTN charting and live-time labels, so its screen, depth and sack/scramble labels differ. Excluding 2021 improved the 2024 log score by 0.0099 nats per snap (95% interval [0.0089, 0.0108]).

### Why field position stayed

These 2024 holdout studies used different controls, cohorts and targets. Compare the direction and rough scale of their results. Negative changes in log loss are improvements.

| Candidate | Change in log loss (nats/snap) | Decision |
|---|---:|---|
| Field position | −0.131 [−0.136, −0.125] | Keep |
| Team strength (yards-per-play ridge) | −0.0015 | Drop the small gain |
| Stadium | +0.0019 [+0.0010, +0.0028] | Drop |
| Snap-time weather (airport wind and rain) | +0.0017 [+0.0007, +0.0027] | Drop |

The poster's retention threshold was a 0.02-nat improvement per snap. Post-snap routes, pressure and coverage are unavailable at decision time.

### How the kernel fits outcomes

- **Outcome and yards.** A five-way model predicts ordinary play (run, completion or scramble), incompletion, sack, interception or lost fumble. Ordinary gains use 17 bins, with finer bins near zero. Sack depth uses five bins.
- **Partial pooling.** The hierarchical Bayesian ANOVA includes a baseline, offense and defense effects, offense × defense and offense × field interactions, and a field effect. Effect scales have half-normal priors and are learned from the data. A random-walk prior connects adjacent field bands. There are 16 call pairs across seven bands, for 112 cells.
- **Goal-line censoring.** From five yards out, any latent gain of at least five is a touchdown. Long gains are observed only as reaching the goal line, so touchdown probability comes from the tail of the yardage distribution. It varies by yard within a band and can jump across bands. For short against zone it is 3.97% at the opponent's 20 and 4.59% at the 21.
- **Timing and returns.** Out-of-bounds, log live-play seconds and turnover return yards use partially pooled conjugate models, which yield direct posterior calculations.
- **Soft-label fit.** A snap contributes a weighted log likelihood across call pairs, using the product of its offense and defense weights for each pair. Weighted counts make the fit small enough for the No-U-Turn Sampler (NUTS). Four chains produced 4,000 draws with no divergences. R̂ was at most 1.009 except in the two goal-line bands, where it reached 1.07.

## Evidence and limits

### Held-out prediction

Log score is the average natural log of the probability the model assigned to the observed outcome. Higher is better. On 2024 data, field position alone scored −2.613 nats per snap. Adding offense improved it by 0.293, and adding defense improved it by another 0.004. The corresponding gains in 2025 were 0.259 and 0.005. The offense gains measure the informativeness of retrospective labels.

One-snap calibration uses the actual held-out snaps' soft labels and field position, with no simulated policy. The table shows **observed minus predicted**, in percentage points (pp). Brackets give 95% game-bootstrap confidence intervals where shown.

| Final two minutes | 2024 | 2025 |
|---|---:|---:|
| Q2 incompletions | +1.9 [0.2, 3.5] | +2.7 [1.1, 4.3] |
| Q4 incompletions | +2.2 | +3.6 |
| Q2 out of bounds, among observed ordinary plays | +3.0 [1.3, 4.8] | +1.6 [−0.5, 3.6] |

Both misses can make the simulated clock stop too seldom. In three-possession simulations seeded from real 2025 kickoffs, later possessions start about 12 seconds early after the penalty-clock fit, down from 15–17 seconds early in the baseline. The benchmark's play-calling policy omits clock and score. In the separate 2024 drive check, touchdown-rate spread across draws (0.009) was close to simulation noise within a draw (0.008), with 3,038 drives per draw.

### What the data identify

| Question | Result |
|---|---|
| Which parameters can the likelihood distinguish? | The ANOVA has 800 potentially identifiable directions out of 1,200 parameters. The other 400 can change without changing the likelihood. The fitted kernel's Fisher information has numerical rank 779. In the two bands nearest the goal line, 21 long-gain directions collapse because the data identify only their combined touchdown mass. |
| Which cell probabilities did the data constrain? | At midfield, posterior standard deviations are 0.05–13% of prior standard deviations. Prevent and screen cells contract least. |
| How much do soft labels blur defense effects? | The recovery simulation preserves 53–76% of the tested defense contrasts. It assumes calibrated weights and that, given the true call, the outcome is independent of the evidence used to label it. These assumptions leave the direction of bias on real plays unresolved. |

**Mixing matrix.** Let $w_{ic}$ be snap $i$'s weight on call cell $c$. Under those assumptions, the weighted estimate mixes true cell values $\theta_{c'}$ in expectation.

$$
E[\hat{\theta}_c] = \sum_{c'} M_{cc'}\,\theta_{c'},
\qquad M_{cc'} = \frac{\sum_i w_{ic}w_{ic'}}{\sum_i w_{ic}}.
$$

The diagonal measures how much evidence stays in its own cell. The condition number was 1.6 for charted defense and 9.4 for imputed defense. Imputed balanced-man cells retained 20–48% of their own evidence. Inverting the matrix would amplify noise.

**Recovery check.** Simulate outcomes with sampled calls, then refit once with those calls and once with the soft labels. A slope of 1 means full recovery.

| Defense contrast | True calls | Soft labels | Predicted by mixing matrix |
|---|---:|---:|---:|
| Incompletion | 1.01 | 0.53 | 0.56 |
| Sack | 0.93 | 0.75 | 0.80 |
| Interception | 0.99 | 0.74 | 0.74 |
| Gain ≥10 yards given an ordinary play | 1.01 | 0.76 | 0.81 |

The recovery test concerns defense contrasts. The offense depth labels use realized air yards, which can violate the independence assumption. Fisher rank concerns the parameterization and censoring. It does not test whether the latent calls were recovered.

### Why Prevent is hard to estimate

Prevent is a late-half shell with deep safeties, a light box and typically a three- or four-man rush. It trades short gains for protection against big plays. The detector requires both an alignment signal and a game situation. The window is the final 120 seconds of Q2 from at least 35 yards out, or the final 120 seconds of Q4 from at least 25 yards out with the defense leading.

- **Sparse.** The fit uses 579 weighted Prevent snaps (0.83%). Fourteen of 28 offense × field cells are empty, including every cell inside the opponent's 20. Only 36 weighted runs support the run cells. Estimates in empty cells come from pooling and priors.
- **Disputed.** Film agreement is 82% precision and 74% recall on 40 selected plays. Film informed the thresholds. Precision against NGS 2021 is 23% and against PFF 2022 is 16%. Charting can miss Prevent, so measured precision can understate actual precision if chart positives are correct.
- **Confounded with the situation.** On 2022–23 short passes at matched field position, out-of-bounds rates are 6.0 pp higher inside the window even without Prevent. Within that window, Prevent labels are associated with 8.1 pp fewer out-of-bounds plays and 8.2 pp more incompletions. The incompletion contrast varies by season. These comparisons cannot isolate the coverage effect from the offense's response.
- **Wide intervals.** For midfield short passes, the 90% interval for incompletion is 8.3 pp wide against Prevent and 1.6 pp against balanced zone. Those widths are conditional on the fitted model and labels.

### What changes the call?

For each of 4,000 posterior draws, the study solves a 4 × 4 zero-sum game for one play. The reference strategy solves the posterior-mean **payoff matrix**. A flip means either side's equilibrium support (the calls played with positive probability) or a best response differs from the reference. The games omit continuation value, future downs, timeouts and score.

| Situation | Payoff | Reference offense / defense | Median value [90% credible interval] | Draws with a flip |
|---|---|---|---|---:|
| 3rd & 5, own 35 | First down or TD | Short / Prevent | 51.2% [48.1, 53.0] | 64% |
| 3rd & 10, midfield | First down or TD | Deep / Prevent | 27.6% [25.4, 28.9] | 77% |
| 2nd & goal, opponent's 8 | TD | Short / Prevent | 25.0% [22.2, 27.8] | 76% |
| 1st & 10, own 25 | Gain ≥15 yards or TD | Deep / balanced zone | 22.6% [20.5, 23.6] | 38% |

A small payoff difference can flip a call. **Regret** measures the cost of using the reference strategy when the other side can respond to the draw. At the 95th percentile it reaches about 1.6 pp for offense and 6.4 pp for defense. Prevent appears in the selected equilibrium in 49–62% of draws in the first three situations and 30% in the last.

Removing Prevent changes the median game value by less than 1 pp in each situation. The offense's reference mix changes only on 3rd & 10, adding about 10% short passes. On 3rd & 5, pinning Prevent payoffs to their 5th or 95th percentiles switches the defense between Prevent and man. Scaling defense contrasts by 1/0.53 as a stress test adds about 18% screens to the offense's mix in that situation. The scaling tests sensitivity to stronger contrasts and does not estimate the true call effects.

### Which conclusions survive the refits?

The sensitivity study used 14 alternative fits. It varied priors and labels separately, trained on 2022–23, validated on 2024 and reported 2025 as an additional check. For the two highlighted contrasts, the test was whether every 90% credible interval excluded zero.

- **Deep versus short.** On ordinary plays, deep has a 17–25 pp advantage for gains of at least 10 yards across the alternatives and defenses at midfield. Both labels partly use realized air yards.
- **Run against Prevent versus zone.** On 3rd & 5, the shipped estimate is +4.2 pp [−0.7, +10.7]. Every alternative interval includes zero.
- **Priors.** Before fitting, 7.7% of midfield prior draw–cell combinations implied an interception probability above 90%. The prior fails as a realistic simulator. It still works as a regularizer in these checks. The largest 2024 log-score change from varying the hierarchical scale was about 0.00022 nats per snap, and no checked cell median moved more than 0.55 posterior standard deviations. Quarter-strength turnover pooling worsened turnover predictions in both seasons.
- **Labels.** Across the five quantities checked, relabelling shifted medians by more than one posterior standard deviation in 3–7 of the 16 cells per quantity. The smaller charted-only cohort shifted 9–13, which can reflect cohort differences as well as label quality. Eight exploratory imputations widened conversion intervals by 6% at the median (range: 2% narrower to 27% wider).

The main posterior conditions on fixed labels and model structure. Multiple imputation leaves the Prevent flags fixed. Neither refitting priors nor changing the labels supplies direct evidence for the empty Prevent cells or separates censored goal-line bins.

## Conjecture and criticism

### If knowledge grows by conjecture and criticism, where does Bayes fit?

> I conjecture the structure from football rules and how the game is played. Bayes estimates uncertain quantities inside that structure, like the chance of an incompletion for a given pair of calls. The posterior is conditional on the model, priors and labels. I criticise those choices with film, held-out predictions and alternative fits. When a check exposes a problem, I can revise the explanation, the measurement or the claim I make from it.

### What makes the explanation hard to vary?

The goal line gives me a constraint. An ordinary gain from five yards out scores when it reaches five yards. The same yardage distribution has to account for short gains and touchdowns, so I cannot freely adjust a touchdown rate to rescue the fit. The seven field bands are easier to vary. The jump in touchdown probability at a band edge comes from that modelling choice.

### Aren't the priors arbitrary? Isn't shrinkage just putting your assumptions back in?

Any estimate for an empty cell relies on assumptions. My prior sets a starting distribution for how much effects can vary, and the data help estimate each block's scale. Before fitting, 7.7% of midfield draw–cell combinations implied over 90% interceptions, so the prior failed as a realistic football simulator. As a regulariser, it held up when I varied the scales and checked the fitted results. Sparse Prevent cells still depend on pooling, and the individual ANOVA effects can depend on the prior even when cell predictions barely move. [Prior and label refits](#which-conclusions-survive-the-refits)

### Does imputation invent evidence?

The outcomes are observed. The inferred calls are conjectures about what produced those outcomes. I tested the defense imputer against held-out charting, then checked how hard assignments, the smaller charted cohort and repeated imputations changed the findings. The offense depth labels use realized air yards, and repeated imputation leaves Prevent flags fixed. Those checks leave both issues open.

### What do the intervals tell you if the model and prior are conjectures?

A posterior credible interval answers how uncertain a fitted quantity is under the model, priors and labels. A game-bootstrap interval answers how much a held-out result would vary across resampled games with the fitted models fixed. Both inherit the fitted model's assumptions. A narrow interval for a Prevent cell with zero direct training support can reflect strong pooling.

### Can good predictions establish an explanation?

A successful prediction tells me the model survived a particular check. The causal claim about Prevent is stronger. Offenses change their behavior late in a half even against other defenses, and the detector uses that situation to define Prevent. Matching out-of-bounds rates would still leave open how much the coverage itself causes.

### What would count as a failed check?

If the calls and field band captured all the outcome differences the solver needs, the model should predict clock-stopping outcomes in the final two minutes. It systematically predicts too few incompletions there. That failure narrows the claim I can make for a kernel that omits the clock. It gives me a concrete comparison for a revised model on held-out snaps.

### Where did criticism create knowledge in this project?

Film showed that a four-man rush can still be Prevent when the secondary is deep and the box is light. I revised the definition so the detector could recognise those alignments. The refits narrowed what I could claim about running on 3rd & 5. The apparent edge against Prevent over zone did not clear zero under any tested fit. I could report the estimated edge and its uncertainty, so I dropped the claim that running against Prevent converts more often.

## Practice questions

### Does the imputer's held-out score prove calibration?

It shows the defense imputer predicts charted calls better than the base rate. The mixing calculation still assumes calibrated weights. The offensive imputer was overconfident by 4–9 points in the 0.6–0.9 confidence bins.

### Why can Prevent win the game when defense adds so little to log score?

Log score averages across held-out snaps. A one-play game compares a few specific payoffs, where small gaps can decide the strategy. Prevent's sparse and uncertain payoffs make it especially important to solve across draws and check where that call has support.

### How does this differ from a win-probability or expected-points model?

A value model predicts what a state is worth. This transition model predicts where each pair of calls can take the game and how much time elapses. A solver uses those transitions to calculate values and strategies.

### What is CRPS?

The continuous ranked probability score compares a predicted distribution with what happened. Lower is better. For clock predictions it is measured in seconds, and for a point forecast it equals absolute error.

### Component numbers for follow-ups

| Component | Check |
|---|---|
| Rules engine | Down, distance, yard line and score agree with the next snap on 99.5% of 101,855 adjacent complete snaps with the same next possession. |
| Kneel / spike | A kneel loses 1 yard and takes 0.75 s. A spike takes 0.567 s. The timings are medians of 1,007 kneels and 168 spikes. |
| Field goal | 2024 log loss 0.378 versus 0.379 for distance alone. Make rates 84.1% predicted and 84.2% observed. |
| Punt | 2024 joint log loss 2.61 with a nearest-neighbor model. Extra inputs did not help. |
| Kickoff | Separate 2024 and 2025 rule eras. In the 2025 rule-era check, simulated starts were 1.1–1.3 yards farther from the goal line. A touchback goes to the 35. |
| Tries | 2025 extra points: 94.8% predicted, 95.8% observed. Two-point tries: 48.2% predicted, 46.2% observed. |
| Penalties | 2025 log-loss improvement over context-free rates: 0.0038 nats pre-snap and 0.0162 live, with both confidence intervals excluding zero. |
| Live-play time | NGS timestamps cover 90–94% of runs and passes. Scoreboard timing adds about 0.25 s. |
| Between-play clock | CRPS 2.9 s versus 6.0 s for a flat 30 s prediction, and 4.5 s in the final 3:00. |

**If asked what's next:** Test a clock-aware out-of-bounds model, carry label uncertainty through the fit and validate Prevent on more charted plays. The current scope omits overtime, penalties on kicks and tries, and blocked-kick returns.

## Sources

| Topic | Evidence |
|---|---|
| Dataset and split | [Dataset summary](../reports/dataset/summary.md), [kernel fitting](../docs/kernel.md) |
| Call labels and feature studies | [Core labels](../docs/core.md), [pass depth](../docs/pass-depth.md), [play-call imputation](../reports/playcall-imputation/results.md), [feature studies](../docs/features.md) |
| Kernel, recovery and Fisher rank | [Kernel documentation](../docs/kernel.md), [identifiability results](../reports/kernel/identifiability.json) |
| Priors and imputation refits | [Sensitivity report](../reports/prior-sensitivity/README.md) |
| Calibration and longer simulations | [End-of-half calibration](../reports/end-of-half-calibration/README.md), [drive validation](../reports/transition/drive_validation.json), [three-possession benchmark](../reports/regulation-benchmark/README.md) |
| Prevent | [Definition](../docs/prevent-definition.md), [detector film review](../reports/prevent-detection/film-results.md), [support and confounding](../reports/prevent-difficulty/README.md) |
| Payoffs, regret and strategy sensitivity | [One-play decision report](../reports/decision-uncertainty/README.md) |
| Rules and components | [Next-state agreement](../docs/features.md), [kicking models](../src/football_transition/kicking/README.md), [punts](../src/football_transition/kicking/PUNT.md), [penalties](../src/football_transition/penalty/README.md), [live timing](../reports/live-play-timing/results.md), [between-play clock](../reports/between-play-clock/results.md), [kneels and spikes](../src/football_transition/transition/step.py) |
