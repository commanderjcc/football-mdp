# Transition model poster study guide

[Poster (PDF)](poster.pdf) · [Model and data](#model-and-data) · [Evidence and limits](#evidence-and-limits) · [Deutsch critic](#defending-the-bayesian-choices-to-a-popper--deutsch-critic) · [Weak spots](#weak-spots-said-first) · [Practice questions](#practice-questions) · [Sources](#sources)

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

## Defending the Bayesian choices to a Popper / Deutsch critic

Expect this line: *knowledge grows by conjecture and criticism, not by updating credences, so why are you "Bayesian", and what licenses your priors and imputations?*

### Your stance, in one breath

> "I'm not using Bayes as a theory of knowledge. The *explanation* is the structure: the rules engine, the goal line as a cut-off on the yardage distribution, and the split into calls × field position. Those were conjectured from how football works, not induced from data. Bayes is the bookkeeping I use to estimate the numbers inside that explanation and to carry their uncertainty into the solver. Every prior and every imputation is an explicit conjecture, and I tried to refute each one. Where the data are silent, I say so and mark those results as prior-driven."

### Why the structure is "hard to vary"

- **TD = gain ≥ yards to the goal.** This follows from the rulebook. You can't tweak it to fit any data set. It also makes a checkable prediction: the overall TD rate must come out right without a TD parameter. The 2025 offensive TD rate was 4.2% predicted vs 4.0% observed. (Within a band TD probability is yard-specific; across band edges it can jump, e.g. short vs zone 3.97% at the opponent's 20 vs 4.59% at the 21. The seven bands are the easy-to-vary part.)
- **The rules engine** is the NFL rulebook. It reproduces the next snap's state 99.5% of the time; the failures are identifiable data issues, such as quarter rollovers.
- **Calls × field position, and nothing else.** This is a strong, refutable claim: down, distance and clock add nothing once the calls are known. It was exposed to criticism (drive simulations, the three-possession benchmark, the end-of-half calibration) and it partly failed: end-of-half incompletions are under-predicted by 2–4 pp. That is reported, not hidden.

### Each prior as a conjecture, its content, and how it was criticised

| Prior | What it actually claims | How it was tested |
|---|---|---|
| Block scales σ ~ HalfNormal(1) on the logit scale | One factor (e.g. the defense call) rarely multiplies the odds of an outcome by more than ~e² ≈ 7× | **Prior predictive check: refuted as a football simulator.** 7.7% of midfield draw × cell combinations give > 90% interceptions. **Refits with σ ∈ {0.25, 0.5, 2.5}: kept as a regulariser.** The 2024 held-out score moves at most −0.00022 nats/snap, and no checked cell median moves more than 0.55 posterior SD |
| Base logits ~ Normal(0, 2.5) | Only that outcome rates are not absurd (standard weakly informative choice) | Normal(0, 10) refit changes the score by −0.00003 nats/snap, nothing measurable |
| Random walk over field bands | Adjacent field bands behave alike (physical continuity) | Field position earns −0.131 nats held out |
| Conjugate pseudo-counts 20–30 | A cell needs ~20 snaps before its own data outweigh the league average | Refit at ×0.25 and ×4. Out-of-bounds and live time barely move. **Quarter-strength turnover pooling is refuted:** worse held-out turnover predictions in both 2024 and 2025 |
| Soft call labels | A snap's call is a probability, from pre-snap evidence | Held-out charted games: log loss 0.35 vs 0.96; recovery simulation; hard / charted-only / 8× multiple-imputation refits. Prevent weights are binary, so detector error is **not** propagated |

The refit results themselves are in [Which conclusions survive the refits?](#which-conclusions-survive-the-refits). The one-line summary: **the weak link is the labels, not the priors.** No cell was prior-sensitive; 3–7 of 16 were label-sensitive. Still prior-driven by construction: the 14 empty Prevent cells, the 21 censored goal-line directions and the individual ANOVA blocks. A narrow interval there is not evidence.

### Lines to have ready

- **"Your priors are arbitrary."** Any estimator for an empty cell must import an assumption. Plugging in the league average is also a prior, just a hidden one (complete pooling). Mine is stated, has a meaning ("factors rarely move odds more than ~7×"), and I report what changes when I vary it.
- **"Where the data are silent, your answer is just your prior."** Yes, and I mark exactly where: the 14 empty Prevent cells, the 21 goal-line directions the Fisher analysis shows are unidentified, and the gauge freedoms of the ANOVA. A good explanation says where it's ignorant. The Conclusions block tells the solver not to exploit those cells.
- **"Imputation invents data."** It doesn't invent outcomes. It assigns a probability to *which call* was made, using only pre-snap evidence for the defense. The imputer is itself a conjecture, tested on held-out charted games under a decision rule fixed in advance. Its downstream effect was tested too: in simulation it shrinks defense effects 25–50%, and the alternative labelings show which results move. Deep-beats-short on 10+ yard gains survives every labeling; run-vs-Prevent beating run-vs-zone on 3rd & 5 never clears zero.
- **"Prediction isn't explanation."** Agreed. Held-out prediction is how I *criticise* the model, not what justifies it. Where the poster would need a causal explanation (does Prevent *cause* fewer out-of-bounds?), I show it is *not identifiable* from these data. The end-of-half offense and the coverage are confounded.
- **"Isn't shrinkage just smoothing your bias in?"** The amount of shrinkage is estimated, not chosen: each block's scale is a parameter. With known calls, the method recovers true effects (slope 0.93–1.01), which is a test it could have failed.
- **"Credible intervals presuppose your prior."** The posterior intervals do. The held-out comparisons use game-clustered bootstrap intervals: sampling uncertainty over held-out games, *conditional on the fitted models*. They answer a different question, and I use each for its own job.
- **"What would refute your model?"** Concrete things, and some happened:
  - drive outcomes outside posterior bands (they weren't, except turnover on downs, which is a policy issue);
  - the clock between possessions (it fails: about 12 s fast after the penalty-clock fit, 15–17 s before);
  - end-of-half incompletions (they fail: 2–4 pp low);
  - Prevent's defensive effect (unidentifiable).
- **"So how does your knowledge grow?"** By error correction, and the repo history shows it:
  - 2021 was dropped once its labels proved inconsistent.
  - The Prevent detector was rewritten after film showed 4-man rushes count.
  - The refits retired the claim that running into Prevent converts more often.
  - The benchmark's mislabelled punt returns were caught by review and fixed.
  - The kickoff rules were updated for 2025.

### Did any of your priors fail a test?

Yes, two did. The hierarchical prior fails as a *football simulator*: drawn before any data, 7.7% of midfield cells imply more than 90% interceptions. So I don't claim it encodes football knowledge; it is only a regulariser, and that weaker claim survived. Weakening turnover pooling to quarter strength made held-out turnover predictions worse in both seasons, so the shrinkage there is doing real work, and the data said so.

### Then why not choose a prior that *is* realistic?

I could, but nothing on the poster depends on it. In the 80 checked cells, no prior moved a median by more than 0.55 posterior SD. A more "realistic" prior would add assumptions without changing the conclusions, and it would be a harder conjecture to defend. The labels move results, so that is where effort should go.

### Bayes vocabulary, plainly

- **Prior**: the assumption about a parameter before seeing this data set; here, how large effects can plausibly be.
- **Likelihood**: how probable the observed plays are under given parameters; here the soft-label weighted log probability.
- **Posterior**: the parameters consistent with both. NUTS draws 4,000 samples from it.
- **Posterior predictive**: the distribution of new plays, averaging over parameter uncertainty. That's what the held-out log score evaluates.
- **Partial pooling**: each cell's estimate is a data-weighted compromise between its own data and the main effects. Data-rich cells barely move; empty cells fall back entirely on the main effects.
- **Gauge freedom**: a direction that doesn't change the likelihood (add a constant to every offense effect, subtract it from the intercept). Only the prior pins it down, and predictions don't depend on it.

## Practice questions

### Why not use down and distance as features?

Teams *call* different plays on 3rd & 1, and the solver chooses the calls. If the kernel saw down and distance, it would bake historical play-calling into the outcomes, and a counterfactual like "deep pass on 3rd & 1" would inherit that selection. The call-only kernel plus a situational policy reproduces 2024 drives (TD rate 0.252 real vs 0.251 simulated).

### Why Bayesian rather than a gradient-boosted model?

The solver needs uncertainty, especially in sparse cells, and a posterior gives it directly. Hierarchical shrinkage handles the sparse Prevent and red-zone cells. With soft labels the likelihood reduces to weighted counts, so full NUTS is cheap. The earlier tree models scored worse and gave no posterior.

### Why include Prevent at all?

The downstream study is about end-of-half decisions, where Prevent is *the* defensive decision; dropping it answers a different question. So keep it, pool it, report its uncertainty, restrict the solver to where it was observed, and check whether decisions flip across draws. Without Prevent the game value moves by less than 1 pp; with it, Prevent becomes the defense's favourite in 3 of 4 states.

### Why can Prevent win the game when defense adds so little to log score?

Log score averages across held-out snaps. A one-play game compares a few specific payoffs, where small gaps decide the strategy. Prevent's cells are the widest, so in many draws they land on the defense-friendly side by chance, and an optimiser picks the best-looking option. With wide intervals, the best-looking option is often the least-known one (the optimiser's curse). Solving per draw makes that visible.

### Does the imputer's held-out score prove calibration?

It shows the defense imputer predicts charted calls better than the base rate. The mixing calculation still assumes calibrated weights. The offensive imputer was overconfident by 4–9 points in the 0.6–0.9 confidence bins.

### Why game-clustered bootstrap? Why NUTS rather than variational inference?

Plays within a game share teams, weather and game script, so resampling whole games gives honest intervals. After weighting, the model is small enough that NUTS is affordable and gives convergence diagnostics (R̂, ESS, divergences).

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

## Weak spots, said first

- Defense effects are weak, and soft labels attenuate them in simulation; the real bias is not identified.
- Prevent cells are the least certain and are confounded with the end-of-half situation.
- The offense-call labels partly use the outcome.
- Credible intervals omit misspecification and most label uncertainty. Multiple imputation never moves a snap into or out of Prevent.
- The between-possession clock runs fast, and the benchmark's play-calling policy ignores clock and score.

Framing that works: "Each of these is quantified on the poster, and the Conclusions block tells the solver how to use the model safely: plan with posterior draws and restrict Prevent to where it was observed."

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
