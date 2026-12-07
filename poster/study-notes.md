# Study notes: the transition-function poster

These notes go with [`poster.tex`](poster.tex). Read sections 1–3 the night before. Use
section 4 for drilling Q&A, and use section 7 if someone asks "where does that number come from?"

Numbers are from committed reports. The section 7 source map gives the file for each one.

---

## 1. The pitch

### 30 seconds

> A game-theory project needs to know what happens on a football play for every pair of
> offensive and defensive calls, because it solves for the best calls at the end of each half.
> I built that transition function from five seasons of NFL data. Most of it (kicks, penalties,
> the clock, the rules) is well-observed and validates well. The hard part is yards gained, because
> the play calls themselves are never recorded. I fit a Bayesian model on *soft*, probabilistic
> call labels. It predicts held-out seasons well on average. But it can only weakly separate the
> defensive calls, and the least certain one, Prevent, is exactly what the end-of-half study needs.
> So I quantify that: identifiability analysis, posterior draws, and a check of whether the
> uncertainty actually changes the recommended call.

### Two minutes, one sentence per block (point at the poster as you go)

The poster has three sections chalked above the columns. **Introduction** (column 1): Problem Statement, Data.
**Methods** (column 2): Features, Yardage Model. **Results** (columns 3–5): Components, Calibration, Model
Criticism, Identifiability, Prevent Coverage, Decision Uncertainty, then Conclusions. The code QR code sits in
the title bar's top-right corner.

1. **Problem Statement.** The downstream solver needs P(next state, clock | state, offense call, defense
   call). It must answer counterfactual call pairs, get the tails right, get the clock exact, and
   be honest about uncertainty, because an optimiser exploits confident mistakes. The pipeline is:
   pre-snap foul? → scrimmage kernel → live foul → rules engine → between-play clock. Special teams is a
   separate branch. **Design choice:** the learned part sees only the two calls and field position. Down,
   distance, score and clock act through *which calls get chosen* (the solver's job) and through the rules.
2. **Data.** nflverse play-by-play for 2021–25 (about 173k clean scrimmage snaps). FTN charting,
   Big Data Bowl tracking and NGS give partial call labels. Train on 2021–23 (kernel: 2022–23),
   validate on 2024, test on 2025.
3. **Features.** The calls are never recorded, so each snap gets soft labels. Every
   candidate feature (team strength, weather, stadium) was tested on the 2024 holdout. Each was a
   separate study with its own control model and target, so the effect sizes are not strictly comparable.
   Only field position earned a place.
4. **Yardage Model.** A hierarchical Bayesian ANOVA over (offense call, defense call, field band),
   with goal lines treated as censoring, fit by NUTS. The defense call adds only 0.004–0.005 nats/snap.
5. **Components.** The rule-based and simple parts are low-dimensional, scoreboard-observed, and
   mostly fixed by the rulebook. Each was validated on a held-out season. Extra features rarely helped, so the
   simple models were kept.
6. **Calibration.** Scored one snap ahead in the last two minutes, the kernel predicts 2–4 pp too few
   incompletions, and in the Q2 last two minutes it under-predicts out-of-bounds on observed ordinary plays
   (3.0 pp in 2024, 1.6 pp in 2025).
7. **Model Criticism.** Priors and label imputations are conjectures, each paired with a test that could refute
   it. The prior failed as a football simulator but survived as a regulariser; labels move results more than priors.
8. **Identifiability.** Soft labels mix the cells, so in the recovery simulation defense effects are attenuated by 20–50%.
   The Fisher rank shows what is and isn't identified.
9. **Prevent Coverage.** It is rare, subjective, under-charted by the providers, and confounded with the
   end-of-half situation.
10. **Decision Uncertainty.** Posterior draws flow into the solver. The key question is
    whether the uncertainty changes the decision. It does for the *defense*: in the game solved at the posterior mean,
    Prevent, the rarest defense in training, is the pure equilibrium defense in 3 of 4 test states, and in 38–77% of
    posterior draws at least one side's equilibrium support or best response changes. The
    offense's plan is robust: sticking with the posterior-mean plan costs at most 1.6 pp at the 95th percentile.
11. **Conclusions.** Rules and simple fits handle most components; yardage is calibrated but defense effects are
    weak; plan over posterior draws and restrict Prevent to observed situations. (Off-poster, if asked: simulating the
    next three possessions after real 2025 kickoffs is close on average, with known gaps; the between-possession
    clock runs 15–17 s fast.)
12. **Code.** Close on the QR code in the title bar's top-right corner: the public repository (github.com/commanderjcc/football-mdp) holds the
    source, tests, every report behind the poster, and a README with a reproduction guide.

**Timing.** Practise the walkthrough against a timer: about 10 seconds per block keeps it near two minutes. If
time is short, cut to Problem Statement → Yardage Model → Calibration → Decision Uncertainty → Code.

---

## 2. The model in plain words

### What "transition function" means here

An MDP state is (down, distance, yard line, score, clock, timeouts, possession). An action is a
pair of calls: the offense picks from {run, screen, short pass, deep pass}, and the defense picks from
{Prevent, aggressive, balanced man, balanced zone}. There are also special actions: punt, FG,
kneel, spike, timeout and tempo. The transition function is the probability distribution of the
next state *and* the seconds that run off the clock.

The poster's whole architecture rests on one idea: **split it into a learned part and a rules part.**

* **Learned (the "kernel")**: given only (offense call, defense call, field band), what physically
  happens on the play? That covers the mechanism (play / incomplete / sack / interception / lost
  fumble), yards gained, out of bounds, live-play seconds, and the return yards on a turnover.
* **Rules (deterministic)**: turn that physical outcome into the next down, distance, score,
  possession and clock state. This is the NFL rulebook in code (`core.rules`).

**Why keep down, distance, clock and score out of the kernel?** The question "what happens if we
call deep against Prevent on 3rd and 10?" has to be answerable for *any* call in *any* state.
If down and distance were inputs, the model would learn things like "on 3rd and long, deep passes
gain more", but that pattern comes from *who chooses* deep on 3rd and long, not from physics. Leaving
situation out keeps that selection pattern from being baked into the kernel, so the state's influence runs
through the calls the solver picks and through the rules. This is a modelling choice, not a causal identification:
the call effects are still associations under retrospective labels. Field position *is* an input, because the field
physically truncates gains (you can't gain 30 from the 10) and defenses compress near the goal.

### The easy parts, one line each

| Part | What it is | Why it's easy | Validation number |
|---|---|---|---|
| Rules engine | down/distance/score/possession/Rule 4 clock | it's the rulebook | next state matches the real next snap 99.5% of 101,855 times |
| Kneel / spike | −1 yd, 0.75 s; spike 0.567 s | nearly deterministic | medians of 1,007 / 168 timed plays |
| Field goal | monotone distance curve + weather + kicker shrinkage | one dominant input (distance) | 2024 log loss 0.378 vs 0.379 distance-only; 84.1% predicted vs 84.2% observed |
| Punt | donor (nearest-neighbour) law on field position, weather, punter | plenty of data, low-dimensional | 2024 joint log loss 2.61; extras didn't help |
| Kickoff | rule-era endpoint law (2024 dynamic kickoff; 2025 touchback at the 35, PR #104) | rule-driven | late-2025 starts biased 1.1–1.4 yd |
| Tries | XP / two-point success counts | binary, plentiful | 2025 XP 95.8% observed vs 94.8% predicted; 2-pt 46.2% vs 48.2% |
| Penalties | pre-snap stage + live stage, multinomial logistic on down, distance, field position, home, call; accept/decline logic | lots of data; enforcement is rules | 2025 log loss beats context-free by 0.0038 (pre-snap) and 0.0162 (live) nats, CIs exclude 0 |
| Live-play time | NGS snap and end-of-play timestamps | measured directly | 90–94% coverage on runs/passes; scoreboard ≈ +0.25 s |
| Between-play clock | empirical runoff by restart type × tempo (hurry/normal/drain), timeouts, 2-minute warning | big samples per cell | CRPS 2.9 s vs 6.0 s for a flat 30 s rule; 4.5 s in the final 3:00 |

"Easy" is relative. It means **the inputs are on the scoreboard and the rulebook fixes most of the
outcome**. It doesn't mean trivial. The kickoff rules changed twice in two years, for example, and
the clock model needed its own report.

### The hard part: yards gained

Why it's hard:

1. **The inputs aren't observed.** Nobody records "the offense called a deep pass; the defense
   called balanced man". We infer calls from charting, tracking and play-by-play, so each snap carries
   *probabilities* over calls (soft labels), not a label.
2. **The output is a whole distribution with heavy tails.** Most plays gain 0–9 yards, but TDs,
   60-yard plays, sacks and interceptions decide close games.
3. **16 call pairs × 7 field bands = 112 cells**, and some cells (Prevent, red-zone screens) have
   few or zero snaps.
4. **Goal lines truncate the distribution.** From the 5, every gain ≥ 5 is a touchdown.

How the model handles each:

* **Bayesian ANOVA (Gelman 2005).** The logit of each outcome category = global mean + offense
  effect + defense effect + offense×defense interaction + offense×field interaction + field
  effect. Each block gets its own scale with a half-normal prior. So *the data decide how much each
  factor matters*, and sparse cells shrink toward the main effects instead of being fit from
  a handful of snaps. Field-band effects are a random walk, so neighbouring bands share strength.
* **Mechanism first, then yards.** A 5-way softmax picks play / incomplete / sack / INT /
  lost fumble. Then a 17-bin yardage law applies (finer bins near 0, where the mass is). Sack
  depth has its own 5-bin law.
* **Goal lines as censoring.** At yard line *y*, TD = the event "gain ≥ y", and safety = "gain ≤
  y − 100". TD probability therefore comes out of the same yardage law, yard by yard within each band.
  A separate "TD" category per band could not do that. It is *not* continuous across band edges: for short vs zone
  it is 3.97% at the opponent 20 (band 11–20) and 4.59% at the 21 (band 21–50).
* **Conjugate pieces.** Out-of-bounds (Beta-Bernoulli), log live seconds
  (Normal-Inverse-Gamma), and turnover return yards (Dirichlet-categorical) mostly depend on the
  realized outcome, not the calls, so they get cheap closed-form posteriors with partial pooling.
* **Soft-label likelihood.** Each snap contributes Σ_{o,d} w_o·w_d·log p(y | o, d, f). Every
  component is exponential-family, so this needs only *weighted counts*, and NUTS runs on a few
  small tensors instead of 104k × 16 rows.
* **NUTS.** 4 chains × 1,000 draws, no divergences, R̂ ≤ 1.009 except the two goal-line bands
  (up to 1.07). Those are exactly the non-identified directions, see §3.

**Held-out result.** Field position alone scores −2.613 nats/snap on 2024. Adding the offense call
improves that by +0.293, and adding the defense call by another +0.004. On 2025: +0.259 and +0.005.
Event rates on 2025 are close (incomplete 0.187 predicted vs 0.179 observed; sack 0.037/0.037;
INT 0.012/0.011; TD 0.042/0.040).

**Caveat you must volunteer before someone else does.** The offense-call gain is inflated by
construction. The short/deep label uses the realized first-read air yards, and the sack/scramble
label uses time to the QB event. So "+0.29 nats" means "the call labels are informative", not
"knowing the pre-snap call predicts this much".

### Feature engineering, in one breath

* **Offense labels.** Designed run → run (RPOs count as runs). FTN's screen flag, else an imputed
  screen probability. Short vs deep comes from a latent model of the *designed* depth of the first
  read, with a 15-yard cut. Sacks and scrambles have no throw, so time to the QB event < 2.5 s → short,
  else deep. That rule was chosen from data because the owner had no more time for film.
* **Defense labels.** PFF coverage chart + tracking in 2022 (Big Data Bowl). Everywhere else, a
  boosted-tree imputer on pre-snap personnel, box count and NGS coverage. Its held-out log loss is
  0.353 vs 0.958 for the base rate (85.8% accuracy). Prevent comes from its own rule-based detector.
* **Features tested and rejected** on the 2024 holdout with game-bootstrap CIs. These were separate studies with
  their own controls, cohorts and targets, so compare signs and orders of magnitude, not exact sizes:
  * Field position: −0.131 nats/snap [−0.136, −0.125] → **kept**.
  * Team strength: yards-per-play ridge was best, at −0.0015 vs league average. Betting lines, EPA and
    rare-event rates didn't beat it. The gain is ~0.06% of the baseline, so it was left out of the base kernel.
  * Stadium: +0.0019 [+0.0010, +0.0028] → **hurts**.
  * Snap-time weather (airport wind, rain): +0.0017 [+0.0007, +0.0027] → **hurts**.
  * Down, distance, clock and score: excluded by design.
  * Post-snap inputs (routes, pressure, coverage after the snap): excluded, because they aren't known when the call is made.
* **Short and deep stay separate.** The owner requires it, because it matters downstream.

---

## 3. Identifiability and uncertainty quantification (expect the most questions here)

Keep three ideas apart. Examiners often conflate them.

| Kind | Question | Our answer |
|---|---|---|
| **Structural** | Could *infinite* data pin down these parameters? | 800 of 1,200 ANOVA parameters are identifiable; the rest are gauge freedoms only the prior pins down. Fisher rank is **779**. The 21 missing directions are long-gain bins in the two goal-line bands, where every such gain is a TD, so only their *sum* is identified. |
| **Practical** | With *our* data, how much did the posterior learn? | Posterior SD is 0.05–13% of prior SD at midfield. Prevent and screen cells contract least. |
| **Label** | Are we even estimating the right cells, given that calls are soft-labelled? | No, not quite. Soft labels *mix* cells, which in simulation attenuates defense effects by 20–50%. |

### The mixing matrix M (the key derivation; know it cold)

Suppose the weights w_ic are calibrated probabilities that snap *i* had call *c*, and the outcome is
independent of the evidence behind the weights given the true call. Then the saturated weighted estimate of
cell *c* has expectation

  E[θ̂_c] = Σ_c′ M[c, c′] θ_c′, with M[c, c′] = Σ_i w_ic w_ic′ / Σ_i w_ic.

The diagonal M[c, c] is the share of cell *c*'s evidence that truly belongs to *c*. If M = I, there is no
bias. If M is invertible, you could undo the bias with M⁻¹, but that amplifies noise by cond(M).

* Charted defense (2022 BDB): cond(M) = 1.6; diagonals 0.78–1.00.
* Imputed defense: cond(M) = 9.4. Imputed balanced-man cells keep only 0.20 (screen) to 0.48 (short) of their own evidence.

**Simulation-based recovery.** Draw each training snap's call from its weights, simulate its outcome
from the fitted model, then refit with the true calls and with the soft weights. Slopes of recovered vs true
defense contrasts:

| | true calls | soft labels | predicted by M |
|---|---|---|---|
| P(incomplete) | 1.01 | 0.53 | 0.56 |
| P(sack) | 0.93 | 0.75 | 0.80 |
| P(INT) | 0.99 | 0.74 | 0.74 |
| P(gain ≥ 10) | 1.01 | 0.76 | 0.81 |

Read it as: the model recovers defense effects when calls are known, and the shrinkage with our
labels matches what M predicts. **So, under the simulation's assumptions, soft labels attenuate defense effects toward
zero.** Whether the real fitted effects are biased that way, and what the causal effects are, stays unidentified (the
prior-sensitivity report, PR #109, explicitly declines that inference).

**The honest limit (issue #77).** The simulation *assumes* the independence condition, so it can't
detect bias from labels built using outcomes. That condition is reasonable for defense labels (pre-snap
personnel, coverage charts) and **not** for offense depth labels (realized air yards), which is why the
attenuation analysis is only applied to defense contrasts. Rank 779 is a property of the parameterization and
the censoring. It does not mean the latent calls are identified; rank would be full even with uniform weights.

### Fisher information and "sloppiness"

The Fisher information at the MAP has eigenvalues spanning 7.2 decades before the cliff at 779. Many
directions are barely constrained, a "sloppy" model. That is typical of multi-level models and fine
for prediction. It matters only if you interpret individual parameters. The solver uses *cell
probabilities*, which are well-determined combinations.

### Uncertainty quantification, as it flows into the solver

* `ScrimmageKernel.draw(i)` fixes one joint posterior draw (NUTS cells + conjugate draws). A
  solver can re-solve per draw to get a *distribution over policies*. That's the right way to use it.
* **Drive level.** Between-draw TD-rate spread is 0.009 and within-draw Monte Carlo spread is 0.008, at 3,038 drives
  per draw. At drive level, parameter uncertainty is indistinguishable from simulation noise.
* **Three-possession benchmark.** The observed-vs-simulated gaps (e.g. clock 15–17 s fast) are about 10× both
  variance sources, so they are **structural** (model misspecification), not posterior uncertainty.
* **What the credible intervals omit (say this proactively).** Label uncertainty (the weights are treated as fixed),
  model misspecification, and the Student-t vs Normal approximation for log duration.
* **Decision-level analysis** (PR #108). For each of the 4,000 posterior draws, build the 4×4 one-play payoff
  matrix and solve the zero-sum game by linear programming. The states: 3rd & 5 at own 35 and 3rd & 10 at midfield (P first down), 2nd & goal at the 8 (P TD), and
  1st & 10 at own 25 (P gain ≥ 15 or TD, a two-minute "chunk play" proxy).
  * Game values, 90% CrI: 51.2% [48.1, 53.0]; 27.6% [25.4, 28.9]; 25.0% [22.2, 27.8]; 22.6% [20.5, 23.6].
  * Posterior-mean equilibrium: the offense plays short / deep / short / deep. The **defense plays Prevent in the first three states**
    and zone in the chunk-play state.
  * Share of draws whose equilibrium support or best response differs from the mean game's ("flip rate"):
    64%, 77%, 76%, 38%. Most of the flips are on the *defense* side.
  * Regret of just using the posterior-mean strategy (95th percentile): offense ≤ 1.6 pp; defense up to 6.4 pp.
  * Sensitivity:
    * Removing Prevent turns the defense to man coverage; the offense call doesn't change (short on 3rd & 5).
    * Pinning Prevent cells to their 5th / 95th percentiles swings the defense between Prevent and man.
    * The de-attenuation bound (defense contrasts scaled by 1/0.53) adds a little screen to the offense's mix (18% on 3rd & 5).
  * **How to say it:** "Parameter uncertainty mostly moves the *defense's* best call, and it pushes the defense toward
    the call we know least about. That is exactly the exploitation risk the requirements warned about, which is why the
    Conclusions block says to plan over posterior draws and restrict Prevent to the situations where it was observed." This is a
    one-play illustration, not the MDP solution: no future downs, timeouts or score.

---

## 3b. Defending the Bayesian choices to a Popper / Deutsch critic

Expect this line: *knowledge grows by conjecture and criticism, not by updating credences, so why are you
"Bayesian", and what licenses your priors and imputations?*

### Your stance, in one breath

> "I'm not using Bayes as a theory of knowledge. The *explanation* is the structure: the rules engine, the goal
> line as a cut-off on the yardage distribution, and the split into calls × field position. Those were conjectured from
> how football works, not induced from data. Bayes is the bookkeeping I use to estimate the numbers inside that
> explanation and to carry their uncertainty into the solver. Every prior and every imputation is an explicit
> conjecture, and I tried to refute each one. Where the data are silent, I say so and mark those results as
> prior-driven."

### Why the structure is "hard to vary"

* **TD = gain ≥ yards to the goal.** This follows from the rulebook. You can't tweak it to fit any data set. It also makes
  a checkable prediction: the overall TD rate must come out right without a TD parameter. The 2025 TD rate was 4.2%
  predicted vs 4.0% observed. (Within a band TD probability is yard-specific; across band edges it can jump, e.g.
  short vs zone 3.97% at the opponent 20 vs 4.59% at the 21. That is a known banding artefact.)
* **The rules engine** is the NFL rulebook. It reproduces the next snap's state 99.5% of the time; the failures are
  identifiable data issues, such as quarter rollovers.
* **Calls × field position, and nothing else.** This is a strong, refutable claim: down, distance and clock add nothing
  once the calls are known. It was exposed to criticism (drive simulations, the three-possession benchmark, the
  end-of-half calibration) and it partly failed: end-of-half incompletions are under-predicted by 2–4 pp. That is
  reported, not hidden.

### Each prior as a conjecture, its content, and how it was criticised

| Prior | What it actually claims | How it was tested |
|---|---|---|
| Block scales σ ~ HalfNormal(1) on the logit scale | One factor (e.g. the defense call) rarely multiplies the odds of an outcome by more than ~e² ≈ 7× | **Prior predictive check: refuted as a football simulator.** 7.7% of midfield draw×cell combinations give > 90% interceptions; 28% of prior draws contain such a cell. **Refits with σ ∈ {0.25, 0.5, 2.5}: kept as a regulariser.** The 2024 held-out score moves at most −0.00022 nats/snap (σ = 2.5, 95% game CI [−0.00042, −0.00005]), and no cell is prior-sensitive |
| Base logits ~ Normal(0, 2.5) | Only that outcome rates are not absurd (standard weakly informative choice, Gelman et al. 2008) | Base Normal(0, 10) refit: −0.00003 [−0.00008, +0.00001] nats/snap, so it changes nothing measurable |
| Random walk over field bands | Adjacent field bands behave alike (physical continuity) | Field position earns −0.131 nats held out; banding vs neighbours is visible in the cell intervals |
| Conjugate pseudo-counts 20–30 | A cell needs ~20 snaps before its own data outweigh the league average | Refit at ×0.25 and ×4. OOB and live time barely move (CRPS 0.645–0.651 s). **Quarter-strength turnover pooling is refuted:** 0.038 [0.020, 0.059] nats/turnover worse in 2024, 0.042 [0.024, 0.064] in 2025. ×4 is indistinguishable (−0.005 [−0.020, +0.009]) |
| Soft call labels | A snap's call is a probability, from pre-snap evidence | Held-out charted games: log loss 0.35 vs 0.96; recovery simulation. Hard / charted-only / 8× multiple-imputation refits: 3rd & 5 run-vs-Prevent conversion 0.440 → 0.447 / 0.473 / 0.448. Pooled intervals widen by a median 6% (range 2% narrower to 27% wider). Prevent weights are binary, so detector error is **not** propagated |

### What the prior and imputation refits found (PR #109)

The refits used 14 alternative fits. Each trained on 2022–23, used 2024 for validation, and treated 2025 as information only.

* **Rule fixed in advance:** a claim *survives* only if its 90% CrI excludes zero under **every** alternative prior
  and labelling.
* **Survives:** deep beats short on P(gain ≥ 10 | ordinary play), i.e. given no incompletion, sack or turnover, against every defense: about +17 to +25 pp in all
  alternatives. This is still conditional on labels partly built from realized air yards.
* **Not forced:** "running into Prevent converts 3rd & 5 more often than running into zone." The shipped estimate is
  +4.2 pp [−0.7, +10.7]. Every alternative's interval touches or crosses zero.
* **Who decides each cell?** Count the 16 offense × defense cells for each quantity:
  * prior-sensitive (median moves > 1 posterior SD): **0** for every quantity, largest shift 0.55 SD;
  * label-sensitive: 3–7;
  * charted-subset-sensitive: 9–13;
  * data-dominated: 0–5.
  * **The weak link is the labels, not the priors.** Say that first.
* **Still prior-driven, by construction:**
  * the 14 zero-support Prevent cells;
  * the 21 censored goal-line directions;
  * the individual ANOVA block decomposition.
  No prior change can add information there. A narrow interval in those cells is not evidence.
* **Honest limits:**
  * Priors and labels were varied separately; their interactions were not tested.
  * K = 8 imputations is exploratory.
  * The refits are shorter NUTS runs (2 × 500 draws).
  * A stable aggregate score does not imply a stable strategy.

### Lines to have ready

* **"Your priors are arbitrary."** Any estimator for an empty cell must import an assumption. Plugging in the
  league average is also a prior, just a hidden one (complete pooling). Mine is stated, has a meaning ("factors rarely
  move odds more than ~7×"), and I report what changes when I vary it.
* **"Where the data are silent, your answer is just your prior."** Yes, and I mark exactly where: the 14 empty Prevent
  cells, the 21 goal-line directions the Fisher analysis shows are unidentified, and the gauge freedoms of the ANOVA. A good
  explanation says where it's ignorant. The Conclusions block tells the solver not to exploit those cells.
* **"Imputation invents data."** It doesn't invent outcomes. It assigns a probability to *which call* was made, using
  only pre-snap evidence for the defense. The imputer is itself a conjecture, tested on held-out charted games under a
  decision rule fixed in advance. Its downstream effect was also tested: it shrinks defense effects 20–50% (recovery
  simulation), and the refits under alternative labelings show which results move. Under hard labels, charted-only data and 8
  multiple imputations, deep-beats-short on 10+ yard gains *given an ordinary play* survives every time. Run-vs-Prevent beating run-vs-zone on
  3rd & 5 never clears zero: +4.2 pp, 90% CrI [−0.7, +10.7] shipped. Imputation widens intervals ~6% at the median.
* **"Prediction isn't explanation."** Agreed. Held-out prediction is how I *criticise* the model, not what justifies
  it. Where the poster would need a causal explanation (does Prevent *cause* fewer out-of-bounds?), I show it is *not
  identifiable* from these data. The end-of-half offense and the coverage are confounded.
* **"Isn't shrinkage just smoothing your bias in?"** The amount of shrinkage is estimated, not chosen: each block's scale
  is a parameter. With known calls, the method recovers true effects (slope 0.93–1.01), which is a test it could have failed.
* **"Credible intervals presuppose your prior."** The posterior intervals do. The held-out comparisons don't: those are
  game-clustered bootstrap intervals: sampling uncertainty over held-out games, *conditional on the fitted models*.
  The fitted predictions still depend on the priors, and the bootstrap doesn't remove that. They answer a different
  question from posterior credible intervals, and I use each for its own job.
* **"What would refute your model?"** Concrete things, and some happened:
  * drive outcomes outside posterior bands (they weren't, except turnover on downs, which is a policy issue);
  * clock between possessions (it fails: 15–17 s fast);
  * end-of-half incompletions (they fail: 2–4 pp low);
  * Prevent's defensive effect (unidentifiable).
* **"So how does your knowledge grow?"** By error correction, and the repo history shows it:
  * 2021 was dropped once its labels proved inconsistent.
  * The Prevent detector was rewritten after film showed 4-man rushes count.
  * The benchmark's mislabelled punt returns were caught by review and fixed.
  * The kickoff rules were updated for 2025.

### Bayes vocabulary, plainly

* **Prior**: the assumption about a parameter before seeing this data set; here, how large effects can plausibly be.
* **Likelihood**: how probable the observed plays are under given parameters. Here it's the soft-label weighted log probability.
* **Posterior**: the parameters consistent with both. NUTS draws 4,000 samples from it.
* **Posterior predictive**: the distribution of new plays, averaging over parameter uncertainty. That's what the
  held-out log score evaluates.
* **Partial pooling**: each cell's estimate is a data-weighted compromise between its own data and the main effects. Cells with
  lots of data barely move, and empty cells fall back entirely on the main effects.

---

## 4. Anticipated questions and answers

**Q: Why not just use down and distance as features? Surely 3rd-and-1 plays differ.**
A: They do, but mostly because teams *call* different plays on 3rd-and-1, and the solver chooses the calls.
If the kernel saw down and distance, it would bake historical play-calling into the physics, and a
counterfactual like "deep pass on 3rd-and-1" would inherit the selection bias. The drive simulation
shows that the call-only kernel plus a situational policy reproduces real drive outcomes (2024 TD rate 0.252
real vs 0.251 simulated).

**Q: What exactly is the defense-call effect worth?**
A: +0.004–0.005 nats/snap held out, small but with CIs excluding zero in both seasons. It's small for two reasons.
Real defense calls change the outcome distribution modestly, and in the recovery simulation our labels attenuate such effects by 20–50%.
If the simulation's assumptions carry over to real calls, the true spread across defense calls is wider than the
fitted one; whether they do, and so the direction of the real bias, is not identified.

**Q: How do you know the soft labels are calibrated?**
A: The defense imputer was scored on held-out BDB weeks 7–9 (log loss 0.353 vs 0.958 base rate) with
a pre-registered decision rule. There is an open concern (#41) that the offensive imputer is overconfident
in its mid-to-high probability bins. Calibration is assumed by the M derivation, so miscalibration
would change the attenuation estimate.

**Q: Why Bayesian? Why not a gradient-boosted model?**
A: Three reasons. (1) The solver needs *uncertainty*, especially for sparse cells, and a posterior gives that
directly. (2) Hierarchical shrinkage handles the sparse Prevent and red-zone cells sensibly. (3) With soft
labels and exponential-family components, the likelihood reduces to weighted counts, so full NUTS is cheap.
An earlier tree model in the project (the parked PR #9 families) scored worse joint NLL and gave no posterior.

**Q: Why seven field bands instead of continuous yard line?**
A: Bands with a random-walk prior are a cheap smooth. The goal-line censoring then gives yard-specific
TD probabilities within each band. It does not make them continuous across band edges: short vs zone is 3.97%
at the opponent 20 and 4.59% at the 21. A continuous yard-line effect would fix that, at more cost.

**Q: Why exclude 2021?**
A: It has no FTN charting and no live-time labels, so its screen, depth and sack/scramble labels are
imputed differently. Dropping it improved the 2024 log score by 0.0099 nats/snap [0.0089, 0.0108],
twice the whole defense-call effect.

**Q: Your offense-call improvement is +0.29 nats. Isn't that leakage?**
A: Partly, yes, and we say so. Short/deep labels use realized air yards of the first read, and
sack/scramble labels use timing. Read the gain as "the labels are informative". It is *not* an estimate
of pre-snap predictive power. It's also why identifiability analysis is restricted to defense contrasts.

**Q: What is Prevent, precisely?**
A: A late-half shell that concedes short gains to stop big plays and run clock. It has six or more DBs, two safeties
~20–25 yards deep, and a light rush (3, sometimes 4 to contain) with a light box. A drop-8 coverage alone is *not* Prevent.
The detector requires the situation (last 120 s of Q2 with the offense 35+ yards out, or last 120 s
of Q4 with the defense leading and the offense 25+ out) *and* the alignment (tracking: ≤4 defenders near the
ball, dime/light box or deep safeties; elsewhere: 7+ DBs, or 6+ DBs with a box ≤ 4).

**Q: Why is Prevent so hard?**
A: Five reasons:
1. It's rare: 0.5–0.9% of snaps, 579 weighted snaps in the training years (0.83%). 14 of its 28 offense × field-band
   cells have **zero** data (everything inside the opponent's 20, plus run and screen at the two field extremes). Those
   cells are pure pooling, decided by the prior's shrinkage toward main effects, not by data.
2. The definition is subjective.
3. The providers disagree. Detector precision is 82% [58, 100] against owner film (optimistic, since film tuned it),
   23% [16, 30] against NGS 2021, and 16% [10, 23] against PFF 2022. PFF tagged only 5 of 11 film-confirmed Prevent
   plays, so charting under-records Prevent and those precisions are lower bounds.
4. It's *confounded with the situation*. It's only labelled in the last two minutes, so its cells
   absorb end-of-half offense too (hurry-up, sideline throws). Measured on short passes in 2022–23 at
   matched field position: the last two minutes alone (no Prevent) add +6.0 pp out-of-bounds
   [3.9, 8.0]. Within that window, Prevent-labelled snaps show 8.1 pp *fewer* out-of-bounds [4.0, 12.0]
   and 8.2 pp *more* incompletions [3.0, 13.6]. The incompletion gap is +2.3 pp [−5.1, 10.2] in 2024 and
   +11.0 pp [1.9, 20.0] in 2025, so it isn't even stable. These are associations conditional on
   the labels. They cannot separate "the coverage did it" from "offenses facing Prevent play differently".
5. Runs against Prevent rest on extrapolation: only 36 weighted training runs, filled in by the ANOVA's cross-cell
   pooling. (The light-box zone donor from #20 was the original, legacy estimator; the shipped kernel doesn't use it.)

**Q: Then why include Prevent at all?**
A: The downstream study is about end-of-half decisions, where Prevent is *the* defensive decision.
Dropping it would answer a different question. The safer approach: keep it, pool it, report its uncertainty,
restrict the solver to the situations where it was observed, and check whether decisions flip across its
posterior. We did the one-play version (PR #108). With Prevent removed, the offense's equilibrium call barely changes (only 3rd & 10
picks up ~10% short), and the game value moves by ≤ 1 pp. With Prevent available, it becomes the defense's favourite in 3 of 4
states. That's the case for fencing it in.

**Q: How uncertain are the Prevent cells, concretely?**
A: At midfield, P(incomplete | short pass vs Prevent) has a 90% interval 8.3 pp wide, against 1.6 pp for short pass vs
balanced zone. That is conditional on the model and the labels, so the true uncertainty is larger.

**Q: How did you validate the Prevent detector?**
A: Against 40 owner-judged film plays: 82.4% precision, 73.7% recall. That's optimistic, because the film informed
the thresholds. Against NGS 2021, which was untouched during tuning: 22.9% precision, 71.1% recall. NGS
under-records Prevent, so that precision is a lower bound.

**Q: Is the model calibrated at the end of halves specifically?**
A: Mostly, with one consistent miss. We scored every held-out snap one step ahead, using its own soft
labels and field position, so no policy is involved. In the last 2:00 the kernel **under-predicts incompletions** by 2–4 pp in
both seasons (Q2: +1.9 pp [0.2, 3.5] in 2024, +2.7 pp [1.1, 4.3] in 2025; Q4: +2.2 and +3.6 pp). Everywhere else it slightly
over-predicts them (−1.4 pp). Out-of-bounds is under-predicted in the Q2 final 2:00 (+3.0 pp [1.3, 4.8] in 2024; +1.6 pp
[−0.5, 3.6] in 2025). Both are clock-stopping outcomes, so the solver would see slightly too few clock stops in exactly the
window it studies. Issue #89 (clock-aware out-of-bounds) is the planned fix. Live-play seconds are 0.1–0.2 s too long in
Q2, and the 90% intervals still cover 90–92%. The log score is actually *better* in the last 2:00 (−2.16 vs −2.34) because
those plays are more predictable (more incompletions, shorter gains).

**Q: Why does the solver love Prevent if its effect is "weak"?**
A: The cells are close to each other, so small differences decide the equilibrium. Prevent's cells are the *widest*
(least data), so in many draws they land on the defense-friendly side by chance. An optimiser picks the best-looking
option. With wide intervals, the best-looking option is often the least-known one (the "optimiser's curse"). Solving
per draw makes that visible: Prevent is in the equilibrium in only 49–62% of draws on the three short-yardage states,
and 30% on the chunk-play state.

**Q: What would you do with more time or data?**
A: (1) A clock-aware out-of-bounds rate (#89), since sideline throws stop the clock. (2) Propagate label
uncertainty by resampling labels inside the fit, not just parameters. (3) Charted Prevent data, or tracking
for more seasons. (4) Overtime (#79). (5) Re-solve the controller with Prevent cells at the ends of their
posterior (#36).

**Q: Why does the between-possession clock run 15–17 s fast?**
A: The gap is largest for Q1/Q3 seeds and smallest for Q2/Q4. Parameter uncertainty (~1.9 s between-draw SD)
can't explain it, so it's structural. The likeliest causes are the empirical play-calling policy, which has no
clock or score inputs, and drives that are slightly too short.
The between-play clock itself scores CRPS 2.9 s per snap and is calibrated (50% / 90% interval coverage of 0.50 / 0.90).

**Q: How do you combine the penalty model with the kernel?**
A: As stages. A pre-snap foul replaces the play, with zero live seconds. A live foul is drawn after the kernel's
outcome, then accepted or declined by a rule: the non-offending team takes the better result
by score, possession, first down, then yards. The kernel itself is fit on penalty-free plays.

**Q: Why game-clustered bootstrap?**
A: Plays within a game share teams, weather and game script, so they aren't independent. Resampling whole
games gives honest intervals.

**Q: What is CRPS?**
A: The continuous ranked probability score: the expected absolute error of the predictive distribution
minus half its spread. It's in the units of the target (seconds), and for a point forecast it reduces to the absolute error.

**Q: Why NUTS rather than variational inference?**
A: The model is small after weighting (a few tensors), so NUTS is affordable and gives exact-in-the-limit
posteriors and convergence diagnostics (R̂, ESS, divergences). The posterior predictive matched MAP on
held-out log score to within ±0.0006 nats.

**Q: What's a "gauge freedom"?**
A: A direction in parameter space that doesn't change the likelihood. For example, add a constant to every
offense effect and subtract it from the intercept. Only the prior pins it down. It doesn't matter for
predictions, because predictions depend only on the cell logits.

**Q: How does this differ from EPA / win-probability models?**
A: Those predict *values* of states (expected points, win probability) from situation. This predicts the
*transition* between states as a function of the *calls*, which is what a game solver needs. Values come out
afterwards by solving the MDP.

**Q: Did any of your priors fail a test?**
A: Yes, two did.
* The hierarchical prior fails as a *football simulator*. Drawn before any data, 7.7% of midfield cells imply more
  than 90% interceptions. So I don't claim it encodes football knowledge; it is only a regulariser. That weaker claim
  survived: changing σ by 10× moves the held-out score by less than 0.0003 nats per snap.
* Weakening the turnover pooling to a quarter strength made held-out turnover predictions measurably worse in both
  seasons. So the shrinkage there is doing real work, and the data said so.

**Q: Then why not choose a prior that *is* realistic?**
A: I could, but nothing on the poster depends on it. In the 80 checked cells (16 call pairs × 5 quantities, at
midfield and on 3rd & 5), no prior moved a median by more than 0.55 posterior SD. A more "realistic" prior would add assumptions without changing the conclusions, and it would be a
harder conjecture to defend. The labels, not the priors, are what move results, so that is where effort should go.

---

## 5. Weak spots, said first

* Defense effects are weak, and soft labels attenuate them in simulation. If that carries over to real calls, the solver
  sees less difference between defenses than really exists; the real bias is not identified.
* Prevent cells are the least certain and are confounded with the end-of-half situation.
* The offense-call labels partly use the outcome.
* Credible intervals omit misspecification and most label uncertainty (#77). Multiple imputation (PR #109) widens them
  by only ~6%, and it never moves a snap into or out of Prevent, so the detector's error is still not propagated.
* The between-possession clock runs fast. The play-calling policy in the benchmark ignores clock and score.
* Not modelled: overtime, penalties on kicks and tries, blocked-kick returns.

Framing that works: "Each of these is quantified on the poster, and the Conclusions block tells the solver
how to use the model safely: plan with posterior draws and restrict Prevent to where it was observed."

---

## 6. Glossary

* **Soft label**: a probability vector over calls for one snap, instead of one hard label.
* **Kernel**: the learned conditional distribution of the play outcome given the calls and field band.
* **Rules engine**: deterministic code mapping a play outcome to the next game state.
* **Bayesian ANOVA**: a regression on categorical factors and their interactions, with a learned
  variance per block, so each block's importance is estimated from the data.
* **Censoring at the goal line**: gains beyond the goal line are observed only as "TD"; the model
  treats TD as the tail event of the yardage distribution.
* **Fisher information**: the curvature of the log-likelihood. Its rank counts the directions the data can identify.
* **Posterior contraction**: posterior SD / prior SD; small means the data were informative.
* **Attenuation**: an estimated effect shrunk toward zero (here by label mixing).
* **NUTS**: No-U-Turn Sampler, an adaptive Hamiltonian Monte Carlo method.
* **R̂ / ESS**: convergence diagnostic (≈1 is good) / effective sample size.
* **PIT**: probability integral transform; uniform if forecasts are calibrated.
* **Nats**: log-score units using natural log. Here +0.01 nats/snap is about a 1% higher average probability on the observed outcome.

---

## 7. Source map

| Claim | Source |
|---|---|
| Dataset snap/game counts, label-source composition | `reports/dataset/summary.md` |
| Split, 2021 exclusion (+0.0099) | `docs/kernel.md` (Fitting) |
| Kernel model, log scores, event rates, NUTS diagnostics | `docs/kernel.md`; `reports/kernel/*.json` |
| Mixing matrix, recovery slopes, Fisher rank, contraction | `docs/kernel.md` (Identifiability); `reports/kernel/identifiability.json` |
| Payoff matrix (3rd & 5) | `docs/kernel.md`; `reports/kernel/figures/payoff_third_and_5.png` |
| Drive validation (2024) | `docs/kernel.md`; `reports/transition/drive_validation.json` |
| Three-possession benchmark | `reports/regulation-benchmark/README.md` |
| Feature studies | `docs/features.md`; `reports/{field-position,team-strength-strategies,stadium,weather}/` |
| Label pipeline | `docs/core.md`; `docs/pass-depth.md`; `reports/playcall-imputation/results.md` |
| Prevent definition, detector accuracy | `docs/prevent-definition.md`; `reports/prevent-detection/film-results.md`; issue #36 |
| Field goals, punts, kickoffs | `src/football_transition/kicking/README.md`, `PUNT.md`; PR #104 |
| Penalties | `src/football_transition/penalty/README.md`; `reports/penalty/` |
| Clock | `reports/between-play-clock/results.md`; `reports/live-play-timing/results.md` |
| Kneel/spike | `src/football_transition/transition/step.py` (PR #103) |
| End-of-half calibration | `reports/end-of-half-calibration/` (PR #107) |
| Prevent difficulty | `reports/prevent-difficulty/` (PR #106) |
| Decision uncertainty | `reports/decision-uncertainty/` (PR #108) |
| Prior predictive, prior/label refits, conjugate pooling | `reports/prior-sensitivity/README.md`, `results.json` (PR #109) |
