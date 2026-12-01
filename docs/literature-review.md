# Football modeling literature versus this repository

Review date: 2026-12-01. Repository baseline: `9850cd2` (the combined
explainable/predictive model family). This is a research review, not a model
promotion or a claim that a complete game simulator has been validated.

## The answer in brief

The closest literature offers useful distributional models and sharper ways to
define the unresolved problems. The important comparison is the **target and
information available at prediction time**. Expected points, within-play tracking
predictions, clean run yardage, and a controller-ready transition law are different
targets.

The three problems need different solutions:

- **End zones:** distinguish a scoring event's point mass from ordinary interior
  gains. Censoring is appropriate for a declared latent gain model; truncation
  conditions an interior distribution on feasible geometry. These operations do
  not mean the same thing.
- **Penalties:** separate occurrence, intended action/exposure, foul identity,
  acceptance, and enforcement. Valuing a recorded penalty does not identify its
  pre-decision probability.
- **Kicking:** a make/miss curve is one component. A transition also needs blocks,
  returns, recovery/possession, enforced spots, rule regime, and timing.

Recommendations below are our synthesis, not findings that the cited authors
tested in this repository. No paper's reported score is directly comparable with
our scores without matching targets, cohorts, features and splits.

## What we are actually building

The [project contract](model.md), [family guide](model-families.md), and
[explainable MDP boundary](explainable/mdp.md) define a broad-action physical
outcome kernel. A controller chooses actions; rules administer downs, possession,
scoring, and clock policy. The baseline explainable kernel accepts action and
field position. Predictive models permit optional physical context; separate
explainable studies examine pre-snap context, environment and intended kicker.
Neither family feeds tactical down, yards to gain, score or clock into its learned
kernel. Omitting these variables is a design choice, **not proof that historical
action-conditioned outcomes are invariant to tactics**.

Code checked for this review:

| Contract or behavior | Implementation and evidence |
| --- | --- |
| Explicit mechanism × gain-bin distribution and legal support | [`PhysicalModel.allowed_mask`](../src/football_transition/explainable/models.py), [`TransitionKernel`](../src/football_transition/explainable/kernel.py) |
| Ordinary endpoints inside the field; scoring endpoints fixed by event | [`exact_yards.py`](../src/football_transition/exact_yards.py), [`mdp.py`](../src/football_transition/explainable/mdp.py) |
| Positive discrete endpoint support in a separate clean-run/dropback candidate | [v6 support repair](support-repair-v6.md), [`support_repair.py`](../src/football_transition/support_repair.py) |
| Missing penalty hazard stays unknown, including for an ordinary sample | [`assess_penalty_support`](../src/football_transition/explainable/penalty_contract.py), [penalty audit](explainable/penalty_report.md) |
| Conditional monotone field-goal curve and historical player offsets | [`field_goal.py`](../src/football_transition/explainable/field_goal.py), [`kicker_ability.py`](../src/football_transition/explainable/kicker_ability.py) |

The explainable bin forecast's validation does not validate its donor exact-yard
completion. Conversely, the v6 candidate validates clean integer run/dropback
endpoints, not penalties, kicks, elapsed duration or a complete joint transition.
These differences must survive any comparison with the literature.

## What they do that we do not, and vice versa

| Dimension | Methods in the reviewed literature | Current repository and implication |
| --- | --- | --- |
| Target | Possession/next-score value [CM71, YVH19], fourth-down choice [R06], player evaluation [GD20, PC14] | Samples mechanisms and field movement for a future controller; a value model is a downstream component, not a replacement |
| Tactical context | Down/distance in run models [BW23]; down, time and goal-to-go in EP [YVH19] | Intentionally excluded from the physical kernel; test whether broad actions average over materially different historical tactics |
| Yardage shape | Parametric skew-t with touchdown mass [BW23]; latent gain adjustment [C16]; within-play density [GD20] | Flexible event/bin models and donor/hierarchical integer completion; a parametric completion is a useful untested comparator |
| Physical information | All-player tracking during the play [GD20]; punt hang time and coverage [PH18, abstract only] | Mostly broad action/field position with bounded physical-context studies; tracking needs a separately declared observation-time contract |
| Penalties | Specific foul incidence [F23], exclusion from play prediction [TLK16], inclusion in kick decision value [R06] | Explicit missing-intent/exposure audit and controller-visible coverage blockers; these sources do not clear them |
| Simulation interface | Most reviewed papers answer one valuation/prediction question | Rules separated from stochastic mechanisms, source-linked donors, explicit unresolved joint marks, and separate artifact families |
| Evidence | Different samples, eras, targets and validation schemes | Chronological development, discrete-support audits, preserved negative results and exact artifact provenance; no cross-paper accuracy ranking follows |

The distinctive contribution here is the combination of interfaces and audited
limitations. This review does not establish that any individual technique or that
combination is novel across the entire literature. We also have no reviewed-paper
benchmark proving that excluding tactical context improves physical realism.

## End zones: three distinct statistical questions

**Observed endpoint:** a five-yard touchdown ends at the goal line. Its endpoint
is known; it is not a missing observation for a next-state simulator.

**Latent unconstrained gain:** if the question is how far the player might have
advanced without that goal line, the same touchdown supplies only a lower bound.
The latent quantity and its likelihood require an additional modeling assumption.
Observed data do not reveal that counterfactual distance.

**Boundary-dependent behavior:** an offense and defense near the goal line may
behave differently. A geometrically legal model can still be miscalibrated there.
Moving a midfield distribution to the goal line does not establish transport.

### A directly comparable parametric model

Biro and Walker [BW23], §§2.1–2.5, fit a Bayesian skew-t run-yardage model,
restricted by field geometry and mixed with a touchdown point mass. Down,
distance and line of scrimmage enter distribution parameters; team adjustments
represent deviations from league averages. Their 2017–2018 cohort excludes
penalties, scrambles, kneels and several tactical extremes. This is a useful
clean-run comparator, not a full transition model. Their model does not add a
separate safety atom. The repo already represents scoring mechanisms explicitly;
the new comparison worth testing is the shape and pooling of interior yards.

### Why truncation and censoring must not be conflated

Curtis [C16], pp.1–2, 8 and 17–19, treats touchdown receptions as right-censored
latent gains and uses Kaplan–Meier curves to adjust receiving averages. For
safeties, he reverses the sign of negative gains and combines separately adjusted
negative/nonnegative means. Importantly, the implementation marks the longest
gain as uncensored even when it is a touchdown, to address the finite-mean problem
at a censored maximum. That is an extra tail assumption, not newly observed
yardage. His endpoint is an adjusted player average, not a calibrated transition
law. Adapting survival analysis here would require a justified censoring model:
goal-line position, routes and defensive behavior can be related to latent gain.

For an illustrative latent CDF `F`, opponent-goal distance `d` and own-goal
displacement `l = d - 100`:

```text
Censoring model:       P(touchdown) = P(Z >= d) = 1 - F(d-)
Interior truncation:   P(Z in A | l < Z < d)
Mechanism mixture:    P(E = e | a, x) × P(Y = y | E = e, a, x)
```

The first expression allocates tail mass to a boundary; the second renormalizes
the remaining interior mass. Truncation alone does not supply a positive
touchdown probability. A mechanism mixture can learn scoring probability
separately and impose the endpoint afterward. These are alternative assumptions,
not interchangeable implementations. Turnover return touchdowns also need their
own mechanism and possession interpretation; one clipped rushing variable is
insufficient.

Our implementation is closest to the third expression, with geometry enforced
before forecast evaluation and sampling. The v6 repair addresses a different
failure: legal integer outcomes absent from empirical donor support. Its positive
completion mass does not estimate latent unconstrained gain or certify rare-tail
calibration. The [v5](exact-yards-v5.md) and [v6](support-repair-v6.md) reports
preserve the different promotion criteria and results.

**Proposed experiment:** compare the retained v6 completion with a discretized,
geometry-restricted skew-t interior law on identical clean cohorts, keeping
mechanism probabilities fixed initially. Give integer yards probability through
integrated intervals, rather than evaluating a continuous density at integers.
Declare scoring endpoints and treatment of missing endpoints in advance. Report
joint discrete log score, CRPS, touchdown/safety calibration and near-goal
subgroups separately. Only a later experiment should jointly refit mechanism
probabilities. No new untouched-2025 claim is available.

## What tracking and value models add

Yurko et al. [GD20], §§3–4 and 6, predict ball-carrier endpoints using positions,
speed, direction and spatial features, comparing linear, boosted and neural
models. Their conditional-density extension illustrates multimodal outcomes and
integrating value over a full distribution rather than valuing only its mean.
The density extension is a proof of concept, and their discussion leaves special
teams and fumble hazards for future work. These within-play observations are
valuable for evaluation but unavailable to this repo's pre-snap kernel. The
transferable idea is distributional prediction and honest information timing,
not adding realized tracking features to a pre-snap query.

Carter and Machol [CM71], pp.541–542, estimate possession values with scoring
outcomes and future possession locations, aggregating field position into ten
strips for sample size. They explicitly acknowledge omitted post-score kick value.
This establishes the value-of-field-position tradition; it does not provide a
modern physical yardage density or a full special-teams model.

Yurko, Ventura and Horowitz [YVH19], extended edition §3.1, estimate seven
same-half next-score probabilities with multinomial logistic regression, then
weight them by score values. Down, time, yard line, yards to go, goal-to-go and
interactions describe the game situation. Their context-sensitive EP target is
appropriate for valuation, but its predictors and response do not match our
physical transition contract. Borrow the separation between probabilities and
value; do not substitute an EP forecast for a sample of the next play.

## Penalties: occurrence, missing intent, and enforcement

### What the papers actually solve

Farnell [F23], “Context, Data & Methodology” and “Results,” studies crowd effects
on false starts and defensive offside/encroachment/neutral-zone infractions in
2018–2020 play-by-play. The outcomes are narrow binary foul indicators on an
eligible recorded-play sample with game-context controls. This provides a
precedent for modeling specific pre-snap foul incidence. It does not supply
unobserved intended calls, a complete ready-for-play risk set, or final live-ball
enforcement. Its crowd-effect question also differs from our action-conditioned
generative task.

Teich, Lutz and Kassarnig [TLK16], §4, reject penalty-affected description strings
in their play-outcome prediction pipeline. This is an exclusion solution for a
cleaner prediction cohort; it leaves the foul branch outside that model.
Their §8 also recognizes that only the chosen play's result is observed. More
play-description detail does not resolve counterfactual actions by itself.

Romer [R06], §III.A (pp.347–348), deliberately includes blocked/muffed kicks and
kicks nullified by penalties when estimating the value of deciding to kick.
Yet §III.D, footnote 13 (p.354), excludes 28 decision-comparison cases where a
pre-snap penalty obscures intent. This is a particularly useful distinction:
including observed penalty consequences in decision value is possible without
claiming to identify every missing intended action. His smoothed kick-value
target is not a joint foul/yardage sampler.

### What this means for our penalty problem

No inspected source supplies the full intended-action-conditioned hazard plus
adjudication needed to complete this repo's transition law. That is a bounded
review result, not proof that no such paper exists. [Our audit](explainable/penalty_report.md)
already separates live nullification, no-snap evidence, declined, offsetting and
compound cases and shows sensitivity to unknown-action allocation. Keep that
distinction instead of calling selected-record foul fractions population hazards.

There are at least four separate quantities to learn or supply:

1. A defined pre-whistle opportunity and its intended offensive/special-team call.
2. Whether/when a foul occurs, including events without a snap.
3. Foul team/type and accepted, declined, offsetting or compound disposition.
4. Final enforced spot, down/first-down ruling, possession, score and clock ruling.

An EPA difference between before/after states answers none of the missing
occurrence-denominator questions. Neither does applying a fixed five- or ten-yard
shift. The next executed call is selected after enforcement and cannot simply be
used as the original intended action. No-snap interruptions also require a clock
and retry opportunity definition before a per-opportunity rate is meaningful.

**Proposed approach:** preserve fail-closed coverage checks, seek linked
gamebook/film/intended-call and opportunity evidence, and independently audit
annotation accuracy. If those data remain unavailable, define an explicit
exogenous pre-snap scenario and a separately conditional live-play foul model;
report controller results across assumptions. This is an assumption-driven
sensitivity model, not identification from public PBP. Foul enforcement should
remain a versioned rules component with compound-case tests.

## Kicking: success probability is only one branch

### Field goals and kicker ability

The accessible abstract of Pasteur and Cunningham-Rhoads [PC14] describes a
multivariate logistic make-probability model and replacement-based kicker
evaluation, rather than ranking kickers by raw percentage. Osborne and Levine
[OL17, abstract only] shrink player-specific success estimates toward a
distance-dependent population curve and compare link functions. These are direct
precedents for distance adjustment and partial pooling already explored in our
[kicker study](explainable/kicker_report.md). Full methods access is needed before
copying their priors, exclusions or treatment of attempt selection.

The repo has already tested monotone distance curves, roof/weather proxies and
strictly historical shrunk kicker offsets. The retained simpler models reflect
their declared uncertainty rules, not a finding that weather or kicker ability
cannot matter. Game-level wind speed is not kick-time headwind; a fitted player
offset can also absorb team, holder, stadium and historical selection effects.
The literature does not justify substituting unavailable or post-outcome fields.

For a full chosen field-goal action, a coherent proposed factorization is:

```text
P(foul/ordinary branch | intended kick, physical context)
  × P(block/make/miss/recovery mechanism | branch, physical context)
  × P(possession, enforced spot, return, timing | mechanism, physical context)
```

Each factor needs a compatible denominator. A make probability estimated only
on clean unblocked attempts can refine that conditional branch, but cannot be
used as the unconditional probability of three points. Historical coaches select
attempts by distance, conditions and available kicker; a probability fit to their
attempts does not establish extrapolation to every action the controller might
choose. Use support diagnostics and explicit transport assumptions. Tries and
fair-catch/free kicks need their own mechanics and cohorts.

### Punts and kickoffs

Pasteur et al. [PH18, abstract only] evaluate punts using field position,
touchbacks, hang time, coverage and environment, producing EPA-based metrics.
This motivates separating the kick's flight from the coverage/return outcome.
Hang time is a realized measurement, so a pre-snap simulator must generate it
jointly or integrate it out. The abstract does not establish a full generative
punt model, its penalty treatment, or its rare-event calibration.

Weld and Leemis [WL17], §4, provide an accessible kickoff example: a mixture of
rule-fixed spots/scoring endpoints and a smoothed returned-ball location density,
using 2016 data. They also show an onside-kick-related mode. The useful structural
lesson is to retain discrete masses and distinct mechanisms. Their one-dimensional
location variable alone cannot distinguish all possession/scoring outcomes at
the same spot, and the historical frequencies/placements are not current-rule
parameters. In particular, a KDE must not blur a touchback atom into surrounding
ordinary field locations.

Our kernel already distinguishes kick mechanisms and uses net enforced movement,
including returns and possession flips. The remaining task is to validate coherent
joint distributions and rare-rule branches, not to replace net displacement with
gross kick length. Separate punt/kickoff cohorts and rule regimes, generate or
resolve recovery chains, and validate terminal event × possession × spot. For
kickoffs, this repo explicitly documents 2024/2025 rule breaks; conditioning only
on a touchback spot does not encode all landing-zone, eligibility and strategic
changes. Era-specific fitting or a richer rule-context contract needs declared
support and validation. This review supplies no new current-rule ruling.

## Research priorities

These studies would extend the current evidence while preserving the saved artifacts.

| Priority | Work | Evidence needed before promotion |
| --- | --- | --- |
| 1 | Resolve penalty exposure and intended-action coverage, or declare an external scenario model | Linked opportunities, labels and adjudications; sensitivity to missing actions; no unsupported population-hazard claim |
| 2 | Benchmark a parametric integer-yard completion against v6 | Matched chronological cohorts, proper scores, full legal support and goal-line calibration |
| 3 | Complete kick mechanism/endpoint factorization | Separate clean makes from blocks/fouls/returns; possession and enforced spots; era-specific support |
| 4 | Audit tactical transport under the broad-action abstraction | Declared pre-snap context, common support, stratified residuals and policy sensitivity; predictive gain alone is not causal identification |
| 5 | Close joint timing and recovery-chain gaps | Coherent outcome/elapsed-time/possession samples and end-to-end rules checks |

The repository already has a [context study](explainable/presnap_report.md),
[field-goal environment study](explainable/field_goal_report.md), and
[historical-kicker study](explainable/kicker_report.md). Their weak or negative
results are evidence to preserve, not omissions to rediscover. Literature
motivates better measurements and comparators; it does not override their
matched-cohort decisions.

## Sources and reading scope

This is a targeted narrative review of American football, not a systematic review
or an exhaustive novelty search. Searches combined football/NFL with transition,
yardage, censoring, end zone, penalties, field goals and special teams, followed
references to relevant primary work, and distinguished papers from official rules
and software documentation. Full-text access limits are stated per entry.
No claim that an issue is absent from *all* football research follows from this
sample. Bibliographic year follows the published version when available.
Parallel GPT-6 Luna readers at medium reasoning covered boundaries/value models,
penalties and special teams; the synthesis also checked accessible primary text
and repository code directly. Access through publisher, preprint and author
copies differed: a failed reader download is not evidence that no copy exists.

- **[BW23]** Preston Biro and Stephen G. Walker (2023). “Parametric modeling and
  analysis of NFL run plays.” *Journal of Sports Analytics* 9, 205–220.
  [DOI/full text](https://journals.sagepub.com/doi/full/10.3233/JSA-220657).
  Read especially §§2.1–2.5 for selection, support and touchdown mixture.
- **[GD20]** Ronald Yurko, Francesca Matano, Lee F. Richardson, Nicholas Granered,
  Taylor Pospisil, Konstantinos Pelechrinis and Samuel L. Ventura (2020).
  “Going deep: models for continuous-time within-play valuation of game outcomes
  in American football with tracking data.” *JQAS* 16(2), 163–182.
  [DOI](https://doi.org/10.1515/jqas-2019-0056);
  [full-text preprint](https://arxiv.org/html/1906.01760).
  Read §§3–4 and 6; preprint version v3 (2019), published paper 2020.
- **[CM71]** Virgil Carter and Robert E. Machol (1971). “Technical Note—Operations
  Research on Football.” *Operations Research* 19(2), 541–544.
  [DOI](https://doi.org/10.1287/opre.19.2.541);
  [full-text scan](https://supermariogiacomazzo.github.io/STOR538_WEBSITE/Articles/Football/Football_CarterMachol.pdf).
  Inspected pp.541–542 on state aggregation and omitted kicks.
- **[WL17]** Christopher Weld and Lawrence Leemis (2017). “Modeling Mixed Type
  Random Variables.” *Proceedings of the Winter Simulation Conference*,
  1595–1606. [Full text](https://www.informs-sim.org/wsc17papers/includes/files/126.pdf).
  Read §4 (pp.1599–1601), the 2016 kickoff endpoint-mixture example.
- **[C16]** Keith Curtis (2016). “Using the Kaplan-Meier Product-Limit Estimator
  to Adjust NFL Yardage Averages.” *SAS Global Forum*, paper 2101-2016.
  [Full text](https://support.sas.com/resources/papers/proceedings16/2101-2016.pdf).
  Read pp.1–2, 8 and 17–19 for assumptions, mean calculation, maximum-observation
  recoding and safety extension. Conference/practitioner source, not a validation
  of a controller-ready NFL transition model.
- **[YVH19]** Ronald Yurko, Samuel Ventura and Maksim Horowitz (2019).
  “nflWAR: a reproducible method for offensive player evaluation in football.”
  *JQAS* 15(3), 163–183. [DOI](https://doi.org/10.1515/jqas-2018-0010);
  [extended preprint](https://arxiv.org/abs/1802.00998).
  Reader inspected extended edition §3.1 and its EP subsections; section numbering
  and scope refer to that edition.
- **[F23]** Alex Farnell (2023). “False Start? An Analysis of NFL Penalties With
  and Without Crowds.” *Journal of Sports Economics* 24(6), 695–716.
  [DOI](https://doi.org/10.1177/15270025221148997);
  [author-posted full text](https://mural.maynoothuniversity.ie/id/eprint/18836/1/AlexanderFarnelFalse2023.pdf).
  Reader inspected introduction, context/data/methodology and results (PDF pp.1–12).
- **[TLK16]** Brendan Teich, Roman Lutz and Valentin Kassarnig (2016).
  “NFL Play Prediction.” [arXiv:1601.00574](https://arxiv.org/html/1601.00574).
  Preprint/report; reader inspected §§1–8 and conclusion, especially §4 on
  penalty-description exclusion and §8 on counterfactual outcomes.
- **[R06]** David Romer (2006). “Do Firms Maximize? Evidence from Professional
  Football.” *Journal of Political Economy* 114(2), 340–365.
  [DOI](https://doi.org/10.1086/501171);
  [author full text](https://eml.berkeley.edu/~dromer/papers/JPE_April06.pdf).
  Inspected the framework and targeted passages in §§II–III, especially §III.A
  pp.347–348 and §III.D footnote 13 p.354.
- **[PC14] — limited access.** R. Drew Pasteur and Kyle Cunningham-Rhoads (2014).
  “An expectation-based metric for NFL field goal kickers.” *JQAS* 10(1), 49–66.
  [DOI/publisher](https://www.degruyterbrill.com/document/doi/10.1515/jqas-2013-0039/html).
  Abstract, citation and available appendix inspected; full methods not verified.
  Claims above are restricted to the abstract's logistic success/replacement
  framework, not its exact covariates, seasons or selection adjustment.
- **[OL17] — limited access.** Jason A. Osborne and Richard A. Levine (2017).
  “Shrinkage estimation of NFL field goal success probabilities.” *Journal of
  Sports Analytics* 3(2), 129–146. [DOI](https://doi.org/10.3233/JSA-16140).
  Reader inspected metadata/abstract, not full methods. Shrinkage/link-function
  descriptions are abstract-level evidence; the target's exact eligibility and
  attempt-selection treatment remain unverified.
- **[PH18] — limited access.** R. Drew Pasteur, Emily Howerton, Preston Pozderac,
  Stuart Young and Jonathan Moore (2018). “A flight-based metric for evaluating
  NFL punters.” *Journal of Sports Analytics* 4(3), 201–213.
  [DOI](https://doi.org/10.3233/JSA-180164).
  Metadata/abstract inspected, including its 2013 sample and listed physical
  variables; full joint-outcome construction, exclusions and validation unverified.
- **[GPH26] — limited access.** Amanda K. Glazer, Layla Parast and Mevin B. Hooten
  (2026). “Beyond the Yard Line: Accommodating Rounded Sports Data in Statistical
  Models.” *The American Statistician* 80(3), 443–452.
  [DOI](https://doi.org/10.1080/00031305.2025.2604812);
  [author code](https://github.com/akglazer/rounded-sports-data).
  Publisher abstract/metadata and code README inspected; full text returned 403.
  The abstract concerns recorded integer yardage and football-specific rounding;
  do not infer its complete likelihood or end-zone solution from this access.
  Before adopting any continuous-to-integer model, inspect that measurement model
  and verify which rounding convention our endpoint labels actually use.
