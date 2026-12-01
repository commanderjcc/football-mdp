# Value models, uncertainty, and transition assumptions

Read alongside the [main comparison](../literature-review.md). These four primary
works add evidence about downstream use of physical transitions. They are distinct
papers, not four alternative versions of one paper. Review date: 2026-12-01.
The preprint versions below were inspected; publication metadata were checked
through OpenAlex. None supplies a complete NFL rules engine.

## V1 — Drive weighting, team mixture, and model uncertainty

Ryan S. Brill, Ryan Yee, Sameer K. Deshpande and Abraham J. Wyner (2024),
“Moving from Machine Learning to Statistics: the case of Expected Points in
American football.” Research preprint,
[arXiv:2409.04889v1](https://arxiv.org/html/2409.04889v1).
**Access:** primary full text, §§2–4 inspected, including Tables 1–4 and the
catalytic-prior algorithm. **Data:** 2010–2022 NFL PBP; drive-outcome probabilities.

The authors distinguish an average team from a random observed play, since teams
and drives contribute unequal numbers of plays. They compare drive subsampling
and inverse-drive-length weighting, include team-quality context, and study
bootstrap prediction-set coverage. A catalytic prior regularizes a flexible model
toward synthetic outcomes from a simpler model, trading accuracy for smoother
behavior. Their random drive splits differ from this repo's chronological
development. Team/context standardization and uncertainty in fitted probabilities
are useful questions here; inverse-drive weighting is not automatically appropriate
for a one-play physical target. Existing game-bootstrap score intervals do not
quantify every query's model uncertainty. Their pre-game point spread is also
outside our kernel's allowed feature contract.

## V2 — Fourth-down recommendation uncertainty and explicit approximations

Ryan S. Brill, Ronald Yurko and Abraham J. Wyner (2025), “Analytics, Have Some
Humility: A Statistical View of Fourth-Down Decision Making.” *The American
Statistician*. [DOI](https://doi.org/10.1080/00031305.2025.2475801);
[primary preprint](https://arxiv.org/html/2311.03490).
**Access:** full-text §§2.1–2.5, 3 and 5 inspected. **Data:** primary WP fitting
sample 2006–2021, with separately described held-out years.

The decision model combines WP with punt, field-goal and conversion submodels and
bootstraps recommendations. In §2.5 the punt model estimates a mean next spot;
the FG model uses a distance spline and kicker quality and adds 500 synthetic
long missed kicks to reduce implausible extrapolation. Section 2.3 simplifies
value integration by plugging in conditional means and uses a historical kickoff
touchback location. Section 5 acknowledges model uncertainty and unobserved play
calls. Useful transfers are recommendation stability and explicit extrapolation
assumptions. The mean substitutions, fixed historical kickoff placement and
synthetic misses are approximations to benchmark, not validated full kick laws.
Their sampling uncertainty analysis does not identify causal outcomes under new
play-calling policies.

## V3 — A simulator with known truth for evaluating WP estimation

Ryan S. Brill, Ronald Yurko and Abraham J. Wyner (2025), “Exploring the difficulty
of estimating win probability: a simulation study.” *Journal of Quantitative
Analysis in Sports*. [DOI](https://doi.org/10.1515/jqas-2024-0130);
[primary preprint](https://arxiv.org/html/2406.16171).
**Access:** full-text §2's model/data construction, targeted bias/variance and
bootstrap passages, and §3 inspected. **Data:** synthetic random-walk football,
not an NFL transition fit.

The authors know the generating WP function and vary how many correlated rows
from each game are retained. They evaluate estimation error, effective sample
size and bootstrap coverage against known truth. This separates calibration and
estimation error questions that NFL observations alone cannot fully answer. The
toy game moves a ball one step at a time and resets after a boundary score; it
does not model real downs, penalties or kicks. A comparable synthetic harness
could test whether our uncertainty procedure detects known transition misspecification.
It would validate that procedure under the chosen generator, not prove NFL
realism. Their shared-final-winner dependence does not imply that distinct
physical-play outcomes all share one response label.

## V4 — Risk preferences with an empirical MDP

Nathan Sandholtz, Lucas Y. Wu, Martin L. Puterman and Timothy C. Y. Chan (2024),
“Learning risk preferences in Markov decision processes: An application to the
fourth down decision in the national football league.” *The Annals of Applied
Statistics*. [DOI](https://doi.org/10.1214/24-AOAS1933);
[primary preprint](https://arxiv.org/html/2309.00756).
**Access:** full-text §§3.1–3.2, 4.1 and 5.1 inspected. **Data:** 2014–2022 NFL PBP.

The model uses possession, down, ten-yard field bins and binned yards-to-go,
separate scoring states, and empirical transition proportions. It infers a
quantile-based objective explaining fourth-down choices under a fixed future
policy. Tries are folded into a 6.95-point average touchdown reward; time, score
and timeouts are omitted from the MDP state for tractability and sparsity. These
are explicit simplifications for a risk-preference study. The repo could consume
its own outcome distribution in a risk-sensitive controller, but should retain
separate try phases and should not mistake an estimated historical policy for
controlled dynamics. This paper conditions transition counts on down/distance;
it does not justify omitting those variables from our learned kernel.

## Search record and limits

OpenAlex queries: “football expected points model uncertainty selection bias”,
“Analytics have some humility a statistical view fourth down decision making”,
“Exploring difficulty estimating win probability simulation study Brill”, and
“NFL fourth down decision making risk quantile regression”. References from V1
and V2 led to companion distributional work and V4. Primary arXiv HTML supplied
the inspected text. Published and preprint versions count once per work; dates
above distinguish publication year from the earlier arXiv identifier. No
publisher-only methods were inferred from bibliographic records.
