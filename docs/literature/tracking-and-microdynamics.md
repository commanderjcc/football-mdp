# Tracking data, inferred calls, and within-play mechanics

These primary studies answer what richer player-level data can add. Their
post-snap conditioning is different from the repository's pre-snap physical
kernel. A model that evaluates a defender after a catch does not forecast that
catch before the snap. Review date: 2026-12-01. Published/preprint versions count
once per work. The [main review](../literature-review.md) separately covers
*Going Deep*; it is not counted again below.

## T1 — Probabilistic coverage labels

Rishav Dutta, Ronald Yurko and Samuel L. Ventura (2020), “Unsupervised methods
for identifying pass coverage among defensive backs with NFL player tracking
data.” *Journal of Quantitative Analysis in Sports*.
[DOI](https://doi.org/10.1515/jqas-2020-0017);
[primary preprint](https://arxiv.org/html/1906.11373).
**Access:** full-text §§3.1–3.2, 4 and 5 inspected. **Data:** first six weeks of
2017, with player motion and event annotations.

The authors infer man/zone-like cornerback clusters using Gaussian mixtures and
relative-motion features across phases of the play. Probabilistic membership
allows ambiguous or changing coverage; animations provide football interpretation
of the unlabeled groups. Cross-validation measures clustering stability rather
than independently labeled intended-call accuracy. This could enrich historical
outcome audits or a latent defense model, but it does not recover an observed
defensive instruction before the snap. The paper's disguised/read-and-react
examples explain why a realized coverage label can differ from pre-snap appearance.
It does not estimate a full offensive-action-conditioned transition, a foul risk
set, or kick outcomes. Retain that distinction before adding charted coverage to
our kernel's predictors.

## T2 — An interpretable continuous pressure measurement

Quang Nguyen, Ronald Yurko and Gregory J. Matthews (published online 2023),
“Here Comes the STRAIN: Analyzing Defensive Pass Rush in American Football with
Player Tracking Data.” *The American Statistician*.
[DOI](https://doi.org/10.1080/00031305.2023.2242442);
[primary preprint](https://arxiv.org/html/2305.10262).
**Access:** full-text §§2, 3.1–3.2 and 5 inspected. **Data:** first eight weeks
of 2021, using Big Data Bowl 2023 tracking and PFF roles.

STRAIN measures closing speed relative to current rusher–quarterback distance
at each frame. A multilevel model adjusts play-level averages for rusher,
blocker, teams and context; drive resampling supplies uncertainty. The study
uses frames until a throw or sack and excludes multiple-quarterback plays.
This offers a measurable pressure mechanism instead of treating sacks alone as
pass-rush quality. For a pre-snap simulator, future pressure must be generated
or integrated out. The authors explicitly avoid directly conditioning on throw
time because it depends on both pressure and unobserved play design. That is a
useful precedent for respecting joint timing/outcome dependence here, rather
than attaching unrelated duration marks to a synthetic endpoint. It is a
player-evaluation model, not a full dropback generator.

## T3 — Conditional YAC density and hypothetical defenders

Ronald Yurko, Quang Nguyen and Konstantinos Pelechrinis (2026), “NFL ghosts:
A framework for evaluating defender positioning with conditional density
estimation.” *The Annals of Applied Statistics*.
[DOI](https://doi.org/10.1214/25-AOAS2132);
[primary preprint](https://arxiv.org/html/2406.17220).
**Access:** full-text §§2–3 and 5 inspected. **Data:** 2018 passing tracking,
restricted to 10,363 completed passes meeting feature/cohort requirements;
linemen are absent from that tracking release.

Random forests estimate receiver YAC densities and two-dimensional hypothetical
defender locations, enabling value integration over a baseline distribution.
Section 3.1 evaluates YAC on a one-yard grid from a limited loss range to the
goal distance plus two yards of padding, then normalizes grid values. This is
an explicit practical boundary treatment to compare with our scoring atoms and
integer-support guarantees, not evidence that arbitrary kernel padding is a
validated legal-endpoint model. The authors acknowledge that moving one defender
while fixing teammates simplifies coordinated defense. Conditioning on an
observed completion also omits target/catch selection. Hypothetical player
replacement under this model does not identify every intervention on defensive
calls or personnel.

## T4 — Contact windows and fractional tackles

Quang Nguyen, Ruitong Jiang, Meg Ellingwood and Ronald Yurko (2025), “Fractional
tackles: leveraging player tracking data for within-play tackling evaluation in
American football.” *Scientific Reports*.
[Primary full text/DOI](https://doi.org/10.1038/s41598-025-85993-1).
**Access:** Methods and Discussion inspected, including cohort selection,
contact-window definition and credit assignment. **Data:** first nine weeks
of 2022; 5,539 running-back rushes in the analysis.

The framework identifies possible contact windows from spatial proximity, values
unrecovered reductions in the carrier's forward velocity, and divides credit
among frames and defenders. The authors acknowledge uncertain physical contact,
equal-credit assumptions, offensive targeting/selection and temporal dependence
between windows. Its output evaluates realized defense; it is not a tackle hazard
or a pre-snap rushing-yard distribution. This is useful as a richer outcome
annotation or a component of a future movement model. It does not establish that
one can sample independent contact, yardage and duration components while
preserving their joint law. The chosen tracking thresholds and selected RB
cohort also cannot simply be transferred to sacks, quarterback runs or returns.

## T5 — Hypothetical passes and missing future covariates

Sameer K. Deshpande and Katherine Evans (2020), “Expected hypothetical completion
probability.” *Journal of Quantitative Analysis in Sports*.
[Primary article/DOI](https://doi.org/10.1515/jqas-2019-0050).
**Access:** institutional full text §§1–2, 3.1 and 4 inspected. **Data:** first six
weeks of 2017 tracking; completion model based on 4,913 passes.

The authors compare Bayesian logistic regression with BART, then average
completion predictions over empirically imputed inputs that are unobserved for
hypothetical passes. Posterior draws also propagate fitted-model uncertainty.
Crucially, §1 distinguishes this use of “counterfactual” from a causal treatment
intervention. Section 4 calls the marginal empirical imputation a simple starting
point and proposes modeling the missing inputs jointly with observed context.
This is closely related to our problem of coherent synthetic outcomes and marks:
using individually realistic values does not establish their appropriate joint
law for the new context. It offers a way to expose missing future observations
and uncertainty, not a solution to missing intended actions on no-snap penalties.
Its within-play target, catch-time inputs and random validation splits also
differ from the repo's pre-snap chronological benchmark.

## Search and comparison limits

Google Scholar query: `"NFL" "coverage" "Yurko"`; primary arXiv links and
publisher DOIs, including the *Fractional tackles* full text, were followed,
with OpenAlex used to verify titles/authors and
publication metadata. These are methodological comparators, not independent
validation on this repository's cohorts. The main transfers are uncertain
historical annotations, interpretable physical measurements, and integration
over full outcome distributions. None alone repairs missing penalty exposures,
provides a pre-snap intended-call feed, or establishes complete joint NFL dynamics.
An additional Scholar query, `Deshpande Evans quarterback decision making
football`, located T5; its publisher methods were read through BYU.
