# Yardage, transitions, and football decisions

Companion to the [main review](../literature-review.md). Review date: 2026-12-01.
This is a targeted, source-level review, not a systematic search. The corpus below
has **9 distinct works**, including one chapter awaiting full text. Versions and citations are deduplicated: Romer's 2002
NBER WP 9024 is an earlier version of the 2006 JPE article and counts once;
Goldner's 2012 article is not Daniel Goldner; Biro and Walker's 2022 RL paper
and 2023 run / 2024 target-outcome papers are separate studies. Brill et al. and
Sandholtz et al. are already reviewed in [value and validation](value-and-validation.md)
and are linked there rather than counted again.

The repo contract is a pre-snap, action-conditioned physical transition kernel,
with rules and game-state updates handled separately. Its learned kernel does not
condition on down, distance, score or clock. That is an explicit averaging choice,
not a claim that tactics are invariant. These papers often condition on such
context; their results cannot be read as support for removing it. A value or
play-choice model also is not itself a complete transition sampler.

## Evidence by work

### 1. Biro & Walker (2023), NFL run-yardage distribution

Preston Biro and Stephen G. Walker, “Parametric Modeling and Analysis of NFL Run
Plays,” *Journal of Sports Analytics* 9(3) (2023), 205–220. DOI
[10.3233/JSA-220657](https://doi.org/10.3233/JSA-220657).
**Access/read:** primary full-text §§2.1–2.5 inspected in the main review; cohort
and exclusions checked there. **Data/target:** 2017–2018 NFL play-by-play, clean run-play
yards, with a touchdown endpoint component; not all actions or a joint next-state
law. **Features/timing:** down, distance, line of scrimmage and team effects are
used, available before the play in the analysis. **Method:** Bayesian skew-t
yardage distribution with geometry restrictions and a separate touchdown point
mass; posterior estimation allows team deviations from league behavior. **Special
events:** penalties, scrambles, kneels and selected tactical extremes are excluded;
the model does not represent the complete penalty, turnover, kick or safety
transition. **Repo comparison:** the explicit shape and hierarchical pooling are
direct clean-run comparators for integer completion, but tactical context and a
continuous density must be adapted to the repo's recorded integer target and
feature contract. This is not a forecast of all legal outcomes.

### 2. Biro & Walker (2022), reinforcement-learning play calling

Preston Biro and Stephen G. Walker, “A Reinforcement Learning Based Approach to
Play Calling in Football,” *Journal of Quantitative Analysis in Sports* 18(2),
97–112 (2022). DOI
[10.1515/jqas-2021-0029](https://doi.org/10.1515/jqas-2021-0029).
**Access/read:** full text via BYU, §§1–3.2 and targeted results passages.
**Data/target:** 2017–2018 regular-season nflscrapR play-by-play used to optimize
scoring utility, not a fully specified new physical yardage likelihood.
**State/features/timing:** down, distance to first down and
line of scrimmage; action classes mainly run/pass, with punt and field goal in
special states; the state is known before each play. **Method:** modified value
iteration over a semi-ordered MDP, with scoring rewards and negated opponent
utilities for possession changes; transition fitting is not discussed in depth,
but §2 mentions observed outcomes and informative priors. Authors compare
optimized actions with observed team choices. They argue rare
transitions can be left at their observed low frequency instead of smoothing,
contrasting Goldner (2017), a later work than the 2012 paper below. **Events:**
touchdowns are approximated as seven points; FG outcomes are made/missed with a
simplified turnover spot. Muffed-punt recovery mass uses a representative location
at the punt-distance mode. No explicit penalty mechanism is described in the
inspected text. Clock/score are left for extensions. **Repo comparison:** a
downstream decision layer can consume transition distributions, but the paper's
drive-value result cannot validate a transition kernel. Sparse state-action cells
and its choice to leave unobserved transitions near zero differ from the repo's
explicit positive-support repair.

### 3. Biro & Walker (2023 online; issue 2024), target-outcome pass calls

Preston Biro and Stephen G. Walker, “Play Call Strategies and Modeling for Target
Outcomes in Football,” *The American Statistician* 78(1), 66–75 (2024). DOI
[10.1080/00031305.2023.2223582](https://doi.org/10.1080/00031305.2023.2223582).
**Access/read:** full text via BYU; §§1–3, cohort, event/route mixture and targeted
results/discussion passages inspected. Online publication 12 July 2023.
**Data/target:** Fall 2021 Presbyterian College (FCS) playbook and pass plays;
the probability of reaching a requested minimum yardage, rather than NFL-wide
next-state prediction. **Features/timing:** named play/action and target threshold;
playbook identity is available at call time. The analysis does not fit a broad
NFL game-state transition. **Method:** generalized-gamma yardage models feed a
random-utility formulation with binary success/failure at a user-specified target;
select plays using target-success utilities. Empirical illustration ranks
named plays over several target-yard thresholds. **Events:** the 568-play
designed-pass cohort removes penalty-nullified plays; incompletions, interceptions
and sacks are grouped as unsuccessful outcomes for the target objective.
Touchdowns and scrambles have separate mixture components. Route types share
generalized-gamma gain models with shifts for some negative gains; Dirichlet
weights pool play-specific event frequencies. **Repo comparison:** shows
how a full conditional yardage distribution supports many target queries. It is
small-team, playbook-specific, short-horizon evidence, not a transportable NFL
physical kernel. The paper explicitly notes that the run model was developed in
their separate 2023 work.

### 4. Goldner (2012), absorbing Markov drive model

Keith Goldner, “A Markov Model of Football: Using Stochastic Processes to Model a
Football Drive,” *Journal of Quantitative Analysis in Sports* 8(1)
(2012). DOI [10.1515/1559-0410.1400](https://doi.org/10.1515/1559-0410.1400).
**Access/read:** publisher full text via BYU, data and state-construction sections
and transition/absorption methods. **Data/target:** 2005–2009 NFL play-by-play,
about 200,000 plays and 30,000 drives; drive-ending probabilities, expected plays
to absorption and expected points. **State/features/timing:** down, distance and
yard line, discretized in five-yard bins; play class is not a state feature and
the paper describes next state from aggregate observed transitions. **Method:**
finite absorbing Markov chain; observed state transitions yield an empirical
matrix, with transient and terminal states used for absorption probabilities and
expected duration. **Events:** terminal categories include touchdown, field goal,
safety, missed field goal, fumble, interception, turnover on downs, punt and end
of half/game. Pages 11–12 and footnote 7 distinguish overall team value from
run/pass value because pre-snap penalties recorded as No Play and aborted snaps
also contribute. Five-yard state aggregation is used for adequate frequencies;
this is not a foul-adjudication or event-level enforcement model. **Repo comparison:**
an early direct precedent for drive-level Markov valuation, but aggregation and
historical rules differ from exact-yard physical sampling and the repo's separated
rule engine.

### 5. Chan, Fernandes & Puterman (2021), points-gained value functions

Timothy C. Y. Chan, Craig Fernandes and Martin L. Puterman, “Points Gained in
Football: Using Markov Process-Based Value Functions to Assess Team Performance,”
*Operations Research* 69(3), 877–894 (2021). DOI
[10.1287/opre.2020.2034](https://doi.org/10.1287/opre.2020.2034).
**Access/read:** author manuscript from the [Toronto repository](https://utoronto.scholaris.ca/bitstreams/f0fc6a3e-f941-4955-bde3-408dd783e1f2/download),
§§3–4, 5.1–5.3 and the points-gained definition inspected. The outlined PDF
required rendered-page OCR; mathematical details were checked against the page
images where needed. **Data/target:** 164,299 plays from four regular seasons,
2013–14 through 2016–17 in the paper's notation, from NFLsavant; state value and
points gained for team performance. **Features/timing:** down and exact yard line,
plus kickoff states; yards-to-go, time, score and past decisions are omitted for
sample size. **Method:** an infinite-horizon Markov reward process; empirical
next-state frequencies are resampled to form transition matrices and value
distributions. The value function represents excess reward relative to steady
state, and points gained uses a Bellman value difference. **Events:** §3.2
explicitly includes penalty transitions that repeat a down or award a first down
without ten yards. Scores carry immediate reward and lead into kickoff states;
tries are averaged into a 6.97-point touchdown reward. **Repo comparison:** this
is a concrete example of absorbing recorded penalty consequences into empirical
state transitions, rather than generating foul clauses and enforcing rules.
It averages over historical action choices and does not identify an intended-call
hazard. Its recurrent model includes post-score field position, unlike a
drive-ending model, but remains a coarse valuation process rather than this
repo's action-conditioned physical law. The paper also observes value changes
across historical touchback/try rule changes (§5.3).

### 6. Patek & Bertsekas (1998), approximate policy iteration

Steven D. Patek and Dimitri P. Bertsekas, “Play Selection in American Football:
A Case Study in Neuro-Dynamic Programming,” Springer book chapter,
pp. 189–213 (1998). **Access/read:** cited and bibliographically
verified in Biro & Walker (2024), but chapter methods were not independently
retrieved; details remain a targeted library retrieval item. **Data/target:**
described in the inspected citation context as American-football play
recommendation; cohort and response data not verified. **Features/timing:** exact
state/action design not verified. **Method:** chapter title establishes a
neuro-dynamic-programming case study; the specific late-game model, state,
features, and approximation are not claimed here without chapter text. **Events:**
penalty, kick and terminal-state handling unknown. **Repo comparison:** plausible
strategic/approximate dynamic-programming precedent, not evidence for a yardage
transition model until full methods are inspected.

### 7. Romer (2006), fourth-down choice and expected points

David Romer, “Do Firms Maximize? Evidence from Professional Football,” *Journal
of Political Economy* 114(2), 340–365 (2006), DOI
[10.1086/501171](https://doi.org/10.1086/501171); earlier NBER Working Paper 9024
(2002). **Access/read:** published article methods sections reviewed in the main
document's §III; this is one work, not two. **Data/target:** NFL play-by-play and
fourth-down decisions; expected points from kicking versus attempting a first
down. **Features/timing:** field position and fourth-down distance define the
decision; the decision is made before the outcome. **Method:** estimate scoring
value by outcome and field position, then compare kick and go-for-it expected
values against observed decisions. **Events:** §III.A includes blocked/muffed kicks
and kicks nullified by penalties in kick value; §III.D footnote 13 excludes 28
comparisons where a pre-snap penalty obscures intent. Thus consequences can enter
decision value without identifying every intended action. **Repo comparison:**
useful treatment of action choice and selected penalty cases, but expected-value
components are not a complete kick/penalty transition distribution. See the main
review for details; DOI 10.1111/j.1467-937X.2009.00550.x is unrelated and is not
Romer's DOI.

### 8. Kovash & Levitt (2009), strategic play selection

Kenneth Kovash and Steven D. Levitt, “Professionals Do Not Play Minimax: Evidence
from Major League Baseball and the National Football League,” NBER Working
Paper 15347 (2009); DOI
[10.3386/w15347](https://doi.org/10.3386/w15347). **Access/read:**
[NBER full text](https://www.nber.org/system/files/working_papers/w15347/w15347.pdf),
§II and footnotes 11–14 inspected. **Data/target:** STATS Inc. 2001–2005 NFL
data; 127,885 retained run/pass plays, used to test minimax implications and
serial dependence rather than forecast a yardage law. **Features/timing:**
recorded offensive run/pass choice, down/distance/field position, team effects
and context; defensive response is discussed, not observed as a complete
defensive-call label. **Method:** a flexible same-half score-change regression
defines play success; adjusted run/pass payoffs and serial correlation test
strategic predictions. **Events:** excludes fourth down, late-half, overtime,
kneels, quarterback runs and pre-play penalties where intent is ambiguous.
Footnote 12 incorporates within-play penalty yards into its adjusted-yardage
measure, credits touchdowns inside ten yards with a full ten, and assigns
interceptions −45 yards. These are performance-measure conventions, not
physical endpoints or full possession transitions. **Repo comparison:**
relevant warning about strategic adaptation and policy transport: historical
action-conditioned distributions can shift when play selection changes. It does
not imply the repo's tactics may be omitted, nor supply a replacement transition
kernel.

### 9. Jordan, Melouk & Perry (2009), opposing choices and updated information

Jeremy D. Jordan, Sharif H. Melouk and Marcus B. Perry, “Optimizing Football
Game Play Calling,” *Journal of Quantitative Analysis in Sports* 5(2), Article 2
(2009). [DOI](https://doi.org/10.2202/1559-0410.1176).
**Access/read:** BYU publisher full text, §3 and targeted §4 passages inspected.
**Data/target:** an illustrative numerical play-calling example; no fitted NFL
cohort or held-out transition benchmark is supplied in the inspected example.
**Features/timing:** offensive play options and defensive formations, with
perceived defensive options updated from quarterback/coach observations before
the snap; risk preferences depend on the game situation. **Method:** two-player
game payoff matrices, utility transformations and mixed strategies; design of
experiments explores the interaction of the two teams' risk preferences.
**Events:** §3.1 uses average yardage payoffs and explicitly leaves fitting
stochastic outcome distributions for future research. Penalty enforcement and
kick/return transitions are not constructed in this example. **Repo comparison:**
an explicit opponent-response layer is something our broad-action kernel does
not model. It would require new action labels and outcome evidence; a payoff
matrix demonstration does not establish the distribution or causal effect of
changing an NFL offensive or defensive call.

## Search and access ledger

- Primary retrieval started from the explicit citations and verified DOI routes;
  BYU authenticated publisher pages opened in T3 Preview Default profile; Chan
  came from a university repository and Kovash & Levitt from NBER. Full
  methods inspected for Biro & Walker (2023 run; inherited from the main review), Biro & Walker (2022
  RL), Biro & Walker (2024 target outcomes), Goldner (2012), Romer (2006),
  Kovash & Levitt (2009), Chan et al. (2021), and Jordan et al. (2009). These **8**
  entries carry substantive source-level method notes.
- Patek & Bertsekas (1998) was verified as a chapter citation in the inspected
  2024 paper's references, but chapter methods were not retrieved. This one
  access-limited lead is not included in the full-method count.
- Search leads included “football yardage distribution Bayesian run plays,”
  “football Markov process points gained value function,” “NFL play calling
  reinforcement learning Markov,” and the references/citing works around the
  retrieved Biro & Walker articles. This is not an exhaustive database search.
- Deduplicated evidence count: **9 distinct works** in this file; **8 with
  substantive methods inspection**, **1 access-limited**. Romer preprint
  plus article count as one. Brill et al. (2024/2025), Sandholtz et al. (2024),
  and Yurko et al. (2019) are linked in their own sections. Biro & Walker (2023)
  and Romer (2006) overlap the main review; only six methods-reviewed works
  here are additions to its original 13. Field goals are reviewed in the
  [special-teams note](kicking-and-special-teams.md).
