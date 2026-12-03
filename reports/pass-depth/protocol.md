# Short versus deep pass-call study

Frozen before scoring weeks 7–9. This is a retrospective label study for
the run, screen, short pass, deep pass action space. There is no playbook
or independent observation of the call. A clean first-read target is
still selected by the coverage, the quarterback and whether a throw
could be made. Predicting its depth can validate a proxy but cannot
identify the transition law under a chosen call.

## Data, cohorts and read codes

Use nflverse play-by-play, participation and FTN for 2022–2025 regular
seasons. Join one-to-one on nflverse game/play IDs. BDB 2025 tracking
covers 2022 weeks 1–9 and joins via the legacy game ID and play ID. Use
the #16 BDB clean cohort and outcome definitions for direct comparison.
For the portable cohort, take clean PBP passes, sacks and scrambles,
excluding no plays, flagged penalties, deleted/aborted plays, kneels,
spikes, tries, kicks and punts. Exclude known screens and RPOs in both
cohorts. Require an FTN row with both screen and RPO flags available for
the portable cohort and for fitting proxy models. Keep the original
#16 cohort, including unknown FTN rows, in the holdout comparisons and
report coverage.

Trim whitespace in FTN's read field. The nflverse dictionary documents
CHK as checkdown, DES as a designed throw with no progression, and SD
as scramble drill. It documents 0 (blank in 2022) as primary, 1 as
second and 2 as third or later. That mapping conflicts with the data:
in development weeks 0/blank is prevalent on runs and sacks, while 1
is common across all four seasons on throws. This conflict is also
documented in the open nflreadr issue #325. Treat the numeric mapping as
unresolved. Predeclare two scenarios:

- **Code 1 scenario** for the main exploration. Treat 1 as a tentative
  primary read, 2 as a subsequent read and 0/blank as unresolved.
- **Dictionary scenario** for sensitivity. Treat 0 (joined blank in
  2022) as primary and 1 as second. A failed FTN join is never a primary
  read under either mapping.

To qualify as an anchor in either scenario a row must be a throw with
finite PBP air yards, an eligible FTN read code or DES, and an explicit
false FTN throwaway flag. SD is never an anchor. Retain all other
dropbacks for application, including unanchored throws with air yards.
Thresholds are 15 and 20 air yards, inclusive, fitted separately.

First cross-tabulate FTN codes on legacy tracked-long/realized-short
disagreements versus all realized-short throws with legacy depth. Use
weeks 1–6 for the initial diagnostic and repeat in the holdout. Report by
raw code, count unknowns, and summarize CHK plus the respective
second-read code. Report reference agreement, rank AUC and depth
correlation within each anchor read stratum on both thresholds.
Non-anchor strata are diagnostics, never training targets.

Sources and terms: [nflverse FTN dictionary](https://nflreadr.nflverse.com/articles/dictionary_ftn_charting.html),
[nflreadr issue #325](https://github.com/nflverse/nflreadr/issues/325),
[FTN charting via nflverse, CC BY-SA 4.0](https://nflreadr.nflverse.com/reference/load_ftn_charting.html),
[NFL Big Data Bowl 2025 competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/rules).
Keep tracking, FTN and derived play-level rows local. Publish aggregate
results and input hashes.

## Timing and classifiers

Compute downfield displacement from the snap ball x and play direction,
for the deepest, second deepest and mean over BDB charted offensive
route runners. Sample at exactly 10, 15, 20 and 25 frames after the snap
(10 Hz). Require the landmark to precede the earliest tracked throw
release, sack, scramble start or fumble, taking the earliest event across
entities. Require the expected endpoint marker for each outcome; missing
or ambiguous endpoints, missing landmark frames and fewer than two
tracked runners are unavailable. Use only full snapshots of the charted
runner set, with no last-frame substitution. Use the BDB counts of each
route name from all charted runners, never the targeted runner's name.
Charted routes and their availability can reflect how the play unfolded.

Use portable predictors that describe the state or action by the snap
or on the dropback before resolution. PBP predictors are down, yards to
go, field position, quarter, half clock, score differential, shotgun
and no huddle. Participation predictors are formation and offensive
personnel counts. FTN predictors are play action, motion, QB location
and backfield count. Exclude targeted route, time to throw, pocket
exit, pressure, rush counts, read codes, air yards, outcome and its
timing from model inputs. Screen/RPO codes define eligibility only.
A model trained on unobserved target selection remains a proxy even
with this feature allowlist.

Use logistic regression (L2, C=1, no class weights). Standardize numeric
inputs using development values and replace missing standardized values
with zero. One-hot encode categoricals with unseen values ignored.
Use pooled 2022–2025 weeks 1–6 for the portable classifier. Use 2022 BDB
weeks 1–6 for four tracking landmark classifiers, each trained only on
eligible snapshots, and fit a portable-feature control on the same
anchors for each landmark. Tracking uses portable features plus the
landmark depths and route-name counts. The primary tracking definition
uses the 1.0 s fit, with the pooled portable prediction as fallback
when tracking or complete route evidence is unavailable. Longer
landmarks measure the tradeoff between proxy discrimination and
coverage. There is no model selection on holdout.

Score only on weeks 7–9, with separate portable season metrics and
paired comparisons for each landmark. Report coverage, prevalence,
mean prediction, log loss, Brier score and AUC for the held-out anchor
target. Compare with the training prevalence and same-landmark
portable control. Use 2,000 whole-game bootstrap replicates for
log-loss differences and conditional outcome rates, with seed 20221202.
A significant gain over prevalence supports prediction of this proxy
only. One check on transport to unanchored throws is prediction mean
and coverage by read/outcome group; their intended depth is unknown.

## Outcome comparisons

Evaluate the same eligible BDB weeks 7–9 dropback population under
four definitions, keeping coverage visible:

1. All realized throws with finite air yards. Nonthrows are unassigned.
2. The observed air-yards threshold on anchors, pooled portable
   probability elsewhere.
3. The 1.0 s tracking probability with portable fallback, including for
   anchors, to avoid assigning them by realized air yards.
4. The #16 hard 8.6-yard rule at the ball-crossing/arrival frame,
   with its original nonthrow time rules and unknowns.

Repeat threshold-based comparisons at 20 yards (keep #16 fixed).
Also compare on the intersection where all four assign a value.
Outside BDB report the first two definitions and portable probability
on weeks 7–9 for each season. Deep mass is p and short mass is 1−p.
Summarize weighted yards gained (mean and shared yard bins),
completions, incompletions, sacks, scrambles, interceptions, and an
outcome-triggered clock-stop indicator (incomplete, interception,
lost fumble, score, safety or out of bounds). This includes ready-for-play
restarts and excludes period expiry and timeout; it is neither elapsed
seconds nor exclusively snap restart. Use all assigned dropbacks as
the denominator, excluding missing yards only for yard statistics.

For sacks and scrambles, report weighted rates and game-bootstrap
intervals conditional on fitted probabilities. These are plug-in
estimates under probabilistic allocation, not identified latent rates.
In both soft definitions halve/double the deep odds on sacks and
scrambles as an explicit sensitivity check. Do not fit an EM that
would use the same outcomes to confirm its own assumptions.

Treat candidates as materially different if the deep or short sample
changes by at least 1 yard of mean gain or 2 percentage points on any
reported event rate on common support. If estimates are similar,
prefer the simpler proxy. These criteria never suffice to certify a
latent call definition. Prefer an unknown depth over promoting a
definition that confounds the action with the outcome or relies on
unverified read semantics and transport to sacks, scrambles and
throwaways.
