# Kickoff transition protocol (declared before fitting)

Use archived nflverse 2021–2024 PBP, never 2025 for selection. Keep counted,
nonpenalty kickoffs (including after safeties), excluding deleted/no-play records.
Label onside only from the narrative's explicit `onside` marker; do not infer
intent from kick length or recovery. `defteam` is the kicking team. Obtain
non-scoring endpoints from the next meaningful record in the same game and half,
requiring first down, identified possession and an integer field coordinate.
Review correction: reuse the existing NFL `order_sequence` chronology policy,
not play-ID order; skip administrative no-state timeouts, preserving nullified
snaps and re-kicks as barriers. Rebuilt all labels and results after this fix;
the split, estimator, and hyperparameters remain as originally declared.
Exclude unresolved records and report attrition. The law is conditional on a
clean counted kick, not a penalty/re-kick or full clock/administration model.

Freeze specification: separate standard/onside and traditional/dynamic-2024
histograms over touchbacks, receiving/kicking possession at each integer yard,
and receiving/kicking touchdowns and safeties. Use Gaussian similarity weighting
on kick origin (10 yards), weather (shared FG weather terms with widths
[1, 2, 2, 1]), and historical kicker result rate (0.2), mixed with 20% of the
matched action/rule histogram. One uniform pseudocount across legal endpoints
ensures finite held-out log loss. Missing weather has neutral reference encoding.
Kicker rate uses only earlier dates within action/rules, with a 20-attempt prior
of .65 for standard touchbacks and .10 for onside kicking-team possession.
Freeze histories at the fitting cutoff throughout evaluation.

Fit on 2021–2023 plus 2024 weeks 1–9; evaluate on weeks 10 through postseason
2024, including a dynamic-rule training sample. Compare matched action/rule
baseline, location only, location/weather, and location/weather/history on exact
joint endpoint log loss and event Brier score; report action-specific counts,
losses and game-bootstrap 95% differences. No tuning or winner selection from
these results. Refit the requested full specification through 2024 afterward.
Explicit rule selection is required: no claim of validity for the 2025/2026 rule
changes. No new dependency, external hosted training, or raw PBP redistribution.

## Requested clock extension (declared before timing fits)

Add a separately scored game-clock head, keeping the physical endpoint law and
split fixed. A clean kickoff guarantees a clock stop. Label integer consumption
from the immediate next ordered raw clock reading only when the quarter is the
same, both clocks are valid, the next clock is positive, and the difference is
nonnegative; exclude replay/aborted/penalty narratives. Censored period ends
stay missing, never zero. These are game-clock seconds, not elapsed wall time.

Condition timing on action/rules, generated event/possession/score identity,
endpoint field coordinate (Gaussian width 20 yards), and the existing contextual
kernel. Mix 20% matched event timing counts; add 0.1 total pseudocount with a
fixed geometric integer prior proportional to exp(-seconds/5), 0..900. Require
at least one observed timing donor in the matched action/rule/event cell;
otherwise return unknown timing. Retain observed nonzero touchback clocks.
No model search or tuning. Report timing coverage, integer log loss, CRPS,
zero-time Brier and paired game-bootstrap comparison with action/rule timing
counts on the same supported labels. Joint scores apply only to this subset.
This is a new measurement on the already examined late-2024 assessment, not a
new untouched holdout.

At prediction, accept the current period clock, cap clock decrement at zero,
and report whether the period expires. The physical endpoint still completes
when time expires. Every clean kickoff ends with the clock stopped; the caller
administers the next period, try and restart. Capping an uncensored timing draw
is a rules approximation, not validation of duration transport near period end.
Timing tactics and declared-onside eligibility remain separate from this head.
