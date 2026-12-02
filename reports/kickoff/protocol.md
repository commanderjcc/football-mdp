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
