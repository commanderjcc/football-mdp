# Tracking rusher count protocol

BDB charts initial pass rushers only on dropbacks. That left most designed runs without the extra-rusher half of the aggressive defensive action (#20). This study counts rushers from 2025 Big Data Bowl (BDB) player tracking on every snap. It calibrates the count on development dropbacks against BDB's `wasInitialPassRusher` and checks it once on holdout dropbacks. If it passes, the count settles the extra-rusher part on plays that have no BDB decision.

## Data and cohort

Use the clean cohort of the [defensive action study](../defensive-actions/protocol.md). It covers 2022 weeks 1–6 for development and weeks 7–9 as the holdout, split by whole games, and includes sacks, scrambles and turnovers. Add BDB tracking for weeks 1–9 from the pinned mirror and BDB player positions. The 2025 NFL season is outside the study.

## Count

- Flip coordinates so the offense moves toward increasing x. The line of scrimmage is the ball's x at the first `SNAP` frame.
- The window is the snap frame through 10 frames later, 1.0 s at 10 Hz.
- For each tracked player on the listed defense, take two values. The LOS gap is the closest the defender comes to the line in the window (x minus LOS; negative means past it). The lineman gap is the smallest distance to any tracked offensive center, guard or tackle in the window.
- A defender is a tracking rusher if the LOS gap is at most `a` yards or the lineman gap is at most `b` yards. The lineman gap covers linemen that run blockers drive back before they reach the line.
- The play count is known only when exactly 11 defenders and at least one offensive lineman have every window frame. Otherwise it is unknown.
- Tracking extra rushers means a known count of five or more. Fewer than five is a negative.

## Calibration (development weeks 1–6)

Search `a` in {0.25, 0.5, 0.75, 1.0} and `b` in {1.0, 1.25, 1.5, 1.75, 2.0}. Score dropbacks (throws, sacks, scrambles) with complete BDB flags for all 11 defenders and a known tracking count. Pick the pair with the highest accuracy for the five-or-more decision. Break ties by exact count agreement, then smaller `a`, then smaller `b`.

## Holdout check (weeks 7–9)

On holdout dropbacks with complete BDB flags and a known tracking count, predict BDB's five-or-more decision. The baseline is the development majority decision. Report accuracy, the gain with a game-clustered 95% interval (2,000 draws, seed 42), confusion counts, exact count agreement, and per-defender agreement. Report play-action dropbacks separately. Their first second looks most like a run to the defense.

**Decision rule.** Use the tracking count only if the lower end of the holdout gain interval is above zero. BDB flags always decide when they can. The tracking count only fills in where the BDB extra-rusher decision is unknown. If the rule fails, report the counts and leave those plays unknown.

## Assumptions and limits

- **"Pressure" means BDB initial rushers.** The extra-rusher part of aggressive is five or more initial rushers, from BDB flags or the calibrated tracking count. FTN's blitz flag is a different quantity. It stays as a comparison only and never sets the action.
- **Runs have no rusher ground truth.** Applying a dropback-calibrated count to runs assumes that "attacks the line within 1 s" means the same on both. As descriptive checks, compare rusher rates on development runs and dropbacks by BDB position group (defensive line, linebacker, defensive back) and show the run count distribution.
- **Prevent vs run is an explicit assumption with no data.** PFF charts no Prevent on any designed run in the 136 BDB games, so no observed transition exists for that pair. Any game tree that needs it must label it as assumed. One option is to borrow balanced-zone-vs-run outcomes with a light box, flagged so the solver cannot exploit a made-up matchup. This study adds no Prevent-vs-run evidence.
- **Other seasons are out of scope.** NGS man/zone labels for 2021–2024 (#20 item 2) move to #22.

## Disclosure

Before this protocol was written, scratch exploration printed holdout dropback agreement for some position-only rules (LOS gap without the lineman gap), along with development results. The lineman gap, the grids and the decision rule above were then chosen from development data only. The holdout check reported in the results is the first holdout scoring of this rule.
