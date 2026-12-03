# Rusher counts from tracking

> **2026-12-03** · Superseded on runs (PR #69, #38): the transition labels no longer use the tracking rusher count on designed runs. Run aggression comes from the personnel-adjusted box rule only. The figure of 1,896 of 1,945 held-out runs below describes the earlier labeler.

A tracking rusher count calibrated on development dropbacks matched BDB's five-or-more initial-rusher decision on 87.4% of 2,871 held-out dropbacks. The always-fewer-than-five baseline scored 73.8%. The gain clears the [protocol's](protocol.md) decision rule, so the count now fills the extra-rusher part of the aggressive action wherever BDB flags cannot decide. That labels 1,896 of 1,945 held-out runs, up from 758 with chart evidence alone. This rests on an untested assumption: a rule calibrated on dropbacks counts rushers on runs the same way.

## Rule

Within 1.0 s of the snap, a defender counts as a rusher if they come within 0.5 yd of the line of scrimmage or within 1.5 yd of an offensive center, guard or tackle. The lineman gap matters on runs, where blockers drive linemen back before they reach the line. A play's count is known only when all 11 defenders and an offensive lineman are tracked for the whole window. Every eligible play in weeks 1–9 met that bar.

Both thresholds were chosen on 6,572 development dropbacks from a fixed 4 × 5 grid. The selected pair scored 86.2% on the five-or-more decision and 73.2% exact count agreement. Neighbouring lineman gaps of 1.25 and 1.75 yd scored 85.9% and 85.8%, so the choice sits on a plateau, not a sharp peak.

## Holdout check (weeks 7–9 dropbacks)

| Subset | Plays (games) | Baseline | Tracking | Gain (95% interval) | Exact count | Precision / recall for 5+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All dropbacks | 2,871 (42) | 73.84% | 87.39% | **13.55 pts (11.07 to 15.97)** | 74.54% | 79.2% / 70.3% |
| Play-action | 728 (42) | 57.42% | 82.42% | **25.00 pts (20.76 to 29.21)** | 66.90% | 84.7% / 71.6% |

Intervals resample whole games. Per defender, tracking agreed with BDB's flag on 30,578 of 31,581 holdout dropback assignments (96.8%), with 283 false and 720 missed rushers. The count runs slightly low, by 0.15 rushers on average. It misses more five-or-more plays (223) than it adds (139). Play-action is the closest available stand-in for a run, since the defense has to react to a run fake. Agreement there is lower but still well above its baseline.

## Runs

There is no rusher ground truth on runs. Two descriptive checks on development data suggest the rule transfers:

| Position group | Rusher rate on dropbacks | Rusher rate on runs |
| --- | ---: | ---: |
| Defensive line | 96.4% | 95.7% |
| Linebacker | 37.3% | 32.5% |
| Defensive back | 2.2% | 3.0% |

Defensive linemen rush on nearly every charted dropback, and the rule keeps them as rushers on runs at almost the same rate. Without the lineman gap, the same 0.5 yd line threshold counts 62.8% of linemen on runs versus 88.7% on dropbacks. Five or more tracking rushers appear on 39.4% of held-out runs, versus 23.2% of held-out dropbacks.

## Defensive actions with tracking

BDB flags still decide whenever they can. Tracking changes only plays whose BDB extra-rusher decision is unknown. On the holdout that is 1,921 runs, 4 scrambles, 2 throws and 1 sack.

| Holdout outcome | Prevent | Aggressive | Balanced man | Balanced zone | Unknown (chart only) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Throw | 16 | 949 | 253 | 1,263 | 77 (79) |
| Sack | 1 | 76 | 20 | 85 | 6 (7) |
| Scramble | 1 | 41 | 23 | 67 | 0 (3) |
| Run | 0 | 1,141 | 133 | 622 | 49 (1,187) |
| **Total** | **18** | **2,207** | **429** | **2,037** | **132 (1,276)** |

Labels now cover 4,691 of 4,823 held-out snaps (97.3%). Of the 49 runs still unknown, 35 have both aggressive parts negative but no PFF man/zone family. Ten lack a box count, and four heavy-box runs lack a PFF Prevent status. Development weeks show the same pattern: unknown runs fall from 2,634 to 96 of 4,170.

## Decisions from #20

- **Pressure means BDB initial rushers.** The extra-rusher part of aggressive is five or more initial rushers, from BDB flags or this tracking count. FTN's blitz flag stays a comparison only.
- **Prevent vs run is an assumption, not data.** PFF charts 43 Prevent plays in the 136 games and none on a designed run. A game tree needs this matchup labelled as assumed. One option is balanced-zone-vs-run outcomes with a light box, flagged so the solver cannot exploit it.
- **Other seasons** (NGS man/zone labels for 2021–2024) move to #22.

## Limits

Applying the count to runs assumes "attacks the line within 1 s" means the same thing as on a dropback. Linebackers filling a run gap and run blitzers both move toward the line. The rule cannot tell an intended blitz from a quick read, and on runs neither can be checked. The holdout comes from the same release and season. Before the protocol was written, holdout agreement for position-only rules had been printed during exploration ([disclosure](protocol.md#disclosure)).

## Reproduce

Add BDB `players.csv` and tracking weeks 1–9 from the pinned mirror to the [defensive action study](../defensive-actions/results.md#reproduce) inputs. [Results JSON](results.json) records URLs, SHA-256 hashes, the full calibration grid and per-stratum action counts.

```sh
uv run python scripts/mdp_optimized/report_tracking_rushers.py \
  --bdb-root /path/to/bdb-csvs-and-tracking \
  --nflverse-root /path/to/nflverse-archives \
  --ftn-file /path/to/ftn_charting_2022.parquet \
  --output /tmp/tracking-rushers-results.json
```

`--local-labels data/tracking-rushers/labels.parquet` writes a local per-play table with chart-only and tracking-settled actions. BDB tracking is subject to the NFL/Kaggle competition terms. The mirror conveys no additional redistribution rights.
