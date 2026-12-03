# Defensive actions from NFL charting

Big Data Bowl (BDB) charting gives enough evidence to assign one of four defensive proxy actions on 3,547 of 4,823 held-out snaps (73.5%). Most missing actions are on runs, where PFF usually charts coverage but rarely records initial rushers. 758 of 1,945 held-out runs now get labels: 748 aggressive and 10 balanced. The other 1,187 stay unknown because required evidence is incomplete. 1,168 have a box no larger than the blockers and no complete rush flags, 14 lack a box count, four heavy-box runs lack a known PFF Prevent status, and one lacks a man/zone family. Keep the individual attributes for analysis. Support is too uneven to estimate a complete intended-action transition kernel from these labels.

## Cohort

All 16,124 BDB play keys matched the archived 2022 play-by-play one-to-one. The [fixed protocol](protocol.md) divides whole games into development (weeks 1–6; 94 games, 10,750 eligible plays, 205 turnovers) and a retrospective holdout (weeks 7–9; 42 games, 4,823 plays, 85 turnovers). The clean cohort excludes penalty flags from either dataset, including BDB player-level flags even when nflverse records no penalty. There were no other dropback outcomes after filtering.

## Evidence and exclusive labels on the holdout

| Observed outcome | Plays | PFF man/zone | NGS man/zone | Complete BDB rush flags | Heavy box | PFF Prevent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Throw | 2,558 | 2,429 | 2,558 | 2,556 | 538 | 16 |
| Sack | 188 | 179 | 0 | 187 | 27 | 1 |
| Scramble | 132 | 130 | 0 | 128 | 24 | 1 |
| Run | 1,945 | 1,832 | 0 | 24 | 747 | 0 |

The mapper uses PFF's explicit Prevent, then aggressive, then PFF's Man or Zone family. Aggressive means BDB's five-or-more initial rushers or a participation box larger than the offense's OL plus TE count. Either known part is enough. Passing over aggressive requires both parts known to be negative. Passing over any rule requires observed negative evidence for that rule. A supported action can coexist with other positive attributes. On the holdout, 762 plays had extra rushers, 1,336 had a heavy box, and 274 had both. One PFF Prevent call had extra rushers. Those facts survive the exclusive mapping.

| Observed outcome | Prevent | Aggressive | Balanced man | Balanced zone | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Throw | 16 | 949 | 253 | 1,261 | 79 |
| Sack | 1 | 76 | 19 | 85 | 7 |
| Scramble | 1 | 41 | 22 | 65 | 3 |
| Run | 0 | 748 | 2 | 8 | 1,187 |
| **Total** | **18** | **1,814** | **296** | **1,419** | **1,276** |

An earlier version split aggressive into pressure (extra rushers) and run-focused (heavy box), ranked in that order. A heavy-box play then still needed complete rush flags to rule out pressure, so it labeled only 22 held-out runs. Merging the two lets a heavy box settle a run without rush flags. Balanced runs still need both parts known negative, so only 10 runs are balanced.

The [tracking rusher count](../tracking-rushers/results.md) settles the extra-rusher part on runs and labels 1,896 of 1,945 held-out runs. The tables here stay chart-only. *Superseded 2026-12-03 (PR #69, #38): run labels now use the personnel-adjusted box rule only and ignore the rusher count.*

PFF charted 43 Prevent plays across both splits, including five sacks and one scramble. The absence of a charted Prevent on runs leaves that matchup without observed support.

## Paired holdout comparisons

**Man/zone.** On 2,429 throws across 42 games with both sources charted, the always-Zone baseline from development scored 74.68% accuracy against PFF. NGS scored 95.64%, a gain of **20.96 percentage points** (paired game-bootstrap 95% interval **18.28 to 23.59**). NGS charted Man on 74 PFF Zone throws and Zone on 32 PFF Man throws. NGS has no comparison support on sacks, scrambles, or runs. For Prevent, among throws with both coverage schemes known, 10 had Prevent in both sources and six in PFF alone. Two other NGS Prevent throws had unclassified PFF schemes. The held-out PFF Prevent sack and scramble have no NGS coverage label.

**Prevent.** The reference is the PFF chart. The baseline uses at most three BDB initial rushers. The feature rule also requires at most four in the participation box and at least six defensive backs. On 2,885 complete cases across 42 games (17 positives in 12 games), balanced accuracy went from 86.54% to 87.97%, a **1.43 percentage point** gain (paired game-bootstrap 95% interval **1.11 to 1.81**). Precision went from **11.82% to 46.43%**, with recall **76.47%** for both rules. One additional PFF Prevent throw lacks a required input. Each rule detects 13 of all 18 charted holdout positives.

| Observed outcome | Paired plays (games) | Paired PFF positives | Baseline true / false positives | Feature true / false positives |
| --- | ---: | ---: | ---: | ---: |
| Throw | 2,547 (42) | 15 | 12 / 87 | 12 / 13 |
| Sack | 186 (42) | 1 | 0 / 3 | 0 / 0 |
| Scramble | 128 (39) | 1 | 1 / 4 | 1 / 2 |
| Run | 24 (17) | 0 | 0 / 3 | 0 / 0 |
| **Total** | **2,885 (42)** | **17** | **13 / 97** | **13 / 15** |

The sack and scramble each have only one positive game. Many bootstrap draws therefore omit the only positive, and the intervals in the JSON are conditional on draws containing both classes. On runs, recall and balanced accuracy are undefined. The feature rule is useful for screening candidate clips, with held-out false positives and misses that preclude substituting it for chart labels.

**Extra rushers vs. FTN blitz.** FTN's charted blitz and BDB's extra rushers overlap on 490 of 2,871 jointly classified plays across 42 games. FTN alone is positive on 173 and BDB alone on 261. FTN reports zero blitzers on all 1,945 eligible holdout runs. These zeros provide no evidence of a non-blitz on runs, and no runs have paired extra-rusher decisions. Exact rusher counts agree on 2,424 of 2,895 BDB/NGS pairs and 2,365 of 2,861 BDB/FTN pairs. Differences can reflect definitions or annotation, and the matcher retains both sources.

These are retrospective measurements on one selected release. The box rule measures alignment relative to potential blockers. Initial rushers describe player assignments after the snap. The labels may reflect disguise, checks, and offensive execution. Source agreement cannot recover the coordinator's intended call. The holdout comparisons condition on matched label and input availability.

## Reproduce

Obtain the two BDB CSVs, archived nflverse 2022 PBP and participation Parquets, and the FTN 2022 Parquet. [Results JSON](results.json) pins the mirror revision and records SHA-256 hashes, source URLs, attribution, terms, and the full stratified results.

```sh
uv run python scripts/mdp_optimized/report_defensive_actions.py \
  --bdb-root /path/to/bdb-csvs \
  --nflverse-root /path/to/nflverse-archives \
  --ftn-file /path/to/ftn_charting_2022.parquet \
  --output /tmp/defensive-actions-results.json
```

Use `--local-labels data/defensive-actions/labels.parquet` for a local per-play table with the original chart fields and nullable derived attributes. The logged results are aggregates. BDB data are subject to the NFL/Kaggle competition terms. The mirrors are inspection sources and convey no additional redistribution rights. NFL participation includes NGS charting and retains upstream terms. FTN Data via nflverse is CC BY-SA 4.0. [BDB official data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/data) · [BDB competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/rules) · [nflverse data](https://nflverse.nflverse.com/#data) · [FTN license](https://creativecommons.org/licenses/by-sa/4.0/)
