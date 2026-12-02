# Defensive action charting protocol

Use 2025 Big Data Bowl (BDB) play and player-play annotations from the 2022 regular season. Develop on entire games in weeks 1–6 and assess once on entire games in weeks 7–9. This is a retrospective holdout from the same charting release. The 2025 NFL season is outside the study.

Join BDB plays to nflverse play-by-play by NFL game and play IDs. Keep physical runs and dropbacks, including sacks, scrambles, and turnovers. Drop penalty-flagged, nullified, deleted, and no-play records, kneels, spikes, tries, and actual kicks. Penalty flags include BDB player-play names even when a penalty has zero yards and PBP has no flag. For reporting, separate designed runs, throws, sacks, scrambles, and any dropbacks with no one of those outcomes.

Keep the following attributes before assigning any exclusive action.

- PFF coverage call and man/zone family from BDB are separate charted fields. Keep the original values, including Other and missing. Treat an explicit Prevent as positive and a named non-Prevent scheme as negative. An unidentified scheme provides neither. Read coverage on all outcomes, including designed runs and sacks.
- Count BDB initial rush flags on players for the listed defensive team. Record positive and documented flag counts. Five known positives suffice for extra-rusher evidence. A negative extra-rusher decision requires all 11 defenders' flags and fewer than five positives. Keep the exact count only when all 11 are charted. The threshold is a proxy for extra rushers.
- Take box count and offensive personnel from the same 2022 nflverse participation release. A heavy box means defenders in box exceed offensive linemen plus tight ends. It measures alignment and relative numbers.
- Keep raw NGS coverage and comparable rush counts alongside PFF and FTN data. Treat FTN's charted blitz and BDB's extra-rusher proxy as different quantities. FTN blitz zeros on designed runs are not evidence of no blitz. These secondary labels never overwrite BDB coverage or rush flags.
- The aggressive attribute merges the extra-rusher proxy and the heavy box. Either known positive makes it positive. A negative requires both parts known negative. Otherwise it is unknown.
- Assign the first supported action in order Prevent, aggressive, balanced man/zone. To pass each higher-priority rule, require evidence that it is false. A missing required attribute leaves the exclusive proxy label unknown.

**Revision (four actions).** The first version used five actions with separate pressure (extra rushers) and run-focused (heavy box) rules. After its holdout report, the owner asked to merge them because the two are generally similar. The merged rule uses the same thresholds and sources and only changes which actions exist. Holdout coverage under the merged rule is a descriptive recount of the same data, not a fresh test.

## Fixed comparisons

1. **Man/zone transfer.** Predict BDB's Man/Zone label from the NGS man/zone label. Compare with the majority BDB family among all known Man/Zone development records (ties to Zone). Grade paired holdout records with both labels using accuracy and show the gain with a game-clustered 95% interval. Report source availability and disagreements by outcome, including no-overlap strata.
2. **Prevent proxy.** Withhold the PFF coverage field from both predictions. Baseline is at most three charted BDB initial rushers. The feature rule adds a participation box of at most four and at least six defensive backs. Evaluate both on the intersection of known PFF Prevent status and all three inputs. Report true/false positives and negatives, precision, recall, paired balanced accuracy and its game-clustered 95% gain interval. Balanced accuracy gives equal weight to sensitivity and specificity under class imbalance. Report charted positives outside paired support and counts by outcome. Never assign a proxy-positive play the charted Prevent action.
3. **Extra-rusher source check.** On matched plays, tabulate BDB extra rushers against FTN's at-least-one-blitzer annotation. Compare the three sources' exact rusher counts where available. These are descriptive source comparisons since rush participation and a charted blitz answer different questions.

Resample whole games (2,000 draws, seed 42) separately within each reported stratum and preserve paired predictions. Intervals are descriptive and conditional on matched source support. Leave balanced accuracy undefined when the charted reference lacks either class. Neither agreement nor a proxy improvement establishes intended-call accuracy or a usable transition kernel.
