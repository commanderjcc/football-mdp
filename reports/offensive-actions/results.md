# Five offensive action labels

The five-action interface can represent charted inside runs, outside runs and confirmed screens. Short/long pass intent remains provisional. The whole-route rule improves agreement with early receiver movement over the any-vertical baseline, but falls below the majority-class sanity check and loses downfield sensitivity. The small blinded trajectory diagnostic also favors the baseline. These findings support retaining uncertainty before using these labels as game-tree actions.

## Declared comparison and cohort

The protocol froze before scoring the held-out tracking. Development uses complete 2022 games in weeks 1–6 (94 games, 10,712 eligible plays), and the retrospective holdout uses weeks 7–9 (42 games, 4,811 eligible plays). Earlier exploratory work had examined aggregate BDB coverage. The baseline labels a non-screen pass long if any receiver runs CORNER, GO, POST or WHEEL. The candidate requires at least two vertical or quick-route votes, with a strict majority over the other kind. CROSS, IN and OUT remain ambiguous. The protocol gives the full rules. [Protocol](protocol.md)

The BDB-to-nflverse join matches all 16,124 play keys across 136 games. The clean cohort has 15,523 plays. It excludes penalty flags from either provider or BDB player penalties, deleted/nullified records, aborted plays, kneels, spikes, tries and actual kicks. It retains 278 interception/lost-fumble plays, including 81 on holdout. Every eligible play joins FTN. All available nflverse passer, rusher and receiver IDs match a player on the BDB offense via the numeric NFL ID and GSIS crosswalk, including 2,746 passer, 2,065 rusher and 2,466 receiver IDs on holdout. BDB dropback flags agree with nflverse action-family flags throughout this cohort.

Both rules abstain on BDB or FTN RPO evidence, on unconfirmed SCREEN routes, and on insufficient route evidence. The candidate also abstains when depth votes are ambiguous. No target route, thrown air yards, gain, turnover, clock, score or endpoint supplies a label. The outcome-mutation test gives the same predictions to otherwise identical throws, sacks and scrambles.

## Holdout label availability

| Action or status | Baseline | Whole-route candidate |
| --- | ---: | ---: |
| Interior run | 883 | 883 |
| Outside run | 672 | 672 |
| Screen | 207 | 207 |
| Short pass | 373 | 919 |
| Long pass | 1,731 | 541 |
| Unknown | 945 | 1,589 |

The candidate assigns 3,222/4,811 plays (67.0%). The 1,589 unknowns comprise 597 conditional/RPO calls, 221 unconfirmed screens, 644 ambiguous depth cases and 127 insufficient-route cases.

All 188 held-out sacks have receiver route sets. The candidate assigns 49 long and 58 short, leaving 81 unknown. The 132 held-out scrambles have no charted route set, so all remain unknown (126 insufficient-route, six conditional). Across the full cohort, all 376 scrambles remain unknown. Using a sack or scramble flag to force a call would conceal this missingness.

## Independent screen charting and run conventions

The SCREEN-route signal is evaluated with FTN withheld on all 2,558 held-out throws. There are 228 true positives, 237 false positives, 50 false negatives and 2,043 true negatives against FTN screen charting. Precision is 49.0% (game-clustered 95% interval 44.3–53.8%), and recall is 82.0% (77.1–86.7%). BDB SCREEN routes can be options or decoys. The exported labeling rule therefore requires positive FTN confirmation and abstains on unresolved BDB screen evidence. The 207 confirmed labels exclude conditional/RPO plays. FTN has zero positive screen flags on the 188 sacks and 132 scrambles despite 17 sacks having SCREEN routes, so a false flag cannot establish absence of a called screen on those outcomes.

BDB run location and the nflverse gap rule agree on 921/1,553 matched non-RPO runs, 59.3% (56.6–61.9%). BDB interior calls comprise 480 gap-interior and 402 gap-outside cases. BDB outside calls comprise 230 gap-interior and 441 gap-outside cases. Two further runs lack a usable nflverse gap. This disagreement exposes differing charting conventions. The feature uses BDB inside/outside labels and requires calibration to the intended meaning of interior/outside before combining providers.

## Held-out route-depth diagnostic

The reference uses receiver coordinates at a fixed 2.4 seconds after the snap, before any recorded release, handoff, sack, fumble or slide. It includes non-screen, non-RPO throws and sacks at least 20 yards from the goal line. It labels long when at least two active skill players are at least 12 yards downfield, short when all are under 10 yards, and leaves mixed cases unresolved. Route names and thrown air yards never enter the reference. This is evidence about early route development. Delayed breaks, protection, clear-outs and pressure can separate observed movement from the designed call.

Of 1,702 eligible throws and 149 sacks, 1,084 throws and 140 sacks have usable pre-event windows. The reference resolves 463 throws and 58 sacks (521 total across 42 games). On the 331 plays both heuristics classify, there are 301 shallow and 30 downfield references.

| Matched sample | Plays / games | Baseline correct | Whole-route correct | Paired gain, percentage points, game 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Throws | 294 / 41 | 70 (23.8%) | 175 (59.5%) | +35.7 [28.4, 42.6] |
| Sacks | 37 / 21 | 12 (32.4%) | 21 (56.8%) | +24.3 [6.2, 40.0] |
| Pooled | 331 / 41 | 82 (24.8%) | 196 (59.2%) | +34.4 [27.6, 40.8] |

A descriptive always-short sanity check scores 301/331 (90.9%) on the same matched sample. This comparator was added after seeing the reference imbalance and serves only to expose the weakness of the any-vertical baseline. The candidate improves shallow recall from 55/301 to 185/301, while downfield recall falls from 27/30 to 11/30. This selected reference favors early shallow development, and the candidate fails to establish a useful intended-depth classifier.

On all 521 reference-labeled plays, baseline coverage is 520/521 and candidate coverage is 331/521 (63.5%). Counting abstentions as misses, baseline correctness is 113/521 (21.7%) and candidate correctness is 196/521 (37.6%), a +15.9 point difference [11.1, 20.6]. On all 58 reference-labeled sacks the corresponding difference is +8.6 points [−5.1, 20.8]. Uncertainty comes from 10,000 paired game bootstrap draws with seed 20221201 and percentile intervals. These intervals condition on the selected windows and observational reference.

## Blinded trajectory diagnostic

Before opening the score output, the implementing analyst inspected 24 randomly ordered coordinate diagrams with play IDs, route names, outcomes, predictions and computed reference labels hidden. The sample contains eight sacks, eight throws with candidate depth abstention and eight other throws. The analyst assigned nine downfield, three quick and 12 unknown votes. Seven cases had a resolved review vote and predictions from both rules. Baseline agreement was 6/7, candidate agreement 4/7. Five of the eight sacks received downfield votes and three remained unclear. This small review supports caution about losing downfield concepts.

The review used an independent modality with one analyst who also designed the study. It has no second reviewer or coach-call annotation. The diagrams show only the first 2.4 seconds, and the review sample includes cases where the movement reference abstains. The committed votes preserve the diagnostic result. Regenerate the masked packet locally with the audit command. [Blinded votes](blind-votes.csv)

## Decision and limits

Keep the five-action schema and the evidence-producing labeler available for audits. Preserve missing labels for conditional calls, scrambles, uncertain screens and depth. The route candidate has insufficient evidence for promotion to intended short/long actions. Independent full-play charting of intended concepts, including failed plays and scrambles, is the next external evidence dependency.

The sample covers selected 2022 BDB games and retrospective charting. Route recording itself depends on what developed during the play. Outcome-field exclusion prevents direct leakage through the API, while it cannot make post-snap charting available before the play. No action-conditioned outcome kernel or causal effect is estimated here. The input contract records hashes and source terms. [Input contract and reproduction](README.md)

Machine-readable counts and confidence intervals are available for each comparison. [Metrics](metrics.json)
