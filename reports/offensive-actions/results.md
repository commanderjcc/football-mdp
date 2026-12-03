# Five offensive action labels

> **2026-12-02** · This change collapsed the five-action vocabulary to four. The MDP actions are `run`, `screen`, `short_pass`, and `long_pass` (deep pass). BDB run direction and design remain available as research attributes. The recorded results below use the original vocabulary. [PR #53](https://github.com/commanderjcc/test-football-model/pull/53)

> **2026-12-03** · Superseded rules (PR #69): known RPOs now map to `run` regardless of the quarterback's read, keeping their actual outcomes (#39). FTN-flagged screens that end in a sack or scramble stay `screen` (#37). Sacks and scrambles otherwise use the timing rule in [pass-depth.md](../../docs/pass-depth.md). Statements below that RPOs abstain or stay unknown, or that labels follow the post-snap result, describe the earlier labeler. FTN screen-flag counts here cover the BDB 2022 weeks 7–9 holdout (188 sacks, 132 scrambles, none flagged). The six sacks and two scrambles in `pass-depth.md` cover the clean 2021–2025 cohort.

The five-action interface can represent charted inside runs, outside runs and confirmed screens. For short/long, the owner proposed measuring how deep the route runners are when the ball crosses the line of scrimmage. That tracked label beats the route-vote rules at separating nflverse deep throws on the held-out weeks. It meets the declared decision rule and replaces the route candidate as the short/long label. It still agrees with thrown depth less often than always guessing short, because it calls long whenever receivers are deep, including on checkdowns. It labels 170 of 188 held-out sacks and no scrambles. The route-vote results below are kept for comparison.

## Tracked receiver depth when the ball crosses the line

The rule, time points and threshold are in the protocol, written before scoring weeks 7–9. [Protocol](protocol.md) In short: a dropback that is not an RPO or FTN screen is long when the mean depth of BDB route runners past the line of scrimmage is at least 8.6 yards at the frame the ball crosses the line. A throw whose ball never crosses in flight uses its arrival frame. A sack or scramble uses the earlier of its event and 3.2 seconds after the snap, the median development crossing time.

Development fit (weeks 1–6, 5,016 measured non-RPO, non-screen throws, 965 deep). The cut with the best balanced accuracy against nflverse `pass_length == "deep"` is 8.6 yards, with balanced accuracy 0.681 and accuracy 65.5%, against 80.8% for always short. Mean depth separates deep throws moderately (AUC 0.74). The development median is 10.5 yards for deep throws and 7.4 yards for short ones.

Holdout (weeks 7–9). The scored population is 2,146 non-RPO, non-FTN-screen throws with an nflverse pass length across 42 games. Of these, 437 (20.4%) are deep. The tracked label is measured on 2,093: 1,798 at the ball crossing, 295 at a behind-the-line arrival, and 53 lack the release or arrival events. Abstentions count as misses.

| Rule on 2,146 throws | Assigned | Agrees with nflverse | Deep called long | Short called short | Balanced accuracy, assigned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tracked receiver depth | 2,093 | 1,295 (60.3%) | 280/437 (64.1%) | 1,015/1,709 (59.4%) | 0.641 |
| Route-vote candidate | 1,353 | 878 (40.9%) | 145/437 (33.2%) | 733/1,709 (42.9%) | 0.605 |
| Any-vertical baseline | 1,940 | 672 (31.3%) | 362/437 (82.8%) | 310/1,709 (18.1%) | 0.554 |
| Always short | 2,146 | 1,709 (79.6%) | 0/437 | 1,709/1,709 | 0.500 |

Paired game-bootstrap differences in agreement on all 2,146 throws: tracked minus route candidate +19.4 points [16.3, 22.6], tracked minus any-vertical baseline +29.0 [26.1, 32.0], and tracked minus always short −19.3 [−21.9, −16.6]. Mean-depth AUC is 0.70 on the holdout. Against air yards ≥ 15 instead of `pass_length`, the tracked label agrees on 1,304/2,093 (62.3%).

On the 1,320 throws where both the tracked label and the route candidate assign (257 deep), the two agree with nflverse equally often: 852 (64.5%) versus 860 (65.2%), difference −0.6 points [−3.9, 2.8]. The tracked label catches more deep throws, 185/257 (72.0%) versus 136/257 (52.9%), and has the higher balanced accuracy, 0.674 versus 0.605. Always short scores 1,063 (80.5%) on this sample. The declared rule required balanced accuracy of at least 0.60 on assigned throws and above the route candidate on the matched sample. Both conditions hold.

The tracked label calls long on 1,030 held-out plays and short on 1,233. That is far more long calls than the 20% of throws that go deep. Receivers often run deep while the ball goes short, so the label describes how far the routes had developed, not where the ball went. That reading suits the designed-depth question better than air yards does, but no coach-call truth exists here to confirm it.

Against the earlier 2.4 s movement reference, the tracked label agrees on 275/521 plays (52.8%). It calls all 38 movement-long plays long. Of the 483 movement-short plays, it calls 237 short, 235 long and leaves 11 unknown. The two measures use different times. The movement reference stops at 2.4 s, before the median crossing at 3.2 s.

Sacks and scrambles. Of 188 held-out sacks, 8 are RPOs, 177 have a time point and route runners, and 170 get a label: 85 long and 85 short. In 161 sacks the 3.2 s cap came first. The other 16 sacks happened earlier, so their routes were cut short and lean short: 6 long, 9 short, 1 unknown. Because sacks are measured at 3.2 s, while quick throws cross earlier, sacks are measured later than most short throws, which can push them toward long. All 132 held-out scrambles have a time point (97 at the cap, 35 earlier), but BDB charts no route runners on scrambles, so all remain unknown. Issue #19 tracks a scramble proxy.

Held-out label distribution with the tracked labeler: 883 interior run, 672 outside run, 207 screen, 1,233 short pass, 1,030 long pass and 786 unknown (597 RPO, 189 missing tracked depth). That covers 4,025/4,811 plays (83.7%).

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

Use the tracked receiver-depth labeler for short/long and keep the route rules for comparison. Preserve missing labels for conditional calls, scrambles and missing tracking. The route candidate has insufficient evidence for promotion to intended short/long actions. The tracked label measures receiver depth at one moment. It agrees with thrown depth less often than always short, and it has no coach-call truth. Independent full-play charting of intended concepts, including failed plays and scrambles, is the next external evidence dependency.

The sample covers selected 2022 BDB games and retrospective charting. Route recording itself depends on what developed during the play. Outcome-field exclusion prevents direct leakage through the API, while it cannot make post-snap charting available before the play. No action-conditioned outcome kernel or causal effect is estimated here. The input contract records hashes and source terms. [Input contract and reproduction](README.md)

Machine-readable counts and confidence intervals are available for each comparison. [Metrics](metrics.json)
