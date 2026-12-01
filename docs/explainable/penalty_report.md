# Nullifying penalties: identification boundary and controller contract

**No defensible full action-conditioned penalty hazard was fitted.** Public play-by-play supports a useful outcome-label audit and some descriptive played-record fractions, but not the complete intended-action/exposure denominator needed by the requested MDP. The saved transition portfolio and examined 2025 artifacts are unchanged. Unresolved penalty probability is unknown, not zero.

The bounded batch scanned **340,587 raw records** from 2018–2024 and retained all of them in its denominator audit. It found **26,718 penalty-related records**, including **3,240 narrative mentions without a positive structured penalty flag**. Those rows are not silently labeled no-foul or dropped.

## What is and is not identified

The source can often identify a team, named foul, listed yards, final clause disposition, or a narrated broad action on a played/nullified snap. It does not prove the intended run/pass/kick choice before every whistle, nor enumerate every ready-for-play exposure. A later selected play is not the previous intended action: a coach may reselect after a penalty, changed field position or stopped clock.

PBP row counts are not automatically ready-for-play opportunities. Administrative rows are present; multiple fouls can share a row; dead-ball and live-ball administration can coexist; corrected descriptions can conflict with a no-snap foul type. A model fit only where the action survives in the record would condition on an observation mechanism that depends on the foul and outcome. This batch therefore declines to turn a selected record cohort into an unbiased run-versus-pass hazard.

The useful output is an exact source/label audit, explicit allocation sensitivity and a fail-closed coverage interface. No statistical fit, pseudo-ground-truth calibration or fabricated exposure denominator is supplied. Model, calibration and proper-score fields are null with an explanation, rather than misleading zero scores.

## Source universe and chronological protocol

All 2018–2024 raw PBP rows are scanned for penalty flag 1 or narrative penalty/offsetting mentions. Existing source bytes, URL/retrieval sidecars and hashes are retained. The prepared first-benchmark outcomes are joined only to audit whether a previously recorded net endpoint is available; they do not define the penalty candidate universe.

The plan declares historical 2018–2021 versus audit 2022, then advances through 2023 and 2024. These are source/identification checks, not fitted validation scores or untouched holdouts. No 2025 raw-file labels, model fits or predictions were added. One CPU/BLAS thread, one audit pass, seed 42 for conditional descriptive game resampling, no hazard model fits or parameter search. Narrative, foul and post-play fields are outcome-audit evidence only; they never enter a pre-snap predictor design.

| Season | All penalty candidates | Positive flag | Unknown broad action | No-snap evidence | Possibly-live unknown pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 4,031 | 3,565 | 944 | 882 | 50 |
| 2019 | 4,096 | 3,568 | 961 | 905 | 43 |
| 2020 | 3,381 | 2,986 | 875 | 831 | 37 |
| 2021 | 3,774 | 3,336 | 964 | 916 | 39 |
| 2022 | 3,603 | 3,153 | 945 | 879 | 56 |
| 2023 | 3,693 | 3,229 | 999 | 940 | 52 |
| 2024 | 4,140 | 3,641 | 1,075 | 1,010 | 49 |

| Timing evidence category | Records |
| --- | ---: |
| conflicting_snap_evidence | 63 |
| live_play_evidence_not_nullified | 8,233 |
| live_play_nullification_evidence | 11,228 |
| postplay_or_deadball_text_evidence | 444 |
| presnap_no_snap_evidence | 6,363 |
| snap_or_timing_unresolved | 387 |

Timing categories are conservative label-rule evidence, not a verified NFL officiating classification. Literal live, nullification and post-play flags are also retained so categories do not erase overlap. A no-play row is not assumed to mean no snap.

## Attribution and disposition rules

- Candidate rows include every positive structured flag and every penalty/offsetting narrative mention. Administrative/deleted/unknown rows remain in the audit universe. Their eligibility for descriptive record fractions is explicit, not a silent data deletion.
- Raw broad actions are used where present, with scrambles assigned to dropback and kneels/spikes/tries kept separate. Otherwise only explicit played pass/sack/scramble, run-location or kick text before the first foul clause can recover a broad action. Foul type, shotgun/field-goal formation and the next play do not supply the call. Conflicting action tokens remain unresolved. These labels recover observable broad behavior, not a verified intended play design.
- Apparent no-snap evidence requires no live evidence, no-play coding/text, and an explicit before-snap phrase or a declared false-start/encroachment/neutral-zone/delay foul category. 63 records have contradictory no-snap-type versus live evidence; they are retained as conflicts outside clean played-record denominators, not forced into either timing branch.
- Every `Penalty on` clause is parsed separately for declined, offsetting, explicit enforcement, single-foul positive-flag acceptance evidence or unresolved disposition. An enforcement phrase in an offsetting clause does not make it an accepted-yardage outcome. Mixed accepted/declined and compound offsetting rows stay distinct.
- Clause team tokens identify named teams. Relative actor/opponent roles are reported only with identified broad action/phase; kickoff actors are the kicking team. Raw possession roles remain explicitly nominal for unknown-phase records.
- Foul names are matched against structured names present in that season; unmatched names remain missing. A narrative yardage token is a listed quantity, not guaranteed net enforcement. No regex label is claimed to be an independent precision/recall audit.

| Row disposition evidence | Records |
| --- | ---: |
| accepted_evidence | 22,984 |
| compound_with_offsetting | 8 |
| declined_only | 2,776 |
| mention_without_parseable_clause | 5 |
| mixed_accepted_and_declined | 484 |
| offsetting_only | 442 |
| unresolved_or_compound | 19 |

There are 27,820 parseable foul clauses. Clause dispositions: declined=3,330, explicit_enforcement=23,500, offsetting=933, single_flagged_acceptance_not_independently_verified=37, unresolved=20.

## Component-level support

| Component present/recoverable under these rules | Candidate rows |
| --- | ---: |
| Source teams and valid field present (not proof of intended actor/phase) | 26,715 |
| Structured foul team present | 23,478 |
| Structured foul type present | 23,478 |
| Structured penalty-yard field present | 23,478 |
| Structured team/type/yards with exactly one parsed clause | 22,936 |
| All clause team tokens parsed | 26,712 |
| All relative clause sides resolvable with observed action/phase | 19,953 |
| Multiple foul clauses | 1,052 |
| First benchmark has an observed/canonical endpoint label | 26,224 |

Narrative broad actions add 11,128 candidate labels beyond raw broad-action codes. That useful recovery does not fix missing intended calls on no-snap events or prove that the remaining missing action is random. Clause-level type names are recovered for 27,472 clauses and listed yards for 23,502; these are not equivalent to complete, final accepted enforcement.

A net endpoint is only one outcome component. Complete foul timing, all final dispositions, replay/loss-of-down/automatic-first-down, possession and score changes, clock runoff/restart and untimed extensions are not encoded by one structured team/type/yards tuple. The source `first_down_penalty` flag also depends on the line to gain and must not be mistaken for a context-free automatic-first-down rule.

## Denominators and missing-action allocation sensitivity

For known ordinary played-action records, let `N_a` be the retained record count and `K_a` the record count with live-nullification evidence. Allocating `m_a` unknown records as extra action-specific events changes **both** numerator and denominator:

```text
record_fraction_a = (K_a + m_a) / (N_a + m_a)
```

This is a descriptive record fraction under an allocation rule. The desired action-conditioned hazard needs true intended-action decision/ready-for-play opportunities, which are not identified here.

| Recovered broad action | Ordinary records N | Live-nullification-evidence records K | K/N (selected records only) |
| --- | ---: | ---: | ---: |
| dropback | 156,412 | 8,374 | 5.354% |
| run | 96,245 | 2,428 | 2.523% |

Two sensitivity pools answer different questions:

1. **Possibly-live, unknown-action pool:** 326 records with suitable source team/field, no clear no-snap evidence, and unresolved ordinary action/timing. Some may actually be no-snap or special-team events. Allocating them entirely to run or dropback is a stress assumption, not sharp identification bounds.
2. **Including no-snap unknown calls:** the first pool plus 6,363 unknown-call no-snap records, assuming one ordinary intended-call opportunity per record. The numerator now means live nullification **or no-snap interruption**, not solely a live foul. This assumption is intentionally explicit and unverified; some calls could be kicks, and the source does not enumerate the actual exposure unit. It is not appropriate to label this result a learned hazard.

The 25/50/75% allocations are illustrative, not estimated plausible probabilities. Fractional allocated records are expected-count arithmetic, not hidden imputation. Other unresolved/conflicting records remain visible in the audit and are not silently assigned to this pool. Unknowns therefore do not disappear even where a given sensitivity calculation has a narrower scope.

### Including unknown no-snap calls: assumed interruption records

| Scenario | Pool | Run event-record fraction | Dropback event-record fraction | Run−dropback (pp) | Conditional-record 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | --- |
| observed_subset_only_not_population_hazard | 6,689 | 2.523% | 5.354% | -2.831 | [-2.976, -2.680] |
| none_of_pool_are_ordinary_live_nullifications | 6,689 | 2.523% | 5.354% | -2.831 | [-2.976, -2.680] |
| all_pool_assumed_run_nullifications | 6,689 | 8.857% | 5.354% | +3.503 | [+3.307, +3.717] |
| pool75percent_run | 6,689 | 7.352% | 6.355% | +0.997 | [+0.829, +1.172] |
| pool50percent_run | 6,689 | 5.796% | 7.335% | -1.539 | [-1.685, -1.385] |
| pool25percent_run | 6,689 | 4.187% | 8.295% | -4.108 | [-4.257, -3.958] |
| all_pool_assumed_dropback_nullifications | 6,689 | 2.523% | 9.235% | -6.713 | [-6.891, -6.536] |
| allocate_by_observed_action_record_fraction | 6,689 | 5.037% | 7.795% | -2.758 | [-2.899, -2.612] |

### Uncertain possibly-live records only

| Scenario | Pool | Run event-record fraction | Dropback event-record fraction | Run−dropback (pp) | Conditional-record 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | --- |
| observed_subset_only_not_population_hazard | 326 | 2.523% | 5.354% | -2.831 | [-2.976, -2.680] |
| none_of_pool_are_ordinary_live_nullifications | 326 | 2.523% | 5.354% | -2.831 | [-2.976, -2.680] |
| all_pool_assumed_run_nullifications | 326 | 2.852% | 5.354% | -2.502 | [-2.653, -2.348] |
| pool75percent_run | 326 | 2.770% | 5.403% | -2.633 | [-2.777, -2.482] |
| pool50percent_run | 326 | 2.688% | 5.452% | -2.765 | [-2.912, -2.616] |
| pool25percent_run | 326 | 2.605% | 5.502% | -2.896 | [-3.041, -2.745] |
| all_pool_assumed_dropback_nullifications | 326 | 2.523% | 5.551% | -3.028 | [-3.179, -2.875] |
| allocate_by_observed_action_record_fraction | 326 | 2.648% | 5.476% | -2.827 | [-2.972, -2.676] |

The small possibly-live pool does not reverse the selected-record ordering. Adding unknown no-snap calls under the explicit opportunity assumption can reverse it: 75% run allocation makes the run interruption fraction exceed dropback; 50% does not. This demonstrates sensitivity of the proposed full pre-decision interpretation, not a causal comparison or proof of any allocation. No observed no-snap event is backfilled from the next chosen play.

Intervals resample complete games, 1,000 draws, seed 42, **conditional on the selected records and fixed allocation rule**. They are not confidence bounds for an identified population hazard, do not account for incorrect timing labels or unknown exposure units, and are not a substitute for missing-action uncertainty. The chronological 2022/2023/2024 versions, by-field support and every assumption are retained in [penalty_benchmark.json](penalty_benchmark.json).

## Controller-visible support contract

The existing kernel is untouched. The new `penalty_contract` module lets a future controller check **global missing hazard**, even when an individual sampled play looks ordinary. A sample's `requires_external_rules` flag alone cannot detect penalty mass that was omitted from the fitted action distribution.

```python
from football_transition.explainable.penalty_contract import PenaltyCoverage, assess_penalty_support

coverage = PenaltyCoverage("dataset:a0500ee14d59ca26e9ab0372bb94b8f42de7f5c4318427bd4311a879be64dcc7")
status = assess_penalty_support(coverage, outcome_event="normal")
assert status.unresolved_probability is None   # unknown, never assumed zero
assert not status.complete_for_controller
status.require_complete()  # raises UnsupportedTransitionError with specific blocker codes
```

Default blockers are `INTENDED_ACTION_EXPOSURES_UNIDENTIFIED`, `NO_SNAP_OPPORTUNITY_DENOMINATOR_UNIDENTIFIED`, and `FULL_NULLIFICATION_HAZARD_NOT_IN_KERNEL`. An observed foul or attached penalty metadata adds `OUTCOME_PENALTY_ADJUDICATION_REQUIRED`; sample-level unsupported rules also remain explicit. The future caller must pass actual sample flags and metadata, not only the event name.

`UnresolvedPenaltyOutcome.from_audit_record` retains source keys, observed broad action (or None), timing/disposition evidence and the exact information still needed. It never fabricates gain, clock, possession or down ruling; `require_resolved()` raises. `PenaltyAssumptions` records a named missing-action allocation, exposure rule and external mechanism reference. Merely acknowledging a scenario does not clear missing-data blockers or implement the mechanism. Future coverage flags are explicit declarations that must be backed by the caller's referenced evidence; this repository's current kernel cannot set them true from the audit alone.

## Precise additional data and decision

The strongest justified result is the identification boundary and source-linked outcome evidence, not an unbiased action-conditioned hazard. Before fitting a controller-ready mechanism, obtain:

- Intended broad offensive/special-team call immediately before every snap/whistle, including aborted/no-snap events and ordinary no-foul cases; distinguish a revised call after a penalty from the previous intent.
- Ready-for-play/decision exposure records linked to snap/whistle and repeated dead-ball fouls, with a declared risk unit or duration. Narrative rows alone cannot verify a one-row/one-opportunity denominator.
- All foul IDs, teams, live/dead-ball timing, accepted/declined/offsetting decisions and compound/previous-play links, rather than one flattened foul tuple.
- Final net field movement, possession, scoring, replay/loss-of-down/automatic first-down, and clock/runoff/restart/untimed-extension adjudication.
- Independently checked annotation definitions and missing-label mechanisms. A future complete-case model needs evidence that its observation restriction matches the intended transition population, or an explicitly justified sensitivity model.

More complete official gamebook/film annotation can help recover played-foul labels and dispositions. It cannot reveal an unexecuted intended call without additional evidence or assumptions. Alternatively, a separately justified exogenous pre-snap mechanism could be specified with its own opportunity definition; that would be an explicit model assumption, not a conclusion supplied by this audit.

Retain the current portfolio, keep penalty coverage marked incomplete, and prevent a controller from treating the missing branch as zero risk. No full officiating engine, predictive hazard calibration, new 2025 predictions or deployment replacement was performed.

## Reproduce and preserve

```sh
timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.penalty_experiments
uv run python scripts/explainable/report_penalties.py
uv run pytest -q
uv run ruff check .
```

Dataset ID: `a0500ee14d59ca26e9ab0372bb94b8f42de7f5c4318427bd4311a879be64dcc7`. The [snapshot manifest](penalty_dataset.json) retains exact raw/prepared/derived hashes and source attribution/retrieval URLs. Plans, source snapshots, outcome-only attribution rules, chronological definitions, seed, retained candidate/clause tables, unavailable-model reasons, sensitivity artifacts and example support reports are registered in the existing tracker. The all-row table is `data/explainable/penalties/records.parquet`; foul clauses are `data/explainable/penalties/clauses.parquet`; plan/summary are `experiments/explainable/penalty_plan.json` and `experiments/explainable/penalty_summary.json`. Preserve input bytes and experiments together. The [original benchmark](model_report.md) remains the historical evaluated model, with its limitations intact.
