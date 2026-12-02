# Sol review ledger

Scope: kickoff additions relative to field-goal PR #26, base
`97b869d485d7e647eb38554d44e0cb38cb4a89ef`. No changes to other models.
Provider: Codex, requested model `gpt-6.2-sol`, unprefixed account route;
executed account, effort and usage were not exposed in the returned result.

Round 1: CHANGES.

- S1, blocker, fixed: play IDs are not chronology. Reused existing
  `predictive.chronology.order_plays`, added sequence/timeout source columns,
  and regression for archived `2024_18_CHI_GB` kick 4036 → no-play 3985.
  This retains the original Chicago-20 endpoint, before the next snap's penalty.
- S2, should, fixed: skip explicit timeout records without down/field state.
  Preserve nullified snaps with state and subsequent re-kicks as barriers.
  Added timeout regression. Rebuilt artifact and all metrics with both fixes.

Round 2: APPROVE with `gpt-6.2-sol`. S1 and S2 resolved; no new blocker
or should findings. Reviewer independently passed all 13 kickoff tests.
Account, reasoning effort and usage were not exposed.

Final proof: all 175 repository tests pass under Python 3.12; lint and diff
whitespace checks pass. Archived examples produce the expected endpoint
coordinates. Training reproduces the final artifact byte-for-byte; its metadata
matches the report, and the built wheel includes the same artifact.
Before-review full diff size was not captured; the final code adds 450 lines
across inference, training and kickoff tests, plus documentation and generated
artifact/evidence. The only behavioral review changes were chronology/timeout
label fixes and their two regression tests.
No declined findings. Specification and holdout were not tuned after review.
