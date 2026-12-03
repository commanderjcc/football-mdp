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

## Requested clock extension

The user subsequently required clock interactions. Scope is the delta from
`525a5c4080e2c0934bee3ef4f126d8d9b04457c3` in the same kickoff paths.
This is a new timing head and clock-state API, retaining the reviewed spatial
law and explicitly distinguishing game-clock seconds from elapsed live time.
Tactics and eligibility are outside this extension.

Clock round 1: APPROVE with `gpt-6.1-sol`, medium reasoning. No
actionable findings. Reviewer independently passed 22 targeted tests, checked
all four action/rule groups for normalized one-second laws, and confirmed
legacy unknown timing. Account and usage were not exposed. Initial `gpt-6.2-sol` review failed before
reviewing with a usage-limit error; task cancellation confirmed terminal
`failed`. This is not a completed review round. Retrying `gpt-6.1-sol` from
the current catalog via the unprefixed Codex route; account/effort remain
unexposed in the initial attempt. The successful retry exposed medium
reasoning. The failed attempt does not count as a review round.

Pre-review proof: 184 tests and lint pass; the schema-2 artifact is bundled
in the built wheel. A direct bundled-model 1-second joint-law check normalizes
and retains legal resulting clocks and physical endpoints. All previous spatial
features, labels, histories and endpoint evaluation scores are unchanged.
Timing assessment has 1,432 supported labels, including 25 onsides; no tuning.

Final clock-extension diff: 488 insertions, 16 deletions before the review
outcome documentation update; review requested no behavior changes.
No fixed or declined clock findings. Artifact reproduction matched byte-for-byte.

Rebased onto field-goal base `493777a` after its clock-context update.
Git range-diff confirmed both kickoff commits unchanged by the rebase.
Combined-branch proof: 187 tests and lint pass; wheel builds and the kickoff
artifact still matches the reproduced snapshot byte-for-byte.
