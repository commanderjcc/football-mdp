import json

import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.mdp import UnsupportedTransitionError
from football_transition.explainable.penalty_audit import (
    allocation_sensitivity,
    audit_frame,
    disposition_evidence,
)
from football_transition.explainable.penalty_contract import (
    PenaltyAssumptions,
    PenaltyCoverage,
    UnresolvedPenaltyOutcome,
    assess_penalty_support,
)


def fixture_rows():
    desc = [
        "(Shotgun) A-QB pass incomplete. PENALTY on B-1, Defensive Pass Interference, 9 yards, enforced at A 30 - No Play.",
        "(Shotgun) PENALTY on A-2, False Start, 5 yards, enforced at A 30 - No Play.",
        "PENALTY on B-1, Defensive Pass Interference, 9 yards, enforced at A 30 - No Play.",
        "A-QB pass short right. Penalty on A-2, Holding, declined.",
        "A-QB pass incomplete. Penalty on A-1, Holding, offsetting, enforced at A 30 - No Play. Penalty on B-2, Holding, offsetting.",
        "A-QB scrambles left end to A 40. PENALTY on A-2, Holding, 10 yards, enforced at A 30 - No Play.",
        "(Field Goal formation) PENALTY on A, Delay of Game, 5 yards, enforced at A 30 - No Play.",
        "After the play PENALTY on B-1, Unnecessary Roughness, 15 yards, enforced at A 40.",
        "Administrative end of quarter.",
        "A-QB pass incomplete. PENALTY on B-1, Holding, 5 yards, enforced at A 30. Penalty on A-2, Holding, declined.",
        "A-RB left end for 2 yards then backward pass out of bounds.",
        "(Spike formation) PENALTY on A, False Start, 5 yards, enforced at A 30 - No Play.",
        "A-RB left end for 2 yards, pass to A-X. PENALTY on A-2, Holding, 10 yards, enforced at A 30 - No Play.",
    ]
    frame = pd.DataFrame({"season": 2024, "game_id": "g", "play_id": np.arange(len(desc)), "desc": desc,
                          "play_type": ["no_play", "no_play", "no_play", "pass", "no_play", "run", "no_play", "no_play",
                                        None, "pass", "run", "no_play", "no_play"],
                          "penalty": [1, 1, 1, 0, np.nan, 1, 1, 1, np.nan, 1, 0, 1, 1],
                          "penalty_type": ["Defensive Pass Interference", "False Start", "Defensive Pass Interference", None,
                                           None, "Holding", "Delay of Game", "Unnecessary Roughness", None,
                                           "Holding", None, "False Start", "Holding"],
                          "penalty_team": ["B", "A", "B", None, None, "A", "A", "B", None, "B", None, "A", "A"],
                          "posteam": "A", "defteam": "B", "yardline_100": 70, "play_deleted": 0})
    # Team abbreviations in real data have2–3characters.
    frame["desc"] = frame.desc.str.replace(" on A", " on AA").str.replace(" on B", " on BB")
    frame["posteam"], frame["defteam"] = "AA", "BB"
    frame["penalty_team"] = frame.penalty_team.replace({"A": "AA", "B": "BB"})
    return frame


def test_all_raw_rows_retained_and_label_only_action_attribution_is_conservative():
    frame, clauses = audit_frame(fixture_rows())
    assert len(frame) == len(fixture_rows())
    assert frame.iloc[0].observed_action == "dropback" and frame.iloc[0].live_nullified_penalty
    assert frame.iloc[1].no_snap_evidence and frame.iloc[1].observed_action == "unknown"
    # DPI wording alone never supplies intended action or snap timing.
    assert frame.iloc[2].observed_action == "unknown"
    assert frame.iloc[2].potential_unknown_action_nullification
    assert frame.iloc[3].disposition == "declined_only" and not frame.iloc[3].live_nullified_penalty
    assert frame.iloc[4].candidate and frame.iloc[4].disposition == "offsetting_only"
    assert not frame.iloc[4].penalty_flag
    assert frame.iloc[5].observed_action == "dropback"
    assert frame.iloc[6].no_snap_evidence and frame.iloc[6].observed_action == "unknown"
    assert frame.iloc[7].timing_evidence == "postplay_or_deadball_text_evidence"
    assert not frame.iloc[8].candidate
    assert frame.iloc[9].disposition == "mixed_accepted_and_declined"
    assert frame.iloc[10].observed_action == "run"
    assert frame.iloc[11].no_snap_evidence and frame.iloc[11].observed_action == "unknown"
    assert frame.iloc[12].observed_action == "unknown" and frame.iloc[12].action_basis.startswith("conflicting")
    assert len(clauses.loc[clauses.play_id.eq(4)]) == 2
    assert "Defensive Pass Interference" in clauses.listed_foul_type.to_list()
    # These are outcome audit tables, not a predictor design matrix.
    assert "desc" not in frame and "down" not in frame and "clock" not in frame


def test_clause_disposition_not_replaced_by_global_penalty_flag():
    desc = "Penalty on AA-1, Holding, offsetting, enforced at AA 30 - No Play. Penalty on BB-2, Holding, offsetting."
    parsed = disposition_evidence(desc, False)
    assert parsed["disposition"] == "offsetting_only"
    assert parsed["clause_teams"] == ["AA", "BB"]
    assert disposition_evidence("Penalty on AA, Holding, declined.", True)["disposition"] == "declined_only"
    assert disposition_evidence(None, True)["disposition"] == "flagged_no_parseable_clause"


def test_allocation_changes_both_numerator_and_exposure_not_only_events():
    frame, _ = audit_frame(fixture_rows())
    live = allocation_sensitivity(frame)
    all_run = next(r for r in live if r["scenario"] == "all_pool_assumed_run_nullifications")
    n, k, m = all_run["run_records"], all_run["known_run_nullifications"], all_run["unknown_pool"]
    assert all_run["run_nullification_record_fraction"] == pytest.approx((k+m)/(n+m))
    broader = allocation_sensitivity(frame, include_no_snap=True)
    assert broader[0]["unknown_pool"] > live[0]["unknown_pool"]
    assert "not identified hazards" in all_run["status"]


def test_controller_guard_checks_population_hazard_even_on_ordinary_sample():
    coverage = PenaltyCoverage("dataset:audited")
    status = assess_penalty_support(coverage, outcome_event="normal")
    assert not status.complete_for_controller and status.unresolved_probability is None
    assert "FULL_NULLIFICATION_HAZARD_NOT_IN_KERNEL" in status.blockers
    with pytest.raises(UnsupportedTransitionError, match="EXPOSURES_UNIDENTIFIED"):
        status.require_complete()
    assumption = PenaltyAssumptions("stress-only", "allocate unknown75%run", "one-record-one-opportunity", "scenario-file.json")
    acknowledged = assess_penalty_support(coverage, outcome_event="normal", assumptions=assumption)
    assert acknowledged.scenario_id == "stress-only" and not acknowledged.complete_for_controller
    complete_external = PenaltyCoverage("external:verified", True, True, True)
    penalty = assess_penalty_support(complete_external, outcome_event="penalty", penalty_metadata={})
    assert not penalty.complete_for_controller and "OUTCOME_PENALTY_ADJUDICATION_REQUIRED" in penalty.blockers
    assess_penalty_support(complete_external, outcome_event="normal").require_complete()
    json.dumps(status.to_dict(), allow_nan=False)


def test_unresolved_outcome_never_fabricates_gain_clock_or_action():
    frame, _ = audit_frame(fixture_rows())
    evidence = UnresolvedPenaltyOutcome.from_audit_record(frame.iloc[2].to_dict(), "dataset:audited")
    assert evidence.observed_broad_action is None
    assert "snap_and_foul_timing" in evidence.required_information
    assert "adjudicated_net_gain_and_possession" in evidence.required_information
    assert not hasattr(evidence, "gain")
    with pytest.raises(UnsupportedTransitionError, match="Unresolved penalty"):
        evidence.require_resolved()
    with pytest.raises(ValueError, match="not a penalty"):
        UnresolvedPenaltyOutcome.from_audit_record(frame.iloc[8].to_dict(), "dataset:audited")
    json.dumps(evidence.to_dict(), allow_nan=False)


def test_conflicting_no_snap_type_and_play_narrative_are_retained_but_not_clean_exposures():
    raw = fixture_rows().iloc[:1].copy()
    raw["penalty_type"] = "False Start"
    raw["desc"] = "AA-QB pass incomplete. PENALTY on AA-2, False Start, 5 yards, enforced at AA 30 - No Play."
    frame, _ = audit_frame(raw)
    assert len(frame) == 1 and frame.iloc[0].snap_evidence_conflict
    assert frame.iloc[0].timing_evidence == "conflicting_snap_evidence"
    assert not frame.iloc[0].ordinary_record_with_known_broad_action
    assert not frame.iloc[0].live_nullified_penalty


def test_bootstrap_only_quantifies_conditional_record_variation_under_declared_scenario():
    from football_transition.explainable.penalty_experiments import allocation_intervals

    frame, _ = audit_frame(fixture_rows())
    scenarios = allocation_intervals(frame, True, draws=50, seed=42)
    for row in scenarios:
        interval = row["conditional_record_bootstrap"]["confidence_interval_95"]
        assert interval[0] == pytest.approx(row["run_minus_dropback"])
        assert interval[1] == pytest.approx(row["run_minus_dropback"])
        assert "not identification bounds" in row["conditional_record_bootstrap"]["warning"]
        assert row["conditional_record_bootstrap"]["games"] == 1
