"""Fail-closed coverage and unresolved-outcome interface for a future controller.

This module neither estimates a missing hazard nor administers NFL penalties.
Acknowledging an allocation scenario does not identify or implement its mechanism.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from football_transition.explainable.mdp import UnsupportedTransitionError


@dataclass(frozen=True)
class PenaltyCoverage:
    evidence_reference: str
    intended_action_exposures_identified: bool = False
    no_snap_opportunities_identified: bool = False
    nullification_hazard_in_kernel: bool = False

    def __post_init__(self) -> None:
        if not self.evidence_reference.strip():
            raise ValueError("A source/dataset/assumption evidence reference is required")


@dataclass(frozen=True)
class PenaltyAssumptions:
    scenario_id: str
    missing_action_allocation: str
    snap_opportunity_rule: str
    external_mechanism_reference: str
    warning: str = "Scenario acknowledgement only; not identified data or an implemented hazard"

    def __post_init__(self) -> None:
        if any(not getattr(self, name).strip() for name in ["scenario_id", "missing_action_allocation",
                                                           "snap_opportunity_rule", "external_mechanism_reference"]):
            raise ValueError("Document allocation, exposure and external mechanism assumptions explicitly")


@dataclass(frozen=True)
class PenaltySupport:
    complete_for_controller: bool
    blockers: tuple[str, ...]
    evidence_reference: str
    scenario_id: str | None
    unresolved_probability: None = None
    note: str = "Missing probability mass is unknown, not zero; this guard does not supply a hazard or adjudication"

    def require_complete(self) -> None:
        if not self.complete_for_controller:
            raise UnsupportedTransitionError("Penalty transition unsupported: "+", ".join(self.blockers))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_penalty_support(
    coverage: PenaltyCoverage, *, outcome_event: str, penalty_metadata: Mapping[str, Any] | None = None,
    sample_requires_external_rules: bool = False, assumptions: PenaltyAssumptions | None = None,
) -> PenaltySupport:
    """Check missing population hazard even for an apparently ordinary sampled play.

    Coverage flags are declarations backed by the caller's referenced evidence;
    this repository's current kernel has all three flags false. An assumption ID
    is retained for sensitivity analysis but never clears a missing-data blocker.
    Even fully identified future hazard coverage cannot adjudicate a sampled foul.
    """
    blockers = []
    if not coverage.intended_action_exposures_identified:
        blockers.append("INTENDED_ACTION_EXPOSURES_UNIDENTIFIED")
    if not coverage.no_snap_opportunities_identified:
        blockers.append("NO_SNAP_OPPORTUNITY_DENOMINATOR_UNIDENTIFIED")
    if not coverage.nullification_hazard_in_kernel:
        blockers.append("FULL_NULLIFICATION_HAZARD_NOT_IN_KERNEL")
    if outcome_event == "penalty" or penalty_metadata is not None:
        blockers.append("OUTCOME_PENALTY_ADJUDICATION_REQUIRED")
    if sample_requires_external_rules:
        blockers.append("SAMPLE_REQUIRES_EXTERNAL_RULES")
    return PenaltySupport(not blockers, tuple(blockers), coverage.evidence_reference,
                          assumptions.scenario_id if assumptions else None)


@dataclass(frozen=True)
class UnresolvedPenaltyOutcome:
    source_game_id: str
    source_play_id: float
    evidence_reference: str
    observed_broad_action: str | None
    timing_evidence: str
    disposition_evidence: str
    clause_count: int
    required_information: tuple[str, ...]

    @classmethod
    def from_audit_record(cls, record: Mapping[str, Any], evidence_reference: str) -> UnresolvedPenaltyOutcome:
        if not bool(record.get("candidate", False)):
            raise ValueError("Record is not a penalty candidate")
        action = record.get("observed_action")
        required = ["adjudicated_net_gain_and_possession", "down_and_distance_enforcement",
                    "clock_runoff_restart_or_untimed_extension", "scoring_and_phase_effects"]
        if action in {None, "unknown"}:
            required.append("intended_action_or_explicit_missing_action_assumption")
        if record.get("timing_evidence") in {"snap_or_timing_unresolved", "conflicting_snap_evidence"}:
            required.append("snap_and_foul_timing")
        if record.get("disposition") in {"unresolved_or_compound", "flagged_no_parseable_clause",
                                         "mention_without_parseable_clause", "compound_with_offsetting"}:
            required.append("all_fouls_and_final_dispositions")
        return cls(str(record["game_id"]), float(record["play_id"]), evidence_reference,
                   None if action in {None, "unknown"} else str(action), str(record["timing_evidence"]),
                   str(record["disposition"]), int(record["clause_count"]), tuple(required))

    def require_resolved(self) -> None:
        raise UnsupportedTransitionError("Unresolved penalty outcome: "+", ".join(self.required_information))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
