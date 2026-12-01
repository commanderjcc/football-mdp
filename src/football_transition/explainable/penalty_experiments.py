"""Bounded identification/denominator batch, not an invented action-conditioned hazard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.penalty_audit import RULES, YEARS, allocation_sensitivity, prepare_audit
from football_transition.explainable.penalty_contract import (
    PenaltyCoverage,
    UnresolvedPenaltyOutcome,
    assess_penalty_support,
)
from football_transition.explainable.tracking import Run, canonical, verify, write_json

BATCH = "nullifying-penalty-identification-v1"
FOLDS = [{"history": list(range(2018, 2022)), "audit_season": [2022]},
         {"history": list(range(2018, 2023)), "audit_season": [2023]},
         {"history": list(range(2018, 2024)), "audit_season": [2024]}]


def allocation_intervals(frame: pd.DataFrame, include_no_snap: bool, *, draws: int = 1000, seed: int = 42) -> list[dict]:
    scenarios = allocation_sensitivity(frame, include_no_snap=include_no_snap)
    f = frame.copy()
    known = f.ordinary_record_with_known_broad_action
    f["nr"] = (known & f.observed_action.eq("run")).astype(int)
    f["np"] = (known & f.observed_action.eq("dropback")).astype(int)
    f["kr"] = (known & f.observed_action.eq("run") & f.live_nullified_penalty).astype(int)
    f["kp"] = (known & f.observed_action.eq("dropback") & f.live_nullified_penalty).astype(int)
    pool = f.potential_unknown_action_nullification
    if include_no_snap:
        pool |= f.candidate & f.no_snap_evidence & f.observed_action.eq("unknown") & f.valid_actor_and_field & ~f.deleted
    f["unknown"] = pool.astype(int)
    grouped = f.groupby("game_id")[["nr", "np", "kr", "kp", "unknown"]].sum()
    grouped = grouped.loc[grouped.sum(axis=1).gt(0)]
    values = grouped.to_numpy(float)
    rng = np.random.default_rng(seed)
    samples = [[] for _ in scenarios]
    for start in range(0, draws, 100):
        ids = rng.integers(0, len(values), size=(min(100, draws-start), len(values)))
        totals = values[ids].sum(axis=1)
        nr, npass, kr, kp, unknown = totals.T
        for j, scenario in enumerate(scenarios):
            fraction = scenario["assumed_pool_run_fraction"]
            if fraction is None or fraction < 0:
                run, passed = np.zeros(len(nr)), np.zeros(len(nr))
            else:
                if scenario["scenario"] == "allocate_by_observed_action_record_fraction":
                    fraction = nr/(nr+npass)
                run, passed = fraction*unknown, (1-fraction)*unknown
            difference = (kr+run)/(nr+run)-(kp+passed)/(npass+passed)
            samples[j].extend(difference.tolist())
    for scenario, sample in zip(scenarios, samples, strict=True):
        scenario["conditional_record_bootstrap"] = {
            "quantity": "run_minus_dropback_record_fraction_under_fixed_allocation_assumption",
            "confidence_interval_95": np.quantile(sample, [.025, .975]).tolist(), "draws": draws,
            "seed": seed, "games": len(values), "unit": "probability", "resampling_unit": "game",
            "warning": "Conditional variation of selected recorded units; not identification bounds, causal uncertainty or calibrated population hazard"}
    return scenarios


def batch(root: Path) -> dict:
    root = root.resolve()
    plan = {"batch": BATCH, "years": YEARS, "rules": RULES, "folds": FOLDS,
            "one_thread": True, "seed": 42, "max_model_fits": 0, "audit_passes": 1,
            "record_bootstrap_draws": 1000, "wall_budget_seconds": 600,
            "no_fit_reason": "No verified intended-action and ready-for-play exposure denominator for the full action-conditioned MDP hazard; recoverable played-record cohort is selected by observability",
            "missing_action_sensitivity": "Two pools: uncertain possibly-live records; plus unknown-call no-snap records under one-record-one-opportunity assumption",
            "allocation_fractions": [0, .25, .5, .75, 1, "observed_action_fraction", "not_ordinary"],
            "2025": "No new2025raw-file read, labels, fitting or predictions; old outcome bytes only hashed for provenance",
            "outcome_only": "Narrative/penalty/outcome labels never feed a pre-snap model",
            "nonidentification_not_zero": "Unestimated hazard and unavailable proper/calibration scores remain null, not zero"}
    plan_path = root/"experiments/explainable/penalty_plan.json"
    if plan_path.exists() and canonical(json.loads(plan_path.read_text())) != canonical(plan):
        raise ValueError("Existing penalty plan differs; declare a new batch")
    write_json(plan_path, plan)
    frame, clauses, dataset, audit = prepare_audit(root)
    splits = {"folds": FOLDS, "role": "chronological source/identification audit, no fitted or scored population hazard",
              "years": list(YEARS), "2025": "not analyzed"}
    with Run(root, name=f"{BATCH}/source-denominator-audit", dataset=dataset,
             config={"batch": BATCH, "plan": plan, "hazard_model_fitted": False},
             splits=splits, features=[]) as run:
        write_json(run.path/"plan.json", plan)
        write_json(run.path/"audit.json", audit)
        for name in ["plan.json", "audit.json"]:
            run.artifact(run.path/name)
        frame.loc[frame.candidate].to_parquet(run.path/"penalty_evidence.parquet", index=False)
        clauses.to_parquet(run.path/"foul_clauses.parquet", index=False)
        run.artifact(run.path/"penalty_evidence.parquet")
        run.artifact(run.path/"foul_clauses.parquet")
        coverage = PenaltyCoverage("dataset:"+dataset["dataset_id"])
        normal = assess_penalty_support(coverage, outcome_event="normal")
        examples = []
        # Deterministic category examples retain source keys. They are not a
        # random-validation estimate of a parser's precision/recall.
        for _, group in frame.loc[frame.candidate].groupby(["timing_evidence", "disposition"], sort=True):
            for record in group.head(2).to_dict("records"):
                examples.append(UnresolvedPenaltyOutcome.from_audit_record(record, coverage.evidence_reference).to_dict())
        write_json(run.path/"controller_support.json", {"ordinary_sample": normal.to_dict(), "unresolved_examples": examples,
                                                        "hazard_probability": None, "calibration": None,
                                                        "proper_scores": None, "reason": plan["no_fit_reason"]})
        run.artifact(run.path/"controller_support.json")
        # Store all retained row keys and per-mechanism known/missing-action counts.
        mechanism = frame.loc[frame.candidate].groupby(["timing_evidence", "disposition", "observed_action"], dropna=False).size().reset_index(name="records")
        mechanism.to_parquet(run.path/"mechanism_action_counts.parquet", index=False)
        run.artifact(run.path/"mechanism_action_counts.parquet")
        run.log_metrics({"raw_rows": len(frame), "candidate_rows": audit["overall"]["candidate_rows"],
                         "unknown_action_candidates": audit["overall"]["unknown_action_candidates"],
                         "hazard_model_fitted": False})
    audit_run = run.path.name
    with Run(root, name=f"{BATCH}/allocation-identification-sensitivity", dataset=dataset,
             config={"batch": BATCH, "plan": plan, "assumption_only": True},
             splits=splits, features=[]) as sensitivity:
        samples = {"possibly_live_unknown_only": allocation_intervals(frame, False),
                   "including_no_snap_one_record_one_opportunity": allocation_intervals(frame, True)}
        chronology = {}
        for fold in FOLDS:
            season = fold["audit_season"][0]
            val = frame.loc[frame.season.eq(season)]
            chronology[str(season)] = {"history_seasons": fold["history"],
                                      "possibly_live_unknown_only": allocation_intervals(val, False),
                                      "including_no_snap_one_record_one_opportunity": allocation_intervals(val, True)}
        field_support = []
        for lower, upper in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]:
            part = frame.loc[frame.yardline_100.gt(lower)&frame.yardline_100.le(upper)]
            field_support.append({"field_interval_left_open_right_closed": [lower, upper],
                                  "ordinary_known_action_records": int(part.ordinary_record_with_known_broad_action.sum()),
                                  "uncertain_action_pool": int(part.potential_unknown_action_nullification.sum()),
                                  "no_snap_evidence": int(part.no_snap_evidence.sum())})
        result = {"pools": samples, "chronology": chronology, "field_support": field_support,
                  "hazard_model": None, "calibration": None, "proper_scores": None,
                  "reason": plan["no_fit_reason"], "scope": "assumption-dependent recorded-event fractions, not population hazards"}
        write_json(sensitivity.path/"allocation_sensitivity.json", result)
        sensitivity.artifact(sensitivity.path/"allocation_sensitivity.json")
        sensitivity.log_metrics({"model_fits": 0, "pool_assumption_sets": 2, "2025_predictions": 0})
    summary = {"batch": BATCH, "plan": plan, "dataset_id": dataset["dataset_id"], "audit": audit,
               "sensitivity": result, "runs": {"audit": audit_run, "sensitivity": sensitivity.path.name},
               "decision": "No defensible full action-conditioned penalty hazard fit; preserve incumbent and expose unresolved coverage",
               "additional_data": ["intended broad action before every penalty or snap, including aborted/no-snap and special-team plans",
                                   "ready-for-play/decision-opportunity records linked through whistles, repeated fouls and reselected calls",
                                   "all foul IDs, teams, timing, final accepted/declined/offsetting dispositions and compound links",
                                   "adjudicated net field/possession/score/down-distance/clock and untimed-extension outcomes",
                                   "validated source definitions and an audited missing-label mechanism before using complete cases"],
               "controller_contract": "PenaltyCoverage/assess_penalty_support checks missing global hazard even on ordinary outcomes; scenario acknowledgements never clear blockers"}
    write_json(root/"experiments/explainable/penalty_summary.json", summary)
    for run_id in summary["runs"].values():
        if verify(root, root/ "experiments/explainable"/run_id):
            raise ValueError("Penalty artifact integrity failure")
    print(json.dumps({"dataset_id": dataset["dataset_id"], "runs": summary["runs"], "counts": audit["overall"],
                      "decision": summary["decision"]}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    with threadpool_limits(limits=1):
        batch(parser.parse_args().root)


if __name__ == "__main__":
    main()
