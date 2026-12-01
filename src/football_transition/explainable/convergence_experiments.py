"""Seven-call numerical batch; no deployment replacement or new2025predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.context_experiments import tail_calibration
from football_transition.explainable.convergence import CONFIG, diagnostics, fit_budget, probability_stability
from football_transition.explainable.data import ACTION_EVENTS, action_support
from football_transition.explainable.evaluation import evaluate, paired_game_bootstrap
from football_transition.explainable.tracking import (
    Run,
    canonical,
    digest,
    register_dataset,
    verify,
    write_json,
)

FOLDS = [{"train": list(range(2018, 2022)), "validation": [2022]},
         {"train": list(range(2018, 2023)), "validation": [2023]},
         {"train": list(range(2018, 2024)), "validation": [2024]}]
BATCH = "dropback-spline-convergence-v1"


def prepare(root: Path) -> tuple[pd.DataFrame, dict, dict]:
    original = json.loads((root/"experiments/explainable/summary.json").read_text())
    reference = next(r for r in original["selection"]["candidates"] if r["name"] == "spline-k11-C10")
    final_path = root/ "experiments/explainable"/original["holdout_run_id"]
    ref_path = root/ "experiments/explainable"/reference["run_id"]
    for path in [final_path, ref_path]:
        if verify(root, path):
            raise ValueError(f"Original artifact integrity failure: {path}")
    source = root/"data/explainable/processed/transitions.parquet"
    original_manifest = json.loads((root/"data/explainable/processed/manifest.json").read_text())
    expected = next(f["sha256"] for f in original_manifest["files"] if f["path"] == str(source.relative_to(root)))
    if digest(source) != expected:
        raise ValueError("Original prepared data changed")
    frame = pd.read_parquet(source, filters=[("season", "<=", 2024), ("action", "==", "dropback")])
    output = root/"data/explainable/convergence"
    output.mkdir(exist_ok=True)
    frame.to_parquet(output/"dropbacks.parquet", index=False)
    provenance = {"original_dataset_id": original_manifest["dataset_id"],
                  "original_final_run": final_path.name, "reference_run": ref_path.name,
                  "target_component": "dropback/spline-k11-C10,11knots,C10,prior_mix0.01",
                  "rows": len(frame), "count_by_season": frame.groupby("season").size().to_dict(),
                  "features": ["action", "yardline_100"], "max_season": int(frame.season.max()),
                  "aggregation": "exact repeated field/target counts as sklearn sample weights; no data removal or new likelihood",
                  "2025": "not loaded into frame or predicted; previous report and model preserved"}
    inputs = [source, output/"dropbacks.parquet", final_path/"model.joblib", ref_path/"model.joblib"]
    manifest = register_dataset(root, inputs, sources=original_manifest["sources"],
                                recipe={"version": 1, "config": CONFIG, "provenance": provenance,
                                        "transform_sha256": digest(Path(__file__).with_name("convergence.py"))},
                                destination=output/"manifest.json")
    write_json(output/"provenance.json", provenance)
    return frame, manifest, provenance


def _store_evaluation(run: Run, model, frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    metrics, scores = evaluate(model, frame)
    calibration, tails = tail_calibration(model, frame)
    scores.to_parquet(run.path/"validation_scores.parquet", index=False)
    tails.to_parquet(run.path/"tail_scores.parquet", index=False)
    write_json(run.path/"validation_metrics.json", metrics)
    write_json(run.path/"tail_calibration.json", calibration)
    for name in ["validation_scores.parquet", "tail_scores.parquet", "validation_metrics.json", "tail_calibration.json"]:
        run.artifact(run.path/name)
    run.log_metrics({"validation_nll": metrics["joint_nll"], "validation_event_nll": metrics["event_nll"],
                     "validation_brier": metrics["joint_brier"]})
    return metrics, scores


def batch(root: Path) -> dict:
    root = root.resolve()
    frame, dataset, provenance = prepare(root)
    splits = {"folds": FOLDS, "role": "retrospective pre-2025 chronological numerical development",
              "same_rows": "baseline and continuation exact same training/validation dropbacks",
              "original_training_probe": "2018-2024train only, no2025scores",
              "target": "joint mechanism/gainbin, original prior mixture and geometry unchanged"}
    plan = {"batch": BATCH, "dataset_id": dataset["dataset_id"], "config": CONFIG, "splits": splits,
            "candidates": ["cold lbfgs300", "warm same C/tol/basis lbfgs additional900"],
            "max_optimization_calls": 7, "max_total_iterations": 4500, "cpu_threads": 1, "wall_budget_seconds": 600,
            "no_alternative": "Only identical-model optimization continuation; no feature/model sweep",
            "diagnostics": "exact mean regularized training objective/gradient, weighted feature SVD,class imbalance,probabilityTV,proper scores,tails",
            "saved_deployment_probe": "Same donor training rows and parameters, one additional900iteration call; training/field-grid diagnostic only",
            "decision": "optimizer convergence and predictive replacement are separate; incumbent unchanged in this batch"}
    plan_path = root/"experiments/explainable/convergence_plan.json"
    if plan_path.exists() and canonical(json.loads(plan_path.read_text())) != canonical(plan):
        raise ValueError("Existing numerical plan differs")
    write_json(plan_path, plan)
    support = {a: action_support(a) for a in ACTION_EVENTS}
    fold_reports, run_ids, low_scores, high_scores = [], [], [], []
    for fold_id, fold in enumerate(FOLDS):
        train = frame.loc[frame.season.isin(fold["train"])].reset_index(drop=True)
        val = frame.loc[frame.season.isin(fold["validation"])].reset_index(drop=True)
        if set(train.game_id)&set(val.game_id):
            raise ValueError("Game split overlap")
        low = None
        details = {}
        for stage, budget in [("cold300", 300), ("continue900", 900)]:
            existing = []
            for path in (root/ "experiments/explainable").glob("*/run.json"):
                m = json.loads(path.read_text())
                if (m["status"] == "completed" and m["dataset"]["dataset_id"] == dataset["dataset_id"]
                    and m["config"].get("batch") == BATCH and m["config"].get("fold") == fold_id
                    and m["config"].get("stage") == stage and m["splits"] == splits):
                    existing.append((path.parent, m))
            if existing:
                path, manifest = existing[-1]
                if verify(root, path):
                    raise ValueError("Resume integrity failure")
                model = load_model(path/"model.joblib")
                info = json.loads((path/"optimizer.json").read_text())
                metrics = json.loads((path/"validation_metrics.json").read_text())
                scores = pd.read_parquet(path/"validation_scores.parquet")
            else:
                with Run(root, name=f"{BATCH}/{stage}/val{fold['validation'][0]}", dataset=dataset,
                         config={"batch": BATCH, "fold": fold_id, "stage": stage, "plan": plan,
                                 "max_iter_this_call": budget, "total_iteration_budget": 300 if low is None else 1200,
                                 "train_rows": len(train), "validation_rows": len(val)},
                         splits=splits, features=["action", "yardline_100"]) as run:
                    model, info = fit_budget(train, support, start=low, max_iter=budget)
                    metrics, scores = _store_evaluation(run, model, val)
                    write_json(run.path/"optimizer.json", info)
                    write_json(run.path/"explanation.json", model.explain("dropback", 70))
                    joblib.dump(model, run.path/"model.joblib")
                    for name in ["optimizer.json", "explanation.json", "model.joblib"]:
                        run.artifact(run.path/name)
                    run.log_metrics({"train_objective": info["diagnostics"]["objective"],
                                     "gradient_inf": info["diagnostics"]["gradient_inf"],
                                     "iterations_this_call": info["diagnostics"]["iterations"],
                                     "hit_iteration_budget": info["hit_budget"], "seconds": info["seconds"]})
                path, manifest = run.path, run.manifest
            run_ids.append(path.name)
            details[stage] = {"run_id": path.name, "optimizer": info, "validation": metrics,
                              "source_sha256": manifest["code"]["snapshot_sha256"],
                              "model_sha256": manifest["artifacts"]["model.joblib"]["sha256"]}
            print(json.dumps({"fold": fold_id, "stage": stage, "iterations": info["diagnostics"]["iterations"],
                              "gradient_inf": info["diagnostics"]["gradient_inf"], "nll": metrics["joint_nll"]}), flush=True)
            if stage == "cold300":
                low = model
                low_score = scores
            else:
                high = model
                high_score = scores
        low_scores.append(low_score)
        high_scores.append(high_score)
        uncertainty = paired_game_bootstrap(high_score, low_score)
        uncertainty["quantity"] = "longer_budget_minus_300_joint_nll"
        stability = probability_stability(low, high, val)
        grid_frame = pd.DataFrame({"action": "dropback", "yardline_100": np.arange(1, 100)})
        fold_reports.append({"fold": fold, "fits": details, "uncertainty": uncertainty,
                             "validation_probability_stability": stability,
                             "field_grid_stability": probability_stability(low, high, grid_frame)})
    # Directly diagnose the named original component, with exactly its original
    # training dropbacks. This does not generate predictions on the examined2025test.
    original_path = root/ "experiments/explainable"/provenance["original_final_run"]
    portfolio = load_model(original_path/"model.joblib")
    original = portfolio.models["dropback"]
    train = frame.reset_index(drop=True)
    item = original.base.action_models_["dropback"]
    labels = item["labels"]
    counts = train.target.value_counts().reindex(labels, fill_value=0).to_numpy()
    if item["n"] != len(train) or not np.array_equal(counts, item["counts"]):
        raise ValueError("Original component training counts mismatch")
    original_diag = diagnostics(original, train)
    with Run(root, name=f"{BATCH}/original-deployed-training-only-probe", dataset=dataset,
             config={"batch": BATCH, "stage": "training_only_probe", "source_run": original_path.name,
                     "plan": plan, "no_validation_or_test_selection": True},
             splits=splits, features=["action", "yardline_100"]) as probe:
        continued, info = fit_budget(train, support, start=original, max_iter=900)
        stability = probability_stability(original, continued, pd.DataFrame({"action": "dropback", "yardline_100": np.arange(1,100)}))
        probe_info = {"original": original_diag, "continued": info, "field_grid_stability": stability,
                      "training_counts_exact_match": True, "new_2025_predictions": 0}
        write_json(probe.path/"diagnostics.json", probe_info)
        joblib.dump(continued, probe.path/"model.joblib")
        probe.artifact(probe.path/"diagnostics.json")
        probe.artifact(probe.path/"model.joblib")
        probe.log_metrics({"original_gradient_inf": original_diag["gradient_inf"],
                           "continued_gradient_inf": info["diagnostics"]["gradient_inf"],
                           "objective_difference": info["diagnostics"]["objective"]-original_diag["objective"]})
    run_ids.append(probe.path.name)
    low_all, high_all = pd.concat(low_scores, ignore_index=True), pd.concat(high_scores, ignore_index=True)
    uncertainty = paired_game_bootstrap(high_all, low_all)
    uncertainty["quantity"] = "longer_budget_minus_300_joint_nll"
    tail_comparison = {}
    for group in ["intrinsic_turnover", "offense_td", "safety", "sack", "explosive20", "tail40", "loss"]:
        low_tail = pd.concat([pd.read_parquet(root/ "experiments/explainable"/r["fits"]["cold300"]["run_id"]/"tail_scores.parquet") for r in fold_reports], ignore_index=True)
        high_tail = pd.concat([pd.read_parquet(root/ "experiments/explainable"/r["fits"]["continue900"]["run_id"]/"tail_scores.parquet") for r in fold_reports], ignore_index=True)
        a, b = high_tail[["game_id", "play_id", "action"]].copy(), low_tail[["game_id", "play_id", "action"]].copy()
        a["joint_nll"] = (high_tail[group+"_p"]-high_tail[group+"_y"])**2
        b["joint_nll"] = (low_tail[group+"_p"]-low_tail[group+"_y"])**2
        ci = paired_game_bootstrap(a, b)
        ci.update({"quantity": f"longer_minus_300_{group}_brier", "unit": "Brier score/play"})
        tail_comparison[group] = {"events": int(high_tail[group+"_y"].sum()),
                                  "observed_rate": float(high_tail[group+"_y"].mean()),
                                  "low_predicted": float(low_tail[group+"_p"].mean()),
                                  "high_predicted": float(high_tail[group+"_p"].mean()), "uncertainty": ci}
    summary = {"batch": BATCH, "plan": plan, "dataset_id": dataset["dataset_id"], "provenance": provenance,
               "folds": fold_reports, "pooled_uncertainty": uncertainty,
               "pooled_nll": {"cold300": float(low_all.joint_nll.mean()), "continue900": float(high_all.joint_nll.mean())},
               "pooled_scores": {stage: {key: float(part[key].mean()) for key in part.columns[3:]}
                                 for stage, part in [("cold300", low_all), ("continue900", high_all)]},
               "tail_comparison": tail_comparison, "original_component_probe": probe_info,
               "original_component_probe_run": probe.path.name, "runs": run_ids,
               "decision": "Preserve incumbent; numerical convergence is separate from predictive replacement",
               "remaining_priority": "Controller-valid transition completeness: live-play timing and nullifying-penalty hazard/enforcement with identifiable action labels"}
    write_json(root/"experiments/explainable/convergence_summary.json", summary)
    for run_id in run_ids:
        if verify(root, root/ "experiments/explainable"/run_id):
            raise ValueError("Batch hash failure")
    print(json.dumps({"fits": 7, "pooled": uncertainty, "original_gradient": original_diag["gradient_inf"],
                      "continued_gradient": info["diagnostics"]["gradient_inf"],
                      "original_grid_change": stability, "summary": str(root/"experiments/explainable/convergence_summary.json")}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    with threadpool_limits(limits=1):
        batch(parser.parse_args().root)


if __name__ == "__main__":
    main()
