"""Three-fit matched estimator control; no further hyperparameter search or2025 score."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.context_experiments import FOLDS, tail_calibration
from football_transition.explainable.context_models import ContextModel, ContextPhysicalModel
from football_transition.explainable.data import ACTION_EVENTS, action_support
from football_transition.explainable.evaluation import evaluate, paired_game_bootstrap
from football_transition.explainable.tracking import Run, canonical, verify, write_json


def main() -> None:
    root = Path.cwd()
    frame = pd.read_parquet(root/"data/explainable/presnap/plays.parquet")
    dataset = json.loads((root/"data/explainable/presnap/manifest.json").read_text())
    original = json.loads((root/"experiments/explainable/presnap_summary.json").read_text())
    plan = {"batch": "presnap-v1-matched-control", "dataset_id": dataset["dataset_id"], "folds": FOLDS,
            "reason": "Separate feature value from changed leaf smoothing and honest game partition",
            "family": "context_tree", "groups": [], "config": {"max_depth": 4, "strength": 1000, "seed": 42},
            "max_fits": 3, "cpu_threads": 1, "2025_scored": False,
            "choices": "Single control, not a further search; compare each already-fitted candidate"}
    path = root/"experiments/explainable/presnap_control_plan.json"
    if path.exists() and canonical(json.loads(path.read_text())) != canonical(plan):
        raise ValueError("Control plan differs")
    write_json(path, plan)
    scores, tails, metrics, runs = [], [], [], []
    support = {a: action_support(a) for a in ACTION_EVENTS}
    for i, fold in enumerate(FOLDS):
        train = frame.loc[frame.season.isin(fold["train"])].reset_index(drop=True)
        val = frame.loc[frame.season.isin(fold["validation"])].reset_index(drop=True)
        existing = []
        for candidate in (root/ "experiments/explainable").glob("*/run.json"):
            manifest = json.loads(candidate.read_text())
            if manifest["status"] == "completed" and manifest["config"].get("matched_control") == plan and manifest["config"].get("fold") == i:
                if verify(root, candidate.parent):
                    raise ValueError("Corrupt control resume")
                existing.append((candidate.parent, manifest))
        if existing:
            run_path, manifest = existing[-1]
            m = json.loads((run_path/"validation_metrics.json").read_text())
            s = pd.read_parquet(run_path/"validation_scores.parquet")
            t = pd.read_parquet(run_path/"tail_scores.parquet")
        else:
            with Run(root, name=f"presnap-v1/matched-field-tree/val{fold['validation'][0]}", dataset=dataset,
                     config={"matched_control": plan, "fold": i}, splits=original["plan"]["splits"],
                     features=["action", "yardline_100"]) as run:
                model = ContextPhysicalModel(ContextModel("context_tree", [], plan["config"])).fit(train, support)
                m, s = evaluate(model, val)
                calibration, t = tail_calibration(model, val)
                write_json(run.path/"validation_metrics.json", m)
                write_json(run.path/"tail_calibration.json", calibration)
                write_json(run.path/"explanations.json", {a: model.explain(val.loc[val.action.eq(a)].iloc[:1])
                                                         for a in ["run", "dropback"]})
                s.to_parquet(run.path/"validation_scores.parquet", index=False)
                t.to_parquet(run.path/"tail_scores.parquet", index=False)
                joblib.dump(model, run.path/"model.joblib")
                for f in ["validation_metrics.json", "tail_calibration.json", "explanations.json", "validation_scores.parquet", "tail_scores.parquet", "model.joblib"]:
                    run.artifact(run.path/f)
                run.log_metrics({"validation_nll": m["joint_nll"]})
            run_path, manifest = run.path, run.manifest
        scores.append(s)
        tails.append(t)
        metrics.append(m)
        runs.append(manifest["run_id"])
    baseline, tailbase = pd.concat(scores, ignore_index=True), pd.concat(tails, ignore_index=True)
    results = []
    used_splits = {}
    for entry in original["results"]:
        name = entry["candidate"]["name"]
        fits = sorted([r for r in original["runs"] if r["config"]["name"] == name], key=lambda r: r["fold"])
        candidate = pd.concat([pd.read_parquet(root/ "experiments/explainable"/r["run_id"]/"validation_scores.parquet") for r in fits], ignore_index=True)
        candidate_tails = pd.concat([pd.read_parquet(root/ "experiments/explainable"/r["run_id"]/"tail_scores.parquet") for r in fits], ignore_index=True)
        uncertainty = paired_game_bootstrap(candidate, baseline)
        uncertainty["quantity"] = "candidate_minus_matched_field_only_joint_nll"
        by_action = {}
        for a in ["run", "dropback"]:
            by_action[a] = paired_game_bootstrap(candidate.loc[candidate.action.eq(a)], baseline.loc[baseline.action.eq(a)])
            by_action[a]["quantity"] = "candidate_minus_matched_field_only_joint_nll"
        tail_result = {}
        for group in ["intrinsic_turnover", "offense_td", "safety", "sack", "explosive20", "tail40", "loss"]:
            c, b = candidate[["game_id", "play_id", "action"]].copy(), baseline[["game_id", "play_id", "action"]].copy()
            c["joint_nll"] = (candidate_tails[group+"_p"]-candidate_tails[group+"_y"])**2
            b["joint_nll"] = (tailbase[group+"_p"]-tailbase[group+"_y"])**2
            u = paired_game_bootstrap(c, b)
            u.update({"quantity": f"candidate_minus_matched_field_only_{group}_brier", "unit": "Brier score/play"})
            tail_result[group] = u
        if entry["candidate"]["groups"] and entry["candidate"]["family"] == "context_tree":
            used_splits[name] = {}
            for r in fits:
                fitted = load_model(root/ "experiments/explainable"/r["run_id"]/"model.joblib").base
                used_splits[name][str(r["fold"])] = {
                    a: {fitted.tree_features[j]: float(v) for j, v in enumerate(item["tree"].feature_importances_) if v > 0}
                    for a, item in fitted.items.items()}
        fold_diff = [float(s.joint_nll.mean())-metrics[i]["joint_nll"] for i, s in enumerate(
            [pd.read_parquet(root/ "experiments/explainable"/r["run_id"]/"validation_scores.parquet") for r in fits])]
        results.append({"candidate": name, "groups": entry["candidate"]["groups"], "uncertainty": uncertainty,
                        "per_action_uncertainty": by_action, "tails": tail_result, "fold_differences": fold_diff})
    results.sort(key=lambda r: r["uncertainty"]["point"])
    summary = {"plan": plan, "control_runs": runs, "control_nll": float(baseline.joint_nll.mean()),
               "control_fold_metrics": metrics, "candidates_vs_matched_control": results,
               "actual_split_features": used_splits,
               "decision": "Retain original deployment portfolio; isolate small context contribution and inspect calibration before adoption"}
    write_json(root/"experiments/explainable/presnap_control_summary.json", summary)
    for run_id in runs:
        if verify(root, root/ "experiments/explainable"/run_id):
            raise ValueError("Control integrity failed")
    print(json.dumps({"control_nll": summary["control_nll"], "best": results[0]}))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
