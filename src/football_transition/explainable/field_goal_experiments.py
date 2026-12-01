"""Bounded field-goal roof/weather proxy comparisons; pre-2025 development only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.evaluation import paired_game_bootstrap
from football_transition.explainable.field_goal import SCHEMA, MonotoneFieldGoal, prepare_field_goals
from football_transition.explainable.tracking import Run, canonical, verify, write_json

FOLDS = [{"train": list(range(2018, 2022)), "validation": [2022]},
         {"train": list(range(2018, 2023)), "validation": [2023]},
         {"train": list(range(2018, 2024)), "validation": [2024]}]
BATCH = "field-goal-environment-v1"


def grid() -> list[dict[str, Any]]:
    return [{"cohort": cohort, "environment": environment, "penalty": penalty,
             "name": f"{cohort}-{environment}-L{penalty}"}
            for cohort, envs in [("roof", ["none", "roof"]),
                                 ("weather", ["none", "weather", "weather_interaction"])]
            for penalty in [1, 10] for environment in envs]


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    p, y = frame.probability.to_numpy(), frame.made.to_numpy()
    return {"n": len(frame), "games": int(frame.game_id.nunique()), "made": int(y.sum()), "misses": int((1-y).sum()),
            "nll": float(frame.joint_nll.mean()), "brier": float(frame.brier.mean()),
            "predicted_make_rate": float(p.mean()), "observed_make_rate": float(y.mean()),
            "expected_misses": float((1-p).sum())}


def evaluate(model: MonotoneFieldGoal, frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    p = model.predict_proba(frame)
    logits = model.design(frame)@model.coef_
    result = frame[["game_id", "play_id", "yardline_100", "made", "roof_indoor", "wind_mph", "temperature_f"]].copy()
    result["action"] = "field_goal"
    result["probability"] = p
    result["joint_nll"] = np.logaddexp(0, logits)-frame.made.to_numpy()*logits
    result["brier"] = (p-frame.made.to_numpy())**2
    metrics = _summary(result)
    edges = np.array([0, .25, .5, .65, .75, .85, .9, .95, .98, 1.0000001])
    bin_ids = np.searchsorted(edges, p, side="right")-1
    metrics["reliability"] = [{"probability_interval": edges[i:i+2].tolist(),
                               **_summary(result.loc[bin_ids==i])} for i in np.unique(bin_ids)]
    groups = {"distance0_15": frame.yardline_100.lt(15), "distance15_30": frame.yardline_100.between(15, 29.999),
              "distance30_45": frame.yardline_100.between(30, 44.999), "distance45plus": frame.yardline_100.ge(45),
              "distance35plus": frame.yardline_100.ge(35), "indoor": frame.roof_indoor.eq(1),
              "outdoor_open": frame.roof_indoor.eq(0), "wind10plus": frame.wind_mph.ge(10),
              "wind15plus": frame.wind_mph.ge(15), "cold_under40F": frame.temperature_f.lt(40)}
    metrics["physical_subgroups"] = {name: _summary(result.loc[mask]) for name, mask in groups.items() if mask.any()}
    outside = {f: int((~frame[f].between(*bounds)).sum()) for f, bounds in model.train_support_.items()}
    metrics["outside_training_support"] = outside
    return metrics, result.reset_index(drop=True)


def compare(candidate: pd.DataFrame, baseline: pd.DataFrame, column: str, quantity: str, unit: str) -> dict:
    c = candidate[["game_id", "play_id", "action"]].copy()
    b = baseline[["game_id", "play_id", "action"]].copy()
    c["joint_nll"], b["joint_nll"] = candidate[column], baseline[column]
    report = paired_game_bootstrap(c, b)
    report.update({"quantity": quantity, "unit": unit})
    return report


def run_batch(root: Path) -> dict:
    root = root.resolve()
    frame, dataset, coverage = prepare_field_goals(root)
    splits = {"folds": FOLDS, "role": "retrospective chronological development, not fresh holdouts",
              "2025": "not opened or scored", "cohort_control": "identical sourced train and validation plays per cohort",
              "target_scope": "binary make/miss conditional on clean unblocked ordinary FG; no joint transition replacement"}
    plan = {"batch": BATCH, "dataset_id": dataset["dataset_id"], "candidates": grid(), "splits": splits,
            "schema": SCHEMA, "seed": 42, "cpu_threads": 1, "max_fits": len(grid())*len(FOLDS),
            "optimizer": "bounded L-BFGS-B,500iterations,positive distance ramps with nonpositive slopes",
            "controls": "same distance spline capacity, L2 penalty, optimizer and exact rows for each environment comparison",
            "weather_interpretation": "game-level PFR source proxies without kick-time availability timestamps; never fabricated measurements",
            "decision": "preserve incumbent; exploratory feature evidence only, nominal multiple-comparison-unadjusted intervals"}
    plan_path = root/"experiments/explainable/field_goal_plan.json"
    if plan_path.exists() and canonical(json.loads(plan_path.read_text())) != canonical(plan):
        raise ValueError("Existing declared plan differs")
    write_json(plan_path, plan)
    scores, metrics, manifests = {}, {}, []
    for spec in grid():
        name = spec["name"]
        scores[name], metrics[name] = [], []
        cohort = frame.loc[frame[spec["cohort"]+"_cohort"]]
        for fold_id, fold in enumerate(FOLDS):
            train = cohort.loc[cohort.season.isin(fold["train"])].reset_index(drop=True)
            val = cohort.loc[cohort.season.isin(fold["validation"])].reset_index(drop=True)
            if set(train.game_id)&set(val.game_id):
                raise ValueError("Chronological game overlap")
            existing = []
            for path in (root/ "experiments/explainable").glob("*/run.json"):
                r = json.loads(path.read_text())
                if (r["status"] == "completed" and r["dataset"]["dataset_id"] == dataset["dataset_id"]
                    and r["config"].get("batch") == BATCH and r["config"].get("spec") == spec
                    and r["config"].get("fold") == fold_id and r["splits"] == splits):
                    existing.append((path.parent, r))
            if existing:
                path, manifest = existing[-1]
                if verify(root, path):
                    raise ValueError("Resume hashes changed")
                m = json.loads((path/"validation_metrics.json").read_text())
                s = pd.read_parquet(path/"validation_scores.parquet")
            else:
                started = time.monotonic()
                model = MonotoneFieldGoal(spec["environment"], spec["penalty"])
                with Run(root, name=f"{BATCH}/{name}/val{fold['validation'][0]}", dataset=dataset,
                         config={"batch": BATCH, "spec": spec, "fold": fold_id, "seed": 42,
                                 "feature_schema": SCHEMA, "coverage": coverage},
                         splits=splits, features=model.features_) as run:
                    model.fit(train)
                    m, s = evaluate(model, val)
                    s.to_parquet(run.path/"validation_scores.parquet", index=False)
                    write_json(run.path/"validation_metrics.json", m)
                    write_json(run.path/"plan.json", plan)
                    write_json(run.path/"explanation.json", model.explain(val.iloc[:1]))
                    joblib.dump(model, run.path/"model.joblib")
                    for filename in ["validation_scores.parquet", "validation_metrics.json", "plan.json", "explanation.json", "model.joblib"]:
                        run.artifact(run.path/filename)
                    run.log_metrics({"validation_nll": m["nll"], "validation_brier": m["brier"],
                                     "training_rows": len(train), "validation_rows": len(val),
                                     "iterations": int(model.result_.nit), "converged": bool(model.result_.success),
                                     "seconds": time.monotonic()-started})
                manifest = run.manifest
                print(json.dumps({"candidate": name, "fold": fold_id, "nll": m["nll"], "brier": m["brier"],
                                  "n": m["n"], "run_id": run.path.name}), flush=True)
            manifests.append(manifest)
            scores[name].append(s)
            metrics[name].append(m)
    combined = {name: pd.concat(s, ignore_index=True) for name, s in scores.items()}
    results = []
    for spec in grid():
        name = spec["name"]
        baseline_name = f"{spec['cohort']}-none-L{spec['penalty']}"
        c, b = combined[name], combined[baseline_name]
        uncertainty = compare(c, b, "joint_nll", "environment_minus_matched_distance_only_nll", "nats/attempt")
        brier = compare(c, b, "brier", "environment_minus_matched_distance_only_brier", "Brier score/attempt")
        subs = {}
        for group, mask in {"distance35plus": c.yardline_100.ge(35), "distance45plus": c.yardline_100.ge(45),
                            "wind15plus": c.wind_mph.ge(15), "cold_under40F": c.temperature_f.lt(40)}.items():
            if not mask.any():
                continue
            cs, bs = c.loc[mask].reset_index(drop=True), b.loc[mask].reset_index(drop=True)
            calibration_candidate = cs.copy()
            calibration_candidate["gap"] = cs.made-cs.probability
            zero = cs.copy()
            zero["gap"] = 0
            subs[group] = {"metrics": _summary(cs),
                           "nll_uncertainty": compare(cs, bs, "joint_nll", "environment_minus_matched_nll", "nats/attempt"),
                           "miss_calibration_gap": compare(calibration_candidate, zero, "gap",
                                                           "predicted_minus_observed_miss_rate", "probability")}
        results.append({"spec": spec, "pooled": _summary(c), "fold_metrics": metrics[name],
                        "fold_nll_differences": [a["nll"]-z["nll"] for a, z in zip(metrics[name], metrics[baseline_name], strict=True)],
                        "matched_nll_uncertainty": uncertainty, "matched_brier_uncertainty": brier, "subgroups": subs})
    summary = {"batch": BATCH, "dataset_id": dataset["dataset_id"], "plan": plan, "coverage": coverage,
               "results": results, "decision": "Retain original portfolio; no binary model replaces the joint kernel",
               "runs": [{"run_id": m["run_id"], "name": m["name"], "spec": m["config"]["spec"],
                         "fold": m["config"]["fold"], "source_sha256": m["code"]["snapshot_sha256"],
                         "model_sha256": m["artifacts"]["model.joblib"]["sha256"]} for m in manifests]}
    write_json(root/"experiments/explainable/field_goal_summary.json", summary)
    for m in manifests:
        if verify(root, root/ "experiments/explainable"/m["run_id"]):
            raise ValueError("Experiment artifacts changed")
    print(json.dumps({"completed_fits": len(manifests), "decision": summary["decision"],
                      "summary": str(root/"experiments/explainable/field_goal_summary.json")}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    with threadpool_limits(limits=1):
        run_batch(parser.parse_args().root)


if __name__ == "__main__":
    main()
