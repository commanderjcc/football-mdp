"""A bounded, retrospective pre-2025 physical-context development batch."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import xlog1py, xlogy
from threadpoolctl import threadpool_limits

from football_transition.explainable.context_models import ContextModel, ContextPhysicalModel
from football_transition.explainable.data import ACTION_EVENTS, action_support
from football_transition.explainable.evaluation import evaluate, paired_game_bootstrap
from football_transition.explainable.models import DistributionModel, PhysicalModel
from football_transition.explainable.presnap import FEATURE_GROUPS, FEATURE_SCHEMA, prepare_presnap
from football_transition.explainable.tracking import Run, canonical, verify, write_json

FOLDS = [{"train": [2020, 2021], "validation": [2022]},
         {"train": [2020, 2021, 2022], "validation": [2023]},
         {"train": [2020, 2021, 2022, 2023], "validation": [2024]}]
BATCH = "presnap-v1"


def grid() -> list[dict[str, Any]]:
    return [
        {"name": "field-tree", "family": "tree", "groups": [], "config": {"max_depth": 5, "strength": 150}},
        {"name": "field-zones", "family": "zones", "groups": [], "config": {"zone_width": 5, "strength": 500}},
        *[{"name": "backoff-"+name, "family": "hierarchy", "groups": groups, "config": {"strength": 500}}
          for name, groups in [("formation", ["formation"]), ("personnel", ["personnel"]),
                               ("box", ["box"]), ("all", ["formation", "personnel", "box"]),
                               ("interactions", ["formation", "personnel", "box", "interactions"])]],
        {"name": "backoff-interactions-s2000", "family": "hierarchy",
         "groups": list(FEATURE_GROUPS), "config": {"strength": 2000}},
        *[{"name": "tree-"+name, "family": "context_tree", "groups": groups,
           "config": {"max_depth": 4, "strength": 1000}}
          for name, groups in [("formation", ["formation"]), ("personnel", ["personnel"]),
                               ("box", ["box"]), ("all", ["formation", "personnel", "box"]),
                               ("interactions", list(FEATURE_GROUPS))]],
    ]


def make_model(spec: dict) -> Any:
    if spec["family"] in {"tree", "zones"}:
        return PhysicalModel(DistributionModel(spec["family"], {"seed": 42, "min_samples_leaf": 100,
                                                               **spec["config"]}))
    return ContextPhysicalModel(ContextModel(spec["family"], spec["groups"], {"seed": 42, **spec["config"]}))


def tail_calibration(model: Any, frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Bernoulli proper scores/calibration for rare mechanisms and physical tails."""
    classes = list(map(str, model.classes_))
    events = np.array([label.split("|")[0] for label in classes])
    bins = np.array([int(label.split("|b")[1]) for label in classes])
    masks = {"intrinsic_turnover": np.isin(events, ["interception", "fumble_lost", "defense_td"]),
             "offense_td": events == "offense_td", "safety": events == "safety", "sack": events == "sack",
             "explosive20": bins >= 13, "tail40": bins >= 15, "loss": bins < 4}
    rows = []
    for start in range(0, len(frame), 1024):
        part = frame.iloc[start:start+1024]
        p = model.predict_proba(part)
        row = part[["game_id", "play_id", "action"]].copy()
        for name, mask in masks.items():
            row[name+"_p"] = p[:, mask].sum(axis=1)
            if name == "intrinsic_turnover":
                observed = part.event.isin(["interception", "fumble_lost", "defense_td"])
            elif name == "explosive20":
                observed = part.gain.ge(20)
            elif name == "tail40":
                observed = part.gain.ge(40)
            elif name == "loss":
                observed = part.gain.lt(0)
            else:
                observed = part.event.eq(name)
            row[name+"_y"] = observed.to_numpy().astype(int)
        rows.append(row)
    scores = pd.concat(rows, ignore_index=True)
    reports = {}
    edges = np.array([0, .001, .005, .01, .02, .05, .1, .2, .5, 1.0000001])
    for action in ["all", *sorted(frame.action.unique())]:
        sub = scores if action == "all" else scores.loc[scores.action.eq(action)]
        reports[str(action)] = {}
        for name in masks:
            p, y = sub[name+"_p"].to_numpy(), sub[name+"_y"].to_numpy()
            ids = np.searchsorted(edges, p, side="right")-1
            reliability = [{"interval": edges[i:i+2].tolist(), "n": int((ids==i).sum()),
                            "predicted": float(p[ids==i].mean()), "observed": float(y[ids==i].mean())}
                           for i in np.unique(ids)]
            # Bernoulli probabilities are strictly interior under smoothed models.
            if (((p <= 0) & (y == 1)) | ((p >= 1) & (y == 0))).any():
                raise ValueError("Tail support unexpectedly degenerate; do not silently clip")
            reports[str(action)][name] = {"n": len(sub), "events": int(y.sum()),
                                          "predicted_rate": float(p.mean()), "observed_rate": float(y.mean()),
                                          "brier": float(((p-y)**2).mean()),
                                          "nll": float(-(xlogy(y, p)+xlog1py(1-y, -p)).mean()),
                                          "reliability": reliability}
    return reports, scores


def _load_existing(root: Path, dataset: dict, folds: dict, spec: dict, fold_id: int) -> tuple | None:
    for path in sorted((root / "experiments/explainable").glob("*/run.json")):
        record = json.loads(path.read_text())
        if (record["status"] == "completed" and record["dataset"]["dataset_id"] == dataset["dataset_id"]
            and record["splits"] == folds and record["config"].get("batch") == BATCH
            and record["config"].get("candidate") == spec and record["config"].get("fold") == fold_id):
            errors = verify(root, path.parent)
            if errors:
                raise ValueError(f"Resume integrity failed: {errors}")
            return (record, pd.read_parquet(path.parent/"validation_scores.parquet"),
                    json.loads((path.parent/"validation_metrics.json").read_text()))
    return None


def run_batch(root: Path) -> dict:
    root = root.resolve()
    frame, dataset, coverage = prepare_presnap(root)
    splits = {"folds": FOLDS, "role": "retrospective pre-2025 rolling development, not untouched tests",
              "scope": "run/dropback complete-case same train and validation rows across all feature ablations",
              "selection": "pooled validation joint NLL; retain field-only unless paired95%CI<0 and at least2/3fold improvements",
              "2025": "already examined in first benchmark; excluded entirely from new scoring"}
    output = root / "experiments/explainable"
    output.mkdir(exist_ok=True)
    plan = {"batch": BATCH, "dataset_id": dataset["dataset_id"], "splits": splits,
            "schema": FEATURE_SCHEMA, "candidates": grid(), "seed": 42, "cpu_threads": 1,
            "max_fits": len(grid())*len(FOLDS), "bootstrap": "paired games,2000draws,seed42",
            "original_incumbent": "2024-selected portfolio retained; field-tree baseline is original tree-d5-s150 spec refit on same covered rows",
            "selection_caveat": "2024 has already informed model/schema development; folds measure development stability, not independent confirmation"}
    plan_path = output / "presnap_plan.json"
    if plan_path.exists() and canonical(json.loads(plan_path.read_text())) != canonical(plan):
        raise ValueError("Existing batch plan differs; use a new batch identity instead of changing a live plan")
    write_json(plan_path, plan)
    all_scores, all_tails, manifests, fold_metrics = {}, {}, [], {}
    support = {action: action_support(action) for action in ACTION_EVENTS}
    for spec in grid():
        name = spec["name"]
        all_scores[name], all_tails[name], fold_metrics[name] = [], [], []
        for fold_id, fold in enumerate(FOLDS):
            train = frame.loc[frame.season.isin(fold["train"])].reset_index(drop=True)
            val = frame.loc[frame.season.isin(fold["validation"])].reset_index(drop=True)
            if set(train.game_id)&set(val.game_id):
                raise ValueError("A game spans chronological partitions")
            resumed = _load_existing(root, dataset, splits, spec, fold_id)
            if resumed:
                manifest, scores, metrics = resumed
                tails = pd.read_parquet(root/ "experiments/explainable"/manifest["run_id"]/"tail_scores.parquet")
                print(json.dumps({"resumed": name, "fold": fold_id}), flush=True)
            else:
                started = time.monotonic()
                features = ["action", "yardline_100"]+[v for g in spec["groups"] for v in FEATURE_GROUPS[g]]
                with Run(root, name=f"{BATCH}/{name}/val{fold['validation'][0]}", dataset=dataset,
                         config={"batch": BATCH, "candidate": spec, "fold": fold_id, "seed": 42,
                                 "coverage": coverage, "feature_schema": FEATURE_SCHEMA},
                         splits=splits, features=features) as run:
                    write_json(run.path/"plan.json", plan)
                    run.artifact(run.path/"plan.json")
                    model = make_model(spec).fit(train, support)
                    metrics, scores = evaluate(model, val)
                    tails_report, tails = tail_calibration(model, val)
                    scores.to_parquet(run.path/"validation_scores.parquet", index=False)
                    tails.to_parquet(run.path/"tail_scores.parquet", index=False)
                    write_json(run.path/"validation_metrics.json", metrics)
                    write_json(run.path/"tail_calibration.json", tails_report)
                    joblib.dump(model, run.path/"model.joblib")
                    explanations = {}
                    if spec["groups"]:
                        for action in ["run", "dropback"]:
                            example = val.loc[val.action.eq(action)].iloc[:1]
                            explanations[action] = model.explain(example)
                        write_json(run.path/"explanations.json", explanations)
                        run.artifact(run.path/"explanations.json")
                    for filename in ["validation_scores.parquet", "tail_scores.parquet", "validation_metrics.json",
                                     "tail_calibration.json", "model.joblib"]:
                        run.artifact(run.path/filename)
                    run.log_metrics({"validation_nll": metrics["joint_nll"], "validation_event_nll": metrics["event_nll"],
                                     "seconds": time.monotonic()-started, "training_rows": len(train),
                                     "validation_rows": len(val)})
                manifest = run.manifest
                print(json.dumps({"candidate": name, "fold": fold_id, "nll": metrics["joint_nll"],
                                  "seconds": round(time.monotonic()-started, 2), "run_id": run.path.name}), flush=True)
            manifests.append(manifest)
            all_scores[name].append(scores)
            all_tails[name].append(tails)
            fold_metrics[name].append(metrics)
    combined = {n: pd.concat(parts, ignore_index=True) for n, parts in all_scores.items()}
    tails = {n: pd.concat(parts, ignore_index=True) for n, parts in all_tails.items()}
    baseline = "field-tree"
    results = []
    for spec in grid():
        name = spec["name"]
        scores = combined[name]
        uncertainty = paired_game_bootstrap(scores, combined[baseline])
        uncertainty["quantity"] = "candidate_minus_field_tree_joint_nll"
        action_uncertainty = {}
        for action in ["run", "dropback"]:
            action_uncertainty[action] = paired_game_bootstrap(scores.loc[scores.action.eq(action)],
                                                             combined[baseline].loc[combined[baseline].action.eq(action)])
            action_uncertainty[action]["quantity"] = "candidate_minus_field_tree_joint_nll"
        fold_differences = [m["joint_nll"]-b["joint_nll"]
                            for m, b in zip(fold_metrics[name], fold_metrics[baseline], strict=True)]
        tail_results = {}
        for group in ["intrinsic_turnover", "offense_td", "safety", "sack", "explosive20", "tail40", "loss"]:
            paired = scores[["game_id", "play_id", "action"]].copy()
            reference = paired.copy()
            p, y = tails[name][group+"_p"], tails[name][group+"_y"]
            pb, yb = tails[baseline][group+"_p"], tails[baseline][group+"_y"]
            paired["joint_nll"] = (p-y)**2
            reference["joint_nll"] = (pb-yb)**2
            ci = paired_game_bootstrap(paired, reference)
            ci.update({"quantity": f"candidate_minus_field_tree_{group}_brier", "unit": "Brier score/play"})
            tail_results[group] = {"observed_events": int(y.sum()), "predicted_rate": float(p.mean()),
                                   "observed_rate": float(y.mean()), "brier": float(((p-y)**2).mean()),
                                   "paired_brier_uncertainty": ci}
        qualify = (uncertainty["confidence_interval_95"][1] < 0 and sum(d<0 for d in fold_differences)>=2)
        results.append({"candidate": spec, "joint_nll": float(scores.joint_nll.mean()),
                        "event_nll": float(scores.event_nll.mean()), "event_brier": float(scores.event_brier.mean()),
                        "gain_rps": float(scores.gain_rps.mean()), "fold_nll_differences": fold_differences,
                        "eligible": qualify, "uncertainty": uncertainty, "per_action_uncertainty": action_uncertainty,
                        "per_action": {str(a): {key: float(g[key].mean()) for key in scores.columns[3:]}
                                       for a, g in scores.groupby("action")}, "tails": tail_results})
    results.sort(key=lambda r: r["joint_nll"])
    eligible = [r for r in results if r["eligible"]]
    winner = eligible[0]["candidate"]["name"] if eligible else baseline
    summary = {"batch": BATCH, "finished_at": datetime.now(UTC).isoformat(), "plan": plan, "coverage": coverage,
               "dataset_id": dataset["dataset_id"], "results": results, "development_winner": winner,
               "deployment": "Original portfolio retained; this batch is retrospective feature evidence, not a new final test",
               "validation_plays": len(combined[baseline]), "validation_games": int(combined[baseline].game_id.nunique()),
               "runs": [{"run_id": m["run_id"], "name": m["name"], "config": m["config"]["candidate"],
                         "fold": m["config"]["fold"], "source_sha256": m["code"]["snapshot_sha256"],
                         "model_sha256": m["artifacts"]["model.joblib"]["sha256"]} for m in manifests]}
    write_json(output/"presnap_summary.json", summary)
    for m in manifests:
        errors = verify(root, root/ "experiments/explainable"/m["run_id"])
        if errors:
            raise ValueError(f"Run integrity failed: {errors}")
    print(json.dumps({"development_winner": winner, "best": results[0]["candidate"]["name"],
                      "difference": results[0]["uncertainty"], "summary": str(output/"presnap_summary.json")}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run_batch(args.root)


if __name__ == "__main__":
    main()
