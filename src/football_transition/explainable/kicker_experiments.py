"""Three fixed kicker specifications on matched pre-calendar-2025 rolling forecasts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.field_goal import MonotoneFieldGoal
from football_transition.explainable.field_goal_experiments import _summary, compare
from football_transition.explainable.kicker_ability import SCHEMA, HistoricalKickerModel, prepare_kicker_data
from football_transition.explainable.tracking import Run, canonical, verify, write_json

FOLDS = [{"train": list(range(2018, 2022)), "validation": [2022]},
         {"train": list(range(2018, 2023)), "validation": [2023]},
         {"train": list(range(2018, 2024)), "validation": [2024]}]
SPECS = [{"name": "distance-only", "prior_precision": None}, {"name": "kicker-prior4", "prior_precision": 4},
         {"name": "kicker-prior16", "prior_precision": 16}]
BATCH = "historical-kicker-ability-v1"


def score_forecasts(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    result = frame.copy()
    result["action"] = "field_goal"
    result["joint_nll"] = np.logaddexp(0, result.logit)-result.made*result.logit
    result["brier"] = (result.probability-result.made)**2
    metrics = _summary(result)
    bins = np.array([0, .25, .5, .65, .75, .85, .9, .95, .98, 1.0000001])
    ids = np.searchsorted(bins, result.probability, side="right")-1
    metrics["reliability"] = [{"interval": bins[i:i+2].tolist(), **_summary(result.loc[ids==i])} for i in np.unique(ids)]
    metrics["subgroups"] = {}
    for name, mask in subgroup_masks(result).items():
        if mask.any():
            sub = result.loc[mask]
            metrics["subgroups"][name] = {**_summary(sub), "unique_kickers": int(sub.kicker_player_id.nunique()),
                                         "min_prior_attempts": int(sub.prior_kicker_attempts.min()),
                                         "max_prior_attempts": int(sub.prior_kicker_attempts.max())}
    if not (result.population_history_end < result.game_date).all():
        raise ValueError("Distance curve has same/future game-date outcomes")
    for field in ["kicker_history_max_date", "snapshot_history_max_date"]:
        if not (result.loc[result[field].notna(), field] < result.loc[result[field].notna(), "game_date"]).all():
            raise ValueError("Player history has same/future date outcomes")
    metrics["cutoff_violations"] = 0
    return metrics, result


def subgroup_masks(frame: pd.DataFrame) -> dict:
    n = frame.prior_kicker_attempts
    return {"known_kicker_prior1plus": n.ge(1), "new_unseen_or_missing": n.eq(0),
            "sparse_kicker_prior1to9": n.between(1,9), "established_kicker_prior30plus": n.ge(30),
            "distance35plus": frame.yardline_100.ge(35), "distance45plus": frame.yardline_100.ge(45),
            "sparse_current_distance_bin_under5": frame.prior_kicker_distance_bin_attempts.lt(5)}


def batch(root: Path) -> dict:
    root = root.resolve()
    frame, dataset, coverage = prepare_kicker_data(root)
    splits = {"folds": FOLDS, "calendar_cutoff_exclusive": "2025-01-01", "role": "retrospective chronological development",
              "update_policy": "fold-population fixed; kicker posterior uses only strict prior game dates and updates after forecasting complete date",
              "cohort": "identical clean-unblocked ordinary attempts per fold/spec, including unknown actors with population fallback",
              "2025": "no calendar2025 or season2025 forecasts; original examined artifacts unchanged"}
    plan = {"batch": BATCH, "dataset_id": dataset["dataset_id"], "schema": SCHEMA, "specs": SPECS, "splits": splits,
            "distance_model": "MonotoneFieldGoal(environment=none,penalty=1), four fixed distance ramps, no kicker feature in population fit",
            "prior": "Fixed Normal(0,1/precision) kicker offset, precisions4/16; no learned offset coefficient or retrospective player-rating covariate",
            "max_population_fits": 3, "max_model_specs_per_fold": 3, "cpu_threads": 1, "seed": 42, "wall_budget_seconds": 600,
            "selection": "exploratory development only; retain distance unless pooled pairedNLL95%upper<0 and at least2/3fold NLL gains; original joint portfolio never replaced here",
            "actor_availability": "benchmark assumes recorded actor is supplied as intended before attempt; if not supplied or unseen,exact population fallback",
            "interpretation": "Conditional empirical actor proxy; shared units/stadium/weather and selection can confound intrinsic kicker ability"}
    plan_path = root/"experiments/explainable/kicker_plan.json"
    if plan_path.exists() and canonical(json.loads(plan_path.read_text())) != canonical(plan):
        raise ValueError("Existing actor-schema batch plan differs")
    write_json(plan_path, plan)
    results, manifests = {s["name"]: [] for s in SPECS}, []
    for fold_id, fold in enumerate(FOLDS):
        train = frame.loc[frame.season.isin(fold["train"])].reset_index(drop=True)
        val = frame.loc[frame.season.isin(fold["validation"])].reset_index(drop=True)
        if train.game_date.max() >= val.game_date.min() or set(train.game_id)&set(val.game_id):
            raise ValueError("Training and evaluation games overlap")
        population = None
        for spec in SPECS:
            existing = []
            for path in (root/ "experiments/explainable").glob("*/run.json"):
                m = json.loads(path.read_text())
                if (m["status"] == "completed" and m["dataset"]["dataset_id"] == dataset["dataset_id"]
                    and m["config"].get("batch") == BATCH and m["config"].get("spec") == spec
                    and m["config"].get("fold") == fold_id and m["splits"] == splits):
                    existing.append((path.parent, m))
            if existing:
                path, manifest = existing[-1]
                if verify(root, path):
                    raise ValueError("Resumed historical model changed")
                model = load_model(path/"model.joblib")
                if population is None:
                    population = model.population
                metrics = json.loads((path/"validation_metrics.json").read_text())
                scores = pd.read_parquet(path/"validation_scores.parquet")
            else:
                started = time.monotonic()
                features = ["yardline_100"]+(["caller_supplied_intended_kicker_id"] if spec["prior_precision"] else [])
                with Run(root, name=f"{BATCH}/{spec['name']}/val{fold['validation'][0]}", dataset=dataset,
                         config={"batch": BATCH, "spec": spec, "fold": fold_id, "plan": plan, "seed": 42,
                                 "training_date_max": str(train.game_date.max()), "validation_date_min": str(val.game_date.min())},
                         splits=splits, features=features) as run:
                    if population is None:
                        population = MonotoneFieldGoal("none", 1).fit(train)
                    model = HistoricalKickerModel(population, train, spec["prior_precision"])
                    predicted, examples = model.forecast_games(val)
                    metrics, scores = score_forecasts(predicted)
                    # Saved model contains training history only; date snapshots/forecasts
                    # are replayable from exact data. No end-of-validation ratings deployed.
                    joblib.dump(model, run.path/"model.joblib")
                    scores.to_parquet(run.path/"validation_scores.parquet", index=False)
                    write_json(run.path/"validation_metrics.json", metrics)
                    write_json(run.path/"explanations.json", examples)
                    write_json(run.path/"plan.json", plan)
                    write_json(run.path/"population_curve.json", {"coef": population.coef_.tolist(),
                               "knots": population.knots.tolist(), "iterations": int(population.result_.nit),
                               "converged": bool(population.result_.success), "train_support": population.train_support_})
                    for name in ["model.joblib", "validation_scores.parquet", "validation_metrics.json", "explanations.json", "plan.json", "population_curve.json"]:
                        run.artifact(run.path/name)
                    run.log_metrics({"validation_nll": metrics["nll"], "validation_brier": metrics["brier"],
                                     "training_rows": len(train), "validation_rows": len(val), "cutoff_violations": 0,
                                     "seconds": time.monotonic()-started})
                path, manifest = run.path, run.manifest
            results[spec["name"]].append({"metrics": metrics, "scores": scores, "run_id": path.name})
            manifests.append({"run_id": path.name, "spec": spec, "fold": fold_id,
                              "source_sha256": manifest["code"]["snapshot_sha256"],
                              "model_sha256": manifest["artifacts"]["model.joblib"]["sha256"]})
            print(json.dumps({"spec": spec["name"], "fold": fold_id, "nll": metrics["nll"], "brier": metrics["brier"],
                              "new": metrics["subgroups"]["new_unseen_or_missing"]["n"], "run_id": path.name}), flush=True)
    combined = {name: pd.concat([r["scores"] for r in parts], ignore_index=True) for name, parts in results.items()}
    baseline = combined["distance-only"]
    summaries = []
    for spec in SPECS:
        name = spec["name"]
        score = combined[name]
        nll = compare(score, baseline, "joint_nll", "historical_kicker_minus_matched_distance_nll", "nats/attempt")
        brier = compare(score, baseline, "brier", "historical_kicker_minus_matched_distance_brier", "Brier score/attempt")
        subsets = {}
        for group, mask in subgroup_masks(score).items():
            if mask.any():
                s, b = score.loc[mask].reset_index(drop=True), baseline.loc[mask].reset_index(drop=True)
                subsets[group] = {"metrics": _summary(s),
                                  "nll_uncertainty": compare(s, b, "joint_nll", "kicker_minus_distance_subgroup_nll", "nats/attempt"),
                                  "brier_uncertainty": compare(s, b, "brier", "kicker_minus_distance_subgroup_brier", "Brier score/attempt")}
        fold_changes = [a["metrics"]["nll"]-b["metrics"]["nll"] for a,b in zip(results[name],results["distance-only"],strict=True)]
        summary = {"spec": spec, "pooled": _summary(score), "nll_uncertainty": nll, "brier_uncertainty": brier,
                   "fold_nll_differences": fold_changes, "fold_metrics": [r["metrics"] for r in results[name]],
                   "subgroups": subsets, "qualifies_development": nll["confidence_interval_95"][1] < 0 and sum(v<0 for v in fold_changes)>=2}
        summaries.append(summary)
    qualifying = [r for r in summaries if r["spec"]["prior_precision"] and r["qualifies_development"]]
    winner = min(qualifying, key=lambda r:r["pooled"]["nll"])["spec"]["name"] if qualifying else "distance-only"
    result = {"batch": BATCH, "plan": plan, "dataset_id": dataset["dataset_id"], "coverage": coverage,
              "results": summaries, "runs": manifests, "research_choice": winner,
              "decision": "Actor-conditional research evidence only; retain saved joint portfolio and2025artifacts",
              "actor_feed_missing": "If intended kicker not supplied before attempt, use distance-only population curve",
              "cohort_count": len(baseline), "games": int(baseline.game_id.nunique())}
    write_json(root/"experiments/explainable/kicker_summary.json", result)
    for row in manifests:
        if verify(root, root/ "experiments/explainable"/row["run_id"]):
            raise ValueError("Historical actor fit artifact changed")
    print(json.dumps({"research_choice": winner, "validation_n": len(baseline), "games": result["games"],
                      "summary": str(root/"experiments/explainable/kicker_summary.json")}), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    with threadpool_limits(limits=1):
        batch(parser.parse_args().root)


if __name__ == "__main__":
    main()
