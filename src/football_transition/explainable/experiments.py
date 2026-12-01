"""Reproducible, validation-selected comparison of explainable NFL kernels.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run football-explainable-train.
The test season is only scored after selection.json has been written.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.data import (
    ACTION_EVENTS,
    CONTROLLER_ACTIONS,
    action_support,
    prepare_dataset,
)
from football_transition.explainable.evaluation import chronological_split, evaluate, paired_game_bootstrap
from football_transition.explainable.models import (
    ActionPortfolio,
    DistributionModel,
    FactorizedModel,
    PhysicalModel,
)
from football_transition.explainable.tracking import Run, digest, verify, write_json

SPLITS = {
    "train": list(range(2018, 2024)), "validation": [2024], "test": [2025],
    "unit": "whole games in chronological seasons; no random play split",
    "selection": "minimum validation joint NLL; test only after frozen selection",
    "primary_target": "joint mechanism and enforced gain bin; natural observed controllable-action frequencies",
    "excluded_from_primary": "unattributed_penalty: not a selectable action; retained in dataset/audit",
    "time": "not learned: next-snap gap mixes play duration and controller policy",
}


def candidate_grid() -> list[tuple[str, str, dict[str, Any]]]:
    result: list[tuple[str, str, dict[str, Any]]] = [("action-prior", "prior", {})]
    for width in [5, 10, 20]:
        for strength in [20, 100, 500]:
            result.append((f"zones-w{width}-s{strength}", "zones",
                           {"zone_width": width, "strength": strength}))
    for depth in [3, 5, 7]:
        for strength in [30, 150]:
            result.append((f"tree-d{depth}-s{strength}", "tree",
                           {"max_depth": depth, "strength": strength, "min_samples_leaf": 100}))
    for knots in [4, 7, 11]:
        for regularization in [0.1, 1, 10]:
            result.append((f"spline-k{knots}-C{regularization}", "spline",
                           {"n_knots": knots, "C": regularization, "prior_weight": 0.01,
                            "max_iter": 300, "tol": 1e-5}))
    for width in [5, 10]:
        result.append((f"factorized-zones-w{width}", "factorized_zones",
                       {"zone_width": width, "strength": 100}))
    for knots in [4, 7]:
        for regularization in [0.1, 1]:
            result.append((f"factorized-spline-k{knots}-C{regularization}", "factorized_spline",
                           {"n_knots": knots, "C": regularization, "prior_weight": 0.01,
                            "max_iter": 300, "tol": 1e-5}))
    return result


def _new_model(family: str, config: dict[str, Any]) -> PhysicalModel:
    settings = {"seed": 42, **config}
    if family.startswith("factorized_"):
        return PhysicalModel(FactorizedModel(family.removeprefix("factorized_"), settings))
    return PhysicalModel(DistributionModel(family, settings))


def _metrics(stage: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{stage}_{key}": value for key, value in metrics.items() if not isinstance(value, dict)}


def _save_evaluation(run: Run, stage: str, model: Any, frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    metrics, scores = evaluate(model, frame)
    write_json(run.path / f"{stage}_metrics.json", metrics)
    scores.to_parquet(run.path / f"{stage}_scores.parquet", index=False)
    run.log_metrics({**_metrics(stage, metrics), f"{stage}_nll": metrics["joint_nll"]})
    run.artifact(run.path / f"{stage}_metrics.json")
    run.artifact(run.path / f"{stage}_scores.parquet")
    return metrics, scores


def run_search(root: Path, *, quick: bool = False) -> dict[str, Any]:
    root = root.resolve()
    frame, dataset, audit = prepare_dataset(root)
    parts = chronological_split(frame)
    for name in ["validation", "test"]:
        parts[name] = parts[name].loc[parts[name].action.isin(CONTROLLER_ACTIONS)].reset_index(drop=True)
    support = {action: action_support(action) for action in ACTION_EVENTS}
    grid = candidate_grid()
    if quick:
        grid = grid[:2]
    plan = {"created_at": datetime.now(UTC).isoformat(), "dataset_id": dataset["dataset_id"],
            "splits": SPLITS, "features": ["action", "yardline_100"],
            "candidates": [{"name": n, "family": f, "config": c} for n, f, c in grid],
            "action_portfolio": "choose per-action lowest validation joint NLL after candidate fits",
            "test_access": "winner and action-prior once only; no test-driven parameter changes",
            "final_refit": "selected structure refit on 2018-2024 before 2025 test; no retuning",
            "quick_smoke_only": quick}
    write_json(root / "experiments/explainable" / "search_plan.json", plan)
    results = []
    models = {}
    for name, family, config in grid:
        started = time.monotonic()
        with Run(root, name=name, dataset=dataset, config={"family": family, **config,
                 "stage": "validation_search", "physical_constraints": True, "seed": 42},
                 splits=SPLITS, features=["action", "yardline_100"]) as run:
            write_json(run.path / "search_plan.json", plan)
            run.artifact(run.path / "search_plan.json")
            model = _new_model(family, config)
            model.fit(parts["train"], support=support)
            metrics, _ = _save_evaluation(run, "validation", model, parts["validation"])
            joblib.dump(model, run.path / "model.joblib")
            run.artifact(run.path / "model.joblib")
            run.log_metrics({"fit_and_validation_seconds": time.monotonic() - started})
        record = {"name": name, "run_id": run.path.name, "family": family, "config": config,
                  "validation_nll": metrics["joint_nll"], "per_action": metrics["per_action"],
                  "model_sha256": digest(run.path / "model.joblib")}
        results.append(record)
        models[name] = model
        print(json.dumps({"candidate": name, "validation_nll": metrics["joint_nll"],
                          "seconds": round(time.monotonic() - started, 1), "run_id": run.path.name}), flush=True)
    if quick:
        summary = {"smoke_only": True, "test_evaluated": False, "validation_candidates": results}
        write_json(root / "experiments/explainable" / "smoke_summary.json", summary)
        return summary
    # Select separately for each action using validation only. The holdout measures
    # the resulting selection optimism, including rare-action choices.
    action_choices = {action: min(results, key=lambda r: r["per_action"][action]["joint_nll"])["name"]
                      for action in sorted(parts["validation"].action.unique())}
    for action in support:
        action_choices.setdefault(action, "action-prior")
    portfolio = ActionPortfolio({action: models[name] for action, name in action_choices.items()})
    with Run(root, name="action-portfolio", dataset=dataset,
             config={"stage": "validation_search", "family": "action_portfolio", "choices": action_choices},
             splits=SPLITS, features=["action", "yardline_100"]) as run:
        portfolio_metrics, _ = _save_evaluation(run, "validation", portfolio, parts["validation"])
        joblib.dump(portfolio, run.path / "model.joblib")
        run.artifact(run.path / "model.joblib")
    portfolio_record = {"name": "action-portfolio", "run_id": run.path.name, "family": "action_portfolio",
                        "config": {"choices": action_choices},
                        "validation_nll": portfolio_metrics["joint_nll"],
                        "per_action": portfolio_metrics["per_action"],
                        "model_sha256": digest(run.path / "model.joblib")}
    results.append(portfolio_record)
    models["action-portfolio"] = portfolio
    winner = min(results, key=lambda r: r["validation_nll"])
    selection = {"locked_at": datetime.now(UTC).isoformat(), "dataset_id": dataset["dataset_id"],
                 "winner": winner, "candidates": results, "splits": SPLITS,
                 "train_rows": len(parts["train"]), "validation_rows": len(parts["validation"]),
                 "test_rows": len(parts["test"]), "search_plan": plan}
    # This lock precedes all test predictions and is copied into the evaluation artifact.
    write_json(root / "experiments/explainable" / "selection.json", selection)
    # Validation now becomes training data only AFTER all model choices freeze.
    # This also exposes the final kernel to the first dynamic-kickoff season.
    final_train = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    needed_names = ({action_choices[a] for a in support} if winner["name"] == "action-portfolio"
                    else {winner["name"]}) | {"action-prior"}
    refitted = {}
    by_name = {record["name"]: record for record in results}
    for name in sorted(needed_names):
        record = by_name[name]
        refitted[name] = _new_model(record["family"], record["config"])
        refitted[name].fit(final_train, support=support)
    selected = (ActionPortfolio({action: refitted[name] for action, name in action_choices.items()})
                if winner["name"] == "action-portfolio" else refitted[winner["name"]])
    print(json.dumps({"selection_locked": winner["name"], "run_id": winner["run_id"]}), flush=True)
    with Run(root, name="selected-holdout-evaluation", dataset=dataset,
             config={"stage": "frozen_holdout", "selection": selection,
                     "model_training_seasons": list(range(2018, 2025)),
                     "refit": "hyperparameters and per-action model choices frozen before refit"},
             splits=SPLITS, features=["action", "yardline_100"]) as final:
        write_json(final.path / "selection.json", selection)
        final.artifact(final.path / "selection.json")
        test_metrics, test_scores = _save_evaluation(final, "test", selected, parts["test"])
        prior_metrics, prior_scores = _save_evaluation(final, "test_prior", refitted["action-prior"], parts["test"])
        uncertainty = paired_game_bootstrap(test_scores, prior_scores)
        write_json(final.path / "uncertainty.json", uncertainty)
        final.artifact(final.path / "uncertainty.json")
        joblib.dump(selected, final.path / "model.joblib")
        final.artifact(final.path / "model.joblib")
        # Keep training donors next to the selected kernel, with raw source keys intact.
        final_train.to_parquet(final.path / "donors.parquet", index=False)
        final.artifact(final.path / "donors.parquet")
        examples = {f"{action}@{spot}": selected.explain(action, spot)
                    for action, spot in [("run", 70), ("dropback", 70), ("run", 5),
                                         ("field_goal", 35), ("punt", 60), ("kickoff", 65)]}
        write_json(final.path / "explanations.json", examples)
        final.artifact(final.path / "explanations.json")
        write_json(final.path / "data_audit.json", audit)
        final.artifact(final.path / "data_audit.json")
        final.log_metrics({"test_nll_difference_from_prior": uncertainty["point"]})
    summary = {"selection": selection, "holdout_run_id": final.path.name,
               "test": test_metrics, "test_prior": prior_metrics, "uncertainty": uncertainty}
    write_json(root / "experiments/explainable" / "summary.json", summary)
    # Verify every byte registered for this search, including the frozen holdout.
    for result in [*results, {"run_id": final.path.name}]:
        errors = verify(root, root / "experiments/explainable" / result["run_id"])
        if errors:
            raise RuntimeError(f"Artifact integrity failure: {errors}")
    print(json.dumps({"holdout": final.path.name, "test_nll": test_metrics["joint_nll"],
                      "prior_test_nll": prior_metrics["joint_nll"], "uncertainty": uncertainty}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--quick", action="store_true", help="Smoke test two candidates; not a full search")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run_search(args.root, quick=args.quick)


if __name__ == "__main__":
    main()
