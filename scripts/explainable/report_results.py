"""Regenerate the reviewable benchmark report from a completed frozen search."""
from __future__ import annotations

import argparse
import html
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.data import gain_bin
from football_transition.explainable.kernel import TransitionKernel
from football_transition.explainable.mdp import GameState, apply_outcome
from football_transition.explainable.tracking import Run, verify, write_json


def optimizer_diagnostics(model: Any, used_action: str | None = None, path: str = "model") -> list[dict]:
    if hasattr(model, "models"):
        return [row for action, submodel in model.models.items()
                for row in optimizer_diagnostics(submodel, action, f"{path}/{action}")]
    if hasattr(model, "base"):
        return optimizer_diagnostics(model.base, used_action, path)
    if hasattr(model, "event_model"):
        return (optimizer_diagnostics(model.event_model, used_action, path + "/mechanism")
                + optimizer_diagnostics(model.gain_model, used_action, path + "/conditional_gain"))
    result = []
    for action, item in model.action_models_.items():
        if used_action is not None and action != used_action and not action.startswith(used_action + "::"):
            continue
        if "logistic" in item:
            fitted = item["logistic"]
            iterations = int(fitted.n_iter_.max())
            result.append({"component": path, "action": action, "iterations": iterations,
                           "max_iter": fitted.max_iter, "hit_iteration_limit": iterations >= fitted.max_iter})
    return result


def verify_sampler(kernel: TransitionKernel) -> dict[str, Any]:
    rng = np.random.default_rng(1959)
    checks = {}
    for action, field, phase in [("run", 70, "scrimmage"), ("dropback", 70, "scrimmage"),
                                 ("run", 1, "scrimmage"), ("dropback", 99, "scrimmage"),
                                 ("punt", 60, "scrimmage"), ("field_goal", 35, "scrimmage"),
                                 ("extra_point", 15, "try"), ("two_point_run", 2, "try"),
                                 ("two_point_pass", 2, "try"), ("kickoff", 65, "kickoff"),
                                 ("kneel", 70, "scrimmage"), ("spike", 70, "scrimmage")]:
        distribution = kernel.distribution(action, field)
        np.testing.assert_allclose(distribution.probability.sum(), 1, atol=1e-10)
        state = GameState("A", "B", field, phase=phase, down=4, yards_to_go=1)
        external = 0
        for _ in range(30):
            sampled = kernel.sample(action, field, rng)
            assert sampled.target == sampled.outcome.event + "|" + gain_bin(sampled.outcome.gain)
            if sampled.requires_external_rules:
                external += 1
            else:
                result = apply_outcome(state, action, sampled.outcome, elapsed_seconds=0 if phase == "try" else 3)
                assert 0 < result.yardline_100 < 100
        checks[f"{action}@{field}"] = {"samples": 30, "explicit_external_adjudications": external}
    return {"seed": 1959, "samples": 360, "purpose": "sampling/rules integration, not distributional validation",
            "checks": checks}


def generate(root: Path) -> None:
    summary = json.loads((root / "experiments/explainable/summary.json").read_text())
    selection = summary["selection"]
    final_id = summary["holdout_run_id"]
    final_path = root / "experiments/explainable" / final_id
    final_manifest = json.loads((final_path / "run.json").read_text())
    dataset = final_manifest["dataset"]
    kernel = TransitionKernel.load(root, final_id)
    sampler_checks = verify_sampler(kernel)
    candidates = sorted(selection["candidates"], key=lambda r: r["validation_nll"])
    prior = next(r for r in candidates if r["name"] == "action-prior")
    test, baseline = summary["test"], summary["test_prior"]
    delta = summary["uncertainty"]["point"]
    improvement = math.expm1(-delta) * 100
    diagnostics = {}
    for record in candidates:
        model = load_model(root / "experiments/explainable" / record["run_id"] / "model.joblib")
        diagnostics[record["name"]] = optimizer_diagnostics(model)
    diagnostics["final_refit"] = optimizer_diagnostics(kernel.model)
    cap_count = sum(row["hit_iteration_limit"] for row in diagnostics["final_refit"])
    snapshot_records = [{"run_id": r["run_id"], "name": r["name"],
                         "source_sha256": json.loads((root / "experiments/explainable" / r["run_id"] / "run.json").read_text())
                         ["code"]["snapshot_sha256"], "model_sha256": r["model_sha256"]} for r in candidates]
    report_data = {"dataset_id": dataset["dataset_id"], "holdout_run_id": final_id,
                   "selection_locked_at": selection["locked_at"], "splits": selection["splits"],
                   "training_rows_search": selection["train_rows"],
                   "validation_controller_rows": selection["validation_rows"],
                   "test_controller_rows": selection["test_rows"],
                   "selected": selection["winner"], "candidates": candidates,
                   "test": test, "test_prior": baseline, "uncertainty": summary["uncertainty"],
                   "source_and_model_hashes": snapshot_records,
                   "final_source_sha256": final_manifest["code"]["snapshot_sha256"],
                   "final_model_sha256": final_manifest["artifacts"]["model.joblib"]["sha256"],
                   "optimizer_diagnostics": diagnostics, "sampling_contract_checks": sampler_checks}
    docs = root / "docs/explainable"
    write_json(docs / "benchmark.json", report_data)
    write_json(docs / "data_snapshot.json", dataset)
    choices = selection["winner"]["config"].get("choices", {})
    lines = ["# Explainable NFL outcome-kernel benchmark", "",
             (f"Selected **{selection['winner']['name']}** using 2024 validation joint negative log-likelihood "
             f"(NLL). After freezing those choices and refitting on 2018–2024, the 2025 holdout score is "
             f"**{test['joint_nll']:.5f} nats/play**, versus **{baseline['joint_nll']:.5f}** for the "
             f"identically refitted action-prior baseline. Lower is better. This is a "
             f"**{improvement:.1f}% increase in geometric-mean probability assigned to the observed joint outcome**, "
             "not an accuracy percentage."), "",
             (f"Selected-minus-baseline NLL is {delta:.5f}; the paired game-cluster bootstrap 95% interval is "
             f"[{summary['uncertainty']['confidence_interval_95'][0]:.5f}, "
             f"{summary['uncertainty']['confidence_interval_95'][1]:.5f}] nats/play "
             f"({test['games']} games, 2,000 resamples, seed 42). This measures uncertainty within this "
             "held-out season, not robustness to future rules or policy changes."), "",
             ("These results validate a **coarse mechanism × enforced-gain-bin outcome distribution**. "
             "They do not validate exact-yard completion, live-play duration, penalty administration, "
             "or causal transitions under arbitrary offensive and defensive calls."), "",
             "## Protocol and data", "",
             ("- Raw snapshots: 389,358 nflverse PBP rows across 2,227 games, 2018–2025; "
             "2023–2025 FTN participation audited separately."),
             ("- Prepared: 360,420 outcomes, including 19,975 unattributed-penalty diagnostics. "
             "674 candidate records with unresolved outcomes are quarantined; 28,264 administrative/unsupported records excluded."),
             "- Search training: 2018–2023 (269,613 rows, including diagnostics; 254,884 controllable actions).",
             (f"- Selection: 2024, {selection['validation_rows']:,} controllable actions in 285 games. "
             "31 preregistered configurations plus the validation-selected action portfolio."),
             "- Final structures/hyperparameters freeze before refitting on 2018–2024; no test-driven retuning.",
             (f"- Holdout: 2025, {test['n']:,} controllable actions in {test['games']} games. "
             "Only selected and baseline models evaluated; test results did not select a family."),
             ("- Primary scores use natural observed controllable-action frequencies. "
             "Unattributed penalties cannot be selected and do not enter primary scores."),
             ("- Predictors: action and physical field position only. No down, yards to go, game clock, "
             "score, timeouts, quarter, team identifiers, future possession, EPA, WP, air yards, or realized coverage."),
             ("- Every candidate uses the same physical support rules and positive smoothing for unseen legal labels. "
             "Evaluation never drops a low-probability held-out outcome."), "",
             (f"Dataset ID: `{dataset['dataset_id']}`. The versioned [snapshot manifest](data_snapshot.json) "
             "contains source URLs, retrieval metadata, attribution, terms references, and exact hashes. "
             "See [data construction and audit](data.md) for bins, action classification, coverage, and exclusions."), "",
             "## Selected mechanics", "",
             ("Each component is either a smoothed count table, a short field-position decision tree, or "
             "an additive spline curve on outcome log odds. The factorized variants first predict the "
             "mechanism, then the gain distribution conditional on that generated mechanism. All mechanisms "
             "are integrated at prediction time. Scoring endpoints and feasible gains are imposed explicitly, "
             "and the resulting distribution is normalized. Explanations expose the actual counts, backoff "
             "weights, thresholds or log-odds contributions, and physical normalization."), ""]
    if choices:
        lines += ["| Action | Validation-selected component |", "| --- | --- |"]
        lines += [f"| {action} | {name} |" for action, name in choices.items()
                  if action != "unattributed_penalty"]
        lines += ["", ("Per-action selection uses the same validation season as the search. It can overfit "
                  "rare actions; the independent holdout evaluates that selection optimism."), ""]
    lines += ["## Holdout scores", "", "| Score | Selected | Action prior |", "| --- | ---: | ---: |"]
    for key in ["joint_nll", "event_nll", "joint_brier", "event_brier", "gain_rps"]:
        lines.append(f"| {key} | {test[key]:.6f} | {baseline[key]:.6f} |")
    lines += ["", ("All scores are lower-is-better. `gain_rps` is the mean squared gain-bin CDF error "
              "across ordered bin thresholds; it is not a yard-valued CRPS. Mechanism reliability bins are "
              "included in [the machine-readable results](benchmark.json)."), "",
              "| Action | Test plays | Selected joint NLL | Prior joint NLL | Difference |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for action, row in test["per_action"].items():
        b = baseline["per_action"][action]["joint_nll"]
        lines.append(f"| {action} | {row['n']:,} | {row['joint_nll']:.5f} | {b:.5f} | {row['joint_nll']-b:+.5f} |")
    lines += ["", ("The 2024 dynamic kickoff and 2025 touchback-location changes break stationarity. "
              "Refitting includes 2024, but cannot learn the new 2025 rule from prior seasons. Kickoff "
              "performance is reported explicitly and needs rules-aware/current-regime modeling before deployment. "
              "Rare-action differences should not be interpreted as individually significant."), "",
              "## Validation leaderboard", "", "| Candidate | Joint NLL |", "| --- | ---: |"]
    lines += [f"| {r['name']} | {r['validation_nll']:.6f} |" for r in candidates]
    lines += ["", ("Every NLL in this table uses the same 2024 outcomes and training years. "
              "The action prior is also conditioned on legal geometry, so improvements measure learned "
              "field dependence beyond deterministic field constraints."), "",
              "## Optimization and verification", "",
              ("Spline fits have a recorded 300-iteration optimization budget. Some candidate components "
              "reach it; their actual fitted probabilities, rather than hypothetical converged optima, "
              "were scored. Per-component iteration diagnostics are retained in benchmark.json."), "",
              (f"Final selected, actively used spline components reaching the cap: **{cap_count}**. "
              "A zero count does not imply every discarded candidate converged."), "",
              ("Targeted tests cover probability normalization, unseen-label smoothing, predictor isolation, "
              "factorization, exact explanation calculations, field geometry, chronology corrections, "
              "scoring with penalties, intrinsic turnovers versus turnover on downs, source integrity, "
              "proper scores, clustered pairing, serialization and rule-adapter behavior. Every registered "
              "input, code snapshot and model artifact is hash-verified."), "",
              "## Use and remaining boundaries", "",
              (f"Final run: `{final_id}`. Model: `experiments/{final_id}/model.joblib`; "
              "the adjacent `donors.parquet`, `selection.json`, `test_metrics.json`, `test_prior_metrics.json`, "
              "`uncertainty.json`, `explanations.json`, `data_audit.json`, `source.zip`, and `run.json` "
              "are the retained local artifacts. Load through `TransitionKernel.load(root, run_id)`."), "",
              ("The train-only exact-yard sampler chooses an empirical donor within the sampled joint bin "
              "and prefers the nearest physical field position. It enforces exact scoring endpoints and "
              "reports a uniform feasible-integer fallback for smoothed labels with no donor. It never "
              "copies down-based first-down/possession decisions. Penalty metadata and source keys are "
              "retained, and outcomes needing adjudication are flagged."), "",
              ("Deployment gaps remain material: live-play timing is not identifiable from consecutive "
              "snap clocks; unattributed nullifying penalties mean selectable actions omit the full penalty "
              "hazard; full enforcement, rare kick rules and overtime need external administration. "
              "Actual defensive calls and detailed intended offensive designs are not identified by "
              "realized FTN coverage/target-route annotations. Team strength is averaged over. The model "
              "is conditional on historical action choices and defenses, not a causally identified "
              "response to arbitrary coaching policies. See [MDP integration details](mdp.md)."), "",
              ("The dataset and experiment artifacts are Git-ignored. Preserve `data/` and `experiments/` "
              "together; versioned summaries and hashes alone cannot recreate mutable upstream bytes. "
              "Reproduce with the README commands and the retained snapshots. Repeatedly tuning on 2025 "
              "would require a new external holdout."), ""]
    (docs / "model_report.md").write_text("\n".join(lines))
    # An inline chart of validation improvement, with a separate holdout comparison.
    best_family = {}
    for r in candidates:
        best_family.setdefault(r["family"], r)
    chart_rows = sorted(best_family.values(), key=lambda r: r["validation_nll"])
    max_delta = max(prior["validation_nll"] - r["validation_nll"] for r in chart_rows) * 1.1
    bars = ""
    for r in chart_rows:
        gain = prior["validation_nll"] - r["validation_nll"]
        width = max(0, gain / max_delta * 100)
        bars += (f'<div class="row"><div class="label">{html.escape(r["family"])}</div>'
                 f'<div class="track"><div class="bar" style="width:{width:.3f}%"></div></div>'
                 f'<div class="value">{gain:+.4f}</div></div>')
    rendered = f'''<!doctype html><html><head><meta charset="utf-8"><style>
:root {{ color-scheme:light dark; }}
body {{ margin:0; color:var(--foreground); font-family:var(--font-sans); font-size:14px; }}
h2 {{ font-size:18px; margin:0 0 8px; }} p {{ line-height:1.5; color:var(--muted-foreground); }}
.row {{ display:grid; grid-template-columns:135px minmax(40px,1fr) 64px; align-items:center; gap:10px; margin:13px 0; }}
.label {{ font-size:12px; overflow-wrap:anywhere; }} .value {{ text-align:right; font-variant-numeric:tabular-nums; }}
.track {{ height:20px; background:var(--secondary); border-radius:3px; }}
.bar {{ height:20px; background:var(--chart-1); border-radius:3px; }}
.box {{ background:var(--card); padding:16px; border-radius:var(--radius); margin-top:22px; }}
.results {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
.number {{ display:block; font-size:25px; color:var(--foreground); font-variant-numeric:tabular-nums; }}
small {{ color:var(--muted-foreground); }} @media(max-width:450px) {{ .row {{ grid-template-columns:106px 1fr 58px; gap:6px; }} }}
</style></head><body>
<h2>Validation improvement over the action prior</h2>
<p>Best configuration in each family. Longer bars mean lower joint negative log-likelihood (nats/play).
2024 selects the model; 2025 evaluates it after the frozen refit.</p>{bars}
<div class="box"><h2>Independent 2025 holdout · {test['n']:,} plays</h2>
<div class="results"><div><small>Selected model NLL</small><span class="number">{test['joint_nll']:.4f}</span></div>
<div><small>Action-prior NLL</small><span class="number">{baseline['joint_nll']:.4f}</span></div></div>
<p>{improvement:.1f}% more geometric-mean probability on observed outcomes.<br>
Paired difference: {delta:+.4f} nats/play; game-bootstrap 95% CI
[{summary['uncertainty']['confidence_interval_95'][0]:+.4f}, {summary['uncertainty']['confidence_interval_95'][1]:+.4f}].</p></div>
<p><small>Inputs: broad action and field position. No down, distance, score or clock. This evaluates mechanism × gain-bin outcomes;
live-play timing, complete penalty hazard, changing kickoff rules and detailed play-call effects remain deployment gaps.</small></p>
</body></html>'''
    (docs / "benchmark.html").write_text(rendered)
    with Run(root, name="benchmark-integrity-audit", dataset=dataset,
             config={"stage": "posthoc_artifact_audit", "holdout_run": final_id},
             splits=selection["splits"], features=["action", "yardline_100"]) as audit:
        for name in ["benchmark.json", "model_report.md", "benchmark.html", "data_snapshot.json"]:
            shutil.copyfile(docs / name, audit.path / name)
            audit.artifact(audit.path / name)
        log_path = Path("/tmp/football-search.log")
        if log_path.exists():
            shutil.copyfile(log_path, audit.path / "search.log")
            audit.artifact(audit.path / "search.log")
        for r in candidates + [{"run_id": final_id}]:
            errors = verify(root, root / "experiments/explainable" / r["run_id"])
            if errors:
                raise ValueError(f"Integrity check failed: {errors}")
        audit.log_metrics({"verified_model_runs": len(candidates) + 1,
                           "selected_active_components_at_iteration_cap": cap_count})
    print(json.dumps({"report": str(docs / "model_report.md"), "audit_run": audit.path.name,
                      "final_run": final_id, "final_active_iteration_cap_count": cap_count}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    generate(parser.parse_args().root.resolve())
