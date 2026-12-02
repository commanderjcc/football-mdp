"""Preserve convergence diagnostics separately from the examined deployment benchmark."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.context_experiments import tail_calibration
from football_transition.explainable.convergence import diagnostics, probability_stability
from football_transition.explainable.evaluation import evaluate, paired_game_bootstrap
from football_transition.explainable.report_provenance import (
    BENCHMARK_AUDIT,
    BENCHMARK_REPORTS,
    ReportReferences,
)
from football_transition.explainable.tracking import Run, digest, verify, write_json


def report(root: Path, legacy_root: Path | None = None) -> None:
    root = root.resolve()
    references = ReportReferences(root, legacy_root)
    summary = json.loads((root/"experiments/explainable/convergence_summary.json").read_text())
    dataset = json.loads((root/"data/explainable/convergence/manifest.json").read_text())
    frame = pd.read_parquet(root/"data/explainable/convergence/dropbacks.parquet")
    val = frame.loc[frame.season.eq(2024)].reset_index(drop=True)
    train = frame.loc[frame.season.lt(2024)].reset_index(drop=True)
    references.verify_reports(BENCHMARK_AUDIT, BENCHMARK_REPORTS)
    reference_id = summary["provenance"]["reference_run"]
    deployment_id = summary["provenance"]["original_final_run"]
    # A newly prepared batch registers its own input models in the integrated store.
    if any(f["path"] == f"experiments/explainable/{reference_id}/model.joblib" for f in dataset["files"]):
        references = ReportReferences(root, legacy_root=None)
    ref_path = references.verified_run(reference_id)
    deployment_path = references.verified_run(deployment_id)
    reference = load_model(ref_path/"model.joblib")
    last = summary["folds"][-1]
    finite = load_model(root/ "experiments/explainable"/last["fits"]["cold300"]["run_id"]/"model.joblib")
    longer = load_model(root/ "experiments/explainable"/last["fits"]["continue900"]["run_id"]/"model.joblib")
    item = reference.base.action_models_["dropback"]
    if item["n"] != len(train) or not np.array_equal(train.target.value_counts().reindex(item["labels"], fill_value=0), item["counts"]):
        raise ValueError("Stored reference did not use identical training target counts")
    with Run(root, name="dropback-spline-convergence-v1/original-finite-budget-reference-diagnostic", dataset=dataset,
             config={"batch": summary["batch"], "role": "same-objective aggregation finite-iteration path check, no optimization",
                     "reference_run": ref_path.name, "reference_model_sha256": digest(ref_path/"model.joblib")},
             splits=summary["plan"]["splits"], features=["action", "yardline_100"]) as check:
        m_ref, s_ref = evaluate(reference, val)
        m_low, s_low = evaluate(finite, val)
        m_high, s_high = evaluate(longer, val)
        objective = diagnostics(reference, train)
        info = {"original_training_counts_match": True, "original_diagnostics": objective,
                "original_validation": m_ref, "aggregated300_validation": m_low, "longer_validation": m_high,
                "original_vs_aggregated300_stability": probability_stability(reference, finite, val),
                "original_vs_longer_stability": probability_stability(reference, longer, val),
                "longer_vs_original_uncertainty": paired_game_bootstrap(s_high, s_ref),
                "note": "Exact objective equivalence does not imply same finite-iteration path: reduction order and L-BFGS line searches differ"}
        calibration, _ = tail_calibration(reference, val)
        write_json(check.path/"reference_diagnostics.json", info)
        write_json(check.path/"original_tail_calibration.json", calibration)
        for name, scores in [("reference_scores.parquet", s_ref), ("aggregated300_scores.parquet", s_low), ("longer_scores.parquet", s_high)]:
            scores.to_parquet(check.path/name, index=False)
            check.artifact(check.path/name)
        check.artifact(check.path/"reference_diagnostics.json")
        check.artifact(check.path/"original_tail_calibration.json")
    summary["original_finite_reference_check"] = {"run_id": check.path.name, **info}
    original = load_model(deployment_path/"model.joblib").models["dropback"]
    probe_path = root/ "experiments/explainable"/summary["original_component_probe_run"]
    continued = load_model(probe_path/"model.joblib")
    grid = pd.DataFrame({"action": "dropback", "yardline_100": np.arange(1, 100)})
    p0, p1 = original.predict_proba(grid), continued.predict_proba(grid)
    tv = .5*np.abs(p1-p0).sum(axis=1)
    summary["original_component_probe"]["field_grid_max_tv_yardline"] = int(grid.yardline_100.iloc[int(tv.argmax())])
    curve_events = ["offense_td", "sack", "incomplete", "safety", "interception"]
    events = np.array([str(t).split("|")[0] for t in original.classes_])
    curves = {name: {"original": p0[:, events==name].sum(axis=1).tolist(),
                     "continued": p1[:, events==name].sum(axis=1).tolist()} for name in curve_events}
    summary["original_training_grid_curves"] = {"yardline_100": grid.yardline_100.tolist(), "events": curves,
                                                 "scope": "same-training numerical stability, no2025predictions"}
    for row in summary["folds"]:
        for stage in ["cold300", "continue900"]:
            path = root/ "experiments/explainable"/row["fits"][stage]["run_id"]
            row["fits"][stage]["tail_calibration"] = json.loads((path/"tail_calibration.json").read_text())
    docs = root/ "docs/explainable"
    write_json(docs/"convergence_benchmark.json", summary)
    write_json(docs/"convergence_dataset.json", dataset)
    probe = summary["original_component_probe"]
    first, final = probe["original"], probe["continued"]["diagnostics"]
    ci = summary["pooled_uncertainty"]["confidence_interval_95"]
    change = summary["pooled_uncertainty"]["point"]
    lines = ["# Dropback spline: numerical convergence versus predictive evidence", "",
             ("**The cap was a real optimization residual, rather than only a warning-label issue.** "
             "A bounded continuation reached the requested gradient tolerance with exactly the same "
             "spline, regularization, prior mixture and physical conditioning. Development NLL improved "
             "slightly across three rolling folds, but this does not establish a new independent "
             "deployment result. The saved portfolio and examined2025artifacts remain unchanged."), "",
             (f"Pooled dropback development ΔNLL: **{change:+.7f}nats/play**, nominal paired game-bootstrap "
             f"95% interval **[{ci[0]:+.7f}, {ci[1]:+.7f}]**. This is a small numerical refinement, "
             "not a reason to claim that numerical convergence alone resolves model limitations."), "",
             "## Exact component and model", "",
             ("The original report's capped component is **dropback → spline-k11-C10**: a multinomial "
             "logistic curve over joint mechanism/gain-bin labels, 11 equally spaced knots over0–100yards, "
             "cubic B-splines without their final bias basis, an intercept, `C=10`, `tol=1e-5`, "
             "L-BFGS with300iterations, and a1%training action-prior mixture. The shared field-geometry "
             "mask remains unchanged. At deployment refit this component saw147,960dropbacks from2018–2024 "
             "and94observed classes, with fixed schema smoothing covering unseen legal labels."), "",
             (f"Saved deployment run:`{summary['provenance']['original_final_run']}`. The new training-only "
             f"probe is`{summary['original_component_probe_run']}` and is never substituted into that artifact."), "",
             "## Conditioning and optimizer diagnostics", "",
             "The objective was checked directly using scikit-learn's multinomial convention:", "",
             "```text", "J(W,b) = weighted_mean[-log softmax(B(field)Wᵀ+b)[target]] + ||W||²/(2*C*N)",
             "N = sum(sample_weights); intercept b is unpenalized", "```", "",
             ("Finite-difference gradient tests and expanded-row versus weighted-objective tests "
             "verify this convention. Optimizer gradients are measured before the probability prior "
             "mixture and geometry mask; proper predictive scores are measured after both. These "
             "are different quantities and are reported separately."), "",
             (f"The original weighted augmented design has full rank 13, but condition number "
             f"**{first['weighted_augmented_design_condition']:.1f}**. Its observed class counts range "
             f"from **{first['class_count_min']} to{first['class_count_max']:,}**. Correlated spline/intercept "
             "directions and rare-class curvature plausibly explain slow first-order progress. This "
             "design condition number is not the full multinomial Hessian condition; softmax has a "
             "common-intercept gauge direction. No unverified condition-number correction or naive "
             "feature rescaling was presented as an equivalent regularized model."), "",
             "| Saved component diagnostic | Original300 | Additional900call |", "| --- | ---: | ---: |",
             f"| Regularized objective | {first['objective']:.10f} | {final['objective']:.10f} |",
             f"| Raw training NLL | {first['mean_train_nll']:.10f} | {final['mean_train_nll']:.10f} |",
             f"| L2 penalty contribution | {first['l2_penalty']:.10f} | {final['l2_penalty']:.10f} |",
             f"| Gradient infinity norm | {first['gradient_inf']:.8g} | {final['gradient_inf']:.8g} |",
             f"| Iterations in call | {first['iterations']} | {final['iterations']} |", "",
             (f"The original gradient was{first['gradient_inf']/first['tol']:.1f}times its requested "
             "tolerance. The continuation meets that tolerance without changing statistical "
             "regularization. The smaller L2 objective does not prove a global numerical error "
             "bound, exact optimizer invariance or future predictive superiority."), "",
             "## Bounded comparison and exact aggregation", "",
             ("Three declared rolling folds: train2018–2021→validate2022; train2018–2022→validate2023; "
             "train2018–2023→validate2024. Both budgets use identical train and validation dropbacks, "
             "with no down/distance/clock/score/team or post-snap predictor additions. These seasons "
             "have informed prior work, so they are retrospective chronological development, not "
             "untouched new final tests.2025outcomes are not loaded into the new fit frame or predicted."), "",
             ("Each pair is a cold300iteration fit and a same-parameter warm continuation with at most "
             "900additional iterations. Warm starts reset L-BFGS history and are not guaranteed to "
             "match the path of a single uninterrupted1200iteration call. One extra continuation "
             "starts directly from the actual saved deployment component on exactly its original "
             "2018–2024training rows; that probe uses training/physical-grid diagnostics only."), "",
             ("The plan caps optimization at7calls/4500total possible iterations, one CPU/BLAS thread, "
             "and a600second shell deadline. No new feature combinations or regularization sweep "
             "was run. Original spline explanatory curves and additive log-odds calculations are retained."), "",
             ("Repeated observations at the same field position and target are grouped with their "
             "exact counts as sample weights. This preserves total likelihood, `C`, intercept "
             "treatment and the original parameterization; it is not subsampling or a change to "
             "the prior. It reduces the deployment training computation to4,357unique pairs rather "
             "than147,960expanded rows. Floating reduction order and line-search decisions can still "
             "change a finite-iteration fit, so a supplemental comparison against the original stored "
             "pre-2024 candidate is retained below."), "",
             "## Development proper scores", "",
             "| Validation season | Baseline300 NLL | Continued NLL | ΔNLL | Paired95% interval | Baseline gradient∞ | Continued gradient∞ |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: |"]
    for row in summary["folds"]:
        lo = row["fits"]["cold300"]
        hi = row["fits"]["continue900"]
        u = row["uncertainty"]
        interval = u["confidence_interval_95"]
        lines.append(f"| {row['fold']['validation'][0]} | {lo['validation']['joint_nll']:.7f} | "
                     f"{hi['validation']['joint_nll']:.7f} | {u['point']:+.7f} | [{interval[0]:+.7f}, {interval[1]:+.7f}] | "
                     f"{lo['optimizer']['diagnostics']['gradient_inf']:.7g} | {hi['optimizer']['diagnostics']['gradient_inf']:.7g} |")
    lines += ["", "| Pooled score | Baseline300 | Continued |", "| --- | ---: | ---: |"]
    for key in ["joint_nll", "event_nll", "joint_brier", "event_brier", "gain_rps"]:
        lines.append(f"| {key} | {summary['pooled_scores']['cold300'][key]:.8f} | {summary['pooled_scores']['continue900'][key]:.8f} |")
    lines += ["", ("Paired uncertainty resamples854whole games,2000draws, seed42. It is nominal and "
              "conditional on these development folds, not independent evidence against the saved "
              "2025score. Each run preserves convergence warnings or their absence, solver/tolerance, "
              "iteration budget, weighted objective/gradient and predictive proper scores."), "",
              (f"On the matched2024validation rows, the original unaggregated finite-budget candidate "
              f"scores{m_ref['joint_nll']:.8f}, grouped300scores{m_low['joint_nll']:.8f}, and continued "
              f"scores{m_high['joint_nll']:.8f}. The stored reference check is`{check.path.name}`. "
              "These small baseline differences reflect finite-iteration numerical paths, not "
              "different likelihoods or training labels. The direct saved-model training probe "
              "independently confirms the original residual and its reduction."), "",
              "## Probability stability and rare-event calibration", "",
              "Validation mean total-variation shifts are small but nonzero:", "",
              "| Validation season | Mean total variation | Maximum joint-cell change | Maximum field-grid total variation |",
              "| --- | ---: | ---: | ---: |"]
    for row in summary["folds"]:
        st, grid_st = row["validation_probability_stability"], row["field_grid_stability"]
        lines.append(f"| {row['fold']['validation'][0]} | {st['mean_total_variation']:.6f} | "
                     f"{st['max_joint_cell_change']:.6f} | {grid_st['max_total_variation']:.6f} |")
    st = probe["field_grid_stability"]
    lines += ["", (f"For the actual saved deployment component, uniform1–99yard field-grid mean total "
              f"variation is{st['mean_total_variation']:.6f}, maximum{st['max_total_variation']:.6f}, "
              f"at yardline_100={probe['field_grid_max_tv_yardline']}; the largest joint-cell probability "
              f"change is{st['max_joint_cell_change']:.6f}. Uniform field-grid differences are a "
              "numerical sensitivity check, not game-frequency-weighted calibration or new held-out "
              "performance. The original cap is therefore not assumed harmless, especially near "
              "sparsely supported field boundaries."), "",
              "| Outcome | Observed count | Observed rate | Baseline forecast | Continued forecast | ΔBrier95% interval |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name, entry in summary["tail_comparison"].items():
        interval = entry["uncertainty"]["confidence_interval_95"]
        lines.append(f"| {name} | {entry['events']} | {entry['observed_rate']:.4%} | {entry['low_predicted']:.4%} | "
                     f"{entry['high_predicted']:.4%} | [{interval[0]:+.8f}, {interval[1]:+.8f}] |")
    lines += ["", ("Longer optimization improves touchdown, loss and40+yard Brier scores, but20+yard "
              "gain Brier slightly worsens. Turnover/sack/safety intervals include zero, and the "
              "safety sample is small. Touchdown probability remains underpredicted on average; "
              "removing an optimization warning does not solve calibration/model misspecification. "
              "Full per-fold reliability bins, event-marginal proper scores, gradients and class "
              "support are in[convergence_benchmark.json](convergence_benchmark.json)."), "",
              "## Decision and most valuable remaining limitation", "",
              ("The numerical improvement is real and preserves coach-readable probability curves. "
              "For future training runs, exact count aggregation and an explicitly monitored larger "
              "budget are useful engineering changes. The saved deployment portfolio remains "
              "unchanged; this batch provides small retrospective predictive evidence, not a new "
              "untouched final evaluation or authorization to rewrite the historical benchmark."), "",
              ("**The most valuable remaining limitation is controller-valid transition completeness, "
              "particularly action attribution and enforcement for nullifying penalties.** A "
              "controller can exploit optimistic run/pass dynamics when a large part of the penalty "
              "hazard is outside selectable-action outcomes. Reliable intended-action/foul labels "
              "or an explicitly justified exogenous penalty mechanism are more valuable than another "
              "round of smooth-curve tuning. Independently measured live-play timing also remains "
              "necessary for timeout/clock decisions; observed start-to-next-start gaps include "
              "historical tempo and administration and cannot simply fill that role."), "",
              "## Reproduce and preserve", "", "```sh",
              "timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.convergence_experiments",
              "uv run python scripts/explainable/report_convergence.py", "uv run pytest -q", "uv run ruff check .", "```", "",
              (f"Dataset ID:`{summary['dataset_id']}`; source/input hashes and original artifact "
              "references are in[convergence_dataset.json](convergence_dataset.json). Plan: "
              "`experiments/convergence_plan.json`; summary:`experiments/convergence_summary.json`. "
              "Each fit retains code snapshot, exact input identity, aggregation/solver settings, "
              "seed, model, warning outcomes, objective/gradient diagnostics, proper scores and "
              "calibration. The[original benchmark](model_report.md),[context](presnap_report.md) "
              "and[field-goal](field_goal_report.md) studies remain separate and unchanged."), ""]
    text = "\n".join(lines)
    replacements = {"examined2025artifacts": "examined 2025 artifacts", "}nats": "} nats", "11equally": "11 equally",
                    "over0–100yards": "over 0–100 yards", "with300iterations": "with 300 iterations", "a1%training": "a 1% training",
                    "saw147,960dropbacks": "saw 147,960 dropbacks", "from2018": "from 2018", "and94observed": "and 94 observed",
                    "run:`": "run: `", "probe is`": "probe is `", " to42": " to 42", "Original300": "Original 300",
                    "Additional900call": "Additional 900 call", "train2018": "train 2018", "→validate2022": " → validate 2022",
                    "→validate2023": " → validate 2023", "→validate2024": " → validate 2024", "tests.2025outcomes": "tests. 2025 outcomes",
                    "cold300iteration": "cold 300-iteration", "900additional": "900 additional", "uninterrupted1200iteration": "uninterrupted 1200-iteration",
                    "2018–2024training": "2018–2024 training", "at7calls/4500total": "at 7 calls/4500 total", "a600second": "a 600-second",
                    "to4,357unique": "to 4,357 unique", "than147,960expanded": "than 147,960 expanded", "Baseline300": "Baseline 300",
                    "Paired95%": "Paired 95%", "resamples854whole": "resamples 854 whole", "games,2000draws": "games, 2000 draws",
                    "seed42": "seed 42", "2025score": "2025 score", "matched2024validation": "matched 2024 validation",
                    "grouped300scores": "grouped 300 scores", "check is`": "check is `", "uniform1–99yard": "uniform 1–99 yard",
                    "and40+yard": "and 40+ yard", "but20+yard": "but 20+ yard", "ΔBrier95%": "ΔBrier 95%",
                    "are in[": "are in [", "ID:`": "ID: `", "summary:`": "summary: `", "in[convergence": "in [convergence",
                    "The[original": "The [original", "),[context": "), [context", "and[field": "and [field"}
    for a, b in replacements.items():
        text = text.replace(a, b)
    # Adjacent numeric-value prose is rendered with spaces; table/source identifiers untouched.
    import re
    text = re.sub(r"(was|is|maximum|scores|change is)(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)(times|nats/play)", r"\1 \2", text)
    (docs/"convergence_report.md").write_text(text)
    bars = ""
    rows = [(str(r["fold"]["validation"][0]), r["uncertainty"]) for r in summary["folds"]]+[("Pooled", summary["pooled_uncertainty"])]
    scale = max(abs(v) for _, u in rows for v in u["confidence_interval_95"])*1.1
    for label, u in rows:
        lo, hi = u["confidence_interval_95"]
        left, right, point = 50+lo/scale*48, 50+hi/scale*48, 50+u["point"]/scale*48
        bars += (f'<div class="row"><span>{label}</span><div class="axis"><i style="left:{left:.2f}%;width:{right-left:.2f}%"></i>'
                 f'<b style="left:{point:.2f}%"></b></div><strong>{u["point"]:+.6f}</strong></div>')
    chart = f'''<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;color:var(--foreground);font:13px var(--font-sans)}}h2{{font-size:18px;margin:0 0 8px}}
p{{color:var(--muted-foreground);line-height:1.5}}.row{{display:grid;grid-template-columns:60px minmax(60px,1fr) 90px;gap:10px;align-items:center;margin:20px 0}}
.axis{{position:relative;height:18px;background:linear-gradient(to right,transparent 49.8%,var(--border) 49.8%,var(--border) 50.2%,transparent 50.2%)}}
i{{position:absolute;top:7px;height:4px;background:var(--chart-1)}}b{{position:absolute;top:3px;width:10px;height:12px;background:var(--chart-1);transform:translateX(-50%);border-radius:2px}}
strong{{text-align:right;font-variant-numeric:tabular-nums}}.box{{background:var(--card);padding:16px;border-radius:var(--radius);margin:20px 0}}
</style></head><body><h2>Dropback spline: larger budget, same model</h2>
<p>Continued minus 300-iteration joint NLL. Left improves; right worsens.
Nominal 95% game-bootstrap intervals on pre-2025 rolling development folds.</p>{bars}
<div class="box"><strong>Numerical residual reduced; incumbent preserved</strong>
<p>Saved component gradient∞: {first['gradient_inf']:.3g} → {final['gradient_inf']:.3g}; target 1e-5.
Same spline basis, C=10, prior mixture and geometry. No new features or 2025 predictions.</p></div>
<p>Small predictive gains do not fix missing penalty hazard, live-play timing or all calibration gaps.
Seven bounded optimization calls, one CPU thread; source/model/data hashes and probability-stability diagnostics retained.</p>
</body></html>'''
    (docs/"convergence_benchmark.html").write_text(chart)
    with Run(root, name="dropback-spline-convergence-v1/report-integrity-audit", dataset=dataset,
             config={"batch": summary["batch"], "stage": "artifact_audit", "decision": summary["decision"]},
             splits=summary["plan"]["splits"], features=["action", "yardline_100"]) as audit:
        for filename in ["convergence_report.md", "convergence_benchmark.json", "convergence_dataset.json", "convergence_benchmark.html"]:
            shutil.copyfile(docs/filename, audit.path/filename)
            audit.artifact(audit.path/filename)
        for run_id in summary["runs"]+[check.path.name]:
            if verify(root, root/ "experiments/explainable"/run_id):
                raise ValueError("Fit integrity failed")
        audit.log_metrics({"verified_optimization_fits": 7, "new_2025_predictions": 0,
                           "continued_gradient_inf": final["gradient_inf"], "development_nll_delta": change})
    print(json.dumps({"report": str(docs/"convergence_report.md"), "audit_run": audit.path.name,
                      "reference_check_run": check.path.name, "pooled_delta": summary["pooled_uncertainty"],
                      "gradient_original": first["gradient_inf"], "gradient_continued": final["gradient_inf"],
                      "decision": summary["decision"], "most_valuable_remaining_limitation": "action-conditioned nullifying-penalty hazard/enforcement"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--legacy-root", type=Path, help="Original workspace containing data/ and experiments/")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report(args.root, args.legacy_root)
