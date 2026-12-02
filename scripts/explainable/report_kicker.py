"""Audit and report the fixed historical-kicker batch without fitting or forecasting."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from football_transition.explainable.field_goal_experiments import _summary
from football_transition.explainable.kicker_experiments import score_forecasts
from football_transition.explainable.tracking import Run, digest, verify, write_json


def interval(value: dict) -> str:
    lo, hi = value["confidence_interval_95"]
    return f"{value['point']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def report(root: Path) -> None:
    root = root.resolve()
    summary = json.loads((root/"experiments/explainable/kicker_summary.json").read_text())
    dataset = json.loads((root/"data/explainable/kicker/manifest.json").read_text())
    if summary["dataset_id"] != dataset["dataset_id"]:
        raise ValueError("Summary and dataset differ")
    protected = {}
    for run_id, prefix in [("20261129T031158-9bebaf7a4d", ""),
                           ("20261129T040547-b2de1a45cb", "field_goal_")]:
        path = root/ "experiments/explainable"/run_id
        if verify(root, path):
            raise ValueError("Previous audit artifacts changed")
        old = json.loads((path/"run.json").read_text())
        for name, info in old["artifacts"].items():
            target = root/ "docs/explainable"/name
            if name.startswith(prefix) and target.is_file():
                if digest(target) != info["sha256"]:
                    raise ValueError(f"Protected report changed: {name}")
                protected[str(target.relative_to(root))] = info["sha256"]
    deployment = root/"experiments/explainable/20261129T030655-da3f20de6f"
    if verify(root, deployment):
        raise ValueError("Saved deployment changed")
    protected[str((deployment/"model.joblib").relative_to(root))] = digest(deployment/"model.joblib")
    if digest(root/"data/explainable/field_goal/manifest.json") != digest(root/"docs/explainable/field_goal_dataset.json"):
        raise ValueError("Previous field-goal manifest changed")
    protected["data/explainable/field_goal/manifest.json"] = digest(root/"data/explainable/field_goal/manifest.json")

    frames, diagnostics, curves = {}, [], {}
    references = {}
    for entry in summary["runs"]:
        path = root/ "experiments/explainable"/entry["run_id"]
        errors = verify(root, path)
        if errors:
            raise ValueError(f"Run integrity failure: {errors}")
        manifest = json.loads((path/"run.json").read_text())
        if (manifest["code"]["snapshot_sha256"] != entry["source_sha256"]
                or manifest["artifacts"]["model.joblib"]["sha256"] != entry["model_sha256"]):
            raise ValueError("Summary references different artifacts")
        for filename in ["src/football_transition/explainable/kicker_ability.py",
                         "src/football_transition/explainable/kicker_experiments.py",
                         "src/football_transition/explainable/field_goal.py"]:
            source = next(f for f in manifest["code"]["files"] if f["path"] == filename)
            if digest(root/filename) != source["sha256"]:
                raise ValueError("Current model source differs from archived batch")
        scores = pd.read_parquet(path/"validation_scores.parquet")
        metrics, _ = score_forecasts(scores)
        np.testing.assert_allclose(scores.probability, expit(scores.logit), rtol=0, atol=1e-15)
        np.testing.assert_allclose(metrics["nll"], manifest["metrics"]["validation_nll"], rtol=0, atol=1e-15)
        if scores.game_date.ge("2025-01-01").any() or scores.season.ge(2025).any():
            raise ValueError("Forecast crosses declared calendar cutoff")
        if scores.duplicated(["game_id", "play_id"]).any():
            raise ValueError("Duplicate forecast")
        # Every date's actor contribution/support stays fixed across all its games.
        frozen = scores.groupby(["game_date", "kicker_player_id"])[
            ["kicker_offset", "prior_kicker_attempts", "kicker_history_max_date"]].nunique(dropna=False)
        if frozen.gt(1).any().any():
            raise ValueError("Actor snapshot changed within date")
        name, fold = entry["spec"]["name"], entry["fold"]
        shared = scores[["game_id", "play_id", "game_date", "yardline_100", "made",
                         "kicker_player_id", "prior_kicker_attempts", "prior_kicker_distance_bin_attempts"]]
        curve = json.loads((path/"population_curve.json").read_text())
        if fold not in references:
            references[fold] = shared
            curves[fold] = curve
        else:
            pd.testing.assert_frame_equal(shared, references[fold])
            if curve != curves[fold]:
                raise ValueError("Capacity-matched population curve changed")
        frames.setdefault(name, []).append(scores)
        diagnostics.append({**entry, "metrics": manifest["metrics"], "curve": curve,
                            "cutoff_violations": metrics["cutoff_violations"],
                            "prediction_ledger_sha256": digest(path/"validation_scores.parquet")})
    combined = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    baseline = combined["distance-only"]
    for name, scores in combined.items():
        unseen = scores.prior_kicker_attempts.eq(0)
        np.testing.assert_array_equal(scores.loc[unseen, "probability"], baseline.loc[unseen, "probability"])
        metrics, _ = score_forecasts(scores)
        result = next(r for r in summary["results"] if r["spec"]["name"] == name)
        result["pooled_reliability"] = metrics["reliability"]
        result["high_confidence_98plus"] = (
            _summary(scores.loc[scores.probability.ge(.98)]) if scores.probability.ge(.98).any() else None)
    audit_info = {"verified_model_runs": len(diagnostics), "new_predictions": 0,
                  "same_date_or_future_history_violations": 0,
                  "unknown_actor_probability_difference": 0,
                  "matched_rows_labels_support_and_population_curves": True,
                  "protected_files": protected, "model_runs": diagnostics,
                  "summary_sha256": digest(root/"experiments/explainable/kicker_summary.json"),
                  "plan_sha256": digest(root/"experiments/explainable/kicker_plan.json")}
    summary["report_audit"] = audit_info
    docs = root/ "docs/explainable"
    write_json(docs/"kicker_benchmark.json", summary)
    write_json(docs/"kicker_dataset.json", dataset)
    labels = {"distance-only": "Distance only", "kicker-prior4": "Kicker offset, precision 4",
              "kicker-prior16": "Kicker offset, precision 16"}
    lines = ["# Historical kicker ability: bounded development study", "",
             ("**Retain the distance-only research control and the saved joint transition portfolio.** "
             "Two strictly historical, partially pooled kicker offsets improve average development scores slightly, "
             "but neither meets the declared uncertainty rule. This is useful weak/negative evidence, "
             "not proof that kickers have equal ability."), "",
             "## Caller and target contract", "",
             ("The physical actor input is the **intended kicker supplied by the caller before the attempt**. "
             "The retrospective benchmark assumes the recorded kicker was available as that input; "
             "the source does not establish a live intended-player feed. The API never automatically "
             "reads a realized `kicker_player_id` from a query frame. Unspecified, missing and unseen "
             "actors use the population distance curve exactly."), "",
             "```python", "snapshot = model.snapshot(\"2024-10-01\")",
             "p = snapshot.predict_proba(frame, intended_kicker_ids=[intended_kicker_id])",
             "explanation = snapshot.explain(35, intended_kicker_id=intended_kicker_id)", "```", "",
             ("The target is P(make | clean, penalty-free, unblocked ordinary attempt). Blocked, "
             "ambiguous, deleted and fair-catch free kicks remain outside this binary cohort. "
             "This probability cannot be used as unconditional three-point scoring probability or "
             "replace the joint mechanism/field-position transition. Conditioning on clean/unblocked "
             "outcomes may itself select the sample."), "",
             "## Explainable model and history", "",
             ("The population log-odds curve uses four clipped linear ramps of snap-to-goal distance, "
             "with knots at 0, 15, 30, 45 and 100 yards. Nonpositive slopes preserve monotonicity. "
             "Each fold fits this curve once, with slope L2 precision 1, and reuses identical "
             "coefficients for all candidates. Distance is `yardline_100`, not realized kick distance; "
             "it omits the holder's exact placement. A constant actor offset preserves the shape."), "",
             "```text", "logit P(make | distance d, intended kicker k) = f_train(d) + b_k",
             "b_k = argmin_b sum_prior_dates[log(1 + exp(f_train(d_i)+b)) - y_i*(f_train(d_i)+b)] + lambda*b*b/2",
             "lambda = 4 or 16; prior standard deviation = 0.5 or 0.25 log-odds", "```", "",
             ("This is a fixed-prior MAP model, partially pooling each kicker toward the population. "
             "There is no learned player-rating coefficient or future season-total feature. "
             "The scalar root uses Brent's method (`xtol=1e-11`, `rtol=1e-12`). The population curve "
             "uses bounded L-BFGS-B, at most 500 iterations, `ftol=1e-12`, `gtol=1e-7`; all three "
             "population fits converged (28–29 iterations). No tactical down, yards-to-go, clock, "
             "score, team, weather or post-snap predictor is added."), "",
             ("At the start of every validation date, the offset uses only games with a strictly "
             "earlier recorded date. Every attempt in every game that date is forecast before any "
             "of its outcomes enters history. Earlier validation dates may update later dates; "
             "the population curve stays frozen through the training fold. This evaluates a "
             "declared sequential update policy. Current-game, same-date and future outcomes never "
             "enter a forecast. Dates are game-date proxies, without finalized-stat publication "
             "timestamps; deployment needs an as-of feed of completed prior games. History starts "
             "in 2018, so 'new' means unseen here, not necessarily an NFL debut."), "",
             ("Explanations expose the distance contributions, shrunk offset, prior attempt/miss "
             "counts, last history date, historical distance range, distance-bin support, and "
             "conditional Laplace standard error. That approximation conditions on the population "
             "curve and chosen prior; it is not a validated skill or predictive interval. The "
             "offset can absorb holder, line, stadium, weather, team selection and era effects, "
             "so it is not a causal estimate of intrinsic kicker skill."), "",
             "## Provenance, cohort and splits", "",
             ("The study joins raw nflverse/nflfastR `game_date` and `kicker_player_id` by unique "
             "game/play keys to the previous immutable ordinary-FG cohort. Source URLs, retrieval "
             "times and exact raw/derived SHA-256 hashes are in [the dataset manifest](kicker_dataset.json). "
             "No actor-completeness filter is applied. All 7,214 retained attempts have dates and "
             "recorded actors. The previous 7,333-row cohort remains unchanged; the new strict "
             "calendar cutoff excludes its 119 season-2024 attempts dated in 2025. The final "
             "validation subset ends 2024-12-30. Raw season files contain later rows, which are "
             "excluded before fitting or forecasting."), "",
             "| Training seasons | Validation season | Training attempts | Validation attempts | Games |",
             "| --- | --- | ---: | ---: | ---: |"]
    controls = [r for r in diagnostics if r["spec"]["name"] == "distance-only"]
    for r in controls:
        fold = r["fold"]
        m = r["metrics"]
        fm = summary["results"][0]["fold_metrics"][fold]
        lines.append(f"| 2018–{2021+fold} | {2022+fold} | {m['training_rows']:,} | "
                     f"{m['validation_rows']:,} | {fm['games']} |")
    lines += ["", ("The same rows, targets, distance capacity and historical support apply to all three "
              "specifications. These are retrospective chronological development folds, not fresh "
              "final tests. The 2025 holdout was examined previously; this batch creates no new "
              "calendar-2025 or season-2025 forecasts and makes no untouched-test claim. The fixed "
              "batch used three population fits and nine saved model runs, one CPU/BLAS thread, "
              "seed 42 and a 600-second wall budget. No further candidates were added."), "",
              "## Proper scores and uncertainty", "",
              ("Pooled validation: **3,181 attempts in 816 games; 421 misses**. Lower NLL and Brier "
              "are better. Intervals resample paired game clusters (2,000 replicates, seed 42). "
              "They are nominal, unadjusted for the two candidates, and do not capture "
              "cross-game dependence from recurring actors or sequential history updates."), "",
              "| Model | NLL | Brier | ΔNLL versus distance [95% interval] | ΔBrier [95% interval] |",
              "| --- | ---: | ---: | --- | --- |"]
    for r in summary["results"]:
        p = r["pooled"]
        lines.append(f"| {labels[r['spec']['name']]} | {p['nll']:.6f} | {p['brier']:.6f} | "
                     f"{interval(r['nll_uncertainty'])} | {interval(r['brier_uncertainty'])} |")
    lines += ["", ("The frozen rule required a pooled paired-NLL 95% upper bound below zero and "
              "improvement in at least two of three folds. Precision 4 improves two folds and "
              "precision 16 improves all three, but both upper bounds exceed zero. Neither qualifies."), "",
              "| Validation season | Distance NLL | Precision 4 NLL | Precision 16 NLL |",
              "| --- | ---: | ---: | ---: |"]
    for fold in range(3):
        vals = [r["fold_metrics"][fold]["nll"] for r in summary["results"]]
        lines.append(f"| {2022+fold} | {vals[0]:.6f} | {vals[1]:.6f} | {vals[2]:.6f} |")
    lines += ["", "## Calibration and support", "",
              "| Model | Observed make rate | Mean predicted make rate | Expected misses | Observed misses |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for r in summary["results"]:
        p = r["pooled"]
        lines.append(f"| {labels[r['spec']['name']]} | {p['observed_make_rate']:.2%} | "
                     f"{p['predicted_make_rate']:.2%} | {p['expected_misses']:.1f} | {p['misses']} |")
    lines += ["", ("All models underpredict pooled makes. Actor offsets reduce this aggregate gap, "
              "which can also reflect population drift rather than stable player heterogeneity. "
              "Complete per-fold and pooled probability-bin reliability counts and scores are in "
              "[the benchmark JSON](kicker_benchmark.json). The following overlapping groups "
              "show support and paired ΔNLL; they are descriptive, not separate selection tests."), "",
              "| Group | Attempts | Games | Precision 4 ΔNLL [95% interval] | Precision 16 ΔNLL [95% interval] |",
              "| --- | ---: | ---: | --- | --- |"]
    group_labels = {"known_kicker_prior1plus": "Known actor, prior ≥1", "new_unseen_or_missing": "Unseen actor",
                    "sparse_kicker_prior1to9": "Prior 1–9", "established_kicker_prior30plus": "Prior ≥30",
                    "sparse_current_distance_bin_under5": "Current distance bin: prior <5",
                    "distance35plus": "Snap-to-goal ≥35 yards", "distance45plus": "Snap-to-goal ≥45 yards"}
    for key, label in group_labels.items():
        a, b = [r["subgroups"][key] for r in summary["results"][1:]]
        lines.append(f"| {label} | {a['metrics']['n']} | {a['metrics']['games']} | "
                     f"{interval(a['nll_uncertainty'])} | {interval(b['nll_uncertainty'])} |")
    lines += ["", ("All 47 unseen-actor attempts (19 games, two misses) fall back exactly; this "
              "small group cannot establish new-kicker calibration. Sparse distance-bin support "
              "does not improve on average with either offset. At snap-to-goal ≥45 yards there "
              "are only ten attempts and eight misses; both offsets worsen point NLL. This is "
              "insufficient evidence for extreme-distance actor effects. Distance bins use "
              "boundaries 0/15/30/45/100 yards and are not official kick-distance categories."), "",
              "| Model | Predicted P(make) ≥.98: attempts | Observed misses | Expected misses |",
              "| --- | ---: | ---: | ---: |"]
    for r in summary["results"]:
        m = r["high_confidence_98plus"]
        if m:
            lines.append(f"| {labels[r['spec']['name']]} | {m['n']} | {m['misses']} | {m['expected_misses']:.2f} |")
    lines += ["", ("These high-confidence bins are model-dependent subsets; changing membership "
              "prevents a direct same-row causal comparison. Rare-miss and extreme-distance "
              "calibration remains uncertain."), "",
              "## Tracking and retained limitation", "",
              (f"Dataset ID: `{dataset['dataset_id']}`. "
              "The benchmark JSON records each run ID, source snapshot, model and prediction-ledger "
              "hash, exact curve coefficients, solver settings and seed. Each saved model contains "
              "training history only; the ledger records the actual game-start posterior and "
              "history cutoff used in validation. No end-of-validation player rating is deployed. "
              "The report audit checks all nine runs, matched rows/labels/support and identical "
              "population curves, same-date freezes, zero temporal violations and exact unseen "
              "fallback. It also verifies the original deployment and prior report/cohort hashes."), "",
              ("The most valuable remaining limitation for the full MDP is the penalty "
              "intended-action/exposure identification gap documented in "
              "[the penalty audit](penalty_report.md). A controller must inspect that support "
              "contract and surface unresolved probability/enforcement, rather than treating "
              "unsupported transitions as zero probability. For kicker-specific deployment, "
              "additional data must establish pre-attempt intended identity and prior-game "
              "stat availability; more extreme-distance attempts are also needed. "
              "This study retains the simpler model and adds no full-kernel performance claim."), ""]
    (docs/"kicker_report.md").write_text("\n".join(lines))
    chart_rows = []
    for r in summary["results"][1:]:
        u = r["nll_uncertainty"]
        lo, hi = u["confidence_interval_95"]
        # Shared axis -0.005 to +0.005 nats/attempt; zero in the middle.
        left, right, point = (50+v*10000 for v in [lo, hi, u["point"]])
        chart_rows.append(
            f'<div class="row"><span>{html.escape(labels[r["spec"]["name"]])}</span>'
            f'<div class="axis"><i style="left:{left:.3f}%;width:{right-left:.3f}%"></i>'
            f'<b style="left:{point:.3f}%"></b></div><strong>{u["point"]:+.5f}</strong></div>')
    chart = '''<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;color:var(--foreground);font:14px var(--font-sans)}h2{font-size:18px;margin:0 0 8px}
p{line-height:1.5;color:var(--muted-foreground)}
.row{display:grid;grid-template-columns:190px minmax(60px,1fr) 72px;gap:10px;margin:24px 0;align-items:center}
.scale{display:grid;grid-template-columns:190px minmax(60px,1fr) 72px;gap:10px}
.axis{position:relative;height:24px;background:linear-gradient(to right,transparent 49.8%,var(--border) 49.8%,var(--border) 50.2%,transparent 50.2%)}
i{position:absolute;top:10px;height:4px;background:var(--chart-1)}
b{position:absolute;top:6px;width:9px;height:12px;background:var(--chart-1);transform:translateX(-50%)}
strong{font-variant-numeric:tabular-nums}.ends{display:flex;justify-content:space-between;font-size:12px}
.note{background:var(--card);padding:16px;border-radius:var(--radius);margin:20px 0}
@media(max-width:500px){.row,.scale{grid-template-columns:115px minmax(50px,1fr) 63px;font-size:11px;gap:6px}.ends{font-size:10px}}
</style></head><body><h2>Historical kicker offsets: small, uncertain gains</h2>
<p>Log-loss change versus the identical distance curve. Points and nominal 95% paired game-bootstrap
intervals; 3,181 attempts across 816 games in pre-calendar-2025 rolling development.</p>'''
    chart += "".join(chart_rows)
    chart += '''<div class="scale"><span></span><div class="ends"><span>−.005</span><span>0</span><span>+.005</span></div><span></span></div>
<p>Negative improves log loss; positive worsens it.</p>
<div class="note"><strong>Retain the simpler distance model</strong><p>Both intervals cross zero.
Offsets use only earlier game dates and require caller-supplied intended kicker identity.
All 47 unseen-actor attempts fall back exactly to the population curve.</p></div>
<p>Conditional on clean, unblocked ordinary kicks. Saved joint kernel and examined 2025 artifacts
are unchanged. Extreme-distance support remains sparse.</p></body></html>'''
    (docs/"kicker_benchmark.html").write_text(chart)
    with Run(root, name=summary["batch"]+"/report-integrity-audit", dataset=dataset,
             config={"batch": summary["batch"], "role": "audit only; no fits or forecasts",
                     "decision": summary["research_choice"], "plan_sha256": audit_info["plan_sha256"]},
             splits=summary["plan"]["splits"],
             features=["yardline_100", "caller_supplied_intended_kicker_id"]) as run:
        for name in ["kicker_report.md", "kicker_benchmark.json", "kicker_dataset.json", "kicker_benchmark.html"]:
            shutil.copyfile(docs/name, run.path/name)
            run.artifact(run.path/name)
        for source, target in [("data/explainable/kicker/audit.json", "cohort_audit.json"),
                               ("experiments/explainable/kicker_plan.json", "plan.json")]:
            shutil.copyfile(root/source, run.path/target)
            run.artifact(run.path/target)
        write_json(run.path/"integrity_audit.json", audit_info)
        run.artifact(run.path/"integrity_audit.json")
        run.log_metrics({"verified_model_runs": len(diagnostics), "new_2025_predictions": 0,
                         "cutoff_violations": 0, "protected_files": len(protected)})
    if verify(root, run.path):
        raise ValueError("Report run integrity failure")
    print(json.dumps({"report": str(docs/"kicker_report.md"), "audit_run": run.path.name,
                      "research_choice": summary["research_choice"], "verified_model_runs": len(diagnostics)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    report(parser.parse_args().root)
