"""Retrospective feature feasibility, not a fitted transition model or call oracle.

Run with --raw-root pointing to archived PBP/participation and --ftn-root to
FTN charting acquired by scripts/mdp_optimized/audit_playcalls.py --download-ftn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier, export_text

from football_transition.explainable.presnap import defense_count, offense_counts

OFFENSE = ["interior_run", "outside_run", "screen", "short_pass", "long_pass"]
DEFENSE = ["prevent", "pressure", "run_focused", "balanced_man", "balanced_zone"]


def integer_count(values: pd.Series, low: int, high: int) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return values.where(values.between(low, high) & values.eq(values.round()))


def nonblank(values: pd.Series) -> pd.Series:
    return values.notna() & values.astype(str).str.strip().ne("")


def cohort(p: pd.DataFrame) -> pd.DataFrame:
    # no_play can carry scramble/dropback flags even with penalty==0 (offsetting fouls).
    keep = p.play_type.isin(["run", "pass"])
    for flag in ["qb_kneel", "qb_spike", "two_point_attempt", "penalty", "play_deleted"]:
        keep &= ~p[flag].eq(1)
    return p.loc[keep].copy()


def join_unique(left: pd.DataFrame, right: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if left.duplicated(keys).any() or right.duplicated(keys).any():
        raise ValueError(f"Duplicate join keys: {keys}")
    return left.merge(right, on=keys, how="left", validate="1:1")


def label(frame: pd.DataFrame) -> pd.DataFrame:
    """Candidate precedence, retaining partial evidence and label provenance.

    Only positive charted blitz evidence is used on runs: near-universal zeros
    there cannot establish that a run blitz was absent. Balanced labels on runs
    therefore remain unknown. Standard coverage labels in later years do NOT
    prove prevent is absent: all labels remain operational charting proxies.
    """
    p = frame.copy()
    p["dropback"] = p.qb_dropback.eq(1) | p.qb_scramble.eq(1) | p.play_type.eq("pass")
    p["box"] = integer_count(p.defenders_in_box, 1, 11)
    p["rushers"] = integer_count(p.number_of_pass_rushers, 1, 11)
    p["blitzers"] = integer_count(p.n_blitzers, 0, 11)
    counts = p.offense_personnel.map(offense_counts)
    p["blocker_proxy"] = counts.map(lambda c: c["off_ol"] + c["off_te"] if c else np.nan)
    p["box_surplus"] = p.box - p.blocker_proxy
    p["def_db"] = p.defense_personnel.map(defense_count)
    p["heavy_box"] = p.box_surplus.ge(1)
    p["box_known"] = p.box.notna() & p.blocker_proxy.notna()
    p["pressure_positive"] = p.blitzers.ge(1) | (p.blitzers.isna() & p.rushers.ge(5) & p.dropback)
    p["pressure_negative"] = p.dropback & (
        p.blitzers.eq(0) | (p.blitzers.isna() & p.rushers.between(1, 4)))
    p["pressure_source"] = np.select(
        [p.blitzers.notna(), p.rushers.notna() & p.dropback],
        ["ftn_blitz_count", "participation_rush_proxy"], default="unknown")
    p["coverage_group"] = p.defense_man_zone_type.where(
        p.defense_man_zone_type.isin(["MAN_COVERAGE", "ZONE_COVERAGE"]), "unknown")
    fallback = p.defense_coverage_type.map({
        **dict.fromkeys(["COVER_0", "COVER_1", "2_MAN"], "MAN_COVERAGE"),
        **dict.fromkeys(["COVER_2", "COVER_3", "COVER_4", "COVER_6", "COVER_9"], "ZONE_COVERAGE"),
    })
    p["coverage_conflict"] = fallback.notna() & p.coverage_group.ne("unknown") & fallback.ne(p.coverage_group)
    p.loc[p.coverage_group.eq("unknown") & fallback.notna(), "coverage_group"] = fallback
    p.loc[p.coverage_conflict, "coverage_group"] = "unknown"
    prevent = p.defense_coverage_type.eq("PREVENT")
    heavy = p.box_known & p.heavy_box
    balanced = p.pressure_negative & p.box_known & ~p.heavy_box
    p["defense_action"] = np.select(
        [prevent, p.pressure_positive, heavy & p.pressure_negative,
         balanced & p.coverage_group.eq("MAN_COVERAGE"), balanced & p.coverage_group.eq("ZONE_COVERAGE")],
        DEFENSE, default="unknown")
    # Raw heavy-box evidence remains available even without complete package identification.
    p["heavy_box_unresolved"] = heavy & p.defense_action.eq("unknown")
    p["offense_action"] = "unknown"
    run = ~p.dropback
    p.loc[run & (p.run_location.eq("middle") | p.run_gap.eq("guard")), "offense_action"] = "interior_run"
    p.loc[run & p.run_gap.isin(["tackle", "end"]), "offense_action"] = "outside_run"
    # These are executed-throw proxies, not recovered intended short/long calls.
    p.loc[p.dropback & p.pass_length.eq("short"), "offense_action"] = "short_pass"
    p.loc[p.dropback & p.pass_length.eq("deep"), "offense_action"] = "long_pass"
    p["screen_source"] = np.select(
        [p.is_screen_pass.notna(), p.route.eq("SCREEN")], ["ftn_flag", "target_route"], default="unknown")
    screen = p.is_screen_pass.eq(True) | (p.is_screen_pass.isna() & p.route.eq("SCREEN"))
    p.loc[p.dropback & screen, "offense_action"] = "screen"
    return p


def fraction(n: int, d: int) -> float | None:
    return float(n / d) if d else None


def counts(values: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in values.value_counts(dropna=False).items()}


def prevent_metrics(p: pd.DataFrame) -> list[dict]:
    """Fixed proxy checks against old-provider labels; no best-rule selection."""
    known = nonblank(p.defense_coverage_type) & p.dropback
    rules = {
        "rush<=3": (p.rushers.notna(), p.rushers.le(3)),
        "box<=4": (p.box.notna(), p.box.le(4)),
        "rush<=3,box<=4,DB>=6": (
            p.rushers.notna() & p.box.notna() & p.def_db.notna(),
            p.rushers.le(3) & p.box.le(4) & p.def_db.ge(6)),
    }
    result = []
    truth = p.defense_coverage_type.eq("PREVENT")
    for name, (complete, predicted) in rules.items():
        eligible = known & complete
        tp = int((eligible & truth & predicted).sum())
        fp = int((eligible & ~truth & predicted).sum())
        fn = int((eligible & truth & ~predicted).sum())
        result.append({"rule": name, "eligible": int(eligible.sum()), "tp": tp, "fp": fp, "fn": fn,
                       "precision": fraction(tp, tp + fp), "recall_eligible": fraction(tp, tp + fn),
                       "prevent_excluded_missing": int((known & truth & ~complete).sum()),
                       "recall_all_charted": fraction(tp, int((known & truth).sum()))})
    return result


def summarize(p: pd.DataFrame) -> dict:
    groups = {"run": ~p.dropback, "throw": p.dropback & ~p.sack.eq(1) & ~p.qb_scramble.eq(1),
              "sack": p.sack.eq(1), "scramble": p.qb_scramble.eq(1)}
    breakdown = {}
    for name, mask in groups.items():
        a = p.loc[mask]
        breakdown[name] = {"rows": len(a), "offense": counts(a.offense_action), "defense": counts(a.defense_action),
                           "coverage_nonblank": int(nonblank(a.defense_coverage_type).sum()),
                           "ftn_matched": int(a.ftn_matched.sum()), "blitz_positive": int(a.blitzers.ge(1).sum()),
                           "blitz_zero": int(a.blitzers.eq(0).sum()),
                           "heavy_box_evidence": int((a.box_known & a.heavy_box).sum())}
    prevent = p.loc[p.defense_action.eq("prevent")]
    both = p.offense_action.ne("unknown") & p.defense_action.ne("unknown")
    cross = pd.crosstab(p.offense_action, p.defense_action).reindex(
        index=OFFENSE + ["unknown"], columns=DEFENSE + ["unknown"], fill_value=0)
    game_cross = p.loc[both].groupby(["offense_action", "defense_action"]).game_id.nunique()
    return {
        "rows": len(p), "games": int(p.game_id.nunique()), "ftn_matches": int(p.ftn_matched.sum()),
        "offense": counts(p.offense_action), "defense": counts(p.defense_action),
        "both_labeled": int(both.sum()), "both_fraction": fraction(int(both.sum()), len(p)),
        "turnover_rows_retained": int((p.interception.eq(1) | p.fumble_lost.eq(1)).sum()),
        "heavy_box_unresolved": int(p.heavy_box_unresolved.sum()),
        "coverage_conflicts": int(p.coverage_conflict.sum()), "breakdown": breakdown,
        "matchups": cross.to_dict(orient="index"),
        "matchup_games": {f"{a}|{d}": int(v) for (a, d), v in game_cross.items()},
        "prevent": {"rows": len(prevent), "games": int(prevent.game_id.nunique()),
                    "offense": counts(prevent.offense_action), "rushers": counts(prevent.rushers),
                    "box": counts(prevent.box), "yardline_min": float(prevent.yardline_100.min()) if len(prevent) else None,
                    "yardline_max": float(prevent.yardline_100.max()) if len(prevent) else None},
        "prevent_proxies": prevent_metrics(p),
        "box_threshold_sensitivity": {str(m): int((p.box_known & p.box_surplus.ge(m)).sum()) for m in [0, 1, 2]},
        "permissive_run_focused_if_run_blitz_zeros_trusted": int(
            (~p.dropback & p.blitzers.eq(0) & p.box_known & p.heavy_box).sum()),
        "pressure_disagreement": {
            "eligible_dropbacks": int((p.dropback & p.blitzers.notna() & p.rushers.notna()).sum()),
            "blitz_with_at_most_4_rushers": int((p.dropback & p.blitzers.ge(1) & p.rushers.le(4)).sum()),
            "5plus_rushers_zero_blitzers": int((p.dropback & p.blitzers.eq(0) & p.rushers.ge(5)).sum())},
        "quality": {"invalid_nonzero_rusher_counts": int((p.number_of_pass_rushers.notna()
                    & p.number_of_pass_rushers.ne(0) & p.rushers.isna()).sum()),
                    "box_source_disagreements": int((p.box.notna() & p.n_defense_box.notna()
                    & p.box.ne(p.n_defense_box)).sum()),
                    "ftn_box_heavy_disagreement": int((p.box_known
                    & integer_count(p.n_defense_box, 1, 11).notna()
                    & p.heavy_box.ne((p.n_defense_box-p.blocker_proxy).ge(1))).sum()),
                    "screen_disagreements_on_throws": int((p.is_screen_pass.notna() & nonblank(p.route)
                    & (p.route.eq("SCREEN") != p.is_screen_pass.eq(True))).sum())},
    }


def file_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def prevent_classifier(p: pd.DataFrame) -> dict:
    """One fixed retrospective diagnostic; no tuning on 2022 or label proxies."""
    features = ["box", "rushers", "def_db", "blocker_proxy"]
    eligible = p.dropback & nonblank(p.defense_coverage_type) & p[features].notna().all(axis=1)
    train = p.loc[eligible & p.season.eq(2021)]
    check = p.loc[eligible & p.season.eq(2022)]
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=42)
    model.fit(train[features], train.defense_coverage_type.eq("PREVENT"))
    probability = model.predict_proba(check[features])[:, list(model.classes_).index(True)]
    truth = check.defense_coverage_type.eq("PREVENT").to_numpy()
    metrics = []
    for threshold in [0.1, 0.25, 0.5]:
        predicted = probability >= threshold
        tp, fp = int((predicted & truth).sum()), int((predicted & ~truth).sum())
        metrics.append({"threshold": threshold, "tp": tp, "fp": fp,
                        "precision": fraction(tp, tp + fp), "recall_complete": fraction(tp, int(truth.sum())),
                        "recall_all_charted": fraction(tp, int((p.season.eq(2022)
                            & p.defense_coverage_type.eq("PREVENT")).sum()))})
    return {"features": features, "train_year": 2021, "check_year": 2022,
            "max_depth": 3, "min_samples_leaf": 20, "random_state": 42,
            "training_rows": len(train), "training_prevent": int(train.defense_coverage_type.eq("PREVENT").sum()),
            "check_rows": len(check), "check_prevent": int(truth.sum()),
            "check_prevalence": float(truth.mean()),
            "average_precision": float(average_precision_score(truth, probability)),
            "thresholds": metrics, "tree": export_text(model, feature_names=features, show_weights=True),
            "scope": "One fixed retrospective count-only diagnostic. No outcome, clock, score, coverage fields, "
                     "or missingness predictors. No tuning on 2022; not validated against film or the later provider."}


def audit(raw_root: Path, ftn_root: Path, output: Path, labels_output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    frames, sources, yearly = [], [], {}
    for year in [2021, 2022, 2023, 2024]:
        pp = raw_root / f"play_by_play_{year}.parquet"
        cp = raw_root / f"pbp_participation_{year}.parquet"
        p = pd.read_parquet(pp)
        c = pd.read_parquet(cp).rename(columns={"nflverse_game_id": "game_id"})
        fields = ["game_id", "play_id", "offense_personnel", "defense_personnel", "defenders_in_box",
                  "number_of_pass_rushers", "route", "defense_man_zone_type", "defense_coverage_type"]
        s = join_unique(cohort(p), c[fields], ["game_id", "play_id"])
        fp = ftn_root / f"ftn_charting_{year}.parquet"
        for path in [pp, cp]:
            sources.append(file_record(path))
        if year >= 2022:
            f = pd.read_parquet(fp).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
            f["ftn_matched"] = True
            s = join_unique(s, f[["game_id", "play_id", "is_screen_pass", "n_blitzers", "n_pass_rushers",
                                    "n_defense_box", "is_rpo", "is_trick_play", "ftn_matched"]], ["game_id", "play_id"])
            sources.append(file_record(fp))
            sidecar = fp.with_suffix(".provenance.json")
            if sidecar.exists():
                sources[-1]["provenance"] = json.loads(sidecar.read_text())
        else:
            for name in ["is_screen_pass", "n_blitzers", "n_pass_rushers", "n_defense_box", "is_rpo", "is_trick_play"]:
                s[name] = np.nan
            s["ftn_matched"] = False
        s["ftn_matched"] = s.ftn_matched.eq(True)
        s = label(s)
        yearly[str(year)] = summarize(s)
        yearly[str(year)]["raw_rows"] = len(p)
        frames.append(s)
    combined = pd.concat(frames, ignore_index=True)
    result = {"years": yearly, "combined": summarize(combined), "sources": sources,
              "prevent_classifier": prevent_classifier(combined),
              "labels_archive": str(labels_output),
              "protocol": "Fixed rules; retrospective 2021-2024 feasibility. One shallow prevent-label diagnostic "
                          "trained on 2021, checked on 2022. No 2025, transition-model fitting, or causal validation.",
              "attribution": "FTN Data via nflverse; FTN charting CC-BY-SA-4.0. Other sources retain their upstream terms.",
              "code": [file_record(Path(__file__)), file_record(Path(__file__).parent / "explainable/presnap.py")]}
    columns = ["season", "game_id", "play_id", "play_type", "offense_action", "defense_action", "dropback",
               "box", "blocker_proxy", "box_surplus", "def_db", "rushers", "blitzers", "pressure_source",
               "defense_man_zone_type", "defense_coverage_type", "route", "is_screen_pass", "pass_length",
               "sack", "qb_scramble", "interception", "fumble_lost", "yardline_100", "heavy_box_unresolved"]
    labels_output.parent.mkdir(parents=True, exist_ok=True)
    combined[columns].to_parquet(labels_output, index=False)
    result["labels_archive_manifest"] = file_record(labels_output)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    examples = combined.loc[combined.defense_action.eq("prevent")]
    examples[columns + ["desc"]].to_csv(output / "prevent-examples.csv", index=False)
    report(result, output)
    return result


def report(result: dict, output: Path) -> None:
    total = result["combined"]
    lines = ["# Reduced playcall feasibility audit", "", result["protocol"], "",
             "## Verdict", "",
             ("**Partial feasibility, not a validated 5×5 action kernel.** Box commitment, charted pressure, "
             "and pass coverage are usable measured attributes. Full defensive packages on runs, intended short/long "
             "calls on sacks/scrambles, and comparable prevent identification across providers remain unresolved."), "",
             (f"Audited {total['rows']:,} eligible snaps; retained {total['turnover_rows_retained']:,} interception/lost-fumble "
             f"records. Both candidate actions are populated on {total['both_labeled']:,} "
             f"({total['both_fraction']:.1%}). This is not evidence that those labels are accurate intended calls."), "",
             "These counts measure candidate label availability, not label accuracy or causal action effects.", "",
             "| Season | Eligible snaps | Offense labeled | Defense labeled | Both labeled | Explicit prevent |",
             "|---|---:|---:|---:|---:|---:|"]
    for y, a in result["years"].items():
        lines.append(f"| {y} | {a['rows']:,} | {a['rows']-a['offense'].get('unknown',0):,} | "
                     f"{a['rows']-a['defense'].get('unknown',0):,} | {a['both_labeled']:,} | {a['prevent']['rows']} |")
    lines += ["", "## Matchup counts (all four seasons)", "", "Unknown labels are retained; not reassigned.", "",
              "| Offense | " + " | ".join(DEFENSE + ["unknown"]) + " |",
              "|---|" + "---:|" * 6]
    for o, row in result["combined"]["matchups"].items():
        lines.append("| " + o + " | " + " | ".join(str(row[d]) for d in DEFENSE + ["unknown"]) + " |")
    lines += ["", "## Prevent proxy checks", "", "Precision/recall are against source annotations, not film-reviewed truth.", "",
              "| Season | Fixed proxy | TP | FP | FN eligible | Prevent missing features | Precision | Recall all prevent |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for y in ["2021", "2022"]:
        for v in result["years"][y]["prevent_proxies"]:
            precision = f"{v['precision']:.1%}" if v['precision'] is not None else "n/a"
            recall = f"{v['recall_all_charted']:.1%}" if v['recall_all_charted'] is not None else "n/a"
            lines.append(f"| {y} | {v['rule']} | {v['tp']} | {v['fp']} | {v['fn']} | "
                         f"{v['prevent_excluded_missing']} | {precision} | {recall} |")
    lines += ["", ("The explicit prevent labels cover only executed throws in this sample: no run, sack, or scramble "
              "has an explicit prevent label. Their absence is not proof that prevent was not called. "
              "These diagnostics use 2021 and 2022 separately but are retrospective, not fresh independent testing."), "",
              "## FTN join and source agreement", "",
              ("FTN joins use game ID plus play ID with one-to-one assertions. The source parser validates integer "
              "counts; zero rushers is unavailable evidence, and values above 11 are rejected. "
              "Box comparisons below use observed values; disagreements do not establish which source is correct."), "",
              ("| Season | FTN matched / eligible | Box count disagreements | Heavy-box classification disagreements | "
              "Blitz with ≤4 rushers | ≥5 rushers with zero blitzers |"),
              "|---|---:|---:|---:|---:|---:|"]
    for y in ["2022", "2023", "2024"]:
        a = result["years"][y]
        q, d = a["quality"], a["pressure_disagreement"]
        lines.append(f"| {y} | {a['ftn_matches']:,} / {a['rows']:,} | {q['box_source_disagreements']:,} | "
                     f"{q['ftn_box_heavy_disagreement']:,} | {d['blitz_with_at_most_4_rushers']:,} | "
                     f"{d['5plus_rushers_zero_blitzers']:,} |")
    lines += ["", "## Designed-run evidence", "",
              "| Season | Designed runs | Charted blitz positives | Charted blitz zeros | Heavy-box evidence |",
              "|---|---:|---:|---:|---:|"]
    for y, a in result["years"].items():
        b = a["breakdown"]["run"]
        lines.append(f"| {y} | {b['rows']:,} | {b['blitz_positive']:,} | {b['blitz_zero']:,} | "
                     f"{b['heavy_box_evidence']:,} |")
    lines += ["", ("If run blitz zeros were trusted literally, the heavy-box runs in 2022–2024 could be assigned "
              "run-focused. This audit retains them as partial heavy-box evidence because a populated default "
              "does not establish absence of a called run blitz. Balanced versus prevent on remaining runs "
              "would still be unidentified."), "",
              "## Failed-dropback offensive labels", "",
              "| Season | Sacks | Sacks with unknown offensive call | Scrambles | Scrambles with unknown offensive call |",
              "|---|---:|---:|---:|---:|"]
    for y, a in result["years"].items():
        b, c = a["breakdown"]["sack"], a["breakdown"]["scramble"]
        lines.append(f"| {y} | {b['rows']:,} | {b['offense'].get('unknown',0):,} | {c['rows']:,} | "
                     f"{c['offense'].get('unknown',0):,} |")
    lines += ["", "## Interpretation and limits", "",
              "- No inferred prevent labels are assigned. Three fixed proxies are diagnostics, not selected classifiers.",
              "- Standard later-provider coverage labels do not certify absence of prevent; prevent coverage is not comparable across eras.",
              "- Run-focused is a heavy-box proxy, not verified intent. Positive pressure outranks heavy box; prevent outranks both.",
              "- Run blitz zeros are not treated as negative evidence. Heavy-box runs retain partial evidence but lack complete defensive packages.",
              "- Short/long categories are executed-throw proxies; missing intended calls on sacks/scrambles remain unknown unless a screen is charted.",
              "- Screen flags on failed plays must be checked for provider defaults before interpreting absence as a called non-screen.",
              "- Coverage/rush/route charting is retrospective. Neither successful joins nor populated fields prove controllable intended calls.",
              "- Box threshold is OL+TE+1; OL+TE+0 and OL+TE+2 counts are retained as sensitivity checks in audit.json.",
              "- No labels depend on yards gained, completion, sack outcome, score or time. Run/dropback family uses source action flags.",
              "- Turnovers remain included. Penalty-flagged records and excluded special plays are omitted; no enforced yardage is modeled.",
              "- No fitted transition model, out-of-sample predictive assessment, or independent film adjudication is claimed.",
              "", "## Reproduce", "", "```sh",
              "uv run python scripts/mdp_optimized/audit_playcalls.py --download-ftn --raw-root /path/to/data/raw", "```", "",
              "The source manifest hashes the input files and label code. Downloads keep provenance sidecars.", "",
              (f"Full per-play labels (local ignored artifact): `{result['labels_archive']}`. "
              "All 164 explicit prevent examples, including source descriptions, are in `prevent-examples.csv`."), "",
              result["attribution"], ""]
    diagnostic = result["prevent_classifier"]
    lines += ["", "## Fixed prevent classifier diagnostic", "",
              ("A depth-3 decision tree, minimum leaf 20, seed 42, trained on 2021 complete cases and checked on 2022. "
              "Inputs are box count, rusher count, defensive-back count, OL+TE count. No outcomes, clock, score, "
              "coverage-label or missingness predictors. No tuning on 2022."), "",
              "| Fixed threshold | True positives | False positives | Precision | Recall all 2022 prevent |",
              "|---|---:|---:|---:|---:|"]
    for v in diagnostic["thresholds"]:
        precision = f"{v['precision']:.1%}" if v['precision'] is not None else "n/a"
        lines.append(f"| {v['threshold']} | {v['tp']} | {v['fp']} | {precision} | {v['recall_all_charted']:.1%} |")
    lines += ["", (f"Training: {diagnostic['training_rows']:,} records, {diagnostic['training_prevent']} prevent. "
              f"Check: {diagnostic['check_rows']:,} records, {diagnostic['check_prevent']} prevent. "
              f"Average precision {diagnostic['average_precision']:.3f}; check prevalence {diagnostic['check_prevalence']:.3%}."), "",
              "```text", diagnostic["tree"].rstrip(), "```", "",
              ("Leaf scores are training proportions, not calibrated probabilities. Predictive signal against old-provider "
              "annotations does not establish later-provider accuracy, run coverage, or film truth."), ""]
    (output / "results.md").write_text("\n".join(lines))
    # Compact inline chart; no external assets, libraries or server.
    bars = []
    for y, a in result["years"].items():
        pct = 100 * a["both_fraction"]
        bars.append(f'<div class="row"><span>{y}</span><div class="track"><div class="bar" '
                    f'style="width:{pct:.2f}%"></div></div><b>{pct:.1f}%</b></div>')
    html = '<!doctype html><html><head><meta charset="utf-8"><style>' \
           'body{font-family:var(--font-sans);color:var(--foreground);margin:0}' \
           'h3{font-size:17px;margin:8px 0}p{font-size:13px;color:var(--muted-foreground)}' \
           '.row{display:grid;grid-template-columns:45px 1fr 55px;gap:10px;align-items:center;margin:12px 0}' \
           '.track{height:18px;background:var(--secondary);border-radius:4px;overflow:hidden}' \
           '.bar{height:18px;background:var(--chart-1)}b{font-size:13px}' \
           '</style></head><body><h3>Snaps with both candidate action labels</h3>' \
           '<p>Ordinary nonpenalty run/dropback plays. Populated labels include proxies; this is availability, not accuracy.</p>' \
           + ''.join(bars) + '<p>Unlabeled plays remain unknown. Prevent has explicit labels only in 2021–2022; ' \
           'later seasons cannot establish comparable prevent coverage.</p></body></html>'
    (output / "coverage.html").write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--ftn-root", type=Path, default=Path("data/playcall-audit/raw"))
    parser.add_argument("--output", type=Path, default=Path("reports/playcall-feasibility"))
    parser.add_argument("--labels-output", type=Path, default=Path("data/playcall-audit/labels.parquet"))
    args = parser.parse_args()
    result = audit(args.raw_root, args.ftn_root, args.output, args.labels_output)
    print(json.dumps({y: {k: a[k] for k in ["rows", "both_labeled", "defense"]}
                      for y, a in result["years"].items()}, indent=2))


if __name__ == "__main__":
    main()
