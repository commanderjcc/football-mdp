"""Evaluate the issue #19 labeling alternatives on the held-out 2022 weeks against tracked receiver depth."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.offensive_actions import bdb_route_formation_classifier as classifier
from football_transition.mdp_optimized.offensive_actions import bdb_route_typical_depth as typical
from football_transition.mdp_optimized.offensive_actions import bdb_run_concept as run_concept
from football_transition.mdp_optimized.offensive_actions import bdb_tracking_receiver_depth as tracked
from football_transition.mdp_optimized.offensive_actions import bdb_tracking_skill_player_depth as skill
from football_transition.mdp_optimized.offensive_actions import post_snap_rpo

base = run_path(str(Path(__file__).with_name("audit_offensive_actions.py")))
KEYS = base["KEYS"]
DEVELOPMENT, HOLDOUT = base["DEVELOPMENT"], base["HOLDOUT"]
count_values, game_intervals, rank_auc = base["count_values"], base["game_intervals"], base["rank_auc"]
balanced_accuracy, THRESHOLD_GRID = base["balanced_accuracy"], base["THRESHOLD_GRID"]


def week_depths(path: Path, plays: pd.DataFrame, runners: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """Route-runner and skill-player depth at the tracked time point of each dropback, from one tracking read."""
    dropbacks = plays.loc[plays.outcome.isin(["throw", "sack", "scramble"]), KEYS + ["outcome", "possessionTeam"]]
    tracking = pd.read_parquet(
        path, columns=KEYS + ["nflId", "frameId", "frameType", "club", "playDirection", "x", "event"],
        filters=[("frameType", "in", ["SNAP", "AFTER_SNAP"])],
    ).merge(dropbacks[KEYS + ["possessionTeam"]], on=KEYS)
    points = tracked.depth_time_points(
        tracking.loc[tracking.club.eq("football")], dropbacks, tracked.NO_THROW_CAP_FRAMES,
    )
    offense = tracking.loc[tracking.club.eq(tracking.possessionTeam)]
    route = tracked.route_runner_depths(offense.merge(runners, on=KEYS + ["nflId"]), points)
    skilled = skill.skill_player_depths(offense, positions, points)[KEYS + ["runners", "mean_depth"]]
    return route.merge(
        skilled.rename(columns={"runners": "skill_players", "mean_depth": "skill_mean_depth"}), on=KEYS, validate="1:1",
    )


def best_cut(score: pd.Series, deep: pd.Series, grid: np.ndarray) -> tuple[float, float]:
    """The smallest cut maximizing balanced accuracy of ``score >= cut`` against deep throws."""
    known = score.notna()
    scores = [balanced_accuracy(deep[known], score[known].ge(cut)) for cut in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])


def depth_label(score: pd.Series, cut: float) -> pd.Series:
    return pd.Series(np.where(score.isna(), None, np.where(score.ge(cut), "long_pass", "short_pass")), index=score.index)


def method_scores(rows: pd.DataFrame, label: str, truth: pd.Series) -> dict:
    called = rows[label]
    assigned = called.notna()
    deep = truth.eq("long_pass")
    return {
        "assigned": int(assigned.sum()), "correct": int(called.eq(truth).sum()),
        "deep_called_long": int(called[deep].eq("long_pass").sum()),
        "short_called_short": int(called[~deep].eq("short_pass").sum()),
        "balanced_accuracy_on_assigned": balanced_accuracy(deep[assigned], called[assigned].eq("long_pass"))
        if assigned.any() else None,
    }


PASS_METHODS = ["tracked", "typical_mean", "typical_max", "classifier", "concept", "always_short"]


def throw_comparison(throws: pd.DataFrame) -> dict:
    rows = throws.assign(always_short="short_pass", one=1)
    nflverse = pd.Series(np.where(rows.deep, "long_pass", "short_pass"), index=rows.index)
    for method in PASS_METHODS[1:]:
        rows[f"{method}_minus_tracked"] = rows[method].eq(nflverse).astype(int) - rows.tracked.eq(nflverse).astype(int)
    measured = rows.loc[rows.tracked.notna()]
    return {
        "throws": len(rows), "games": int(rows.gameId.nunique()), "deep": int(rows.deep.sum()),
        "vs_nflverse": {method: method_scores(rows, method, nflverse) for method in PASS_METHODS},
        "minus_tracked_95ci": game_intervals(rows, {
            f"{method}_minus_tracked": (f"{method}_minus_tracked", "one") for method in PASS_METHODS[1:]
        }),
        "auc_vs_nflverse": {
            name: rank_auc(rows.loc[rows[column].notna(), column], rows.deep[rows[column].notna()])
            for name, column in [("tracked_mean_depth", "mean_depth"), ("typical_mean", "typical_mean_score"),
                                 ("typical_max", "typical_max_score"), ("classifier", "p_long")]
        },
        "classifier_mean_p_long": float(rows.p_long.mean()), "deep_share": float(rows.deep.mean()),
        "agreement_with_tracked": {
            method: {"both_assigned": int((measured[method].notna()).sum()),
                     "agree": int(measured[method].eq(measured.tracked).sum())}
            for method in PASS_METHODS[1:]
        },
    }


def sack_comparison(sacks: pd.DataFrame) -> dict:
    measured = sacks.loc[sacks.tracked.notna()]
    return {
        "sacks": len(sacks), "tracked": count_values(sacks.tracked),
        "labels": {method: count_values(sacks[method]) for method in PASS_METHODS[1:-1]},
        "agreement_with_tracked": {
            method: {"both_assigned": int(measured[method].notna().sum()),
                     "agree": int(measured[method].eq(measured.tracked).sum())}
            for method in PASS_METHODS[1:-1]
        },
        "classifier_mean_p_long": float(sacks.p_long.mean()), "classifier_expected_long": float(sacks.p_long.sum()),
        "classifier_mean_p_long_by_tracked": {
            label: float(rows.p_long.mean()) for label, rows in measured.groupby("tracked")
        },
    }


def run_comparison(runs: pd.DataFrame) -> dict:
    runs = runs.copy()
    runs["gap_rule"] = np.select(
        [runs.run_location.eq("middle") | runs.run_gap.eq("guard"), runs.run_gap.isin(["tackle", "end"])],
        ["interior_run", "outside_run"], default=None,
    )
    runs["run_concept"] = runs.run_concept.fillna("unknown")
    concept_known = runs.loc[runs.run_concept.ne("unknown")]
    out = {
        "runs": len(runs), "concept_labels": count_values(runs.run_concept.replace("unknown", None)),
        "location_labels": count_values(runs.concept),
        "location_by_pff_concept": {
            str(name): count_values(group.concept) for name, group in runs.groupby(runs.pff_runConceptPrimary.fillna("missing"))
        },
    }
    for other, column in [("bdb_location", "concept"), ("nflverse_gap", "gap_rule")]:
        both = concept_known.loc[concept_known[column].notna()].assign(
            agree=lambda rows, column=column: rows.run_concept.eq(rows[column]).astype(int), one=1,
        )
        out[f"concept_vs_{other}"] = {
            "plays": len(both), "agree": int(both.agree.sum()),
            "agree_95ci": game_intervals(both, {"agree": ("agree", "one")})["agree"],
        }
    location_gap = runs.loc[runs.concept.notna() & runs.gap_rule.notna()]
    out["location_vs_nflverse_gap"] = {
        "plays": len(location_gap), "agree": int(location_gap.concept.eq(location_gap.gap_rule).sum()),
    }
    return out


def rpo_summary(rpos: pd.DataFrame) -> dict:
    throws = rpos.loc[rpos.outcome.eq("throw") & rpos.pass_length.notna() & ~rpos.charted_screen]
    truth = pd.Series(np.where(throws.pass_length.eq("deep"), "long_pass", "short_pass"), index=throws.index)
    return {
        "plays": len(rpos), "flag_kept": int(rpos.rpo_flag.sum()),
        "post_snap": count_values(rpos.post_snap),
        "post_snap_by_outcome": {name: count_values(group.post_snap) for name, group in rpos.groupby("outcome")},
        "post_snap_evidence": count_values(rpos.post_snap_evidence),
        "non_screen_throws_vs_nflverse": {
            "throws": len(throws), "deep": int(truth.eq("long_pass").sum()),
            "tracked": method_scores(throws.assign(label=throws.post_snap), "label", truth),
        },
    }


def scramble_summary(development: pd.DataFrame, holdout: pd.DataFrame) -> dict:
    def proxy_agreement(rows: pd.DataFrame) -> dict:
        both = rows.loc[rows.outcome.isin(["throw", "sack"]) & rows.mean_depth.notna() & rows.skill_mean_depth.notna()]
        same = both.mean_depth.ge(tracked.LONG_DEPTH_YARDS).eq(both.skill_mean_depth.ge(tracked.LONG_DEPTH_YARDS))
        return {"plays": len(both), "agree": int(same.sum()),
                "sacks": int(both.outcome.eq("sack").sum()), "sack_agree": int(same[both.outcome.eq("sack")].sum())}

    scrambles = holdout.loc[holdout.outcome.eq("scramble")]
    return {
        "development_proxy_vs_route_runners": proxy_agreement(development),
        "holdout_proxy_vs_route_runners": proxy_agreement(holdout),
        "holdout_scrambles": len(scrambles),
        "holdout_labels": count_values(scrambles.scramble_label),
        "holdout_labels_by_source": {
            name: count_values(group.scramble_label) for name, group in scrambles.groupby(scrambles.source.fillna("missing"))
        },
    }


def load_extra(paths: dict[str, Path], plays: pd.DataFrame) -> pd.DataFrame:
    extra = pd.read_csv(
        paths["plays.csv"], usecols=KEYS + ["pff_runConceptPrimary", "offenseFormation", "receiverAlignment"],
    )
    player_play = pd.read_csv(paths["player_play.csv"], usecols=KEYS + ["wasTargettedReceiver", "routeRan"])
    targets = player_play.loc[player_play.wasTargettedReceiver.eq(1)]
    if targets.duplicated(KEYS).any():
        raise ValueError("More than one targeted receiver on a play")
    targets = targets[KEYS + ["routeRan"]].rename(columns={"routeRan": "target_route"})
    return plays.merge(extra, on=KEYS, validate="1:1").merge(targets, on=KEYS, how="left", validate="1:1")


def prepare(paths: dict[str, Path]) -> pd.DataFrame:
    """Labeled plays with tracked depths for every week."""
    plays, players, runners, _ = base["load_plays"](paths)
    plays = base["apply_labels"](plays)
    plays["outcome"] = base["outcome_strata"](plays)
    plays = load_extra(paths, plays)
    depths = pd.concat([
        week_depths(paths[f"tracking_week_{week}.parquet"], plays.loc[plays.week.eq(week)], runners, players)
        for week in DEVELOPMENT + HOLDOUT
    ], ignore_index=True)
    return base["attach_depths"](plays, depths, tracked.LONG_DEPTH_YARDS)


def audit(plays: pd.DataFrame) -> dict:
    plays = plays.copy()
    development = plays.loc[plays.week.isin(DEVELOPMENT)]
    dev_throws = base["depth_scoring_throws"](development)

    # (a) Typical route depth from development targeted throws.
    route_depths = typical.typical_route_depths(
        development.loc[development.outcome.eq("throw")].rename(columns={"target_route": "routeRan"}),
    )
    scores = [typical.route_depth_scores(routes, route_depths) for routes in plays.routes]
    plays["typical_mean_score"] = [mean for mean, _ in scores]
    plays["typical_max_score"] = [peak for _, peak in scores]
    fits = {}
    for name in ("typical_mean", "typical_max"):
        cut, accuracy = best_cut(plays.loc[dev_throws.index, f"{name}_score"], dev_throws.deep, THRESHOLD_GRID)
        fits[name] = {"threshold_yards": cut, "development_balanced_accuracy": accuracy}

    # (b) Route set plus formation classifier, fit on development throws.
    features = [
        classifier.play_features(routes, formation, alignment)
        for routes, formation, alignment in plays[["routes", "offenseFormation", "receiverAlignment"]].itertuples(
            index=False, name=None,
        )
    ]
    plays["features"] = features
    model = classifier.fit_long_classifier(plays.loc[dev_throws.index, "features"].tolist(), dev_throws.deep)
    plays["p_long"] = classifier.long_probability(model, features)
    cut, accuracy = best_cut(plays.loc[dev_throws.index, "p_long"], dev_throws.deep, np.round(np.arange(0, 1.001, 0.01), 2))
    fits["classifier"] = {"threshold_p_long": cut, "development_balanced_accuracy": accuracy,
                          "development_auc": rank_auc(plays.loc[dev_throws.index, "p_long"], dev_throws.deep)}

    no_routes = plays.routes.map(len).eq(0)
    for name in ("typical_mean", "typical_max"):
        plays[name] = depth_label(plays[f"{name}_score"], fits[name]["threshold_yards"])
    plays["classifier"] = depth_label(plays.p_long.where(~no_routes), fits["classifier"]["threshold_p_long"])

    # (c) Designed run concept.
    plays["run_concept"] = plays.pff_runConceptPrimary.map(run_concept.label_run_concept)

    # (d) RPOs by post-snap result, and (e) scrambles by skill-player depth.
    post = [
        post_snap_rpo.label_offensive_action(
            family, run_location=location, screen_charted=screen, run_pass_option=rpo, mean_depth=depth,
        )
        for family, location, screen, rpo, depth in plays[
            ["family", "rushLocationType", "charted_screen", "conditional", "mean_depth"]
        ].itertuples(index=False, name=None)
    ]
    plays["post_snap"] = [label.action for label in post]
    plays["post_snap_evidence"] = [label.evidence for label in post]
    plays["rpo_flag"] = [label.run_pass_option for label in post]
    plays["scramble_label"] = depth_label(plays.skill_mean_depth.astype(float), tracked.LONG_DEPTH_YARDS)

    development = plays.loc[plays.week.isin(DEVELOPMENT)]
    holdout = plays.loc[plays.week.isin(HOLDOUT)]
    pass_rows = holdout.loc[~holdout.conditional & ~holdout.charted_screen]
    return {
        "development_fits": fits,
        "typical_route_depths": dict(sorted(route_depths.items())),
        "holdout_throws": throw_comparison(base["depth_scoring_throws"](holdout)),
        "holdout_sacks": sack_comparison(pass_rows.loc[pass_rows.outcome.eq("sack")]),
        "holdout_runs": run_comparison(holdout.loc[holdout.family.eq("run") & ~holdout.conditional]),
        "holdout_rpos": rpo_summary(holdout.loc[holdout.conditional]),
        "scrambles": scramble_summary(development.loc[~development.conditional], holdout.loc[~holdout.conditional]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--pbp", type=Path, required=True, help="Pinned nflverse play_by_play_2022.parquet")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON output")
    args = parser.parse_args()
    summary = audit(prepare(base["checked_inputs"](args.raw_root, args.pbp)))
    args.output.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
