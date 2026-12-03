import math
from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest

from football_transition.mdp_optimized.offensive_actions import bdb_route_formation_classifier as classifier
from football_transition.mdp_optimized.offensive_actions import bdb_route_typical_depth as typical
from football_transition.mdp_optimized.offensive_actions import bdb_run_concept as run_concept
from football_transition.mdp_optimized.offensive_actions import bdb_tracking_skill_player_depth as skill
from football_transition.mdp_optimized.offensive_actions import post_snap_rpo


def test_typical_route_depth_uses_target_medians_and_scores_all_routes():
    targets = pd.DataFrame({"routeRan": ["GO", "GO", "GO", "FLAT", "FLAT", None, "HITCH"],
                            "air_yards": [20, 30, 22, 0, 2, 40, None]})
    depths = typical.typical_route_depths(targets)
    assert depths == {"GO": 22.0, "FLAT": 1.0}
    assert typical.route_depth_scores(["GO", "FLAT", "FLAT", "UNKNOWN"], depths) == (8.0, 22.0)
    assert all(math.isnan(score) for score in typical.route_depth_scores(["HITCH"], depths))


def test_classifier_features_and_probability():
    features = classifier.play_features(["GO", "GO", "FLAT"], "SHOTGUN", None)
    assert features == {"route=GO": 2.0, "route=FLAT": 1.0, "formation=SHOTGUN": 1.0}
    rows = [classifier.play_features(["GO", "POST"], "SHOTGUN", "2x2")] * 20 + [
        classifier.play_features(["FLAT", "HITCH"], "SINGLEBACK", "3x1")] * 20
    model = classifier.fit_long_classifier(rows, [True] * 18 + [False] * 2 + [False] * 18 + [True] * 2)
    deep, quick = classifier.long_probability(model, [rows[0], rows[-1]])
    assert deep > 0.5 > quick


@pytest.mark.parametrize(
    ("concept", "expected"),
    [("INSIDE ZONE", "interior"), ("COUNTER", "interior"), ("OUTSIDE ZONE", "outside"),
     ("TRICK", "outside"), ("MAN", None), ("PULL LEAD", None), (None, None), (float("nan"), None)],
)
def test_run_concept_mapping(concept, expected):
    assert run_concept.label_run_concept(concept) == expected


def test_post_snap_rpo_labels_result_and_keeps_flag():
    run = post_snap_rpo.label_offensive_action("run", run_location="INSIDE_LEFT", run_pass_option=True)
    throw = post_snap_rpo.label_offensive_action("dropback", mean_depth=4.0, run_pass_option=True)
    screen = post_snap_rpo.label_offensive_action("dropback", screen_charted=True, run_pass_option=True)
    assert (run.action, run.run_direction, run.run_pass_option) == ("run", "interior", True)
    assert post_snap_rpo.label_offensive_action("run", run_pass_option=True).action == "run"
    assert (throw.action, throw.evidence, throw.run_pass_option) == ("short_pass", "tracked_depth", True)
    assert screen.action == "screen"
    assert post_snap_rpo.label_offensive_action("dropback", mean_depth=12.0).run_pass_option is False


def test_skill_player_depth_keeps_skill_positions_only():
    points = pd.DataFrame({"gameId": [1], "playId": [1], "frame": [20], "line": [50.0], "sign": [-1]})
    players = pd.DataFrame({"gameId": 1, "playId": 1, "nflId": [1, 2, 3], "frameId": 20, "x": [40.0, 46.0, 49.0]})
    positions = pd.DataFrame({"nflId": [1, 2, 3], "position": ["WR", "RB", "T"]})
    depths = skill.skill_player_depths(players, positions, points)
    assert depths[["runners", "mean_depth", "max_depth"]].iloc[0].tolist() == [2, 7.0, 10.0]


def test_best_cut_prefers_smallest_tie():
    script = run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "mdp_optimized"
                          / "audit_offensive_action_alternatives.py"))
    score = pd.Series([1.0, 2.0, 8.0, 9.0, None])
    deep = pd.Series([False, False, True, True, True])
    assert script["best_cut"](score, deep, script["THRESHOLD_GRID"]) == (2.1, 1.0)
