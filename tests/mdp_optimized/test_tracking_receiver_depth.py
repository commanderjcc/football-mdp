import math

import pandas as pd
import pytest

from football_transition.mdp_optimized.offensive_actions import bdb_tracking_receiver_depth as tracked


def ball_rows(play, direction, positions, events):
    """Football rows starting at the snap frame 10; ``positions`` are x by frame offset."""
    rows = []
    for offset, x in enumerate(positions):
        rows.append({
            "gameId": 1, "playId": play, "frameId": 10 + offset, "frameType": "SNAP" if offset == 0 else "AFTER_SNAP",
            "playDirection": direction, "x": x, "event": events.get(offset),
        })
    return rows


def test_time_points_use_crossing_arrival_event_or_cap():
    ball = pd.DataFrame(
        # 1: crosses at offset 4 (x 50 → 51 moving right).
        ball_rows(1, "right", [50, 47, 46, 47, 51, 60], {2: "pass_forward", 5: "pass_arrived"})
        # 2: moving left, never crosses before arrival at offset 3.
        + ball_rows(2, "left", [50, 53, 53, 52, 49], {1: "pass_forward", 3: "pass_outcome_caught"})
        # 3: sack at offset 2, before the cap of 3 frames.
        + ball_rows(3, "right", [50, 46, 45, 45], {2: "qb_sack"})
        # 4: scramble starting after the cap.
        + ball_rows(4, "right", [50, 46, 45, 45, 47, 52], {5: "run"})
        # 5: a throw without a release marker has no time point.
        + ball_rows(5, "right", [50, 46, 60], {2: "pass_arrived"})
    )
    outcomes = pd.DataFrame({"gameId": 1, "playId": [1, 2, 3, 4, 5],
                             "outcome": ["throw", "throw", "sack", "scramble", "throw"]})
    points = tracked.depth_time_points(ball, outcomes, cap_frames=3).set_index("playId")
    assert points.frame.to_dict() == {1: 14, 2: 13, 3: 12, 4: 13}
    assert points.source.to_dict() == {
        1: "ball_crossing", 2: "arrival_behind_line", 3: "event_before_cap", 4: "cap",
    }
    assert points.sign.to_dict() == {1: 1, 2: -1, 3: 1, 4: 1}


def test_route_runner_depth_is_measured_past_the_line_at_the_time_point():
    points = pd.DataFrame({"gameId": [1, 1], "playId": [1, 2], "frame": [14, 13], "line": [50.0, 50.0],
                           "sign": [1, -1]})
    players = pd.DataFrame({
        "gameId": 1, "playId": [1, 1, 1, 2],
        "nflId": [7, 8, 7, 9], "frameId": [14, 14, 13, 12], "x": [62.0, 54.0, 0.0, 40.0],
    })
    depths = tracked.route_runner_depths(players, points).set_index("playId")
    assert depths.loc[1, ["runners", "mean_depth", "max_depth"]].tolist() == [2, 8.0, 12.0]
    assert depths.loc[2, "runners"] == 0 and math.isnan(depths.loc[2, "mean_depth"])


@pytest.mark.parametrize(
    ("kwargs", "action", "evidence"),
    [
        ({"mean_depth": 8.6}, "long_pass", "tracked_depth"),
        ({"mean_depth": 8.59}, "short_pass", "tracked_depth"),
        ({"mean_depth": None}, None, "missing_tracked_depth"),
        ({"mean_depth": float("nan")}, None, "missing_tracked_depth"),
        ({"mean_depth": 20.0, "screen_charted": True}, "screen", "ftn_screen"),
        ({"mean_depth": 20.0, "run_pass_option": True}, None, "conditional_call"),
    ],
)
def test_dropback_label_order(kwargs, action, evidence):
    label = tracked.label_offensive_action("dropback", **kwargs)
    assert (label.action, label.evidence) == (action, evidence)


def test_runs_keep_charted_location():
    charted = tracked.label_offensive_action("run", run_location="OUTSIDE_LEFT")
    assert (charted.action, charted.run_direction) == ("run", "outside")
    missing = tracked.label_offensive_action("run")
    assert (missing.action, missing.run_direction, missing.evidence) == ("run", None, "missing_run_location")
