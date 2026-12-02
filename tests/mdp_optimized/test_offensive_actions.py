from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest

from football_transition.mdp_optimized.offensive_actions.bdb_route_rules import label_offensive_action


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("INSIDE_LEFT", "interior_run"),
        ("INSIDE_RIGHT", "interior_run"),
        ("OUTSIDE_LEFT", "outside_run"),
        ("OUTSIDE_RIGHT", "outside_run"),
        ("UNKNOWN", None),
        (None, None),
    ],
)
def test_run_label_uses_charted_location(location, expected):
    label = label_offensive_action("run", run_location=location)
    assert label.baseline == label.concept == expected


def test_screen_requires_confirmation_and_conditional_call_is_unknown():
    routes = ["SCREEN", "GO", "POST"]
    assert label_offensive_action("dropback", routes=routes, screen_charted=True).concept == "screen"
    assert label_offensive_action("dropback", routes=routes).evidence == "unconfirmed_screen"
    assert label_offensive_action("dropback", screen_charted=True, run_pass_option=True).concept is None
    assert label_offensive_action("run", run_location="INSIDE_LEFT", run_pass_option=True).concept is None


@pytest.mark.parametrize(
    ("routes", "baseline", "concept", "evidence"),
    [
        (["GO", "FLAT", "FLAT"], "long_pass", "short_pass", "quick_concept"),
        (["HITCH", "GO", "POST"], "long_pass", "long_pass", "vertical_concept"),
        (["GO", "FLAT"], "long_pass", None, "ambiguous_depth"),
        (["CROSS", "IN"], "short_pass", None, "ambiguous_depth"),
        (["HITCH", "UNRECOGNIZED"], None, None, "insufficient_routes"),
        ([], None, None, "insufficient_routes"),
    ],
)
def test_route_multiset_is_order_independent_and_can_abstain(routes, baseline, concept, evidence):
    label = label_offensive_action("dropback", routes=reversed(routes))
    assert (label.baseline, label.concept, label.evidence) == (baseline, concept, evidence)
    assert label == label_offensive_action("dropback", routes=routes)


@pytest.fixture(scope="module")
def audit_script():
    repo = Path(__file__).resolve().parents[2]
    return run_path(str(repo / "scripts" / "mdp_optimized" / "audit_offensive_actions.py"))


def test_audit_label_projection_ignores_outcomes_and_target(audit_script):
    plays = pd.DataFrame({
        "isDropback": [True, True, True],
        "pff_runPassOption": [0, 0, 0],
        "is_rpo": [False, False, False],
        "is_screen_pass": [False, False, False],
        "rushLocationType": [None, None, None],
        "routes": [("GO", "FLAT", "SLANT")] * 3,
        "passResult": ["C", "S", "R"],
        "qb_scramble": [0, 0, 1],
        "sack": [0, 1, 0],
        "yards_gained": [18, -9, 4],
        "air_yards": [20, None, None],
        "interception": [0, 0, 1],
        "fumble_lost": [0, 1, 0],
        "receiver_player_id": ["00-0000001", None, None],
    })
    labeled = audit_script["apply_labels"](plays)
    assert labeled.concept.tolist() == ["short_pass"] * 3
    assert labeled.baseline.tolist() == ["long_pass"] * 3
    assert audit_script["outcome_strata"](labeled).tolist() == ["throw", "sack", "scramble"]


def test_tracking_reference_excludes_windows_at_or_after_terminal_event(tmp_path, audit_script):
    rows = []
    snap = 7
    for play, events in {
        1: [(25, "pass_forward")],
        2: [(24, "pass_forward")],
        3: [(20, "fumble"), (27, "qb_sack")],
        4: [(26, "qb_sack")],
    }.items():
        direction = "left" if play == 4 else "right"
        sign = -1 if direction == "left" else 1
        origin = {
            "gameId": 100, "playId": play, "frameId": snap, "frameType": "SNAP",
            "club": "football", "playDirection": direction, "x": 50.0, "y": 25.0, "nflId": None,
            "event": "ball_snap",
        }
        rows.append(origin)
        for offset, event in events:
            rows.append({**origin, "frameId": snap + offset, "frameType": "AFTER_SNAP", "event": event})
        for player in (11, 12):
            start = {**origin, "nflId": player, "club": "OFF", "event": None}
            rows.append(start)
            rows.append({
                **start, "frameId": snap + 24, "frameType": "AFTER_SNAP", "x": 50 + 13 * sign,
            })
    path = tmp_path / "tracking.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    plays = pd.DataFrame({
        "gameId": [100] * 4, "playId": [1, 2, 3, 4], "possessionTeam": ["OFF"] * 4,
        "outcome": ["throw", "throw", "sack", "sack"],
    })
    players = pd.DataFrame({"nflId": [11, 12], "position": ["WR", "TE"]})
    movement = audit_script["tracking_windows"](path, plays, players)
    scored = audit_script["movement_reference"](movement)
    assert scored.set_index("playId").reference.to_dict() == {1: "long_pass", 4: "long_pass"}
