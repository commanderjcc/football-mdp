import pandas as pd
import pytest

from football_transition.mdp_optimized.defensive_actions.bdb_tracking_rushers import (
    defender_gaps,
    rush_counts,
    settle_with_tracking,
)

PLAY = {"old_game_id": "g", "play_id": 1}


def _tracking(direction: str, defenders: dict[int, list[float]], *, drop: int | None = None) -> pd.DataFrame:
    """Ball at x=50, two linemen at the line, defenders moving along given x paths at y=20."""
    def x(value: float) -> float:
        return 120 - value if direction == "left" else value

    rows = []
    for frame in range(1, 13):
        k = frame - 1
        frame_type = "SNAP" if k == 0 else "AFTER_SNAP"
        common = {**PLAY, "frameId": frame, "frameType": frame_type, "playDirection": direction}
        rows.append({**common, "nflId": None, "club": "football", "x": x(50), "y": 20})
        for nfl_id, lineman_y in [(100, 0.0), (101, 40.0)]:
            rows.append({**common, "nflId": nfl_id, "club": "O", "x": x(49), "y": lineman_y})
        for nfl_id, path in defenders.items():
            if nfl_id == drop and k == 5:
                continue
            rows.append({**common, "nflId": nfl_id, "club": "D", "x": x(path[min(k, len(path) - 1)]), "y": 20})
    # A pre-snap frame must not count toward the window.
    rows.append({**PLAY, "frameId": 0, "frameType": "BEFORE_SNAP", "playDirection": direction,
                 "nflId": 1, "club": "D", "x": x(50), "y": 20})
    return pd.DataFrame(rows)


PLAYS = pd.DataFrame([{**PLAY, "defensiveTeam": "D", "possessionTeam": "O"}])
# Defender 1 reaches the line; 2 stays a yard off; 3-11 drop deep.
PATHS = {1: [51, 50.8, 50.4], 2: [51, 51, 51], **{n: [55, 58] for n in range(3, 12)}}


def test_gaps_flip_direction_and_ignore_pre_snap_frames():
    for direction in ("right", "left"):
        gaps = defender_gaps(_tracking(direction, PATHS), PLAYS, {100, 101}).set_index("nflId")
        assert gaps.loc[1, "los_gap"] == pytest.approx(0.4)
        assert gaps.loc[2, "los_gap"] == pytest.approx(1.0)
        assert gaps.complete.all()
        counts = rush_counts(gaps.reset_index(), los_yards=0.5, lineman_yards=1.5)
        assert counts.tracking_rushers.tolist() == [1]


def test_lineman_gap_counts_a_defender_held_off_the_line():
    linemen_near = _tracking("right", PATHS)
    linemen_near.loc[linemen_near.nflId.eq(100), "y"] = 20
    gaps = defender_gaps(linemen_near, PLAYS, {100, 101})
    # Defender 2 never reaches the line but is within 2 yards of a lineman.
    assert rush_counts(gaps, los_yards=0.5, lineman_yards=2.0).tracking_rushers.tolist() == [2]
    assert rush_counts(gaps, los_yards=0.5, lineman_yards=1.5).tracking_rushers.tolist() == [1]


def test_counts_stay_unknown_without_eleven_complete_defenders():
    missing_frame = defender_gaps(_tracking("right", PATHS, drop=3), PLAYS, {100, 101})
    assert pd.isna(rush_counts(missing_frame, 0.5, 1.5).tracking_rushers.iloc[0])
    ten = {n: path for n, path in PATHS.items() if n != 11}
    assert pd.isna(rush_counts(defender_gaps(_tracking("right", ten), PLAYS, {100, 101}), 0.5, 1.5)
                   .tracking_rushers.iloc[0])
    no_linemen = defender_gaps(_tracking("right", PATHS), PLAYS, set())
    assert pd.isna(rush_counts(no_linemen, 0.5, 1.5).tracking_rushers.iloc[0])


def test_bdb_flags_decide_and_tracking_only_fills_unknowns():
    evidence = pd.DataFrame({
        "old_game_id": ["g"] * 4, "play_id": [1, 2, 3, 4],
        "bdb_extra_rushers": pd.array([False, pd.NA, pd.NA, pd.NA], dtype="boolean"),
        "heavy_box": pd.array([False] * 4, dtype="boolean"),
        "bdb_prevent": pd.array([False] * 4, dtype="boolean"),
        "bdb_family": pd.array(["zone"] * 4, dtype="string"),
        "defensive_action": pd.array(["balanced_zone", pd.NA, pd.NA, pd.NA], dtype="string"),
    })
    counts = pd.DataFrame({
        "old_game_id": ["g"] * 4, "play_id": [1, 2, 3, 4],
        "tracking_rushers": pd.array([6, 5, 4, pd.NA], dtype="Int64"),
    })
    settled = settle_with_tracking(evidence, counts)
    assert settled.defensive_action.fillna("unknown").tolist() == [
        "balanced_zone", "aggressive", "balanced_zone", "unknown",
    ]
    assert settled.chart_defensive_action.fillna("unknown").tolist() == [
        "balanced_zone", "unknown", "unknown", "unknown",
    ]

    runs = evidence.assign(
        stratum="run",
        bdb_extra_rushers=pd.array([True, pd.NA, pd.NA, True], dtype="boolean"),
        heavy_box=pd.array([False, True, False, pd.NA], dtype="boolean"),
        bdb_family=pd.array(["zone", "zone", "man", "zone"], dtype="string"),
    )
    settled_runs = settle_with_tracking(runs, counts)
    assert settled_runs.defensive_action.fillna("unknown").tolist() == [
        "balanced_zone", "aggressive", "balanced_man", "unknown",
    ]
    assert settled_runs[["tracking_extra_rushers", "extra_rushers"]].isna().all().all()
