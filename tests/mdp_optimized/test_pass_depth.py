import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.offensive_actions.pass_depth import (
    ROUTE_COLUMNS,
    anchor_throws,
    fit_pass_depth,
    hybrid_depth,
    landmark_depths,
    route_name_counts,
)


def test_anchor_mappings_never_use_unjoined_throws_or_breakdowns():
    rows = pd.DataFrame({
        "season": [2022, 2022, 2023, 2024, 2022, 2023, 2025, 2025, 2024, 2024, 2024, 2024],
        "read_thrown": [None, None, "0", " 1", "DES", "2", "CHK", "SD", "1", "DES", "1", "DES"],
        "ftn_matched": [False, True, True, True, True, True, True, True, True, True, True, True],
        "is_throw_away": [False] * 8 + [True, False, False, False],
        "is_screen_pass": [False] * 9 + [True, False, False],
        "is_rpo": [False] * 10 + [True, False],
        "outcome": ["throw"] * 11 + ["sack"],
        "air_yards": [15] * 12,
    })
    assert list(rows.index[anchor_throws(rows, "code_1")]) == [3, 4]
    assert list(rows.index[anchor_throws(rows, "dictionary")]) == [1, 2, 4]
    predicted = pd.Series(0.25, index=rows.index)
    assert hybrid_depth(rows, predicted, 15, "code_1").tolist() == [
        0.25, 0.25, 0.25, 1, 1, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    ]
    assert hybrid_depth(rows, predicted, 20, "code_1").loc[3] == 0


def test_landmarks_use_exact_frames_before_earliest_endpoint_and_require_full_route_set():
    columns = ["gameId", "playId", "nflId", "frameId", "club", "frameType", "playDirection", "x", "event"]
    plays = pd.DataFrame({
        "gameId": [1] * 7,
        "playId": [1, 2, 3, 4, 5, 6, 7],
        "outcome": ["throw", "sack", "throw", "scramble", "sack", "throw", "sack"],
    })
    tracks = []
    runners = []
    for play in plays.playId:
        direction = "left" if play == 1 else "right"
        sign = -1 if direction == "left" else 1
        tracks.append([1, play, np.nan, 50, "football", "SNAP", direction, 40, "ball_snap"])
        runners.extend([[1, play, 10], [1, play, 11]])
        for frame in (60, 65, 70, 75):
            tracks.append([1, play, 10, frame, "O", "AFTER_SNAP", direction, 40 + 6 * sign, None])
            if (play, frame) != (5, 65):
                tracks.append([1, play, 11, frame, "O", "AFTER_SNAP", direction, 40 - 2 * sign, None])
    for play, frame, event in (
        (1, 65, "pass_forward"), (2, 70, "qb_sack"), (2, 64, "fumble"),
        (3, 78, "pass_arrived"), (4, 60, "run"), (5, 80, "qb_strip_sack"),
        (6, 78, "pass_forward"), (6, 79, "pass_forward"), (7, 71, "pass_forward"), (7, 74, "qb_sack"),
    ):
        tracks.append([1, play, 20, frame, "D", "AFTER_SNAP", "right", 40, event])
    result = landmark_depths(
        pd.DataFrame(tracks, columns=columns), plays, pd.DataFrame(runners, columns=["gameId", "playId", "nflId"]),
    )
    assert set(zip(result.playId, result.offset)) == {(1, 10), (2, 10), (5, 10), (5, 20), (5, 25)}
    assert result.deepest.eq(6).all()
    assert result.second_deepest.eq(-2).all()
    assert result.mean_depth.eq(2).all()


def test_route_counts_require_known_names_for_every_runner():
    runners = pd.DataFrame({
        "gameId": [1] * 5,
        "playId": [1, 1, 1, 2, 2],
        "nflId": [10, 11, 12, 10, 11],
        "routeRan": [" Go ", "GO", "FLAT", "OUT", None],
    })
    counts = route_name_counts(runners)
    assert counts[["playId", "route_GO", "route_FLAT", "route_OUT"]].to_dict("records") == [
        {"playId": 1, "route_GO": 2, "route_FLAT": 1, "route_OUT": 0},
    ]


@pytest.mark.parametrize("with_tracking", [False, True])
def test_classifier_excludes_outcomes_and_targeted_routes(with_tracking):
    air = [0., 10., 14., 15., 20., 24.]
    rows = pd.DataFrame({
        "season": [2022] * 6,
        "outcome": ["throw"] * 6,
        "read_thrown": ["1"] * 6,
        "ftn_matched": [True] * 6,
        "is_screen_pass": [False] * 6,
        "is_rpo": [False] * 6,
        "is_throw_away": [False] * 6,
        "air_yards": air,
        "down": [1, 1, 2, 2, 3, 3],
        "offense_personnel": ["1 RB, 1 TE, 3 WR"] * 6,
        "deepest": air,
        "second_deepest": air,
        "mean_depth": air,
        **dict.fromkeys(ROUTE_COLUMNS, 0),
        "route_GO": [0, 0, 0, 1, 1, 1],
        "route_FLAT": 2,
    })
    fit = fit_pass_depth(rows, 15, "code_1", with_tracking=with_tracking)
    expected = fit.predict(rows)
    assert fit.prevalence == 0.5
    after = rows.assign(
        air_yards=123, yards_gained=-14, outcome="sack", read_thrown="SD", time_to_throw=99,
        is_throw_away=True, route="POST", route_target="SCREEN", pass_length="short",
    )
    pd.testing.assert_series_equal(fit.predict(after), expected)
    assert expected.iloc[0] < expected.iloc[-1]
    missing = fit.predict(rows.assign(deepest=np.nan))
    assert missing.isna().all() if with_tracking else missing.notna().all()
    incomplete_routes = fit.predict(rows.drop(columns="route_FLAT"))
    assert incomplete_routes.isna().all() if with_tracking else incomplete_routes.notna().all()
