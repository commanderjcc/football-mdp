import numpy as np
import pandas as pd

from football_transition.core.clock_evidence import evidence


def raw():
    """Incomplete pass (clock stops), run (clock keeps running), kickoff, then a final run."""
    n = 4
    frame = pd.DataFrame({
        "game_id": ["g"] * n, "season": [2024] * n, "play_id": [10, 20, 30, 40], "order_sequence": [1, 2, 3, 4],
        "qtr": [1] * n, "quarter_seconds_remaining": [900, 895, 860, 850],
        "play_type": ["pass", "run", "kickoff", "run"], "desc": [""] * n,
        "time_of_day": pd.to_datetime(["2024-09-08T17:00:00Z", "2024-09-08T17:00:30Z",
                                       "2024-09-08T17:01:10Z", "2024-09-08T17:01:40Z"]).astype(str),
        "end_clock_time": pd.to_datetime(["2024-09-08T17:00:05Z", "2024-09-08T17:00:35Z",
                                          "2024-09-08T17:01:20Z", "2024-09-08T17:01:44Z"]).astype(str),
        "incomplete_pass": [1, 0, 0, 0], "kick_distance": [np.nan] * n,
    })
    for column in ("penalty", "replay_or_challenge", "punt_blocked", "play_deleted", "aborted_play",
                   "interception", "fumble_lost", "touchdown", "safety"):
        frame[column] = 0
    frame["field_goal_result"] = None
    return frame


def prepared(frame):
    return frame[["game_id", "play_id"]].assign(
        action=["dropback", "run", "kickoff", "run"], event="normal", yardline_100=50,
        kickoff_touchback_spot=np.nan, yard_bin=0)


def test_only_clock_stopping_plays_get_snap_to_dead_labels():
    frame = raw()
    out = evidence(frame, prepared(frame)).set_index("play_id")
    assert out.loc[10, "game_clock_seconds"] == 5
    assert out.loc[30, "game_clock_seconds"] == 10
    # A running-clock run would mix in the huddle, so it stays unlabeled.
    assert pd.isna(out.loc[20, "game_clock_seconds"])
    assert out.loc[20, "clock_label_status"] == "clock_not_guaranteed_stopped"
    assert out.loc[10, "utc_interval_seconds"] == 5
    assert out.elapsed_live_seconds.isna().all() and out.between_play_runoff.isna().all()


def test_penalty_plays_are_not_labeled():
    frame = raw()
    frame.loc[0, "penalty"] = 1
    out = evidence(frame, prepared(frame)).set_index("play_id")
    assert pd.isna(out.loc[10, "game_clock_seconds"])
    assert out.loc[10, "clock_label_status"] == "penalty_review_deleted_aborted_or_no_play"
