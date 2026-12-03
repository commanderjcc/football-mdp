import numpy as np
import pandas as pd
import pytest

from football_transition.core.dataset import (
    DEFENSE_WEIGHTS,
    OFFENSE_WEIGHTS,
    expand_weighted,
    transition_rows,
)
from football_transition.mdp_optimized.field_position.chronological_endpoints import REQUIRED_COLUMNS


def raw_snaps(*overrides: dict) -> pd.DataFrame:
    defaults = dict.fromkeys(REQUIRED_COLUMNS, 0) | {
        "game_id": "2024_01_B_A", "season": 2024, "week": 1, "season_type": "REG", "game_date": "2024-09-08",
        "play_type": "run", "play_type_nfl": "RUSH", "fumbled_2_team": None,
        "posteam": "A", "defteam": "B", "posteam_score": 3, "defteam_score": 7, "score_differential": -4,
        "down": 1, "ydstogo": 10, "yardline_100": 50, "yards_gained": 3, "game_half": "Half1", "qtr": 2,
        "quarter_seconds_remaining": 124, "half_seconds_remaining": 124, "game_seconds_remaining": 1924,
        "time_of_day": "2024-09-08T17:00:00Z", "end_clock_time": "2024-09-08T17:00:05.100Z",
        "posteam_timeouts_remaining": 1, "defteam_timeouts_remaining": 2, "aborted_play": 0,
        "out_of_bounds": 0, "complete_pass": 0, "fourth_down_failed": 0,
    }
    return pd.DataFrame([defaults | {"play_id": i, "order_sequence": i} | snap
                         for i, snap in enumerate(overrides, 1)])


def test_rules_result_uses_live_clock_and_retains_source_chronology():
    raw = raw_snaps(
        {"play_id": 10, "play_type": None, "desc": "Timeout #1 by A", "timeout_team": "A"},
        {"play_id": 90, "down": 4, "fourth_down_failed": 1},
        {"play_id": 22, "penalty": 1},
        {"play_id": 11, "qb_scramble": 1},
    ).iloc[[3, 1, 2, 0]]
    rows = transition_rows(raw)
    assert rows.play_id.tolist() == [90, 11]
    assert rows.split.tolist() == ["validation", "validation"]
    first = rows.iloc[0]
    assert first.timeout_before
    assert first.turnover
    assert first.next_possession == "B"
    assert first.next_yardline_100 == 53
    assert first.next_down == 1
    assert first.next_score_differential == 4
    assert first.next_posteam_timeouts_remaining == 2
    assert first.next_quarter_seconds_remaining == pytest.approx(118.9)
    assert rows.iloc[1].outcome == "scramble"
    assert rows.iloc[1].event == "normal"
    assert rows.iloc[1].next_clock_restart == "snap"


def test_unknown_time_and_unsupported_overtime_preserve_snap_and_target():
    raw = raw_snaps(
        {"end_clock_time": None, "quarter_seconds_remaining": 8},
        {"qtr": 5, "end_clock_time": None},
        {"play_type": "pass", "interception": 1},
    )
    rows = transition_rows(raw)
    assert rows.next_state_status.tolist() == [
        "missing_live_time", "unsupported_period", "unknown_turnover_endpoint",
    ]
    assert rows.next_yardline_100.iloc[0] == 47
    assert rows.next_phase.isna().all()
    assert rows.next_quarter_seconds_remaining.isna().all()
    assert rows.event.iloc[2] == "interception"
    assert pd.isna(rows.gain.iloc[2])


def test_weighted_expansion_preserves_keys_and_joint_mass():
    weights = pd.DataFrame(
        [[1, 0, 0, 0, .25, .75, 0, 0], [0, 0, .6, .4, 0, .25, .25, .5]],
        columns=OFFENSE_WEIGHTS + DEFENSE_WEIGHTS,
    ).assign(play_id=[27, 8])
    expanded = expand_weighted(weights)
    assert expanded.play_id.tolist() == [27] * 16 + [8] * 16
    assert expanded.groupby("play_id").weight.sum().to_numpy() == pytest.approx([1, 1])
    deep_zone = expanded.offense_call.eq("deep") & expanded.defense_call.eq("balanced_zone")
    assert expanded.loc[deep_zone, "weight"].tolist() == pytest.approx([0, .2])
    with pytest.raises(ValueError, match="normalized call weights"):
        expand_weighted(weights.assign(p_run=np.nan))
