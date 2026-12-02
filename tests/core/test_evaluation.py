import numpy as np
import pandas as pd
import pytest

from football_transition.core.evaluation import chronological_split, paired_game_bootstrap


def scores():
    return pd.DataFrame({"game_id": ["a", "a", "b"], "play_id": [1, 2, 1], "action": ["run"] * 3,
                         "joint_nll": -np.log([0.2, 0.5, 0.3])})


def test_bootstrap_is_paired_by_play_and_clustered_by_game():
    baseline = scores()
    selected = baseline.copy()
    selected["joint_nll"] -= 0.4
    result = paired_game_bootstrap(selected, baseline.sample(frac=1, random_state=3), replicates=200)
    assert result["point"] == pytest.approx(-0.4)
    np.testing.assert_allclose(result["confidence_interval_95"], [-0.4, -0.4])
    with pytest.raises(ValueError, match="exactly the same"):
        paired_game_bootstrap(selected.iloc[:1], baseline)


def test_split_keeps_whole_games_and_rejects_overlap():
    frame = pd.DataFrame({"season": [2018, 2023, 2024, 2025], "game_id": ["a", "b", "c", "d"]})
    split = chronological_split(frame)
    assert split["train"].game_id.tolist() == ["a", "b"]
    frame.loc[3, "game_id"] = "a"
    with pytest.raises(ValueError, match="overlap"):
        chronological_split(frame)
