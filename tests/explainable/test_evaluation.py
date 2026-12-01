import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.evaluation import chronological_split, evaluate, paired_game_bootstrap


class Fixed:
    classes_ = np.array(["normal|b00", "normal|b01", "offense_td|b01"])

    def predict_proba(self, frame):
        return np.tile([0.2, 0.5, 0.3], (len(frame), 1))


def example():
    return pd.DataFrame({"game_id": ["a", "a", "b"], "play_id": [1, 2, 1],
                         "action": ["run"] * 3, "yardline_100": [50] * 3,
                         "target": Fixed.classes_, "event": ["normal", "normal", "offense_td"],
                         "gain_bin": ["b00", "b01", "b01"]})


def test_joint_and_marginal_proper_scores():
    metrics, rows = evaluate(Fixed(), example(), batch_size=2)
    assert len(rows) == 3
    assert metrics["joint_nll"] == pytest.approx(-np.log([0.2, 0.5, 0.3]).mean())
    assert metrics["event_nll"] == pytest.approx(-np.log([0.7, 0.7, 0.3]).mean())
    assert metrics["gain_rps"] == pytest.approx(np.mean([0.8**2, 0.2**2, 0.2**2]))
    assert metrics["per_action"]["run"]["n"] == 3
    observed = sum(b["observed_rate"] * b["n"] for b in metrics["event_reliability"]["offense_td"])
    assert observed == 1


def test_zero_probability_is_never_silently_dropped():
    class Zero(Fixed):
        def predict_proba(self, frame):
            return np.tile([0, 0.7, 0.3], (len(frame), 1))
    with pytest.raises(ValueError, match="Zero probability"):
        evaluate(Zero(), example())


def test_bootstrap_is_paired_by_play_and_clustered_by_game():
    _, baseline = evaluate(Fixed(), example())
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
