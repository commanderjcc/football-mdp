import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.kernel import TransitionKernel
from football_transition.explainable.mdp import GameState, apply_outcome


class PointMass:
    def __init__(self, label):
        self.classes_ = np.array([label])

    def predict_proba(self, frame):
        return np.ones((len(frame), 1))


def donor(event="normal", gain=1, gain_bin="b05"):
    return pd.DataFrame({"action": ["run"], "yardline_100": [70.0], "event": [event],
                         "target": [event + "|" + gain_bin], "gain": [gain],
                         "out_of_bounds": [False], "season": [2023], "game_id": ["source"],
                         "play_id": [100], "possession_changed": [True]})


def test_resampling_never_transfers_turnover_on_downs():
    # Historical donor happened on fourth down; the model cannot inherit that turnover.
    kernel = TransitionKernel(PointMass("normal|b05"), donor())
    sampled = kernel.sample("run", 70, np.random.default_rng(42))
    assert sampled.outcome.possession_changed is False
    state = GameState("A", "B", 70, down=1, yards_to_go=10)
    result = apply_outcome(state, "run", sampled.outcome, elapsed_seconds=5)
    assert result.offense == "A" and result.down == 2 and result.yardline_100 == 69
    assert sampled.source == {"season": 2023, "game_id": "source", "play_id": 100.0}


def test_scoring_uses_query_endpoint_and_preserves_predicted_bin():
    kernel = TransitionKernel(PointMass("offense_td|b10"), donor("offense_td", 8, "b10"))
    sampled = kernel.sample("run", 9, np.random.default_rng(4))
    assert sampled.outcome.gain == 9
    assert sampled.target == "offense_td|b10"
    result = apply_outcome(GameState("A", "B", 9), "run", sampled.outcome, elapsed_seconds=5)
    assert result.phase == "try" and result.offense_score == 6


def test_unseen_smoothed_target_reports_uniform_completion_and_requires_penalty_rules():
    kernel = TransitionKernel(PointMass("penalty|b06"), donor())
    sample = kernel.sample("run", 50, np.random.default_rng(1))
    assert sample.outcome.gain == 2
    assert sample.source is None and sample.requires_external_rules
    assert sample.gain_completion.startswith("uniform")
    with pytest.raises(ValueError, match="Not a selectable"):
        kernel.distribution("unattributed_penalty", 50)


def test_scoring_donor_penalty_is_not_silently_discarded():
    records = donor("offense_td", 8, "b10").assign(
        penalty=True, penalty_type="Unnecessary Roughness", penalty_side="defense",
        penalty_yards=15, first_down_penalty=True,
    )
    kernel = TransitionKernel(PointMass("offense_td|b10"), records)
    sample = kernel.sample("run", 9, np.random.default_rng(1))
    assert sample.outcome.event == "offense_td"
    assert sample.requires_external_rules
    assert sample.penalty_metadata["yards"] == 15


def test_coach_explanation_decodes_bin_and_endpoint():
    ordinary = TransitionKernel(PointMass("normal|b05"), donor())
    row = ordinary.distribution("run", 70).iloc[0]
    assert row.field_movement == "1 net yard"
    touchdown = TransitionKernel(PointMass("offense_td|b10"), donor("offense_td", 8, "b10"))
    row = touchdown.distribution("run", 9).iloc[0]
    assert row.mechanism == "Acting-team touchdown"
    assert "9 net yards" in row.field_movement
