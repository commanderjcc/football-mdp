import json

import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.context_models import ContextModel, ContextPhysicalModel
from football_transition.explainable.presnap import defense_count, normalize_features, offense_counts


def test_grouped_and_roster_counts_normalize_without_ol_label_drift():
    a = offense_counts("1 RB, 1 TE, 3 WR")
    b = offense_counts("1 C, 1 G, 1 QB, 1 RB, 3 T, 1 TE, 3 WR")
    assert a == b == {"off_rb": 1, "off_te": 1, "off_wr": 3, "off_ol": 5}
    assert offense_counts("1 FB, 1 RB, 2 TE, 1 WR") == offense_counts("2 RB, 2 TE, 1 WR")
    assert offense_counts("6 OL, 1 RB, 2 TE, 1 WR")["off_ol"] == 6
    assert defense_count("4 DL, 2 LB, 5 DB") == defense_count("3 CB, 2 DE, 2 DT, 1 FS, 2 ILB, 1 SS") == 5
    for invalid in ["1 RB, 1 TE, 4 WR", "1 RB, 1 TE, 3 WR, 1 P", "5 OL, 1 C, 1 RB, 1 TE, 3 WR", "2 QB, 1 RB, 1 TE, 2 WR"]:
        assert offense_counts(invalid) is None
    assert defense_count("4 DL, 2 LB, 6 DB") is None
    assert defense_count("4 DL, 2 LB, 4 DB, 1 CB") is None


def test_zero_box_is_missing_and_empty_formation_does_not_guess_qb_location():
    p = pd.DataFrame({"offense_personnel": ["1 RB, 1 TE, 3 WR"]*3,
                      "defense_personnel": ["4 DL, 2 LB, 5 DB"]*3,
                      "offense_formation": ["EMPTY", "SHOTGUN", "PISTOL"],
                      "shotgun": [0, 1, 1], "defenders_in_box": [0, 7, 6], "yardline_100": [50, 10, 60]})
    out = normalize_features(p)
    assert out.formation.tolist() == [0, 1, 2]
    assert np.isnan(out.box_count.iloc[0])
    assert out.box_surplus.iloc[1] == 1
    assert out.box_x_compressed.iloc[1] == 1


def synthetic():
    n = 4000
    frame = pd.DataFrame({"action": ["run"]*n, "yardline_100": [50]*n,
                          "game_id": [f"g{i//20}" for i in range(n)],
                          "formation": np.tile([0, 1], n//2), "off_rb": 1, "off_te": 1,
                          "off_wr": 3, "off_ol": 5, "def_db": 5, "box_count": 6,
                          "box_surplus": 0, "box_x_heavy": 0, "box_x_compressed": 0, "receiver_x_db": -2})
    frame["target"] = np.where(frame.formation.eq(1), "normal|b10", "normal|b04")
    return frame


@pytest.mark.parametrize("family", ["hierarchy", "context_tree"])
def test_context_probability_and_ignored_tactical_and_postsnap_inputs(family):
    train = synthetic()
    support = {"run": ["normal|b04", "normal|b10", "fumble_lost|b03"]}
    base = ContextModel(family, ["formation"], {"strength": 50})
    model = ContextPhysicalModel(base).fit(train, support)
    query = train.iloc[:2].copy()
    original = model.predict_proba(query)
    np.testing.assert_allclose(original.sum(axis=1), 1)
    assert np.all(original > 0)
    j = list(model.classes_).index("normal|b10")
    assert original[1, j] > original[0, j]+0.4
    query["down"] = [4, 1]
    query["route"] = ["leaked", "leaked"]
    query["game_seconds_remaining"] = [1, 500]
    query["target"] = ["leaked", "leaked"]
    np.testing.assert_array_equal(model.predict_proba(query), original)
    if family == "context_tree":
        item = base.items["run"]
        assert not set(item["threshold_games"]) & set(item["count_games"])
    assert model.explain(query.iloc[:1])["normalizer"] > 0
    json.dumps(model.explain(query.iloc[:1]), allow_nan=False)


def test_declared_batch_is_pre2025_and_tail_scores_handle_structural_zeros():
    from football_transition.explainable.context_experiments import FOLDS, grid, tail_calibration

    for fold in FOLDS:
        assert max(fold["train"]) < min(fold["validation"]) <= 2024
    specs = grid()
    assert len({spec["name"] for spec in specs}) == len(specs)
    for spec in specs:
        assert not set(spec["groups"]) - {"formation", "personnel", "box", "interactions"}

    class Fixed:
        classes_ = np.array(["normal|b04", "normal|b10"])

        def predict_proba(self, frame):
            return np.tile([0.5, 0.5], (len(frame), 1))

    frame = synthetic().iloc[:4].assign(play_id=[1, 2, 3, 4], event="normal", gain=[0, 5, 0, 5])
    reports, _ = tail_calibration(Fixed(), frame)
    assert reports["all"]["sack"]["nll"] == 0
    assert reports["all"]["intrinsic_turnover"]["brier"] == 0
