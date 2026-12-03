import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.playcall_imputation import matchups
from football_transition.mdp_optimized.playcall_imputation import nflverse_ftn_boosted_trees as imputer


def synthetic_season(ftn: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    keys = {"game_id": ["G1"] * 4, "play_id": [1, 2, 3, 4]}
    pbp = pd.DataFrame({
        **keys, "season": 2023, "season_type": "REG", "week": 1,
        "play_type": ["pass", "run", "pass", "run"],
        **{flag: 0.0 for flag in imputer.EXCLUDED_FLAGS},
        "down": 1.0, "ydstogo": 10.0, "yardline_100": 60.0, "qtr": 1.0, "half_seconds_remaining": 900.0,
        "score_differential": 0.0, "goal_to_go": 0.0, "shotgun": [1.0, 0.0, 1.0, 0.0], "no_huddle": 0.0,
        "qb_dropback": [1.0, 0.0, 1.0, 0.0], "sack": 0.0, "qb_scramble": 0.0, "pass_attempt": [1.0, 0, 1, 0],
        "air_yards": [12.0, np.nan, 3.0, np.nan], "pass_length": ["deep", None, "short", None],
        "run_location": [None, "middle", None, "left"], "run_gap": [None, None, None, "end"],
    })
    pbp.loc[2, "penalty"] = 1.0  # a flagged play is not a clean snap
    participation = pd.DataFrame({
        "nflverse_game_id": keys["game_id"], "play_id": keys["play_id"],
        "offense_formation": ["SHOTGUN", "SINGLEBACK", "SHOTGUN", ""],
        "offense_personnel": ["1 RB, 1 TE, 3 WR", "2 RB, 2 TE, 1 WR", "1 RB, 1 TE, 3 WR", "1 RB, 2 TE, 2 WR"],
        "defense_personnel": ["4 DL, 2 LB, 5 DB", "4 DL, 3 LB, 4 DB", "4 DL, 2 LB, 5 DB", "4 DL, 3 LB, 4 DB"],
        "defenders_in_box": [6.0, 8.0, 6.0, 7.0], "number_of_pass_rushers": [5.0, 6.0, 4.0, 4.0],
        "defense_man_zone_type": ["MAN_COVERAGE", "", "ZONE_COVERAGE", ""],
        "defense_coverage_type": ["COVER_1", None, "COVER_3", None], "route": ["GO", "", "FLAT", ""],
    })
    charted = None
    if ftn:
        charted = pd.DataFrame({
            "nflverse_game_id": keys["game_id"], "nflverse_play_id": keys["play_id"],
            "is_play_action": [True, False, False, False], "is_screen_pass": False, "is_rpo": False,
            "is_motion": [False, True, False, False], "is_qb_sneak": False, "n_blitzers": [1, 0, 0, 0],
            "n_pass_rushers": [5.0, 0.0, 4.0, 0.0], "n_defense_box": [6, 8, 6, 7],
            "n_offense_backfield": [1.0, 2.0, 1.0, 1.0], "qb_location": ["S", "U", "S", "U"],
        })
    return pbp, participation, charted


def test_fields_keep_clean_snaps_on_2022_footing() -> None:
    fields = imputer.every_season_fields(*synthetic_season())
    assert fields.play_id.tolist() == [1, 2, 4]
    # Empty strings are missing, and NGS rushers stay only on dropbacks, as in 2022.
    assert fields.man_zone.isna().tolist() == [False, True, True]
    assert fields.offense_formation.isna().tolist() == [False, False, True]
    assert fields.ngs_rushers.tolist()[0] == 5.0 and fields.ngs_rushers.iloc[1:].isna().all()
    first = fields.iloc[0]
    assert (first.off_rb, first.off_te, first.off_wr, first.off_ol, first.def_db) == (1, 1, 3, 5, 5)
    assert first.box_surplus == 6 - 5 - 1
    assert first.ftn_play_action == 1.0 and first.ftn_qb_location == "S"


def test_fields_without_ftn_leave_every_ftn_input_missing() -> None:
    pbp, participation, _ = synthetic_season(ftn=False)
    fields = imputer.every_season_fields(pbp, participation, None)
    assert fields[imputer.FTN_NUMERIC + imputer.FTN_CATEGORICAL].isna().all().all()


def test_design_tiers_exclude_outcome_fields() -> None:
    outcome = set(imputer.OUTCOME_NUMERIC + imputer.OUTCOME_CATEGORICAL)
    for tier in imputer.APPLIED_TIERS:
        numeric, categorical = imputer.TIERS[tier]
        assert not outcome & set(numeric + categorical)
    assert not set(imputer.FTN_NUMERIC) & set(imputer.TIERS["design"][0])
    assert not {"man_zone", "coverage_type"} & set(imputer.TIERS[imputer.COVERAGE_BLIND_TIER][1])


def test_situational_prevent_overrides_charting_and_preserves_unknowns() -> None:
    fields = imputer.every_season_fields(*synthetic_season())
    fields["coverage_type"] = "PREVENT"
    fields.loc[1:, "half_seconds_remaining"] = 45
    fields.loc[1:, "qtr"] = 2
    fields.loc[1, "defense_personnel"] = "3 DL, 2 LB, 6 DB"
    fields.loc[1, "defenders_in_box"] = 4
    fields.loc[1, "number_of_pass_rushers"] = 4
    fields.loc[2, "defense_personnel"] = None
    probs = np.tile([0.2, 0.4, 0.3, 0.1], (3, 1))
    actual = imputer.apply_situational_prevent(fields, probs)
    np.testing.assert_allclose(actual[0], [0, 0.5, 0.375, 0.125])
    np.testing.assert_allclose(actual[1], [1, 0, 0, 0])
    assert np.isnan(actual[2]).all()


def test_joint_assessment_preserves_empty_cells_and_compares_paired_games() -> None:
    offense = np.tile([0.5, 0.5, 0, 0], (4, 1))
    defense = np.tile([0, 0.5, 0, 0.5], (4, 1))
    truth = np.array([1, 1, 7, 7])
    product = matchups.product(offense, defense)
    corrected = matchups.reweight(product, matchups.matchup_weights(product, truth))
    np.testing.assert_allclose(corrected.sum(axis=1), 1)
    assert not corrected[:, 0].any()
    result = matchups.assess(
        pd.Series(["G1", "G1", "G2", "G2"]), truth,
        {"product": product, "reweighted": corrected}, replicates=50, seed=22,
    )
    assert result["games"] == 2
    assert result["observed_cells"]["run/aggressive"] == {"count": 2, "ci95": [0, 4]}
    assert result["observed_cells"]["run/prevent"] == {"count": 0, "ci95": [0, 0]}
    assert result["models"]["reweighted"]["improvement_ci95"][0] > 0


def test_unseen_categories_become_missing() -> None:
    fields = imputer.every_season_fields(*synthetic_season())
    categories = imputer.vocabulary(fields.iloc[[0]], "design")
    encoded = imputer.encode(fields, "design", categories)
    assert encoded.offense_formation.isna().tolist() == [False, True, True]
    assert list(encoded.offense_formation.cat.categories) == ["SHOTGUN"]


class _FixedModel:
    classes_ = np.array(["b", "a"])

    def predict_proba(self, features):
        return np.tile([0.25, 0.75], (len(features), 1))


def test_probabilities_follow_the_fixed_order_and_zero_absent_actions() -> None:
    probs = imputer.probabilities(_FixedModel(), pd.DataFrame({"x": [0, 1]}), ("a", "b", "c"))
    assert probs.tolist() == [[0.75, 0.25, 0.0]] * 2
    assert imputer.log_losses(probs, np.array([0, 2]))[1] == pytest.approx(-np.log(imputer.EPSILON))


def test_legacy_run_probabilities_are_summed_in_the_four_action_order() -> None:
    class LegacyModel:
        classes_ = np.array(["screen", "interior_run", "long_pass", "outside_run", "short_pass"])

        def predict_proba(self, features):
            return np.tile([0.1, 0.2, 0.15, 0.3, 0.25], (len(features), 1))

    assert imputer.OFFENSIVE_ACTIONS == ("run", "screen", "short_pass", "long_pass")
    features = pd.DataFrame({"x": [0, 1]})
    probs = imputer.probabilities(LegacyModel(), features, imputer.OFFENSIVE_ACTIONS)
    np.testing.assert_allclose(probs, [[0.5, 0.1, 0.25, 0.15]] * 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1)


def test_top_label_calibration() -> None:
    probs = np.array([[0.75, 0.25]] * 4)
    ece, table = imputer.top_label_calibration(probs, np.array([0, 0, 0, 1]))
    assert ece == pytest.approx(0.0)
    assert table == [{"bin": [0.7, 0.8], "plays": 4, "mean_confidence": 0.75, "accuracy": 0.75}]
    ece, _ = imputer.top_label_calibration(probs, np.array([1, 1, 1, 1]))
    assert ece == pytest.approx(0.75)


def test_game_bootstrap_and_decision_rule() -> None:
    games = pd.Series(["a", "a", "b", "b", "c", "c"])
    same = np.ones(6)
    tied = imputer.game_bootstrap(games, same, same, same > 0, same > 0, replicates=50, seed=1)
    assert tied["log_loss_improvement_ci95"] == [0.0, 0.0] and tied["games"] == 3
    better = imputer.game_bootstrap(games, same * 0.5, same, same > 0, same < 0, replicates=50, seed=1)
    assert better["log_loss_improvement_ci95"] == [0.5, 0.5] and better["accuracy_gain_ci95"] == [1.0, 1.0]
    assert imputer.accepted(better, 0.05) and not imputer.accepted(better, 0.051)
    assert not imputer.accepted(tied, 0.0)


def test_imputer_learns_a_synthetic_signal_with_grouped_selection() -> None:
    rng = np.random.default_rng(0)
    n = 400
    box = rng.integers(5, 9, size=n).astype(float)
    labels = pd.Series(np.where(box >= 7, "aggressive", "balanced_zone"))
    frame = pd.DataFrame({name: 0.0 for name in imputer.TIERS["design"][0]} | {"box": box})
    for name in imputer.TIERS["design"][1]:
        frame[name] = None
    features = imputer.encode(frame, "design", imputer.vocabulary(frame, "design"))
    games = pd.Series(np.repeat(np.arange(20), n // 20))
    classes = imputer.DEFENSIVE_ACTIONS
    iterations, losses = imputer.choose_iterations(features, labels, games, classes)
    assert iterations in imputer.ITERATION_GRID and set(losses) == set(imputer.ITERATION_GRID)
    probs = imputer.probabilities(imputer.fit_imputer(features, labels, iterations), features, classes)
    assert probs[:, classes.index("prevent")].max() == 0.0
    assert (probs.argmax(axis=1) == labels.map(classes.index).to_numpy()).all()
