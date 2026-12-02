import pandas as pd
import pytest

from football_transition.mdp_optimized.stadium.nflverse_schedule import STADIUM_FEATURES, add_stadium_features
from football_transition.mdp_optimized.stadium.nflverse_schedule_probe import (
    EXCLUDED_FLAGS,
    _physical_plays,
    _score,
)


def test_venue_context_uses_game_designation_surface_and_actual_roof_status():
    games = pd.DataFrame([
        ("2021_lar_lac", "LAC", "LA", "Home", "dome", "MatrixTurf", "LAX01"),
        ("2022_lac_lar", "LA", "LAC", "Home", "dome", "MatrixTurf", "LAX01"),
        ("2021_sb_cin_lar", "CIN", "LA", "Neutral", "dome", "MatrixTurf", "LAX01"),
        ("2022_ind", "IND", "KC", "Home", "closed", " FieldTurf ", "IND00"),
        ("2023_ind", "IND", "KC", "Home", " OPEN ", " Grass ", "IND00"),
        ("2024_nyg_nyj", "NYJ", "NYG", "Home", "outdoors", "fieldturf", "NYC01"),
    ], columns=["game_id", "home_team", "away_team", "location", "roof", "surface", "stadium_id"])
    plays = pd.DataFrame([
        ("2021_lar_lac", "LAC"), ("2022_lac_lar", "LAC"),
        ("2021_sb_cin_lar", "LA"), ("2021_sb_cin_lar", "CIN"),
        ("2022_ind", "IND"), ("2023_ind", "IND"), ("2024_nyg_nyj", "NYG"),
    ], columns=["game_id", "posteam"], index=[3, 1, 8, 8, 2, 4, 0])

    joined = add_stadium_features(plays, games)

    pd.testing.assert_frame_equal(joined[plays.columns], plays)
    assert list(joined[list(STADIUM_FEATURES)].itertuples(index=False, name=None)) == [
        ("home", "turf", "dome"), ("away", "turf", "dome"),
        ("neutral", "turf", "dome"), ("neutral", "turf", "dome"),
        ("home", "turf", "retractable_closed"), ("home", "grass", "retractable_open"),
        ("away", "turf", "outdoors"),
    ]


def test_missing_or_unrecognized_inputs_remain_unknown():
    games = pd.DataFrame([
        ("neutral", "A", "B", "Neutral", " ", ""),
        ("missing_location", "A", "B", None, "unknown roof", "unknown surface"),
        ("missing_team", None, "B", "Home", "dome", "grass"),
    ], columns=["game_id", "home_team", "away_team", "location", "roof", "surface"])
    plays = pd.DataFrame({"game_id": ["neutral", "neutral", "missing_location", "missing_team", "unmatched", None],
                          "posteam": [None, "C", "A", "B", "A", "A"]})

    joined = add_stadium_features(plays, games)

    assert joined.offense_side.tolist() == ["unknown"] * 6
    assert joined.surface_type.tolist() == ["unknown", "unknown", "unknown", "grass", "unknown", "unknown"]
    assert joined.roof_status.tolist() == ["unknown", "unknown", "unknown", "dome", "unknown", "unknown"]
    with pytest.raises(ValueError, match="duplicate"):
        add_stadium_features(plays, pd.concat([games, games.iloc[:1]]))
    with pytest.raises(ValueError, match="game_id"):
        add_stadium_features(plays, games.assign(game_id=["neutral", "missing_location", None]))


def test_physical_cohort_keeps_sacks_scrambles_turnovers_and_excludes_flags_and_no_plays():
    def play(play_type="pass", play_type_nfl="PASS", **flags):
        return {"play_type": play_type, "play_type_nfl": play_type_nfl,
                **dict.fromkeys(EXCLUDED_FLAGS, 0), **flags}

    rows = [play(play_type_nfl="SACK"), play("run", "RUSH", qb_scramble=1),
            play(play_type_nfl="INTERCEPTION"), play("run", "FUMBLE_RECOVERED_BY_OPPONENT"),
            play("no_play"), play("pass", "PENALTY"), play("run", "PUNT")]
    rows.extend(play(**{flag: 1}) for flag in EXCLUDED_FLAGS)
    assert _physical_plays(pd.DataFrame(rows)).tolist() == [True] * 4 + [False] * (3 + len(EXCLUDED_FLAGS))


def test_both_probes_score_the_same_plays_including_unseen_outcomes_and_context():
    fit = pd.DataFrame({"game_id": ["fit"] * 4, "play_id": [1, 2, 3, 4], "yardline_100": [4, 25, 75, 35],
                        "action": ["run", "run", "dropback", "dropback"],
                        "target": ["normal|b04", "normal|b05", "normal|b05", "incomplete|b04"],
                        "offense_side": ["home", "away", "home", "away"], "surface_type": ["grass"] * 4,
                        "roof_status": ["outdoors"] * 4})
    test = fit.iloc[[1, 3]].assign(game_id="holdout", offense_side="neutral", surface_type="unknown")
    test.loc[3, "target"] = "interception|b00"

    scored = _score(fit, test)

    assert scored.play_id.tolist() == [2, 4]
    assert scored.loc[1, "baseline_nll"] == scored.loc[1, "stadium_nll"]
    assert scored[["baseline_nll", "stadium_nll"]].gt(0).all().all()
