import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.team_strength.game_dominance import (
    WINPROB_FEATURES,
    dominance,
    home_win_probability,
    pregame_team_dominance,
)


def test_dominance_integrates_the_lead_the_winner_kept():
    minutes = np.array([45.0, 30.0, 15.0])
    # The home team leads all game: the curve is 0.5 at kickoff, then the kept edge.
    wire_to_wire = dominance(minutes, np.array([0.9, 0.9, 0.9]), 1.0)
    # Trapezoids over curve [0.5, 0.9, 0.9, 0.9, 1.0] at t = 0, 1/4, ..., 1.
    assert wire_to_wire == pytest.approx(0.8625)
    # A lead given back before the end counts for nothing; the mirror image is 1 - x.
    comeback = dominance(minutes, np.array([0.9, 0.2, 0.7]), 1.0)
    assert comeback < wire_to_wire
    assert dominance(minutes, np.array([0.1, 0.8, 0.3]), 0.0) == pytest.approx(1 - comeback)
    assert dominance(minutes, np.array([0.9, 0.9, 0.9]), 0.5) == 0.5
    with pytest.raises(ValueError):
        dominance(np.array([30.0, 45.0]), np.array([0.5, 0.5]), 1.0)


def test_win_probability_is_mirror_symmetric():
    state = dict(zip(WINPROB_FEATURES, (0, 1, 7, 10, 40, 35, 1, 10, 3, 2), strict=True))
    mirror = state | {"firstPossession": 1, "possession": 0, "deficit": -7, "homeTimeouts": 2, "awayTimeouts": 3}
    home, away = home_win_probability(pd.DataFrame([state, mirror]))
    assert home > 0.5
    assert home + away == pytest.approx(1.0, abs=2e-5)


def test_pregame_ratings_use_only_earlier_dates():
    games = pd.DataFrame({
        "game_id": ["g1", "g2", "g3", "g4"],
        "game_date": ["2024-09-08", "2024-09-15", "2024-09-15", "2024-09-22"],
        "home_team": ["A", "A", "C", "B"], "away_team": ["B", "C", "B", "A"],
        "home_advantage": [0, 1, 0, 1], "dominance": [0.8, 0.9, 0.5, 0.3],
    })
    # A game without dominance still gets rows but never enters a rating.
    unknown = pregame_team_dominance(games.assign(dominance=[0.8, None, 0.5, 0.3]))
    assert len(unknown) == 2 * len(games)
    pd.testing.assert_frame_equal(unknown.loc[unknown.game_id.eq("g4")].reset_index(drop=True),
                                  pregame_team_dominance(games.drop(index=1)).query("game_id == 'g4'")
                                  .reset_index(drop=True))
    rows = pregame_team_dominance(games).set_index(["game_id", "team"])
    # Opening day has no history.
    assert rows.loc[("g1", "A"), ["dominance_for", "dominance_against"]].tolist() == [0.0, 0.0]
    # g2 and g3 share a date, so each sees only g1; C is still unrated.
    assert rows.loc[("g2", "A"), "dominance_for"] > 0 > rows.loc[("g3", "B"), "dominance_for"]
    assert rows.loc[("g2", "C"), "dominance_for"] == 0.0
    # Neutral-site games give no home edge; changing a later game cannot move earlier ratings.
    assert rows.loc[("g3", "C"), "dominance_home_advantage"] == 0.0
    changed = pregame_team_dominance(games.assign(dominance=[0.8, 0.9, 0.5, 0.99])).set_index(["game_id", "team"])
    pd.testing.assert_frame_equal(rows.drop(index="g4"), changed.drop(index="g4"))
    # A is the away side in g4, so it gets no home edge.
    assert rows.loc[("g4", "A"), "dominance_home_advantage"] == 0.0
    assert rows.loc[("g4", "A"), "dominance_for"] > rows.loc[("g4", "B"), "dominance_for"]
