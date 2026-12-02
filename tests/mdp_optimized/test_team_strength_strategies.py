import pandas as pd
import pytest

from football_transition.mdp_optimized.team_strength.epa_ridge import pregame_epa_strengths, prepare_epa_plays
from football_transition.mdp_optimized.team_strength.market_implied import implied_points
from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import (
    EXCLUSION_FLAGS,
    pregame_strengths,
)
from football_transition.mdp_optimized.team_strength.rare_event_rates import (
    PRIOR_PLAYS,
    pregame_rates,
    rare_event_flags,
)


def test_market_lines_split_into_team_implied_points():
    raw = pd.DataFrame({
        "game_id": ["g1", "g1", "g2"], "home_team": ["H", "H", "A"], "away_team": ["V", "V", "B"],
        "spread_line": [3.0, 3.0, None], "total_line": [45.0, 45.0, 40.0],
    })
    points = implied_points(raw).set_index(["game_id", "team"])
    assert points.loc[("g1", "H")].tolist() == [24.0, 21.0]
    assert points.loc[("g1", "V")].tolist() == [21.0, 24.0]
    assert points.loc[[("g2", "A"), ("g2", "B")]].isna().all().all()
    with pytest.raises(ValueError):
        implied_points(raw.assign(total_line=[45.0, 46.0, 40.0]))


def test_epa_ridge_reuses_yards_fit_with_another_target():
    base = {
        "game_id": "g", "game_date": "2024-01-01", "season": 2023, "posteam": "A", "defteam": "B",
        "play_type": "run", "play_type_nfl": "RUSH", "qb_dropback": 0, "qb_scramble": 0, "sack": 0,
        "interception": 0, "fumble_lost": 0, **dict.fromkeys(EXCLUSION_FLAGS, 0),
    }
    raw = pd.DataFrame([
        base | {"play_id": 1, "yards_gained": 8, "epa": 1.0, "success": 1},
        base | {"play_id": 2, "yards_gained": 2, "epa": float("inf"), "success": 0},
        base | {"play_id": 3, "yards_gained": 0, "epa": 2.0, "penalty": 1, "success": 1},
        base | {"play_id": 4, "game_id": "later", "game_date": "2024-06-29", "yards_gained": 0, "epa": 50.0, "success": 1},
    ])
    plays = prepare_epa_plays(raw)
    assert plays.play_id.tolist() == [1, 2, 4]
    assert plays.epa.isna().tolist() == [False, True, False]
    snapshot = pregame_epa_strengths(plays, "2024-06-29")
    assert snapshot.league["run"] == 1.0  # Unknown, current-date and penalty plays are excluded.
    assert snapshot.matchup("run", "A", "B").offense.weighted_plays == 0.5
    assert pregame_epa_strengths(plays, "2024-06-29", "success").league["run"] == 0.5
    assert pregame_strengths(plays, "2024-06-29").league["run"] == 5.0
    assert pregame_epa_strengths(plays, "2024-01-01").league["dropback"] == 0.0
    with pytest.raises(ValueError):
        pregame_epa_strengths(plays, "2024-06-29", "yards_gained")


def test_rare_event_rates_are_pregame_and_shrunk_to_league():
    def play(day, action, offense, defense, yards, sack=0, interception=0, fumble=0):
        return {"game_date": day, "action": action, "posteam": offense, "defteam": defense,
                "yards_gained": yards, "sack": sack, "interception": interception, "fumble_lost": fumble}

    history = rare_event_flags(pd.DataFrame(
        [play("2024-01-01", "dropback", "A", "B", -7, sack=1)] * 100
        + [play("2024-01-01", "dropback", "C", "D", 25)] * 100
        + [play("2024-01-01", "run", "A", "B", None, fumble=1)]
        + [play("2024-01-02", "dropback", "A", "B", 0, interception=1)] * 1000
    ))
    assert history.sack_event.isna().sum() == 1 and history.explosive_event.isna().sum() == 1
    snapshot = pregame_rates(history, "2024-01-02")
    league, attack, prevention = snapshot.matchup("dropback", "sack", "A", "B")
    assert league == 0.5
    assert attack.weighted_plays == pytest.approx(100 * 2 ** (-1 / 180))
    assert attack.rate == pytest.approx((attack.weighted_plays + PRIOR_PLAYS * 0.5)
                                        / (attack.weighted_plays + PRIOR_PLAYS))
    assert prevention.rate == attack.rate
    assert snapshot.matchup("dropback", "explosive", "C", "D")[0] == 0.5
    assert snapshot.matchup("dropback", "turnover", "A", "B")[0] == 0.0
    assert snapshot.matchup("run", "turnover", "A", "B")[1].rate == 1.0
    assert snapshot.matchup("dropback", "sack", "NEW", "NEW")[1].weighted_plays == 0.0
    assert pregame_rates(history, "2024-01-01").league[("dropback", "sack")] == 0.065
