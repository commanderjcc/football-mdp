from datetime import date

import pandas as pd
import pytest

from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import (
    EXCLUSION_FLAGS,
    TeamRating,
    pregame_strengths,
    prepare_strength_plays,
)


def test_strength_cohort_keeps_outcomes_without_inferring_intent():
    base = {
        "game_id": "example", "game_date": "2024-09-01", "season": 2024, "posteam": "A", "defteam": "B",
        "play_type": "run", "play_type_nfl": "RUSH", "yards_gained": 4,
        "qb_dropback": 0, "qb_scramble": 0, "sack": 0, "interception": 0, "fumble_lost": 0,
        **dict.fromkeys(EXCLUSION_FLAGS, 0),
    }
    records = [
        {},
        {"qb_scramble": 1},
        {"play_type": "pass", "sack": 1, "yards_gained": -7},
        {"play_type": "pass", "interception": 1, "yards_gained": 0},
        {"fumble_lost": 1, "yards_gained": None},
        *({flag: 1} for flag in EXCLUSION_FLAGS),
        {"play_type": "no_play", "qb_dropback": 1},
        {"play_type_nfl": "PENALTY"},
    ]
    raw = pd.DataFrame([base | {"play_id": i} | record for i, record in enumerate(records)])
    plays = prepare_strength_plays(raw)
    assert plays.play_id.tolist() == [0, 1, 2, 3, 4]
    assert plays.action.tolist() == ["run", "dropback", "dropback", "dropback", "run"]
    assert plays.loc[plays.sack.eq(1), "yards_gained"].item() == -7
    assert plays.loc[plays.fumble_lost.eq(1), "yards_gained"].isna().all()


def test_snapshot_ignores_current_future_and_unknown_yardage():
    history = pd.DataFrame(
        [
            ("early", "2024-01-01", "run", "A", "B", 8.0),
            ("early", "2024-01-01", "run", "A", "B", None),
            ("early", "2024-01-01", "run", None, "B", 10.0),
            ("today", "2024-06-29", "run", "A", "B", 100.0),
            ("another_today", "2024-06-29", "dropback", "B", "A", 100.0),
            ("later", "2024-06-30", "run", "A", "B", 100.0),
        ],
        columns=["game_id", "game_date", "action", "posteam", "defteam", "yards_gained"],
    )
    snapshot = pregame_strengths(history, "2024-06-29")  # Exactly one half-life after January 1.
    assert snapshot == pregame_strengths(history.iloc[:3], "2024-06-29")
    assert snapshot.history_max_date == date(2024, 1, 1)
    assert snapshot.matchup("run", "A", "B").league_yards == 9.0
    assert snapshot.matchup("run", "A", "B").offense.weighted_plays == 0.5
    assert snapshot.matchup("run", "NEW", "NEW").offense == TeamRating()
    assert snapshot.matchup("run", "NEW", "NEW").defense == TeamRating()
    assert snapshot.matchup("dropback", "B", "A").league_yards == 6.0
    cold = pregame_strengths(history, "2024-01-01")
    assert cold.history_max_date is None
    assert cold.matchup("run", "A", "B").league_yards == 4.5


def test_joint_fit_distinguishes_sides_and_shrinks_shared_matchup_signal():
    history = pd.DataFrame(
        [("A", "X", 8.0), ("B", "Y", 2.0)] * 200,
        columns=["posteam", "defteam", "yards_gained"],
    ).assign(game_id="early", game_date="2024-01-01", action="run")
    snapshot = pregame_strengths(history, "2024-06-29")

    # After one half-life each pairing has 100 weighted plays. Their residual
    # of ±3 is shared by the two roles. The marginal fit credits both fully.
    strong = snapshot.matchup("run", "A", "Y")
    assert strong.league_yards == 5.0
    assert strong.offense.strength == pytest.approx(0.75)
    assert strong.defense.strength == pytest.approx(0.75)
    assert strong.offense.unadjusted_strength == pytest.approx(1.0)
    assert strong.defense.unadjusted_strength == pytest.approx(1.0)
    assert snapshot.matchup("run", "A", "X").defense.strength == pytest.approx(-0.75)
