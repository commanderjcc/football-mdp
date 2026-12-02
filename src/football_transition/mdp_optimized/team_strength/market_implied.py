"""Pregame implied points from the nflverse game spread and total."""

from __future__ import annotations

import pandas as pd

GAME_COLUMNS = ("game_id", "home_team", "away_team", "spread_line", "total_line")


def implied_points(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per game and team with implied points for and against.

    nflverse ``spread_line`` is the expected home margin, positive when the home
    team is favored, and ``total_line`` is the expected combined score. Both
    are set before kickoff, so ``(total ± spread) / 2`` is a pregame
    expectation. A missing line leaves both teams' values missing.

    A single game line cannot separate one team's offense from its opponent's
    defense: the points team A is expected to score are also the points team
    B is expected to allow. The two columns are therefore the posteam's
    expected points scored and allowed in this matchup.
    """
    games = raw[list(GAME_COLUMNS)].drop_duplicates()
    if games.game_id.isna().any() or games.game_id.duplicated().any():
        raise ValueError("Market lines require one known home/away line per game")
    spread = pd.to_numeric(games.spread_line, errors="coerce")
    total = pd.to_numeric(games.total_line, errors="coerce")
    home = (total + spread) / 2
    away = (total - spread) / 2
    return pd.concat([
        pd.DataFrame({"game_id": games.game_id, "team": games.home_team,
                      "implied_for": home, "implied_against": away}),
        pd.DataFrame({"game_id": games.game_id, "team": games.away_team,
                      "implied_for": away, "implied_against": home}),
    ], ignore_index=True)
