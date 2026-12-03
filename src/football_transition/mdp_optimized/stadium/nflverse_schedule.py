"""Game-level stadium context from the nflverse schedules table."""

from __future__ import annotations

import pandas as pd

SCHEDULE_COLUMNS = ("game_id", "season", "home_team", "away_team", "location", "roof", "surface",
                    "stadium_id", "stadium")
STADIUM_FEATURES = ("offense_side", "surface_type", "roof_status")
_SURFACES = {
    "grass": "grass",
    "dessograss": "grass",  # Natural grass with synthetic reinforcement.
    "a_turf": "turf",
    "astroplay": "turf",
    "astroturf": "turf",
    "fieldturf": "turf",
    "matrixturf": "turf",
    "sportturf": "turf",
}
_ROOFS = {"outdoors": "outdoors", "dome": "dome", "open": "retractable_open", "closed": "retractable_closed"}


def _normalize(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.lower().replace("", pd.NA)


def add_stadium_features(plays: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Add context using game_id and the play's posteam, preserving row order and index.

    Schedule location is authoritative for neutral overrides, including Super Bowls
    played in a participant's own stadium. Home and away reflect the designation
    of that game even when the two clubs share a venue. Unavailable or unrecognized
    values are ``unknown``. The schedule must contain one row per non-null game_id.
    """
    games = schedule.set_index("game_id")
    if games.index.hasnans:
        raise ValueError("Schedule game_id cannot be missing")
    if not games.index.is_unique:
        raise ValueError("Schedule contains duplicate game_id values")
    location = _normalize(plays.game_id.map(games.location))
    offense = _normalize(plays.posteam)
    home = _normalize(plays.game_id.map(games.home_team))
    away = _normalize(plays.game_id.map(games.away_team))
    is_home = offense.eq(home).fillna(False)
    is_away = offense.eq(away).fillna(False)
    valid_teams = home.ne(away).fillna(False)
    nominal_home = location.eq("home").fillna(False) & valid_teams
    neutral = location.eq("neutral").fillna(False) & valid_teams & (is_home | is_away)
    side = pd.Series("unknown", index=plays.index, dtype="string")
    side.loc[nominal_home & is_home] = "home"
    side.loc[nominal_home & is_away] = "away"
    side.loc[neutral] = "neutral"
    return plays.assign(
        offense_side=side,
        surface_type=_normalize(plays.game_id.map(games.surface)).map(_SURFACES).fillna("unknown"),
        roof_status=_normalize(plays.game_id.map(games.roof)).map(_ROOFS).fillna("unknown"),
    )
