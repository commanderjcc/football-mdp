"""Date-frozen run and dropback team ratings in yards per play."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd

Action = Literal["run", "dropback"]
ACTIONS: tuple[Action, ...] = ("run", "dropback")
HALF_LIFE_DAYS = 180
PRIOR_PLAYS = 200
LEAGUE_SEEDS = MappingProxyType({"run": 4.5, "dropback": 6.0})
EXCLUSION_FLAGS = (
    "penalty", "play_deleted", "qb_kneel", "qb_spike", "two_point_attempt",
    "extra_point_attempt", "kickoff_attempt", "punt_attempt", "field_goal_attempt",
)
RAW_COLUMNS = (
    "game_id", "play_id", "game_date", "season", "posteam", "defteam", "play_type", "play_type_nfl",
    "qb_dropback", "qb_scramble", "sack", "yards_gained", "interception", "fumble_lost", *EXCLUSION_FLAGS,
)


def prepare_strength_plays(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep clean scrimmage plays and preserve unknown targets and team labels."""
    broad = raw.play_type.isin(("run", "pass"))
    excluded = raw[list(EXCLUSION_FLAGS)].eq(1).any(axis=1)
    excluded |= raw.play_type_nfl.isin(("PENALTY", "NO_PLAY"))
    plays = raw.loc[broad & ~excluded, list(RAW_COLUMNS)].copy()
    if plays[["game_id", "play_id"]].isna().any().any() or plays.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Strength cohort requires unique, known game_id/play_id keys")
    dropbacks = plays.play_type.eq("pass") | plays[["qb_dropback", "qb_scramble", "sack"]].eq(1).any(axis=1)
    plays["action"] = np.where(dropbacks, "dropback", "run")
    yards = pd.to_numeric(plays.yards_gained, errors="coerce")
    plays["yards_gained"] = yards.where(np.isfinite(yards))
    return plays[[
        "game_id", "play_id", "game_date", "season", "posteam", "defteam",
        "action", "yards_gained", "sack", "qb_scramble", "interception", "fumble_lost",
    ]]


@dataclass(frozen=True)
class TeamRating:
    strength: float = 0.0
    weighted_plays: float = 0.0
    unadjusted_strength: float = 0.0


@dataclass(frozen=True)
class MatchupStrength:
    league_yards: float
    offense: TeamRating
    defense: TeamRating


@dataclass(frozen=True)
class PregameStrengths:
    game_date: date
    history_max_date: date | None
    league: Mapping[Action, float]
    offense: Mapping[tuple[Action, str], TeamRating]
    defense: Mapping[tuple[Action, str], TeamRating]

    def matchup(self, action: Action, offense: str, defense: str) -> MatchupStrength:
        """Side offsets are positive for better offense or more yards prevented."""
        return MatchupStrength(
            self.league[action],
            self.offense.get((action, offense), TeamRating()),
            self.defense.get((action, defense), TeamRating()),
        )


def _fit_action(
    pairs: pd.DataFrame, league: float,
) -> tuple[dict[str, TeamRating], dict[str, TeamRating]]:
    """Solve the weighted ridge equations from matchup counts and target sums."""
    offenses = pd.Index(pairs.posteam.unique())
    defenses = pd.Index(pairs.defteam.unique())
    offense_index = offenses.get_indexer(pairs.posteam)
    defense_index = len(offenses) + defenses.get_indexer(pairs.defteam)
    size = len(offenses) + len(defenses)
    counts = pairs.weight.to_numpy()
    residual = pairs.weighted_yards.to_numpy() - league * counts

    # Internally the two offsets both add to expected yards. Flip the defensive
    # sign at the API boundary so positive strength always denotes better play.
    support = np.zeros(size)
    rhs = np.zeros(size)
    for index in (offense_index, defense_index):
        np.add.at(support, index, counts)
        np.add.at(rhs, index, residual)
    normal = np.diag(support + PRIOR_PLAYS)
    np.add.at(normal, (offense_index, defense_index), counts)
    np.add.at(normal, (defense_index, offense_index), counts)
    adjusted = np.linalg.solve(normal, rhs)
    unadjusted = rhs / (support + PRIOR_PLAYS)
    offense = {
        team: TeamRating(float(adjusted[i]), float(support[i]), float(unadjusted[i]))
        for i, team in enumerate(offenses)
    }
    defense = {
        team: TeamRating(float(-adjusted[i]), float(support[i]), float(-unadjusted[i]))
        for i, team in enumerate(defenses, start=len(offenses))
    }
    return offense, defense


def pregame_strengths(
    history: pd.DataFrame,
    game_date: date | str,
    target: str = "yards_gained",
    seeds: Mapping[Action, float] = LEAGUE_SEEDS,
) -> PregameStrengths:
    """Fit from prepared plays on dates strictly before the requested game date.

    Current and future rows may be present in history and cannot enter the fit.
    An unknown target never updates the league or team ratings. A known target
    with unknown team labels updates only the league average. The default
    target is yards gained; sibling strategies reuse the fit with other targets.
    """
    day = pd.Timestamp(game_date).normalize()
    dates = pd.to_datetime(history.game_date).dt.normalize()
    if pd.isna(day) or dates.isna().any():
        raise ValueError("Pregame strength requires known calendar dates")
    if dates.groupby(history.game_id).nunique().gt(1).any():
        raise ValueError("A game must have one calendar date")
    eligible = dates.lt(day) & history[target].notna()
    past = history.loc[eligible, ["action", "posteam", "defteam", target]].copy()
    past["weight"] = np.exp2(-(day - dates.loc[eligible]).dt.days / HALF_LIFE_DAYS)
    past["weighted_yards"] = past.weight * past[target]
    league: dict[Action, float] = {}
    offense: dict[tuple[Action, str], TeamRating] = {}
    defense: dict[tuple[Action, str], TeamRating] = {}
    for action in ACTIONS:
        plays = past.loc[past.action.eq(action)]
        weight = plays.weight.sum()
        league[action] = float(plays.weighted_yards.sum() / weight) if weight else seeds[action]
        pairs = plays.groupby(["posteam", "defteam"])[["weight", "weighted_yards"]].sum().reset_index()
        if not pairs.empty:
            attack, prevention = _fit_action(pairs, league[action])
            offense.update({(action, team): rating for team, rating in attack.items()})
            defense.update({(action, team): rating for team, rating in prevention.items()})
    latest = dates.loc[eligible].max()
    return PregameStrengths(
        day.date(), latest.date() if pd.notna(latest) else None,
        MappingProxyType(league), MappingProxyType(offense), MappingProxyType(defense),
    )
