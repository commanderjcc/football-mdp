"""Date-frozen team sack, turnover and explosive-play rates, shrunk to the league."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import HALF_LIFE_DAYS, Action

PRIOR_PLAYS = 200
EXPLOSIVE_YARDS = MappingProxyType({"run": 10, "dropback": 20})
ACTION_EVENTS: Mapping[Action, tuple[str, ...]] = MappingProxyType({
    "run": ("turnover", "explosive"),
    "dropback": ("sack", "turnover", "explosive"),
})
# Used only before any history exists.
LEAGUE_SEEDS = MappingProxyType({
    ("run", "turnover"): 0.01, ("run", "explosive"): 0.10,
    ("dropback", "sack"): 0.065, ("dropback", "turnover"): 0.025, ("dropback", "explosive"): 0.08,
})


def rare_event_flags(plays: pd.DataFrame) -> pd.DataFrame:
    """Add 0/1 event flags to prepared strength plays, leaving unknown sources missing."""
    flags = {name: pd.to_numeric(plays[name], errors="coerce") for name in ("sack", "interception", "fumble_lost")}
    turnover = (flags["interception"].eq(1) | flags["fumble_lost"].eq(1)).astype(float)
    turnover = turnover.where(turnover.eq(1) | (flags["interception"].notna() & flags["fumble_lost"].notna()))
    threshold = plays.action.map(EXPLOSIVE_YARDS)
    explosive = plays.yards_gained.ge(threshold).astype(float).where(plays.yards_gained.notna())
    return plays.assign(
        sack_event=flags["sack"].where(plays.action.eq("dropback")),
        turnover_event=turnover,
        explosive_event=explosive,
    )


@dataclass(frozen=True)
class Rate:
    rate: float
    weighted_plays: float = 0.0


@dataclass(frozen=True)
class PregameRates:
    game_date: date
    history_max_date: date | None
    league: Mapping[tuple[Action, str], float]
    offense: Mapping[tuple[Action, str, str], Rate]
    defense: Mapping[tuple[Action, str, str], Rate]

    def matchup(self, action: Action, event: str, offense: str, defense: str) -> tuple[float, Rate, Rate]:
        """League rate and the offense's and defense's shrunk rates; unseen teams get the league rate."""
        league = self.league[(action, event)]
        return (
            league,
            self.offense.get((action, event, offense), Rate(league)),
            self.defense.get((action, event, defense), Rate(league)),
        )


def pregame_rates(history: pd.DataFrame, game_date: date | str) -> PregameRates:
    """Recency-weighted rates from plays on dates strictly before the game.

    Each team rate is ``(weighted events + PRIOR_PLAYS * league) / (weighted plays
    + PRIOR_PLAYS)``. Rates are marginal, not opponent-adjusted.
    """
    day = pd.Timestamp(game_date).normalize()
    dates = pd.to_datetime(history.game_date).dt.normalize()
    if pd.isna(day) or dates.isna().any():
        raise ValueError("Pregame rates require known calendar dates")
    past = history.loc[dates.lt(day)].assign(weight=np.exp2(-(day - dates).dt.days / HALF_LIFE_DAYS))
    league: dict[tuple[Action, str], float] = {}
    offense: dict[tuple[Action, str, str], Rate] = {}
    defense: dict[tuple[Action, str, str], Rate] = {}
    for action, events in ACTION_EVENTS.items():
        for event in events:
            plays = past.loc[past.action.eq(action) & past[f"{event}_event"].notna()]
            hits = plays.weight * plays[f"{event}_event"]
            total = plays.weight.sum()
            base = float(hits.sum() / total) if total else LEAGUE_SEEDS[(action, event)]
            league[(action, event)] = base
            for role, store in (("posteam", offense), ("defteam", defense)):
                sums = pd.DataFrame({"w": plays.weight, "h": hits}).groupby(plays[role]).sum()
                for team, row in sums.iterrows():
                    store[(action, event, team)] = Rate(
                        float((row.h + PRIOR_PLAYS * base) / (row.w + PRIOR_PLAYS)), float(row.w),
                    )
    latest = dates.loc[dates.lt(day)].max()
    return PregameRates(
        day.date(), latest.date() if pd.notna(latest) else None,
        MappingProxyType(league), MappingProxyType(offense), MappingProxyType(defense),
    )
