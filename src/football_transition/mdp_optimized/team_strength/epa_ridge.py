"""Date-frozen run and dropback team ratings in expected points or success rate.

This reuses the opponent-adjusted ridge, decay and shrinkage from
``opponent_adjusted_rolling`` and changes only the per-play target.
"""

from __future__ import annotations

from datetime import date
from types import MappingProxyType

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import (
    RAW_COLUMNS as YARDS_RAW_COLUMNS,
)
from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import (
    PregameStrengths,
    pregame_strengths,
    prepare_strength_plays,
)

TARGETS = ("epa", "success")
RAW_COLUMNS = (*YARDS_RAW_COLUMNS, *TARGETS)
# Used only before any history exists.
SEEDS = MappingProxyType({
    "epa": MappingProxyType({"run": 0.0, "dropback": 0.0}),
    "success": MappingProxyType({"run": 0.4, "dropback": 0.45}),
})


def prepare_epa_plays(raw: pd.DataFrame) -> pd.DataFrame:
    """The yards cohort plus nflverse ``epa`` and ``success``, unknown values kept missing."""
    plays = prepare_strength_plays(raw)
    for target in TARGETS:
        values = pd.to_numeric(raw.loc[plays.index, target], errors="coerce")
        plays[target] = values.where(np.isfinite(values))
    return plays


def pregame_epa_strengths(history: pd.DataFrame, game_date: date | str, target: str = "epa") -> PregameStrengths:
    """Ridge offsets in the target's units, using only dates strictly before the game."""
    if target not in TARGETS:
        raise ValueError(f"Unsupported target {target!r}")
    return pregame_strengths(history, game_date, target=target, seeds=SEEDS[target])
