"""Scramble depth from all tracked offensive skill players, since BDB charts no route runners on scrambles."""

import pandas as pd

from football_transition.mdp_optimized.offensive_actions import bdb_tracking_receiver_depth as tracked

SKILL_POSITIONS = frozenset({"WR", "TE", "RB", "FB"})


def skill_player_depths(players: pd.DataFrame, positions: pd.DataFrame, time_points: pd.DataFrame) -> pd.DataFrame:
    """Mean and max depth past the line of offensive WR/TE/RB/FB at each play's tracked time point.

    ``players`` holds offensive tracking rows and ``positions`` maps ``nflId`` to roster ``position``. For a scramble
    the time point is the earlier of the scramble start and the no-throw cap, so depth is measured before the
    quarterback leaves the pocket. Blockers are included, which pulls the mean toward the line.
    """
    skill = positions.loc[positions.position.isin(SKILL_POSITIONS), ["nflId"]]
    return tracked.route_runner_depths(players.merge(skill, on="nflId"), time_points)
