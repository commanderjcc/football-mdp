"""Observed and simulated consecutive-possession paths for issue 76.

A *path* starts at a real kickoff-start possession and follows the next two
scrimmage possessions in the same half. ``observed_paths`` reads them from
ordered nflverse play-by-play; ``simulate_path`` rolls the composed transition
forward from the matching seed state without ever resetting to real data.
Both sides are reduced to the same ``features`` so they can be compared.

Possessions are scrimmage-snap possessions: a kick-return touchdown gives the
returning team no snap, so the next possession belongs to the team that then
receives. A punt muffed and recovered by the punting team continues the same
possession on both sides (as in ``validate_drives.empirical_drives``).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd
from validate_drives import NFLVERSE_RESULT, SNAPS, start_state

from football_transition.core.rules import GameState, UnsupportedTransitionError, advance_period
from football_transition.transition import simulate_drive, step
from football_transition.transition.clock import EmpiricalClockPolicy

POSSESSIONS = 3  # the seed possession plus the next two
KICKOFF_SPOT = 35.0  # receiving-team yardline_100 of a standard kickoff


def game_seconds(quarter: int, seconds_remaining: float) -> float:
    """Regulation seconds remaining in the game, from the quarter clock."""
    if quarter not in (1, 2, 3, 4):
        raise ValueError("regulation quarters only")
    return (4 - quarter) * 900.0 + float(seconds_remaining)


def half(quarter: int) -> int:
    return 1 if quarter <= 2 else 2 if quarter <= 4 else 3


@dataclass
class Possession:
    team: str
    opponent: str
    yardline_100: float
    quarter: int
    game_seconds: float
    scores: dict[str, int]
    result: str
    transition: str | None = None
    last_play: str | None = None
    order: float | None = None  # order_sequence of the first snap
    drive: float | None = None  # nflverse fixed_drive


@dataclass
class Path:
    """Possession starts (≤3), results of all but the last, and the horizon score."""

    receiver: str
    seed_seconds: float
    seed_scores: dict[str, int]
    starts: list[Possession] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    status: str = "complete"  # complete | half_end | unsupported | play_limit
    horizon_scores: dict[str, int] | None = None


def game_possessions(pbp: pd.DataFrame) -> dict[str, list[Possession]]:
    """Ordered scrimmage possessions per game, with muffed-punt continuations joined."""
    # Tries (two-point attempts, try no_plays) have no down and are not possessions.
    snaps = pbp[pbp.posteam.notna() & pbp.play_type.isin(SNAPS) & pbp.qtr.isin([1, 2, 3, 4, 5])
                & pbp.down.isin([1, 2, 3, 4])]
    snaps = snaps.sort_values(["game_id", "order_sequence"])
    groups = snaps.groupby(["game_id", "fixed_drive"], sort=False)
    last_play = groups.tail(1).set_index(["game_id", "fixed_drive"]).play_type
    games: dict[str, list[Possession]] = {}
    for row in groups.head(1).itertuples():
        current = Possession(
            row.posteam, row.defteam, float(row.yardline_100), int(row.qtr),
            float(row.game_seconds_remaining) if row.qtr <= 4 else -1.0,
            {row.posteam: int(row.posteam_score), row.defteam: int(row.defteam_score)},
            NFLVERSE_RESULT.get(row.fixed_drive_result, "other"), row.drive_start_transition,
            last_play[(row.game_id, row.fixed_drive)], float(row.order_sequence), float(row.fixed_drive))
        game = games.setdefault(row.game_id, [])
        previous = game[-1] if game else None
        if (previous is not None and previous.last_play == "punt" and previous.team == current.team
                and current.transition in {"MUFFED_PUNT", "FUMBLE"}):
            previous.result, previous.last_play = current.result, current.last_play
            continue
        game.append(current)
    for game in games.values():
        for possession in game:
            # simulate_drive labels any drive ending in a punt "punt", even a return touchdown.
            if possession.last_play == "punt":
                possession.result = "punt"
    return games


def half_end_scores(pbp: pd.DataFrame) -> dict[tuple[str, int], dict[str, int]]:
    """Post-play score at the last recorded play of each regulation half."""
    plays = pbp[pbp.qtr.isin([1, 2, 3, 4])].sort_values(["game_id", "order_sequence"])
    plays = plays.assign(half=np.where(plays.qtr <= 2, 1, 2))
    last = plays.groupby(["game_id", "half"]).tail(1)
    return {(r.game_id, int(r.half)): {r.home_team: int(r.total_home_score), r.away_team: int(r.total_away_score)}
            for r in last.itertuples()}


def observed_path(game: list[Possession], kick_order: float, seed: Path, halves: dict, game_id: str) -> Path:
    """The real possessions after the kickoff at ``kick_order``, censored at the half."""
    h = half_of_seconds(seed.seed_seconds)
    path = Path(seed.receiver, seed.seed_seconds, dict(seed.seed_scores))
    following = [p for p in game if p.order > kick_order]
    for possession in following[:POSSESSIONS]:
        if possession.quarter > 4 or half(possession.quarter) != h:
            break
        if path.starts:
            path.results.append(path.starts[-1].result)
        path.starts.append(possession)
    if len(path.starts) == POSSESSIONS:
        path.horizon_scores = dict(path.starts[-1].scores)
    else:
        if path.starts:
            path.results.append(path.starts[-1].result)
        path.status = "half_end"
        path.horizon_scores = halves.get((game_id, h))
    return path


def half_of_seconds(game_seconds_remaining: float) -> int:
    return 1 if game_seconds_remaining > 1800 else 2


def _record(state: GameState, kicked: bool) -> Possession:
    return Possession(state.offense, state.defense, float(state.yardline_100), state.quarter,
                      game_seconds(state.quarter, state.seconds_remaining), dict(state.scores), "",
                      "KICKOFF" if kicked else "OTHER")


def _to_scrimmage(state, policy, kernel, models, rng, clock_policy, flags, at_snap):
    """Play non-scrimmage phases until the next snap.

    Returns (state, status, kicked): status is None at a snap, and ``kicked``
    says whether a kickoff or free kick preceded it.
    """
    kicked = False
    for _ in range(50):
        if state.phase == "final":
            return state, "half_end", kicked
        if state.phase == "period_end":
            if state.quarter in (2, 4):
                return state, "half_end", kicked
            state, at_snap = advance_period(state), True
            continue
        if state.phase == "scrimmage":
            if at_snap:
                return state, None, kicked
            state, at_snap = models.clock.advance(state, clock_policy(state, rng), rng).state, True
            continue
        kicker = state.offense if state.phase in ("kickoff", "free_kick") else None
        action, defense = policy(state, rng)
        result = step(state, action, defense, rng, kernel=kernel, models=models)
        if kicker is not None:
            # nflverse labels a kicking-team recovery as a fumble/onside start, not KICKOFF.
            kicked = result.state.offense != kicker or result.state.phase != "scrimmage"
        for key in ("rules_gap", "foul_unadministered", "timing_fallback"):
            if result.info.get(key):
                flags[key] += 1
        state, at_snap = result.state, False
    return state, "play_limit", kicked


def simulate_path(state: GameState, receiver: str, policy, kernel, models, rng, clock_policy=None,
                  seed_after_kickoff: bool = False) -> tuple[Path, dict]:
    """Roll the composed transition from a kickoff or first-snap seed for three possessions.

    A kickoff seed (``state.phase == "kickoff"``) simulates the kick itself; a
    first-snap seed starts at the receiving possession (``seed_after_kickoff``
    marks that it followed a real kickoff).
    Never resets to real data; stops at the end of the seed's half.
    """
    clock_policy = clock_policy or EmpiricalClockPolicy(models.clock)
    flags: Counter = Counter()
    path = Path(receiver, game_seconds(state.quarter, state.seconds_remaining), dict(state.scores))
    try:
        state, status, kicked = _to_scrimmage(state, policy, kernel, models, rng, clock_policy, flags,
                                              at_snap=True)
        if not kicked:
            kicked = seed_after_kickoff
        while status is None:
            path.starts.append(_record(state, kicked))
            if len(path.starts) == POSSESSIONS:
                break
            drive = simulate_drive(state, policy, rng, kernel=kernel, models=models, clock_policy=clock_policy)
            path.results.append(drive.result)
            if drive.detail == "end_of_half":
                state, status = drive.state, "half_end"
                break
            state, status, kicked = _to_scrimmage(drive.state, policy, kernel, models, rng, clock_policy, flags,
                                          at_snap=False)
    except UnsupportedTransitionError as error:
        path.status = "unsupported"
        flags[f"unsupported: {error}"] += 1
        return path, dict(flags)
    if status is not None:
        path.status = status
        if len(path.results) < len(path.starts):
            # Half ran out before this possession's drive could be played.
            path.results.append("other")
    path.horizon_scores = dict(state.scores)
    return path, dict(flags)


def features(path: Path) -> dict:
    """Comparable summary; quantities that a censored path never reached are None."""
    receiver = path.receiver
    starts, results = path.starts, path.results
    out = {"status": path.status, "possessions": len(starts),
           "result0": results[0] if results else None,
           "result1": results[1] if len(results) > 1 else None,
           "start0_yardline": starts[0].yardline_100 if starts else None,
           "elapsed_seed_0": path.seed_seconds - starts[0].game_seconds if starts else None,
           "start1_same_team": (starts[1].team == receiver) if len(starts) > 1 else None,
           "start1_yardline": starts[1].yardline_100 if len(starts) > 1 else None,
           "elapsed_0_1": starts[0].game_seconds - starts[1].game_seconds if len(starts) > 1 else None,
           "start2_yardline": starts[2].yardline_100 if len(starts) > 2 else None,
           "elapsed_1_2": starts[1].game_seconds - starts[2].game_seconds if len(starts) > 2 else None}
    for i in (1, 2):
        start = starts[i] if len(starts) > i else None
        kicked = start is not None and start.transition == "KICKOFF"
        out[f"start{i}_after_kickoff"] = None if start is None else kicked
        out[f"start{i}_yardline_after_kickoff"] = start.yardline_100 if start is not None and kicked else None
        out[f"start{i}_yardline_no_kickoff"] = start.yardline_100 if start is not None and not kicked else None
    scores = path.horizon_scores
    if scores is not None and path.status in ("complete", "half_end"):
        opponent = next(team for team in path.seed_scores if team != receiver)
        out["points_for"] = scores[receiver] - path.seed_scores[receiver]
        out["points_against"] = scores[opponent] - path.seed_scores[opponent]
    else:
        out["points_for"] = out["points_against"] = None
    return out


def kickoff_cohort(pbp: pd.DataFrame, mode: str = "kickoff") -> tuple[list[dict], dict[str, int]]:
    """Regular-season regulation kickoffs from the 35 that the simulator supports.

    ``mode="kickoff"`` seeds the simulation at the kick; ``mode="first_snap"``
    seeds it at the receiving team's first snap after the real kick (for rule
    eras the kickoff model does not support). Returns seeds (game, seed state,
    observed path) and the count of every exclusion, so attrition is explicit.
    """
    if mode not in ("kickoff", "first_snap"):
        raise ValueError(mode)
    snap_rows = pbp.set_index(["game_id", "order_sequence"])
    kicks = pbp[pbp.play_type.eq("kickoff")].sort_values(["game_id", "order_sequence"])
    games = game_possessions(pbp)
    halves = half_end_scores(pbp)
    excluded: Counter = Counter()
    seeds = []
    for row in kicks.itertuples():
        reason = ("postseason" if row.season_type != "REG" else
                  "overtime" if row.qtr not in (1, 2, 3, 4) else
                  # Offsetting-penalty no-plays have penalty NaN; any non-zero value is a penalty.
                  "kick_penalty" if row.penalty != 0 else
                  "onside" if "onside" in str(row.desc).lower() else
                  "not_from_35" if row.yardline_100 != KICKOFF_SPOT else
                  "zero_clock" if row.quarter_seconds_remaining <= 0 else
                  "missing_state" if pd.isna(row.posteam) or pd.isna(row.posteam_timeouts_remaining) else None)
        if reason:
            excluded[reason] += 1
            continue
        receiver, kicker = row.posteam, row.defteam
        state = GameState(kicker, receiver, 65.0, offense_score=int(row.defteam_score),
                          defense_score=int(row.posteam_score), quarter=int(row.qtr),
                          seconds_remaining=float(row.quarter_seconds_remaining), phase="kickoff",
                          offense_timeouts=int(row.defteam_timeouts_remaining),
                          defense_timeouts=int(row.posteam_timeouts_remaining))
        seed = Path(receiver, game_seconds(state.quarter, state.seconds_remaining), dict(state.scores))
        observed = observed_path(games.get(row.game_id, []), float(row.order_sequence), seed, halves, row.game_id)
        if mode == "first_snap":
            first = observed.starts[0] if observed.starts else None
            if (first is None or first.team != receiver or first.transition != "KICKOFF"
                    or first.drive != float(row.fixed_drive)):
                excluded["no_receiving_kickoff_drive"] += 1
                continue
            snap = snap_rows.loc[(row.game_id, first.order)]
            snap = pd.Series(snap, name=(row.game_id, first.order))
            state = start_state(SimpleNamespace(**snap.to_dict()))
            seed = Path(receiver, first.game_seconds, dict(first.scores))
            observed = observed_path(games[row.game_id], float(row.order_sequence), seed, halves, row.game_id)
        if observed.horizon_scores is None:
            excluded["missing_half_score"] += 1
            continue
        seeds.append({"game_id": row.game_id, "week": int(row.week), "state": state, "observed": observed,
                      "after_kickoff": mode == "first_snap"})
    return seeds, dict(excluded)
