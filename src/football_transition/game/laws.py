"""Discrete planning laws for the end-of-half game, read off the shipped simulator.

The possession solver plans with exact categorical laws instead of samples:

- scrimmage mechanism, integer-yard gain and sack laws, out-of-bounds rates,
  live-play time and turnover returns from the Bayesian ``ScrimmageKernel``;
- dead-ball runoff by tempo and timeout delay from ``BetweenPlayClock``;
- field-goal make probability, punt and kickoff laws, and try success rates
  from ``Models``.

Clock time is planned on a one-second grid. A continuous duration ``c`` is
split between ``floor(c)`` and ``ceil(c)`` so that its mean is preserved, and
every snap uses at least one second, so the clock always advances. Penalties
are not planned; the tournament plays the full simulator, penalties included,
so that omission is measured rather than assumed harmless.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import norm

from football_transition.core.live_time import MAX_LIVE_SECONDS
from football_transition.kernel.data import (
    N_BINS,
    SACK_BINS,
    TURNOVER_EDGES,
    turnover_zone,
)
from football_transition.kernel.sampler import MIN_LIVE_SECONDS, KernelParameters, integer_pmf
from football_transition.kicking.kickoff import rules_for_date
from football_transition.transition.clock import CALLERS, LEVELS, TEMPOS, ZONES, BetweenPlayClock, survival
from football_transition.transition.special_teams import (
    FIELD_GOAL_DISTANCE_ADD,
    FIELD_GOAL_SECONDS,
    KICK_TIMING_FALLBACK_SECONDS,
)
from football_transition.transition.step import KNEEL_SECONDS, SPIKE_SECONDS, Models

N_TIME_GROUPS = N_BINS + 3  # gain bins, incomplete, sack, turnover (the kernel's time groups)
INCOMPLETE, SACK, TURNOVER = N_BINS, N_BINS + 1, N_BINS + 2
QUANTILE_DRAWS = 400  # equal-probability points used to discretize continuous laws
FG_MAX_YARDLINE = 47  # attempts up to 65 yards
PUNT_MIN_YARDLINE = 30


def split_mass(values: np.ndarray, weights: np.ndarray | None = None, minimum: int = 0,
               size: int | None = None) -> np.ndarray:
    """Mean-preserving pmf on integers: each value's mass is split between its floor and ceiling."""
    values = np.asarray(values, dtype=float)
    weights = np.full(values.shape, 1.0 / values.size) if weights is None else np.asarray(weights, float)
    low = np.floor(values).astype(int)
    frac = values - low
    size = size or int(np.ceil(values.max())) + 2
    pmf = np.zeros(size)
    np.add.at(pmf, np.clip(low, 0, size - 1), weights * (1 - frac))
    np.add.at(pmf, np.clip(low + 1, 0, size - 1), weights * frac)
    if minimum:
        pmf[minimum] += pmf[:minimum].sum()
        pmf[:minimum] = 0
    return pmf / pmf.sum()


def table_pmf(table: np.ndarray) -> np.ndarray:
    """Integer-second pmf of a ``BetweenPlayClock`` quantile table (each level carries equal mass)."""
    return split_mass(np.maximum(np.asarray(table, float), 0.0))


def lower_table_pmf(table: np.ndarray) -> np.ndarray:
    """Integer pmf no draw from ``clock._sample(table)`` falls below: each stretch of the
    interpolated quantile function is moved down to its lower end, then to whole seconds."""
    table = np.maximum(np.asarray(table, float), 0.0)
    mass = np.diff(np.concatenate([[0.0], LEVELS, [1.0]]))
    at = np.floor(np.concatenate([table[:1], table])).astype(int)
    return np.bincount(at, weights=mass)


def drain_floor(clock: BetweenPlayClock) -> np.ndarray:
    """A pmf no drain-tempo runoff inside the two-minute warning falls below, in either zone."""
    tables = [clock.runoff_table("running", "drain", z) for z in ("final_2m", "final_minute")]
    return lower_table_pmf(np.minimum.reduce(tables))


def lognormal_pmf(mu: float, sigma: float, size: int) -> np.ndarray:
    u = (np.arange(QUANTILE_DRAWS) + 0.5) / QUANTILE_DRAWS
    seconds = np.clip(np.exp(mu + sigma * norm.ppf(u)), MIN_LIVE_SECONDS, MAX_LIVE_SECONDS)
    return split_mass(seconds, minimum=1, size=size)


def turnover_law(params: KernelParameters) -> tuple[np.ndarray, np.ndarray]:
    """Opponent start ``(2 mechanisms, 4 calls, 99 y, 99 opponent y)`` and return-TD ``(2, 4, 99)``.

    Mirrors ``ScrimmageKernel.sample``: a non-scoring return's net gain is uniform within a
    5-yard bin truncated to the legal field, and a ball downed in the old defense's end zone
    is a touchback at its 20.
    """
    turnover = params.turnover / params.turnover.sum(-1, keepdims=True)
    law = np.zeros((2, 4, 99, 99))
    td = np.zeros((2, 4, 99))
    for y in range(1, 100):
        z = int(turnover_zone(y))
        lo = np.maximum(TURNOVER_EDGES[:-1], y - 100 + 1)
        hi = TURNOVER_EDGES[1:]
        legal = lo < hi
        for m in range(2):
            for o in range(4):
                td[m, o, y - 1] = params.turnover_td[m, z, o]
                weights = np.where(legal, turnover[m, z, o], 0.0)
                weights = weights / weights.sum()
                for b in np.flatnonzero(weights):
                    gains = np.arange(lo[b], hi[b])
                    end = y - gains
                    end = np.where(end <= 0, 20, end)  # touchback
                    np.add.at(law[m, o, y - 1], 100 - end - 1, weights[b] / gains.size)
    return law, td


@dataclass(frozen=True)
class KickAtoms:
    """A kick's outcomes from the kicking team's view."""

    receiving: np.ndarray  # bool: the receiving team has the ball
    yardline: np.ndarray  # next possessing team's yardline_100 (0 for scores)
    points: np.ndarray  # kicking team's points (TD 6, safety ±2; -6 a return TD)
    seconds: np.ndarray  # integer clock consumption
    probability: np.ndarray
    blocked: np.ndarray  # bool: a blocked punt recovered by the kicking team keeps the down


@dataclass(frozen=True)
class PlanningLaws:
    quarter: int
    horizon: int
    mech: np.ndarray  # (4, 4, bands, 5)
    play: np.ndarray  # (4, 4, bands, gains) integer-yard pmf on GAIN_GRID
    sack: np.ndarray  # (4, 4, bands, gains)
    oob: np.ndarray  # (4, 17)
    time: np.ndarray  # (4, N_TIME_GROUPS, J) live-time pmf over integer seconds
    turnover: np.ndarray  # (2, 4, 99, 99)
    turnover_td: np.ndarray  # (2, 4, 99)
    runoff: dict[tuple[str, str], np.ndarray]  # (tempo, zone) -> pmf over integer seconds
    delay: dict[tuple[str, str], np.ndarray]  # (caller, zone) -> quantile table at clock.LEVELS
    field_goal: np.ndarray  # (horizon + 1, 99) make probability by snap clock and yardline
    punts: dict[int, KickAtoms]
    kickoffs: dict[str, KickAtoms]  # standard, onside, safety (free kick from the 20)
    tries: dict[str, float]
    kneel_seconds: int = 1
    spike_seconds: int = 1
    field_goal_seconds: int = int(FIELD_GOAL_SECONDS)
    drain_floor: np.ndarray | None = None  # pmf no drain runoff inside the two-minute warning falls below

    def delay_pmf(self, caller: str, zone: str, available: int) -> np.ndarray:
        """Timeout delay pmf conditional on the timeout coming before ``available`` seconds pass.

        As in ``BetweenPlayClock.advance``: draw from the table's quantile function below the
        boundary, or call the timeout at once when the table has no mass there. Integer splitting
        never reaches the boundary itself, so the timeout still leaves time on the clock.
        """
        table = self.delay[(caller, zone)]
        top = float(1 - survival(table, available))
        if top <= 0 or available <= 1:
            return np.array([1.0])
        u = (np.arange(QUANTILE_DRAWS) + 0.5) / QUANTILE_DRAWS * top
        pmf = split_mass(np.maximum(np.interp(u, LEVELS, table), 0.0), size=available + 1)
        pmf[available - 1] += pmf[available:].sum()
        return pmf[:available]

    @classmethod
    def build(cls, params: KernelParameters, models: Models, quarter: int, horizon: int) -> PlanningLaws:
        if quarter not in (2, 4):
            raise ValueError("The end-of-half game covers Q2 and Q4")
        limit = 120 if quarter == 2 else 300  # out-of-bounds stops the clock throughout
        if not 1 <= horizon <= limit:
            raise ValueError(f"Q{quarter} horizon must be 1..{limit} seconds")
        mech = params.mech / params.mech.sum(-1, keepdims=True)
        play = integer_pmf(params.gain, N_BINS)
        play = play / play.sum(-1, keepdims=True)
        sack = integer_pmf(params.sack, SACK_BINS)
        sack = sack / sack.sum(-1, keepdims=True)
        size = ceil(MAX_LIVE_SECONDS) + 2
        time = np.array([[lognormal_pmf(params.time_mu[o, g], params.time_sigma[o, g], size)
                          for g in range(N_TIME_GROUPS)] for o in range(4)])
        law, td = turnover_law(params)
        clock: BetweenPlayClock = models.clock
        runoff = {(t, z): table_pmf(clock.runoff_table("running", t, z)) for t in TEMPOS for z in ZONES}
        delay = {(c, z): np.asarray(clock.delay_table("running", c, z), float) for c in CALLERS for z in ZONES}
        context = models.context()
        field_goal = np.zeros((horizon + 1, 99))
        for y in range(1, FG_MAX_YARDLINE + 1):
            distance = y + FIELD_GOAL_DISTANCE_ADD
            for t in range(1, horizon + 1):
                field_goal[t, y - 1] = models.field_goal.predict_proba(
                    distance, quarter=quarter, quarter_seconds_remaining=t, **context)
        punts = {y: _punt_atoms(models, y) for y in range(PUNT_MIN_YARDLINE, 100)}
        kickoffs = {"standard": _kickoff_atoms(models, "standard", 35.0),
                    "onside": _kickoff_atoms(models, "onside", 35.0),
                    "safety": _kickoff_atoms(models, "standard", 20.0)}
        tries = dict(models.try_probabilities)
        return cls(quarter, horizon, mech, play, sack, params.oob, time, law, td, runoff, delay, field_goal,
                   punts, kickoffs, tries, kneel_seconds=max(1, round(KNEEL_SECONDS)),
                   spike_seconds=max(1, round(SPIKE_SECONDS)),
                   drain_floor=drain_floor(clock))


def _punt_atoms(models: Models, yardline: int) -> KickAtoms:
    law = models.punt.predict_proba(float(yardline), **models.context())
    rows = []
    for punt, p in law.items():
        seconds = KICK_TIMING_FALLBACK_SECONDS if punt.game_clock_seconds is None else punt.game_clock_seconds
        rows.append((punt.points == 0 and punt.possession == "receiving", punt.yardline_100 or 0, punt.points,
                     seconds, p, punt.outcome == "blocked"))
    return _atoms(rows)


def _kickoff_atoms(models: Models, kind: str, kick_from: float) -> KickAtoms:
    law = models.kickoff.transition_probabilities(
        quarter_seconds_remaining=900, kick_type=kind, kick_from_own_yard=kick_from,
        rules=models.kickoff_rules if models.kickoff_rules is not None else rules_for_date(models.game_date),
        **models.context())
    rows = []
    for kick, p in law.items():
        end = kick.endpoint
        seconds = KICK_TIMING_FALLBACK_SECONDS if kick.game_clock_seconds is None else kick.game_clock_seconds
        rows.append((end.kicking_points == 0 and end.possession == "receiving", end.yardline_100 or 0,
                     end.kicking_points, seconds, p, False))
    return _atoms(rows)


def _atoms(rows: list[tuple], horizon: int = 301) -> KickAtoms:
    """Merge outcomes that are identical once the clock consumption is capped beyond any horizon."""
    frame = pd.DataFrame(rows, columns=["receiving", "yardline", "points", "seconds", "p", "blocked"])
    frame["seconds"] = np.minimum(np.round(frame.seconds.astype(float)), horizon).astype(int)
    frame = frame.groupby(["receiving", "yardline", "points", "seconds", "blocked"], as_index=False).p.sum()
    frame = frame[frame.p > 1e-8]
    p = frame.p.to_numpy() / frame.p.sum()
    return KickAtoms(frame.receiving.to_numpy(bool), frame.yardline.to_numpy(int), frame.points.to_numpy(int),
                     frame.seconds.to_numpy(int), p, frame.blocked.to_numpy(bool))

