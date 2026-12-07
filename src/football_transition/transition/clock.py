"""Between-play clock: the game-clock transition from a dead ball to the next snap.

``step`` returns the state at the dead ball after a play's *live* time. This
module moves that state to the next snap. It takes two clock decisions, the
offense's tempo and an optional timeout, and applies NFL Rule 4 administration:

- ``snap`` restart: the clock is stopped until the snap, so no game time runs.
- ``running`` / ``ready`` restart: the clock runs from the dead ball (``running``)
  or from the ready-for-play signal (``ready``) until the snap. The runoff is drawn
  from the empirical distribution for the tempo:
  ``hurry`` (no huddle), ``normal`` (huddle) or ``drain`` (snap with 3 s or less on
  the 40 s play clock).
- Ready-for-play restarts following a penalty use their own empirical runoff
  tables. The game clock stays stopped during administration.
- A timeout stops a running clock after an empirical delay and charges the
  caller. The clock then starts on the snap.
- The two-minute warning stops a running clock at 2:00 in Q2 and Q4. A timeout
  that would come after the warning is not charged. ``rules.apply_outcome``
  handles a live play that crosses 2:00.
- The clock reaching 0:00 ends the period.

Runoff and timeout-delay distributions are quantile tables by restart, tempo or
caller, and clock zone (final minute, final 2:00, 2:40-2:00, earlier). ``EmpiricalClockPolicy``
replays observed tempo and timeout choices with ridge-regularised logistic models
of the quarter clock (finer near the end of each half), the score margin, their
interaction, the restart and the timeouts each team holds. A strategic
controller can pass its own ``ClockDecision`` instead. The fit, held-out checks
and label definitions are in ``reports/between-play-clock/results.md``. Not
covered: 10-second runoffs (penalty and injury administration), overtime, and
the play clock as a separate state (delay-of-game fouls are left to the penalty
model).

Refit with ``uv run python -m football_transition.transition.clock --raw-root data/raw``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from football_transition.core.chronology import order_plays
from football_transition.core.live_time import live_time_labels
from football_transition.core.rules import ClockRestart, GameState

from .penalty_clock import PLAY_CLOCK_LIMITS, fit_penalty_timing

Tempo = Literal["hurry", "normal", "drain"]
Caller = Literal["offense", "defense"]
TEMPOS: tuple[Tempo, ...] = ("hurry", "normal", "drain")
CALLERS: tuple[Caller, ...] = ("offense", "defense")
RESTARTS: tuple[ClockRestart, ...] = ("running", "ready", "snap")
WARNING_SECONDS = 120.0
TIMEOUTS_PER_HALF = 3
DRAIN_PLAY_CLOCK = 37.0  # play-clock seconds used: a drain snap leaves 3 s or less of the 40
MAX_PLAY_CLOCK = 45.0  # longer dead-ball-to-snap gaps on a running clock are stoppages
# Quarter-clock buckets for Q2 and Q4 (upper edges, seconds); Q1 and Q3 share one bucket.
CLOCK_EDGES = (30, 60, 120, 160, 180, 300, 480, 600)
# Score margin buckets from the offense's view: trail 17+, 9-16, 1-8, tied, lead 1-8, 9-16, 17+.
MARGIN_EDGES = (-17, -9, -1, 0, 8, 16)
ZONES = ("final_minute", "final_2m", "pre_warning", "early")  # runoff and delay table zones
PRE_WARNING_SECONDS = 160.0  # Q2/Q4 offenses this close to 2:00 often run the clock to the warning
# Quantile levels of the stored tables. The extreme 0.5% in each tail is held at the endpoints.
LEVELS = np.linspace(0.005, 0.995, 100)
MIN_RUNOFF_CELL = 100
MIN_DELAY_CELL = 30
CHOICE_C = 1.0  # inverse ridge strength of the choice models, chosen on 2024 log loss
EM_ITERATIONS = 25  # tempo of runoffs cut short by the warning or the period end is resolved by EM
TRAIN_SEASONS = (2022, 2023)  # 2021 has no end_clock_time, so no dead-ball clock
CLOCK_SNAPS = frozenset({"run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike"})

N_CLOCK = 1 + 2 * (len(CLOCK_EDGES) + 1)
N_MARGIN = len(MARGIN_EDGES) + 1
# Feature blocks: clock, margin, clock x margin, restart, restart x clock, own timeouts,
# own timeouts x zone, opponent timeouts.
_BLOCKS = (N_CLOCK, N_MARGIN, N_CLOCK * N_MARGIN, 3, 3 * N_CLOCK, 4, 4 * len(ZONES), 4)
_OFFSETS = np.concatenate([[0], np.cumsum(_BLOCKS)])
N_FEATURES = int(_OFFSETS[-1])


def clock_bucket(quarter: int, seconds: float) -> int:
    if quarter not in (2, 4):
        return 0
    return 1 + (quarter == 4) * (len(CLOCK_EDGES) + 1) + int(np.searchsorted(CLOCK_EDGES, seconds, side="left"))


def margin_bucket(differential: float) -> int:
    return int(np.searchsorted(MARGIN_EDGES, differential, side="left"))


def clock_zone(quarter: int, seconds: float) -> str:
    if quarter in (2, 4) and seconds <= 60:
        return "final_minute"
    if quarter in (2, 4) and seconds <= WARNING_SECONDS:
        return "final_2m"
    if quarter in (2, 4) and seconds <= PRE_WARNING_SECONDS:
        return "pre_warning"
    return "early"


def features(quarter: int, seconds: float, differential: float, restart: str, own_timeouts: int,
             opponent_timeouts: int) -> np.ndarray:
    """Active one-hot columns of the choice models' design (see ``_BLOCKS``)."""
    c, m, r = clock_bucket(quarter, seconds), margin_bucket(differential), RESTARTS.index(restart)
    z = ZONES.index(clock_zone(quarter, seconds))
    own, opp = int(own_timeouts), int(opponent_timeouts)
    return _OFFSETS[:-1] + np.array([c, m, c * N_MARGIN + m, r, r * N_CLOCK + c, own, own * len(ZONES) + z, opp])


@dataclass(frozen=True)
class ClockDecision:
    tempo: Tempo = "normal"
    timeout: Caller | None = None

    def __post_init__(self) -> None:
        if self.tempo not in TEMPOS:
            raise ValueError(f"Unknown tempo: {self.tempo}")
        if self.timeout not in {None, *CALLERS}:
            raise ValueError(f"Unknown timeout caller: {self.timeout}")


@dataclass(frozen=True)
class ClockResult:
    state: GameState
    runoff_seconds: float  # game-clock seconds between the dead ball and the snap
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Choice:
    """Logistic choice model: rows of ``coef`` are classes (one row for a binary model)."""

    coef: np.ndarray  # (classes, N_FEATURES)
    intercept: np.ndarray  # (classes,)

    def probabilities(self, active: np.ndarray) -> np.ndarray:
        """Class probabilities for one row of active columns, or for each row of a 2-D array."""
        logits = self.intercept[:, None] + self.coef[:, np.atleast_2d(active)].sum(axis=2)
        if len(logits) == 1:
            p = 1 / (1 + np.exp(-logits))
        else:
            e = np.exp(logits - logits.max(axis=0))
            p = e / e.sum(axis=0)
        return p[:, 0] if np.ndim(active) == 1 else p.T

    @classmethod
    def fit(cls, rows: np.ndarray, target: np.ndarray, classes: tuple[str, ...] | None = None,
            weight: np.ndarray | None = None) -> Choice:
        design = sparse.csr_matrix((np.ones(rows.size), rows.ravel(), np.arange(0, rows.size + 1, rows.shape[1])),
                                   shape=(len(rows), N_FEATURES))
        y = target if classes is None else np.array([classes.index(t) for t in target])
        model = LogisticRegression(C=CHOICE_C, max_iter=2000).fit(design, y, sample_weight=weight)
        if classes is not None and list(model.classes_) != list(range(len(classes))):
            raise ValueError("Every tempo needs training rows")
        return cls(model.coef_, model.intercept_)


def _cell(*parts: str) -> str:
    return "|".join(parts)


def km_quantiles(times: np.ndarray, censored: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Weighted Kaplan-Meier quantiles at LEVELS; a censored time means the runoff was at least that long."""
    times, censored = np.clip(np.asarray(times, float), 0, None), np.asarray(censored, bool)
    weight = np.ones(len(times)) if weight is None else np.asarray(weight, float)
    order = np.lexsort((censored, times))  # at a tie, events leave the risk set before censorings
    times, censored, weight = times[order], censored[order], weight[order]
    at_risk = np.cumsum(weight[::-1])[::-1]
    cdf = 1 - np.cumprod(np.where(censored, 1.0, 1 - weight / at_risk))
    return times[np.minimum(np.searchsorted(cdf, LEVELS - 1e-12), len(times) - 1)]


def survival(table: np.ndarray, x: np.ndarray | float) -> np.ndarray:
    """P(value >= x) under a quantile table: a runoff that reaches a boundary exactly counts."""
    x = np.asarray(x, float)
    inside = 1 - np.interp(np.nextafter(x, -np.inf), table, LEVELS)
    return np.where(x <= table[0], 1.0, np.where(x > table[-1], 0.0, inside))


def _sample(table: np.ndarray, rng: np.random.Generator, below: float | None = None) -> float:
    """Draw from a quantile table, optionally conditional on a value below ``below``.

    With no table mass below ``below`` the draw is 0: the event happens at once.
    """
    top = 1.0 if below is None else float(1 - survival(table, below))
    if top <= 0:
        return 0.0
    return float(np.interp(rng.random() * top, LEVELS, table))


def _zoned_tables(frame: pd.DataFrame, by: str, min_cell: int, quantiles) -> dict[str, np.ndarray]:
    tables = {}
    for (restart, key), group in frame.groupby(["restart", by]):
        for zone, part in (("any", group), *((z, group[group.zone == z]) for z in ZONES)):
            if (part.weight.sum() if "weight" in part else len(part)) >= min_cell:
                tables[_cell(restart, key, zone)] = quantiles(part)
    return tables


@dataclass(frozen=True)
class BetweenPlayClock:
    runoff: dict[str, np.ndarray]  # "restart|tempo|zone" (or "any") -> quantiles at LEVELS
    delay: dict[str, np.ndarray]  # "restart|caller|zone" (or "any") -> quantiles at LEVELS
    tempo: Choice  # classes TEMPOS
    timeout: dict[str, Choice]  # caller -> P(timeout | caller holds one)
    penalty_runoff: dict[str, np.ndarray] = field(default_factory=dict, kw_only=True)

    # ---------------------------------------------------------------- lookup

    def runoff_table(self, restart: str, tempo: str, zone: str) -> np.ndarray:
        return _lookup(self.runoff, restart, tempo, zone)

    def delay_table(self, restart: str, caller: str, zone: str) -> np.ndarray:
        keys = (_cell(restart, caller, zone), _cell(restart, caller, "any"), _cell("running", caller, "any"))
        return next(self.delay[k] for k in keys if k in self.delay)

    # ---------------------------------------------------------------- transition

    def advance(self, state: GameState, decision: ClockDecision, rng: np.random.Generator) -> ClockResult:
        """Move a dead-ball state to the next snap. The result's ``clock_restart`` is ``snap``."""
        if state.phase != "scrimmage":
            if decision.timeout is not None:
                raise ValueError("Timeouts are modelled only before a scrimmage snap")
            return ClockResult(state, 0.0, {"clock_event": "no_clock"})
        caller = decision.timeout
        if caller is not None and _timeouts(state, caller) == 0:
            raise ValueError(f"The {caller} has no timeouts left")
        restart: ClockRestart = state.clock_restart
        dead = state.seconds_remaining
        zone = clock_zone(state.quarter, dead)
        penalty_kind = state.clock_context or ""
        limit = PLAY_CLOCK_LIMITS.get(penalty_kind, np.inf) if restart == "ready" else np.inf
        if restart == "snap":
            elapsed = 0.0
        elif caller is not None:
            # Observed timeouts all came before the warning or the period end, so the
            # delay is drawn conditional on that: a chosen timeout is charged.
            boundary = WARNING_SECONDS if state.quarter in {2, 4} and dead > WARNING_SECONDS else 0.0
            available = min(dead - boundary, limit)
            elapsed = max(_sample(self.delay_table(restart, caller, zone), rng, below=available), 0.0)
        else:
            table = self.penalty_runoff.get(f"{penalty_kind}|{decision.tempo}") if limit != np.inf else None
            if table is None and limit != np.inf:
                table = self.penalty_runoff.get(penalty_kind)
            if table is None:
                table = self.runoff_table(restart, decision.tempo, zone)
            elapsed = min(max(_sample(table, rng), 0.0), limit)
        stop = dead - elapsed
        info: dict[str, Any] = {"clock_restart": restart, "tempo": decision.tempo, "timeout": None}
        if state.quarter in {2, 4} and dead > WARNING_SECONDS >= stop:
            after = replace(state, seconds_remaining=WARNING_SECONDS, clock_restart="snap", clock_context=None)
            return ClockResult(after, dead - WARNING_SECONDS, info | {"clock_event": "two_minute_warning"})
        if stop <= 0:
            after = replace(state, seconds_remaining=0.0, phase="period_end", resume_phase="scrimmage",
                            clock_restart="snap", clock_context=None)
            return ClockResult(after, dead, info | {"clock_event": "period_end"})
        running = caller is None and (restart != "snap" or state.clock_context == "running_at_snap")
        after = replace(state, seconds_remaining=stop, clock_restart="snap",
                        clock_context="running_at_snap" if running else None)
        if caller is not None:
            after = _charge(after, caller)
            info["timeout"] = caller
        return ClockResult(after, elapsed, info | {"clock_event": "timeout" if caller else "snap"})

    # ---------------------------------------------------------------- persistence

    def to_json(self) -> dict[str, Any]:
        rnd = lambda a, d=2: [round(float(v), d) for v in np.ravel(a)]
        choice = lambda c: {"coef": [rnd(row, 5) for row in c.coef], "intercept": rnd(c.intercept, 5)}
        artifact = {"levels": rnd(LEVELS), "n_features": N_FEATURES,
                "runoff": {k: rnd(v) for k, v in self.runoff.items()},
                "delay": {k: rnd(v) for k, v in self.delay.items()},
                "tempo": choice(self.tempo), "timeout": {k: choice(c) for k, c in self.timeout.items()}}
        if self.penalty_runoff:
            artifact["penalty_timing"] = {"ready_runoff": {k: rnd(v) for k, v in self.penalty_runoff.items()}}
        return artifact

    @classmethod
    def from_json(cls, artifact: dict[str, Any]) -> BetweenPlayClock:
        if not np.allclose(artifact["levels"], LEVELS, atol=0.005) or artifact["n_features"] != N_FEATURES:
            raise ValueError("Clock artifact does not match this module's tables and features")
        arr = lambda v: np.asarray(v, dtype=float)
        choice = lambda c: Choice(arr(c["coef"]), arr(c["intercept"]))
        return cls({k: arr(v) for k, v in artifact["runoff"].items()},
                   {k: arr(v) for k, v in artifact["delay"].items()},
                   choice(artifact["tempo"]), {k: choice(c) for k, c in artifact["timeout"].items()},
                   penalty_runoff={k: arr(v) for k, v in
                                   artifact.get("penalty_timing", {}).get("ready_runoff", {}).items()})

    @classmethod
    def load(cls, path: Path | None = None) -> BetweenPlayClock:
        source = files(__package__).joinpath("between_play_clock.json") if path is None else path
        return cls.from_json(json.loads(source.read_text(encoding="utf-8")))

    # ---------------------------------------------------------------- fitting

    @classmethod
    def fit(cls, events: pd.DataFrame) -> BetweenPlayClock:
        """Fit from ``clock_events`` rows.

        Warning and expiry rows are right-censored runoffs of unknown tempo. EM spreads
        each over the tempos in proportion to P(tempo | situation) x P(runoff > censoring
        point | tempo), then refits the weighted Kaplan-Meier tables and the tempo model.
        """
        stopped = events.restart.isin(["running", "ready"])
        snaps = events[stopped & events.kind.isin(["snap", "warning", "expired"])]
        known = snaps[snaps.kind.eq("snap")].assign(weight=1.0)
        censored = snaps[snaps.kind.ne("snap")]
        spread = pd.concat([censored.assign(tempo=t) for t in TEMPOS], ignore_index=True)
        share = np.where(spread.tempo.eq("drain"), 1.0, 0.0)  # start: the clock was drained
        active = design(censored, "offense")
        for _ in range(EM_ITERATIONS):
            rows = pd.concat([known, spread.assign(weight=share)], ignore_index=True)
            rows = rows[rows.weight > 1e-6]
            runoff = _zoned_tables(rows, "tempo", MIN_RUNOFF_CELL,
                                   lambda part: km_quantiles(part.runoff, part.kind.ne("snap"), part.weight))
            missing = [_cell("running", t, "any") for t in TEMPOS if _cell("running", t, "any") not in runoff]
            if missing:
                raise ValueError(f"Too few events to fit the fallback cells: {missing}")
            tempo = Choice.fit(design(rows, "offense"), rows.tempo.to_numpy(), TEMPOS, rows.weight.to_numpy())
            reach = np.column_stack([
                [survival(_lookup(runoff, r, t, z), c) for r, z, c in zip(censored.restart, censored.zone,
                                                                         censored.runoff)] for t in TEMPOS])
            posterior = tempo.probabilities(active) * reach
            total = posterior.sum(axis=1, keepdims=True)
            posterior = np.where(total > 0, posterior / np.where(total > 0, total, 1), np.eye(3)[2])
            share = posterior.T.ravel()  # ``spread`` holds the censored rows once per tempo, in TEMPOS order
        timeouts = events[stopped & events.kind.eq("timeout")]
        delay = _zoned_tables(timeouts, "caller", MIN_DELAY_CELL,
                              lambda part: np.quantile(part.delay.clip(lower=0), LEVELS))
        missing = [_cell("running", c, "any") for c in CALLERS if _cell("running", c, "any") not in delay]
        if missing:
            raise ValueError(f"Too few events to fit the fallback cells: {missing}")
        decided = events[events.kind.isin(["snap", "timeout", "warning", "expired"])]
        timeout = {}
        for caller in CALLERS:
            eligible = decided[decided[f"{caller}_timeouts"] > 0]
            called = (eligible.kind.eq("timeout") & eligible.caller.eq(caller)).to_numpy().astype(int)
            timeout[caller] = Choice.fit(design(eligible, caller), called)
        return cls(runoff, delay, tempo, timeout)


def _lookup(tables: dict[str, np.ndarray], restart: str, key: str, zone: str) -> np.ndarray:
    keys = (_cell(restart, key, zone), _cell(restart, key, "any"), _cell("running", key, "any"))
    return next(tables[k] for k in keys if k in tables)


def design(rows: pd.DataFrame, side: str) -> np.ndarray:
    """Active feature columns per ``clock_events`` row, with ``side``'s timeouts as its own."""
    other = "defense" if side == "offense" else "offense"
    return np.array([features(q, s, d, r, a, b) for q, s, d, r, a, b in zip(
        rows.quarter, rows.dead, rows.score_diff, rows.restart,
        rows[f"{side}_timeouts"].clip(0, 3), rows[f"{other}_timeouts"].clip(0, 3))], dtype=int).reshape(-1, 8)


def _timeouts(state: GameState, caller: str) -> int:
    return state.offense_timeouts if caller == "offense" else state.defense_timeouts


def _charge(state: GameState, caller: str) -> GameState:
    if caller == "offense":
        return replace(state, offense_timeouts=state.offense_timeouts - 1)
    return replace(state, defense_timeouts=state.defense_timeouts - 1)


@dataclass(frozen=True)
class EmpiricalClockPolicy:
    """Observed tempo and timeout behaviour by clock, score margin and timeouts held."""

    clock: BetweenPlayClock

    def probabilities(self, state: GameState) -> tuple[np.ndarray, dict[str, float]]:
        """P(tempo) over TEMPOS and P(timeout) per caller (0 without one left)."""
        diff = state.offense_score - state.defense_score
        args = (state.quarter, state.seconds_remaining, diff, state.clock_restart)
        mix = self.clock.tempo.probabilities(features(*args, state.offense_timeouts, state.defense_timeouts))
        calls = {}
        for caller, own, opp in (("offense", state.offense_timeouts, state.defense_timeouts),
                                 ("defense", state.defense_timeouts, state.offense_timeouts)):
            calls[caller] = float(self.clock.timeout[caller].probabilities(features(*args, own, opp))[0]
                                  ) if own > 0 else 0.0
        return mix, calls

    def __call__(self, state: GameState, rng: np.random.Generator) -> ClockDecision:
        if state.phase != "scrimmage":
            return ClockDecision()
        mix, calls = self.probabilities(state)
        tempo = TEMPOS[int(rng.choice(len(TEMPOS), p=mix))]
        u = rng.random() * max(1.0, sum(calls.values()))
        for caller in CALLERS:
            if u < calls[caller]:
                return ClockDecision(tempo, caller)
            u -= calls[caller]
        return ClockDecision(tempo)


# -------------------------------------------------------------------- labels


def clock_events(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per clean regulation dead ball (``live_time`` status ``ok``) and what followed.

    ``kind`` comes from the first record after the dead ball in the same quarter:

    - ``snap``: the next snap. ``runoff`` is the dead-ball clock minus the next
      snap's clock; ``play_clock_used`` is the time from the dead ball to that snap
      (``end_clock_time`` to ``time_of_day``).
    - ``timeout``: a ``Timeout #n`` record. ``delay`` is the dead-ball clock minus
      the clock printed on that record; ``caller`` is relative to the next snap's offense.
    - ``warning``: a running clock crossed 2:00 in Q2/Q4 and the next snap or
      timeout is at 2:00. ``runoff`` is the censoring point, dead-ball clock - 2:00.
    - ``expired``: the quarter or game ended. ``runoff`` is the censoring point, the
      dead-ball clock.
    - ``other``: a foul, nullified snap, review, injury, score or kick first, or a running-clock
      snap more than ``MAX_PLAY_CLOCK`` after the dead ball (an unrecorded stoppage). Not used.

    ``tempo`` of a snap: ``drain`` if it used ``DRAIN_PLAY_CLOCK`` or more of the play
    clock, otherwise ``hurry`` if nflverse marks it no-huddle, else ``normal``. When the
    warning or the period end came first the tempo is ``unknown``; ``fit`` resolves it.
    """
    p, _ = order_plays(raw)
    p = p.reset_index(drop=True)
    labels = live_time_labels(raw).reset_index(drop=True)
    if not (p.game_id.to_numpy() == labels.game_id.to_numpy()).all() or not (
            p.play_id.to_numpy() == labels.play_id.to_numpy()).all():
        raise ValueError("live_time_labels and order_plays disagree on play order")
    desc = p.desc.fillna("").astype(str)
    is_snap = p.play_type.isin(CLOCK_SNAPS).to_numpy()
    is_timeout = desc.str.match(r"\s*Timeout #\d", na=False).to_numpy()
    game = p.game_id.to_numpy()
    n = len(p)
    # Index of the next snap and the first timeout record before it, within the game.
    next_snap = np.full(n, -1)
    first_timeout = np.full(n, -1)
    upcoming_snap = upcoming_timeout = -1
    for i in range(n - 1, -1, -1):
        if i + 1 < n and game[i + 1] != game[i]:
            upcoming_snap = upcoming_timeout = -1
        next_snap[i], first_timeout[i] = upcoming_snap, upcoming_timeout
        if is_snap[i]:
            upcoming_snap, upcoming_timeout = i, -1
        elif is_timeout[i]:
            upcoming_timeout = i

    rem = pd.to_numeric(p.quarter_seconds_remaining, errors="coerce").to_numpy(float)
    dead = rem - labels.game_clock_seconds.to_numpy(float)
    following = np.append(desc.to_numpy(object)[1:], "")
    period_over = pd.Series(following).str.match(r"\s*END (?:QUARTER|GAME)", na=False).to_numpy() & (
        np.append(game[1:], None) == game)
    rows = np.flatnonzero((labels.live_label_status.eq("ok") & labels.clock_restart.notna()
                           & p.play_type.isin(CLOCK_SNAPS)).to_numpy() & ((next_snap >= 0) | period_over))
    # At the end of a game there is no next snap; the row stands in for it and is labelled ``expired``.
    nxt, tmo = np.where(next_snap[rows] >= 0, next_snap[rows], rows), first_timeout[rows]
    qtr = p.qtr.to_numpy()
    posteam = p.posteam.to_numpy(object)
    same_quarter = qtr[nxt] == qtr[rows]
    adjacent = nxt == rows + 1
    retained = posteam[nxt] == posteam[rows]
    restart = labels.clock_restart.to_numpy(object)[rows]
    timeout_team = p.timeout_team.to_numpy(object)
    caller = np.where(tmo >= 0, np.where(timeout_team[np.maximum(tmo, 0)] == posteam[nxt], "offense",
                                         "defense"), None)
    pos_to = pd.to_numeric(p.posteam_timeouts_remaining, errors="coerce").to_numpy(float)[rows]
    def_to = pd.to_numeric(p.defteam_timeouts_remaining, errors="coerce").to_numpy(float)[rows]
    diff = pd.to_numeric(p.score_differential, errors="coerce").to_numpy(float)[rows]
    stop_clock = np.where(tmo >= 0, rem[np.maximum(tmo, 0)], rem[nxt])
    warning = (np.isin(qtr[rows], [2, 4]) & (dead[rows] > WARNING_SECONDS) & (stop_clock == WARNING_SECONDS)
               & np.isin(restart, ["running", "ready"]))
    stopped = np.isin(restart, ["running", "ready"])
    expired = stopped & period_over[rows]
    # Anything else first (a foul, nullified snap, review) changes the clock administration.
    first = adjacent | (tmo == rows + 1)
    warning &= first
    kind = np.select([expired, ~same_quarter, warning, first & (tmo >= 0), adjacent],
                     ["expired", "other", "warning", "timeout", "snap"], "other")
    epoch = pd.Timestamp(0, tz="UTC")
    stamp = lambda column: (pd.to_datetime(p[column], utc=True, errors="coerce", format="ISO8601")
                            - epoch).dt.total_seconds().to_numpy(float)
    play_clock = stamp("time_of_day")[nxt] - stamp("end_clock_time")[rows]
    runoff = np.select([kind == "snap", kind == "warning", kind == "expired"],
                       [dead[rows] - rem[nxt], dead[rows] - WARNING_SECONDS, dead[rows]], np.nan)
    play_clock = np.where(kind == "snap", np.where(np.isfinite(play_clock), play_clock, runoff), np.nan)
    no_huddle = pd.to_numeric(p.no_huddle, errors="coerce").to_numpy(float)[nxt] == 1
    drain = play_clock >= DRAIN_PLAY_CLOCK
    # A dead-ball-to-snap gap beyond the 40 s play clock plus lag means a stoppage
    # (injury, review, official timeout) in a running clock, so the row is not a clean runoff.
    stoppage = (kind == "snap") & np.isin(restart, ["running", "ready"]) & (play_clock > MAX_PLAY_CLOCK)
    kind = np.where(stoppage, "other", kind)
    runoff = np.where(stoppage, np.nan, runoff)
    out = pd.DataFrame({
        "season": p.season.to_numpy()[rows], "game_id": game[rows], "play_id": p.play_id.to_numpy()[rows],
        "quarter": qtr[rows], "dead": dead[rows], "restart": restart, "kind": kind, "runoff": runoff,
        "play_clock_used": play_clock,
        "delay": np.where(kind == "timeout", dead[rows] - stop_clock, np.nan),
        "caller": np.where(kind == "timeout", caller, None),
        "score_diff": np.where(retained, diff, -diff),
        "offense_timeouts": np.where(retained, pos_to, def_to),
        "defense_timeouts": np.where(retained, def_to, pos_to),
        "tempo": np.select([kind != "snap", drain, no_huddle], ["unknown", "drain", "hurry"], "normal"),
    })
    out = out[np.isfinite(out.dead) & out.score_diff.notna() & out.quarter.isin([1, 2, 3, 4])
              & out.offense_timeouts.notna() & out.defense_timeouts.notna()]
    out = out.reset_index(drop=True)
    out["zone"] = [clock_zone(q, s) for q, s in zip(out.quarter, out.dead)]
    return out


def load_events(raw_root: Path, seasons: tuple[int, ...]) -> pd.DataFrame:
    frames = []
    for season in seasons:
        raw = pd.read_parquet(raw_root / f"play_by_play_{season}.parquet")
        if "season_type" in raw:
            raw = raw[raw.season_type.isin(["REG", "POST"])]
        frames.append(clock_events(raw))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("between_play_clock.json"))
    parser.add_argument("--penalty-only", action="store_true", help="Refit only the penalty tables in --output")
    args = parser.parse_args()
    if args.penalty_only:
        artifact = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        events = load_events(args.raw_root, TRAIN_SEASONS)
        model = BetweenPlayClock.fit(events)
        artifact = {"source": "nflverse play_by_play (REG + POST)", "seasons": list(TRAIN_SEASONS),
                    "events": events.kind.value_counts().to_dict(), **model.to_json()}
    artifact["penalty_timing"] = fit_penalty_timing(args.raw_root, TRAIN_SEASONS, LEVELS)
    args.output.write_text(json.dumps(artifact, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(artifact["penalty_timing"]["measured"], indent=1))


if __name__ == "__main__":
    main()
