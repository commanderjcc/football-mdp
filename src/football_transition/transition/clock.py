"""Between-play clock: the game-clock transition from a dead ball to the next snap.

``step`` returns the state at the dead ball after a play's *live* time. This
module moves that state to the next snap. It takes two clock decisions, the
offense's tempo and an optional timeout, and applies NFL Rule 4 administration:

- ``snap`` restart: the clock is stopped until the snap, so no game time runs.
- ``running`` / ``ready`` restart: the clock runs from the dead ball (``running``)
  or from the ready-for-play signal (``ready``) until the snap. The runoff is drawn
  from the empirical distribution for the tempo (``hurry``, ``normal``, ``drain``).
- A timeout stops a running clock after an empirical delay and charges the
  caller. The clock then starts on the snap.
- The two-minute warning stops a running clock at 2:00 in Q2 and Q4. A timeout
  that would come after the warning is not charged. ``rules.apply_outcome``
  handles a live play that crosses 2:00.
- The clock reaching 0:00 ends the period.

Runoff and timeout-delay distributions are quantile tables fitted on nflverse
play-by-play. ``EmpiricalClockPolicy`` replays observed tempo and timeout rates
by situation. A strategic controller can pass its own ``ClockDecision`` instead.
The fit, held-out checks and label definitions are in
``reports/between-play-clock/results.md``. Not covered: 10-second runoffs
(penalty and injury administration), overtime, and the play clock as a
separate state (delay-of-game fouls are left to the penalty model).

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

from football_transition.core.chronology import order_plays
from football_transition.core.live_time import live_time_labels
from football_transition.core.rules import ClockRestart, GameState

Tempo = Literal["hurry", "normal", "drain"]
Caller = Literal["offense", "defense"]
TEMPOS: tuple[Tempo, ...] = ("hurry", "normal", "drain")
CALLERS: tuple[Caller, ...] = ("offense", "defense")
WINDOWS = ("other", "q2_pre_warning", "q2_final_2m", "q4_2m_to_5m", "q4_final_2m")
SCORES = ("trail", "tied", "lead")
LATE_WINDOWS = frozenset({"q2_final_2m", "q4_final_2m"})
WARNING_SECONDS = 120.0
PRE_WARNING_SECONDS = 160.0  # in Q2, a huddling offense this close to 2:00 lets the clock run to the warning
TIMEOUTS_PER_HALF = 3
# Quantile levels of the stored tables. The extreme 0.5% in each tail is held at the endpoints.
LEVELS = np.linspace(0.005, 0.995, 100)
MIN_RUNOFF_CELL = 100
MIN_DELAY_CELL = 30
PRIOR_STRENGTH = 20.0  # pseudo dead balls shrinking each situation toward its pooled rate
TRAIN_SEASONS = (2022, 2023)  # 2021 has no end_clock_time, so no dead-ball clock
CLOCK_SNAPS = frozenset({"run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike"})


def clock_window(quarter: int, seconds: float) -> str:
    if quarter == 2 and seconds <= 120:
        return "q2_final_2m"
    if quarter == 2 and seconds <= PRE_WARNING_SECONDS:
        return "q2_pre_warning"
    if quarter == 4 and seconds <= 120:
        return "q4_final_2m"
    if quarter == 4 and seconds <= 300:
        return "q4_2m_to_5m"
    return "other"


def score_state(differential: float) -> str:
    return SCORES[int(np.sign(differential)) + 1]


def drain_allowed(window: str, score: str) -> bool:
    """Where a huddle means draining the play clock: a leading offense in the final 5:00 of Q4,
    and any offense running the clock to the two-minute warning in Q2."""
    return window == "q2_pre_warning" or (score == "lead" and window in {"q4_2m_to_5m", "q4_final_2m"})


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


def _cell(*parts: str) -> str:
    return "|".join(parts)


def km_quantiles(times: np.ndarray, censored: np.ndarray) -> np.ndarray:
    """Kaplan-Meier quantiles at LEVELS; a censored time means the runoff was at least that long."""
    times, censored = np.clip(np.asarray(times, float), 0, None), np.asarray(censored, bool)
    order = np.lexsort((censored, times))  # at a tie, events leave the risk set before censorings
    times, censored = times[order], censored[order]
    at_risk = len(times) - np.arange(len(times))
    cdf = 1 - np.cumprod(np.where(censored, 1.0, 1 - 1 / at_risk))
    return times[np.minimum(np.searchsorted(cdf, LEVELS - 1e-12), len(times) - 1)]


def _sample(table: np.ndarray, rng: np.random.Generator) -> float:
    return float(np.interp(rng.random(), LEVELS, table))


@dataclass(frozen=True)
class BetweenPlayClock:
    runoff: dict[str, np.ndarray]  # "restart|tempo|late|any" -> quantiles at LEVELS
    delay: dict[str, np.ndarray]  # "restart|caller|late|any" -> quantiles at LEVELS
    tempo_mix: dict[str, np.ndarray]  # "window|score" -> probabilities over TEMPOS
    timeout_rate: dict[str, float]  # "restart|window|score|caller" -> P(timeout | caller has one)

    # ---------------------------------------------------------------- lookup

    def runoff_table(self, restart: str, tempo: str, late: bool) -> np.ndarray:
        keys = (_cell(restart, tempo, "late" if late else "early"), _cell(restart, tempo, "any"),
                _cell("running", tempo, "any"))
        return next(self.runoff[k] for k in keys if k in self.runoff)

    def delay_table(self, restart: str, caller: str, late: bool) -> np.ndarray:
        keys = (_cell(restart, caller, "late" if late else "early"), _cell(restart, caller, "any"),
                _cell("running", caller, "any"))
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
        late = clock_window(state.quarter, dead) in LATE_WINDOWS
        if restart == "snap":
            elapsed = 0.0
        elif caller is not None:
            elapsed = max(_sample(self.delay_table(restart, caller, late), rng), 0.0)
        else:
            elapsed = max(_sample(self.runoff_table(restart, decision.tempo, late), rng), 0.0)
        stop = dead - elapsed
        info: dict[str, Any] = {"clock_restart": restart, "tempo": decision.tempo, "timeout": None}
        if state.quarter in {2, 4} and dead > WARNING_SECONDS >= stop:
            after = replace(state, seconds_remaining=WARNING_SECONDS, clock_restart="snap")
            return ClockResult(after, dead - WARNING_SECONDS, info | {"clock_event": "two_minute_warning"})
        if stop <= 0:
            after = replace(state, seconds_remaining=0.0, phase="period_end", resume_phase="scrimmage",
                            clock_restart="snap")
            return ClockResult(after, dead, info | {"clock_event": "period_end"})
        after = replace(state, seconds_remaining=stop, clock_restart="snap")
        if caller is not None:
            after = _charge(after, caller)
            info["timeout"] = caller
        return ClockResult(after, elapsed, info | {"clock_event": "timeout" if caller else "snap"})

    # ---------------------------------------------------------------- persistence

    def to_json(self) -> dict[str, Any]:
        rnd = lambda a: [round(float(v), 2) for v in a]
        return {"levels": rnd(LEVELS), "runoff": {k: rnd(v) for k, v in self.runoff.items()},
                "delay": {k: rnd(v) for k, v in self.delay.items()},
                "tempo_mix": {k: [round(float(v), 5) for v in p] for k, p in self.tempo_mix.items()},
                "timeout_rate": {k: round(float(v), 6) for k, v in self.timeout_rate.items()}}

    @classmethod
    def from_json(cls, artifact: dict[str, Any]) -> BetweenPlayClock:
        if not np.allclose(artifact["levels"], LEVELS, atol=0.005):
            raise ValueError("Clock artifact uses different quantile levels")
        arr = lambda v: np.asarray(v, dtype=float)
        return cls({k: arr(v) for k, v in artifact["runoff"].items()},
                   {k: arr(v) for k, v in artifact["delay"].items()},
                   {k: arr(v) for k, v in artifact["tempo_mix"].items()},
                   {k: float(v) for k, v in artifact["timeout_rate"].items()})

    @classmethod
    def load(cls, path: Path | None = None) -> BetweenPlayClock:
        source = files(__package__).joinpath("between_play_clock.json") if path is None else path
        return cls.from_json(json.loads(source.read_text(encoding="utf-8")))

    # ---------------------------------------------------------------- fitting

    @classmethod
    def fit(cls, events: pd.DataFrame) -> BetweenPlayClock:
        """Fit from ``clock_events`` rows. Warning and expiry rows are right-censored runoffs."""
        stopped = events.restart.isin(["running", "ready"])
        snaps = events[stopped & events.kind.isin(["snap", "warning", "expired"])]
        runoff: dict[str, np.ndarray] = {}
        for (restart, tempo), group in snaps.groupby(["restart", "tempo"]):
            for late, part in (("any", group), ("late", group[group.late]), ("early", group[~group.late])):
                if len(part) >= MIN_RUNOFF_CELL:
                    runoff[_cell(restart, tempo, late)] = km_quantiles(part.runoff, part.kind.ne("snap"))
        timeouts = events[stopped & events.kind.eq("timeout")]
        delay: dict[str, np.ndarray] = {}
        for (restart, caller), group in timeouts.groupby(["restart", "caller"]):
            for late, part in (("any", group), ("late", group[group.late]), ("early", group[~group.late])):
                if len(part) >= MIN_DELAY_CELL:
                    delay[_cell(restart, caller, late)] = np.quantile(part.delay.clip(lower=0), LEVELS)

        tempo_rows = events[stopped & events.kind.isin(["snap", "warning"])]
        pooled_hurry = float(tempo_rows.tempo.eq("hurry").mean())
        tempo_mix = {}
        for window in WINDOWS:
            for score in SCORES:
                cell = tempo_rows[tempo_rows.window.eq(window) & tempo_rows.score.eq(score)]
                slow = "drain" if drain_allowed(window, score) else "normal"
                counts = np.array([cell.tempo.eq(t).sum() for t in TEMPOS], dtype=float)
                prior = np.array([pooled_hurry if t == "hurry" else (1 - pooled_hurry) * (t == slow)
                                  for t in TEMPOS])
                tempo_mix[_cell(window, score)] = (counts + PRIOR_STRENGTH * prior) / (
                    counts.sum() + PRIOR_STRENGTH)

        decided = events[events.kind.isin(["snap", "timeout", "warning", "expired"])]
        timeout_rate = {}
        for caller in CALLERS:
            eligible = decided[decided[f"{caller}_timeouts"] > 0]
            called = eligible.kind.eq("timeout") & eligible.caller.eq(caller)
            for restart in ("running", "ready", "snap"):
                in_restart = eligible.restart.eq(restart)
                pooled = float(called[in_restart].mean()) if in_restart.any() else 0.0
                for window in WINDOWS:
                    for score in SCORES:
                        mask = in_restart & eligible.window.eq(window) & eligible.score.eq(score)
                        timeout_rate[_cell(restart, window, score, caller)] = float(
                            (called[mask].sum() + PRIOR_STRENGTH * pooled) / (mask.sum() + PRIOR_STRENGTH))
        missing = [_cell("running", t, "any") for t in TEMPOS if _cell("running", t, "any") not in runoff] + [
            _cell("running", c, "any") for c in CALLERS if _cell("running", c, "any") not in delay]
        if missing:
            raise ValueError(f"Too few events to fit the fallback cells: {missing}")
        return cls(runoff, delay, tempo_mix, timeout_rate)


def _timeouts(state: GameState, caller: str) -> int:
    return state.offense_timeouts if caller == "offense" else state.defense_timeouts


def _charge(state: GameState, caller: str) -> GameState:
    if caller == "offense":
        return replace(state, offense_timeouts=state.offense_timeouts - 1)
    return replace(state, defense_timeouts=state.defense_timeouts - 1)


@dataclass(frozen=True)
class EmpiricalClockPolicy:
    """Observed tempo and timeout behaviour by clock window and score (offense's view)."""

    clock: BetweenPlayClock

    def __call__(self, state: GameState, rng: np.random.Generator) -> ClockDecision:
        if state.phase != "scrimmage":
            return ClockDecision()
        window = clock_window(state.quarter, state.seconds_remaining)
        score = score_state(state.offense_score - state.defense_score)
        mix = self.clock.tempo_mix[_cell(window, score)]
        tempo = TEMPOS[int(rng.choice(len(TEMPOS), p=mix / mix.sum()))]
        u = rng.random()
        for caller in CALLERS:
            if _timeouts(state, caller) > 0:
                rate = self.clock.timeout_rate[_cell(state.clock_restart, window, score, caller)]
                if u < rate:
                    return ClockDecision(tempo, caller)
                u -= rate
        return ClockDecision(tempo)


# -------------------------------------------------------------------- labels


def clock_events(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per clean dead ball (``live_time`` status ``ok``) that leads to a scrimmage snap.

    ``kind`` is what happened next in the same quarter:

    - ``snap``: the next snap followed with nothing in between. ``runoff`` is the
      dead-ball clock minus the next snap's clock.
    - ``timeout``: a ``Timeout #n`` record came first. ``delay`` is the dead-ball
      clock minus the clock printed on that record; ``caller`` is relative to the
      next snap's offense.
    - ``warning``: a running clock crossed 2:00 in Q2/Q4 and the next snap or
      timeout is at 2:00. ``runoff`` is the censoring point, dead-ball clock - 2:00.
    - ``expired``: the next record ends the quarter or game. ``runoff`` is the
      censoring point, the dead-ball clock.
    - ``other``: anything else in between (fouls, reviews, injuries, period ends,
      scores, kickoffs). These rows are not used.

    ``tempo`` labels the next snap: ``hurry`` if nflverse marks it no-huddle,
    ``drain`` if the offense huddles where ``drain_allowed``, else ``normal``. After a
    warning or an expired clock the next snap does not show the tempo before it, so
    those rows are ``drain`` or ``normal`` by situation.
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
    # Scores and kicks lead to tries and kickoffs, never straight to a snap; the
    # remaining snap-restart rows are possession changes and incompletions.
    out = pd.DataFrame({
        "season": p.season.to_numpy()[rows], "game_id": game[rows], "play_id": p.play_id.to_numpy()[rows],
        "quarter": qtr[rows], "dead": dead[rows], "restart": restart, "kind": kind,
        "runoff": np.select([kind == "snap", kind == "warning", kind == "expired"],
                            [dead[rows] - rem[nxt], dead[rows] - WARNING_SECONDS, dead[rows]], np.nan),
        "delay": np.where(kind == "timeout", dead[rows] - stop_clock, np.nan),
        "caller": np.where(kind == "timeout", caller, None),
        "score_diff": np.where(retained, diff, -diff),
        "offense_timeouts": np.where(retained, pos_to, def_to),
        "defense_timeouts": np.where(retained, def_to, pos_to),
        "no_huddle": (pd.to_numeric(p.no_huddle, errors="coerce").to_numpy(float)[nxt] == 1) & (kind == "snap"),
    })
    out = out[np.isfinite(out.dead) & out.score_diff.notna() & out.quarter.isin([1, 2, 3, 4])]
    out = out.reset_index(drop=True)
    out["window"] = [clock_window(q, s) for q, s in zip(out.quarter, out.dead)]
    out["score"] = [score_state(d) for d in out.score_diff]
    out["late"] = out.window.isin(LATE_WINDOWS)
    drain = [drain_allowed(w, s) for w, s in zip(out.window, out.score)]
    out["tempo"] = np.select([out.no_huddle, drain], ["hurry", "drain"], "normal")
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
    args = parser.parse_args()
    events = load_events(args.raw_root, TRAIN_SEASONS)
    model = BetweenPlayClock.fit(events)
    artifact = {"source": "nflverse play_by_play (REG + POST)", "seasons": list(TRAIN_SEASONS),
                "events": events.kind.value_counts().to_dict(), **model.to_json()}
    args.output.write_text(json.dumps(artifact, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(artifact["events"]))


if __name__ == "__main__":
    main()
