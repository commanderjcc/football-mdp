"""Held-out checks for the between-play clock (football_transition.transition.clock).

Run from the repository root:  uv run python reports/between-play-clock/validate.py

Fits on 2022-2023 (the shipped artifact), then scores 2024 (validation) and
2025 (test) next-snap timings from nflverse play-by-play. Writes aggregate
metrics to ``metrics.json`` next to this file; ``results.md`` reproduces them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.rules import GameState
from football_transition.transition.clock import (
    CALLERS,
    LEVELS,
    TEMPOS,
    TRAIN_SEASONS,
    WARNING_SECONDS,
    BetweenPlayClock,
    EmpiricalClockPolicy,
    km_quantiles,
    load_events,
    survival,
)

OUT = Path(__file__).resolve().parent
PLACEHOLDER = 30.0
GRID = np.arange(0.0, 80.05, 0.1)
HELD_OUT = {"validation": 2024, "test": 2025}
SIMULATIONS = 200  # Monte Carlo draws per dead ball in the late-half check
EVENTS = ("snap", "timeout_offense", "timeout_defense", "two_minute_warning", "period_end")
MARGINS = ((-99, -17, "trail 17+"), (-16, -9, "trail 9-16"), (-8, -1, "trail 1-8"), (0, 0, "tied"),
           (1, 8, "lead 1-8"), (9, 99, "lead 9+"))


def segment(quarter: int, dead: float) -> str:
    if quarter == 2 and dead <= 120:
        return "Q2 final 2:00"
    if quarter == 2 and dead <= 180:
        return "Q2 3:00-2:00"
    if quarter == 4 and dead <= 120:
        return "Q4 final 2:00"
    if quarter == 4 and dead <= 180:
        return "Q4 3:00-2:00"
    if quarter == 4 and dead <= 300:
        return "Q4 5:00-3:00"
    return "earlier"


def margin_label(diff: float) -> str:
    return next(label for lo, hi, label in MARGINS if lo <= diff <= hi)


def state_of(row) -> GameState:
    diff = int(row.score_diff)
    return GameState("A", "B", 50.0, quarter=int(row.quarter), seconds_remaining=float(max(row.dead, 0.0)),
                     clock_restart=row.restart, offense_score=max(diff, 0), defense_score=max(-diff, 0),
                     offense_timeouts=int(np.clip(row.offense_timeouts, 0, 3)),
                     defense_timeouts=int(np.clip(row.defense_timeouts, 0, 3)))


def cdf(table: np.ndarray, x: np.ndarray) -> np.ndarray:
    inside = np.interp(x, table, LEVELS)
    return np.where(x < table[0], 0.0, np.where(x >= table[-1], 1.0, inside))


def predictive_cdfs(model: BetweenPlayClock, rows: pd.DataFrame, observed_tempo: bool) -> np.ndarray:
    """CDF on GRID per row: the policy's tempo mixture, or the observed tempo's distribution."""
    policy = EmpiricalClockPolicy(model)
    cache: dict[tuple, np.ndarray] = {}
    out = np.empty((len(rows), len(GRID)))
    for i, row in enumerate(rows.itertuples()):
        mix = np.eye(len(TEMPOS))[TEMPOS.index(row.tempo)] if observed_tempo else policy.probabilities(
            state_of(row))[0]
        total = np.zeros(len(GRID))
        for tempo, weight in zip(TEMPOS, mix):
            key = (row.restart, tempo, row.zone)
            if key not in cache:
                cache[key] = cdf(model.runoff_table(*key), GRID)
            total += weight * cache[key]
        out[i] = total
    return out


def crps(cdfs: np.ndarray, y: np.ndarray) -> np.ndarray:
    step = (GRID[None, :] >= np.clip(y, 0, GRID[-1])[:, None]).astype(float)
    return ((cdfs - step) ** 2).sum(axis=1) * (GRID[1] - GRID[0])


def bootstrap(diff: np.ndarray, games: np.ndarray, seed: int = 42, replicates: int = 2000) -> dict:
    frame = pd.DataFrame({"g": games, "d": diff}).groupby("g").d.agg(["sum", "count"])
    sums, counts = frame["sum"].to_numpy(), frame["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(frame), size=(replicates, len(frame)))
    draws = sums[idx].sum(1) / counts[idx].sum(1)
    return {"point": float(diff.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).round(4).tolist(),
            "games": len(frame)}


def coverage(cdfs: np.ndarray, y: np.ndarray) -> dict:
    pit = np.array([np.interp(v, GRID, c) for v, c in zip(np.clip(y, 0, GRID[-1]), cdfs)])
    return {"central_50": float(((pit >= 0.25) & (pit <= 0.75)).mean()),
            "central_90": float(((pit >= 0.05) & (pit <= 0.95)).mean()), "n": len(y)}


def runoff_checks(model: BetweenPlayClock, pooled: BetweenPlayClock, events: pd.DataFrame,
                  fixed_shares: np.ndarray) -> dict:
    """Runoff CRPS on held-out snaps, and the tempo log loss against fixed training shares."""
    rows = events[events.kind.eq("snap") & events.restart.isin(["running", "ready"])].reset_index(drop=True)
    y = rows.runoff.to_numpy()
    situational = predictive_cdfs(model, rows, observed_tempo=False)
    oracle = predictive_cdfs(model, rows, observed_tempo=True)
    restart_only = predictive_cdfs(pooled, rows, observed_tempo=True)
    scores = {"placeholder_30s": np.abs(y - PLACEHOLDER), "restart_only": crps(restart_only, y),
              "situational": crps(situational, y), "observed_tempo": crps(oracle, y)}
    games = rows.game_id.to_numpy()
    segments = np.array([segment(q, s) for q, s in zip(rows.quarter, rows.dead)])
    by_segment = {}
    for name in dict.fromkeys(segments):
        m = segments == name
        by_segment[name] = {"n": int(m.sum()), "observed_median": float(np.median(y[m])),
                            **{k: float(v[m].mean()) for k, v in scores.items()},
                            "coverage": coverage(situational[m], y[m])}
    by_tempo = {}
    for tempo in TEMPOS:
        m = (rows.tempo == tempo).to_numpy()
        by_tempo[tempo] = {"n": int(m.sum()), "observed_median": float(np.median(y[m])),
                           "coverage": coverage(oracle[m], y[m])}
    policy = EmpiricalClockPolicy(model)
    mix = np.array([policy.probabilities(state_of(row))[0] for row in rows.itertuples()])
    observed = np.array([TEMPOS.index(t) for t in rows.tempo])
    return {
        "tempo_log_loss": {"model": float(-np.log(mix[np.arange(len(rows)), observed]).mean()),
                           "fixed_shares": float(-np.log(fixed_shares[observed]).mean())},
        "n": len(rows), "observed_mean": float(y.mean()), "observed_median": float(np.median(y)),
        "crps": {k: float(v.mean()) for k, v in scores.items()},
        "situational_minus_placeholder": bootstrap(scores["situational"] - scores["placeholder_30s"], games),
        "situational_minus_restart_only": bootstrap(scores["situational"] - scores["restart_only"], games),
        "coverage": coverage(situational, y), "by_segment": by_segment, "by_tempo_observed": by_tempo,
    }


def late_half(model: BetweenPlayClock, events: pd.DataFrame, seed: int) -> dict:
    """Simulate the policy and clock from each dead ball; compare with what happened next.

    Covers every running- or ready-restart dead ball in the final 3:00 of Q2 and Q4,
    and Q4 3:00-15:00 with the offense trailing. ``consumed`` is game-clock seconds
    from the dead ball to the next snap, timeout, warning or period end.
    """
    rows = events[events.kind.isin(["snap", "timeout", "warning", "expired"])
                  & events.restart.isin(["running", "ready"]) & events.quarter.isin([2, 4])
                  & (events.dead > 0) & ((events.dead <= 180) | ((events.quarter == 4) & (events.score_diff < 0)))]
    rows = rows.reset_index(drop=True)
    observed_event = np.where(rows.kind == "timeout", "timeout_" + rows.caller.fillna(""), rows.kind.map(
        {"snap": "snap", "warning": "two_minute_warning", "expired": "period_end"}))
    consumed = np.select([rows.kind == "snap", rows.kind == "timeout", rows.kind == "warning"],
                         [rows.runoff, rows.delay, rows.dead - WARNING_SECONDS], rows.dead).clip(min=0)
    policy, rng = EmpiricalClockPolicy(model), np.random.default_rng(seed)
    sim_mean, sim_crps, sim_cover, sim_events = [], [], [], []
    for row, obs in zip(rows.itertuples(), consumed):
        state, draws, kinds = state_of(row), [], []
        for _ in range(SIMULATIONS):
            result = model.advance(state, policy(state, rng), rng)
            draws.append(result.runoff_seconds)
            event = result.info["clock_event"]
            kinds.append(f"timeout_{result.info['timeout']}" if event == "timeout" else event)
        d = np.array(draws)
        sim_mean.append(d.mean())
        sim_crps.append(np.abs(d - obs).mean() - 0.5 * np.abs(d[:, None] - d[None, :]).mean())
        q05, q25, q75, q95 = np.quantile(d, [0.05, 0.25, 0.75, 0.95])
        sim_cover.append((q25 <= obs <= q75, q05 <= obs <= q95))
        sim_events.append([kinds.count(e) / SIMULATIONS for e in EVENTS])
    frame = rows.assign(consumed=consumed, event=observed_event, sim_mean=sim_mean, sim_crps=sim_crps,
                        in_50=[c[0] for c in sim_cover], in_90=[c[1] for c in sim_cover],
                        **{f"p_{e}": np.array(sim_events)[:, i] for i, e in enumerate(EVENTS)})
    frame["late"] = frame.dead <= 180
    frame["band"] = pd.cut(frame.dead, [0, 60, 120, 180, 300, 480, 900],
                           labels=["0:00-1:00", "1:00-2:00", "2:00-3:00", "3:00-5:00", "5:00-8:00", "8:00-15:00"])
    frame["margin"] = [margin_label(d) for d in frame.score_diff]

    def summary(part: pd.DataFrame) -> dict:
        return {"n": len(part), "observed_seconds": round(float(part.consumed.mean()), 2),
                "simulated_seconds": round(float(part.sim_mean.mean()), 2),
                "crps": round(float(part.sim_crps.mean()), 3),
                "central_50": round(float(part.in_50.mean()), 3),
                "central_90": round(float(part.in_90.mean()), 3),
                "events_observed": {e: round(float((part.event == e).mean()), 3) for e in EVENTS},
                "events_simulated": {e: round(float(part[f"p_{e}"].mean()), 3) for e in EVENTS}}

    late = frame[frame.late]
    groups = {"final 3:00": summary(late)}
    for (q, band), part in late.groupby(["quarter", "band"], observed=True):
        groups[f"Q{int(q)} {band}"] = summary(part)
    for (q, margin), part in late.groupby(["quarter", "margin"]):
        groups[f"Q{int(q)} final 3:00 {margin}"] = summary(part)
    trailing = frame[(frame.quarter == 4) & (frame.score_diff < 0) & ~frame.late]
    for (band, margin), part in trailing.groupby(["band", "margin"], observed=True):
        groups[f"Q4 {band} {margin}"] = summary(part)
    two_three_scores = frame[(frame.quarter == 4) & frame.score_diff.between(-21, -14)]
    groups["Q4 final 3:00 trail 14-21"] = summary(two_three_scores[two_three_scores.late])
    groups["Q4 15:00-3:00 trail 14-21"] = summary(two_three_scores[~two_three_scores.late])
    for band, part in two_three_scores[~two_three_scores.late].groupby("band", observed=True):
        groups[f"Q4 {band} trail 14-21"] = summary(part)
    return groups


def warning_check(model: BetweenPlayClock, events: pd.DataFrame) -> dict:
    """Dead balls 0-40 s above 2:00 in Q2/Q4: predicted vs observed chance the warning comes first."""
    rows = events[events.quarter.isin([2, 4]) & events.restart.isin(["running", "ready"])
                  & events.kind.isin(["snap", "warning"]) & events.dead.between(WARNING_SECONDS + 0.01, 160)]
    rows = rows.reset_index(drop=True)
    cdfs = predictive_cdfs(model, rows, observed_tempo=False)
    gap = rows.dead.to_numpy() - WARNING_SECONDS
    predicted = 1 - np.array([np.interp(g, GRID, c) for g, c in zip(gap, cdfs)])
    observed = rows.kind.eq("warning").to_numpy()
    frame = pd.DataFrame({"quarter": rows.quarter.astype(int), "band": pd.cut(gap, [0, 10, 20, 30, 40]),
                          "p": predicted, "o": observed})
    table = frame.groupby(["quarter", "band"], observed=True).agg(
        n=("o", "size"), predicted=("p", "mean"), observed=("o", "mean"))
    return {"n": len(rows), "predicted": float(predicted.mean()), "observed": float(observed.mean()),
            "by_quarter_and_seconds_above_2m": {f"Q{q} {b}": v for (q, b), v in
                                                table.round(4).to_dict(orient="index").items()}}


def timeout_checks(model: BetweenPlayClock, events: pd.DataFrame) -> dict:
    """Expected charged timeouts. advance() draws a chosen timeout's delay before 2:00 or 0:00, so
    every choice with time left on the clock is charged."""
    decided = events[events.kind.isin(["snap", "timeout", "warning", "expired"])]
    policy = EmpiricalClockPolicy(model)
    calls = {}
    for caller in CALLERS:
        eligible = decided[decided[f"{caller}_timeouts"] > 0]
        charged = []
        for row in eligible.itertuples():
            state = state_of(row)
            charged.append(policy.probabilities(state)[1][caller] if row.dead > 0 else 0.0)
        charged = np.array(charged)
        called = (eligible.kind.eq("timeout") & eligible.caller.eq(caller)).to_numpy()
        segments = np.array([segment(q, s) for q, s in zip(eligible.quarter, eligible.dead)])
        for name in dict.fromkeys(segments):
            m = segments == name
            calls[f"{caller}|{name}"] = {"dead_balls": int(m.sum()), "predicted": round(float(charged[m].sum()), 1),
                                         "observed": int(called[m].sum())}
    timeouts = events[events.kind.eq("timeout") & events.restart.isin(["running", "ready"])].reset_index(drop=True)
    delay = {}
    for (caller, zone), group in timeouts.groupby(["caller", "zone"]):
        # The delay advance() draws (_sample with ``below``): the table's quantiles rescaled to the
        # mass before 2:00 or 0:00, or 0 s when there is none.
        inside = []
        for row in group.itertuples():
            table = model.delay_table(row.restart, caller, zone)
            cut = row.dead - (WARNING_SECONDS if row.quarter in (2, 4) and row.dead > WARNING_SECONDS else 0.0)
            top = float(1 - survival(table, cut))
            q05, q25, q75, q95 = (np.interp(np.array([0.05, 0.25, 0.75, 0.95]) * top, LEVELS, table)
                                  if top > 0 else np.zeros(4))
            observed = max(row.delay, 0.0)  # the tables are fitted on delays clipped at 0
            inside.append((q25 <= observed <= q75, q05 <= observed <= q95))
        inside = np.array(inside)
        delay[f"{caller}|{zone}"] = {"observed_median": float(group.delay.median()),
                                     "central_50": float(inside[:, 0].mean()),
                                     "central_90": float(inside[:, 1].mean()), "n": len(group)}
    return {"calls": calls, "delay": delay}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    train = load_events(args.raw_root, TRAIN_SEASONS)
    model = BetweenPlayClock.fit(train)
    shipped = BetweenPlayClock.load()
    if model.to_json() != shipped.to_json():
        raise SystemExit("between_play_clock.json is stale: refit with python -m football_transition.transition.clock")
    model = shipped  # identical to the fit up to the artifact's rounding
    # Restart-only baseline: one runoff distribution per restart type, tempo and situation ignored.
    rows = train[train.restart.isin(["running", "ready"]) & train.kind.isin(["snap", "warning", "expired"])]
    runoff = {f"{restart}|{tempo}|any": km_quantiles(group.runoff, group.kind.ne("snap"))
              for restart, group in rows.groupby("restart") for tempo in TEMPOS}
    pooled = BetweenPlayClock(runoff, model.delay, model.tempo, model.timeout)
    snaps = train[train.kind.eq("snap") & train.restart.isin(["running", "ready"])]
    fixed_shares = snaps.tempo.value_counts(normalize=True).reindex(TEMPOS).to_numpy()
    report = {"train_seasons": list(TRAIN_SEASONS), "train_events": train.kind.value_counts().to_dict()}
    for split, season in HELD_OUT.items():
        events = load_events(args.raw_root, (season,))
        report[split] = {"season": season, "events": events.kind.value_counts().to_dict(),
                         "runoff": runoff_checks(model, pooled, events, fixed_shares),
                         "late_half": late_half(model, events, seed=season),
                         "two_minute_warning": warning_check(model, events),
                         "timeouts": timeout_checks(model, events)}
    path = OUT / "metrics.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for split in HELD_OUT:
        r = report[split]["runoff"]
        print(split, {k: round(v, 3) for k, v in r["crps"].items()}, r["situational_minus_placeholder"],
              r["situational_minus_restart_only"], r["coverage"], report[split]["late_half"]["final 3:00"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
