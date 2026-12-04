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

from football_transition.transition.clock import (
    CALLERS,
    LEVELS,
    TEMPOS,
    TRAIN_SEASONS,
    WARNING_SECONDS,
    WINDOWS,
    BetweenPlayClock,
    km_quantiles,
    load_events,
)

OUT = Path(__file__).resolve().parent
PLACEHOLDER = 30.0
GRID = np.arange(0.0, 80.05, 0.1)
HELD_OUT = {"validation": 2024, "test": 2025}


def cdf(table: np.ndarray, x: np.ndarray) -> np.ndarray:
    inside = np.interp(x, table, LEVELS)
    return np.where(x < table[0], 0.0, np.where(x >= table[-1], 1.0, inside))


def predictive_cdfs(model: BetweenPlayClock, rows: pd.DataFrame, tempo: str | None) -> np.ndarray:
    """CDF on GRID per row: the situational tempo mixture, or one tempo's distribution."""
    out = np.empty((len(rows), len(GRID)))
    for key, idx in rows.groupby(["restart", "late", "window", "score", "tempo"]).indices.items():
        restart, late, window, score, observed = key
        if tempo == "observed":
            mixture = [(observed, 1.0)]
        else:
            mix = model.tempo_mix[f"{window}|{score}"]
            mixture = [(t, w) for t, w in zip(TEMPOS, mix) if w > 0]
        out[idx] = sum(w * cdf(model.runoff_table(restart, t, late), GRID) for t, w in mixture)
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


def runoff_checks(model: BetweenPlayClock, pooled: BetweenPlayClock, events: pd.DataFrame) -> dict:
    rows = events[events.kind.eq("snap") & events.restart.isin(["running", "ready"])].reset_index(drop=True)
    y = rows.runoff.to_numpy()
    situational = predictive_cdfs(model, rows, None)
    oracle = predictive_cdfs(model, rows, "observed")
    restart_only = predictive_cdfs(pooled, rows.assign(late=False, window="other", score="tied"), None)
    scores = {"placeholder_30s": np.abs(y - PLACEHOLDER), "restart_only": crps(restart_only, y),
              "situational": crps(situational, y), "observed_tempo": crps(oracle, y)}
    games = rows.game_id.to_numpy()
    by_window = {}
    for window in WINDOWS:
        m = (rows.window == window).to_numpy()
        by_window[window] = {"n": int(m.sum()), "observed_median": float(np.median(y[m])),
                             **{k: float(v[m].mean()) for k, v in scores.items()},
                             "coverage": coverage(situational[m], y[m])}
    by_tempo = {}
    for tempo in TEMPOS:
        m = (rows.tempo == tempo).to_numpy()
        by_tempo[tempo] = {"n": int(m.sum()), "observed_median": float(np.median(y[m])),
                           "observed_tempo_crps": float(scores["observed_tempo"][m].mean()),
                           "coverage": coverage(oracle[m], y[m])}
    return {
        "n": len(rows), "observed_mean": float(y.mean()), "observed_median": float(np.median(y)),
        "crps": {k: float(v.mean()) for k, v in scores.items()},
        "situational_minus_placeholder": bootstrap(scores["situational"] - scores["placeholder_30s"], games),
        "situational_minus_restart_only": bootstrap(scores["situational"] - scores["restart_only"], games),
        "coverage": coverage(situational, y), "by_window": by_window, "by_tempo_observed": by_tempo,
    }


def warning_check(model: BetweenPlayClock, events: pd.DataFrame) -> dict:
    """Dead balls 0-40 s above 2:00 in Q2/Q4: predicted vs observed chance the warning comes first."""
    rows = events[events.quarter.isin([2, 4]) & events.restart.isin(["running", "ready"])
                  & events.kind.isin(["snap", "warning"]) & events.dead.between(WARNING_SECONDS + 0.01, 160)]
    rows = rows.reset_index(drop=True)
    cdfs = predictive_cdfs(model, rows, None)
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
    decided = events[events.kind.isin(["snap", "timeout", "warning", "expired"])]
    calls = {}
    for caller in CALLERS:
        eligible = decided[decided[f"{caller}_timeouts"] > 0]
        # advance() charges a chosen timeout only if its delay ends before 2:00 (Q2/Q4) or 0:00.
        charged = []
        for r, w, s, q, dead, late in zip(eligible.restart, eligible.window, eligible.score, eligible.quarter,
                                          eligible.dead, eligible.late):
            rate = model.timeout_rate[f"{r}|{w}|{s}|{caller}"]
            if dead <= 0:  # the period ends before any timeout
                rate = 0.0
            elif r != "snap":
                room = dead - (WARNING_SECONDS if q in (2, 4) and dead > WARNING_SECONDS else 0.0)
                table = model.delay_table(r, caller, late)
                rate *= float(cdf(table, np.array([np.nextafter(room, 0)]))[0]) if room > 0 else 0.0
            charged.append(rate)
        charged = np.array(charged)
        called = (eligible.kind.eq("timeout") & eligible.caller.eq(caller)).to_numpy()
        for window in WINDOWS:
            m = (eligible.window == window).to_numpy()
            calls[f"{caller}|{window}"] = {"dead_balls": int(m.sum()),
                                           "predicted": round(float(charged[m].sum()), 1),
                                           "observed": int(called[m].sum())}
    timeouts = events[events.kind.eq("timeout") & events.restart.isin(["running", "ready"])].reset_index(drop=True)
    delay = {}
    for (caller, late), group in timeouts.groupby(["caller", "late"]):
        tables = np.array([cdf(model.delay_table(r, caller, late), GRID) for r in group.restart])
        delay[f"{caller}|{'late' if late else 'early'}"] = {
            "observed_median": float(group.delay.median()), **coverage(tables, group.delay.to_numpy())}
    return {"calls": calls, "delay": delay}


def tempo_check(model: BetweenPlayClock, events: pd.DataFrame) -> dict:
    rows = events[events.restart.isin(["running", "ready"]) & events.kind.isin(["snap", "warning"])]
    out = {}
    for window in WINDOWS:
        part = rows[rows.window == window]
        predicted = np.array([model.tempo_mix[f"{window}|{s}"] for s in part.score]).mean(0)
        observed = [float(part.tempo.eq(t).mean()) for t in TEMPOS]
        out[window] = {"n": len(part), "predicted": predicted.round(4).tolist(), "observed": np.round(observed, 4)
                       .tolist()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    train = load_events(args.raw_root, TRAIN_SEASONS)
    model = BetweenPlayClock.fit(train)
    shipped = BetweenPlayClock.load()
    if model.to_json() != shipped.to_json():
        raise SystemExit("between_play_clock.json is stale: refit with python -m football_transition.transition.clock")
    # Restart-only baseline: one runoff distribution per restart type, tempo and situation ignored.
    rows = train[train.restart.isin(["running", "ready"]) & train.kind.isin(["snap", "warning", "expired"])]
    runoff = {f"{restart}|{tempo}|any": km_quantiles(group.runoff, group.kind.ne("snap"))
              for restart, group in rows.groupby("restart") for tempo in TEMPOS}
    pooled = BetweenPlayClock(runoff, model.delay, {k: np.array([0.0, 1.0, 0.0]) for k in model.tempo_mix},
                              model.timeout_rate)
    report = {"train_seasons": list(TRAIN_SEASONS), "train_events": train.kind.value_counts().to_dict()}
    for split, season in HELD_OUT.items():
        events = load_events(args.raw_root, (season,))
        report[split] = {"season": season, "events": events.kind.value_counts().to_dict(),
                         "runoff": runoff_checks(model, pooled, events),
                         "two_minute_warning": warning_check(model, events),
                         "timeouts": timeout_checks(model, events), "tempo": tempo_check(model, events)}
    path = OUT / "metrics.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for split in HELD_OUT:
        r = report[split]["runoff"]
        print(split, {k: round(v, 3) for k, v in r["crps"].items()}, r["situational_minus_placeholder"],
              r["situational_minus_restart_only"], r["coverage"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
