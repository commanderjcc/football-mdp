"""Win-probability leaf value for the end-of-half game (the analogue of Lindsey's table).

Melville et al. score the frontier of a depth-limited search with George
Lindsey's empirical win probability. Here the frontier is scored by an
empirical NFL win-probability model of the possessing team, fit on
regular-season play-by-play: P(offense wins | margin, clock, field position,
down, distance, timeouts, who receives the second-half kickoff). Ties count as
half a win, matching the game's terminal utility.

The model is a conjecture that can be refuted: ``evaluate`` scores it on a
held-out season, and the tournament checks whether coaches that plan with it
win more often in the simulator. Monotone constraints encode things that
should never reverse: more lead, field position, an earlier down, a shorter
distance or own timeouts never hurt, and opponent timeouts never help. Without
the down constraint a one-snap planner spikes away downs inside the 10, because
the unconstrained fit barely separates 1st-and-goal from 2nd-and-goal.

Fit with ``uv run python scripts/game/fit_win_probability.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

FEATURES = ("margin", "scaled_margin", "game_seconds", "half_seconds", "yardline_100", "down", "yards_to_go",
            "own_timeouts", "opp_timeouts", "receives_second_half")
MONOTONE = {"margin": 1, "scaled_margin": 1, "yardline_100": -1, "down": -1, "yards_to_go": -1, "own_timeouts": 1,
            "opp_timeouts": -1}
TRAIN_SEASONS = (2021, 2022, 2023, 2024)
DEFAULT_PATH = Path("data/game/win_probability.joblib")
COLUMNS = ["game_id", "season", "season_type", "home_team", "posteam", "defteam", "qtr", "down", "ydstogo",
           "yardline_100", "quarter_seconds_remaining", "game_seconds_remaining", "half_seconds_remaining",
           "posteam_score", "defteam_score", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
           "result", "home_opening_kickoff"]


class Leaf(Protocol):
    def __call__(self, margin, quarter, seconds, yardline_100, down, yards_to_go, own_timeouts, opp_timeouts,
                 receives_second_half) -> np.ndarray:
        """P(the possessing team wins) for broadcastable arrays; ``seconds`` is the quarter clock."""
        ...


def design(margin, quarter, seconds, yardline_100, down, yards_to_go, own_timeouts, opp_timeouts,
           receives_second_half) -> np.ndarray:
    arrays = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (
        margin, quarter, seconds, yardline_100, down, yards_to_go, own_timeouts, opp_timeouts,
        receives_second_half)))
    margin, quarter, seconds, yardline, down, togo, own, opp, receives = (a.ravel() for a in arrays)
    game = (4 - quarter) * 900 + seconds
    half = np.where(quarter <= 2, game - 1800, game)
    receives = np.where(quarter <= 2, receives, 0.0)
    return np.column_stack([margin, margin / np.sqrt(1 + game / 60), game, half, yardline, down,
                            np.minimum(togo, 30), own, opp, receives])


def receives_second_half(frame: pd.DataFrame) -> np.ndarray:
    """nflverse ``home_opening_kickoff`` is 1 when the home team received the opening kickoff."""
    home = frame.posteam.eq(frame.home_team).to_numpy()
    return (home != frame.home_opening_kickoff.eq(1).to_numpy()).astype(float)


def training_rows(pbp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Design, label and weight; a tie appears twice with weight one half."""
    rows = pbp[pbp.season_type.eq("REG") & pbp.qtr.isin([1, 2, 3, 4]) & pbp.down.isin([1, 2, 3, 4])
               & pbp.posteam.notna() & pbp.result.notna() & pbp.yardline_100.between(1, 99)
               & pbp.quarter_seconds_remaining.notna() & pbp.posteam_timeouts_remaining.notna()]
    home = rows.posteam.eq(rows.home_team).to_numpy()
    margin_final = np.where(home, rows.result, -rows.result)
    x = design(rows.posteam_score - rows.defteam_score, rows.qtr, rows.quarter_seconds_remaining,
               rows.yardline_100, rows.down, rows.ydstogo, rows.posteam_timeouts_remaining,
               rows.defteam_timeouts_remaining, receives_second_half(rows))
    tie = margin_final == 0
    y = (margin_final > 0).astype(int)
    w = np.where(tie, 0.5, 1.0)
    return np.r_[x, x[tie]], np.r_[y, np.ones(tie.sum(), int)], np.r_[w, w[tie]]


def read_pbp(raw_root: Path, seasons: tuple[int, ...]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(raw_root / f"play_by_play_{s}.parquet", columns=COLUMNS) for s in seasons],
                     ignore_index=True)


@dataclass
class WinProbability:
    model: HistGradientBoostingClassifier
    seasons: tuple[int, ...]

    @classmethod
    def fit(cls, pbp: pd.DataFrame, seasons: tuple[int, ...] = TRAIN_SEASONS) -> WinProbability:
        x, y, w = training_rows(pbp[pbp.season.isin(seasons)])
        model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.12, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0,
            early_stopping=False,
            monotonic_cst=[MONOTONE.get(f, 0) for f in FEATURES], random_state=0)
        with threadpool_limits(1, "openmp"):  # OpenMP threads thrash on small trees
            model.fit(x, y, sample_weight=w)
        return cls(model, tuple(seasons))

    def save(self, path: Path = DEFAULT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "seasons": self.seasons, "features": FEATURES}, path)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> WinProbability:
        artifact = joblib.load(path)
        if tuple(artifact["features"]) != FEATURES:
            raise ValueError("Win-probability artifact has different features; refit it")
        return cls(artifact["model"], tuple(artifact["seasons"]))

    def __call__(self, margin, quarter, seconds, yardline_100, down, yards_to_go, own_timeouts, opp_timeouts,
                 receives_second_half) -> np.ndarray:
        args = (margin, quarter, seconds, yardline_100, down, yards_to_go, own_timeouts, opp_timeouts,
                receives_second_half)
        shape = np.broadcast_shapes(*(np.shape(a) for a in args))
        with threadpool_limits(1, "openmp"):
            return self.model.predict_proba(design(*args))[:, 1].reshape(shape)

    def evaluate(self, pbp: pd.DataFrame) -> dict:
        x, y, w = training_rows(pbp)
        with threadpool_limits(1, "openmp"):
            p = np.clip(self.model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
        late = (x[:, 3] <= 120)  # final two minutes of either half
        out = {}
        for name, mask in (("all", np.ones(len(y), bool)), ("final_two_minutes", late)):
            ww = w[mask]
            out[name] = {
                "rows": int(mask.sum()),
                "log_loss": float(-np.sum(ww * (y[mask] * np.log(p[mask]) + (1 - y[mask]) * np.log(1 - p[mask])))
                                  / ww.sum()),
                "brier": float(np.sum(ww * (p[mask] - y[mask]) ** 2) / ww.sum()),
                "calibration": _calibration(p[mask], y[mask], ww),
            }
        return out


def _calibration(p: np.ndarray, y: np.ndarray, w: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        mask = index == b
        if mask.any():
            out.append({"bin": [float(edges[b]), float(edges[b + 1])], "weight": float(w[mask].sum()),
                        "predicted": float(np.average(p[mask], weights=w[mask])),
                        "observed": float(np.average(y[mask], weights=w[mask]))})
    return out
