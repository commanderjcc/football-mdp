"""A behaviour-cloned situational policy for validating the transition model.

Calls follow the observed (training-season) call weights by down and distance;
4th-down go / punt / field-goal choices follow observed rates by distance and
field position. It replays how NFL teams actually choose, so differences
between simulated and real drives isolate the transition model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.dataset import DEFENSE, DEFENSE_WEIGHTS, OFFENSE, OFFENSE_WEIGHTS
from football_transition.core.rules import GameState

DIST_EDGES = (1, 3, 6, 10)  # <=1, 2-3, 4-6, 7-10, 11+
FIELD_EDGES = (10, 20, 30, 40, 50, 60, 70)
FOURTH = ("go", "punt", "field_goal")


def _dist(yards: np.ndarray | float) -> np.ndarray:
    return np.searchsorted(DIST_EDGES, np.asarray(yards), side="left")


def _field(yardline: np.ndarray | float) -> np.ndarray:
    return np.searchsorted(FIELD_EDGES, np.asarray(yardline), side="left")


@dataclass(frozen=True)
class EmpiricalPolicy:
    offense: np.ndarray  # (4 downs, distance buckets, 4)
    defense: np.ndarray  # (4 downs, distance buckets, 4)
    fourth: np.ndarray  # (distance buckets, field buckets, 3)

    @classmethod
    def fit(cls, dataset: pd.DataFrame, pbp: pd.DataFrame, prior: float = 2.0) -> EmpiricalPolicy:
        n_d = len(DIST_EDGES) + 1
        down = dataset["down"].astype(int).to_numpy() - 1
        dist = _dist(dataset["distance"].to_numpy(float))
        off = np.full((4, n_d, 4), prior / 4)
        de = np.full((4, n_d, 4), prior / 4)
        np.add.at(off, (down, dist), dataset[list(OFFENSE_WEIGHTS)].to_numpy(float))
        np.add.at(de, (down, dist), dataset[list(DEFENSE_WEIGHTS)].to_numpy(float))

        fourth_rows = pbp[(pbp["down"] == 4) & pbp["play_type"].isin(["run", "pass", "punt", "field_goal"])
                          & pbp["qtr"].isin([1, 2, 3, 4])]
        choice = np.select([fourth_rows["play_type"].eq("punt"), fourth_rows["play_type"].eq("field_goal")], [1, 2], 0)
        fourth = np.full((n_d, len(FIELD_EDGES) + 1, 3), prior / 3)
        np.add.at(fourth, (_dist(fourth_rows["ydstogo"].to_numpy(float)),
                           _field(fourth_rows["yardline_100"].to_numpy(float)), choice), 1.0)
        norm = lambda a: a / a.sum(-1, keepdims=True)
        return cls(norm(off), norm(de), norm(fourth))

    @classmethod
    def from_files(cls, dataset: Path, raw_root: Path, seasons: tuple[int, ...]) -> EmpiricalPolicy:
        df = pd.read_parquet(dataset)
        df = df[df["season"].isin(seasons)]
        pbp = pd.concat([pd.read_parquet(raw_root / f"play_by_play_{s}.parquet",
                                         columns=["down", "play_type", "qtr", "ydstogo", "yardline_100"])
                         for s in seasons])
        return cls.fit(df, pbp)

    def __call__(self, state: GameState, rng: np.random.Generator) -> tuple[str, str]:
        down, dist = state.down - 1, int(_dist(state.yards_to_go))
        defense = DEFENSE[int(rng.choice(4, p=self.defense[down, dist]))]
        if state.phase == "try":
            return "extra_point", defense
        if state.phase in {"kickoff", "free_kick"}:
            return "kickoff", defense
        if state.down == 4:
            choice = FOURTH[int(rng.choice(3, p=self.fourth[dist, int(_field(state.yardline_100))]))]
            if choice != "go":
                return choice, defense
        return OFFENSE[int(rng.choice(4, p=self.offense[down, dist]))], defense
