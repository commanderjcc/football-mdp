"""Sample penalty-free scrimmage transitions from the fitted Bayesian kernel.

``ScrimmageKernel.sample`` returns a rules-engine ``TransitionOutcome`` and the
live-play seconds. Pass the outcome to ``apply_outcome`` with
``rules_action(offense_call, outcome)``: a run call can still end in a pass
mechanism (RPO throws), which the rules engine treats as a dropback.

By default the kernel uses posterior-mean cell laws, which is the exact
posterior predictive for a single snap. ``kernel.draw(i)`` fixes one joint
posterior draw instead, so a simulator can propagate parameter uncertainty
(run many games per draw, across draws).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.core.live_time import MAX_LIVE_SECONDS
from football_transition.core.rules import GameState, TransitionOutcome

from .conjugate import ConjugatePosterior
from .data import (
    BIN_OF_GAIN,
    BIN_SHAPE,
    GAIN_GRID,
    GAIN_MAX,
    MECHANISMS,
    N_BINS,
    SACK_BINS,
    TURNOVER_EDGES,
    band_of,
    turnover_zone,
)

MIN_LIVE_SECONDS = 0.5


def integer_pmf(bin_probs: np.ndarray, n_bins: int) -> np.ndarray:
    pmf = bin_probs[..., np.minimum(BIN_OF_GAIN, n_bins - 1)] * BIN_SHAPE
    return np.where(BIN_OF_GAIN < n_bins, pmf, 0.0)


def _normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return p / p.sum(-1, keepdims=True)


def rules_action(offense_call: str, outcome: TransitionOutcome) -> str:
    if offense_call == "run" and outcome.event not in {"incomplete", "sack"}:
        return "run"
    return "dropback"


@dataclass(frozen=True)
class KernelParameters:
    mech: np.ndarray  # (4, 4, B, 5)
    gain: np.ndarray  # (4, 4, B, 17)
    sack: np.ndarray  # (4, 4, B, 5)
    oob: np.ndarray  # (4, 17)
    time_mu: np.ndarray  # (4, G)
    time_sigma: np.ndarray  # (4, G)
    turnover: np.ndarray  # (2, zones, 4, T)


class ScrimmageKernel:
    def __init__(self, cell_draws: dict[str, np.ndarray], conjugate: ConjugatePosterior,
                 params: KernelParameters | None = None):
        self.cell_draws = cell_draws
        self.conjugate = conjugate
        if params is None:
            mean = conjugate.mean()
            params = KernelParameters(
                mech=cell_draws["mech"].mean(0), gain=cell_draws["gain"].mean(0), sack=cell_draws["sack"].mean(0),
                oob=mean["oob"], time_mu=mean["time_mu"], time_sigma=mean["time_sigma"], turnover=mean["turnover"],
            )
        self.params = params
        self._mech = _normalize(params.mech)
        self._play_pmf = _normalize(integer_pmf(params.gain, N_BINS))
        self._sack_pmf = _normalize(integer_pmf(params.sack, SACK_BINS))
        self._turnover = _normalize(params.turnover)

    @classmethod
    def load(cls, directory: str | Path = "data/kernel") -> ScrimmageKernel:
        directory = Path(directory)
        with np.load(directory / "cells.npz") as f:
            cells = {k: f[k] for k in f.files}
        return cls(cells, ConjugatePosterior.load(directory / "conjugate.npz"))

    @property
    def n_draws(self) -> int:
        return len(self.cell_draws["mech"])

    def draw(self, index: int, rng: np.random.Generator) -> ScrimmageKernel:
        """A kernel with every parameter fixed at one joint posterior draw."""
        c = self.conjugate.draw(rng)
        params = KernelParameters(
            mech=self.cell_draws["mech"][index], gain=self.cell_draws["gain"][index],
            sack=self.cell_draws["sack"][index], oob=c["oob"], time_mu=c["time_mu"],
            time_sigma=c["time_sigma"], turnover=c["turnover"],
        )
        return ScrimmageKernel(self.cell_draws, self.conjugate, params)

    def sample(self, state: GameState, offense_call: str, defense_call: str,
               rng: np.random.Generator) -> tuple[TransitionOutcome, float]:
        o, d = OFFENSE.index(offense_call), DEFENSE.index(defense_call)
        y = round(state.yardline_100)
        f = int(band_of(y))
        p = self.params
        mech = MECHANISMS[rng.choice(len(MECHANISMS), p=self._mech[o, d, f])]
        oob = False
        if mech == "play":
            g = int(rng.choice(GAIN_GRID, p=self._play_pmf[o, d, f]))
            if g >= y:
                outcome = TransitionOutcome("offense_td", float(y))
            elif g <= y - 100:
                outcome = TransitionOutcome("safety", float(y - 100))
            else:
                oob = bool(rng.random() < p.oob[o, BIN_OF_GAIN[g - GAIN_GRID[0]]])
                outcome = TransitionOutcome("normal", float(g), out_of_bounds=oob)
            group = BIN_OF_GAIN[min(max(g, int(GAIN_GRID[0])), min(y, GAIN_MAX)) - GAIN_GRID[0]]
        elif mech == "incomplete":
            outcome, group = TransitionOutcome("incomplete", 0.0), N_BINS
        elif mech == "sack":
            g = int(rng.choice(GAIN_GRID, p=self._sack_pmf[o, d, f]))
            outcome = (TransitionOutcome("safety", float(y - 100)) if g <= y - 100
                       else TransitionOutcome("sack", float(g)))
            group = N_BINS + 1
        else:
            m = 0 if mech == "interception" else 1
            b = rng.choice(len(TURNOVER_EDGES) - 1, p=self._turnover[m, int(turnover_zone(y)), o])
            g = int(rng.integers(TURNOVER_EDGES[b], TURNOVER_EDGES[b + 1]))
            end = y - g  # where the ball is dead, in the old offense's yardline_100
            if end >= 100:
                outcome = TransitionOutcome("defense_td", float(y - 100), possession_changed=True)
            else:
                if end <= 0:  # downed in the old defense's end zone: touchback at its 20
                    g = y - 20
                outcome = TransitionOutcome(mech, float(g), possession_changed=True)
            group = N_BINS + 2
        seconds = float(np.exp(rng.normal(p.time_mu[o, group], p.time_sigma[o, group])))
        seconds = min(max(seconds, MIN_LIVE_SECONDS), MAX_LIVE_SECONDS, state.seconds_remaining)
        return outcome, seconds

    def with_params(self, **changes) -> ScrimmageKernel:
        return ScrimmageKernel(self.cell_draws, self.conjugate, replace(self.params, **changes))
