"""Scrimmage-kernel protocol and an empirical resampling stub.

The real kernel is developed separately. ``EmpiricalScrimmageKernel`` only
exists so the composed transition function can be exercised end to end: it
resamples penalty-free donor snaps from ``data/dataset/scrimmage.parquet``
in the same field band, weighted by the donor's call allocations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from football_transition.core.dataset import FIELD_BANDS
from football_transition.core.rules import GameState, TransitionOutcome

OFFENSE_CALLS = ("run", "screen", "short", "deep")
DEFENSE_CALLS = ("prevent", "aggressive", "balanced_man", "balanced_zone")
DEFAULT_DATASET = Path("data/dataset/scrimmage.parquet")


class ScrimmageKernel(Protocol):
    def sample(
        self, state: GameState, offense_call: str, defense_call: str, rng: np.random.Generator,
    ) -> tuple[TransitionOutcome, float]:
        """Penalty-free outcome in the original offense's coordinates, plus live-play seconds."""
        ...


def field_band(yardline_100: float) -> int:
    """Same right-closed bins as ``core.dataset`` (``pd.cut(..., FIELD_BANDS)``)."""
    band = int(np.searchsorted(FIELD_BANDS, yardline_100, side="left")) - 1
    return min(max(band, 0), len(FIELD_BANDS) - 2)


def legal_outcome(state: GameState, event: str, gain: float, out_of_bounds: bool = False) -> TransitionOutcome:
    """Transplant a donor's (event, gain) to ``state`` with legal field geometry.

    A donor gain that would cross the offense's target goal becomes a
    touchdown and one that crosses its own goal becomes a safety, which is
    what would physically happen. Turnover return spots are clipped to the
    field interior. Scores keep their event; their gain is cosmetic.
    """
    y = state.yardline_100
    if event == "incomplete":
        return TransitionOutcome("incomplete", 0.0)
    if event == "offense_td":
        return TransitionOutcome("offense_td", y)
    if event in {"defense_td", "safety"}:
        return TransitionOutcome(event, gain)
    end = y - gain
    if event in {"interception", "fumble_lost"}:
        return TransitionOutcome(event, y - float(np.clip(end, 1.0, 99.0)), possession_changed=True)
    if end <= 0:
        return TransitionOutcome("offense_td", y)
    if end >= 100:
        return TransitionOutcome("safety", y - 100.0)
    return TransitionOutcome(event, gain, out_of_bounds=out_of_bounds)


class EmpiricalScrimmageKernel:
    """Resample a donor snap with probability ∝ p_<offense> × p_<defense> in the same field band.

    Run calls draw only designed-run donors and pass calls only dropbacks,
    so the rules engine's run/dropback event checks hold. Missing live-play
    seconds (all of 2021, ~5% later) are filled with the (action, event)
    median. Empty cells fall back to pooling over the defensive call, then
    over field bands.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        frame = frame.dropna(subset=["event", "gain"]).reset_index(drop=True)
        seconds = frame.groupby(["action", "event"]).live_seconds.transform("median")
        frame["live_seconds"] = frame.live_seconds.fillna(seconds).fillna(frame.live_seconds.median())
        self.event = frame.event.astype(str).to_numpy()
        self.gain = frame.gain.astype(float).to_numpy()
        self.out_of_bounds = frame.out_of_bounds.fillna(False).astype(bool).to_numpy()
        self.seconds = frame.live_seconds.astype(float).to_numpy()
        self.band = frame.field_band.astype(int).to_numpy()
        is_run = (frame.action == "run").to_numpy()
        self._p = {
            call: frame[f"p_{call}"].to_numpy(float) * (is_run if call == "run" else ~is_run)
            for call in OFFENSE_CALLS
        } | {call: frame[f"p_{call}"].to_numpy(float) for call in DEFENSE_CALLS}
        self._cells: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def load(cls, path: Path = DEFAULT_DATASET, seasons: tuple[int, ...] | None = None) -> EmpiricalScrimmageKernel:
        columns = ["season", "action", "event", "gain", "out_of_bounds", "live_seconds", "field_band",
                   *(f"p_{c}" for c in OFFENSE_CALLS + DEFENSE_CALLS)]
        frame = pd.read_parquet(path, columns=columns)
        if seasons is not None:
            frame = frame[frame.season.isin(seasons)]
        return cls(frame)

    def call_frequencies(self) -> tuple[dict[str, float], dict[str, float]]:
        """League call shares implied by the donor allocations."""
        offense = {c: float(self._p[c].sum()) for c in OFFENSE_CALLS}
        defense = {c: float(self._p[c].sum()) for c in DEFENSE_CALLS}
        return ({c: v / sum(offense.values()) for c, v in offense.items()},
                {c: v / sum(defense.values()) for c, v in defense.items()})

    def _cell(self, band: int, offense_call: str, defense_call: str) -> tuple[np.ndarray, np.ndarray]:
        key = (band, offense_call, defense_call)
        if key not in self._cells:
            in_band = self.band == band
            for weight in (self._p[offense_call] * self._p[defense_call] * in_band,
                           self._p[offense_call] * in_band,
                           self._p[offense_call]):
                index = np.flatnonzero(weight > 0)
                if index.size:
                    break
            else:
                raise ValueError(f"No donor snaps for call {offense_call!r}")
            cdf = np.cumsum(weight[index])
            self._cells[key] = (index, cdf / cdf[-1])
        return self._cells[key]

    def sample(
        self, state: GameState, offense_call: str, defense_call: str, rng: np.random.Generator,
    ) -> tuple[TransitionOutcome, float]:
        if offense_call not in OFFENSE_CALLS or defense_call not in DEFENSE_CALLS:
            raise ValueError(f"Unknown calls: {offense_call!r}, {defense_call!r}")
        index, cdf = self._cell(field_band(state.yardline_100), offense_call, defense_call)
        row = index[min(int(np.searchsorted(cdf, rng.random(), side="right")), index.size - 1)]
        outcome = legal_outcome(state, self.event[row], self.gain[row], bool(self.out_of_bounds[row]))
        return outcome, float(self.seconds[row])
