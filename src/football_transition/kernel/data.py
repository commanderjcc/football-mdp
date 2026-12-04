"""Aggregate the soft-labelled scrimmage table into sufficient statistics.

Every snap carries offense weights ``p_<call>`` and defense weights ``p_<call>``.
The kernel uses the weighted (fractional) likelihood of ``core.dataset.expand_weighted``:
snap *i* contributes ``w_io * w_id`` of an observation to cell ``(o, d)``. Because
every component below is a categorical or exponential-family likelihood, the
weighted log-likelihood depends on the data only through weighted counts, so the
model is fit on small tensors instead of ~10^5 snaps x 16 call pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from football_transition.core.dataset import DEFENSE_WEIGHTS, FIELD_BANDS, OFFENSE_WEIGHTS

MECHANISMS = ("play", "incomplete", "sack", "interception", "fumble_lost")
N_BANDS = len(FIELD_BANDS) - 1

# Integer-yard support of a ball-carrier/sack gain, and the 17 yardage bins
# (inclusive bounds) used by the field-position study. A bin spreads its mass
# uniformly over its integer yards, so the touchdown and safety probabilities
# are exact tail sums at any yardline.
GAIN_MIN, GAIN_MAX = -99, 99
GAIN_BINS = (
    (-99, -11), (-10, -6), (-5, -2), (-1, -1), (0, 0), (1, 1), (2, 2), (3, 3), (4, 4),
    (5, 6), (7, 9), (10, 14), (15, 19), (20, 29), (30, 39), (40, 59), (60, 99),
)
N_BINS = len(GAIN_BINS)
GAIN_GRID = np.arange(GAIN_MIN, GAIN_MAX + 1)
BIN_OF_GAIN = np.searchsorted([lo for lo, _ in GAIN_BINS], GAIN_GRID, side="right") - 1
BIN_WIDTH = np.array([hi - lo + 1 for lo, hi in GAIN_BINS], dtype=float)
# Share of a bin's mass on each integer yard. Uniform, except that losses beyond
# 10 yards decay geometrically (mean excess about 2 yards on 2021-23 sacks and plays)
# so that safeties from deep in a team's own territory stay rare.
LOSS_TAIL_RATIO = 2 / 3
BIN_SHAPE = 1.0 / BIN_WIDTH[BIN_OF_GAIN]
_tail = BIN_OF_GAIN == 0
BIN_SHAPE[_tail] = LOSS_TAIL_RATIO ** (-11 - GAIN_GRID[_tail])
BIN_SHAPE[_tail] /= BIN_SHAPE[_tail].sum()
SACK_BINS = 5  # sacks only use bins b00..b04 (gain <= 0)

# Turnover net displacement (interception or lost fumble, return included) in
# the original offense's coordinates, on 5-yard bins.
TURNOVER_EDGES = np.arange(-100, 105, 5)
N_TURNOVER_BINS = len(TURNOVER_EDGES) - 1
TURNOVER_ZONES = (21, 80)  # red zone (y <= 20), middle, own deep territory (y >= 80)


def turnover_zone(yardline: np.ndarray | int) -> np.ndarray:
    return np.digitize(np.asarray(yardline), TURNOVER_ZONES)

# 2021 is excluded from training: it has no FTN charting or live-time labels, so its screen,
# pass-depth and sack/scramble call labels are imputed differently. Dropping it improves the
# 2024 held-out log score by 0.0099 nats/snap (game-clustered 95% CI 0.0089-0.0108).
SPLITS = {"train": (2022, 2023), "validation": (2024,), "test": (2025,), "excluded": (2021,)}


def band_of(yardline: np.ndarray | int) -> np.ndarray:
    return np.searchsorted(FIELD_BANDS[1:-1], np.asarray(yardline), side="left")


def gain_bin(gain: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(gain, dtype=int), GAIN_MIN, GAIN_MAX)
    return BIN_OF_GAIN[clipped - GAIN_MIN]


def load(path: str = "data/dataset/scrimmage.parquet", seasons: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Known-endpoint snaps with the mechanism coding used by every component."""
    df = pd.read_parquet(path)
    df = df[df["endpoint_status"] == "known"].copy()
    if seasons is not None:
        df = df[df["season"].isin(seasons)]
    event = df["event"].astype(str)
    mech = np.select(
        [
            event.eq("offense_td").to_numpy(),  # an offense TD stands even if a fumble was recorded on the play
            event.eq("incomplete").to_numpy(),
            (df["is_interception"] & ~df["is_fumble_lost"]).to_numpy(),
            df["is_fumble_lost"].to_numpy(),
            (df["is_sack"] & ~event.isin(["defense_td", "fumble_lost"])).to_numpy(),
        ],
        ["play", "incomplete", "interception", "fumble_lost", "sack"],
        "play",
    )
    df["mechanism"] = pd.Categorical(mech, categories=MECHANISMS)
    df["y"] = df["yardline_100"].astype(int)
    df["band"] = band_of(df["y"].to_numpy())
    df["gain_i"] = df["gain"].astype(int)
    df["season_i"] = df["season"].astype(int)
    return df.reset_index(drop=True)


def cell_weights(df: pd.DataFrame) -> np.ndarray:
    """(n, 4, 4) joint offense x defense weights."""
    off = df[list(OFFENSE_WEIGHTS)].to_numpy(float)
    de = df[list(DEFENSE_WEIGHTS)].to_numpy(float)
    return off[:, :, None] * de[:, None, :]


@dataclass(frozen=True)
class Counts:
    """Weighted sufficient statistics, axes (offense, defense, band|yardline, category)."""

    mechanism: np.ndarray  # (4, 4, B, 5)
    play_bins: np.ndarray  # (4, 4, B, 17) non-scoring ball-carrier plays
    play_td: np.ndarray  # (4, 4, 100) offense TD at yardline y (censored above)
    play_safety: np.ndarray  # (4, 4, 100) safety on a play at yardline y (censored below)
    sack_bins: np.ndarray  # (4, 4, B, 5)
    sack_safety: np.ndarray  # (4, 4, 100)
    n_snaps: float


def counts(df: pd.DataFrame) -> Counts:
    w = cell_weights(df)
    band = df["band"].to_numpy()
    y = df["y"].to_numpy()
    mech = df["mechanism"].cat.codes.to_numpy()
    event = df["event"].astype(str).to_numpy()
    g = df["gain_i"].to_numpy()

    def scatter(mask: np.ndarray, index: tuple[np.ndarray, ...], shape: tuple[int, ...]) -> np.ndarray:
        out = np.zeros((4, 4, *shape))
        flat = np.ravel_multi_index(tuple(i[mask] for i in index), shape)
        for o in range(4):
            for d in range(4):
                out[o, d] += np.bincount(flat, weights=w[mask, o, d], minlength=int(np.prod(shape))).reshape(shape)
        return out

    play = mech == 0
    td = play & (event == "offense_td")
    safety = event == "safety"
    open_play = play & ~td & ~safety
    sack = mech == 2
    return Counts(
        mechanism=scatter(np.ones(len(df), bool), (band, mech), (N_BANDS, len(MECHANISMS))),
        play_bins=scatter(open_play, (band, gain_bin(g)), (N_BANDS, N_BINS)),
        play_td=scatter(td, (y,), (100,)),
        play_safety=scatter(play & safety, (y,), (100,)),
        sack_bins=scatter(sack & ~safety, (band, np.minimum(gain_bin(g), SACK_BINS - 1)), (N_BANDS, SACK_BINS)),
        sack_safety=scatter(sack & safety, (y,), (100,)),
        n_snaps=float(len(df)),
    )
