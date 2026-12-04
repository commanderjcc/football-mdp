"""Held-out predictive scores for the cell laws fitted by NUTS or MAP.

The scored target of a snap is its mechanism plus, for plays and sacks, the
yardage bin (restricted to the legal field) or the touchdown/safety tail. The
predictive probability mixes the cell laws with the snap's own call weights:
p_i = sum_{o,d} w_io w_id P(target_i | o, d, y_i).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from football_transition.core.dataset import OFFENSE_WEIGHTS

from .conjugate import oob_clock_bucket
from .data import GAIN_BINS, GAIN_GRID, GAIN_MIN, N_BINS, SACK_BINS, cell_weights, gain_bin
from .sampler import integer_pmf

BIN_LO = np.array([lo for lo, _ in GAIN_BINS])
BIN_HI = np.array([hi for _, hi in GAIN_BINS])


def _range_prob(cdf: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """P(lo <= G <= hi) from a cdf over GAIN_GRID; cdf shape (n, 4, 4, grid)."""
    lo_i = np.clip(lo - GAIN_MIN - 1, -1, len(GAIN_GRID) - 1)
    hi_i = np.clip(hi - GAIN_MIN, -1, len(GAIN_GRID) - 1)
    take = lambda idx: np.where(idx[:, None, None] >= 0,
                                np.take_along_axis(cdf, np.maximum(idx, 0)[:, None, None, None], -1)[..., 0], 0.0)
    return np.maximum(take(hi_i) - take(lo_i), 0.0)


def target_cell_probs(cells: dict[str, np.ndarray], df: pd.DataFrame) -> np.ndarray:
    """(n, 4, 4) probability of each snap's observed target under every cell law (one parameter set)."""
    band = df["band"].to_numpy()
    y = df["y"].to_numpy()
    mech = df["mechanism"].cat.codes.to_numpy()
    event = df["event"].astype(str).to_numpy()
    g = df["gain_i"].to_numpy()

    mech_p = np.moveaxis(cells["mech"][:, :, band, :], 2, 0)  # (n, 4, 4, 5)
    p = np.take_along_axis(mech_p, mech[:, None, None, None], -1)[..., 0]
    comp = np.ones_like(p)

    play_cdf = np.cumsum(integer_pmf(np.moveaxis(cells["gain"][:, :, band, :], 2, 0), N_BINS), -1)
    sack_cdf = np.cumsum(integer_pmf(np.moveaxis(cells["sack"][:, :, band, :], 2, 0), SACK_BINS), -1)
    b = gain_bin(g)
    for is_mech, cdf, top in ((mech == 0, play_cdf, y - 1), (mech == 2, sack_cdf, np.zeros_like(y))):
        td = is_mech & (event == "offense_td")
        sf = is_mech & (event == "safety")
        ordinary = is_mech & ~td & ~sf
        lo = np.where(td, y, np.where(sf, GAIN_MIN, np.maximum(BIN_LO[b], y - 99)))
        hi = np.where(td, GAIN_GRID[-1], np.where(sf, y - 100, np.minimum(BIN_HI[b], top)))
        prob = _range_prob(cdf, lo, hi)
        comp = np.where((td | sf | ordinary)[:, None, None], prob, comp)
    return p * comp


def snap_probabilities(cell_draws: dict[str, np.ndarray], df: pd.DataFrame, max_draws: int = 200,
                       seed: int = 0) -> np.ndarray:
    """Posterior predictive probability of every snap's target, averaging over draws."""
    w = cell_weights(df)
    n_draws = len(cell_draws["mech"])
    idx = np.random.default_rng(seed).choice(n_draws, size=min(max_draws, n_draws), replace=False)
    total = np.zeros(len(df))
    for i in idx:
        total += (w * target_cell_probs({k: v[i] for k, v in cell_draws.items()}, df)).sum((1, 2))
    return total / len(idx)


def clustered_difference(logp_a: np.ndarray, logp_b: np.ndarray, games: np.ndarray, reps: int = 2000,
                         seed: int = 0) -> dict[str, float]:
    """Mean per-snap log-score difference (a - b) with a game-cluster bootstrap 95% interval."""
    codes, inverse = np.unique(games, return_inverse=True)
    diff = np.bincount(inverse, logp_a - logp_b, len(codes))
    size = np.bincount(inverse, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        pick = rng.integers(0, len(codes), len(codes))
        boots.append(diff[pick].sum() / size[pick].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(diff.sum() / size.sum()), "lo": float(lo), "hi": float(hi)}


def oob_probabilities(oob_rates: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Predictive P(out_of_bounds) for non-scoring plays from a (4, 17) or (C, 4, 17) OOB table."""
    w = df[list(OFFENSE_WEIGHTS)].to_numpy(float)
    gb = gain_bin(df["gain_i"].to_numpy())
    if oob_rates.ndim == 2:
        p = oob_rates[:, gb].T
    elif oob_rates.ndim == 3:
        cb = oob_clock_bucket(df["quarter"].to_numpy(), df["quarter_seconds_remaining"].to_numpy())
        p = oob_rates[cb, :, gb]
    else:
        raise ValueError(f"Expected 2D or 3D OOB table, got shape {oob_rates.shape}")
    return (w * p).sum(1)


def oob_log_score(oob_prob: np.ndarray, oob_obs: np.ndarray) -> np.ndarray:
    """Per-play Bernoulli log score of out-of-bounds outcomes."""
    p = np.clip(oob_prob, 1e-12, 1.0 - 1e-12)
    obs = np.asarray(oob_obs, dtype=float)
    return np.where(obs == 1.0, np.log(p), np.log(1.0 - p))
