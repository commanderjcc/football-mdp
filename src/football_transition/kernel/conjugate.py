"""Conjugate Bayesian components of the scrimmage kernel.

These laws depend on the realized mechanism and gain far more than on the
calls, so each uses a closed-form posterior with partial pooling: the cell
prior is centered on the pooled estimate with a fixed pseudo-count.

* Out of bounds | play, clock bucket, offense call, gain bin: Beta-Binomial.
* log live seconds | mechanism, offense call, gain group: Normal-Inverse-Gamma.
  2022+ only (2021 has no live-time labels).
* Turnovers (interception or lost fumble), by field zone and offense call:
  P(defensive TD) is Beta-Binomial; the net gain of a non-scoring turnover
  (return included) is Dirichlet over 5-yard bins, truncated to the legal field
  when sampled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from football_transition.core.dataset import OFFENSE_WEIGHTS

from .data import N_BINS, N_TURNOVER_BINS, TURNOVER_EDGES, TURNOVER_ZONES, gain_bin, turnover_zone

MECH_GROUPS = ("play", "incomplete", "sack", "turnover")
N_TIME_GROUPS = N_BINS + 3  # play bins, then incomplete, sack, turnover
OOB_CLOCK_BUCKETS = ("under_2m", "q4_2_to_5m", "other")
N_OOB_CLOCK = len(OOB_CLOCK_BUCKETS)
OOB_PSEUDO = 20.0
TIME_KAPPA = 20.0
TIME_NU = 20.0
TURNOVER_ALPHA = 30.0
TURNOVER_TD_PSEUDO = 20.0


def offense_weights(df: pd.DataFrame) -> np.ndarray:
    return df[list(OFFENSE_WEIGHTS)].to_numpy(float)


def oob_clock_bucket(quarter: np.ndarray | int, seconds_remaining: np.ndarray | float) -> np.ndarray:
    """Clock bucket for out-of-bounds rate: 0 = Q2/Q4 <2:00, 1 = Q4 [2:00, 5:00], 2 = other."""
    q = np.asarray(quarter)
    s = np.asarray(seconds_remaining, dtype=float)
    return np.where(((q == 2) | (q == 4)) & (s < 120.0), 0, np.where((q == 4) & (s <= 300.0), 1, 2))


def _non_scoring_plays(df: pd.DataFrame) -> np.ndarray:
    mech = df["mechanism"].astype(str).to_numpy()
    event = df["event"].astype(str).to_numpy()
    return (mech == "play") & ~np.isin(event, ["offense_td", "safety"])


def fit_oob_pooled(df: pd.DataFrame) -> np.ndarray:
    """Pooled (offense call, gain bin) Beta-Binomial OOB posterior mean without clock conditioning."""
    w = offense_weights(df)
    play = _non_scoring_plays(df)
    oob = df["out_of_bounds"].fillna(0).to_numpy(float)
    gb = gain_bin(df["gain_i"].to_numpy())
    n = np.stack([np.bincount(gb[play], w[play, o], N_BINS) for o in range(4)])
    k = np.stack([np.bincount(gb[play], (w[:, o] * oob)[play], N_BINS) for o in range(4)])
    pooled = (k.sum(0) + 1) / (n.sum(0) + 2)
    a = OOB_PSEUDO * pooled + k
    b = OOB_PSEUDO * (1 - pooled) + (n - k)
    return a / (a + b)


def time_group(df: pd.DataFrame) -> np.ndarray:
    mech = df["mechanism"].astype(str).to_numpy()
    group = gain_bin(df["gain_i"].to_numpy())
    group = np.where(mech == "incomplete", N_BINS, group)
    group = np.where(mech == "sack", N_BINS + 1, group)
    return np.where(np.isin(mech, ["interception", "fumble_lost"]), N_BINS + 2, group)


def turnover_bin(gain: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(TURNOVER_EDGES, gain, side="right") - 1, 0, N_TURNOVER_BINS - 1)


@dataclass(frozen=True)
class ConjugatePosterior:
    oob_a: np.ndarray  # (C, 4, 17) Beta posterior by clock bucket, offense call, gain bin
    oob_b: np.ndarray
    time_mu: np.ndarray  # (4, G) NIG posterior on log seconds
    time_kappa: np.ndarray
    time_alpha: np.ndarray
    time_beta: np.ndarray
    turnover_alpha: np.ndarray  # (2, zones, 4, T) Dirichlet posterior of non-TD net gain, [interception, fumble_lost]
    turnover_td_a: np.ndarray  # (2, zones, 4) Beta posterior of a defensive TD
    turnover_td_b: np.ndarray

    def __post_init__(self) -> None:
        expected = (N_OOB_CLOCK, 4, N_BINS)
        if self.oob_a.shape != expected or self.oob_b.shape != expected:
            raise ValueError(
                f"Expected oob_a and oob_b shape {expected}, got {self.oob_a.shape} and {self.oob_b.shape}; "
                "regenerate conjugate.npz with the clock-conditioned OOB fit"
            )

    def save(self, path) -> None:
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path) -> ConjugatePosterior:
        with np.load(path) as f:
            return cls(**{k: f[k] for k in f.files})

    def draw(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """One joint posterior draw of every conjugate parameter."""
        sigma2 = 1.0 / rng.gamma(self.time_alpha, 1.0 / self.time_beta)
        return {
            "oob": rng.beta(self.oob_a, self.oob_b),
            "time_mu": rng.normal(self.time_mu, np.sqrt(sigma2 / self.time_kappa)),
            "time_sigma": np.sqrt(sigma2),
            "turnover": np.apply_along_axis(rng.dirichlet, -1, self.turnover_alpha),
            "turnover_td": rng.beta(self.turnover_td_a, self.turnover_td_b),
        }

    def mean(self) -> dict[str, np.ndarray]:
        return {
            "oob": self.oob_a / (self.oob_a + self.oob_b),
            "time_mu": self.time_mu,
            # Predictive spread: E[sigma^2] inflated by (kappa + 1) / kappa for uncertainty in the mean.
            "time_sigma": np.sqrt(self.time_beta / (self.time_alpha - 1) * (1 + 1 / self.time_kappa)),
            "turnover": self.turnover_alpha / self.turnover_alpha.sum(-1, keepdims=True),
            "turnover_td": self.turnover_td_a / (self.turnover_td_a + self.turnover_td_b),
        }


def fit(df: pd.DataFrame) -> ConjugatePosterior:
    w = offense_weights(df)
    mech = df["mechanism"].astype(str).to_numpy()
    event = df["event"].astype(str).to_numpy()
    gain = df["gain_i"].to_numpy()
    y = df["y"].to_numpy()

    # Out of bounds on non-scoring ball-carrier plays, conditioned on clock bucket.
    play = _non_scoring_plays(df)
    oob = df["out_of_bounds"].fillna(0).to_numpy(float)
    gb = gain_bin(gain)
    cb = oob_clock_bucket(df["quarter"].to_numpy(), df["quarter_seconds_remaining"].to_numpy())
    pooled_og = fit_oob_pooled(df)
    oob_a = np.zeros((N_OOB_CLOCK, 4, N_BINS))
    oob_b = np.zeros((N_OOB_CLOCK, 4, N_BINS))
    for c in range(N_OOB_CLOCK):
        sel = play & (cb == c)
        nc = np.stack([np.bincount(gb[sel], w[sel, o], N_BINS) for o in range(4)])
        kc = np.stack([np.bincount(gb[sel], (w[:, o] * oob)[sel], N_BINS) for o in range(4)])
        oob_a[c] = OOB_PSEUDO * pooled_og + kc
        oob_b[c] = OOB_PSEUDO * (1 - pooled_og) + (nc - kc)

    # Live seconds on log scale, 2022+ labelled snaps.
    ok = (df["live_label_status"].astype(str).to_numpy() == "ok") & np.isfinite(df["live_seconds"].to_numpy(float))
    t = np.log(df["live_seconds"].to_numpy(float)[ok])
    g = time_group(df)[ok]
    wt = w[ok]
    G = N_TIME_GROUPS
    pooled_n = np.bincount(g, minlength=G).astype(float)
    pooled_mu = np.bincount(g, t, G) / np.maximum(pooled_n, 1)
    pooled_var = np.bincount(g, (t - pooled_mu[g]) ** 2, G) / np.maximum(pooled_n - 1, 1)
    pooled_var = np.where(pooled_n > 1, pooled_var, np.nanmedian(pooled_var[pooled_n > 1]))
    mu = np.zeros((4, G))
    kappa = np.zeros((4, G))
    alpha = np.zeros((4, G))
    beta = np.zeros((4, G))
    for o in range(4):
        nw = np.bincount(g, wt[:, o], G)
        mean = np.bincount(g, wt[:, o] * t, G) / np.maximum(nw, 1e-12)
        ss = np.bincount(g, wt[:, o] * (t - mean[g]) ** 2, G)
        a0 = TIME_NU / 2
        b0 = a0 * pooled_var
        kappa[o] = TIME_KAPPA + nw
        mu[o] = (TIME_KAPPA * pooled_mu + nw * mean) / kappa[o]
        alpha[o] = a0 + nw / 2
        beta[o] = b0 + ss / 2 + TIME_KAPPA * nw * (mean - pooled_mu) ** 2 / (2 * kappa[o])

    # Turnovers by field zone: defensive-TD probability, and the non-TD net gain law.
    zone = turnover_zone(y)
    n_zones = len(TURNOVER_ZONES) + 1
    turnover_alpha = np.zeros((2, n_zones, 4, N_TURNOVER_BINS))
    td_a = np.zeros((2, n_zones, 4))
    td_b = np.zeros((2, n_zones, 4))
    for m, name in enumerate(("interception", "fumble_lost")):
        for z in range(n_zones):
            sel = (mech == name) & (zone == z)
            td = sel & (event == "defense_td")
            ret = sel & ~td
            tb = turnover_bin(gain[ret])
            pooled_law = (np.bincount(tb, minlength=N_TURNOVER_BINS) + 0.5)
            pooled_law /= pooled_law.sum()
            pooled_td = (td.sum() + 0.5) / (sel.sum() + 1.0)
            for o in range(4):
                turnover_alpha[m, z, o] = TURNOVER_ALPHA * pooled_law + np.bincount(tb, w[ret, o], N_TURNOVER_BINS)
                td_a[m, z, o] = TURNOVER_TD_PSEUDO * pooled_td + w[td, o].sum()
                td_b[m, z, o] = TURNOVER_TD_PSEUDO * (1 - pooled_td) + w[ret, o].sum()
    return ConjugatePosterior(oob_a, oob_b, mu, kappa, alpha, beta, turnover_alpha, td_a, td_b)
