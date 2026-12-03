"""Identifiability analysis of the scrimmage kernel.

1. Label mixing. With fractional weights, the fitted law of cell c is
   theta_hat_c = sum_c' M[c, c'] theta_c', M[c, c'] = sum_i w_ic w_ic' / sum_i w_ic.
   Call effects are identifiable from soft labels iff M is invertible; its
   diagonal is the share of a cell's evidence that truly comes from that cell.
2. Simulation-based recovery. Draw each training snap's true calls from its
   weights, simulate outcomes from the fitted kernel, then refit (MAP) with the
   one-hot true calls and with the soft weights. Attenuation of defense contrasts
   measures the information lost to imputed labels.
3. Local structural identifiability. Rank and spectrum of the Fisher information
   of the likelihood in the ANOVA effect parameters at the MAP.
4. Practical identifiability. Prior-to-posterior contraction of cell
   probabilities from the NUTS draws.

uv run --group bayes python scripts/kernel/identifiability.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from football_transition.core.dataset import DEFENSE, DEFENSE_WEIGHTS, OFFENSE, OFFENSE_WEIGHTS
from football_transition.kernel import data
from football_transition.kernel.fitting import map_fit
from football_transition.kernel.model import (
    PLAY_REF_BIN,
    as_jax,
    cell_probabilities,
    integer_pmf,
    model,
    tail_logprobs,
    with_reference,
)
from football_transition.kernel.sampler import integer_pmf as np_integer_pmf

CELL_NAMES = [f"{o}/{d}" for o in OFFENSE for d in DEFENSE]
SHORT = {"prevent": "Prev", "aggressive": "Aggr", "balanced_man": "Man", "balanced_zone": "Zone"}
MIDFIELD = 4  # band 51-80 yards to go, the best-supported band


def mixing_matrix(df: pd.DataFrame) -> np.ndarray:
    w = data.cell_weights(df).reshape(len(df), 16)
    mass = w.sum(0)
    return (w.T @ w) / np.where(mass > 0, mass, np.nan)[:, None]


# ---------------------------------------------------------------- recovery
def simulate(cells: dict[str, np.ndarray], df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Draw true calls from the weights and outcomes from the given cell laws."""
    off = df[list(OFFENSE_WEIGHTS)].to_numpy(float)
    de = df[list(DEFENSE_WEIGHTS)].to_numpy(float)
    o = (rng.random(len(df))[:, None] > np.cumsum(off, 1)).sum(1).clip(0, 3)
    d = (rng.random(len(df))[:, None] > np.cumsum(de, 1)).sum(1).clip(0, 3)
    f, y = df["band"].to_numpy(), df["y"].to_numpy()

    def draw(probs: np.ndarray) -> np.ndarray:
        cdf = np.cumsum(probs, -1)
        return (rng.random(len(probs))[:, None] > cdf / cdf[:, -1:]).sum(1)

    mech = draw(cells["mech"][o, d, f])
    play_g = data.GAIN_GRID[draw(np_integer_pmf(cells["gain"][o, d, f], data.N_BINS))]
    sack_g = data.GAIN_GRID[draw(np_integer_pmf(cells["sack"][o, d, f], data.SACK_BINS))]
    g = np.where(mech == 0, play_g, np.where(mech == 2, sack_g, 0))
    event = np.select(
        [(mech == 0) & (g >= y), np.isin(mech, [0, 2]) & (g <= y - 100), mech == 0, mech == 1, mech == 2, mech == 3],
        ["offense_td", "safety", "normal", "incomplete", "sack", "interception"], "fumble_lost")
    out = df[["band", "y", "game_id", *OFFENSE_WEIGHTS, *DEFENSE_WEIGHTS]].copy()
    out["mechanism"] = pd.Categorical(np.array(data.MECHANISMS)[mech], categories=data.MECHANISMS)
    out["event"] = event
    out["gain_i"] = np.where(event == "offense_td", y, np.where(event == "safety", y - 100, g))
    out["true_o"], out["true_d"] = o, d
    return out


def one_hot(sim: pd.DataFrame) -> pd.DataFrame:
    hard = sim.copy()
    hard[list(OFFENSE_WEIGHTS)] = np.eye(4)[sim["true_o"]]
    hard[list(DEFENSE_WEIGHTS)] = np.eye(4)[sim["true_d"]]
    return hard


def summaries(cells: dict[str, np.ndarray], band: int = MIDFIELD) -> dict[str, np.ndarray]:
    """Interpretable cell quantities at one field band, each (4, 4)."""
    gain = cells["gain"][:, :, band]
    return {
        "P(incomplete)": cells["mech"][:, :, band, 1],
        "P(sack)": cells["mech"][:, :, band, 2],
        "P(interception)": cells["mech"][:, :, band, 3],
        "P(gain >= 10 | play)": gain[..., 11:].sum(-1),
        "P(gain <= 0 | play)": gain[..., :5].sum(-1),
    }


def defense_contrast(x: np.ndarray) -> np.ndarray:
    """Deviation of each non-Prevent defense from their mean, per offense call: (4, 3)."""
    x = x[:, 1:]
    return x - x.mean(1, keepdims=True)


# ---------------------------------------------------------------- Fisher information
def effect_loglik(counts: dict[str, jnp.ndarray]):
    """Log-likelihood as a function of the flat ANOVA effects (no hyperparameters)."""
    shapes = {}
    for name, k in (("mech", 4), ("gain", 16)):
        shapes |= {f"{name}_base": (k,), f"{name}_off": (4, k), f"{name}_def": (4, k), f"{name}_off_def": (4, 4, k),
                   f"{name}_off_band": (4, data.N_BANDS, k), f"{name}_band": (data.N_BANDS, k)}
    sizes = {k: int(np.prod(v)) for k, v in shapes.items()}

    def unflat(x):
        out, i = {}, 0
        for k, shp in shapes.items():
            out[k] = x[i:i + sizes[k]].reshape(shp)
            i += sizes[k]
        return out

    def eta(p, name):
        return (p[f"{name}_base"] + p[f"{name}_off"][:, None, None] + p[f"{name}_def"][None, :, None]
                + p[f"{name}_off_def"][:, :, None] + p[f"{name}_off_band"][:, None] + p[f"{name}_band"][None, None])

    def loglik(x):
        p = unflat(x)
        mech = jax.nn.log_softmax(with_reference(eta(p, "mech"), 0), -1)
        play = jax.nn.log_softmax(with_reference(eta(p, "gain"), PLAY_REF_BIN), -1)
        log_td, log_sf = tail_logprobs(integer_pmf(play, data.N_BINS))
        return (jnp.sum(counts["mechanism"] * mech) + jnp.sum(counts["play_bins"] * play)
                + jnp.sum(counts["play_td"][:, :, 1:] * log_td) + jnp.sum(counts["play_safety"][:, :, 1:] * log_sf))

    def from_map(s):
        parts = []
        for k in shapes:
            name, block = k.split("_", 1)
            v = s[f"{name}_base"] if block == "base" else s[k]
            parts.append(np.asarray(v).reshape(-1))
        return np.concatenate(parts)

    return loglik, from_map, shapes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset/scrimmage.parquet")
    ap.add_argument("--posterior", type=Path, default=Path("data/kernel/posterior_train.npz"))
    ap.add_argument("--out", type=Path, default=Path("reports/kernel"))
    ap.add_argument("--replicates", type=int, default=3)
    args = ap.parse_args()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    train = data.load(args.dataset, data.SPLITS["train"])
    everything = data.load(args.dataset)

    # 1. Label mixing ----------------------------------------------------
    sources = {
        "Charted defense (BDB 2022)": everything["defense_label_source"].eq("bdb_chart_or_tracking"),
        "Imputed defense (all seasons)": everything["defense_label_source"].eq("imputed_nonprevent"),
    }
    results["mixing"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), constrained_layout=True)
    for ax, (name, sel) in zip(axes, sources.items()):
        m = mixing_matrix(everything[sel.to_numpy()])
        supported = ~np.isnan(np.diag(m))
        sub = m[np.ix_(supported, supported)]
        sv = np.linalg.svd(sub, compute_uv=False)
        results["mixing"][name] = {
            "snaps": int(sel.sum()),
            "diagonal": {CELL_NAMES[i]: round(float(m[i, i]), 3) for i in np.flatnonzero(supported)},
            "condition_number": float(sv[0] / sv[-1]), "smallest_singular_value": float(sv[-1]),
        }
        im = ax.imshow(np.nan_to_num(m), vmin=0, vmax=1, cmap="viridis")
        labels = [f"{o[:5]}/{SHORT[d]}" for o in OFFENSE for d in DEFENSE]
        ax.set_xticks(range(16), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(16), labels, fontsize=7)
        ax.set_title(f"{name}\ncond(M) = {sv[0] / sv[-1]:.1f} on supported cells", fontsize=10)
        ax.set_xlabel("true call pair c'")
        ax.set_ylabel("fitted cell c")
    fig.colorbar(im, ax=axes, shrink=0.8, label="M[c, c']  (share of cell c's evidence)")
    fig.savefig(figs / "mixing_matrix.png", dpi=200)
    plt.close(fig)

    # 2. Simulation-based recovery --------------------------------------
    truth_map, _ = map_fit(as_jax(data.counts(train)), "full")
    truth = {k: v[0] for k, v in cell_probabilities({k: v[None] for k, v in truth_map.items()}).items()}
    rng = np.random.default_rng(7)
    rec = {"one_hot": [], "soft": [], "mixing_prediction": []}
    true_s = summaries(truth)
    m_train = mixing_matrix(train[train["band"] == MIDFIELD])  # M for the band being summarized
    for r in range(args.replicates):
        sim = simulate(truth, train, rng)
        for label, frame in (("one_hot", one_hot(sim)), ("soft", sim)):
            fit, _ = map_fit(as_jax(data.counts(frame)), "full", seed=r)
            cells = {k: v[0] for k, v in cell_probabilities({k: v[None] for k, v in fit.items()}).items()}
            rec[label].append(summaries(cells))
    # Analytic prediction of the soft fit: mix the true cell quantities with M (ignores band reweighting).
    pred = {k: np.nan_to_num(m_train @ v.reshape(16)).reshape(4, 4) for k, v in true_s.items()}
    results["recovery"] = {}
    fig, axes = plt.subplots(1, len(true_s), figsize=(4 * len(true_s), 4), constrained_layout=True)
    for ax, key in zip(axes, true_s):
        t = defense_contrast(true_s[key]).ravel()
        entry = {}
        for label, colour in (("one_hot", "#1b9e77"), ("soft", "#d95f02")):
            est = np.stack([defense_contrast(s[key]).ravel() for s in rec[label]])
            ax.scatter(np.repeat(t[None], len(est), 0), est, s=14, alpha=0.7, color=colour,
                       label="true calls (one-hot)" if label == "one_hot" else "soft labels (as fitted)")
            slope = float(np.sum(est.mean(0) * t) / np.sum(t * t))
            entry[f"{label}_slope"] = slope
            entry[f"{label}_rmse"] = float(np.sqrt(np.mean((est - t) ** 2)))
        p = defense_contrast(pred[key]).ravel()
        entry["mixing_prediction_slope"] = float(np.sum(p * t) / np.sum(t * t))
        results["recovery"][key] = entry
        lim = np.abs(t).max() * 1.3
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.set_title(f"{key}\nslope: one-hot {entry['one_hot_slope']:.2f}, soft {entry['soft_slope']:.2f}",
                     fontsize=9)
        ax.set_xlabel("true defense contrast")
    axes[0].set_ylabel("recovered contrast")
    axes[0].legend(fontsize=7)
    fig.savefig(figs / "recovery.png", dpi=200)
    plt.close(fig)

    # 3. Fisher information of the likelihood in the effect parameters ----
    counts = as_jax(data.counts(train))
    loglik, from_map, _shapes = effect_loglik(counts)
    x_map = jnp.asarray(from_map(truth_map))
    fisher = -np.asarray(jax.hessian(loglik)(x_map))
    eig = np.sort(np.linalg.eigvalsh(fisher))[::-1]
    tol = eig[0] * 1e-9
    rank = int((eig > tol).sum())
    n_cells_identifiable = (16 + 28 - 4)  # dim of functions of (o, d) plus (o, f)
    results["fisher"] = {
        "parameters": len(eig), "numerical_rank": rank,
        "expected_rank": n_cells_identifiable * (4 + 16),
        "largest": float(eig[0]), "smallest_identified": float(eig[rank - 1]),
        "sloppiness_decades": float(np.log10(eig[0] / eig[rank - 1])),
    }
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.semilogy(np.arange(1, len(eig) + 1), np.clip(eig, 1e-12, None), ".", ms=3)
    ax.axvline(rank + 0.5, color="red", lw=0.8)
    ax.text(rank, eig[0], f" rank {rank} of {len(eig)}\n (gauge: {len(eig) - rank})", color="red", va="top")
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("Fisher information eigenvalue")
    ax.set_title("Likelihood curvature in ANOVA effects (mechanism + yardage)")
    fig.savefig(figs / "fisher_spectrum.png", dpi=200)
    plt.close(fig)

    # 4. Prior-to-posterior contraction from NUTS -------------------------
    if args.posterior.exists():
        from numpyro.infer import Predictive

        with np.load(args.posterior) as f:
            post = {k: f[k] for k in f.files}
        prior = Predictive(model, num_samples=1000)(jax.random.PRNGKey(1), counts)
        prior = {k: np.asarray(v) for k, v in prior.items() if not k.endswith("_ll")}
        q_post = summaries_draws(cell_probabilities(post))
        q_prior = summaries_draws(cell_probabilities(prior))
        results["contraction"] = {}
        keys = list(q_post)
        fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.6), constrained_layout=True)
        for ax, key in zip(axes, keys):
            c = 1 - q_post[key].std(0) / q_prior[key].std(0)
            results["contraction"][key] = {CELL_NAMES[i]: round(float(v), 4) for i, v in enumerate(c.ravel())}
            im = ax.imshow(c, vmin=0.8, vmax=1, cmap="magma")
            ax.set_xticks(range(4), [SHORT[d] for d in DEFENSE])
            ax.set_yticks(range(4), OFFENSE)
            for (i, j), v in np.ndenumerate(c):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if v < 0.93 else "black")
            ax.set_title(key, fontsize=9)
        fig.colorbar(im, ax=axes, shrink=0.8, label="1 - sd_post / sd_prior")
        fig.savefig(figs / "contraction.png", dpi=200)
        plt.close(fig)

    (args.out / "identifiability.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: v for k, v in results.items() if k != "contraction"}, indent=1))


def summaries_draws(cells: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for i in range(len(cells["mech"])):
        for k, v in summaries({key: val[i] for key, val in cells.items()}).items():
            out.setdefault(k, []).append(v)
    return {k: np.stack(v) for k, v in out.items()}


if __name__ == "__main__":
    main()
