"""Held-out evaluation and uncertainty summaries of the Bayesian scrimmage kernel.

* Log score on the validation season for nested variants (MAP) and the full
  NUTS posterior predictive, with game-clustered bootstrap intervals.
* Calibration of event probabilities on the validation season.
* Posterior credible intervals of interpretable cell quantities at midfield.

uv run --group bayes python scripts/kernel/evaluate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.kernel import data
from football_transition.kernel.conjugate import (
    OOB_CLOCK_BUCKETS,
    ConjugatePosterior,
    fit_oob_pooled,
    oob_clock_bucket,
)
from football_transition.kernel.evaluate import (
    clustered_difference,
    oob_log_score,
    oob_probabilities,
    snap_probabilities,
)
from football_transition.kernel.fitting import map_fit
from football_transition.kernel.model import as_jax, cell_probabilities
from football_transition.kernel.sampler import integer_pmf

SHORT = {"prevent": "Prevent", "aggressive": "Aggressive", "balanced_man": "Man", "balanced_zone": "Zone"}
COLOURS = dict(zip(DEFENSE, ("#7570b3", "#d95f02", "#1b9e77", "#e7298a")))


def event_probabilities(cells: dict[str, np.ndarray], df) -> dict[str, np.ndarray]:
    """Per-snap predictive probabilities of headline events, mixing over the snap's call weights."""
    w = data.cell_weights(df)
    band, y = df["band"].to_numpy(), df["y"].to_numpy()
    mech = np.moveaxis(cells["mech"][:, :, band], 2, 0)  # (n,4,4,5)
    pmf = integer_pmf(np.moveaxis(cells["gain"][:, :, band], 2, 0), data.N_BINS)
    upper = np.flip(np.cumsum(np.flip(pmf, -1), -1), -1)
    at = lambda g: np.take_along_axis(upper, (g - data.GAIN_MIN)[:, None, None, None], -1)[..., 0]
    p_td = mech[..., 0] * at(y)
    p_explosive = mech[..., 0] * at(np.minimum(10, y))
    mix = lambda q: (w * q).sum((1, 2))
    return {"incomplete": mix(mech[..., 1]), "sack": mix(mech[..., 2]), "interception": mix(mech[..., 3]),
            "offense TD": mix(p_td), "gain >= 10 or TD": mix(p_explosive)}


def observed_events(df) -> dict[str, np.ndarray]:
    m = df["mechanism"].astype(str).to_numpy()
    e = df["event"].astype(str).to_numpy()
    g = df["gain_i"].to_numpy()
    return {"incomplete": m == "incomplete", "sack": m == "sack", "interception": m == "interception",
            "offense TD": e == "offense_td", "gain >= 10 or TD": (m == "play") & ((g >= 10) | (e == "offense_td"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset/scrimmage.parquet")
    ap.add_argument("--kernel", type=Path, default=Path("data/kernel"))
    ap.add_argument("--holdout", type=int, nargs="+", default=list(data.SPLITS["validation"]))
    ap.add_argument("--out", type=Path, default=Path("reports/kernel"))
    args = ap.parse_args()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    train = data.load(args.dataset, data.SPLITS["train"])
    hold = data.load(args.dataset, tuple(args.holdout))
    games = hold["game_id"].to_numpy()
    with np.load(args.kernel / "cells.npz") as f:
        post = {k: f[k].astype(np.float64) for k in f.files}

    # Scores --------------------------------------------------------------
    counts = as_jax(data.counts(train))
    logp = {}
    for variant in ("field_only", "offense_only", "full"):
        fit, _ = map_fit(counts, variant)
        logp[f"MAP {variant}"] = np.log(snap_probabilities(cell_probabilities({k: v[None] for k, v in fit.items()}),
                                                           hold))
    logp["NUTS full (posterior predictive)"] = np.log(snap_probabilities(post, hold, max_draws=200))
    scores = {
        "holdout_seasons": args.holdout, "snaps": len(hold), "games": len(np.unique(games)),
        "mean_log_score": {k: float(v.mean()) for k, v in logp.items()},
        "differences": {
            "offense call vs field only": clustered_difference(logp["MAP offense_only"], logp["MAP field_only"], games),
            "+ defense call vs offense only": clustered_difference(logp["MAP full"], logp["MAP offense_only"], games),
            "NUTS vs MAP (full)": clustered_difference(logp["NUTS full (posterior predictive)"], logp["MAP full"],
                                                       games),
        },
    }

    # Out-of-bounds ---------------------------------------------------------
    conj_post = ConjugatePosterior.load(args.kernel / "conjugate.npz")
    oob_old = fit_oob_pooled(train)
    oob_new = conj_post.mean()["oob"]
    play_mask = (hold["mechanism"].astype(str).to_numpy() == "play") & ~hold["event"].astype(str).isin(
        ["offense_td", "safety"]
    ).to_numpy()
    play_df = hold[play_mask].reset_index(drop=True)
    play_games = play_df["game_id"].to_numpy()
    obs_oob = play_df["out_of_bounds"].fillna(0).to_numpy(float)
    p_oob_old = oob_probabilities(oob_old, play_df)
    p_oob_new = oob_probabilities(oob_new, play_df)
    lp_oob_old = oob_log_score(p_oob_old, obs_oob)
    lp_oob_new = oob_log_score(p_oob_new, obs_oob)
    cb = oob_clock_bucket(play_df["quarter"].to_numpy(), play_df["quarter_seconds_remaining"].to_numpy())
    oob_summary: dict = {
        "n_plays": len(play_df),
        "mean_log_score": {"pooled": float(lp_oob_old.mean()), "clock_conditioned": float(lp_oob_new.mean())},
        "difference": clustered_difference(lp_oob_new, lp_oob_old, play_games),
        "by_bucket": {},
    }
    for ci, cname in enumerate(OOB_CLOCK_BUCKETS):
        m = cb == ci
        oob_summary["by_bucket"][cname] = {
            "n_plays": int(m.sum()),
            "mean_log_score": {"pooled": float(lp_oob_old[m].mean()), "clock_conditioned": float(lp_oob_new[m].mean())},
            "difference": clustered_difference(lp_oob_new[m], lp_oob_old[m], play_games[m]),
            "predicted_pooled": float(p_oob_old[m].mean()),
            "predicted_clock": float(p_oob_new[m].mean()),
            "observed": float(obs_oob[m].mean()),
            "brier_pooled": float(np.mean((p_oob_old[m] - obs_oob[m]) ** 2)),
            "brier_clock": float(np.mean((p_oob_new[m] - obs_oob[m]) ** 2)),
        }
    u2 = cb == 0
    edges = np.unique(np.quantile(p_oob_new[u2], np.linspace(0, 1, 5)))
    qidx = np.clip(np.searchsorted(edges, p_oob_new[u2], side="right") - 1, 0, len(edges) - 2)
    oob_summary["under_2m_calibration_quartiles"] = [
        {
            "n": int((qidx == b).sum()),
            "predicted": float(p_oob_new[u2][qidx == b].mean()),
            "observed": float(obs_oob[u2][qidx == b].mean()),
        }
        for b in range(len(edges) - 1)
    ]
    scores["out_of_bounds"] = oob_summary

    # Calibration -----------------------------------------------------------
    mean_cells = {k: v.mean(0) for k, v in post.items()}
    pred, obs = event_probabilities(mean_cells, hold), observed_events(hold)
    fig, axes = plt.subplots(1, len(pred), figsize=(3.3 * len(pred), 3.4), constrained_layout=True)
    scores["calibration"] = {}
    for ax, key in zip(axes, pred):
        p, o = pred[key], obs[key].astype(float)
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        xs = np.array([p[idx == b].mean() for b in range(len(edges) - 1)])
        ys = np.array([o[idx == b].mean() for b in range(len(edges) - 1)])
        ns = np.array([(idx == b).sum() for b in range(len(edges) - 1)])
        se = np.sqrt(np.clip(ys * (1 - ys), 1e-9, None) / ns)
        ax.errorbar(xs, ys, yerr=1.96 * se, fmt="o", ms=4, color="#1b9e77")
        top = max(xs.max(), ys.max()) * 1.1
        ax.plot([0, top], [0, top], "k--", lw=0.8)
        ax.set_title(f"{key}\npred {p.mean():.3f} vs obs {o.mean():.3f}", fontsize=9)
        ax.set_xlabel("predicted")
        scores["calibration"][key] = {"predicted": float(p.mean()), "observed": float(o.mean()),
                                      "brier": float(np.mean((p - o) ** 2))}
    axes[0].set_ylabel(f"observed ({', '.join(map(str, args.holdout))})")
    fig.savefig(figs / "calibration.png", dpi=200)
    plt.close(fig)

    # Posterior intervals of cell quantities at midfield ----------------------
    band = 4
    gain = post["gain"][:, :, :, band]
    quantities = {
        "P(gain >= 10 | play)": gain[..., 11:].sum(-1),
        "P(incomplete)": post["mech"][:, :, :, band, 1],
        "P(sack)": post["mech"][:, :, :, band, 2],
        "P(interception)": post["mech"][:, :, :, band, 3],
    }
    pmf = integer_pmf(gain, data.N_BINS)
    m = post["mech"][:, :, :, band]
    # Expected net yards of a snap at midfield (turnovers counted as 0 here).
    quantities["E[yards] per snap"] = m[..., 0] * (pmf * data.GAIN_GRID).sum(-1) + m[..., 2] * -6.6
    scores["midfield_cells"] = {}
    fig, axes = plt.subplots(1, len(quantities), figsize=(3.3 * len(quantities), 3.8), constrained_layout=True)
    for ax, (key, draws) in zip(axes, quantities.items()):
        lo, mid, hi = np.percentile(draws, [5, 50, 95], axis=0)
        scores["midfield_cells"][key] = {
            f"{o}/{d}": [round(float(lo[i, j]), 4), round(float(mid[i, j]), 4), round(float(hi[i, j]), 4)]
            for i, o in enumerate(OFFENSE) for j, d in enumerate(DEFENSE)}
        for i, o in enumerate(OFFENSE):
            for j, d in enumerate(DEFENSE):
                yv = i * 5 + j
                ax.errorbar(mid[i, j], yv, xerr=[[mid[i, j] - lo[i, j]], [hi[i, j] - mid[i, j]]], fmt="o", ms=3,
                            color=COLOURS[d], label=SHORT[d] if i == 0 else None)
        ax.set_yticks([i * 5 + 1.5 for i in range(4)], OFFENSE)
        ax.invert_yaxis()
        ax.set_title(key, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle("Posterior medians and 90% credible intervals, ball at the offense's own 20-49", fontsize=10)
    fig.savefig(figs / "cell_intervals.png", dpi=200)
    plt.close(fig)

    # Payoff matrix: P(convert 3rd & 5 from the offense's own 35) ------------
    y, need = 65, 5
    upper = np.flip(np.cumsum(np.flip(integer_pmf(post["gain"][:, :, :, int(data.band_of(y))], data.N_BINS), -1), -1), -1)
    convert = post["mech"][:, :, :, int(data.band_of(y)), 0] * upper[..., need - data.GAIN_MIN]
    lo, mid, hi = np.percentile(convert, [5, 50, 95], axis=0)
    scores["third_and_5_conversion"] = {f"{o}/{d}": [round(float(lo[i, j]), 3), round(float(mid[i, j]), 3),
                                                     round(float(hi[i, j]), 3)]
                                        for i, o in enumerate(OFFENSE) for j, d in enumerate(DEFENSE)}
    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    im = ax.imshow(mid, cmap="viridis")
    for (i, j), v in np.ndenumerate(mid):
        ax.text(j, i, f"{v:.2f}\n[{lo[i, j]:.2f}, {hi[i, j]:.2f}]", ha="center", va="center", fontsize=8,
                color="white" if v < mid.mean() else "black")
    ax.set_xticks(range(4), [SHORT[d] for d in DEFENSE])
    ax.set_yticks(range(4), OFFENSE)
    ax.set_xlabel("defense call")
    ax.set_ylabel("offense call")
    ax.set_title("P(convert 3rd & 5 at own 35): median [90% CrI]", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(figs / "payoff_third_and_5.png", dpi=200)
    plt.close(fig)

    (args.out / "evaluation.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps({k: v for k, v in scores.items() if k != "midfield_cells"}, indent=1))


if __name__ == "__main__":
    main()
