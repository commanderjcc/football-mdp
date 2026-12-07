"""Criticise prior and call-allocation conjectures; see reports/prior-sensitivity.

Fit caches are local, independent of the read-only shipped artifacts. Numerical
results exclude wall time (recorded separately) so the JSON is deterministic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import jax
import numpy as np
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, Predictive

from football_transition.core.dataset import DEFENSE, DEFENSE_WEIGHTS, OFFENSE, OFFENSE_WEIGHTS
from football_transition.kernel import conjugate, data
from football_transition.kernel.evaluate import clustered_difference, snap_probabilities
from football_transition.kernel.fitting import map_fit
from football_transition.kernel.model import as_jax, cell_probabilities, model
from football_transition.kernel.sampler import integer_pmf

SEED = 77036
CELLS = [f"{o}/{d}" for o in OFFENSE for d in DEFENSE]
PRIOR_CONFIGS = {
    "shipped": (1.0, 2.5),
    "sigma025": (0.25, 2.5),
    "sigma05": (0.5, 2.5),
    "sigma25": (2.5, 2.5),
    "base10": (1.0, 10.0),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def allocate(df, mode, seed=SEED):
    """Keep anchors fixed; draw independent offense/defense calls only where soft."""
    out = df.copy()
    if mode == "charted":
        return out[out.defense_label_source.eq("bdb_chart_or_tracking") | out.p_prevent.eq(1)].copy()
    if mode == "soft":
        return out
    rng = np.random.default_rng(seed)
    for cols in (OFFENSE_WEIGHTS, DEFENSE_WEIGHTS):
        w = out[list(cols)].to_numpy(float)
        if mode == "hard":
            idx = w.argmax(1)
        elif mode == "draw":
            idx = (rng.random(len(w))[:, None] > w.cumsum(1)).sum(1).clip(0, 3)
        else:
            raise ValueError(mode)
        out[list(cols)] = np.eye(4)[idx]
    return out


def configurations(k):
    return (
        [(name, "soft", SEED, *v) for name, v in PRIOR_CONFIGS.items()]
        + [("hard", "hard", SEED, 1.0, 2.5), ("charted", "charted", SEED, 1.0, 2.5)]
        + [(f"mi{i}", "draw", SEED + 100 + i, 1.0, 2.5) for i in range(k)]
    )


def expected_provenance(args, name):
    _, mode, seed, scale, base = next(c for c in configurations(args.imputations) if c[0] == name)
    return {
        "dataset_sha256": digest(args.dataset),
        "mode": mode,
        "allocation_seed": seed,
        "sigma": scale,
        "base_scale": base,
        "warmup": args.warmup,
        "samples_per_chain": args.samples,
        "chains": 2,
        "fit_seed": SEED,
        "model_sha256": digest("src/football_transition/kernel/model.py"),
        "fitting_sha256": digest("src/football_transition/kernel/fitting.py"),
    }


def fit_all(args, train):
    args.cache.mkdir(parents=True, exist_ok=True)
    for name, mode, seed, scale, base in configurations(args.imputations):
        if args.fit_names and name not in args.fit_names:
            continue
        cache = args.cache / f"{name}.npz"
        meta_path = args.cache / f"{name}.json"
        provenance = expected_provenance(args, name)
        if cache.exists() and meta_path.exists():
            if json.loads(meta_path.read_text())["provenance"] != provenance:
                raise ValueError(f"Stale cache {name}; choose a new --cache directory")
            print(f"{name}: cached", flush=True)
            continue
        df = allocate(train, mode, seed)
        counts = as_jax(data.counts(df))
        start = time.monotonic()
        point, info = map_fit(counts, seed=SEED, block_scale=scale, base_scale=base)
        map_seconds = time.monotonic() - start
        print(f"{name}: MAP {info['nit']} iterations, success {info['success']}; NUTS starts", flush=True)
        # Identical sampler settings and RNG across conjectures; separate label RNG.
        sampler = MCMC(
            NUTS(model, target_accept_prob=0.9),
            num_warmup=args.warmup,
            num_samples=args.samples,
            num_chains=2,
            chain_method="parallel",
            progress_bar=False,
        )
        sampler.run(
            jax.random.PRNGKey(SEED),
            counts,
            block_scale=scale,
            base_scale=base,
            extra_fields=("diverging", "num_steps"),
        )
        samples = {
            k: np.asarray(v)
            for k, v in sampler.get_samples().items()
            if k.endswith("_base") or "_sd_" in k or "_z_" in k
        }
        stats = summary(sampler.get_samples(group_by_chain=True), group_by_chain=True)
        rhats = np.concatenate([v["r_hat"].ravel() for v in stats.values()])
        ess = np.concatenate([v["n_eff"].ravel() for v in stats.values()])
        cells = cell_probabilities(samples)
        functional = summary(
            {k: v.reshape(2, args.samples, *v.shape[1:]) for k, v in cells.items()}, group_by_chain=True
        )
        diag = {
            "divergences": int(sampler.get_extra_fields()["diverging"].sum()),
            "raw_max_rhat": float(np.nanmax(rhats)),
            "raw_min_ess": float(np.nanmin(ess)),
            "cell_max_rhat": {k: float(np.nanmax(v["r_hat"])) for k, v in functional.items()},
            "mean_steps": float(sampler.get_extra_fields()["num_steps"].mean()),
            "map_success": info["success"],
            "map_iterations": info["nit"],
        }
        np.savez_compressed(cache, **samples, **{f"MAP__{k}": v for k, v in point.items() if k in samples})
        write_json(
            meta_path,
            {
                "provenance": provenance,
                "diagnostics": diag,
                "snaps": len(df),
                "seconds": {"map": map_seconds, "total": time.monotonic() - start},
            },
        )
        print(f"{name}: {json.dumps(diag)}", flush=True)
        del sampler, samples, cells, info
        jax.clear_caches()


def load_fit(args, name):
    meta = json.loads((args.cache / f"{name}.json").read_text())
    if meta["provenance"] != expected_provenance(args, name):
        raise ValueError(f"Stale cache {name}; choose a new --cache directory")
    with np.load(args.cache / f"{name}.npz") as f:
        samples = {k: f[k] for k in f.files if not k.startswith("MAP__")}
        point = {k[5:]: f[k][None] for k in f.files if k.startswith("MAP__")}
    return samples, point, meta


def quantities(cells, yardline=50):
    """Physical midfield band (21–50); endpoint-capped yards, turnovers = 0.

    The shipped evaluation calls band 51–80 'midfield'. We use exactly y=50
    here and separately y=65 for its third-and-five matrix.
    """
    b = int(data.band_of(yardline))
    m, g = cells["mech"][..., b, :], cells["gain"][..., b, :]
    pg = integer_pmf(g, data.N_BINS)
    sg = integer_pmf(cells["sack"][..., b, :], data.SACK_BINS)
    grid = np.clip(data.GAIN_GRID, yardline - 100, yardline)
    return {
        "incomplete": m[..., 1],
        "sack": m[..., 2],
        "interception": m[..., 3],
        "gain_ge10_given_play": g[..., 11:].sum(-1),
        "expected_yards": m[..., 0] * (pg * grid).sum(-1) + m[..., 2] * (sg * grid).sum(-1),
        "conversion": m[..., 0] * pg[..., data.GAIN_GRID >= 5].sum(-1),
    }


def interval(x):
    return np.quantile(x, [0.05, 0.5, 0.95], axis=0)


def cell_summary(cells, yardline=50):
    q = quantities(cells, yardline)
    out = {
        key: {cell: v.tolist() for cell, v in zip(CELLS, interval(x).reshape(3, -1).T)}
        for key, x in q.items()
        if key != "conversion"
    }
    out["third_and_5"] = {
        cell: v.tolist()
        for cell, v in zip(CELLS, interval(quantities(cells, 65)["conversion"]).reshape(3, -1).T)
    }
    out["defense_contrasts_vs_zone"] = {
        key: {CELLS[4 * i + j]: v[:, i, j].tolist() for i in range(4) for j in range(3)}
        for key, x in q.items()
        if key != "conversion"
        for v in [interval(x - x[..., 3:4])]
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("data/dataset/scrimmage.parquet"))
    ap.add_argument("--kernel", type=Path, default=Path("data/kernel"))
    ap.add_argument("--cache", type=Path, default=Path("experiments/prior-sensitivity"))
    ap.add_argument("--out", type=Path, default=Path("reports/prior-sensitivity"))
    ap.add_argument("--fit-names", nargs="+", help="Fit only these configurations (fit stage only)")
    ap.add_argument("--stage", choices=["all", "fit", "report"], default="all")
    ap.add_argument("--imputations", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    args = ap.parse_args()
    if args.imputations < 8 or args.samples < 500 or args.warmup < 500:
        ap.error("At least eight imputations and 500 warmup/draws per chain are required")
    if args.fit_names and args.stage != "fit":
        ap.error("--fit-names requires --stage fit")
    train = data.load(str(args.dataset), data.SPLITS["train"])
    if args.stage in ("all", "fit"):
        fit_all(args, train)
    if args.stage in ("all", "report"):
        report(args, train)


def predictive_check(train):
    counts = as_jax(data.counts(train))
    prior = Predictive(model, num_samples=4000)(jax.random.PRNGKey(SEED + 1), counts)
    cells = cell_probabilities({k: np.asarray(v) for k, v in prior.items() if not k.endswith("_ll")})
    qs = quantities(cells)
    qs["third_and_5"] = quantities(cells, 65)["conversion"]
    selected = train[train.y.between(45, 55)]
    w = data.cell_weights(selected)
    m = selected.mechanism.astype(str).to_numpy()
    g = selected.gain_i.to_numpy()
    observed = {}
    for key in ("incomplete", "sack", "gain_ge10_given_play", "expected_yards"):
        numerator = {
            "incomplete": (m == "incomplete").astype(float),
            "sack": (m == "sack").astype(float),
            "gain_ge10_given_play": ((m == "play") & (g >= 10)).astype(float),
            "expected_yards": np.where(np.isin(m, ["play", "sack"]), g, 0),
        }[key]
        den = (m == "play") if key == "gain_ge10_given_play" else np.ones(len(m), bool)
        per_cell = []
        masses = []
        for season in (2022, 2023):
            mask = selected.season.eq(season).to_numpy()
            mass = (w * (den & mask)[:, None, None]).sum(0)
            val = (w * (numerator * mask)[:, None, None]).sum(0) / np.maximum(mass, 1e-12)
            per_cell.extend(val[mass >= 20].tolist())
            masses.extend(mass[mass >= 20].tolist())
        observed[key] = {
            "min": min(per_cell),
            "max": max(per_cell),
            "cells_seasons": len(per_cell),
            "min_weighted_support": min(masses),
        }
    out = {
        "location": "y=50; observed snaps y=45..55, cell-season weighted denominator >=20",
        "observed": observed,
        "prior": {},
        "interception_gt90_fraction_draw_cells": float((qs["interception"] > 0.9).mean()),
        "interception_gt90_fraction_any_cell": float((qs["interception"] > 0.9).any((1, 2)).mean()),
    }
    for key in observed:
        x = qs[key]
        out["prior"][key] = {
            "q01_q05_q50_q95_q99": np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99]).tolist(),
            "fraction_inside_observed_range": float(
                ((x >= observed[key]["min"]) & (x <= observed[key]["max"])).mean()
            ),
            "cells": {cell: v.tolist() for cell, v in zip(CELLS, interval(x).reshape(3, -1).T)},
        }
    return out, qs


def component_losses(post, df):
    """Proper conditional component scores. Time integrates the NIG predictive.

    Turnover target = defensive TD or recorded endpoint's five-yard bin;
    integrate legal integer return spots and the sampler's touchback mapping.
    """
    from scipy.special import stdtr

    from football_transition.core.live_time import MAX_LIVE_SECONDS
    from football_transition.kernel.sampler import MIN_LIVE_SECONDS

    w = conjugate.offense_weights(df)
    m, e = df.mechanism.astype(str).to_numpy(), df.event.astype(str).to_numpy()
    gain, y = df.gain_i.to_numpy(), df.y.to_numpy()
    gb = data.gain_bin(gain)
    keep_oob = (m == "play") & ~np.isin(e, ["offense_td", "safety"]) & df.out_of_bounds.notna().to_numpy()
    rates = post.oob_a / (post.oob_a + post.oob_b)
    p = (w * rates[:, gb].T).sum(1)
    obs = df.out_of_bounds.fillna(False).to_numpy(bool)
    oob_loss = -np.log(np.clip(np.where(obs, p, 1 - p), 1e-15, 1))[keep_oob]

    turn = np.isin(m, ["interception", "fumble_lost"])
    ix = np.flatnonzero(turn)
    mi = (m[ix] == "fumble_lost").astype(int)
    zone = data.turnover_zone(y[ix])
    a = post.turnover_alpha[mi, zone]
    law = a / a.sum(-1, keepdims=True)
    td = post.turnover_td_a[mi, zone] / (post.turnover_td_a + post.turnover_td_b)[mi, zone]
    lo = np.maximum(data.TURNOVER_EDGES[:-1], y[ix, None] - 99)
    legal = lo < data.TURNOVER_EDGES[1:]
    law = law * legal[:, None, :]
    law /= law.sum(-1, keepdims=True)
    grid = np.arange(-100, 100)
    bi = conjugate.turnover_bin(grid)
    nlegal = data.TURNOVER_EDGES[1:] - lo
    integer_law = law[..., bi] / np.maximum(nlegal[:, None, bi], 1)
    integer_law *= (grid[None, :] > y[ix, None] - 100)[:, None, :]
    endpoint = np.where(grid[None, :] >= y[ix, None], y[ix, None] - 20, grid[None, :])
    matches = conjugate.turnover_bin(endpoint) == conjugate.turnover_bin(gain[ix])[:, None]
    ret = (integer_law * matches[:, None, :]).sum(-1)
    prob = np.where((e[ix] == "defense_td")[:, None], td, (1 - td) * ret)
    turn_loss = -np.log(np.clip((w[ix] * prob).sum(-1), 1e-15, 1))

    ok = df.live_label_status.eq("ok").to_numpy() & np.isfinite(df.live_seconds.to_numpy(float))
    ti = np.flatnonzero(ok)
    t = df.live_seconds.to_numpy(float)[ti]
    groups = conjugate.time_group(df)[ti]
    mu = post.time_mu[:, groups].T
    scale = np.sqrt((post.time_beta * (1 + 1 / post.time_kappa) / post.time_alpha)[:, groups].T)
    nu = (2 * post.time_alpha)[:, groups].T
    wt = w[ti]
    # Integrate the clipped predictive CDF. Same physical caps as the kernel;
    # CRPS = integral F^2 below observation + (1-F)^2 above it (seconds).
    grid_t = np.linspace(MIN_LIVE_SECONDS, MAX_LIVE_SECONDS, 591)
    loggrid = np.log(grid_t)
    crps = np.zeros(len(t))
    covers = {50: np.zeros(len(t)), 90: np.zeros(len(t))}
    for start in range(0, len(t), 512):
        sl = slice(start, start + 512)
        cdf = (
            wt[sl, :, None]
            * stdtr(nu[sl, :, None], (loggrid[None, None, :] - mu[sl, :, None]) / scale[sl, :, None])
        ).sum(1)
        # Integrate F^2 + 1[x>=t]*(1-2F); integrate the step exactly
        # using its antiderivative rather than placing it on a grid cell.
        base = np.trapezoid(cdf**2, grid_t, axis=1)
        anti = np.concatenate(
            [np.zeros((len(cdf), 1)), np.cumsum((1 - cdf[:, 1:] - cdf[:, :-1]) * np.diff(grid_t), axis=1)], 1
        )
        tt = t[sl]
        at_t = np.array([np.interp(v, grid_t, row) for v, row in zip(tt, anti)])
        crps[sl] = base + anti[:, -1] - at_t + np.maximum(MIN_LIVE_SECONDS - tt, 0)
        crps[sl] += np.maximum(tt - MAX_LIVE_SECONDS, 0)
        # CDF at observed duration is enough to check central equal-tail
        # intervals, except that clipped atoms must include their boundary.
        ft = (wt[sl] * stdtr(nu[sl], (np.log(tt[:, None]) - mu[sl]) / scale[sl])).sum(1)
        for level, coverage in covers.items():
            tail = (1 - level / 100) / 2
            coverage[sl] = (
                (np.where(tt == MAX_LIVE_SECONDS, 1.0, ft) >= tail)
                & (np.where(tt == MIN_LIVE_SECONDS, 0.0, ft) <= 1 - tail)
                & (tt >= MIN_LIVE_SECONDS)
                & (tt <= MAX_LIVE_SECONDS)
            )
    games = df.game_id.to_numpy()
    return {
        "oob_log_loss": (oob_loss, games[keep_oob]),
        "turnover_log_loss": (turn_loss, games[ix]),
        "live_crps_seconds": (crps, games[ti]),
        "live_coverage50": (covers[50], games[ti]),
        "live_coverage90": (covers[90], games[ti]),
    }


def conjugate_sensitivity(train, holds):
    raw = {}
    for mult in (0.25, 1.0, 4.0):
        print(f"Conjugate multiplier {mult}", flush=True)
        post = conjugate.fit(train, pseudo_multiplier=mult)
        raw[mult] = {year: component_losses(post, hold) for year, hold in holds.items()}
    out = {}
    for mult, years in raw.items():
        out[str(mult)] = {}
        for year, metrics in years.items():
            out[str(mult)][str(year)] = {}
            for metric, (values, games) in metrics.items():
                ref, ref_games = raw[1.0][year][metric]
                assert np.array_equal(games, ref_games)
                out[str(mult)][str(year)][metric] = {
                    "mean": float(values.mean()),
                    "snaps": len(values),
                    "games": len(np.unique(games)),
                    "ci95": clustered_difference(values, np.zeros_like(values), games),
                    "delta_vs_shipped_ci95": clustered_difference(values, ref, games),
                }
    return out


def contraction_crosscheck(train, shipped):
    """Repeat the existing audit at its original band/seed/draw count."""
    raw = Predictive(model, num_samples=1000)(jax.random.PRNGKey(1), as_jax(data.counts(train)))
    prior = cell_probabilities({k: np.asarray(v) for k, v in raw.items() if not k.endswith("_ll")})
    expected = json.loads(Path("reports/kernel/identifiability.json").read_text())["contraction"]

    def q(c):
        return {
            "P(incomplete)": c["mech"][..., 4, 1],
            "P(sack)": c["mech"][..., 4, 2],
            "P(interception)": c["mech"][..., 4, 3],
            "P(gain >= 10 | play)": c["gain"][..., 4, 11:].sum(-1),
            "P(gain <= 0 | play)": c["gain"][..., 4, :5].sum(-1),
        }

    a, b = q(prior), q({k: v.astype(float) for k, v in shipped.items()})
    recomputed = {key: dict(zip(CELLS, (1 - b[key].std(0) / a[key].std(0)).ravel().tolist())) for key in a}
    differences = [
        abs(v - expected[key][cell]) for key, values in recomputed.items() for cell, v in values.items()
    ]
    return {
        "recomputed": recomputed,
        "recorded": expected,
        "max_absolute_difference": max(differences),
        "rounding_tolerance": 0.0001,
        "passes": max(differences) < 0.0001,
        "method": "Original band 51–80, prior seed1/1000 draws, archived 4000 posterior cells; "
        "archive cells have float32 precision, reference contraction rounded to 4 decimals",
    }


def report(args, train):
    report_start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "config": {
            "seed": SEED,
            "bootstrap_seed": 0,
            "artifact_predictive_seed": 0,
            "prior_predictive_seed": SEED + 1,
            "contraction_prior_seed": 1,
            "train_seasons": [2022, 2023],
            "validation": 2024,
            "test_information_only": 2025,
            "imputations": args.imputations,
            "warmup": args.warmup,
            "samples_per_chain": args.samples,
            "chains": 2,
            "midfield_yardline_100": 50,
            "third_and_5_yardline_100": 65,
            "interval_quantiles": [0.05, 0.5, 0.95],
            "bootstrap_reps": 2000,
            "sigma_grid": [0.25, 0.5, 1.0, 2.5],
            "base_scale_alternative": 10.0,
            "prior_draws": 4000,
            "aggregate_stability_margin_nats": 0.001,
            "figure_width_inches": 7.1,
            "figure_dpi": 240,
            "min_font_points": 17,
            "mi_max_allowed_mc_precision_claim": f"exploratory K={args.imputations}",
        },
        "inputs": {
            "dataset": digest(args.dataset),
            "shipped_cells": digest(args.kernel / "cells.npz"),
            "shipped_conjugate": digest(args.kernel / "conjugate.npz"),
            "identifiability": digest("reports/kernel/identifiability.json"),
            "prevent_support": digest("reports/prevent-difficulty/results.json"),
        },
        "fits": {},
        "training_support": {
            "weighted_by_band": data.counts(train).mechanism.sum(-1).tolist(),
            "charted_only_snaps": len(allocate(train, "charted")),
            "prevent_weights_binary": bool(np.isin(train.p_prevent, [0.0, 1.0]).all()),
            "prevent_positive_snaps": int(train.p_prevent.gt(0).sum()),
            "fractional_defense_snaps": int(
                ((train[list(DEFENSE_WEIGHTS)] > 0) & (train[list(DEFENSE_WEIGHTS)] < 1)).any(axis=1).sum()
            ),
        },
    }
    holds = {year: data.load(str(args.dataset), (year,)) for year in (2024, 2025)}
    results["prior_predictive"], prior_quantities = predictive_check(train)
    scores, summaries, draws, scale_draws, runtimes = {}, {}, {}, {}, {}
    reference_draws, reference_summaries = {}, {}
    for name, mode, seed, sigma, base in configurations(args.imputations):
        print(f"Summarise {name}", flush=True)
        samples, point, meta = load_fit(args, name)
        cells = cell_probabilities(samples)
        point_cells = cell_probabilities(point)
        scores[name] = {
            year: np.log(np.maximum(snap_probabilities(point_cells, df), 1e-300))
            for year, df in holds.items()
        }
        summaries[name] = cell_summary(cells)
        reference_summaries[name] = cell_summary(cells, 65)
        reference_draws[name] = quantities(cells, 65)
        reference_draws[name]["third_and_5"] = reference_draws[name]["conversion"]
        draws[name] = quantities(cells)
        draws[name]["third_and_5"] = quantities(cells, 65)["conversion"]
        scale_draws[name] = {k: v for k, v in samples.items() if "_sd_" in k}
        results["fits"][name] = {
            "sigma": sigma,
            "base_scale": base,
            "mode": mode,
            "provenance": meta["provenance"],
            "snaps": meta["snaps"],
            "diagnostics": meta["diagnostics"],
            "summaries": summaries[name],
            "scales": {k: interval(v).T.tolist() for k, v in scale_draws[name].items()},
        }
        reported = quantities(cells)
        reported.update({f"poster_reference_{k}": v for k, v in reference_draws[name].items()})
        reported["third_and_5"] = quantities(cells, 65)["conversion"]
        reported.update(
            {f"contrast_vs_zone_{key}": v[..., :3] - v[..., 3:4] for key, v in list(reported.items())}
        )
        reported["deep_minus_short_explosive"] = (
            reported["gain_ge10_given_play"][:, 3] - reported["gain_ge10_given_play"][:, 2]
        )
        reported["run_prevent_minus_others_conversion"] = (
            reported["third_and_5"][:, 0, :1] - reported["third_and_5"][:, 0, 1:]
        )
        diagnostics = summary(
            {k: v.reshape(2, args.samples, *v.shape[1:]) for k, v in reported.items()}, group_by_chain=True
        )
        results["fits"][name]["diagnostics"]["reported_functionals"] = {
            k: {"max_rhat": float(np.nanmax(v["r_hat"])), "min_ess": float(np.nanmin(v["n_eff"]))}
            for k, v in diagnostics.items()
        }
        scale_stats = summary(
            {k: v.reshape(2, args.samples, *v.shape[1:]) for k, v in scale_draws[name].items()},
            group_by_chain=True,
        )
        results["fits"][name]["diagnostics"]["block_scales"] = {
            k: {"rhat": v["r_hat"].tolist(), "ess": v["n_eff"].tolist()} for k, v in scale_stats.items()
        }
        results["fits"][name]["scale_prior_dominance"] = {
            k: {
                "posterior_sd_over_prior_sd": (v.std(0) / (sigma * np.sqrt(1 - 2 / np.pi))).tolist(),
                "weak_update_categories": np.flatnonzero(
                    (v.std(0) / (sigma * np.sqrt(1 - 2 / np.pi)) > 0.8)
                    & (np.abs(v.mean(0) - sigma * np.sqrt(2 / np.pi)) < sigma * np.sqrt(1 - 2 / np.pi))
                    & (scale_stats[k]["r_hat"] <= 1.05)
                    & (scale_stats[k]["n_eff"] >= 100)
                ).tolist(),
                "sampling_unresolved_categories": np.flatnonzero(
                    (scale_stats[k]["r_hat"] > 1.05) | (scale_stats[k]["n_eff"] < 100)
                ).tolist(),
            }
            for k, v in scale_draws[name].items()
        }
        runtimes[name] = meta["seconds"]
    for name, year_scores in scores.items():
        results["fits"][name]["heldout_map"] = {
            str(year): {
                "mean_log_score": float(logp.mean()),
                "snaps": len(logp),
                "delta_vs_shipped_ci95": clustered_difference(
                    logp, scores["shipped"][year], holds[year].game_id.to_numpy()
                ),
            }
            for year, logp in year_scores.items()
        }
    shipped = dict(np.load(args.kernel / "cells.npz"))
    # Subsample for runtime; use the project's existing posterior scorer.
    artifact_score = np.log(snap_probabilities(shipped, holds[2024], max_draws=40))
    ref_score = float(scores["shipped"][2024].mean())
    results["shipped_reproduction"] = {
        "artifact_2024_log_score_40_draws": float(artifact_score.mean()),
        "refit_map_2024_log_score": ref_score,
        "published": -2.317,
        "tolerance_nats": 0.005,
        "passes": bool(abs(ref_score - (-2.317)) < 0.005),
    }
    if not results["shipped_reproduction"]["passes"]:
        raise ValueError("Shipped-prior MAP does not reproduce published score within 0.005 nats")
    mi_names = [f"mi{i}" for i in range(args.imputations)]
    pooled = {key: np.concatenate([draws[name][key] for name in mi_names]) for key in draws["shipped"]}
    results["multiple_imputation"] = pooled_summary(pooled, draws["shipped"], draws, mi_names)
    pooled_reference = {
        key: np.concatenate([reference_draws[n][key] for n in mi_names]) for key in reference_draws["shipped"]
    }
    results["poster_reference_band"] = {
        "yardline_100": 65,
        "band_index": 4,
        "fits": reference_summaries,
        "multiple_imputation": pooled_summary(
            pooled_reference, reference_draws["shipped"], reference_draws, mi_names
        ),
    }
    results["conjugate"] = conjugate_sensitivity(train, holds)
    results["classification"] = classify(results, draws, pooled, prior_quantities)
    results["classification"]["contraction_reproduction"] = contraction_crosscheck(train, shipped)
    results["poster_claims"] = poster_claims(draws, pooled)
    write_json(args.out / "results.json", results)
    figures(args.out, results, draws, pooled, scale_draws, prior_quantities)
    write_readme(args.out, results)
    report_seconds = time.monotonic() - report_start
    write_json(
        args.out / "runtime.json",
        {
            "fits_seconds": runtimes,
            "total_fit_seconds": sum(v["total"] for v in runtimes.values()),
            "report_seconds": report_seconds,
            "total_compute_seconds": sum(v["total"] for v in runtimes.values()) + report_seconds,
            "note": "Sum of completed fit and report wall times; interrupted attempts excluded, overlapping fits counted separately.",
        },
    )


def pooled_summary(pooled, soft, draws, names):
    out = {
        "method": "Equal-weight mixture of all NUTS draws from K independent completed call tables",
        "cells": {},
        "defense_contrasts_vs_zone": {},
        "width_ratios": {},
        "between_within_variance": {},
    }
    for key, x in pooled.items():
        if key == "conversion":
            continue
        out["cells"][key] = {cell: v.tolist() for cell, v in zip(CELLS, interval(x).reshape(3, -1).T)}
        ratio = np.diff(interval(x)[[0, 2]], axis=0)[0] / np.diff(interval(soft[key])[[0, 2]], axis=0)[0]
        out["width_ratios"][key] = {cell: float(v) for cell, v in zip(CELLS, ratio.ravel())}
        contrast = x - x[..., 3:4]
        out["defense_contrasts_vs_zone"][key] = {
            CELLS[4 * i + j]: interval(contrast)[:, i, j].tolist() for i in range(4) for j in range(3)
        }
        means = np.stack([draws[name][key].mean(0) for name in names])
        between = means.var(0, ddof=1)
        within = np.mean([draws[name][key].var(0, ddof=1) for name in names], axis=0)
        out["between_within_variance"][key] = {"between": between.tolist(), "within": within.tolist()}
    # Leave-one-imputation-out width stability measures finite-K sensitivity.
    x = pooled["third_and_5"]
    full_width = interval(x)[2] - interval(x)[0]
    ratios = []
    for omitted in names:
        loo = np.concatenate([draws[name]["third_and_5"] for name in names if name != omitted])
        ratios.append((interval(loo)[2] - interval(loo)[0]) / full_width)
    out["leave_one_imputation_out_width_ratio_range"] = [float(np.min(ratios)), float(np.max(ratios))]
    out["conversion_width_ratio_median"] = float(np.median(list(out["width_ratios"]["third_and_5"].values())))
    return out


def classify(results, draws, pooled, prior):
    cross = json.loads(Path("reports/kernel/identifiability.json").read_text())
    support = np.asarray(results["training_support"]["weighted_by_band"])
    recorded_support = np.asarray(
        json.loads(Path("reports/prevent-difficulty/results.json").read_text())["train_support"]["cells"]
    )
    support_difference = float(np.max(np.abs(support - recorded_support)))
    entries = []
    # Operational classification, predeclared thresholds, and overlapping flags.
    for key in ("incomplete", "sack", "gain_ge10_given_play", "expected_yards", "third_and_5"):
        x = draws["shipped"][key]
        sd = x.std(0)
        med = np.median(x, axis=0)
        contraction = 1 - sd / prior[key].std(0)
        pshift = np.max(
            [np.abs(np.median(draws[n][key], axis=0) - med) for n in PRIOR_CONFIGS if n != "shipped"], axis=0
        )
        lshift = np.max(
            [np.abs(np.median(v, axis=0) - med) for v in (draws["hard"][key], pooled[key])], axis=0
        )
        subset_shift = np.abs(np.median(draws["charted"][key], axis=0) - med)
        ratio = np.array([results["multiple_imputation"]["width_ratios"][key][c] for c in CELLS]).reshape(4, 4)
        for i, cell in enumerate(CELLS):
            o, d = divmod(i, 4)
            flags = []
            if pshift[o, d] > sd[o, d]:
                flags.append("prior-sensitive")
            if lshift[o, d] > sd[o, d] or ratio[o, d] > 1.25:
                flags.append("label-sensitive")
            if subset_shift[o, d] > sd[o, d]:
                flags.append("charted-subset-sensitive")
            b = int(data.band_of(65 if key == "third_and_5" else 50))
            if results["training_support"]["weighted_by_band"][o][d][b] == 0:
                flags.append("prior/extrapolation-dominated")
            if contraction[o, d] >= 0.9 and not flags:
                flags.append("data-dominated")
            if not flags:
                flags.append("mixed / no dominance established")
            entries.append(
                {
                    "quantity": key,
                    "cell": cell,
                    "flags": flags,
                    "contraction": None if contraction is None else float(contraction[o, d]),
                    "max_prior_shift_sd": float(pshift[o, d] / sd[o, d]),
                    "max_label_shift_sd": float(lshift[o, d] / sd[o, d]),
                    "charted_subset_shift_sd": float(subset_shift[o, d] / sd[o, d]),
                    "mi_width_ratio": float(ratio[o, d]),
                }
            )
    by_quantity = {}
    for key in dict.fromkeys(e["quantity"] for e in entries):
        rows = [e for e in entries if e["quantity"] == key]
        by_quantity[key] = {
            flag: [e["cell"] for e in rows if flag in e["flags"]]
            for flag in (
                "data-dominated",
                "prior-sensitive",
                "label-sensitive",
                "charted-subset-sensitive",
                "prior/extrapolation-dominated",
            )
        }
    return {
        "thresholds": {"strong_contraction": 0.9, "median_shift_posterior_sd": 1.0, "mi_width_ratio": 1.25},
        "cells": entries,
        "by_quantity": by_quantity,
        "zero_support_prevent_cell_count": int(np.count_nonzero(support[:, 0, :] == 0)),
        "zero_support_prevent_cells": [
            {"offense": OFFENSE[o], "band_index": int(b), "weighted_snaps": 0.0}
            for o, b in np.argwhere(support[:, 0, :] == 0)
        ],
        "prevent_support_crosscheck": {
            "recorded": recorded_support.tolist(),
            "max_absolute_difference": support_difference,
            "tolerance": 1e-8,
            "passes": support_difference < 1e-8,
        },
        "identifiability_crosscheck": cross.get("contraction", {}),
        "fisher_crosscheck": cross.get("fisher", {}),
        "structural_prior_dominated": "21 censored goal-line directions from existing Fisher analysis; "
        "ANOVA block decomposition has gauge freedoms; zero-support "
        "Prevent cells require extrapolation, even if cell CrIs contract.",
    }


def figures(out, results, draws, pooled, scales, prior):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde, halfnorm

    plt.rcParams.update(
        {
            "font.size": 17,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 240,
        }
    )
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=240, bbox_inches="tight")
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)

    # One column, one clear quantity per panel.
    keys = ["incomplete", "sack", "gain_ge10_given_play", "expected_yards"]
    labels = ["P(incomplete)", "P(sack)", "P(gain ≥10 | play)", "Expected yards / snap"]
    fig, axes = plt.subplots(4, 1, figsize=(7.1, 11.5), layout="constrained")
    for ax, key, label in zip(axes, keys, labels):
        values = prior[key].ravel()
        ax.hist(values, bins=65, density=True, color=colors[0], alpha=0.8)
        obs = results["prior_predictive"]["observed"][key]
        ax.axvspan(obs["min"], obs["max"], alpha=0.35, color=colors[1], label="2022–23 cell range")
        ax.set_xlabel(label + (" (yards)" if key == "expected_yards" else " (probability)"))
        ax.set_ylabel("Density" + (" (1/yard)" if key == "expected_yards" else ""))
    axes[0].legend(fontsize=17)
    save(fig, "prior_predictive")

    names = list(PRIOR_CONFIGS)
    fig, ax = plt.subplots(figsize=(7.1, 5.6), layout="constrained")
    for yi, year in enumerate(("2024", "2025")):
        xx, lo, hi = [], [], []
        for name in names:
            d = results["fits"][name]["heldout_map"][year]["delta_vs_shipped_ci95"]
            xx.append(d["mean"])
            lo.append(d["mean"] - d["lo"])
            hi.append(d["hi"] - d["mean"])
        ax.errorbar(
            xx,
            np.arange(len(names)) + (yi - 0.5) * 0.22,
            xerr=[lo, hi],
            fmt="o",
            color=colors[yi],
            label=year + (" (information)" if year == "2025" else " validation"),
        )
    ax.axvline(0, color="black", lw=1)
    ax.set_ylabel("Prior")
    ax.set_yticks(range(len(names)), ["Shipped", "σ = 0.25", "σ = 0.5", "σ = 2.5", "Base sd = 10"])
    ax.set_xlabel("MAP log-score change (nats / snap)\n95% game-bootstrap interval")
    handles, labs = ax.get_legend_handles_labels()
    fig.legend(handles, labs, loc="outside lower center", fontsize=17)
    save(fig, "prior_scores")

    metrics = [
        ("oob_log_loss", "Out of bounds", "Loss change\n(nats / play)", 1),
        ("turnover_log_loss", "Turnovers", "Loss change\n(nats / turnover)", 1),
        ("live_crps_seconds", "Live duration", "CRPS change\n(seconds)", 1),
        ("live_coverage50", "50% predictive coverage", "Change (pp)", 100),
        ("live_coverage90", "90% predictive coverage", "Change (pp)", 100),
    ]
    fig, axes = plt.subplots(5, 1, figsize=(7.1, 13.5), sharex=True, layout="constrained")
    for ax, (metric, title, label, factor) in zip(axes, metrics):
        for yi, year in enumerate(("2024", "2025")):
            vals = [
                results["conjugate"][m][year][metric]["delta_vs_shipped_ci95"] for m in ("0.25", "1.0", "4.0")
            ]
            mid = np.array([v["mean"] for v in vals]) * factor
            lo = mid - np.array([v["lo"] for v in vals]) * factor
            hi = np.array([v["hi"] for v in vals]) * factor - mid
            ax.errorbar(
                np.arange(3) + (yi - 0.5) * 0.08,
                mid,
                yerr=[lo, hi],
                fmt="o-",
                color=colors[yi],
                label=year + (" (information)" if year == "2025" else " validation"),
            )
        ax.axhline(0, color="black", lw=1)
        ax.set_ylabel(label)
        ax.set_title(title)
    axes[0].legend(fontsize=17)
    axes[-1].set_xticks(range(3), ["0.25", "1 (shipped)", "4"])
    axes[-1].set_xlabel("Pseudo-count multiplier (×)\n95% game-bootstrap interval")
    save(fig, "conjugate_sensitivity")

    # Per-configuration matrices readable at poster column width.
    for name in names + ["hard", "charted", "multiple_imputation"]:
        x = pooled["third_and_5"] if name == "multiple_imputation" else draws[name]["third_and_5"]
        low, mid, high = interval(x)
        fig, ax = plt.subplots(figsize=(7.1, 6.7), layout="constrained")
        im = ax.imshow(mid * 100, vmin=10, vmax=70, cmap="viridis")
        for (i, j), v in np.ndenumerate(mid):
            ax.text(
                j,
                i,
                f"{100 * v:.0f}\n{100 * low[i, j]:.0f}–{100 * high[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=17,
                color="white" if v < 0.4 else "black",
            )
        ax.set_xticks(range(4), ["Prevent", "Aggr.", "Man", "Zone"])
        ax.set_yticks(range(4), OFFENSE)
        ax.set_xlabel("Defense call")
        ax.set_ylabel("Offense call")
        ax.set_title(f"{name.replace('_', ' ')}: 3rd & 5, own 35\nMedian and 90% CrI (%)")
        fig.colorbar(im, ax=ax, label="Conversion probability (%)", shrink=0.85)
        save(fig, f"conversion_{name}")

    # Defense contrasts: all offense calls, each metric its own figure.
    label_names = ["shipped", "hard", "charted", "multiple_imputation"]
    for key, label in zip(keys, labels):
        fig, axes = plt.subplots(4, 1, figsize=(7.1, 13), sharex=True, layout="constrained")
        for o, ax in enumerate(axes):
            for ni, name in enumerate(label_names):
                x = pooled[key] if name == "multiple_imputation" else draws[name][key]
                contrast = x[:, o, :3] - x[:, o, 3:4]
                lo, mid, hi = interval(contrast)
                yy = np.arange(3) + (ni - 1.5) * 0.16
                ax.errorbar(
                    mid,
                    yy,
                    xerr=[mid - lo, hi - mid],
                    fmt="o",
                    ms=4,
                    color=colors[ni],
                    label=name.replace("_", " "),
                )
            ax.set_yticks(range(3), ["Prevent", "Aggr.", "Man"])
            ax.axvline(0, color="black", lw=1)
            ax.set_title(OFFENSE[o])
            ax.set_ylabel("Defense")
        axes[-1].set_xlabel(
            f"{label}: difference vs zone\n"
            + ("Yards / snap; 90% CrI" if key == "expected_yards" else "Probability; 90% CrI")
        )
        handles, labs = axes[0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="outside lower center", ncol=2, fontsize=17)
        save(fig, f"label_contrasts_{key}")

    # Sparse/screen cells, every prior, every primary quantity.
    chosen = [0, 4, 5, 6, 7, 8, 12]
    for key, label in zip(keys, labels):
        fig, ax = plt.subplots(figsize=(7.1, 8), layout="constrained")
        for ni, name in enumerate(names):
            lo, mid, hi = interval(draws[name][key]).reshape(3, 16)[:, chosen]
            ax.errorbar(
                mid,
                np.arange(len(chosen)) + (ni - 2) * 0.13,
                xerr=[mid - lo, hi - mid],
                fmt="o",
                ms=4,
                color=colors[ni],
                label=name,
            )
        ax.set_ylabel("Offense / defense call")
        ax.set_yticks(range(len(chosen)), [CELLS[i].replace("balanced_", "") for i in chosen])
        ax.set_xlabel(
            f"{label}\n" + ("Yards / snap; 90% CrI" if key == "expected_yards" else "Probability; 90% CrI")
        )
        handles, labs = ax.get_legend_handles_labels()
        fig.legend(handles, labs, loc="outside lower center", ncol=2, fontsize=17)
        save(fig, f"prior_cells_{key}")

    # Prior/posterior densities of each block, category-level summaries in JSON.
    # Pool categories only for visualization; it is not a shared-scale posterior.
    for block in ("off", "def", "off_def", "off_band", "band_step"):
        fig, axes = plt.subplots(2, 1, figsize=(7.1, 8), layout="constrained")
        for ax, component in zip(axes, ("mech", "gain")):
            xmax = max(np.quantile(scales[n][f"{component}_sd_{block}"], 0.99) for n in names) * 1.15
            grid = np.linspace(0, max(xmax, halfnorm.ppf(0.995, scale=2.5)), 450)
            for ni, name in enumerate(names):
                sig = PRIOR_CONFIGS[name][0]
                ax.plot(grid, halfnorm.pdf(grid, scale=sig), ls="--", color=colors[ni], alpha=0.6)
                vals = scales[name][f"{component}_sd_{block}"].ravel()
                density = gaussian_kde(vals)
                ax.plot(grid, density(grid) + density(-grid), color=colors[ni], label=name)
            ax.set_title(component)
            ax.set_ylabel("Density")
            ax.set_xlabel(f"{block} scale (log-odds)")
        axes[0].legend(fontsize=17, ncol=2)
        worst = max(
            max(results["fits"][name]["diagnostics"]["block_scales"][f"{component}_sd_{block}"]["rhat"])
            for name in names
            for component in ("mech", "gain")
        )
        fig.suptitle(
            f"Dashed: prior; solid: short-run posterior\nCategories pooled; max scale R̂ = {worst:.2f}",
            fontsize=17,
        )
        save(fig, f"block_scales_{block}")

    fig, ax = plt.subplots(figsize=(7.1, 6), layout="constrained")
    ratios = np.array(
        [results["multiple_imputation"]["width_ratios"]["third_and_5"][c] for c in CELLS]
    ).reshape(4, 4)
    im = ax.imshow(ratios, cmap="cividis", vmin=min(1, ratios.min()), vmax=max(1.25, ratios.max()))
    for (i, j), v in np.ndenumerate(ratios):
        ax.text(
            j,
            i,
            f"{v:.2f}×",
            ha="center",
            va="center",
            fontsize=19,
            color="white" if im.norm(v) < 0.55 else "black",
        )
    ax.set_xticks(range(4), ["Prevent", "Aggr.", "Man", "Zone"])
    ax.set_yticks(range(4), OFFENSE)
    ax.set_xlabel("Defense call")
    ax.set_ylabel("Offense call")
    ax.set_title("3rd & 5: own 35\nPooled / soft 90% CrI width")
    fig.colorbar(im, ax=ax, label="Width ratio (×)")
    save(fig, "imputation_widths")

    fig, ax = plt.subplots(figsize=(7.1, 9.5), layout="constrained")
    # Show continuous evidence rather than hiding conflicts behind a single class.
    entries = results["classification"]["cells"]
    xx = [v["max_prior_shift_sd"] for v in entries]
    yy = [v["max_label_shift_sd"] for v in entries]
    points = ax.scatter(xx, yy, c=[v["mi_width_ratio"] for v in entries], cmap="cividis", s=45, alpha=0.8)
    fig.colorbar(points, ax=ax, label="Pooled / soft CrI width (×)")
    ax.axvline(1, color="black", ls="--")
    ax.axhline(1, color="black", ls="--")
    ax.set_xlabel("Largest prior change (posterior sd)")
    ax.set_ylabel("Largest hard / imputed label change (posterior sd)")
    ax.set_title("Poster quantities: sources of sensitivity\nCharted-only shifts classified separately")
    save(fig, "dominance")


def poster_claims(draws, pooled):
    alternatives = {n: draws[n] for n in [*PRIOR_CONFIGS, "hard", "charted"]}
    alternatives["multiple_imputation"] = pooled
    out = {}
    for name, q in alternatives.items():
        run_margin = q["third_and_5"][:, 0, 0] - q["third_and_5"][:, 0, 3]
        depth_margin = q["gain_ge10_given_play"][:, 3] - q["gain_ge10_given_play"][:, 2]
        out[name] = {
            "run_prevent_minus_zone_conversion": interval(run_margin).tolist(),
            "run_prevent_minus_others_conversion": interval(
                q["third_and_5"][:, 0, :1] - q["third_and_5"][:, 0, 1:]
            ).T.tolist(),
            "deep_minus_short_explosive_by_defense": interval(depth_margin).T.tolist(),
        }
    return {
        "alternatives": out,
        "run_prevent_highest_survives": all(
            min(x[0] for x in v["run_prevent_minus_others_conversion"]) > 0 for v in out.values()
        ),
        "run_prevent_advantage_survives": all(
            v["run_prevent_minus_zone_conversion"][0] > 0 for v in out.values()
        ),
        "deep_explosive_ordering_survives": all(
            min(x[0] for x in v["deep_minus_short_explosive_by_defense"]) > 0 for v in out.values()
        ),
        "rule": "Direction supported only if every alternative 90% CrI lower endpoint exceeds zero",
    }


def headline(r):
    delta = [r["fits"][name]["heldout_map"]["2024"]["delta_vs_shipped_ci95"] for name in PRIOR_CONFIGS]
    largest = max(abs(v["mean"]) for v in delta)
    stable = all(v["lo"] >= -0.001 and v["hi"] <= 0.001 for v in delta)
    first = (
        f"Aggregate 2024 MAP scoring {'is stable within' if stable else 'fails the stability check at'} "
        f"±0.001 nats/snap under the tested priors (largest absolute MAP change {largest:.4f}). "
    )
    c = r["poster_claims"]
    baseline = c["alternatives"]["shipped"]["run_prevent_minus_zone_conversion"]
    if baseline[0] <= 0:
        run_claim = "The run/Prevent advantage over zone is not established even under the shipped-prior refit’s 90% CrI"
    else:
        run_claim = (
            "The Prevent-over-zone run-conversion claim "
            f"{'survives' if c['run_prevent_advantage_survives'] else 'does not survive'} "
            "every prior and label alternative at the 90% CrI criterion"
        )
    second = (
        f"{run_claim}, and the deep-over-short explosive-gain ordering "
        f"{'survives' if c['deep_explosive_ordering_survives'] else 'does not survive'} "
        "that criterion. "
    )
    mi = r["multiple_imputation"]
    ratios = list(mi["width_ratios"]["third_and_5"].values())
    return (
        first
        + second
        + (
            f"Pooled call imputations change conversion-interval widths by a median factor "
            f"of {mi['conversion_width_ratio_median']:.2f} "
            f"(cell range {min(ratios):.2f}–{max(ratios):.2f}); these remain "
            "conditional on retrospective labels and omit Prevent detector error; they do not establish causal call effects."
        )
    )


def write_readme(out, r):
    config = r["config"]
    f = r["fits"]
    prior = r["prior_predictive"]
    mi = r["multiple_imputation"]
    ratio = list(mi["width_ratios"]["third_and_5"].values())
    head = headline(r)
    lines = [
        "# Which conclusions depend on the priors and imputed labels?",
        "",
        head,
        "",
        (
            "Every prior and label allocation here is a criticisable conjecture, not a fact supplied by "
            "Bayesian notation. We try to refute them through implausible prior football, held-out proper "
            "scores, alternative regularization, and alternative call allocations. Adverse outcomes and "
            "sampling warnings remain in the report. Calling a prior weakly informative does not justify "
            "its football realism: that is a conjecture tested here. A claim that changes when arbitrary "
            "priors or label allocations change has not yet been forced by the data; passing these "
            "criticisms is evidence of stability, not proof of an explanation."
        ),
        "",
        "## Reproduce",
        "",
        "```sh",
        "uv sync --locked --group bayes",
        "uv run python scripts/kernel/prior_sensitivity.py",
        "```",
        "",
        (
            "Read-only inputs: `data/dataset/scrimmage.parquet`, `data/kernel/{cells,conjugate}.npz`. "
            "Symlink the archived data directory if needed. Seeds and input hashes are in `results.json`. "
            "The command fits once into ignored `experiments/prior-sensitivity/`, then regenerates the "
            "report. `--stage fit` and `--stage report` separate the expensive step. Cache provenance "
            "rejects changed datasets, model code or sampler settings. For an independent rerun use "
            "`--cache experiments/prior-sensitivity-repeat`; numerical `results.json` excludes wall time. "
            "Completed-fit and report runtimes, plus their sum (interrupted attempts excluded; overlapping fits counted separately), are in [runtime.json](runtime.json)."
        ),
        "",
        "## Method and conjectures",
        "",
        (
            "- **Priors:** base Normal(0, 2.5), independent per-category block scales HalfNormal(σ), "
            "σ ∈ {0.25, 0.5, 1, 2.5}; a separate Normal(0, 10) base check keeps σ=1. "
            "All blocks, including band random-walk steps and sack blocks, change together. "
            "The conjecture is that regularization controls unsupported extrapolation without determining "
            "well-supported cell probabilities."
        ),
        (
            f"- **Intervals:** every configuration gets two NUTS chains, {config['warmup']} warmup "
            f"and {config['samples_per_chain']} retained draws "
            "per chain. Held-out scores use MAP for consistent, economical comparison; their paired "
            "95% intervals resample whole games, 2,000 times, conditional on each fitted MAP and "
            "the recorded held-out soft labels. All refits train on 2022–23 only; 2024 "
            "is validation and 2025 is information only. No configuration is selected on 2025."
        ),
        (
            "- **Label conjecture:** fractional weights are useful allocations of otherwise unknown calls. "
            "Hard argmax changes both offense and defense. Charted-only keeps BDB chart/tracking defense "
            "snaps plus all Prevent detections, preserving their recorded offense and defense weights; detections are proxies, "
            "not independent film truth. This reduced cohort changes season, situation and sampling "
            "composition, so its shift cannot be attributed solely to labels."
        ),
        (
            "- **Multiple imputation:** draw one offense and one defense call per snap independently "
            f"from their fixed weights, keep every anchored call fixed, fit each of {config['imputations']} completed "
            "tables with NUTS, and pool equal numbers of draws. This propagates allocation randomness "
            "under that conjecture; it does not refit the imputer, correct its calibration, model "
            "correlated labeling errors, or condition the call draws on the outcome. The pooled "
            "distribution changes the fractional-likelihood estimand, so its width difference is "
            "a sensitivity measure, not an exact additive decomposition of omitted uncertainty."
        ),
        (
            "- **Coordinates and yards:** midfield is exactly yardline_100=50 (band 21–50), "
            "and 3rd & 5 uses own 35 (yardline_100=65), with the existing conversion formula. "
            "The shipped evaluation figure called band 51–80 midfield; do not compare those cells "
            "as if the locations were identical. The `poster_reference_band` JSON tables also retain all refit cell intervals, contrasts and pooled widths in that original band for direct poster comparisons. Expected yards caps at the goal lines, includes "
            "sack depth, and assigns turnovers zero; it is not expected possession value."
        ),
        "",
        "## Prior predictive criticism",
        "",
        (
            "Sample 4,000 hierarchical parameter sets from the shipped prior, without conditioning on outcomes. "
            "The observed range is across offense×defense×season cells at yardlines 45–55 with at least "
            "20 weighted denominator snaps; it is descriptive, not a sampling confidence band."
        ),
        "",
        "| Midfield quantity | Prior 5% / median / 95% | Observed 2022–23 cell range |",
        "|---|---|---|",
    ]
    if r["training_support"]["prevent_weights_binary"]:
        index = lines.index("## Prior predictive criticism")
        lines[index:index] = [
            (
                f"**An uncertainty this experiment cannot propagate:** all Prevent weights are binary "
                f"({r['training_support']['prevent_positive_snaps']:,} positive training snaps). Multiple "
                "imputation never moves snaps into or out of Prevent. Its Prevent-width changes reflect "
                "offense allocation and pooling through neighboring cells, not detector misclassification. "
                "These widths therefore cannot validate the detector or measure all Prevent label uncertainty."
            ),
            "",
        ]
    for key in prior["observed"]:
        vals = prior["prior"][key]["q01_q05_q50_q95_q99"]
        obs = prior["observed"][key]
        lines.append(
            f"| {key} | {vals[1]:.3f} / {vals[2]:.3f} / {vals[3]:.3f} | {obs['min']:.3f}–{obs['max']:.3f} |"
        )
    lines += [
        "",
        (
            f"The prior puts {100 * prior['interception_gt90_fraction_draw_cells']:.2f}% of "
            f"draw×cell combinations above 90% interception probability; "
            f"{100 * prior['interception_gt90_fraction_any_cell']:.2f}% of parameter draws have at least "
            "one such cell. It therefore allows absurd football. The observed marginal ranges lie "
            "inside the prior's support, so this check finds no hard marginal exclusion of plausible "
            "football. Nonzero prior overlap with empirical "
            "ranges does not justify its tail mass or establish adequate joint support. This refutes "
            "a claim that the shipped prior is a realistic football generator, while leaving open "
            "whether it is a useful regularizer after observing data."
        ),
        "",
        "![Prior predictive criticism](prior_predictive.png)",
        "",
        "## Prior refits",
        "",
        "Higher log score is better; paired differences are alternative minus shipped (nats/snap). The `shipped` row is a fresh fit of the shipped prior on shipped soft labels; the archived posterior anchors independent reproduction checks.",
        "",
        "| Prior | 2024 score | Δ vs shipped, 95% game CI | 2025 score (information) | Δ, 95% CI |",
        "|---|---:|---|---:|---|",
    ]
    for name in PRIOR_CONFIGS:
        a, b = (f[name]["heldout_map"][str(y)] for y in (2024, 2025))
        d, e = a["delta_vs_shipped_ci95"], b["delta_vs_shipped_ci95"]
        lines.append(
            f"| {name} | {a['mean_log_score']:.5f} | {d['mean']:+.5f} "
            f"[{d['lo']:+.5f}, {d['hi']:+.5f}] | {b['mean_log_score']:.5f} | "
            f"{e['mean']:+.5f} [{e['lo']:+.5f}, {e['hi']:+.5f}] |"
        )
    lines += [
        "",
        (
            "The aggregate stability margin is ±0.001 nats/snap: all paired 95% game-bootstrap "
            "intervals must lie inside it before the headline calls scoring stable. This is a "
            "practical sensitivity threshold, not a null-hypothesis test or a selection rule."
        ),
        "",
    ]
    repro = r["shipped_reproduction"]
    lines += [
        "",
        (
            f"Shipped-prior MAP refit: {repro['refit_map_2024_log_score']:.5f}, versus the published "
            f"{repro['published']:.3f} (predeclared tolerance {repro['tolerance_nats']:.3f} nats); "
            f"the archived posterior predictive, using 40 draws, is "
            f"{repro['artifact_2024_log_score_40_draws']:.5f}."
        ),
        "",
        "![Game-clustered prior comparison](prior_scores.png)",
        "",
        (
            "The `prior_cells_*.{png,pdf}` figures give Prevent and screen medians and 90% CrIs. "
            "The complete numeric cell tables, including every Prevent cell and screen cell, "
            "are under `fits.<name>.summaries` in `results.json`. "
            "`conversion_<configuration>.{png,pdf}` reproduces the full matrix for each alternative."
        ),
        "",
        "## What scales does the likelihood constrain?",
        "",
        (
            "Each `block_scales_*.{png,pdf}` overlays prior (dashed) and posterior (solid) densities "
            "for all prior alternatives. Posterior KDEs reflect at zero, and axes include the widest prior’s 99.5th percentile. Categories are pooled only for display; each category has "
            "its own scale and every category median/90% CrI is in `fits.<name>.scales`. "
            "These are scales of a redundant ANOVA parameterization, so they cannot by themselves "
            "identify causal defense importance. Cell probabilities are the observable objects."
        ),
        "",
        "## Imputation criticism",
        "",
        (
            "| Allocation | Training snaps | run/Prevent conversion [90% CrI] | "
            "screen/Prevent conversion [90% CrI] |"
        ),
        "|---|---:|---|---|",
    ]
    index = lines.index("## Imputation criticism")
    scale_lines = ["| Prior | Defense block | Weakly updated category indices |", "|---|---|---|"]
    for name in PRIOR_CONFIGS:
        for component in ("mech", "gain"):
            for block in ("def", "off_def"):
                entry = f[name]["scale_prior_dominance"][f"{component}_sd_{block}"]
                scale_lines.append(
                    f"| {name} | {component}/{block} | {entry['weak_update_categories'] or 'none'} |"
                )
    lines[index:index] = [
        (
            "Operationally, a scale category is flagged **prior-dominated / weakly updated** only with R̂≤1.05 and ESS≥100, when "
            "posterior SD exceeds 0.8× prior SD and its posterior mean moves by less than one prior SD. "
            "This diagnostic is descriptive, not a test establishing identifiability. Category indices "
            "are zero-based free logits (mechanism excludes play; gain excludes the zero-yard bin)."
        ),
        "",
        *scale_lines,
        "",
    ]
    for name in ("shipped", "hard", "charted", "multiple_imputation"):
        table = (
            mi["cells"]["third_and_5"]
            if name == "multiple_imputation"
            else f[name]["summaries"]["third_and_5"]
        )
        n = f["shipped"]["snaps"] if name == "multiple_imputation" else f[name]["snaps"]
        vals = []
        for cell in ("run/prevent", "screen/prevent"):
            lo, mid, hi = table[cell]
            vals.append(f"{mid:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {name} | {n:,} | " + " | ".join(vals) + " |")
    lines += [
        "",
        (
            f"Pooled/soft conversion CrI width ratio: median {mi['conversion_width_ratio_median']:.3f}, "
            f"range {min(ratio):.3f}–{max(ratio):.3f}. Values below one mean narrowing; do not describe "
            "them as added uncertainty. The between/within variance tables and leave-one-imputation-out "
            f"width check are retained in `multiple_imputation`; K={config['imputations']} is a finite sensitivity exercise."
        ),
        "",
        "![Width changes](imputation_widths.png)",
        "",
        (
            "The deep-over-short explosive ordering uses labels partly constructed from realized first-read air yards; its stability is not independent validation of intended pre-snap calls. Defense contrasts against balanced zone, for every offense and headline quantity, are "
            "in `label_contrasts_*.{png,pdf}` and their numeric tables. These are associations under "
            "retrospective labels, not intervention effects."
        ),
        "",
        "## Conjugate pooling criticism",
        "",
        (
            "The conjecture is that pooled empirical-Bayes centers with fixed pseudo-counts stabilize "
            "sparse components without controlling predictions. Multiply OOB pseudo-snaps, live-time "
            "κ and ν, turnover Dirichlet concentration and turnover-TD pseudo-snaps together. "
            "The pooled centers are re-estimated on the same training cohort and stay fixed across "
            "multipliers. OOB is scored on labeled non-scoring plays; turnover loss scores defensive "
            "TD versus legal return endpoint bins, including the sampler’s touchback mapping. "
            "Live time integrates the NIG predictive (Student-t on log seconds), clipped at the kernel’s "
            "physical caps, with CRPS in seconds (CDF integration on a 0.05-second grid); coverage "
            "is central equal-tail predictive coverage. This integrates parameter uncertainty instead "
            "of using the sampler’s mean-parameter lognormal shortcut. No game-clock clipping is applied."
        ),
        "",
        "| Year | Multiplier | OOB loss | Turnover loss | Time CRPS (s) | 50% coverage | 90% coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for year in ("2024", "2025"):
        for multiplier in ("0.25", "1.0", "4.0"):
            v = r["conjugate"][multiplier][year]
            row = [
                v[k]["mean"]
                for k in (
                    "oob_log_loss",
                    "turnover_log_loss",
                    "live_crps_seconds",
                    "live_coverage50",
                    "live_coverage90",
                )
            ]
            lines.append(f"| {year} | {multiplier} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
    lines += [
        "",
        (
            "Every component mean and paired multiplier difference has a game-bootstrap 95% CI "
            "in `conjugate` in `results.json`. Coverage denominators include only available live labels; "
            "no assumptions about missing live-time labels are validated by this check."
        ),
        "",
        "![Conjugate pooling sensitivity](conjugate_sensitivity.png)",
        "",
        "## What the data decide, and what they do not",
        "",
        "| Quantity | Criticism / classification |",
        "|---|---|",
        (
            "| Supported cell probabilities | Data-dominated only when SD contracts ≥90% and neither "
            "prior nor label/subset changes shift the median by >1 shipped posterior SD; "
            "pooled widths must also stay ≤1.25×. Complete flags are in `classification.cells`. |"
        ),
        (
            "| Defense contrasts / Prevent cells | Label/subset-sensitive when either allocation or "
            "the reduced charted cohort moves them; a cohort shift alone is not proof of label error. |"
        ),
        (
            "| Zero-support Prevent cells | Extrapolated by the ANOVA and its prior; a narrow interval "
            "or σ-insensitivity alone does not create direct support. |"
        ),
        (
            "| Censored goal-line bin splits | The existing Fisher audit identifies 21 unavailable "
            "directions. Only their touchdown sum is observed; prior variation cannot recover "
            "the individual directions. |"
        ),
        (
            "| Individual ANOVA block effects/scales | Priors regularize redundant decompositions; do not interpret "
            "block decomposition as separately measured physical mechanisms. |"
        ),
        "",
        (
            "The original contraction numbers from `reports/kernel/identifiability.json` are copied "
            "unchanged under `classification.identifiability_crosscheck`; that report uses the "
            "51–80 band, so they are a cross-check of the pattern, not an exact y=50 equality test."
        ),
        "",
        "![Sensitivity classification](dominance.png)",
        "",
        "## Sampling checks and limitations",
        "",
        "| Fit | Divergences | Max reported-functional R̂ | Min functional ESS | Max block-scale R̂ | Max all-band gain-bin R̂ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    unresolved = {
        name: {
            block: values["sampling_unresolved_categories"]
            for block, values in entry["scale_prior_dominance"].items()
            if values["sampling_unresolved_categories"]
        }
        for name, entry in f.items()
    }
    unresolved = {name: blocks for name, blocks in unresolved.items() if blocks}
    index = lines.index("## Sampling checks and limitations")
    lines[index:index] = [
        (
            f"Scale-update conclusions remain unresolved for these short-run block/category combinations: "
            f"`{json.dumps(unresolved, sort_keys=True)}`. Their plotted densities and JSON quantiles are "
            "exploratory chain summaries, not validated precision. The weak-update classification excludes "
            "R̂>1.05 or ESS<100 categories; the defense block diagnostics are recorded separately from "
            "the problematic goal-line gain decomposition."
        ),
        "",
    ]
    index = lines.index("![Sensitivity classification](dominance.png)")
    empirical = [
        (
            "Actual classifications below count the sixteen offense×defense cells for each quantity. "
            "Flags overlap; the charted-subset column is kept separate from label sensitivity."
        ),
        "",
        "| Quantity | Data-dominated | Prior-sensitive | Label-sensitive | Charted-subset-sensitive |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, counts in r["classification"]["by_quantity"].items():
        empirical.append(
            f"| {key} | "
            + " | ".join(
                str(len(counts[k]))
                for k in ("data-dominated", "prior-sensitive", "label-sensitive", "charted-subset-sensitive")
            )
            + " |"
        )
    empirical += ["", "Named data-dominated examples (under these operational criteria):", ""]
    for key, counts in r["classification"]["by_quantity"].items():
        examples = ", ".join(counts["data-dominated"][:3]) or "none"
        empirical.append(f"- {key}: {examples}.")
    lines[index:index] = [*empirical, ""]
    empty = r["classification"]["zero_support_prevent_cells"]
    bands = ["1–5", "6–10", "11–20", "21–50", "51–80", "81–95", "96–99"]
    index = lines.index("![Sensitivity classification](dominance.png)")
    lines[index:index] = [
        f"**{len(empty)} Prevent offense×band cells have zero direct training support:** "
        + "; ".join(
            f"{off}: " + ", ".join(bands[v["band_index"]] for v in empty if v["offense"] == off)
            for off in OFFENSE
        )
        + " (bands are yards to goal). Their predictions require cross-cell extrapolation; "
        "none of the tested label allocations supplies observations in those cells.",
        "",
    ]
    support_check = r["classification"]["prevent_support_crosscheck"]
    index = lines.index("![Sensitivity classification](dominance.png)")
    lines[index:index] = [
        (
            "Recomputed training support agrees with `reports/prevent-difficulty/results.json`: "
            f"maximum weighted-cell discrepancy {support_check['max_absolute_difference']:.2g} snaps "
            f"(tolerance {support_check['tolerance']:.0e}; "
            f"{'PASS' if support_check['passes'] else 'FAIL'})."
        ),
        "",
    ]
    check = r["classification"]["contraction_reproduction"]
    index = lines.index("![Sensitivity classification](dominance.png)")
    lines[index:index] = [
        (
            f"Repeating the original contraction audit with its original band, prior seed and draw count "
            f"gives a maximum absolute discrepancy of {check['max_absolute_difference']:.6f} "
            f"(rounding tolerance {check['rounding_tolerance']:.4f}; "
            f"{'PASS' if check['passes'] else 'FAIL'}). This compares like coordinates using the archived "
            f"posterior cells; it does not use the shorter refits to certify the old fit."
        ),
        "",
    ]
    for name, entry in f.items():
        d = entry["diagnostics"]
        functional = d["reported_functionals"]
        rh = max(v["max_rhat"] for v in functional.values())
        ess = min(v["min_ess"] for v in functional.values())
        scale_rhat = max(max(v["rhat"]) for v in d["block_scales"].values())
        lines.append(
            f"| {name} | {d['divergences']} | {rh:.3f} | {ess:.1f} | {scale_rhat:.3f} | "
            f"{d['cell_max_rhat']['gain']:.3f} |"
        )
    lines += [
        "",
        (
            "Reduced NUTS runs are exploratory. Maximum gain-bin R̂ can reflect unidentifiable "
            "goal-line splits, but this does not excuse poor mixing of any reported functional; "
            "consult the retained functional diagnostics before quoting interval widths. "
            "MAP predictive scores and NUTS interval summaries use different estimators intentionally. "
            "Imputer calibration, posterior imputer uncertainty, outcome-derived offense-label leakage "
            "and unmeasured team/situation effects remain outside this experiment. "
            "Prior and label alternatives are varied separately; their interactions are not tested. "
            "Stable aggregate score does not establish stable strategy or causal identification. "
            "No claim that defense attenuation must be conservative follows from these refits."
        ),
        "",
        (
            "All figures have PNG (240 dpi) and vector PDF copies, nominal width 7.1 inches and fonts "
            "at least 17 pt. Refs #77, #36."
        ),
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
