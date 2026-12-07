"""Policy-free held-out half-end calibration of the shipped scrimmage kernel.

uv run --with matplotlib python scripts/kernel/end_of_half_calibration.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from football_transition.core.live_time import MAX_LIVE_SECONDS
from football_transition.kernel import data
from football_transition.kernel.conjugate import offense_weights
from football_transition.kernel.evaluate import target_cell_probs
from football_transition.kernel.sampler import MIN_LIVE_SECONDS, ScrimmageKernel

STRATA = ('Q2 final 2:00', 'Q4 final 2:00', 'Q2/Q4 2:00–5:00', 'Everything else',
          'Q4 final 2:00 trailing', 'Q4 final 2:00 leading/tied')
EVENTS = ('Incomplete', 'Sack', 'Interception', 'Offense TD', 'Gain ≥10 or TD')


def strata(df):
    q, t = df.quarter.to_numpy(), df.quarter_seconds_remaining.to_numpy(float)
    late = np.isin(q, [2, 4]) & (t <= 120)
    shoulder = np.isin(q, [2, 4]) & (t > 120) & (t <= 300)
    q4 = late & (q == 4)
    score = df.score_differential.to_numpy(float)
    return dict(zip(STRATA, [late & (q == 2), q4, shoulder, ~(late | shoulder),
                             q4 & (score < 0), q4 & (score >= 0)]))


def score_probabilities(draws, df, max_draws=200, seed=0):
    """Reuse the evaluator's likelihood, caching identical observed targets.

    The likelihood depends on gain only through its bin; call weights enter
    after evaluating the target under each cell. Averaging and mixing commute.
    """
    keys = df[['y', 'band', 'mechanism', 'event']].copy()
    keys['gain_bin'] = data.gain_bin(df.gain_i.to_numpy())
    codes, unique = pd.factorize(pd.MultiIndex.from_frame(keys), sort=False)
    first = np.full(len(unique), len(df), dtype=int)
    np.minimum.at(first, codes, np.arange(len(df)))
    targets = df.iloc[first]
    indices = np.random.default_rng(seed).choice(len(draws['mech']),
        size=min(max_draws, len(draws['mech'])), replace=False)
    probs = np.zeros((len(targets), 4, 4))
    for index in indices:
        probs += target_cell_probs({k: v[index] for k, v in draws.items()}, targets)
    return (data.cell_weights(df) * (probs / len(indices))[codes]).sum((1, 2))


def predictions(kernel, df):
    """Exact marginal event/time mixture of the default shipped sampler.

    OOB is the component diagnostic conditional on each observed non-scoring
    ball-carrier play and its gain, matching the conjugate fitting exposure.
    """
    w = data.cell_weights(df)
    ow = offense_weights(df)
    p = kernel.params
    b, y = df.band.to_numpy(), df.y.to_numpy()
    mech = np.moveaxis(kernel._mech[:, :, b], 2, 0)
    gain = np.moveaxis(kernel._play_pmf[:, :, b], 2, 0)
    grid = data.GAIN_GRID
    td = (gain * (grid[None, :] >= y[:, None])[:, None, None, :]).sum(-1)
    big = (gain * (grid[None, :] >= np.minimum(10, y)[:, None])[:, None, None, :]).sum(-1)
    mix = lambda x: (w * x).sum((1, 2))
    pred = dict(zip(EVENTS, [mix(mech[..., 1]), mix(mech[..., 2]), mix(mech[..., 3]),
                              mix(mech[..., 0] * td), mix(mech[..., 0] * big)]))
    m, e, g = df.mechanism.astype(str).to_numpy(), df.event.astype(str).to_numpy(), df.gain_i.to_numpy()
    obs = dict(zip(EVENTS, [m == 'incomplete', m == 'sack', m == 'interception',
                             e == 'offense_td', (m == 'play') & ((g >= 10) | (e == 'offense_td'))]))
    eligible = (m == 'play') & ~np.isin(e, ['offense_td', 'safety'])
    pred['OOB | observed play/gain'] = np.where(eligible, (ow * p.oob[:, data.gain_bin(g)].T).sum(1), np.nan)
    obs['OOB | observed play/gain'] = np.where(eligible, df.out_of_bounds.fillna(False).to_numpy(float), np.nan)
    # Joint mass over offense call and realized time group; integrate defense,
    # mechanism and gain, censoring gain to goal lines exactly as sample().
    groups = np.zeros((len(df), 4, data.N_BINS + 3))
    for i in range(len(df)):
        gb = data.gain_bin(np.clip(grid, y[i] - 100, y[i]))
        for o in range(4):
            mass = (w[i, o, :, None] * mech[i, o, :, 0, None] * gain[i, o]).sum(0)
            groups[i, o, :data.N_BINS] = np.bincount(gb, mass, minlength=data.N_BINS)
    groups[..., data.N_BINS] = (w * mech[..., 1]).sum(2)
    groups[..., data.N_BINS + 1] = (w * mech[..., 2]).sum(2)
    groups[..., data.N_BINS + 2] = (w * mech[..., 3:5].sum(-1)).sum(2)
    np.testing.assert_allclose(groups.sum((1, 2)), 1, atol=1e-6)
    # Predict uncapped snap-to-dead duration: cap at physical bounds, not
    # quarter time, since NGS labels measure the full play even after expiry.
    def cdf(seconds):
        return (groups * ndtr((np.log(seconds)[:, None, None] - p.time_mu) / p.time_sigma)).sum((1, 2))

    quantiles = []
    for quantile in (.05, .25, .5, .75, .95):
        lo, hi = np.full(len(df), MIN_LIVE_SECONDS), np.full(len(df), MAX_LIVE_SECONDS)
        for _ in range(45):
            mid = (lo + hi) / 2
            below = cdf(mid) < quantile
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        quantiles.append((lo + hi) / 2)
    live = df.live_seconds.to_numpy(float)
    ok = (df.live_label_status.astype(str).to_numpy() == 'ok') & np.isfinite(live)
    pred['Live median (s)'] = np.where(ok, quantiles[2], np.nan)
    obs['Live median (s)'] = np.where(ok, live, np.nan)
    for coverage, low, high in ((50, 1, 3), (90, 0, 4)):
        name = f'Live {coverage}% coverage'
        pred[name] = np.where(ok, coverage / 100, np.nan)
        obs[name] = np.where(ok, (live >= quantiles[low]) & (live <= quantiles[high]), np.nan)
    return pred, obs, groups


def summarize(df, pred, obs, groups, params, reps, seed):
    """Paired game resampling shared by all strata and comparisons.

    Live duration uses difference of pooled observed/predictive medians;
    other metrics use mean paired residuals. All intervals are sampling
    uncertainty conditional on the shipped fit and fixed soft labels.
    """
    games, codes = np.unique(df.game_id.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(games), (reps, len(games)))
    multiplicities = np.array([np.bincount(x, minlength=len(games)) for x in picks])
    out, boots = {}, {}
    for label, mask in strata(df).items():
        out[label] = {'snaps': int(mask.sum()), 'games': len(np.unique(codes[mask])),
                      'prevent_mass': float(df.loc[mask, 'p_prevent'].mean()), 'metrics': {}}
        boots[label] = {}
        for name in pred:
            valid = mask & np.isfinite(pred[name]) & np.isfinite(obs[name])
            a, z = obs[name][valid].astype(float), pred[name][valid]
            count = np.bincount(codes[valid], minlength=len(games))
            if name == 'Live median (s)':
                def weighted_medians(values, valid=valid):
                    order = np.argsort(values, kind='stable')
                    medians = []
                    for start in range(0, reps, 100):
                        cum = np.cumsum(multiplicities[start:start+100, codes[valid][order]], axis=1)
                        # Midpoint of the middle order statistics, numpy median convention.
                        total = cum[:, -1]
                        left = (cum < ((total + 1) // 2)[:, None]).sum(1)
                        right = (cum < (total // 2 + 1)[:, None]).sum(1)
                        medians.extend((values[order][left] + values[order][right]) / 2)
                    return np.array(medians)
                group_sums = np.zeros((len(games), groups.shape[1] * groups.shape[2]))
                np.add.at(group_sums, codes[valid], groups[valid].reshape(valid.sum(), -1))
                boot_groups = multiplicities @ group_sums
                all_groups = groups[valid].sum(0).reshape(1, -1)
                mixture = np.concatenate([all_groups, boot_groups])
                mixture /= mixture.sum(1, keepdims=True)
                low = np.full(len(mixture), MIN_LIVE_SECONDS)
                high = np.full(len(mixture), MAX_LIVE_SECONDS)
                for _ in range(45):
                    mid = (low + high) / 2
                    cdf = (mixture * ndtr((np.log(mid)[:, None] - params.time_mu.ravel())
                                         / params.time_sigma.ravel())).sum(1)
                    low, high = np.where(cdf < .5, mid, low), np.where(cdf < .5, high, mid)
                predicted_medians = (low + high) / 2
                delta = weighted_medians(a) - predicted_medians[1:]
                observed, predicted = np.median(a), predicted_medians[0]
            else:
                sums = np.bincount(codes[valid], weights=a-z, minlength=len(games))
                delta = (multiplicities @ sums) / (multiplicities @ count)
                observed, predicted = a.mean(), z.mean()
            boots[label][name] = delta
            out[label]['metrics'][name] = {'n': int(valid.sum()), 'observed': float(observed),
                'predicted': float(predicted), 'observed_minus_predicted': float(observed-predicted),
                'ci95': np.percentile(delta, [2.5, 97.5]).tolist()}
    for label in STRATA:
        if label == 'Everything else':
            continue
        for name, metric in out[label]['metrics'].items():
            ref = out['Everything else']['metrics'][name]
            metric['difference_vs_else'] = {
                'estimate': metric['observed_minus_predicted'] - ref['observed_minus_predicted'],
                'ci95': np.percentile(boots[label][name] - boots['Everything else'][name], [2.5, 97.5]).tolist()}
    return out


def figures(results, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False})
    names = [k for k in results['seasons']['2024']['strata'][STRATA[0]]['metrics']
             if not k.startswith('Log score')]
    fig, axes = plt.subplots(len(names), 2, figsize=(19, 29), sharex='row', constrained_layout=True)
    colors = ['#0072B2', '#D55E00', '#009E73', '#777777', '#CC79A7', '#E69F00']
    for col, year in enumerate(('2024', '2025')):
        for row, name in enumerate(names):
            ax = axes[row, col]
            scale = 1 if name in ('Live median (s)', 'Log score (nats/snap)') else 100
            for j, label in enumerate(STRATA):
                metric = results['seasons'][year]['strata'][label]['metrics'][name]
                point = metric['observed_minus_predicted'] * scale
                lo, hi = np.array(metric['ci95']) * scale
                ax.plot([lo, hi], [j, j], color=colors[j], lw=2.5)
                ax.plot(point, j, 'o', color=colors[j], ms=8)
            ax.axvline(0, color='black', lw=1, linestyle='--')
            ax.set_yticks(range(len(STRATA)), STRATA if col == 0 else [])
            ax.invert_yaxis()
            ax.set_title(f'{year} · {name}', fontsize=17)
            ax.set_xlabel('Observed − predicted (' + ('nats/snap' if name.startswith('Log score') else 'seconds' if scale == 1 else 'percentage points') + ')')
    fig.suptitle('One-step kernel calibration near halftime and full time\nGame-clustered 95% bootstrap intervals', fontsize=23)
    fig.savefig(out / 'calibration.png', dpi=220)
    fig.savefig(out / 'calibration.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, default=Path('data/dataset/scrimmage.parquet'))
    ap.add_argument('--kernel-dir', type=Path, default=Path('data/kernel'))
    ap.add_argument('--out', type=Path, default=Path('reports/end-of-half-calibration'))
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=89)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    kernel = ScrimmageKernel.load(args.kernel_dir)
    score_draws = {k: v.astype(np.float64) for k, v in kernel.cell_draws.items()}
    results = {'seed': args.seed, 'bootstrap_reps': args.bootstrap,
               'score_draws': 200, 'score_seed': 0,
               'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (args.dataset, args.kernel_dir / 'cells.npz', args.kernel_dir / 'conjugate.npz')},
               'seasons': {}}
    for season in (2024, 2025):
        df = data.load(str(args.dataset), (season,))
        print(f'{season}: scoring {len(df)} snaps', flush=True)
        logp = np.log(score_probabilities(score_draws, df))
        pred, obs, groups = predictions(kernel, df)
        pred['Log score (nats/snap)'], obs['Log score (nats/snap)'] = np.zeros(len(df)), logp
        summary = summarize(df, pred, obs, groups, kernel.params, args.bootstrap, args.seed + season)
        results['seasons'][str(season)] = {'snaps': len(df), 'games': int(df.game_id.nunique()),
            'overall_mean_log_score': float(logp.mean()),
            'overall_event_rates': {k: {'observed': float(obs[k].mean()), 'predicted': float(pred[k].mean())}
                                    for k in EVENTS}, 'strata': summary}
    (args.out / 'results.json').write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + '\n')
    figures(results, args.out)


if __name__ == '__main__':
    main()
