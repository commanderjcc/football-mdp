"""Poster diagnostic; no fitting. Run from the repository root (see report README)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.dataset import DEFENSE_WEIGHTS, OFFENSE_WEIGHTS
from football_transition.kernel import data

OFF = [s.removeprefix('p_') for s in OFFENSE_WEIGHTS]
DEF = [s.removeprefix('p_') for s in DEFENSE_WEIGHTS]
BANDS = ['1–5', '6–10', '11–20', '21–50', '51–80', '81–95', '96–99']
GROUPS = ['Prevent', 'Other, inside', 'Other, outside']
METRICS = ['incomplete', 'sack', 'interception', 'gain_ge10', 'oob', 'live_seconds',
           'yards_q10', 'yards_q25', 'yards_q50', 'yards_q75', 'yards_q90']


def interval(x: np.ndarray) -> dict:
    valid = x[1:][np.isfinite(x[1:])]
    return {'point': float(x[0]) if np.isfinite(x[0]) else None,
            'ci95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
            'defined_draws': len(valid)}


def situation(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Same field/quarter/score eligibility on both sides of the 120-second cutoff."""
    eligible = ((df.quarter.eq(2) & df.yardline_100.ge(35)) |
                (df.quarter.eq(4) & df.score_differential.lt(0) & df.yardline_100.ge(25)))
    inside = df.half_seconds_remaining.between(0, 120)
    return eligible.fillna(False).to_numpy(bool), inside.fillna(False).to_numpy(bool)


def compare(df: pd.DataFrame, replicates: int, seed: int) -> dict:
    """Standardize all groups to Prevent's 5-yard field strata; paired game bootstrap.

    Aggregate outcome histograms by game/stratum first, including separate valid-live
    denominators. Re-estimate the target field distribution within each bootstrap.
    """
    eligible, inside = situation(df)
    label = df.p_prevent.to_numpy() == 1
    assert not np.any(label & ~(eligible & inside))
    known = df.label_ctx_prevent_call.notna().to_numpy()
    group = np.select([label, known & eligible & inside, known & eligible & ~inside], [0, 1, 2], -1)
    games = df[['game_id', 'season']].drop_duplicates().sort_values('game_id')
    game = pd.Index(games.game_id).get_indexer(df.game_id)
    rng = np.random.default_rng(seed)
    mult = np.zeros((replicates + 1, len(games)))
    mult[0] = 1
    # Stratify by season so pooled estimates preserve their observed season mixture.
    for season in sorted(games.season.unique()):
        ix = np.flatnonzero(games.season.to_numpy() == season)
        for r in range(1, replicates + 1):
            mult[r, ix] = np.bincount(rng.integers(len(ix), size=len(ix)), minlength=len(ix))
    field = (df.yardline_100.to_numpy(int) - 1) // 5
    yards = df.yards_gained.to_numpy(int)
    grid = np.arange(min(-99, yards.min()), max(99, yards.max()) + 1)
    outcomes = np.column_stack([
        np.ones(len(df)), df.mechanism.eq('incomplete'), df.is_sack, df.is_interception,
        yards >= 10, df.out_of_bounds, df.live_seconds.fillna(0), df.live_seconds.notna(),
        *(yards == v for v in grid),
    ]).astype(float)
    answer = {}
    for o, name in enumerate(OFF):
        w = df[OFFENSE_WEIGHTS[o]].to_numpy(float)
        cube = np.zeros((len(games), 3, 20, outcomes.shape[1]))
        for g in range(3):
            mask = (group == g) & (w > 0)
            np.add.at(cube[:, g], (game[mask], field[mask]), w[mask, None] * outcomes[mask])
        total = cube.sum(0)
        common = (total[:, :, 0] > 0).all(0)
        raw_mass = total[:, :, 0].sum(1)
        cube = cube[:, :, common]
        draws = (mult @ cube.reshape(len(games), -1)).reshape(replicates + 1, 3, common.sum(), -1)
        with np.errstate(divide='ignore', invalid='ignore'):
            target = draws[:, 0, :, 0]
            target = target / target.sum(1, keepdims=True)
            den = draws[..., 0]
            rates = np.divide(draws[..., 1:6], den[..., None],
                              out=np.zeros_like(draws[..., 1:6]), where=den[..., None] > 0)
            rate = (rates * target[:, None, :, None]).sum(2)
            live_target = target * (draws[:, 0, :, 7] > 0)
            live_target /= live_target.sum(1, keepdims=True)
            live_rate = np.divide(draws[..., 6], draws[..., 7],
                                  out=np.zeros_like(den), where=draws[..., 7] > 0)
            live = (live_rate * live_target[:, None]).sum(2)
            live[((draws[..., 7] == 0) & (live_target[:, None] > 0)).any(2)] = np.nan
            hist_rate = np.divide(draws[..., 8:], den[..., None],
                                  out=np.zeros_like(draws[..., 8:]), where=den[..., None] > 0)
            hist = (hist_rate * target[:, None, :, None]).sum(2)
        quant = np.stack([grid[np.argmax(hist.cumsum(-1) >= q, axis=-1)] for q in [.1,.25,.5,.75,.9]], -1)
        values = np.concatenate([rate, live[..., None], quant], -1)
        # Empty target strata contribute zero; missing comparison support does not.
        valid = ~((den == 0) & (target[:, None] > 0)).any((1, 2)) & np.isfinite(target).all(1)
        values[~valid] = np.nan
        answer[name] = {
            'raw_weighted_mass': raw_mass.tolist(),
            'retained_weighted_mass': total[:, common, 0].sum(1).tolist(),
            'common_five_yard_strata': np.flatnonzero(common).tolist(),
            'positive_games': [int((cube[:, g, :, 0].sum(1) > 0).sum()) for g in range(3)],
            'groups': {n: {m: interval(values[:, g, k]) for k, m in enumerate(METRICS)}
                       for g, n in enumerate(GROUPS)},
            'contrasts': {n: {m: interval(values[:, a, k] - values[:, b, k]) for k, m in enumerate(METRICS)}
                          for n, a, b in [('Prevent_minus_inside', 0, 1),
                                          ('inside_minus_outside', 1, 2), ('Prevent_minus_outside', 0, 2)]},
        }
    return answer


def support(df: pd.DataFrame) -> dict:
    w = data.cell_weights(df)
    cells = np.zeros((4, 4, 7))
    kish = cells.copy()
    for b in range(7):
        sub = w[df.band.to_numpy() == b]
        cells[:, :, b] = sub.sum(0)
        np.divide(sub.sum(0)**2, (sub**2).sum(0), out=kish[:, :, b], where=(sub**2).sum(0) > 0)
    return {'snaps': len(df), 'defense_mass': w.sum((0, 1)).tolist(),
            'cells': cells.tolist(), 'kish_ess': kish.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', default='data/dataset/scrimmage.parquet')
    ap.add_argument('--cells', default='data/kernel/cells.npz')
    ap.add_argument('--out', type=Path, default=Path('reports/prevent-difficulty'))
    ap.add_argument('--replicates', type=int, default=2000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = data.load(args.dataset)
    raw = pd.read_parquet(args.dataset)
    raw['band'] = data.band_of(raw.yardline_100.to_numpy())
    cohorts = {'2021–25': (2021,2022,2023,2024,2025), '2022–23': (2022,2023),
               '2021': (2021,), '2024': (2024,), '2025': (2025,)}
    result = {'offense': OFF, 'defense': DEF, 'bands_yards_to_goal': BANDS,
              'bootstrap': {'replicates': args.replicates, 'seed': 36, 'unit': 'game', 'season_stratified': True},
              'support': {str(y): support(raw[raw.season.eq(y)]) for y in range(2021,2026)},
              'train_support': support(df[df.season.isin((2022,2023))]),
              'confounding': {n: compare(df[df.season.isin(s)].reset_index(drop=True), args.replicates, 36)
                              for n, s in cohorts.items()}}
    film_path = Path('reports/prevent-detection/film-results.json')
    film = json.loads(film_path.read_text())
    selected = next(v for v in film['grid']['variants'] if all(
        v[k] == film['grid']['selected'][k] for k in film['grid']['selected']))
    result['label_agreement'] = selected
    result['methods'] = {'field_stratum_yards': 5, 'posterior_draws': 4000,
                         'posterior_band': '51–80', 'ci_level': .95, 'cri_level': .90,
                         'film_confirmed_runs': 6}
    result['checks'] = {}
    for season, path in [(2024, 'reports/kernel/evaluation.json'),
                         (2025, 'reports/kernel/test-2025/evaluation.json')]:
        sub = df[df.season.eq(season)]
        e = sub.event.astype(str).to_numpy()
        m = sub.mechanism.astype(str).to_numpy()
        measured = {'incomplete': float((m == 'incomplete').mean()),
                    'sack': float((m == 'sack').mean()),
                    'interception': float((m == 'interception').mean()),
                    'offense TD': float((e == 'offense_td').mean()),
                    'gain >= 10 or TD': float(((m == 'play') & ((sub.gain_i >= 10) | (e == 'offense_td'))).mean())}
        saved = json.loads(Path(path).read_text())
        assert len(sub) == saved['snaps']
        assert all(abs(v - saved['calibration'][k]['observed']) < 1e-12 for k, v in measured.items())
        result['checks'][str(season)] = {'snaps': len(sub), 'observed': measured,
                                       'matches_saved_evaluation': True}
    train_mass = np.array(result['train_support']['cells'])[:, 0]
    result['train_support']['prevent_total'] = float(train_mass.sum())
    result['train_support']['prevent_by_offense'] = train_mass.sum(1).tolist()
    result['train_support']['prevent_zero_cells'] = int((train_mass == 0).sum())
    result['train_support']['prevent_share'] = float(train_mass.sum()/result['train_support']['snaps'])
    for v in result['support'].values():
        v['prevent_share'] = v['defense_mass'][0]/v['snaps']
    result['posterior'] = []
    with np.load(args.cells) as f:
        # Same broad midfield band (51–80) and functionals as contraction.png.
        quantities = {f'P({m})': f['mech'][:, :, :, 4, j] for j, m in enumerate(data.MECHANISMS[1:], 1)}
        quantities['P(gain ≥10 | play)'] = f['gain'][:, :, :, 4, 11:].sum(-1)
    contraction = json.loads(Path('reports/kernel/identifiability.json').read_text())
    result['existing_identifiability'] = contraction
    for metric, draws in quantities.items():
        for o in range(4):
            for d in range(4):
                x = draws[:, o, d].astype(float)
                result['posterior'].append({'metric': metric, 'offense': OFF[o], 'defense': DEF[d],
                    'mass': result['train_support']['cells'][o][d][4], 'mean': x.mean(), 'sd': x.std(),
                    'cri90': np.quantile(x, [.05,.95]).tolist(),
                    'width90': float(np.diff(np.quantile(x,[.05,.95]))[0])})
    paths = [Path(args.dataset), Path(args.cells), film_path, Path('reports/kernel/identifiability.json'),
             Path('reports/prevent-detection/results.json')]
    result['inputs_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (args.out / 'results.json').write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    figures(result, args.out)
    write_report(result, args.out)


def figures(r: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    colors = ['#D55E00', '#0072B2', '#009E73', '#CC79A7']

    def save(fig, name):
        fig.savefig(out / f'{name}.png', dpi=240, bbox_inches='tight')
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout='constrained')
    seasons = list(r['support'])
    for d, name in enumerate(DEF):
        axes[0].plot(seasons, [r['support'][s]['defense_mass'][d] for s in seasons],
                     'o-', color=colors[d], label=name)
    axes[0].set(yscale='log', xlabel='Season', ylabel='Weighted snaps (log scale)')
    axes[0].legend(fontsize=12)
    mass = np.array(r['train_support']['cells'])[:, 0]
    im = axes[1].pcolormesh(np.arange(8)-.5, np.arange(5)-.5, np.log10(mass+1),
                            cmap='cividis', shading='flat')
    axes[1].invert_yaxis()
    for (o,b), x in np.ndenumerate(mass):
        axes[1].text(b,o,f'{x:.1f}',ha='center',va='center',fontsize=12,color='white' if x < 10 else 'black')
    axes[1].set_xticks(range(7), BANDS, rotation=35)
    axes[1].set_yticks(range(4), OFF)
    axes[1].set(xlabel='Yards to goal', title='Prevent training mass, 2022–23')
    colorbar = fig.colorbar(im, ax=axes[1], label='log₁₀(weighted snaps + 1)')
    colorbar.solids.set_rasterized(False)
    save(fig,'support')

    fig, ax = plt.subplots(figsize=(11,6), layout='constrained')
    keys = ['film', 'ngs_2021', 'pff_2022_weeks_1_9']
    for j, metric in enumerate(['precision','recall']):
        vals = [r['label_agreement']['metrics'][k][metric] for k in keys]
        y = np.array([v['point'] for v in vals])*100
        ci = np.array([v['ci95'] for v in vals]).T*100
        ax.errorbar(np.arange(3)+(j-.5)*.12,y,yerr=[y-ci[0],ci[1]-y],fmt='o',capsize=6,
                    color=colors[j],label=metric)
    ax.set_xticks(range(3), ['Owner film\n40 selected plays','NGS 2021','PFF 2022\nweeks 1–9'])
    ax.set(ylabel='Agreement (%) with game-bootstrap 95% CI', ylim=(0,105),
           title='Selected 120-second labeler: agreement is source dependent')
    ax.legend()
    fig.supxlabel('Film informed thresholds (optimistic). Charting under-records Prevent; precision is a lower bound.',
                  fontsize=12)
    save(fig,'label-ambiguity')

    fig, axes = plt.subplots(1,3,figsize=(19,6),layout='constrained')
    for ax, metric in zip(axes,['incomplete','gain_ge10','oob']):
        for j,(key,label) in enumerate([('Prevent_minus_inside','Prevent − same window'),
                                      ('inside_minus_outside','Window − outside')]):
            vals = [r['confounding']['2022–23'][o]['contrasts'][key][metric] for o in OFF]
            y = np.array([v['point'] for v in vals])*100
            ci = np.array([v['ci95'] for v in vals]).T*100
            ax.errorbar(np.arange(4)+(j-.5)*.15,y,yerr=[y-ci[0],ci[1]-y],fmt='o',capsize=5,
                        color=colors[j],label=label)
        ax.axhline(0,color='gray',lw=1)
        ax.set_xticks(range(4),OFF,rotation=25)
        ax.set(title={'incomplete': 'Incompletion', 'gain_ge10': 'Gain ≥ 10 yards', 'oob': 'Out of bounds'}[metric], ylabel='Difference (percentage points), 95% CI',xlabel='Offense call')
    fig.suptitle('2022–23: field-matched associations, conditional on the labels')
    axes[0].legend(fontsize=11); save(fig,'confounding')

    fig, axes = plt.subplots(1,3,figsize=(19,6),layout='constrained')
    for ax, metric in zip(axes,['P(incomplete)','P(sack)','P(gain ≥10 | play)']):
        for d,name in enumerate(DEF):
            cells = [v for v in r['posterior'] if v['metric']==metric and v['defense']==name]
            ax.scatter([v['mass'] for v in cells],[100*v['width90'] for v in cells],color=colors[d],label=name,s=70)
            for v in cells:
                if d==0:
                    ax.annotate(v['offense'], (v['mass'], 100*v['width90']), fontsize=11,
                                xytext=(4, -18) if v['offense'] == 'short' else (4, 3),
                                textcoords='offset points')
        ax.set(xscale='log',yscale='log',xlabel='Weighted training snaps (51–80 yards to goal)',
               ylabel='Posterior 90% CrI width (percentage points)',title=metric)
    axes[0].legend(fontsize=11); save(fig,'posterior-support')


def write_report(r: dict, out: Path) -> None:
    """Keep all displayed results sourced directly from the JSON payload."""
    def fmt(v, scale=1):
        if v['point'] is None:
            return 'unavailable'
        point = f"{v['point']*scale:.2f}"
        ci = v['ci95']
        return point + (f" [{ci[0]*scale:.2f}, {ci[1]*scale:.2f}]" if ci else '')

    t = r['train_support']
    lines = [
        '# Why is Prevent hard?', '',
        '**Question:** Can the weakest required defense action support an end-of-half controller?', '',
        (f"**Answer:** The shipped training cohort has only {t['prevent_total']:.0f} weighted Prevent snaps "
        f"({100*t['prevent_share']:.2f}%), with {t['prevent_zero_cells']} empty offense × field cells. "
        'Late-half behavior is already different among non-Prevent plays; the remaining Prevent contrast '
        'depends on the outcome and season. These descriptive contrasts cannot isolate a coverage effect.'), '',
        'Refs #36 and #77; run donor assumption #20. No model or shipped posterior is changed.', '',
        '## Method', '',
        ('- Support uses the soft offense × defense weights in the current scrimmage parquet. '
        'Season tables include all clean snaps; training support and outcomes use the kernel’s '
        'known-endpoint filter and training years. Cell mass is fractional likelihood support, '
        'not an independent-sample count. JSON also supplies Kish ESS; correlated soft labels '
        'and pooling mean neither quantity is posterior information.'),
        ('- Outcome groups: Prevent-labelled; known non-Prevent inside the label window; known '
        'non-Prevent outside it. Unknown Prevent flags are excluded. The window is the final '
        '120 seconds of Q2 from at least 35 yards out, or Q4 with defense leading from at least '
        '25 yards out. Outside controls retain these quarter, score and distance criteria and '
        'have more than 120 seconds remaining.'),
        ('- Within each offense call, standardize all groups to the Prevent field-position '
        'distribution in common 5-yard strata. Re-estimate that distribution in each bootstrap. '
        'Offense labels remain fractional. No matching on down, distance, score margin or team; '
        'this is a situational sensitivity analysis, not adjustment sufficient for causal inference.'),
        ('- Paired, season-stratified game-cluster bootstrap: 2,000 resamples, seed 36; percentile '
        '95% CIs. Discard a replicate only if a positive target stratum lacks comparison support. '
        'JSON reports defined draws and retained masses; sparse run/screen contrasts are exploratory. '
        'Uncertainty conditions on the labels and common-support selection.'),
        ('- Outcomes are snap-level indicators, raw PBP yards gained (including incompletions, '
        'sacks and turnovers), and weighted empirical yard quantiles. OOB uses the dataset flag '
        'on all snaps; live seconds uses observed durations, standardized to Prevent’s field '
        'mix among strata with live labels. Missing durations are excluded, never zero-filled '
        'in means. There are no live labels in 2021. Pooled live results therefore describe '
        'the available 2022–25 durations.'),
        ('- Posterior uncertainty uses the shipped 4,000 draws at the same broad midfield '
        'band (51–80 yards to goal) as the existing contraction figure. Gain-tail probability '
        'is conditional on the play mechanism and latent uncensored gain, unlike the observed '
        'all-snap gain indicator. Credible intervals condition on the model and labels.'), '',
        '## Support', '',
        '| Season | Snaps | Prevent mass (%) | Aggressive | Balanced man | Balanced zone |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for season, v in r['support'].items():
        mass = v['defense_mass']
        lines.append(f"| {season} | {v['snaps']:,} | {mass[0]:.0f} ({100*v['prevent_share']:.2f}%) | "
                     + ' | '.join(f'{x:.1f}' for x in mass[1:]) + ' |')
    lines += ['', f"Training: {t['snaps']:,} known-endpoint snaps. Weighted Prevent support:", '',
              '| Offense | ' + ' | '.join(BANDS) + ' | Total |',
              '| --- | ' + ' | '.join(['---:']*8) + ' |']
    for o, name in enumerate(OFF):
        lines.append('| ' + name + ' | ' + ' | '.join(f'{x:.1f}' for x in t['cells'][o][0])
                     + f" | {t['prevent_by_offense'][o]:.1f} |")
    lines += ['', ('Band labels are yards to goal. JSON contains every defense × offense × band '
              'for each season and the training cohort. Zero cells have no direct likelihood '
              'support; their predictions come entirely from ANOVA pooling and priors.'), '',
              '## Label ambiguity', '',
              ('Use the selected threshold-grid entry, not older legacy-rule summaries. '
              'Intervals below are the existing game-bootstrap intervals, not a new film review.'), '',
              '| Reference | TP / FP / FN | Precision %, 95% CI | Recall %, 95% CI |',
              '| --- | ---: | ---: | ---: |']
    for key in ['film', 'ngs_2021', 'pff_2022_weeks_1_9']:
        v = r['label_agreement']['metrics'][key]
        lines.append(f"| {key} | {v['tp']} / {v['fp']} / {v['fn']} | {fmt(v['precision'],100)} | {fmt(v['recall'],100)} |")
    lines += ['', ('Film: 40 owner-judged selected plays; thresholds were informed by these '
              'judgments, so agreement is optimistic. The sample is not representative prevalence '
              'validation. Charting under-records Prevent: measured precision against charting '
              'is a lower bound insofar as chart positives are correct. Provider recall is recall '
              'of that provider’s label, not all true Prevent.'), '',
              '## Situational comparisons', '',
              ('Differences below are percentage points [game-bootstrap 95% CI]. '
              'P − I compares Prevent to other defense inside the window; I − O compares '
              'non-Prevent inside to outside. Field mix is identical for all three groups.'), '',
              '| Cohort | Offense | OOB P − I | OOB I − O | Incomplete P − I | Gain ≥10 P − I |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for cohort in ['2021–25', '2022–23', '2024', '2025']:
        for off in ['short','deep']:
            c = r['confounding'][cohort][off]['contrasts']
            vals = [c['Prevent_minus_inside']['oob'],c['inside_minus_outside']['oob'],
                    c['Prevent_minus_inside']['incomplete'],c['Prevent_minus_inside']['gain_ge10']]
            lines.append(f"| {cohort} | {off} | " + ' | '.join(fmt(v,100) for v in vals) + ' |')
    lines += ['', ('In the training years, short-pass sideline behavior is stronger for '
              'non-Prevent inside the window than outside; Prevent itself reduces OOB relative '
              'to the inside control. The pooled Prevent/outside contrast therefore hides '
              'opposing associations. No defensible fraction of a causal “Prevent effect” '
              'can be assigned to offense tempo from these data.'), '',
              '### Outcome profiles', '',
              ('All values have game-bootstrap 95% CIs in results.json. The compact profiles '
              'below show point estimates: rates in %, quantiles and live means in yards and seconds. '
              'Run/screen are retained as exploratory profiles because their Prevent support is thin.'), '',
              '| Cohort | Call | Group | Mass | Inc / sack / INT / ≥10 / OOB (%) | Yards q10 / q25 / median / q75 / q90 | Live s |',
              '| --- | --- | --- | ---: | --- | --- | ---: |']
    for cohort in ['2021–25','2022–23','2024','2025']:
        for off in OFF:
            cell = r['confounding'][cohort][off]
            for j, group in enumerate(GROUPS):
                g = cell['groups'][group]
                rates = ' / '.join(f"{100*g[m]['point']:.1f}" for m in METRICS[:5])
                quant = ' / '.join(f"{g[m]['point']:.0f}" for m in METRICS[6:])
                live = g['live_seconds']['point']
                lines.append(f"| {cohort} | {off} | {group} | {cell['retained_weighted_mass'][j]:.1f} | "
                             f"{rates} | {quant} | {live:.2f} |")
    lines += ['', '## Posterior consequence', '',
              '| Call | Defense | Weighted support, midfield | Incompletion SD (pp) | 90% CrI width (pp) |',
              '| --- | --- | ---: | ---: | ---: |']
    for p in r['posterior']:
        if p['metric'] == 'P(incomplete)':
            lines.append(f"| {p['offense']} | {p['defense']} | {p['mass']:.1f} | {100*p['sd']:.2f} | {100*p['width90']:.2f} |")
    lines += ['', ('Cross-check: the existing contraction analysis reports short/Prevent '
              'incompletion contraction of 0.9211 versus 0.9844 for short/balanced-zone '
              '(one minus posterior SD / prior SD). The wider Prevent intervals here agree '
              'with that weaker contraction; contraction is a prior-relative measure and '
              'is not identical to absolute posterior width. See '
              '[contraction.png](../kernel/figures/contraction.png).'), '',
              '## Why Prevent is hard — poster text', '',
              f"- **Rare:** {t['prevent_total']:.0f} weighted training snaps; {t['prevent_zero_cells']} empty cells.",
              ('- **Subjective definition:** film agreement is 82.35% precision and 73.68% recall '
              'on 40 selected owner judgments, with threshold-selection optimism.'),
              ('- **Provider disagreement:** selected-rule precision is 22.88% against NGS 2021 '
              'and 15.98% against PFF 2022; under-charting makes those lower bounds under '
              'the chart-positive-correct assumption.'),
              ('- **Situational confounding:** training short non-Prevent OOB rises by 5.98 pp '
              '[3.86, 8.03] inside the window; Prevent versus the same-window control is '
              '−8.06 pp [−11.98, −4.00]. These are associations, not effects.'),
              ('- **Soft-label attenuation:** the existing synthetic recovery study recovers '
              'an incompletion contrast slope of 0.53 with soft labels versus 1.01 with known '
              'calls. That experiment excludes Prevent from its contrast and assumes conditional '
              'independence of labels and outcomes. It is a warning about the estimator, not '
              'a measured correction for real Prevent bias. Prevent defense flags here are '
              'binary; offense weights and other defense labels still mix evidence.'),
              (f"- **Runs rest on extrapolation:** only {t['prevent_by_offense'][0]:.0f} weighted training "
              'runs and 6 film-confirmed runs overall. The #20 light-box balanced-zone donor '
              'was the original structural assumption, not a validated run/Prevent effect. '
              'The shipped kernel uses ANOVA pooling rather than that legacy donor estimator.'), '',
              '## Reproduce and checks', '',
              '```sh', 'uv sync --locked',
              'OPENBLAS_NUM_THREADS=1 uv run --with matplotlib python scripts/kernel/prevent_difficulty.py',
              '```', '',
              ('Local read-only data paths may be symlinked into this worktree. No refit or '
              'NumPyro is needed. JSON stores input hashes and is deterministic. Figures '
              'are 240-dpi PNG plus vector PDF: [support](support.png), '
              '[label ambiguity](label-ambiguity.png), [confounding](confounding.png), '
              '[posterior support](posterior-support.png). The matching unit test reverses '
              'field composition while preserving conditional outcomes and checks that '
              'standardized paired differences vanish.'), '',
              ('The script asserts exact agreement with both saved held-out evaluation '
              'cohorts and all observed calibration rates. This reproduces the rounded '
              '2025 event rates in docs/kernel.md. No 2024/2025 thresholds are selected here.'), '',
              '## Limitations', '',
              ('Outcome-informed offense labels, imputed calls, provider drift, incomplete '
              'film coverage, residual situation selection and missing live labels remain. '
              'The current parquet differs from older detector snapshots: compare its '
              'support table to the saved grid’s season counts only as provenance, not an '
              'identity check. Bootstrap intervals omit label error and model misspecification; '
              'posterior intervals also omit uncertainty in the definition of Prevent. '
              'No new film review or controller sensitivity study is performed. The '
              'kernel’s OOB and duration components do not have a defense input, so their '
              'observed differences diagnose potential misspecification rather than '
              'demonstrating an estimated defense coefficient.')]
    (out / 'README.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
