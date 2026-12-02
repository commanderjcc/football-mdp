"""Support gates, honest proper scores and separate v6 research selection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import load_model
from .data import ALLOWED, EVENTS, FIXED_ZERO
from .exact_yards import CLEAN_EVENTS, GRID, clean_joint, deterministic, legal_yards, scores
from .exact_yards_report import calibration, guard, paired
from .models import N_BINS, ZERO_BIN
from .support_repair import FIXED_ALPHA, KINDS, THRESHOLDS, RepairLaw
from .support_repair_research import DATA, PARENT, REPORT, validate
from .tracking import Run, digest, verify, write_json


def metrics(prediction, frame):
    result = scores(prediction, frame)
    p = prediction['pmf']; y = frame.exact_yards.to_numpy()
    for threshold in THRESHOLDS:
        prob = p[:, GRID >= threshold].sum(axis=1); observed = y >= threshold
        result['thresholds'][str(threshold)] = {'observed': int(observed.sum()),
                                               'forecast_count': float(prob.sum()),
                                               'brier': float(np.mean((prob - observed) ** 2))}
    logp = np.zeros_like(p); np.log(p, out=logp, where=p > 0)
    result['mean_entropy_nats'] = float(-(p * logp).sum(axis=1).mean())
    return result


def load(root, fold):
    meta = json.loads((root / REPORT / f'{fold["name"]}.json').read_text())
    directory = root / 'experiments' / meta['run_id']
    if verify(root, directory):
        raise ValueError('Support-repair forecast integrity failure')
    with np.load(directory / 'forecasts.npz') as stored:
        frame = pd.DataFrame({column: stored[f'assessment_{key}'] for column, key in
                              [('game_id', 'game'), ('play_id', 'play'), ('action', 'action'), ('event', 'event'),
                               ('exact_yards', 'truth'), ('yardline_100', 'field')]})
        predictions = {kind: {key: stored[f'assessment_{kind}_{key}'] for key in
                              ['pmf', 'observed_joint', 'interpolation', 'pool_backoff']} for kind in KINDS}
    return meta, frame, predictions


def full_support(root, meta):
    directory = root / 'experiments' / meta['parent_laws_run']
    if verify(root, directory):
        raise ValueError('Parent laws changed')
    laws = load_model(directory / 'laws.joblib'); kernel = laws['donor_exact'].kernel
    contexts = [(a, y) for a in ['run', 'dropback'] for y in range(1, 100)]
    frame = pd.concat([kernel.frame({'action': a, 'yardline_100': y}) for a, y in contexts], ignore_index=True)
    joint, _ = clean_joint(kernel.model.predict_joint(frame), frame)
    # The nonzero field-prior mixture component guarantees coarse support regardless of optional context.
    prior_weight = {a: float(kernel.model.weights[a][2]) for a in ['run', 'dropback']}
    if min(prior_weight.values()) <= 0:
        raise ValueError('No positive field-prior component to establish general coarse support')
    result = {}
    for kind, alpha in [('fixed_repair', FIXED_ALPHA), ('calibrated_repair', meta['alpha'])]:
        law = RepairLaw(laws['donor_exact'], laws['hierarchical'], alpha)
        cells = 0; yards = 0; illegal_checked = 0; minimum = 1.; joint_minimum = 1.
        for i, (action, y) in enumerate(contexts):
            for ei, event in enumerate(EVENTS):
                for b in range(N_BINS):
                    allowed = event in ALLOWED[action] and event in CLEAN_EVENTS
                    legal = (b == ZERO_BIN) if event in FIXED_ZERO else legal_yards(y, b).any()
                    if not allowed or not legal:
                        if joint[i, ei, b] != 0:
                            raise ValueError('Impossible mechanism/bin has nonzero probability')
                        illegal_checked += 1
                        continue
                    p, _ = law.conditional(action, y, event, b)
                    expected = legal_yards(y, b)
                    if event in FIXED_ZERO:
                        expected[:] = False; expected[int(deterministic(event, y)) + 100] = True
                    if (joint[i, ei, b] <= 0 or not np.isclose(p.sum(), 1, atol=1e-12)
                            or np.any(p[expected] <= 0) or np.any(p[~expected] != 0)):
                        raise ValueError('Legal support missing or impossible mass introduced')
                    cells += 1; yards += int(expected.sum())
                    minimum = min(minimum, float(p[expected].min()))
                    joint_minimum = min(joint_minimum, float(joint[i, ei, b] * p[expected].min()))
        result[kind] = {'passed': True, 'contexts': len(contexts), 'legal_cells': cells,
                         'feasible_integer_cell_values': yards, 'illegal_cells_checked': illegal_checked,
                         'minimum_conditional_probability': minimum, 'minimum_joint_probability': joint_minimum,
                         'positive_field_prior_weights': prior_weight,
                         'scope': 'Every integer field spot and legal clean action/event/bin; endpoint law '
                                  'ignores optional context. Positive field-prior component preserves coarse support.'}
    print('Full support verified', meta['fold']['name'], result['calibrated_repair']['legal_cells'], flush=True)
    return result


def zero_audit(root, frame, predictions):
    old = pd.read_csv(root / PARENT / 'zero-support-audit.csv')
    expected = set(zip(old.game_id, old.play_id, strict=True))
    baseline = predictions['donor_exact']['observed_joint'] == 0
    keys = set(zip(frame.loc[baseline, 'game_id'], frame.loc[baseline, 'play_id'], strict=True))
    if keys != expected:
        raise ValueError('Baseline zero-support comparison cases changed')
    any_zero = np.zeros(len(frame), dtype=bool)
    for p in predictions.values():
        any_zero |= p['observed_joint'] == 0
    rows = frame.loc[any_zero].copy()
    for kind, p in predictions.items():
        rows[kind + '_joint_mass'] = p['observed_joint'][any_zero]
        rows[kind + '_zero'] = p['observed_joint'][any_zero] == 0
    rows = rows.merge(old[['game_id', 'play_id', 'reason']], how='left', on=['game_id', 'play_id'], validate='one_to_one')
    rows['reason'] = rows.reason.fillna('new_zero_probability_failure_in_repair')
    return rows


def main():
    root = Path.cwd(); folder = root / REPORT
    if (folder / 'summary.json').exists():
        raise FileExistsError('Refusing to overwrite support-repair report')
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    protocol = json.loads((folder / 'protocol.json').read_text())
    validate(root, protocol, dataset)
    folds = [load(root, fold) for fold in protocol['folds']]
    frame = pd.concat([f for _, f, _ in folds], ignore_index=True)
    pred = {kind: {key: np.concatenate([p[kind][key] for _, _, p in folds]) for key in
                   ['pmf', 'observed_joint', 'interpolation', 'pool_backoff']} for kind in KINDS}
    cfg = {'protocol_sha256': digest(folder / 'protocol.json'), 'source_sha256': digest(Path(__file__)),
           'fold_runs': [m['run_id'] for m, _, _ in folds], 'seed': 42}
    with Run(root, name='support_repair_v6_report', dataset=dataset, config=cfg,
             splits={'folds': protocol['folds'], '2025': 'excluded'}, features=['action', 'yardline_100']) as run:
        support = {m['fold']['name']: full_support(root, m) for m, _, _ in folds}
        result = {'run_id': run.manifest['run_id'], 'rows': len(frame), 'metrics': {}, 'paired': {},
                  'folds': {}, 'repair_gates': {}, 'selected': None, 'alpha_by_fold': {},
                  'v5_decision_preserved': True, 'historical_files_preserved': len(protocol['preserved']),
                  'scope': 'Conditional clean observed exact-yard endpoints; retrospective pre2025 development.'}
        group = {}; pooled_calibration = {}
        for kind in KINDS:
            result['metrics'][kind] = metrics(pred[kind], frame)
            result['paired'][kind + '_vs_donor'] = paired(frame, pred[kind], pred['donor_exact'])
            pooled_calibration[kind] = calibration(pred[kind], frame)
            group[kind] = {}
            gf = frame.assign(field_bucket=(frame.yardline_100 // 10).astype(int))
            for columns in [['action'], ['action', 'event'], ['action', 'field_bucket']]:
                for key, idx in gf.groupby(columns, observed=True).indices.items():
                    name = '|'.join(map(str, key if isinstance(key, tuple) else (key,)))
                    pp = {k: v[idx] for k, v in pred[kind].items()}
                    group[kind][name] = {**metrics(pp, frame.iloc[idx]), 'calibration': calibration(pp, frame.iloc[idx]),
                                         'delta_vs_donor': paired(frame.iloc[idx], pp,
                                                                  {k: v[idx] for k, v in pred['donor_exact'].items()})}
        result['paired']['calibrated_vs_fixed'] = paired(frame, pred['calibrated_repair'], pred['fixed_repair'])
        result['paired']['calibrated_vs_hierarchy'] = paired(frame, pred['calibrated_repair'], pred['hierarchical_control'])
        for m, f, p in folds:
            name = m['fold']['name']
            result['alpha_by_fold'][name] = {'alpha': m['alpha'], 'bound_active': m['fit']['bound_active']}
            result['folds'][name] = {'metrics': {kind: metrics(p[kind], f) for kind in KINDS},
                                     'paired': {kind: paired(f, p[kind], p['donor_exact']) for kind in KINDS},
                                     'calibrated_vs_fixed': paired(f, p['calibrated_repair'], p['fixed_repair'])}
        for kind in ['fixed_repair', 'calibrated_repair']:
            failures = []
            if result['paired'][kind + '_vs_donor']['crps']['game_bootstrap_95_ci'][1] > .005:
                failures.append('pooled_crps_noninferiority')
            for m, f, p in folds:
                name = m['fold']['name']
                now = result['folds'][name]['metrics'][kind]
                base = result['folds'][name]['metrics']['donor_exact']
                if now['joint_nll_infinite'] or m['calibration_metrics'][kind]['joint_nll_infinite']:
                    failures.append(name + ':infinite_nll')
                if now['exact_yard_crps'] - base['exact_yard_crps'] > .005:
                    failures.append(name + ':fold_crps_noninferiority')
                failures += [name + ':brier:' + t for t in guard(now, base)]
                if not support[name][kind]['passed']:
                    failures.append(name + ':legal_support')
            result['repair_gates'][kind] = {'passes': not failures, 'failures': failures}
        c = result['paired']['calibrated_vs_fixed']['joint_nll']
        prefer_calibrated = (c is not None and c['game_bootstrap_95_ci'][1] < 0 and
                             all(item['calibrated_vs_fixed']['joint_nll']['mean'] < 0 for item in result['folds'].values()))
        result['calibrated_preference_gate'] = bool(prefer_calibrated)
        if result['repair_gates']['fixed_repair']['passes']:
            result['selected'] = 'fixed_repair'
        if result['repair_gates']['calibrated_repair']['passes'] and prefer_calibrated:
            result['selected'] = 'calibrated_repair'
        zeros = zero_audit(root, frame, pred)
        zeros.to_csv(folder / 'zero-support-audit.csv', index=False)
        result['zero_support_audit'] = {'baseline_cases': int((pred['donor_exact']['observed_joint'] == 0).sum()),
                                       'reasons': zeros.reason.value_counts().to_dict(),
                                       'zero_counts_by_law': {kind: int((p['observed_joint'] == 0).sum()) for kind, p in pred.items()}}
        write_json(folder / 'summary.json', result)
        write_json(folder / 'support-verification.json', support)
        write_json(folder / 'calibration.json', pooled_calibration)
        write_json(folder / 'group-calibration.json', group)
        for name in ['summary.json', 'support-verification.json', 'calibration.json', 'group-calibration.json',
                     'zero-support-audit.csv']:
            (run.path / name).write_bytes((folder / name).read_bytes()); run.artifact(run.path / name)
        run.log_metrics({'summary': result})
    validate(root, protocol, dataset)
    print('Selected', result['selected'], result['alpha_by_fold'], flush=True)
    for kind in KINDS:
        m = result['metrics'][kind]
        print(kind, m['joint_event_exact_yard_nll'], m['exact_yard_crps'], m['zero_observed_joint_mass'], flush=True)


if __name__ == '__main__':
    main()
