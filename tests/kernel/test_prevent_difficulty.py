"""Verify standardization and window boundaries for the poster diagnostic."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('difficulty', Path('scripts/kernel/prevent_difficulty.py'))
difficulty = importlib.util.module_from_spec(spec)
spec.loader.exec_module(difficulty)


def test_situation_boundaries():
    frame = pd.DataFrame({'quarter': [2, 2, 4, 4, 4], 'yardline_100': [35, 34, 25, 25, 25],
                          'score_differential': [0, 0, -1, 0, -1],
                          'half_seconds_remaining': [120, 120, 120, 120, 121]})
    eligible, inside = difficulty.situation(frame)
    assert eligible.tolist() == [True, False, True, False, True]
    assert inside.tolist() == [True, True, True, True, False]


def test_matched_distributions_remove_field_composition_and_keep_cluster_pairs():
    rows = []
    # Every game's three groups have identical conditional outcomes, but the
    # controls' field mix is reversed. Unstandardized gain differences are large.
    for game in range(8):
        for group in range(3):
            for yardline, n in [(40, 9 if group == 0 else 1), (70, 1 if group == 0 else 9)]:
                for _ in range(n):
                    rows.append({'game_id': str(game), 'season': 2023, 'quarter': 2,
                                 'yardline_100': yardline, 'score_differential': 0,
                                 'half_seconds_remaining': 50 if group < 2 else 200,
                                 'p_prevent': float(group == 0), 'label_ctx_prevent_call': group == 0,
                                 'mechanism': 'play', 'is_sack': False, 'is_interception': False,
                                 'yards_gained': 12 if yardline == 70 else 2,
                                 'out_of_bounds': yardline == 70, 'live_seconds': 5,
                                 **{p: .25 for p in difficulty.OFFENSE_WEIGHTS}})
    result = difficulty.compare(pd.DataFrame(rows), 30, 36)
    for off in result.values():
        for contrast in off['contrasts'].values():
            for metric in ['gain_ge10', 'oob', 'yards_q50', 'live_seconds']:
                assert np.isclose(contrast[metric]['point'], 0)
                assert np.allclose(contrast[metric]['ci95'], [0, 0])
                assert contrast[metric]['defined_draws'] == 30
