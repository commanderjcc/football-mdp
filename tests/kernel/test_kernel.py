from collections import Counter

import numpy as np
import pandas as pd
import pytest

from football_transition.core.rules import GameState, apply_outcome
from football_transition.kernel import data
from football_transition.kernel.conjugate import ConjugatePosterior
from football_transition.kernel.evaluate import target_cell_probs
from football_transition.kernel.sampler import ScrimmageKernel, rules_action


def random_cells(rng, draws=3):
    def dirichlet(*shape):
        return rng.dirichlet(np.ones(shape[-1]), size=shape[:-1])
    return {
        "mech": dirichlet(draws, 4, 4, data.N_BANDS, len(data.MECHANISMS)),
        "gain": dirichlet(draws, 4, 4, data.N_BANDS, data.N_BINS),
        "sack": dirichlet(draws, 4, 4, data.N_BANDS, data.SACK_BINS),
    }


def random_conjugate(rng):
    g = data.N_BINS + 3
    zones = len(data.TURNOVER_ZONES) + 1
    return ConjugatePosterior(
        oob_a=np.full((4, data.N_BINS), 2.0), oob_b=np.full((4, data.N_BINS), 8.0),
        time_mu=np.full((4, g), 1.5), time_kappa=np.full((4, g), 10.0),
        time_alpha=np.full((4, g), 10.0), time_beta=np.full((4, g), 1.0),
        turnover_alpha=rng.uniform(0.5, 2, (2, zones, 4, data.N_TURNOVER_BINS)),
        turnover_td_a=np.full((2, zones, 4), 1.0), turnover_td_b=np.full((2, zones, 4), 9.0),
    )


def all_targets(y):
    """Every distinct scored target at yardline y, as dataframe rows."""
    rows = [("play", "offense_td", y), ("play", "safety", y - 100), ("sack", "safety", y - 100),
            ("incomplete", "incomplete", 0), ("interception", "interception", 0), ("fumble_lost", "fumble_lost", 0)]
    for lo, hi in data.GAIN_BINS:
        if lo <= y - 1 and hi >= y - 99:
            rows.append(("play", "normal", max(lo, y - 99)))
        if hi <= 0 and lo <= 0 and hi >= y - 99:
            rows.append(("sack", "sack", max(lo, y - 99)))
    df = pd.DataFrame(rows, columns=["mechanism", "event", "gain_i"])
    df["mechanism"] = pd.Categorical(df["mechanism"], categories=data.MECHANISMS)
    df["y"] = y
    df["band"] = int(data.band_of(y))
    return df


@pytest.mark.parametrize("y", [1, 3, 9, 25, 50, 75, 89, 95, 99])
def test_target_probabilities_sum_to_one(y):
    cells = {k: v[0] for k, v in random_cells(np.random.default_rng(y)).items()}
    total = target_cell_probs(cells, all_targets(y)).sum(0)
    np.testing.assert_allclose(total, 1.0, atol=1e-9)


def test_sampler_outcomes_are_legal_for_rules():
    rng = np.random.default_rng(0)
    kernel = ScrimmageKernel(random_cells(rng), random_conjugate(rng))
    seen = Counter()
    for y in (0.5, 1, 2, 5, 30, 70, 95, 99, 99.5):
        state = GameState("A", "B", float(y), down=3, yards_to_go=float(min(7, y)), seconds_remaining=600.0)
        assert_scoring_consistent(kernel, state, rng)
        for call in ("run", "screen", "short", "deep"):
            for defense in ("prevent", "aggressive", "balanced_man", "balanced_zone"):
                for k in (kernel, kernel.draw(1, rng)):
                    for _ in range(20):
                        outcome, seconds = k.sample(state, call, defense, rng)
                        assert 0 < seconds <= 30
                        apply_outcome(state, rules_action(call, outcome), outcome, elapsed_seconds=seconds)
                        seen[outcome.event] += 1
    assert {"normal", "incomplete", "sack", "offense_td", "interception"} <= set(seen)


def test_live_seconds_respect_the_clock():
    rng = np.random.default_rng(1)
    kernel = ScrimmageKernel(random_cells(rng), random_conjugate(rng))
    state = GameState("A", "B", 50.0, seconds_remaining=2.0)
    assert all(kernel.sample(state, "deep", "aggressive", rng)[1] <= 2.0 for _ in range(200))


def assert_scoring_consistent(kernel, state, rng):
    """A TD gain reaches the goal exactly and a non-scoring endpoint stays on the field."""
    for _ in range(50):
        outcome, _ = kernel.sample(state, "deep", "balanced_zone", rng)
        if outcome.event == "offense_td":
            assert outcome.gain == state.yardline_100
        elif outcome.event in {"normal", "sack", "interception", "fumble_lost"}:
            assert 0 < state.yardline_100 - outcome.gain < 100
