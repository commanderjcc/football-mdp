from collections import Counter

import numpy as np
import pandas as pd
import pytest

from football_transition.core.rules import GameState, apply_outcome
from football_transition.kernel import data
from football_transition.kernel.conjugate import N_OOB_CLOCK, ConjugatePosterior, oob_clock_bucket
from football_transition.kernel.conjugate import fit as fit_conjugate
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
        oob_a=np.full((N_OOB_CLOCK, 4, data.N_BINS), 2.0),
        oob_b=np.full((N_OOB_CLOCK, 4, data.N_BINS), 8.0),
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


def test_oob_clock_bucket_boundaries():
    assert int(oob_clock_bucket(2, 119.9)) == 0
    assert int(oob_clock_bucket(2, 120.0)) == 2
    assert int(oob_clock_bucket(4, 119.9)) == 0
    assert int(oob_clock_bucket(4, 120.0)) == 1
    assert int(oob_clock_bucket(4, 300.0)) == 1
    assert int(oob_clock_bucket(4, 300.1)) == 2
    assert int(oob_clock_bucket(1, 60.0)) == 2
    assert int(oob_clock_bucket(3, 60.0)) == 2
    assert int(oob_clock_bucket(5, 60.0)) == 2


def test_sampler_oob_uses_clock_bucket():
    rng = np.random.default_rng(7)
    cells = random_cells(rng)
    cells["mech"][:] = [1.0, 0.0, 0.0, 0.0, 0.0]  # always play
    oob = np.zeros((N_OOB_CLOCK, 4, data.N_BINS))
    oob[0] = 1.0  # only under-2:00 Q2/Q4 goes out of bounds
    kernel = ScrimmageKernel(cells, random_conjugate(rng)).with_params(oob=oob)

    for quarter, seconds, expected in [(2, 90.0, True), (4, 90.0, True), (4, 180.0, False), (1, 90.0, False)]:
        state = GameState("A", "B", 50.0, quarter=quarter, seconds_remaining=seconds)
        outcomes = [kernel.sample(state, "short", "balanced_zone", rng)[0] for _ in range(30)]
        normal = [o for o in outcomes if o.event == "normal"]
        assert normal
        assert all(o.out_of_bounds is expected for o in normal)


def test_load_rejects_legacy_2d_conjugate(tmp_path):
    conj = random_conjugate(np.random.default_rng(3))
    payload = {k: getattr(conj, k) for k in conj.__dataclass_fields__}
    payload["oob_a"] = payload["oob_a"][0]
    payload["oob_b"] = payload["oob_b"][0]
    legacy_path = tmp_path / "conjugate_legacy.npz"
    np.savez_compressed(legacy_path, **payload)
    with pytest.raises(ValueError, match="Expected oob_a and oob_b shape"):
        ConjugatePosterior.load(legacy_path)


def test_conjugate_fit_oob_prior_on_unseen_clock_bucket():
    # Asymmetric observations in gain bin 9 (gain=5): run is 3/4 OOB, short is 0/2 OOB.
    df = pd.DataFrame({
        "mechanism": pd.Categorical(["play"] * 6 + ["incomplete"], categories=data.MECHANISMS),
        "event": ["normal"] * 6 + ["incomplete"],
        "gain_i": [5] * 6 + [0],
        "y": [50] * 7,
        "quarter": [1] * 6 + [2],
        "quarter_seconds_remaining": [500.0] * 6 + [60.0],
        "out_of_bounds": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "live_label_status": ["ok"] * 7,
        "live_seconds": [4.0] * 7,
        "p_run": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "p_screen": [0.0] * 7,
        "p_short": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "p_deep": [0.0] * 7,
    })
    post = fit_conjugate(df)
    assert post.oob_a.shape == (N_OOB_CLOCK, 4, data.N_BINS)
    assert np.all(post.oob_a > 0) and np.all(post.oob_b > 0)
    gb5 = int(data.gain_bin(np.array([5]))[0])
    # Pooled bin rate = (3 + 1) / (6 + 2) = 0.5; run prior = (20*0.5 + 3)/24, short = (20*0.5 + 0)/22.
    np.testing.assert_allclose(post.oob_a[0, 0, gb5], 20.0 * (13.0 / 24.0))
    np.testing.assert_allclose(post.oob_b[0, 0, gb5], 20.0 * (11.0 / 24.0))
    np.testing.assert_allclose(post.oob_a[0, 2, gb5], 20.0 * (10.0 / 22.0))
    np.testing.assert_allclose(post.oob_b[0, 2, gb5], 20.0 * (12.0 / 22.0))
