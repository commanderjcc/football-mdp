import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.offensive_actions.latent_pass_depth import weighted_pass_rows
from football_transition.mdp_optimized.offensive_actions.nonthrow_pass_depth import (
    ScrambleRunDuration,
    fit_scramble_run_duration,
    label_nonthrows,
)


def test_nonthrow_sources_and_kernel_weights():
    rows = pd.DataFrame(
        [
            ("sack", 2.5, 1.0, 1.2, np.nan, 1, .1),
            ("scramble", np.nan, 2.2, 5.0, 4, 0, .8),
            ("sack", np.inf, 0, 2.2, np.nan, 0, .8),
            ("scramble", np.nan, np.nan, 5.0, 5, 0, .2),
            ("scramble", np.nan, np.nan, 3.9, 5, 0, .9),
            ("sack", np.nan, np.nan, 8.0, np.nan, 1, .3),
            ("scramble", np.nan, np.nan, 1.0, 5, 0, .7),
            ("scramble", np.nan, np.nan, 6.0, np.nan, 0, .6),
            ("throw", 2.0, 2.5, 3.0, np.nan, 0, .2),
        ],
        columns=["outcome", "tracked_seconds", "time_to_throw", "live_seconds", "rushing_yards",
                 "fumble", "p_deep"],
        index=[11, 21, 34, 42, 52, 65, 76, 87, 99],
    ).assign(defense_action="cover", p_deep_20=.15, lateral_rush=0)
    labels = label_nonthrows(rows, ScrambleRunDuration(1.0, .1))
    assert labels.timing_source.tolist() == [
        "bdb_event", "participation", "live_time", "live_time", "live_time", "prior", "prior", "prior",
    ]
    assert labels.nonthrow_seconds.tolist()[:5] == pytest.approx([2.5, 2.2, 2.2, 3.5, 2.4])
    assert labels.nonthrow_seconds.iloc[5:].isna().all()
    assert labels.nonthrow_label.tolist() == [
        "deep_pass", "short_pass", "short_pass", "deep_pass", "short_pass", "short_pass", "deep_pass", "deep_pass",
    ]

    kernel_input = rows.join(labels)
    kernel_input["nonthrow_label"] = kernel_input.nonthrow_label.astype("string")
    for probability, expected in (
        ("p_deep", [1, 0, 0, 1, 0, .3, .7, .6, .2]),
        ("p_deep_20", [1, 0, 0, 1, 0, .15, .15, .15, .15]),
    ):
        weighted = weighted_pass_rows(kernel_input, probability=probability)
        assert weighted.defense_action.eq("cover").all()
        deep = weighted.loc[weighted.offense_action.eq("deep_pass"), "weight"].to_numpy()
        short = weighted.loc[weighted.offense_action.eq("short_pass"), "weight"].to_numpy()
        assert deep == pytest.approx(expected)
        assert short + deep == pytest.approx(np.ones(len(rows)))


def test_scramble_run_fit_uses_valid_tracking_and_live_overlap():
    rows = pd.DataFrame({
        "outcome": ["scramble", "scramble", "scramble", "scramble", "scramble", "sack"],
        "rushing_yards": [-2, 5, 10, 7, 4, 12],
        "live_seconds": [4., 5., 6., 20., 2., 20.],
        "tracked_seconds": [3., 3., 3., 3., 3., 3.],
        "fumble": [0, 0, 0, 1, 0, 0],
        "lateral_rush": 0,
    })
    fit = fit_scramble_run_duration(rows)
    assert fit.intercept == pytest.approx(1)
    assert fit.seconds_per_yard == pytest.approx(.2)
    assert fit.seconds(rows).iloc[:3].tolist() == pytest.approx([1, 2, 3])


def test_missing_timing_requires_prior():
    rows = pd.DataFrame({
        "outcome": ["sack"],
        "tracked_seconds": [np.nan],
        "time_to_throw": [np.nan],
        "live_seconds": [np.nan],
        "rushing_yards": [np.nan],
        "fumble": [0],
        "lateral_rush": [0],
        "p_deep": pd.Series([pd.NA], dtype="Float64"),
    })
    with pytest.raises(ValueError, match="p_deep prior"):
        label_nonthrows(rows, ScrambleRunDuration(1.0, .1))


def test_known_calls_take_precedence_over_nonthrow_pass_depth():
    rows = pd.DataFrame({
        "outcome": ["sack", "scramble", "sack"],
        "offensive_action": ["screen", "screen", "run"],
        "tracked_seconds": [3.5, np.nan, 1.5],
        "time_to_throw": np.nan,
        "live_seconds": np.nan,
        "rushing_yards": np.nan,
        "fumble": 0,
        "lateral_rush": 0,
        "p_deep": np.nan,
    })

    labels = label_nonthrows(rows, ScrambleRunDuration(1.0, .1))

    assert labels.nonthrow_label.tolist() == ["screen", "screen", "run"]
    assert labels.timing_source.tolist() == ["bdb_event", "missing", "bdb_event"]
    assert labels.nonthrow_seconds.dropna().tolist() == [3.5, 1.5]


def test_lateral_after_scramble_drops_live_time():
    rows = pd.DataFrame({
        "outcome": ["scramble", "scramble"],
        "tracked_seconds": [np.nan, np.nan],
        "time_to_throw": [np.nan, np.nan],
        "live_seconds": [9.0, 9.0],
        "rushing_yards": [4, 4],
        "fumble": [0, 0],
        "lateral_rush": [1, 0],
        "p_deep": [.2, .2],
    })
    labels = label_nonthrows(rows, ScrambleRunDuration(1.0, .1))
    assert labels.timing_source.tolist() == ["prior", "live_time"]
    assert labels.nonthrow_label.tolist() == ["short_pass", "deep_pass"]
