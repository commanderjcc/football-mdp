from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_transition.core.dataset import DEFENSE_WEIGHTS, OFFENSE_WEIGHTS, validate_weights

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/mdp_optimized"


@pytest.fixture
def build(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import build_core_dataset

    return build_core_dataset


def test_offense_weights_cover_run_screen_nonthrow_and_imputed_depth(build, monkeypatch):
    # Imputed classes: screen, short_pass, long_pass.
    monkeypatch.setattr(build, "impute_calls", lambda *_: np.tile([0.2, 0.6, 0.2], (4, 1)))
    rows = pd.DataFrame({
        "action": ["run", "pass", "pass", "pass"],
        "ftn_screen": [0.0, 1.0, np.nan, np.nan],
        "is_sack": [False, False, True, False],
        "is_scramble": [False, False, False, False],
        "latent_deep": [np.nan, np.nan, 1.0, np.nan],
        "depth_source": [None, None, "nonthrow_live_time", None],
    })
    weights = build.offense_weights(rows, pd.DataFrame())
    validate_weights(weights.assign(**dict.fromkeys(DEFENSE_WEIGHTS, 0.25)))
    assert weights.loc[0, OFFENSE_WEIGHTS].tolist() == [1, 0, 0, 0]
    assert weights.loc[1, OFFENSE_WEIGHTS].tolist() == [0, 1, 0, 0]
    assert weights.loc[2, OFFENSE_WEIGHTS].tolist() == [0, 0, 0, 1]
    # Missing screen flag uses the imputed screen mass and the imputed deep share of the throws.
    assert weights.loc[3, OFFENSE_WEIGHTS].tolist() == pytest.approx([0, 0.2, 0.6, 0.2])
    assert weights.offense_label_source.tolist() == [
        "designed_run", "ftn_screen", "nonthrow_live_time", "imputed_screen+imputed_depth",
    ]


def test_known_dropback_rpo_is_a_run_and_screen_flagged_sack_stays_a_screen(build, monkeypatch):
    monkeypatch.setattr(build, "impute_calls", lambda *_: np.tile([0.2, 0.6, 0.2], (3, 1)))
    rows = pd.DataFrame({
        "action": ["pass", "pass", "pass"],
        "ftn_screen": [np.nan, 1.0, 1.0],
        "is_sack": [False, True, False],
        "is_scramble": [False, False, False],
        "latent_deep": [np.nan, 1.0, np.nan],
        "depth_source": [None, "nonthrow_live_time", None],
        "label_ctx_known_dropback_rpo": [True, False, True],
    })
    weights = build.offense_weights(rows, pd.DataFrame())
    # The RPO has run mass even with a screen flag. The screen-flagged sack ignores its deep timing.
    assert weights.loc[0, OFFENSE_WEIGHTS].tolist() == [1, 0, 0, 0]
    assert weights.loc[1, OFFENSE_WEIGHTS].tolist() == [0, 1, 0, 0]
    assert weights.loc[2, OFFENSE_WEIGHTS].tolist() == [1, 0, 0, 0]


def test_defense_tiers_are_coverage_blind_for_2023_and_2024(build):
    fields = pd.DataFrame({
        "season": [2021, 2022, 2023, 2024, 2024, 2025, 2022],
        "ftn_charted": [False, True, True, True, False, False, True],
        "coverage_type": ["cover_3", "cover_3", "cover_3", "cover_3", "cover_3", None, None],
    })
    blind = build.imputer.COVERAGE_BLIND_TIER
    tiers = build.tier_masks(fields, "defensive_action")
    assert tiers[blind].tolist() == [False, False, True, True, False, False, True]
    assert tiers["design_ftn"].tolist() == [False, True, False, False, False, False, False]
    assert tiers["design"].tolist() == [True, False, False, False, True, True, False]
    # Offense never drops NGS coverage.
    assert set(build.tier_masks(fields, "offensive_action")) == {"design", "design_ftn"}


def test_defense_weights_give_all_mass_to_prevent_and_keep_chart_labels(build, monkeypatch):
    monkeypatch.setattr(build, "impute_calls", lambda *_: np.tile([0.5, 0.25, 0.25], (3, 1)))
    monkeypatch.setattr(build, "detect_prevent", lambda rows: pd.Series([True, False, False]))
    rows = pd.DataFrame({
        "defensive_action": [None, "balanced_man", None],
        "on_line": [np.nan, np.nan, np.nan],
    })
    weights = build.defense_weights(rows, pd.DataFrame())
    assert weights[DEFENSE_WEIGHTS].to_numpy().tolist() == [
        [1, 0, 0, 0], [0, 0, 1, 0], [0, 0.5, 0.25, 0.25],
    ]
    assert weights.defense_label_source.tolist() == [
        "situational_portable", "bdb_chart_or_tracking", "imputed_nonprevent",
    ]


def test_impute_calls_ignores_a_label_already_merged_into_the_fields(build, monkeypatch):
    fields = pd.DataFrame({
        "game_id": ["g"], "play_id": [1], "season": [2022], "week": [1], "defensive_action": ["aggressive"],
    })
    chart = fields[["game_id", "play_id", "defensive_action"]]
    # The one-class training set must fail with the class error, not a duplicate-column KeyError.
    with pytest.raises(ValueError, match="Missing BDB development classes"):
        build.impute_calls(fields, chart, "defensive_action", ("aggressive", "balanced_man"))


def test_markdown_table_renders_records(build):
    assert build.markdown_table(["a", "b"], [(1, "x")]).splitlines() == ["| a | b |", "| --- | --- |", "| 1 | x |"]
