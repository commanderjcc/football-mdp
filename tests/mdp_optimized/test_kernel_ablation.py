import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.evaluation.kernel_ablation import (
    Protocol,
    TermEncoder,
    attach_features,
    fit_base,
    fit_offset_multinomial,
    kernel_cohort,
    offset_softmax,
    run_ablation,
)

SPEC = {
    "fit_seasons": [2021, 2022, 2023], "holdout_season": 2024,
    "base_kernel": {"run": {"family": "zones", "config": {"zone_width": 50, "strength": 20}},
                    "dropback": {"family": "zones", "config": {"zone_width": 50, "strength": 20}}},
    "offset_model": {"C": 1.0, "max_iter": 500}, "bootstrap": {"replicates": 200, "seed": 7},
    "variants": {"signal": ["signal"], "noise": ["noise"], "signal_x_field": ["signal", "signal:yardline_100"]},
}


def synthetic_cohort(seed: int = 0, games_per_season: int = 30, plays_per_game: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for season in (2021, 2022, 2023, 2024):
        for game in range(games_per_season):
            for play in range(plays_per_game):
                action = "run" if play % 2 else "dropback"
                signal = rng.normal()
                big = rng.random() < 1 / (1 + np.exp(-2 * signal))
                event, gain_bin = "normal", "b11" if big else "b05"
                if action == "dropback" and rng.random() < 0.3:
                    event, gain_bin = "incomplete", "b04"
                rows.append({"season": season, "game_id": f"{season}_{game:02d}", "play_id": float(play),
                             "action": action, "yardline_100": float(rng.integers(30, 90)), "event": event,
                             "gain_bin": gain_bin, "target": f"{event}|{gain_bin}", "penalty": False,
                             "signal": signal, "noise": rng.normal()})
    return pd.DataFrame(rows)


def test_protocol_rejects_2025_and_overlapping_seasons():
    with pytest.raises(ValueError, match="Seasons"):
        Protocol.from_dict({**SPEC, "holdout_season": 2025})
    with pytest.raises(ValueError, match="Seasons"):
        Protocol.from_dict({**SPEC, "fit_seasons": [2023, 2024]})
    with pytest.raises(ValueError, match="reserved"):
        Protocol.from_dict({**SPEC, "variants": {"base": ["signal"]}})


def test_cohort_keeps_unflagged_scrimmage_plays_only():
    prepared = pd.DataFrame({
        "season": 2024, "game_id": "g", "play_id": [1.0, 2.0, 3.0, 4.0, 5.0],
        "action": ["run", "dropback", "dropback", "punt", "kneel"],
        "penalty": [False, False, True, False, False],
    })
    assert kernel_cohort(prepared).play_id.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="Seasons outside"):
        kernel_cohort(prepared.assign(season=2025))


def test_attach_features_left_joins_and_rejects_ambiguous_tables():
    cohort = pd.DataFrame({"season": 2024, "game_id": ["g", "g"], "play_id": [1.0, 2.0]})
    table = pd.DataFrame({"game_id": ["g", "h"], "play_id": [1, 1], "wind": [10.0, 3.0]})
    merged, coverage = attach_features(cohort, {"weather": table})
    assert merged.wind.tolist()[0] == 10.0 and np.isnan(merged.wind.tolist()[1])
    assert coverage["weather"]["matched_cohort_rows"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        attach_features(cohort, {"weather": pd.concat([table, table])})
    with pytest.raises(ValueError, match="repeats"):
        attach_features(cohort, {"a": table, "b": table})
    with pytest.raises(ValueError, match="lacks keys"):
        attach_features(cohort, {"a": table.drop(columns="play_id")})


def test_encoder_uses_training_statistics_and_builds_interactions():
    train = pd.DataFrame({"wind": [0.0, 10.0, np.nan], "roof": ["outdoors", "dome", None]})
    encoder = TermEncoder(["wind", "roof", "roof:wind"]).fit(train)
    assert "wind__missing" in encoder.names_ and "roof=__missing__" in encoder.names_
    np.testing.assert_allclose(encoder.transform(train).mean(axis=0), 0, atol=1e-12)
    test = pd.DataFrame({"wind": [20.0, np.nan], "roof": ["retractable_open", "outdoors"]})
    # Undo the training-mean centering to check the raw encoding.
    x = pd.DataFrame(encoder.transform(test) + encoder.means_, columns=encoder.names_)
    assert x.wind.tolist() == [3.0, 0.0]  # (20 - 5) / 5, then missing at the training mean.
    assert x["wind__missing"].tolist() == [0.0, 1.0]
    assert x.filter(like="roof=").iloc[0].eq(0).all()  # Unseen level encodes as zeros.
    assert x["roof=outdoors:wind"].tolist() == [0.0, 0.0]
    assert x["roof=outdoors:wind__missing"].tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="unknown columns"):
        TermEncoder(["missing"]).fit(train)


def test_constant_categorical_cannot_recalibrate_the_base():
    n = 2000
    base = np.tile(np.log([0.5, 0.5]), (n, 1))
    y = (np.arange(n) % 5 == 0).astype(int)  # Base is miscalibrated: outcome 1 has rate 0.2.
    frame = pd.DataFrame({"roof": ["outdoors"] * n})
    encoder = TermEncoder(["roof"]).fit(frame)
    weights, _ = fit_offset_multinomial(base, encoder.transform(frame), y, c=1.0, max_iter=200)
    np.testing.assert_allclose(offset_softmax(base[:1], encoder.transform(frame.iloc[:1]), weights), [[0.5, 0.5]])


def test_feature_constant_within_each_action_leaves_the_kernel_unchanged():
    frame = synthetic_cohort(games_per_season=6).assign(side=lambda f: np.where(f.action.eq("run"), "a", "b"))
    protocol = Protocol.from_dict({**SPEC, "variants": {"side": ["side"]}})
    variants = run_ablation(frame, protocol)["variants"]
    assert variants["side"]["joint_nll"] == pytest.approx(variants["base"]["joint_nll"], abs=1e-12)


def test_offset_model_keeps_base_without_signal_and_respects_impossible_outcomes():
    rng = np.random.default_rng(1)
    n = 2000
    with np.errstate(divide="ignore"):
        row = np.log([0.5, 0.5, 0.0])  # Third outcome is field-illegal.
    base = np.tile(row, (n, 1))
    x = rng.normal(size=(n, 1))
    y = (rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 0]))).astype(int)
    weights, info = fit_offset_multinomial(base, x, y, c=1.0, max_iter=200)
    p = offset_softmax(base[:3], np.array([[-1.0], [0.0], [1.0]]), weights)
    assert info["iterations"] > 0
    assert np.all(p[:, 2] == 0)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p[0, 1] < 0.2 and p[2, 1] > 0.8
    np.testing.assert_allclose(p[1, :2], [0.5, 0.5], atol=0.05)
    null, _ = fit_offset_multinomial(base, np.zeros((n, 1)), y, c=1.0, max_iter=200)
    np.testing.assert_allclose(offset_softmax(base[:1], np.zeros((1, 1)), null), [[0.5, 0.5, 0.0]])
    with pytest.raises(ValueError, match="positive base probability"):
        fit_offset_multinomial(base, x, np.full(n, 2), c=1.0, max_iter=10)


def test_ablation_scores_every_variant_on_the_same_holdout():
    frame = synthetic_cohort()
    protocol = Protocol.from_dict(SPEC)
    result = run_ablation(frame, protocol)
    variants = result["variants"]
    assert list(variants) == ["base", "signal", "noise", "signal_x_field"]
    assert result["holdout_games"] == 30 and result["fit_games"] == 90
    # The base variant is exactly the refit kernel's held-out log loss.
    train = frame.loc[frame.season.lt(2024)]
    test = frame.loc[frame.season.eq(2024)]
    models = fit_base(train, protocol)
    nll = []
    for action, model in models.items():
        rows = test.loc[test.action.eq(action)]
        p = model.predict_proba(rows)
        index = [list(model.classes_).index(t) for t in rows.target]
        nll.extend(-np.log(p[np.arange(len(rows)), index]))
    assert variants["base"]["joint_nll"] == pytest.approx(np.mean(nll))
    assert variants["signal"]["vs_base"]["decision"] == "improves"
    assert variants["noise"]["vs_base"]["decision"] != "improves"
    assert variants["signal_x_field"]["encoded_columns"] == ["signal", "signal:yardline_100"]
    assert variants["signal"]["vs_base"]["games"] == variants["noise"]["vs_base"]["games"] == 30
    assert set(variants["signal"]["vs_base_by_action"]) == {"run", "dropback"}
    assert variants["signal"]["n"] == variants["base"]["n"] == len(test)
