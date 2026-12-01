"""Proper held-out scores and game-clustered uncertainty for transition kernels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def chronological_split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Freeze whole seasons, and reject accidentally overlapping game identifiers."""
    result = {
        "train": frame.loc[frame.season.between(2018, 2023)].reset_index(drop=True),
        "validation": frame.loc[frame.season.eq(2024)].reset_index(drop=True),
        "test": frame.loc[frame.season.eq(2025)].reset_index(drop=True),
    }
    if any(part.empty for part in result.values()):
        raise ValueError("Require nonempty train (2018–23), validation (2024), and test (2025)")
    seen: set[str] = set()
    for part in result.values():
        games = set(part.game_id)
        if seen & games:
            raise ValueError("Game identifiers overlap between chronological partitions")
        seen.update(games)
    return result


def evaluate(model: Any, frame: pd.DataFrame, batch_size: int = 1024) -> tuple[dict[str, Any], pd.DataFrame]:
    """Joint NLL is primary. Preserve every row, including rare held-out labels.

    Also score mechanism marginals and the gain-bin CDF (normalized ranked
    probability score, an ordinal proper score). The exact integer gain and
    timing completion are deliberately not represented as validated densities.
    """
    classes = list(map(str, model.classes_))
    lookup = {label: i for i, label in enumerate(classes)}
    missing = set(frame.target) - set(classes)
    if missing:
        raise ValueError(f"Held-out labels outside the predeclared schema: {sorted(missing)}")
    events = sorted({label.split("|")[0] for label in classes})
    bins = sorted({label.split("|")[1] for label in classes})
    event_lookup = {event: i for i, event in enumerate(events)}
    bin_lookup = {label: i for i, label in enumerate(bins)}
    event_projection = np.zeros((len(classes), len(events)))
    bin_projection = np.zeros((len(classes), len(bins)))
    for i, label in enumerate(classes):
        event, gain = label.split("|")
        event_projection[i, event_lookup[event]] = 1
        bin_projection[i, bin_lookup[gain]] = 1
    rows = []
    calibration: dict[str, list[dict[str, Any]]] = {event: [] for event in events}
    for start in range(0, len(frame), batch_size):
        part = frame.iloc[start:start + batch_size]
        p = model.predict_proba(part)
        if p.shape != (len(part), len(classes)) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Invalid predictive probability array")
        np.testing.assert_allclose(p.sum(axis=1), 1, rtol=1e-9, atol=1e-10)
        selected = np.array([lookup[label] for label in part.target])
        true_p = p[np.arange(len(part)), selected]
        # A zero held-out probability is a model/data contract failure, not a row to drop or clip.
        if (true_p <= 0).any():
            bad = part.loc[true_p <= 0, ["game_id", "play_id", "action", "target", "yardline_100"]]
            raise ValueError(f"Zero probability for held-out outcomes:\n{bad.head(20)}")
        ep, gp = p @ event_projection, p @ bin_projection
        event_y = np.array([event_lookup[event] for event in part.event])
        gain_y = np.array([bin_lookup[label] for label in part.gain_bin])
        event_p = ep[np.arange(len(part)), event_y]
        cdf = np.cumsum(gp, axis=1)[:, :-1]
        empirical_cdf = np.arange(len(bins) - 1)[None, :] >= gain_y[:, None]
        results = part[["game_id", "play_id", "action"]].copy()
        results["joint_nll"] = -np.log(true_p)
        results["event_nll"] = -np.log(event_p)
        results["joint_brier"] = (p * p).sum(axis=1) - 2 * true_p + 1
        results["event_brier"] = (ep * ep).sum(axis=1) - 2 * event_p + 1
        results["gain_rps"] = ((cdf - empirical_cdf) ** 2).mean(axis=1)
        rows.append(results)
        for event, j in event_lookup.items():
            ids = np.minimum((ep[:, j] * 10).astype(int), 9)
            for bucket in np.unique(ids):
                chosen = ids == bucket
                calibration[event].append({"bucket": int(bucket), "n": int(chosen.sum()),
                                           "predicted_sum": float(ep[chosen, j].sum()),
                                           "observed_sum": int((event_y[chosen] == j).sum())})
    scores = pd.concat(rows, ignore_index=True)
    metrics = {key: float(scores[key].mean()) for key in scores.columns[3:]}
    per_action = {}
    for action, part in scores.groupby("action", sort=True):
        per_action[str(action)] = {"n": len(part), **{key: float(part[key].mean())
                                                    for key in scores.columns[3:]}}
    reliability = {}
    for event, records in calibration.items():
        grouped = pd.DataFrame(records).groupby("bucket").sum()
        reliability[event] = [{"probability_interval": [float(b) / 10, float(b + 1) / 10],
                               "n": int(row.n), "predicted_rate": float(row.predicted_sum / row.n),
                               "observed_rate": float(row.observed_sum / row.n)}
                              for b, row in grouped.iterrows()]
    return {"n": len(scores), "games": int(scores.game_id.nunique()), **metrics,
            "per_action": per_action, "event_reliability": reliability}, scores


def paired_game_bootstrap(
    selected: pd.DataFrame, baseline: pd.DataFrame, *, seed: int = 42, replicates: int = 2000,
) -> dict[str, Any]:
    """Resample games, not dependent snaps; negative NLL differences favor selected."""
    keys = ["game_id", "play_id", "action"]
    merged = selected.merge(baseline, on=keys, suffixes=("_selected", "_baseline"),
                            validate="one_to_one")
    if len(merged) != len(selected) or len(merged) != len(baseline):
        raise ValueError("Paired bootstrap requires exactly the same scored plays")
    merged["difference"] = merged.joint_nll_selected - merged.joint_nll_baseline
    games = merged.groupby("game_id").difference.agg(["sum", "count"])
    sums, counts = games["sum"].to_numpy(), games["count"].to_numpy()
    rng = np.random.default_rng(seed)
    # Batches keep memory bounded for multi-year game-level comparisons.
    differences = []
    for start in range(0, replicates, 100):
        indices = rng.integers(0, len(games), size=(min(100, replicates - start), len(games)))
        differences.extend((sums[indices].sum(axis=1) / counts[indices].sum(axis=1)).tolist())
    return {"quantity": "selected_minus_action_prior_joint_nll", "unit": "nats/play",
            "point": float(merged.difference.mean()),
            "confidence_interval_95": np.quantile(differences, [0.025, 0.975]).tolist(),
            "resampling_unit": "game", "games": len(games), "replicates": replicates, "seed": seed}
