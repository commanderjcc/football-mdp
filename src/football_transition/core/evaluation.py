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
