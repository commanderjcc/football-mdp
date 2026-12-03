"""Compare paired play-call probabilities on games excluded from fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.playcall_imputation import nflverse_ftn_boosted_trees as imputer

CELLS = tuple(f"{offense}/{defense}" for offense in imputer.OFFENSIVE_ACTIONS for defense in imputer.DEFENSIVE_ACTIONS)
PRIOR_COUNT = 20


def product(offense: np.ndarray, defense: np.ndarray) -> np.ndarray:
    """Joint probabilities in offense-major order."""
    return (offense[:, :, None] * defense[:, None, :]).reshape(len(offense), len(CELLS))


def matchup_weights(independent: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Shrink observed-to-expected development cell count ratios toward one."""
    observed = np.bincount(truth, minlength=len(CELLS))
    return (observed + PRIOR_COUNT) / (independent.sum(axis=0) + PRIOR_COUNT)


def reweight(independent: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weighted = independent * weights
    return weighted / weighted.sum(axis=1, keepdims=True)


def assess(
    games: pd.Series, truth: np.ndarray, predictions: dict[str, np.ndarray], *, replicates: int, seed: int,
) -> dict:
    """Resample the same whole games for joint losses and all 16 cell counts."""
    game_index, unique_games = pd.factorize(games, sort=True)
    draws = np.random.default_rng(seed).integers(len(unique_games), size=(replicates, len(unique_games)))
    sizes = np.bincount(game_index)
    sampled_sizes = sizes[draws].sum(axis=1)

    def summarize(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        per_game = np.zeros((len(unique_games), counts.shape[1]))
        np.add.at(per_game, game_index, counts)
        return per_game.sum(axis=0), per_game[draws].sum(axis=1)

    def cells(counts: np.ndarray) -> dict:
        point, sampled = summarize(counts)
        intervals = np.quantile(sampled, [0.025, 0.975], axis=0).T
        return {
            cell: {"count": float(count), "ci95": interval.tolist()}
            for cell, count, interval in zip(CELLS, point, intervals, strict=True)
        }

    result = {
        "plays": len(truth), "games": len(unique_games), "replicates": replicates, "seed": seed,
        "observed_cells": cells(np.eye(len(CELLS))[truth]), "models": {},
    }
    base_loss = imputer.log_losses(predictions["product"], truth)
    for name, probs in predictions.items():
        loss = imputer.log_losses(probs, truth)
        point, sampled = summarize(np.column_stack([loss, base_loss - loss]))
        intervals = np.quantile(sampled / sampled_sizes[:, None], [0.025, 0.975], axis=0).T
        result["models"][name] = {
            "log_loss": float(point[0] / len(truth)), "log_loss_ci95": intervals[0].tolist(),
            "improvement_over_product": float(point[1] / len(truth)), "improvement_ci95": intervals[1].tolist(),
            "expected_cells": cells(probs),
        }
    return result
