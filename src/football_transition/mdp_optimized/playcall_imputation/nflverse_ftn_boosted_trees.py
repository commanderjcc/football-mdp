"""Probabilistic play-call labels from every-season nflverse and FTN fields with boosted trees.

Trained on BDB-labeled 2022 plays and applied to seasons without BDB charting. See
``reports/playcall-imputation/protocol.md`` for the input tiers and the leakage reasoning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from football_transition.core.presnap import defense_count, offense_counts
from football_transition.mdp_optimized.defensive_actions.situational_prevent import screen_prevent
from football_transition.mdp_optimized.offensive_actions import bdb_route_rules

PLAY_KEY = ["game_id", "play_id"]
DEFENSIVE_ACTIONS = ("prevent", "aggressive", "balanced_man", "balanced_zone")
OFFENSIVE_ACTIONS = bdb_route_rules.OFFENSIVE_ACTIONS
LEGACY_RUN_ACTIONS = {"interior_run": "run", "outside_run": "run"}
EXCLUDED_FLAGS = [
    "penalty", "play_deleted", "aborted_play", "qb_kneel", "qb_spike", "two_point_attempt",
    "extra_point_attempt", "kickoff_attempt", "punt_attempt", "field_goal_attempt",
]
PBP_FIELDS = [
    *PLAY_KEY, "season", "season_type", "week", "play_type", *EXCLUDED_FLAGS,
    "down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining", "score_differential", "goal_to_go",
    "shotgun", "no_huddle", "qb_dropback",
    "sack", "qb_scramble", "pass_attempt", "air_yards", "pass_length", "run_location", "run_gap",
]
PARTICIPATION_FIELDS = [
    "nflverse_game_id", "play_id", "offense_formation", "offense_personnel", "defense_personnel",
    "defenders_in_box", "number_of_pass_rushers", "defense_man_zone_type", "defense_coverage_type", "route",
]
FTN_FIELDS = [
    "nflverse_game_id", "nflverse_play_id", "is_play_action", "is_screen_pass", "is_rpo", "is_motion",
    "is_qb_sneak", "n_blitzers", "n_pass_rushers", "n_defense_box", "n_offense_backfield", "qb_location",
]

STATE = [
    "down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining", "score_differential", "goal_to_go",
    "shotgun", "no_huddle", "qb_dropback",
]
NGS_NUMERIC = ["off_rb", "off_te", "off_wr", "off_ol", "def_db", "box", "box_surplus", "ngs_rushers"]
NGS_CATEGORICAL = ["offense_formation", "man_zone", "coverage_type"]
FTN_NUMERIC = [
    "ftn_play_action", "ftn_screen", "ftn_rpo", "ftn_motion", "ftn_qb_sneak", "ftn_blitzers", "ftn_rushers",
    "ftn_box", "ftn_backfield",
]
FTN_CATEGORICAL = ["ftn_qb_location"]
OUTCOME_NUMERIC = ["sack", "qb_scramble", "pass_attempt", "air_yards"]
OUTCOME_CATEGORICAL = ["pass_length", "run_location", "run_gap", "target_route"]
COVERAGE_BLIND_TIER = "design_ftn_no_ngs_coverage"
TIERS: dict[str, tuple[list[str], list[str]]] = {
    "design": (STATE + NGS_NUMERIC, NGS_CATEGORICAL),
    "design_ftn": (STATE + NGS_NUMERIC + FTN_NUMERIC, NGS_CATEGORICAL + FTN_CATEGORICAL),
    COVERAGE_BLIND_TIER: (STATE + NGS_NUMERIC + FTN_NUMERIC, ["offense_formation", *FTN_CATEGORICAL]),
    "outcome_ftn": (
        STATE + NGS_NUMERIC + FTN_NUMERIC + OUTCOME_NUMERIC,
        NGS_CATEGORICAL + FTN_CATEGORICAL + OUTCOME_CATEGORICAL,
    ),
}
APPLIED_TIERS = ("design", "design_ftn", COVERAGE_BLIND_TIER)
ITERATION_GRID = (50, 100, 200, 400)
SETTINGS = {
    "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40, "l2_regularization": 1.0,
    "early_stopping": False, "random_state": 0,
}
EPSILON = 1e-15


def clean_snaps(pbp: pd.DataFrame) -> pd.Series:
    """Runs and passes without a penalty flag, kneel, spike, try, kick or deleted play."""
    return pbp.play_type.isin(["run", "pass"]) & ~pbp[EXCLUDED_FLAGS].eq(1).any(axis=1)


def _text(values: pd.Series) -> pd.Series:
    """Strip text and treat empty strings as missing."""
    text = values.astype("string").str.strip()
    return text.where(text.ne(""))


def every_season_fields(
    pbp: pd.DataFrame, participation: pd.DataFrame, ftn: pd.DataFrame | None,
) -> pd.DataFrame:
    """Harmonized every-season inputs for clean snaps, on 2022's availability footing.

    ``ftn`` is ``None`` for seasons without FTN charting, which leaves every FTN field missing.
    """
    plays = pbp.loc[clean_snaps(pbp), PBP_FIELDS].copy()
    ngs = participation[PARTICIPATION_FIELDS].rename(columns={"nflverse_game_id": "game_id"})
    plays = plays.merge(ngs, on=PLAY_KEY, how="left", validate="one_to_one")

    personnel = {value: offense_counts(value) for value in plays.offense_personnel.dropna().unique()}
    for name in ["off_rb", "off_te", "off_wr", "off_ol"]:
        plays[name] = plays.offense_personnel.map(
            {key: counts[name] if counts else np.nan for key, counts in personnel.items()}
        ).astype(float)
    plays["def_db"] = plays.defense_personnel.map(
        {value: defense_count(value) for value in plays.defense_personnel.dropna().unique()}
    ).astype(float)
    box = pd.to_numeric(plays.defenders_in_box, errors="coerce")
    plays["box"] = box.where(box.between(1, 11))
    plays["box_surplus"] = plays.box - plays.off_ol - plays.off_te
    # NGS supplies rushers on runs only from 2023, so keep them on dropbacks as in 2022.
    rushers = pd.to_numeric(plays.number_of_pass_rushers, errors="coerce")
    plays["ngs_rushers"] = rushers.where(plays.qb_dropback.eq(1))
    plays["offense_formation"] = _text(plays.offense_formation)
    plays["man_zone"] = _text(plays.defense_man_zone_type)
    plays["coverage_type"] = _text(plays.defense_coverage_type)
    plays["target_route"] = _text(plays.route)
    for name in ["pass_length", "run_location", "run_gap"]:
        plays[name] = _text(plays[name])

    ftn_columns = {
        "is_play_action": "ftn_play_action", "is_screen_pass": "ftn_screen", "is_rpo": "ftn_rpo",
        "is_motion": "ftn_motion", "is_qb_sneak": "ftn_qb_sneak", "n_blitzers": "ftn_blitzers",
        "n_pass_rushers": "ftn_rushers", "n_defense_box": "ftn_box", "n_offense_backfield": "ftn_backfield",
        "qb_location": "ftn_qb_location",
    }
    if ftn is not None:
        charted = ftn[FTN_FIELDS].rename(
            columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id", **ftn_columns},
        )
        plays = plays.merge(charted.assign(ftn_charted=True), on=PLAY_KEY, how="left", validate="one_to_one")
        plays["ftn_charted"] = plays.ftn_charted.eq(True)
    else:
        plays["ftn_charted"] = False
        for name in ftn_columns.values():
            plays[name] = np.nan
    for name in FTN_NUMERIC:
        plays[name] = pd.to_numeric(plays[name].astype("object"), errors="coerce").astype(float)
    plays["ftn_qb_location"] = _text(plays.ftn_qb_location)
    for name in STATE + OUTCOME_NUMERIC:
        plays[name] = pd.to_numeric(plays[name], errors="coerce").astype(float)
    return plays.reset_index(drop=True)


def vocabulary(frame: pd.DataFrame, tier: str) -> dict[str, list[str]]:
    """Categories seen in training rows. Unseen categories become missing at prediction time."""
    return {name: sorted(frame[name].dropna().unique().tolist()) for name in TIERS[tier][1]}


def encode(frame: pd.DataFrame, tier: str, categories: dict[str, list[str]]) -> pd.DataFrame:
    numeric, categorical = TIERS[tier]
    features = frame[numeric].astype(float).copy()
    for name in categorical:
        values = frame[name].astype("object")
        features[name] = pd.Categorical(values.where(values.isin(categories[name])), categories=categories[name])
    return features


def _model(iterations: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=iterations, categorical_features="from_dtype", **SETTINGS)


def _action_indices(labels: np.ndarray, classes: tuple[str, ...]) -> list[int]:
    aliases = LEGACY_RUN_ACTIONS if "run" in classes else {}
    return [classes.index(aliases.get(label, label)) for label in labels]


def _project_probabilities(raw: np.ndarray, order: list[int], n_classes: int) -> np.ndarray:
    out = np.zeros((len(raw), n_classes))
    for column, action in enumerate(order):
        out[:, action] += raw[:, column]
    return out


def probabilities(model: HistGradientBoostingClassifier, features: pd.DataFrame, classes: tuple[str, ...]) -> np.ndarray:
    """Return probabilities in action order, summing legacy run columns into `run`."""
    order = _action_indices(model.classes_, classes)
    return _project_probabilities(model.predict_proba(features), order, len(classes))


def apply_situational_prevent(fields: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
    """Give the portable Prevent label precedence and preserve unresolved rows as unknown."""
    prevent = screen_prevent(fields.assign(n_pass_rushers=fields.ftn_rushers))
    known_prevent = prevent.fillna(False).to_numpy(dtype=bool)
    known_other = (~prevent).fillna(False).to_numpy(dtype=bool)
    adjusted = np.full_like(probs, np.nan, dtype=float)
    adjusted[known_prevent] = [1.0, 0.0, 0.0, 0.0]
    other = probs[known_other, 1:]
    adjusted[known_other, 0] = 0
    adjusted[known_other, 1:] = other / other.sum(axis=1, keepdims=True)
    return adjusted


def grouped_probabilities(
    rows: pd.DataFrame, tier: str, iterations: int, classes: tuple[str, ...], *, folds: int = 5,
) -> np.ndarray:
    """Predict development games from fits that exclude each scored game."""
    probs = np.empty((len(rows), len(classes)))
    for train, test in GroupKFold(n_splits=folds).split(rows, groups=rows.game_id):
        training, validation = rows.iloc[train], rows.iloc[test]
        categories = vocabulary(training, tier)
        model = fit_imputer(encode(training, tier, categories), training.training_action, iterations)
        probs[test] = probabilities(model, encode(validation, tier, categories), classes)
    return probs


def log_losses(probs: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-play negative log probability of the observed action index."""
    return -np.log(np.clip(probs[np.arange(len(truth)), truth], EPSILON, 1.0))


def choose_iterations(
    features: pd.DataFrame, labels: pd.Series, games: pd.Series, classes: tuple[str, ...], *, folds: int = 5,
) -> tuple[int, dict[int, float]]:
    """Game-grouped cross-validated log loss for each grid size, from one staged fit per fold."""
    truth = np.asarray(_action_indices(labels.to_numpy(), classes))
    losses = {size: 0.0 for size in ITERATION_GRID}
    for train, test in GroupKFold(n_splits=folds).split(features, truth, games):
        model = _model(max(ITERATION_GRID)).fit(features.iloc[train], labels.iloc[train])
        order = _action_indices(model.classes_, classes)
        for stage, raw in enumerate(model.staged_predict_proba(features.iloc[test]), start=1):
            if stage in losses:
                probs = _project_probabilities(raw, order, len(classes))
                losses[stage] += float(log_losses(probs, truth[test]).sum())
    mean = {size: loss / len(features) for size, loss in losses.items()}
    return min(mean, key=lambda size: (mean[size], size)), mean


def fit_imputer(features: pd.DataFrame, labels: pd.Series, iterations: int) -> HistGradientBoostingClassifier:
    return _model(iterations).fit(features, labels)


def top_label_calibration(probs: np.ndarray, truth: np.ndarray, *, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error of the most likely action over equal-width confidence bins."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == truth
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        members = index == b
        if members.any():
            gap = abs(confidence[members].mean() - correct[members].mean())
            ece += members.mean() * gap
            table.append({
                "bin": [b / bins, (b + 1) / bins], "plays": int(members.sum()),
                "mean_confidence": float(confidence[members].mean()), "accuracy": float(correct[members].mean()),
            })
    return float(ece), table


def game_bootstrap(
    games: pd.Series, model_loss: np.ndarray, base_loss: np.ndarray, model_correct: np.ndarray,
    base_correct: np.ndarray, *, replicates: int, seed: int,
) -> dict:
    """Resample whole games; paired log-loss improvement and accuracy gain over the baseline."""
    per_game = pd.DataFrame({
        "game": games.to_numpy(), "n": 1, "model_loss": model_loss, "base_loss": base_loss,
        "model_correct": model_correct.astype(float), "base_correct": base_correct.astype(float),
    }).groupby("game").sum()
    totals = per_game.to_numpy()
    rng = np.random.default_rng(seed)
    draws = totals[rng.integers(0, len(totals), size=(replicates, len(totals)))].sum(axis=1)
    n = draws[:, 0]
    improvement = (draws[:, 2] - draws[:, 1]) / n
    gain = (draws[:, 3] - draws[:, 4]) / n
    return {
        "games": len(totals), "replicates": replicates, "seed": seed,
        "log_loss_improvement_ci95": np.quantile(improvement, [0.025, 0.975]).tolist(),
        "accuracy_gain_ci95": np.quantile(gain, [0.025, 0.975]).tolist(),
    }


def accepted(bootstrap: dict, ece: float, *, max_ece: float = 0.05) -> bool:
    """The protocol's decision rule: improvement interval above zero and top-label ECE at most ``max_ece``."""
    return bootstrap["log_loss_improvement_ci95"][0] > 0 and ece <= max_ece
