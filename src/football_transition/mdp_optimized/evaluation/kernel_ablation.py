"""Score per-play feature tables inside the explainable transition kernel.

See ``reports/kernel-ablation/protocol.md``. For each scrimmage action the base
kernel supplies ``p0(event|gain-bin | field)``. A feature vector ``z`` enters as
``p(k | field, z) ∝ p0(k | field) · exp(φ(z) · β_k)``. This is a ridge multinomial
with the kernel's log probability as a fixed offset. ``β = 0`` reproduces the
kernel, and field-illegal outcomes (``p0 = 0``) stay impossible.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from football_transition.explainable.data import action_support
from football_transition.explainable.evaluation import evaluate, paired_game_bootstrap
from football_transition.explainable.models import DistributionModel, PhysicalModel

KEYS = ("game_id", "play_id")
ACTIONS = ("run", "dropback")
PERMITTED_SEASONS = frozenset(range(2021, 2025))
BASE_COLUMNS = ("yardline_100",)


@dataclass(frozen=True)
class Protocol:
    fit_seasons: tuple[int, ...]
    holdout_season: int
    base_kernel: Mapping[str, Mapping[str, Any]]
    ridge_c: float
    max_iter: int
    replicates: int
    seed: int
    variants: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> Protocol:
        protocol = cls(
            fit_seasons=tuple(int(s) for s in spec["fit_seasons"]),
            holdout_season=int(spec["holdout_season"]),
            base_kernel={a: dict(spec["base_kernel"][a]) for a in ACTIONS},
            ridge_c=float(spec["offset_model"]["C"]),
            max_iter=int(spec["offset_model"]["max_iter"]),
            replicates=int(spec["bootstrap"]["replicates"]),
            seed=int(spec["bootstrap"]["seed"]),
            variants={str(name): tuple(map(str, terms)) for name, terms in spec["variants"].items()},
        )
        seasons = {*protocol.fit_seasons, protocol.holdout_season}
        if not seasons <= PERMITTED_SEASONS or protocol.holdout_season in protocol.fit_seasons:
            raise ValueError(f"Seasons must be disjoint and within {sorted(PERMITTED_SEASONS)}")
        if protocol.ridge_c <= 0:
            raise ValueError("offset_model.C must be positive")
        if "base" in protocol.variants or any(not terms for terms in protocol.variants.values()):
            raise ValueError("Variants need nonempty term lists; 'base' is reserved")
        return protocol

    @classmethod
    def load(cls, path: Path) -> Protocol:
        return cls.from_dict(json.loads(path.read_text()))


def cohort_support(action: str) -> list[str]:
    """The kernel's fixed support for an action, without penalty outcomes."""
    return [label for label in action_support(action) if not label.startswith("penalty|")]


def kernel_cohort(prepared: pd.DataFrame) -> pd.DataFrame:
    """Unflagged run/dropback plays from ``prepare_frame`` output."""
    seasons = set(prepared.season.unique())
    if not seasons <= PERMITTED_SEASONS:
        raise ValueError(f"Seasons outside {sorted(PERMITTED_SEASONS)}: {sorted(seasons - PERMITTED_SEASONS)}")
    keep = prepared.action.isin(ACTIONS) & ~prepared.penalty.astype(bool)
    cohort = prepared.loc[keep].reset_index(drop=True)
    if cohort.duplicated(list(KEYS)).any():
        raise ValueError("Cohort keys must be unique")
    return cohort


def _normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(game_id=frame.game_id.astype(str), play_id=frame.play_id.astype(float))


def attach_features(
    cohort: pd.DataFrame, tables: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join each feature table on game/play keys. Unmatched plays keep missing features."""
    merged = _normalize_keys(cohort)
    seen = set(merged.columns)
    coverage = {}
    for name, table in tables.items():
        missing = set(KEYS) - set(table.columns)
        if missing:
            raise ValueError(f"Feature table {name!r} lacks keys {sorted(missing)}")
        table = _normalize_keys(table)
        if table.duplicated(list(KEYS)).any():
            raise ValueError(f"Feature table {name!r} has duplicate game_id/play_id keys")
        columns = [c for c in table.columns if c not in KEYS]
        clash = seen & set(columns)
        if clash:
            raise ValueError(f"Feature table {name!r} repeats existing columns {sorted(clash)}")
        seen.update(columns)
        flagged = table.assign(_matched=True)
        merged = merged.merge(flagged, on=list(KEYS), how="left", validate="one_to_one")
        matched = merged.pop("_matched").notna()
        coverage[name] = {
            "columns": columns, "table_rows": len(table), "matched_cohort_rows": int(matched.sum()),
            "matched_by_season": {str(s): {"matched": int(m.sum()), "rows": len(m)}
                                  for s, m in matched.groupby(merged.season)},
            "nonmissing": {c: int(merged[c].notna().sum()) for c in columns},
        }
    return merged, coverage


class TermEncoder:
    """Training-only encoding of main effects and ``a:b`` interaction terms."""

    def __init__(self, terms: Sequence[str]) -> None:
        self.terms = [tuple(term.split(":")) for term in terms]
        self.columns = sorted({column for term in self.terms for column in term})

    def fit(self, frame: pd.DataFrame) -> TermEncoder:
        missing = set(self.columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Terms reference unknown columns {sorted(missing)}")
        self.specs_: dict[str, dict[str, Any]] = {}
        for column in self.columns:
            values = frame[column]
            if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
                numbers = values.astype(float)
                center = float(numbers.mean()) if numbers.notna().any() else 0.0
                scale = float(numbers.std(ddof=0)) if numbers.notna().sum() > 1 else 0.0
                self.specs_[column] = {"kind": "numeric", "center": center, "scale": scale or 1.0,
                                       "missing_indicator": bool(numbers.isna().any())}
            else:
                levels = sorted(values.astype("string").fillna("__missing__").unique())
                self.specs_[column] = {"kind": "categorical", "levels": levels}
        encoded = self._encode(frame)
        self.names_ = list(encoded)
        # Center every encoded column on its training mean. Without intercepts, a full one-hot block or
        # an uncentered indicator would span a constant and let β recalibrate the base kernel.
        self.means_ = np.array([encoded[name].mean() for name in self.names_]) if self.names_ else np.zeros(0)
        return self

    def _block(self, frame: pd.DataFrame, column: str) -> dict[str, np.ndarray]:
        spec = self.specs_[column]
        if spec["kind"] == "numeric":
            numbers = frame[column].astype(float).to_numpy()
            block = {column: np.nan_to_num((numbers - spec["center"]) / spec["scale"])}
            if spec["missing_indicator"]:
                block[f"{column}__missing"] = np.isnan(numbers).astype(float)
            return block
        values = frame[column].astype("string").fillna("__missing__").to_numpy()
        return {f"{column}={level}": (values == level).astype(float) for level in spec["levels"]}

    def _encode(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        blocks = {column: self._block(frame, column) for column in self.columns}
        encoded: dict[str, np.ndarray] = {}
        for term in self.terms:
            current = blocks[term[0]]
            for column in term[1:]:
                current = {f"{a}:{b}": x * y for a, x in current.items() for b, y in blocks[column].items()}
            encoded.update(current)
        return encoded

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        encoded = self._encode(frame)
        if not self.names_:
            return np.zeros((len(frame), 0))
        return np.column_stack([encoded[name] for name in self.names_]) - self.means_


def _log(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(p)


def offset_softmax(log_base: np.ndarray, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = log_base + x @ weights
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def fit_offset_multinomial(
    log_base: np.ndarray, x: np.ndarray, y: np.ndarray, *, c: float, max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimize summed NLL + ‖W‖²/(2C); ``log_base`` is -inf on impossible outcomes."""
    n, classes = log_base.shape
    if not np.isfinite(log_base[np.arange(n), y]).all():
        raise ValueError("Every training label needs positive base probability")
    rows = np.arange(n)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        weights = flat.reshape(x.shape[1], classes)
        logits = log_base + x @ weights
        normalizer = logsumexp(logits, axis=1)
        nll = float((normalizer - logits[rows, y]).sum())
        residual = np.exp(logits - normalizer[:, None])
        residual[rows, y] -= 1
        gradient = x.T @ residual + weights / c
        # Dividing by n leaves the optimum unchanged and keeps L-BFGS tolerances scale-free.
        return (nll + float((weights * weights).sum()) / (2 * c)) / n, gradient.ravel() / n

    result = minimize(objective, np.zeros(x.shape[1] * classes), jac=True, method="L-BFGS-B",
                      options={"maxiter": max_iter, "gtol": 1e-7})
    if not result.success:
        raise RuntimeError(f"Offset multinomial did not converge: {result.message}")
    return result.x.reshape(x.shape[1], classes), {"iterations": int(result.nit),
                                                   "objective_per_play": float(result.fun)}


class _Precomputed:
    """Adapter so #9's ``evaluate`` scores probabilities computed by the harness."""

    def __init__(self, classes: np.ndarray, probabilities: np.ndarray) -> None:
        self.classes_ = classes
        self._p = probabilities

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self._p[frame["_row"].to_numpy()]


def fit_base(train: pd.DataFrame, protocol: Protocol) -> dict[str, PhysicalModel]:
    models = {}
    for action in ACTIONS:
        spec = protocol.base_kernel[action]
        model = PhysicalModel(DistributionModel(spec["family"], spec.get("config")))
        models[action] = model.fit(train.loc[train.action.eq(action)], support={action: cohort_support(action)})
    return models


def _decision(interval: Sequence[float]) -> str:
    if interval[1] < 0:
        return "improves"
    if interval[0] > 0:
        return "worsens"
    return "inconclusive"


def _bootstrap(scores: pd.DataFrame, base: pd.DataFrame, protocol: Protocol) -> dict[str, Any]:
    result = paired_game_bootstrap(scores, base, seed=protocol.seed, replicates=protocol.replicates)
    return {"delta_joint_nll": result["point"], "ci95": result["confidence_interval_95"],
            "games": result["games"], "decision": _decision(result["confidence_interval_95"])}


def run_ablation(frame: pd.DataFrame, protocol: Protocol) -> dict[str, Any]:
    """Fit the base and every protocol variant on fit seasons; score the holdout season."""
    train = frame.loc[frame.season.isin(protocol.fit_seasons)].reset_index(drop=True)
    test = frame.loc[frame.season.eq(protocol.holdout_season)].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Fit and holdout seasons both need cohort rows")
    if set(train.game_id) & set(test.game_id):
        raise ValueError("Game identifiers overlap between fit and holdout")
    test = test.assign(_row=np.arange(len(test)))
    base = fit_base(train, protocol)
    classes = np.array(sorted({label for a in ACTIONS for label in base[a].classes_}), dtype=object)
    lookup = {label: i for i, label in enumerate(classes)}
    pieces = {}
    for action in ACTIONS:
        fit_rows = train.action.eq(action).to_numpy()
        test_rows = test.action.eq(action).to_numpy()
        model = base[action]
        index = {label: i for i, label in enumerate(model.classes_)}
        pieces[action] = {
            "fit_rows": fit_rows, "test_rows": test_rows,
            "columns": np.array([lookup[label] for label in model.classes_]),
            "fit_log": _log(model.predict_proba(train.loc[fit_rows])),
            "test_log": _log(model.predict_proba(test.loc[test_rows])),
            "y": np.array([index[label] for label in train.target[fit_rows]]),
        }
    results: dict[str, Any] = {"fit_plays": len(train), "fit_games": int(train.game_id.nunique()),
                               "holdout_plays": len(test), "holdout_games": int(test.game_id.nunique()),
                               "fit_actions": train.action.value_counts().to_dict(),
                               "holdout_actions": test.action.value_counts().to_dict(), "variants": {}}
    base_scores = None
    for name, terms in {"base": (), **protocol.variants}.items():
        probabilities = np.zeros((len(test), len(classes)))
        fitted: dict[str, Any] = {}
        encoded_columns: list[str] = []
        for action, piece in pieces.items():
            if not terms:
                p = np.exp(piece["test_log"])
            else:
                # Each action has its own coefficients, so its encoding (and centering) uses its own
                # training rows. Pooled means would leave a per-action constant that acts as an intercept.
                fit_frame = train.loc[piece["fit_rows"]]
                encoder = TermEncoder(terms).fit(fit_frame)
                weights, info = fit_offset_multinomial(piece["fit_log"], encoder.transform(fit_frame), piece["y"],
                                                       c=protocol.ridge_c, max_iter=protocol.max_iter)
                p = offset_softmax(piece["test_log"], encoder.transform(test.loc[piece["test_rows"]]), weights)
                fitted[action] = {**info, "coefficients": int(weights.size), "encoded_columns": encoder.names_}
                encoded_columns += [name for name in encoder.names_ if name not in encoded_columns]
            probabilities[np.ix_(piece["test_rows"], piece["columns"])] = p
        metrics, scores = evaluate(_Precomputed(classes, probabilities), test)
        metrics.pop("event_reliability")
        record: dict[str, Any] = {"terms": list(terms), "encoded_columns": encoded_columns,
                                  "offset_fit": fitted, **metrics}
        if base_scores is None:
            base_scores = scores
        else:
            record["vs_base"] = _bootstrap(scores, base_scores, protocol)
            record["vs_base_by_action"] = {
                action: _bootstrap(scores.loc[scores.action.eq(action)],
                                   base_scores.loc[base_scores.action.eq(action)], protocol)
                for action in ACTIONS
            }
        results["variants"][name] = record
    return results
