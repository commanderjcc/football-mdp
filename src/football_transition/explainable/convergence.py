"""Exact weighted aggregation and inspectable multinomial objective diagnostics.

The fitted function remains the original B-spline log-odds curve. Grouping identical
field/target observations changes neither likelihood, L2 strength nor parameterization.
"""
from __future__ import annotations

import copy
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from football_transition.explainable.models import DistributionModel, PhysicalModel

CONFIG = {"seed": 42, "n_knots": 11, "C": 10, "prior_weight": .01, "max_iter": 300, "tol": 1e-5}


def aggregate(frame: pd.DataFrame, labels: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frame.empty or set(frame.action) != {"dropback"}:
        raise ValueError("Require nonempty dropback-only training data")
    if frame.target.isna().any() or frame.yardline_100.isna().any():
        raise ValueError("Missing field/target")
    if not frame.yardline_100.between(0, 100).all():
        raise ValueError("Invalid physical field position")
    groups = frame.groupby(["yardline_100", "target"], sort=True, observed=True).size().reset_index(name="weight")
    lookup = {label: i for i, label in enumerate(labels)}
    return (groups.yardline_100.to_numpy(float), np.array([lookup[t] for t in groups.target]),
            groups.weight.to_numpy(float))


def objective_gradient(
    design: np.ndarray, targets: np.ndarray, weights: np.ndarray,
    coef: np.ndarray, intercept: np.ndarray, regularization_c: float,
) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """sklearn convention: mean multinomial NLL + ||W||²/(2*C*sum(weights)).

    Intercepts are unpenalized; no prior mixture or physical normalization enters
    the optimizer's objective. They are applied later for predictive evaluation.
    """
    logits = design@coef.T+intercept
    total = float(weights.sum())
    nll = float(np.dot(weights, logsumexp(logits, axis=1)-logits[np.arange(len(targets)), targets])/total)
    penalty = float((coef*coef).sum()/(2*regularization_c*total))
    residual = softmax(logits, axis=1)
    residual[np.arange(len(targets)), targets] -= 1
    residual *= (weights/total)[:, None]
    g_coef = residual.T@design+coef/(regularization_c*total)
    g_intercept = residual.sum(axis=0)
    return nll+penalty, g_coef, g_intercept, {"mean_train_nll": nll, "l2_penalty": penalty, "weight_sum": total}


def fitting_data(model: PhysicalModel, train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    item = model.base.action_models_["dropback"]
    field, local_y, weights = aggregate(train, item["labels"])
    fitted_classes = item["logistic"].classes_
    lookup = {int(c): i for i, c in enumerate(fitted_classes)}
    y = np.array([lookup[int(c)] for c in local_y])
    return item["spline"].transform(field[:, None]), y, weights


def diagnostics(model: PhysicalModel, train: pd.DataFrame) -> dict[str, Any]:
    design, y, weights = fitting_data(model, train)
    item = model.base.action_models_["dropback"]
    logistic = item["logistic"]
    value, g_w, g_b, parts = objective_gradient(design, y, weights, logistic.coef_, logistic.intercept_, logistic.C)
    augmented = np.column_stack([np.ones(len(design)), design])
    # Tiny feature-space SVD diagnoses the basis, not the gauge-singular full
    # multinomial Hessian. Class imbalance adds separate curvature variation.
    singular = np.linalg.svd(augmented*np.sqrt(weights/weights.sum())[:, None], compute_uv=False)
    field, _, _ = aggregate(train, item["labels"])
    counts = np.bincount(y, weights=weights, minlength=len(logistic.classes_))
    rank = int((singular > np.finfo(float).eps*max(augmented.shape)*singular.max()).sum())
    return {"objective": value, **parts,
            "gradient_inf": float(max(np.abs(g_w).max(), np.abs(g_b).max())),
            "coefficient_gradient_inf": float(np.abs(g_w).max()),
            "intercept_gradient_inf": float(np.abs(g_b).max()),
            "gradient_l2": float(np.sqrt((g_w*g_w).sum()+(g_b*g_b).sum())),
            "coefficient_l2": float(np.linalg.norm(logistic.coef_)),
            "iterations": int(logistic.n_iter_.max()), "call_max_iter": logistic.max_iter,
            "tol": logistic.tol, "solver": logistic.solver, "C": logistic.C,
            "observed_classes": len(logistic.classes_), "class_count_min": int(counts.min()),
            "class_count_max": int(counts.max()), "class_count_median": float(np.median(counts)),
            "unique_field_target_pairs": len(design), "training_plays": len(train),
            "field_support": [float(field.min()), float(field.max())],
            "weighted_augmented_design_singular_values": singular.tolist(),
            "weighted_augmented_design_rank": rank,
            "weighted_augmented_design_columns": augmented.shape[1],
            "weighted_augmented_design_condition": float(singular.max()/singular.min()) if rank == augmented.shape[1] else None,
            "coefficient_class_sum_max_abs": float(np.abs(logistic.coef_.sum(axis=0)).max()),
            "intercept_class_sum": float(logistic.intercept_.sum()),
            "identifiability": "Common intercept shift leaves softmax unchanged; design condition is not the full Hessian condition",
            "gradient_convention": "mean loss + ||W||²/(2*C*N), unpenalized intercept; before prior mixture/geometry"}


def fit_budget(
    train: pd.DataFrame, support: dict[str, list[str]], *, start: PhysicalModel | None = None,
    max_iter: int = 300,
) -> tuple[PhysicalModel, dict]:
    """Cold finite-budget fit, or explicitly warm-started same-objective continuation."""
    started = time.monotonic()
    if start is None:
        base = DistributionModel("prior", CONFIG).fit(train, support)
        base.family = "spline"
        model = PhysicalModel(base)
        item = base.action_models_["dropback"]
        field, y, weights = aggregate(train, item["labels"])
        spline = SplineTransformer(knots=np.linspace(0, 100, 11)[:, None], degree=3,
                                   include_bias=False, extrapolation="constant")
        x = spline.fit_transform(field[:, None])
        logistic = LogisticRegression(C=10, solver="lbfgs", max_iter=max_iter, tol=1e-5)
        item["spline"] = spline
    else:
        model = copy.deepcopy(start)
        item = model.base.action_models_["dropback"]
        field, y, weights = aggregate(train, item["labels"])
        x = item["spline"].transform(field[:, None])
        logistic = item["logistic"]
        logistic.set_params(warm_start=True, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        logistic.fit(x, y, sample_weight=weights)
    item["logistic"] = logistic
    model.base.config = {**model.base.config, "max_iter": max_iter}
    info = {"seconds": time.monotonic()-started,
            "warnings": [{"type": type(w.message).__name__, "message": str(w.message)} for w in caught],
            "hit_budget": bool((logistic.n_iter_ >= max_iter).any()),
            "diagnostics": diagnostics(model, train),
            "parameterization": "Original unscaled cubic B-spline + intercept; no regularization change",
            "fit_aggregation": "sum sample weights for exact identical (field_position,target) pairs",
            "initialization": "warm finite-budget coefficients; L-BFGS history reset" if start else "cold default zero coefficients",
            "max_iter_this_call": max_iter}
    return model, info


def probability_stability(a: PhysicalModel, b: PhysicalModel, frame: pd.DataFrame) -> dict:
    total = 0
    tv_sum = 0.0
    max_cell, max_tv = 0.0, 0.0
    by_event: dict[str, dict] = {}
    event_labels = np.array([str(t).split("|")[0] for t in a.classes_])
    if not np.array_equal(a.classes_, b.classes_):
        raise ValueError("Vocabulary mismatch")
    for start in range(0, len(frame), 1024):
        part = frame.iloc[start:start+1024]
        pa, pb = a.predict_proba(part), b.predict_proba(part)
        difference = np.abs(pa-pb)
        tv = .5*difference.sum(axis=1)
        max_cell = max(max_cell, float(difference.max()))
        max_tv = max(max_tv, float(tv.max()))
        tv_sum += float(tv.sum())
        total += len(part)
        for event in np.unique(event_labels):
            mask = event_labels == event
            delta = pb[:, mask].sum(axis=1)-pa[:, mask].sum(axis=1)
            info = by_event.setdefault(str(event), {"sum_abs": 0.0, "sum_signed": 0.0, "max_abs": 0.0})
            info["sum_abs"] += float(np.abs(delta).sum())
            info["sum_signed"] += float(delta.sum())
            info["max_abs"] = max(info["max_abs"], float(np.abs(delta).max()))
    return {"rows": total, "mean_total_variation": tv_sum/total, "max_total_variation": max_tv,
            "max_joint_cell_change": max_cell,
            "events": {e: {"mean_absolute_change": d["sum_abs"]/total, "mean_signed_change": d["sum_signed"]/total,
                           "max_absolute_change": d["max_abs"]} for e, d in by_event.items()}}
