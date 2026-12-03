"""Semi-supervised EM for the designed depth of a non-screen dropback."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit


@dataclass(frozen=True)
class Evidence:
    """Categorical observation and context per row. Code -1 omits a missing observation.

    Shape is the number of contexts and possible observations per context.
    Channels factor conditional on the call and their observed contexts.
    """

    name: str
    code: np.ndarray
    context: np.ndarray
    shape: tuple[int, int]


@dataclass(frozen=True)
class LatentPassDepth:
    coefficients: np.ndarray
    likelihoods: tuple[np.ndarray, ...]
    iterations: int
    converged: bool

    def predict(
        self, design: np.ndarray, evidence: tuple[Evidence, ...], anchors: np.ndarray,
        *, odds_multiplier: float = 1.0,
    ) -> np.ndarray:
        joint = _log_joint(design, evidence, self.coefficients, self.likelihoods, np.log(odds_multiplier))
        return np.where(np.isfinite(anchors), anchors, expit(joint[:, 1] - joint[:, 0]))


def _log_joint(design, evidence, coefficients, likelihoods, offset):
    logits = design @ coefficients + offset
    joint = np.column_stack((log_expit(-logits), log_expit(logits)))
    for channel, probabilities in zip(evidence, likelihoods, strict=True):
        observed = channel.code >= 0
        joint[observed] += np.log(probabilities[:, channel.context[observed], channel.code[observed]].T)
    return joint


def _fit_prior(design, deep, coefficients):
    def objective(beta):
        logits = design @ beta
        residual = expit(logits) - deep
        penalty = beta.copy()
        penalty[0] = 0  # intercept
        value = np.logaddexp(0, logits).sum() - deep @ logits + 0.5 * (penalty @ penalty)
        return value, design.T @ residual + penalty

    result = minimize(objective, coefficients, jac=True, method="L-BFGS-B", options={"ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Call-prior optimization failed: {result.message}")
    return result.x


def _fit_evidence(evidence, deep):
    probabilities = []
    for channel in evidence:
        observed = channel.code >= 0
        contexts, levels = channel.shape
        cells = channel.context[observed] * levels + channel.code[observed]
        counts = np.array([
            np.bincount(cells, weights=mass[observed], minlength=contexts * levels)
            for mass in (1 - deep, deep)
        ]).reshape(2, contexts, levels) + 1
        probabilities.append(counts / counts.sum(axis=-1, keepdims=True))
    return tuple(probabilities)


def fit_latent_pass_depth(
    design: np.ndarray, evidence: tuple[Evidence, ...], anchors: np.ndarray,
    *, max_iterations: int = 1000,
) -> LatentPassDepth:
    """Fit the logit prior on proxy anchors and hold it fixed during evidence EM."""
    known = np.isfinite(anchors)
    if set(anchors[known]) != {0, 1}:
        raise ValueError("Training requires both short and deep proxy anchors")
    beta = _fit_prior(design[known], anchors[known], np.zeros(design.shape[1]))
    deep = np.where(known, anchors, expit(design @ beta))
    previous = -np.inf
    for iteration in range(1, max_iterations + 1):
        likelihoods = _fit_evidence(evidence, deep)
        joint = _log_joint(design, evidence, beta, likelihoods, 0)
        score = (
            np.logaddexp(joint[~known, 0], joint[~known, 1]).sum()
            + joint[known, anchors[known].astype(int)].sum()
            + sum(np.log(probability).sum() for probability in likelihoods)
            - 0.5 * (beta[1:] @ beta[1:])
        )
        if abs(score - previous) < 1e-4:
            return LatentPassDepth(beta, likelihoods, iteration, True)
        deep = np.where(known, anchors, expit(joint[:, 1] - joint[:, 0]))
        previous = score
    return LatentPassDepth(beta, likelihoods, iteration, False)


def weighted_pass_rows(dropbacks: pd.DataFrame, *, probability: str = "p_deep") -> pd.DataFrame:
    """Expand eligible dropbacks into short/deep kernel rows that conserve play mass.

    Timed nonthrows use the timing label. Other rows use the selected probability.
    Keep joining/context columns supplied by the caller. Route known screens,
    RPOs and any other rows without a posterior before calling this function.
    """
    if {"offense_action", "weight"} & set(dropbacks.columns):
        raise ValueError("Dropbacks already have an action or weight column")
    p = dropbacks[probability].to_numpy(dtype=float, na_value=np.nan, copy=True)
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Each dropback requires a finite probability in [0, 1]")
    if "nonthrow_seconds" in dropbacks:
        timed = dropbacks.nonthrow_seconds.notna().to_numpy()
        labels = dropbacks.loc[timed, "nonthrow_label"]
        if not labels.isin(["short_pass", "deep_pass"]).all():
            raise ValueError("Each timed nonthrow requires a short_pass or deep_pass label")
        p[timed] = labels.eq("deep_pass").to_numpy(dtype=float)
    return pd.concat([
        dropbacks.assign(offense_action="short_pass", weight=1 - p),
        dropbacks.assign(offense_action="deep_pass", weight=p),
    ], ignore_index=True)
