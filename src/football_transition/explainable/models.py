"""Transparent conditional distributions over discrete play mechanisms and gains.

The only predictors are the chosen broad action and distance to the opponent's
end zone. Down, distance to gain, score, clock, and post-snap annotations never
enter the design matrix. All fitting, including probability smoothing, uses the
training frame only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeClassifier

FEATURES = ("action", "yardline_100")
FAMILIES = ("prior", "zones", "tree", "spline")


def _inputs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing predictors: {sorted(missing)}")
    if frame["action"].isna().any():
        raise ValueError("action must be a nonmissing string")
    actions = frame["action"].astype(str).to_numpy()
    field = frame["yardline_100"].to_numpy(dtype=float)
    if not np.isfinite(field).all() or ((field < 0) | (field > 100)).any():
        raise ValueError("yardline_100 must contain finite values between 0 and 100")
    return actions, field


class DistributionModel:
    """Action-conditioned categorical transition probabilities.

    ``support`` is an optional action-to-target vocabulary defined by the data
    schema *before* observing held-out targets. Unsupported action/target pairs
    have exactly zero probability; supported labels receive positive smoothing
    even when absent from training. Unknown inference actions raise an error.

    Families share a training-only Dirichlet-smoothed action prior. ``zones``
    shrinks field-zone counts to that prior. ``tree`` chooses field thresholds on
    one subsample and estimates leaf counts on the other. ``spline`` is a
    multinomial logistic model with cubic B-spline field-position terms. Its
    probabilities are mixed with the action prior to cover rare unseen labels.
    """

    def __init__(self, family: str = "prior", config: dict[str, Any] | None = None) -> None:
        if family not in FAMILIES:
            raise ValueError(f"Unknown family {family!r}; choose from {FAMILIES}")
        self.family = family
        self.config = dict(config or {})
        self._validate_config()

    def _validate_config(self) -> None:
        if float(self.config.get("prior_strength", 1.0)) <= 0:
            raise ValueError("prior_strength must be positive")
        if float(self.config.get("strength", 100.0)) <= 0:
            raise ValueError("strength must be positive")
        if float(self.config.get("zone_width", 10.0)) <= 0:
            raise ValueError("zone_width must be positive")
        if not 0 < float(self.config.get("prior_weight", 0.01)) <= 1:
            raise ValueError("prior_weight must be in (0, 1]")
        if int(self.config.get("n_knots", 6)) < 2:
            raise ValueError("n_knots must be at least 2")
        if float(self.config.get("C", 0.1)) <= 0:
            raise ValueError("C must be positive")

    def fit(
        self, frame: pd.DataFrame, support: dict[str, list[str]] | None = None,
    ) -> DistributionModel:
        actions, field = _inputs(frame)
        if frame.empty:
            raise ValueError("Cannot fit an empty training frame")
        if "target" not in frame or frame["target"].isna().any():
            raise ValueError("Training requires nonmissing string target labels")
        targets = frame["target"].astype(str).to_numpy()
        if support is None:
            support = {a: sorted(set(targets[actions == a])) for a in sorted(set(actions))}
        else:
            support = {str(a): sorted(set(map(str, labels))) for a, labels in support.items()}
        if not support or any(not labels for labels in support.values()):
            raise ValueError("Every supported action needs at least one target label")
        if set(actions) - set(support):
            raise ValueError("Training actions are missing from the declared support")
        for action in set(actions):
            if set(targets[actions == action]) - set(support[action]):
                raise ValueError(f"Training targets outside declared support for {action!r}")
        self.support_ = support
        self.classes_ = np.array(sorted({t for values in support.values() for t in values}), dtype=object)
        lookup = {target: i for i, target in enumerate(self.classes_)}
        self.action_models_: dict[str, dict[str, Any]] = {}
        self.n_training_ = len(frame)
        self.features_ = list(FEATURES)
        for action, labels in support.items():
            mask = actions == action
            x = field[mask]
            label_index = {label: i for i, label in enumerate(labels)}
            y = np.array([label_index[t] for t in targets[mask]], dtype=int)
            counts = np.bincount(y, minlength=len(labels)).astype(float)
            alpha = float(self.config.get("prior_strength", 1.0))
            prior = (counts + alpha / len(labels)) / (len(y) + alpha)
            item: dict[str, Any] = {
                "labels": labels, "indices": np.array([lookup[t] for t in labels]),
                "counts": counts, "prior": prior, "n": len(y),
                "field_min": float(x.min()) if len(x) else None,
                "field_max": float(x.max()) if len(x) else None,
            }
            if self.family == "zones":
                width = float(self.config.get("zone_width", 10.0))
                zone_ids = self._zones(x, width)
                item["zones"] = {int(z): np.bincount(y[zone_ids == z], minlength=len(labels))
                                 for z in np.unique(zone_ids)}
            elif self.family == "tree" and len(y) >= 4 and len(np.unique(y)) > 1:
                rng = np.random.default_rng(int(self.config.get("seed", 42)))
                shuffled = rng.permutation(len(y))
                partition = shuffled[:len(y) // 2]
                calibration = shuffled[len(y) // 2:]
                tree = DecisionTreeClassifier(
                    criterion="log_loss", max_depth=int(self.config.get("max_depth", 3)),
                    min_samples_leaf=int(self.config.get("min_samples_leaf", 200)),
                    random_state=int(self.config.get("seed", 42)),
                )
                tree.fit(x[partition, None], y[partition])
                leaves = tree.apply(x[calibration, None])
                item["tree"] = tree
                item["leaves"] = {
                    int(leaf): np.bincount(y[calibration][leaves == leaf], minlength=len(labels))
                    for leaf in np.unique(leaves)
                }
                item["partition_n"] = len(partition)
                item["calibration_n"] = len(calibration)
            elif (self.family == "spline" and len(np.unique(y)) > 1
                  and len(np.unique(x)) > 1):
                knots = np.linspace(0, 100, int(self.config.get("n_knots", 6)))[:, None]
                spline = SplineTransformer(knots=knots, degree=3, include_bias=False,
                                           extrapolation="constant")
                design = spline.fit_transform(x[:, None])
                logistic = LogisticRegression(
                    C=float(self.config.get("C", 0.1)), solver="lbfgs",
                    max_iter=int(self.config.get("max_iter", 400)),
                    tol=float(self.config.get("tol", 1e-5)),
                )
                logistic.fit(design, y)
                item["spline"] = spline
                item["logistic"] = logistic
            self.action_models_[action] = item
        return self

    @staticmethod
    def _zones(x: np.ndarray, width: float) -> np.ndarray:
        # Keep the opponent's goal line in the same final zone as nearby spots.
        return np.floor(np.minimum(x, np.nextafter(100.0, 0)) / width).astype(int)

    def _require_fit(self) -> None:
        if not hasattr(self, "action_models_"):
            raise ValueError("Fit the model before predicting")

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self._require_fit()
        actions, field = _inputs(frame)
        unknown = set(actions) - set(self.action_models_)
        if unknown:
            raise ValueError(f"Unknown actions: {sorted(unknown)}; no supported evidence for inference")
        result = np.zeros((len(frame), len(self.classes_)), dtype=float)
        for action in np.unique(actions):
            positions = np.flatnonzero(actions == action)
            x = field[positions]
            item = self.action_models_[action]
            p = np.broadcast_to(item["prior"], (len(x), len(item["labels"]))).copy()
            strength = float(self.config.get("strength", 100.0))
            if self.family == "zones":
                zones = self._zones(x, float(self.config.get("zone_width", 10.0)))
                for zone in np.unique(zones):
                    counts = item["zones"].get(int(zone))
                    if counts is not None:
                        p[zones == zone] = (counts + strength * item["prior"]) / (counts.sum() + strength)
            elif self.family == "tree" and "tree" in item:
                leaves = item["tree"].apply(x[:, None])
                for leaf in np.unique(leaves):
                    counts = item["leaves"].get(int(leaf))
                    if counts is not None:
                        p[leaves == leaf] = (counts + strength * item["prior"]) / (counts.sum() + strength)
            elif self.family == "spline" and "logistic" in item:
                fitted = item["logistic"].predict_proba(item["spline"].transform(x[:, None]))
                weight = float(self.config.get("prior_weight", 0.01))
                p *= weight
                p[:, item["logistic"].classes_] += (1 - weight) * fitted
            result[np.ix_(positions, item["indices"])] = p
        return result

    def explain(self, action: str, yardline_100: float, top_n: int = 10) -> dict[str, Any]:
        """Return a JSON-ready explanation of the *actual* prediction calculation."""
        frame = pd.DataFrame({"action": [action], "yardline_100": [yardline_100]})
        probs = self.predict_proba(frame)[0]
        item = self.action_models_[action]
        indices = item["indices"]
        ranking = indices[np.argsort(probs[indices])[::-1]][:top_n]
        answer: dict[str, Any] = {
            "family": self.family, "action": action, "yardline_100": float(yardline_100),
            "predictors": self.features_, "training_plays_for_action": item["n"],
            "training_field_range": [item["field_min"], item["field_max"]],
            "outside_training_field_range": (
                item["field_min"] is None
                or not item["field_min"] <= yardline_100 <= item["field_max"]
            ),
            "top_outcomes": [{"target": str(self.classes_[i]), "probability": float(probs[i])}
                             for i in ranking],
            "action_prior_strength": float(self.config.get("prior_strength", 1.0)),
            "calculation": "Training action counts plus uniform Dirichlet pseudocounts.",
        }
        if self.family == "zones":
            width = float(self.config.get("zone_width", 10.0))
            zone = int(self._zones(np.array([yardline_100]), width)[0])
            counts = item["zones"].get(zone, np.zeros(len(indices)))
            answer.update({"zone_bounds": [zone * width, min(100.0, (zone + 1) * width)],
                           "local_count": int(counts.sum()),
                           "backoff_strength": float(self.config.get("strength", 100.0)),
                           "calculation": "(Zone counts + strength × action prior) / (zone count + strength)."})
        elif self.family == "tree" and "tree" in item:
            tree = item["tree"]
            x = np.array([[yardline_100]])
            leaf = int(tree.apply(x)[0])
            counts = item["leaves"].get(leaf, np.zeros(len(indices)))
            nodes = tree.decision_path(x).indices
            rules = []
            for node in nodes:
                threshold = float(tree.tree_.threshold[node])
                if tree.tree_.children_left[node] != tree.tree_.children_right[node]:
                    rules.append({"field_distance": "yardline_100", "threshold": threshold,
                                  "comparison": "<=" if yardline_100 <= threshold else ">"})
            answer.update({"field_rules": rules, "local_count": int(counts.sum()),
                           "partition_n": item["partition_n"], "calibration_n": item["calibration_n"],
                           "backoff_strength": float(self.config.get("strength", 100.0)),
                           "calculation": "Field thresholds fit on one half; other-half leaf counts "
                                          "shrunk to the training action prior."})
        elif self.family == "spline" and "logistic" in item:
            spline, logistic = item["spline"], item["logistic"]
            basis = spline.transform(np.array([[yardline_100]]))[0]
            learned = logistic.classes_
            reference = item["labels"][int(learned[0])]
            terms = []
            for local in learned:
                target = item["labels"][int(local)]
                if len(learned) == 2:
                    coeff = logistic.coef_[0] if local == learned[1] else np.zeros_like(basis)
                    intercept = float(logistic.intercept_[0]) if local == learned[1] else 0.0
                else:
                    row = int(np.flatnonzero(learned == local)[0])
                    coeff = logistic.coef_[row] - logistic.coef_[0]
                    intercept = float(logistic.intercept_[row] - logistic.intercept_[0])
                terms.append({"target": target, "reference_target": reference,
                              "intercept_log_odds": intercept,
                              "field_log_odds": float(basis @ coeff),
                              "log_odds": float(intercept + basis @ coeff)})
            answer.update({"log_odds_before_prior_mixture": terms,
                           "prior_weight": float(self.config.get("prior_weight", 0.01)),
                           "spline_knots": np.linspace(0, 100, int(self.config.get("n_knots", 6))).tolist(),
                           "calculation": "Cubic field-position basis contributes additively to outcome "
                                          "log odds; softmax probabilities are mixed with the action prior."})
        return answer


class ActionPortfolio:
    """Route each broad action to an already-fitted, separately selected model.

    Selection belongs to the validation protocol outside this class. No training
    or selection occurs during construction or prediction. All component models
    must use the same schema-declared global vocabulary.
    """

    family = "portfolio"

    def __init__(self, models: dict[str, Any]) -> None:
        if not models:
            raise ValueError("An action portfolio requires at least one model")
        self.models = dict(models)
        first = next(iter(models.values()))
        self.classes_ = np.asarray(first.classes_).copy()
        for action, model in models.items():
            if not np.array_equal(self.classes_, model.classes_):
                raise ValueError(f"Vocabulary differs for portfolio action {action!r}")
        self.features_ = list(FEATURES)
        self.config = {"selected_actions": {a: getattr(m, "family", type(m).__name__)
                                            for a, m in models.items()}}

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        actions, _ = _inputs(frame)
        unknown = set(actions) - set(self.models)
        if unknown:
            raise ValueError(f"Unknown portfolio actions: {sorted(unknown)}")
        p = np.zeros((len(frame), len(self.classes_)), dtype=float)
        for action in np.unique(actions):
            positions = np.flatnonzero(actions == action)
            p[positions] = self.models[action].predict_proba(frame.iloc[positions])
        return p

    def explain(self, action: str, yardline_100: float, top_n: int = 10) -> dict[str, Any]:
        if action not in self.models:
            raise ValueError(f"Unknown portfolio action: {action!r}")
        return {"family": self.family, "action": action,
                "selected_model": self.models[action].explain(action, yardline_100, top_n=top_n)}


class PhysicalModel:
    """Condition a fitted categorical model on legal field-position geometry.

    This shared conditioning rule applies identically to every candidate family.
    A supported gain bin must contain at least one physically feasible integer
    displacement. Touchdowns and safeties use exact scoring endpoints; misses and
    blocks retain their observed enforced endpoint convention rather than being
    incorrectly forced to zero. Try outcomes use the dataset's canonical zero
    displacement because they end their own phase.
    """

    def __init__(self, base: Any) -> None:
        self.base = base

    @property
    def classes_(self) -> np.ndarray:
        return self.base.classes_

    @property
    def family(self) -> str:
        return self.base.family

    @property
    def config(self) -> dict[str, Any]:
        return self.base.config

    @property
    def features_(self) -> list[str]:
        return list(FEATURES)

    def fit(self, frame: pd.DataFrame, support: dict[str, list[str]] | None = None) -> PhysicalModel:
        self.base.fit(frame, support=support)
        return self

    def allowed_mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Expose the precise deterministic support mask used for conditioning."""
        from football_transition.explainable.data import GAIN_EDGES, GAIN_LABELS

        actions, field = _inputs(frame)
        labels = {label: i for i, label in enumerate(GAIN_LABELS)}
        events, bin_indices = [], []
        for target in self.classes_:
            try:
                event, label = str(target).rsplit("|", 1)
                index = labels[label]
            except (ValueError, KeyError) as error:
                raise ValueError(f"Target does not follow the declared event/gain-bin schema: {target!r}") from error
            events.append(event)
            bin_indices.append(index)
        events = np.asarray(events, dtype=object)
        indices = np.asarray(bin_indices, dtype=int)
        edges = np.asarray(GAIN_EDGES)
        lower, upper = edges[indices], edges[indices + 1]
        # Integer gain bins are [lower, upper); infinite outer edges are safe.
        integer_lower = np.ceil(lower)
        integer_upper = np.ceil(upper) - 1
        # A non-scoring ball must remain strictly between the two goal lines.
        possible_lower = np.maximum(integer_lower[None, :], np.floor(field[:, None] - 100) + 1)
        possible_upper = np.minimum(integer_upper[None, :], np.ceil(field[:, None]) - 1)
        mask = possible_lower <= possible_upper
        zero_bin = (lower <= 0) & (0 < upper)
        incomplete = events == "incomplete"
        mask[:, incomplete] &= zero_bin[None, incomplete]
        phase_end = np.isin(events, ["kick_made", "two_point_success", "two_point_fail", "defensive_two_point"])
        mask[:, phase_end] = zero_bin[None, phase_end]
        for event, displacement in [("offense_td", field), ("defense_td", field - 100),
                                     ("safety", field - 100)]:
            selected = events == event
            endpoint = displacement[:, None]
            mask[:, selected] = ((lower[None, selected] <= endpoint)
                                  & (endpoint < upper[None, selected])
                                  & np.isclose(endpoint, np.round(endpoint)))
        tries = np.isin(actions, ["extra_point", "two_point_run", "two_point_pass"])
        mask[tries] = zero_bin[None, :]
        return mask

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        p = self.base.predict_proba(frame)
        p *= self.allowed_mask(frame)
        total = p.sum(axis=1, keepdims=True)
        if (total <= 0).any() or not np.isfinite(total).all():
            raise ValueError("No finite supported probability remains after physical conditioning")
        return p / total

    def explain(self, action: str, yardline_100: float, top_n: int = 10) -> dict[str, Any]:
        frame = pd.DataFrame({"action": [action], "yardline_100": [yardline_100]})
        unmasked = self.base.predict_proba(frame)[0]
        mask = self.allowed_mask(frame)[0]
        normalizer = float(unmasked[mask].sum())
        final = self.predict_proba(frame)[0]
        indices = np.flatnonzero(final > 0)
        ranking = indices[np.argsort(final[indices])[::-1]][:top_n]
        return {
            "family": self.family, "action": action, "yardline_100": float(yardline_100),
            "predictors": list(FEATURES),
            "physical_conditioning": {
                "removed_probability_mass": float(unmasked[~mask].sum()),
                "normalization_constant": normalizer,
                "calculation": "Set impossible event/gain-bin probabilities to zero, then divide "
                               "every surviving probability by normalization_constant.",
                "non_scoring_integer_gain_range": [int(np.floor(yardline_100 - 100) + 1),
                                                     int(np.ceil(yardline_100) - 1)],
            },
            "top_outcomes": [{"target": str(self.classes_[i]), "probability": float(final[i])}
                             for i in ranking],
            "unmasked_model": self.base.explain(action, yardline_100, top_n=top_n),
        }


class FactorizedModel:
    """Mechanistic chain rule: P(event | action, field) × P(gain | event, action, field).

    Mechanism probabilities pool evidence across gain bins, while each mechanism's
    displacement distribution is fit independently. Event is a generated latent
    step at inference: all possible events are integrated, rather than supplied
    as an observed predictor. The outer ``PhysicalModel`` supplies shared geometry.
    """

    def __init__(self, family: str = "zones", config: dict[str, Any] | None = None) -> None:
        self.component_family = family
        self.family = f"factorized_{family}"
        self.config = dict(config or {})
        self.event_model = DistributionModel(family, self.config)
        self.gain_model = DistributionModel(family, self.config)
        self.features_ = list(FEATURES)

    def fit(
        self, frame: pd.DataFrame, support: dict[str, list[str]] | None = None,
    ) -> FactorizedModel:
        actions, field = _inputs(frame)
        if "target" not in frame or frame["target"].isna().any():
            raise ValueError("Training requires nonmissing event|gain-bin targets")
        targets = frame["target"].astype(str).to_numpy()
        if support is None:
            support = {a: sorted(set(targets[actions == a])) for a in sorted(set(actions))}
        self.support_ = {str(a): sorted(set(map(str, values))) for a, values in support.items()}
        event_support: dict[str, list[str]] = {}
        gain_support: dict[str, list[str]] = {}
        self.action_event_bins_: dict[str, dict[str, list[str]]] = {}
        for action, labels in self.support_.items():
            by_event: dict[str, list[str]] = {}
            for label in labels:
                if "|" not in label:
                    raise ValueError("Factorized targets must have event|gain-bin form")
                event, gain = label.rsplit("|", 1)
                by_event.setdefault(event, []).append(gain)
            self.action_event_bins_[action] = {e: sorted(set(bins)) for e, bins in by_event.items()}
            event_support[action] = sorted(by_event)
            gain_support.update({f"{action}::{event}": bins
                                 for event, bins in self.action_event_bins_[action].items()})
        parsed = [target.rsplit("|", 1) for target in targets]
        if any(len(parts) != 2 for parts in parsed):
            raise ValueError("Factorized targets must have event|gain-bin form")
        events = np.array([parts[0] for parts in parsed], dtype=object)
        gains = np.array([parts[1] for parts in parsed], dtype=object)
        event_frame = pd.DataFrame({"action": actions, "yardline_100": field, "target": events})
        gain_frame = pd.DataFrame({"action": [f"{a}::{e}" for a, e in zip(actions, events, strict=True)],
                                   "yardline_100": field, "target": gains})
        # Validate the original joint support, including any restricted event/bin pairs.
        for action in set(actions):
            if action not in self.support_ or set(targets[actions == action]) - set(self.support_[action]):
                raise ValueError(f"Training targets outside declared support for {action!r}")
        self.event_model.fit(event_frame, support=event_support)
        self.gain_model.fit(gain_frame, support=gain_support)
        self.classes_ = np.array(sorted({t for values in self.support_.values() for t in values}), dtype=object)
        self._joint_index = {label: i for i, label in enumerate(self.classes_)}
        self._event_index = {event: i for i, event in enumerate(self.event_model.classes_)}
        self._gain_index = {gain: i for i, gain in enumerate(self.gain_model.classes_)}
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "classes_"):
            raise ValueError("Fit the model before predicting")
        actions, field = _inputs(frame)
        event_prob = self.event_model.predict_proba(frame)
        result = np.zeros((len(frame), len(self.classes_)), dtype=float)
        for action in np.unique(actions):
            positions = np.flatnonzero(actions == action)
            for event, bins in self.action_event_bins_[action].items():
                query = pd.DataFrame({"action": f"{action}::{event}", "yardline_100": field[positions]})
                conditional = self.gain_model.predict_proba(query)
                gain_indices = [self._gain_index[gain] for gain in bins]
                joint_indices = [self._joint_index[f"{event}|{gain}"] for gain in bins]
                result[np.ix_(positions, joint_indices)] = (
                    event_prob[positions, self._event_index[event], None] * conditional[:, gain_indices])
        return result

    def explain(self, action: str, yardline_100: float, top_n: int = 10) -> dict[str, Any]:
        frame = pd.DataFrame({"action": [action], "yardline_100": [yardline_100]})
        joint = self.predict_proba(frame)[0]
        event_prob = self.event_model.predict_proba(frame)[0]
        mechanisms = []
        for event, bins in self.action_event_bins_[action].items():
            key = f"{action}::{event}"
            query = pd.DataFrame({"action": [key], "yardline_100": [yardline_100]})
            conditional = self.gain_model.predict_proba(query)[0]
            mechanisms.append({
                "event": event, "probability": float(event_prob[self._event_index[event]]),
                "conditional_gain_probabilities": [
                    {"gain_bin": gain, "probability": float(conditional[self._gain_index[gain]])}
                    for gain in bins],
                "conditional_gain_model": self.gain_model.explain(key, yardline_100, top_n=top_n),
            })
        indices = np.flatnonzero(joint > 0)
        ranking = indices[np.argsort(joint[indices])[::-1]][:top_n]
        return {
            "family": self.family, "component_family": self.component_family,
            "action": action, "yardline_100": float(yardline_100), "predictors": list(FEATURES),
            "calculation": "Joint probability = mechanism probability × gain-bin probability "
                           "conditional on that mechanism; integrate over all mechanisms.",
            "event_model": self.event_model.explain(action, yardline_100, top_n=top_n),
            "mechanisms": mechanisms,
            "top_outcomes": [{"target": str(self.classes_[i]), "probability": float(joint[i])}
                             for i in ranking],
        }
