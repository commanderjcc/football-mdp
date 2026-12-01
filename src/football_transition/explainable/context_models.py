"""Small, transparent pre-snap extensions with an explicit field-only backoff."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from football_transition.explainable.models import DistributionModel
from football_transition.explainable.presnap import FEATURE_GROUPS


class ContextModel:
    """Hierarchical empirical tables or an honest shallow tree, shrunk to field-only.

    Only the explicitly declared feature groups are read. Hierarchy levels pool
    within broad physical field zones; the tree chooses a handful of thresholds.
    Both expose their exact counts, backoff weight, and selected physical inputs.
    """
    def __init__(self, family: str, groups: list[str], config: dict[str, Any] | None = None):
        if family not in {"hierarchy", "context_tree"} or set(groups)-set(FEATURE_GROUPS):
            raise ValueError("Unknown model family or physical feature group")
        self.family, self.groups, self.config = family, list(groups), dict(config or {})
        self.features_ = ["action", "yardline_100"]+[v for g in groups for v in FEATURE_GROUPS[g]]

    def _keys(self, frame: pd.DataFrame, group: str) -> list[tuple]:
        zone = np.floor(np.minimum(frame.yardline_100.to_numpy(), 99.999)/20).astype(int)
        if group == "formation":
            values = [frame.formation.to_numpy()]
        elif group == "personnel":
            values = [frame.off_rb.clip(0, 2).to_numpy(), frame.off_te.clip(0, 3).to_numpy(),
                      frame.def_db.clip(4, 6).to_numpy(), frame.off_ol.ge(6).to_numpy()]
        elif group == "box":
            values = [frame.box_surplus.clip(-2, 2).to_numpy(), frame.box_count.clip(5, 8).to_numpy()]
        else:
            values = [frame.formation.to_numpy(), frame.box_surplus.clip(-2, 2).to_numpy(),
                      (frame.off_te.ge(2)|frame.off_ol.ge(6)).to_numpy()]
        return list(zip(zone, *values, strict=True))

    def fit(self, frame: pd.DataFrame, support: dict[str, list[str]]) -> ContextModel:
        if not np.isfinite(frame[[f for f in self.features_ if f != "action"]].to_numpy(float)).all():
            raise ValueError("Context features require covered finite observations")
        self.base = DistributionModel("tree", {"max_depth": 5, "strength": 150,
                                               "min_samples_leaf": 100, "seed": 42}).fit(frame, support)
        self.classes_ = self.base.classes_
        lookup = {t: i for i, t in enumerate(self.classes_)}
        self.items = {}
        self.tree_features = [f for f in self.features_ if f != "action"]
        for action in sorted(frame.action.unique()):
            part = frame.loc[frame.action.eq(action)]
            y = np.array([lookup[t] for t in part.target])
            item: dict[str, Any] = {"n": len(part), "levels": []}
            if self.family == "hierarchy":
                for group in self.groups:
                    counts: dict[tuple, np.ndarray] = {}
                    for key, label in zip(self._keys(part, group), y, strict=True):
                        if key not in counts:
                            counts[key] = np.zeros(len(self.classes_))
                        counts[key][label] += 1
                    item["levels"].append((group, counts))
            else:
                # Entire games are disjoint between threshold selection and leaf estimation.
                games = np.array(sorted(part.game_id.unique()))
                rng = np.random.default_rng(int(self.config.get("seed", 42)))
                games = rng.permutation(games)
                choose = part.game_id.isin(games[:len(games)//2]).to_numpy()
                tree = DecisionTreeClassifier(criterion="log_loss", max_depth=int(self.config.get("max_depth", 4)),
                                              min_samples_leaf=500, random_state=42)
                tree.fit(part[self.tree_features].to_numpy()[choose], y[choose])
                leaves = tree.apply(part[self.tree_features].to_numpy()[~choose])
                item["tree"] = tree
                item["leaves"] = {int(leaf): np.bincount(y[~choose][leaves==leaf], minlength=len(self.classes_))
                                  for leaf in np.unique(leaves)}
                item["threshold_games"] = games[:len(games)//2].tolist()
                item["count_games"] = games[len(games)//2:].tolist()
            self.items[str(action)] = item
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        p = self.base.predict_proba(frame)
        strength = float(self.config.get("strength", 500))
        for action in frame.action.unique():
            ids = np.flatnonzero(frame.action.to_numpy() == action)
            part = frame.iloc[ids]
            item = self.items[str(action)]
            if self.family == "hierarchy":
                for group, table in item["levels"]:
                    grouped: dict[tuple, list[int]] = {}
                    for row, key in enumerate(self._keys(part, group)):
                        grouped.setdefault(key, []).append(row)
                    for key, rows in grouped.items():
                        if key not in table:
                            continue
                        counts = table[key]
                        positions = ids[rows]
                        p[positions] = (counts + strength*p[positions])/(counts.sum()+strength)
            else:
                leaves = item["tree"].apply(part[self.tree_features].to_numpy())
                for leaf in np.unique(leaves):
                    counts = item["leaves"].get(int(leaf))
                    if counts is not None:
                        positions = ids[leaves==leaf]
                        p[positions] = (counts+strength*p[positions])/(counts.sum()+strength)
        return p

    def explain(self, frame: pd.DataFrame) -> dict[str, Any]:
        if len(frame) != 1:
            raise ValueError("Explain one pre-snap configuration at a time")
        action, field = str(frame.action.iloc[0]), float(frame.yardline_100.iloc[0])
        item = self.items[action]
        answer = {"family": self.family, "features": self.features_, "strength": self.config.get("strength", 500),
                  "field_backoff": self.base.explain(action, field),
                  "calculation": "(local target counts + strength * preceding backoff probabilities)/(count+strength)",
                  "groups": self.groups}
        if self.family == "hierarchy":
            answer["levels"] = [{"group": g, "key": [v.item() if isinstance(v, np.generic) else v for v in self._keys(frame, g)[0]],
                                 "count": int(table.get(self._keys(frame, g)[0], np.array([0])).sum())}
                                for g, table in item["levels"]]
        else:
            x = frame[self.tree_features].to_numpy()
            tree = item["tree"]
            leaf = int(tree.apply(x)[0])
            answer["count"] = int(item["leaves"].get(leaf, np.array([0])).sum())
            answer["rules"] = [{"feature": self.tree_features[tree.tree_.feature[node]],
                                "threshold": float(tree.tree_.threshold[node]),
                                "comparison": "<=" if x[0, tree.tree_.feature[node]] <= tree.tree_.threshold[node] else ">"}
                               for node in tree.decision_path(x).indices if tree.tree_.feature[node] >= 0]
        return answer


class ContextPhysicalModel:
    """Use the original physical mask without misreporting contextual features."""
    def __init__(self, base: ContextModel):
        from football_transition.explainable.models import PhysicalModel
        self.base = base
        self.physical = PhysicalModel(base)
        self.features_ = base.features_

    @property
    def classes_(self) -> np.ndarray:
        return self.base.classes_

    def fit(self, frame: pd.DataFrame, support: dict[str, list[str]]) -> ContextPhysicalModel:
        self.base.fit(frame, support)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.physical.predict_proba(frame)

    def explain(self, frame: pd.DataFrame) -> dict[str, Any]:
        raw = self.base.predict_proba(frame)[0]
        mask = self.physical.allowed_mask(frame)[0]
        p = self.predict_proba(frame)[0]
        indices = np.argsort(p)[-8:][::-1]
        return {"context_calculation": self.base.explain(frame),
                "removed_impossible_mass": float(raw[~mask].sum()),
                "normalizer": float(raw[mask].sum()),
                "top_outcomes": [{"target": str(self.classes_[i]), "probability": float(p[i])} for i in indices]}
