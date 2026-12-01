"""Inspectable binned kernel with an explicitly separate exact-yard completion.

The statistically evaluated object is P(mechanism, gain bin | action, field).
Within-bin resampling is a transparent train-only completion for simulation,
not an independently validated exact-yard density or live-play timing model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.data import CONTROLLER_ACTIONS, GAIN_EDGES, GAIN_LABELS
from football_transition.explainable.mdp import TransitionOutcome
from football_transition.explainable.tracking import verify


def _coach_labels(action: str, event: str, label: str, field: float) -> tuple[str, str]:
    names = {
        "normal": ("Opponent receives kick" if action in {"punt", "kickoff"}
                   else "Non-scoring play without a lost possession"),
        "incomplete": "Incomplete pass", "sack": "Quarterback sacked",
        "interception": "Interception", "fumble_lost": "Lost fumble",
        "offense_td": "Acting-team touchdown", "defense_td": "Opponent touchdown",
        "safety": "Safety", "penalty": "Penalty requiring enforcement",
        "kick_made": "Made kick", "kick_missed": "Missed kick", "kick_blocked": "Blocked kick",
        "kick_recovered": "Kicking-team recovery", "two_point_success": "Two-point try successful",
        "two_point_fail": "Two-point try unsuccessful", "defensive_two_point": "Defensive two-point score",
    }
    if action in {"extra_point", "two_point_run", "two_point_pass"} or event == "kick_made":
        movement = "Phase ends; zero displacement is a bookkeeping convention"
    elif event == "offense_td":
        movement = f"Opponent goal-line endpoint ({field:g} net yards)"
    elif event in {"defense_td", "safety"}:
        movement = f"Own goal-line endpoint ({field - 100:g} net yards)"
    else:
        i = GAIN_LABELS.index(label)
        lower = max(math.floor(field - 100) + 1, math.ceil(max(-100, GAIN_EDGES[i])))
        upper = min(math.ceil(field) - 1, math.ceil(min(101, GAIN_EDGES[i + 1])) - 1)
        movement = f"{lower} net yard{'s' if lower != 1 else ''}" if lower == upper else f"{lower} to {upper} net yards"
    return names.get(event, event), movement


@dataclass(frozen=True)
class KernelSample:
    outcome: TransitionOutcome
    target: str
    source: dict[str, Any] | None
    gain_completion: str
    requires_external_rules: bool
    penalty_metadata: dict[str, Any] | None = None


class TransitionKernel:
    def __init__(self, model: Any, donors: pd.DataFrame) -> None:
        self.model = model
        self.classes_ = model.classes_
        self.donors = donors.reset_index(drop=True)
        self._groups = {key: np.asarray(indices) for key, indices in
                        self.donors.groupby(["action", "target"], observed=True).indices.items()}

    @classmethod
    def load(cls, root: Path, run_id: str) -> TransitionKernel:
        """Load a trusted local artifact only, after all registered hashes verify."""
        run_path = root.resolve() / "experiments/explainable" / run_id
        return cls._load_run(root, run_path)

    @classmethod
    def load_legacy(cls, root: Path, run_id: str) -> TransitionKernel:
        """Read an original explainable workspace without changing its artifacts.

        ``root`` must be the original explainable workspace or its exact archive,
        not a predictive workspace. Dataset and source hashes are verified there.
        """
        return cls._load_run(root, root.resolve() / "experiments" / run_id)

    @classmethod
    def _load_run(cls, root: Path, run_path: Path) -> TransitionKernel:
        errors = verify(root.resolve(), run_path)
        if errors:
            raise ValueError(f"Artifact integrity failure: {errors}")
        return cls(load_model(run_path / "model.joblib"), pd.read_parquet(run_path / "donors.parquet"))

    def distribution(self, action: str, yardline_100: float) -> pd.DataFrame:
        if action not in CONTROLLER_ACTIONS:
            raise ValueError(f"Not a selectable, modeled controller action: {action!r}")
        frame = pd.DataFrame({"action": [action], "yardline_100": [yardline_100]})
        p = self.model.predict_proba(frame)[0]
        records = []
        for target, probability in zip(self.classes_, p, strict=True):
            if probability <= 0:
                continue
            event, label = str(target).split("|")
            mechanism, movement = _coach_labels(action, event, label, yardline_100)
            records.append({"target": str(target), "event": event, "gain_bin": label,
                            "probability": float(probability), "mechanism": mechanism,
                            "field_movement": movement})
        return pd.DataFrame(records)

    def explain(self, action: str, yardline_100: float) -> dict[str, Any]:
        dist = self.distribution(action, yardline_100)
        local = self.donors.loc[self.donors.action.eq(action)
                                & self.donors.yardline_100.sub(yardline_100).abs().le(5)]
        return {
            "action": action, "yards_from_opponent_goal": yardline_100,
            "mechanism_probabilities": dist.groupby("event").probability.sum().to_dict(),
            "most_likely_joint_outcomes": dist.nlargest(8, "probability")[
                ["mechanism", "field_movement", "probability"]].to_dict("records"),
            "training_plays_within_five_yards": len(local),
            "training_plays_for_action": int(self.donors.action.eq(action).sum()),
            "calculation": self.model.explain(action, yardline_100),
            "limits": ["Observational broad-action model; unobserved intended calls are not identified.",
                       "No opponent call, team-strength adjustment, or live-play time prediction.",
                       "Exact gain completion is train-only resampling within the predicted gain bin.",
                       "Penalties and rare kick rules require explicit external adjudication."],
        }

    def sample(self, action: str, yardline_100: float, rng: np.random.Generator) -> KernelSample:
        dist = self.distribution(action, yardline_100)
        row = dist.iloc[int(rng.choice(len(dist), p=dist.probability.to_numpy()))]
        event, label, target = str(row.event), str(row.gain_bin), str(row.target)
        i = GAIN_LABELS.index(label)
        lower = max(math.floor(yardline_100 - 100) + 1, math.ceil(max(-100, GAIN_EDGES[i])))
        upper = min(math.ceil(yardline_100) - 1, math.ceil(min(101, GAIN_EDGES[i + 1])) - 1)
        forced_gain = None
        if action in {"extra_point", "two_point_run", "two_point_pass"} or event in {
            "incomplete", "kick_made", "two_point_success", "two_point_fail", "defensive_two_point"
        }:
            forced_gain = 0.0
        elif event == "offense_td":
            forced_gain = yardline_100
        elif event in {"defense_td", "safety"}:
            forced_gain = yardline_100 - 100
        indices = self._groups.get((action, target), np.array([], dtype=int))
        candidates = self.donors.iloc[indices]
        if forced_gain is None:
            candidates = candidates.loc[candidates.gain.between(lower, upper)]
        donor = None
        if len(candidates):
            # Conditioning within a narrow bin on nearby physical field position
            # preserves some observable return/clock-stop relationships.
            nearest = candidates.yardline_100.sub(yardline_100).abs()
            candidates = candidates.loc[nearest.eq(nearest.min())]
            donor = candidates.iloc[int(rng.integers(len(candidates)))]
            gain = float(donor.gain) if forced_gain is None else forced_gain
            completion = "empirical nearest-field training donor within joint target"
        elif forced_gain is not None:
            gain, completion = forced_gain, "deterministic phase/scoring endpoint; no observed donor"
        else:
            if lower > upper:
                raise ValueError(f"Physical support has no exact-yard completion for {target}")
            gain = float(rng.integers(lower, upper + 1))
            completion = "uniform feasible integer within bin; schema smoothing has no observed donor"
        # Never transfer down-based possession/first-down labels from a donor.
        changed = (event in {"interception", "fumble_lost"}
                   or action in {"punt", "kickoff"} and event not in {"kick_recovered", "offense_td", "defense_td"}
                   or action == "field_goal" and event in {"kick_missed", "kick_blocked"})
        if event in {"offense_td", "defense_td", "safety", "defensive_two_point"}:
            changed = False
        outcome = TransitionOutcome(event, gain,
                                    out_of_bounds=bool(donor.out_of_bounds) if donor is not None else False,
                                    possession_changed=changed)
        source = None if donor is None else {"season": int(donor.season), "game_id": str(donor.game_id),
                                              "play_id": float(donor.play_id)}
        penalty_metadata = None
        if donor is not None and bool(donor.get("penalty", False)):
            penalty_metadata = {"type": donor.get("penalty_type"), "side": donor.get("penalty_side"),
                                "yards": donor.get("penalty_yards"),
                                "automatic_first_down": donor.get("first_down_penalty")}
        return KernelSample(outcome=outcome, target=target, source=source, gain_completion=completion,
                            requires_external_rules=(event in {"penalty", "kick_recovered"}
                                                     or penalty_metadata is not None),
                            penalty_metadata=penalty_metadata)
