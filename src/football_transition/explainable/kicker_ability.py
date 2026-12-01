"""Historical, game-start kicker offsets conditional on caller-supplied actor identity."""
from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from football_transition.explainable.field_goal import MonotoneFieldGoal
from football_transition.explainable.tracking import digest, register_dataset, write_json

SCHEMA = {
    "version": 1,
    "actor_contract": "Only apply kicker ability when caller supplies intended_kicker_player_id before attempt; raw realized ID is not automatically known",
    "target": "P(make|clean unblocked ordinary FG, supplied intended kicker); not unconditional score probability or joint transition",
    "distance": "original monotone four-ramp curve of pre-snap yardline_100, fixed within fold, L2=1",
    "offset": "MAP log-odds offset with Normal(0,1/precision) prior; posterior solved from historical distance logits and outcomes",
    "prior_precisions": [4, 16],
    "history": "only games dated strictly before forecast game_date; same-date games never update each other",
    "update": "forecast every attempt on date using frozen snapshot, then append that date's outcomes for later dates",
    "population_cutoff": "distance curve fit only on preceding training seasons; never refit within validation",
    "uncertainty": "Laplace offset standard error, conditional on fixed distance curve and declared prior; not independently calibrated",
    "unseen_actor": "missing/unsupplied/unseen ID has zero offset and uses population curve; prior uncertainty retained",
    "left_censoring": "history starts2018; unseen means no earlier eligible record here, not necessarily NFL debut",
    "scope": "same prior field-goal cohort plus valid game_date and strict calendar date<2025-01-01; no actor-completeness filter",
    "excluded": ["down", "distance_to_gain", "clock", "score", "team", "current_game_outcome", "future_kicker_totals",
                 "weather", "actual_kick_distance", "retrospective_rating_features"],
}


def prepare_kicker_data(root: Path) -> tuple[pd.DataFrame, dict, dict]:
    root = root.resolve()
    base_path = root/"data/explainable/field_goal/kicks.parquet"
    old = json.loads((base_path.parent/"manifest.json").read_text())
    if digest(base_path) != next(f["sha256"] for f in old["files"] if f["path"] == str(base_path.relative_to(root))):
        raise ValueError("Previous field-goal cohort changed")
    base = pd.read_parquet(base_path)
    frames, audits, files, sources = [], {}, [base_path], []
    for season in range(2018, 2025):
        path = root/f"data/explainable/raw/play_by_play_{season}.parquet"
        raw = pd.read_parquet(path, columns=["game_id", "play_id", "game_date", "kicker_player_id"])
        if raw.duplicated(["game_id", "play_id"]).any():
            raise ValueError("Duplicate source keys")
        part = base.loc[base.season.eq(season)].merge(raw, on=["game_id", "play_id"], how="left", validate="1:1")
        day = pd.to_datetime(part.game_date, errors="coerce")
        eligible = day.notna() & day.lt(pd.Timestamp("2025-01-01"))
        part["game_date"] = day.dt.strftime("%Y-%m-%d")
        part["kicker_player_id"] = part.kicker_player_id.astype("string").str.strip().replace("", pd.NA)
        audits[str(season)] = {"previous_clean_cohort": len(part), "retained": int(eligible.sum()),
                              "missing_date": int(day.isna().sum()), "calendar2025plus_excluded": int(day.ge(pd.Timestamp("2025-01-01")).sum()),
                              "missing_actor_retained": int((part.kicker_player_id.isna()&eligible).sum()),
                              "unique_observed_kickers": int(part.loc[eligible].kicker_player_id.nunique()),
                              "first_date": part.loc[eligible].game_date.min(), "last_date": part.loc[eligible].game_date.max()}
        frames.append(part.loc[eligible].copy())
        info = json.loads(path.with_suffix(".provenance.json").read_text())
        if info["sha256"] != digest(path):
            raise ValueError("Raw provenance changed")
        info.update({"attribution": "nflverse/nflfastR, realized kicker IDs and game dates",
                     "terms_reference": "https://nflverse.nflverse.com/"})
        sources.append(info)
        files.append(path)
    frame = pd.concat(frames, ignore_index=True).sort_values(["game_date", "game_id", "play_id"]).reset_index(drop=True)
    if frame.groupby("game_id").game_date.nunique().gt(1).any():
        raise ValueError("One game has inconsistent dates")
    output = root/"data/explainable/kicker"
    output.mkdir(exist_ok=True)
    frame.to_parquet(output/"kicks.parquet", index=False)
    audit = {"schema": SCHEMA, "rows": len(frame), "seasons": audits, "previous_dataset_id": old["dataset_id"],
             "timing_limit": "game_date is a source game-date ordering, not a precise decision-time publication stamp; same-date history excluded conservatively",
             "availability_limit": "retrospective recorded actor benchmark conditional on intended-actor availability, not proof of a live roster feed"}
    write_json(output/"audit.json", audit)
    manifest = register_dataset(root, files+[output/"kicks.parquet"], sources=sources,
                                recipe={"version": 1, "schema": SCHEMA, "previous_dataset_id": old["dataset_id"],
                                        "transform_sha256": digest(Path(__file__))}, destination=output/"manifest.json")
    return frame, manifest, audit


@dataclass(frozen=True)
class KickerOffset:
    mean: float
    standard_error: float
    n: int
    misses: int
    information: float
    first_history_date: str | None
    last_history_date: str | None
    distance_range: tuple[float, float] | None
    distance_bin_counts: tuple[int, ...] = (0, 0, 0, 0)


@dataclass
class KickerSnapshot:
    population: MonotoneFieldGoal
    offsets: dict[str, KickerOffset]
    game_date: str
    history_max_date: str | None
    prior_precision: float | None
    population_history_end: str

    def lookup(self, intended_kicker_id: str | None) -> KickerOffset:
        key = str(intended_kicker_id) if intended_kicker_id is not None else ""
        return self.offsets.get(key, KickerOffset(0., 1/np.sqrt(self.prior_precision) if self.prior_precision else 0.,
                                                0, 0, 0., None, None, None))

    def predict_logit(self, frame: pd.DataFrame, *, intended_kicker_ids: Sequence[str | None] | None = None) -> np.ndarray:
        if "game_date" in frame and not frame.game_date.astype(str).eq(self.game_date).all():
            raise ValueError("Snapshot is frozen for one game date")
        ids = [None]*len(frame) if intended_kicker_ids is None else list(intended_kicker_ids)
        if len(ids) != len(frame):
            raise ValueError("Supply exactly one intended kicker per attempt, or no actor input")
        # Never auto-read a future realized kicker column from frame.
        offset = np.array([self.lookup(k).mean for k in ids])
        return self.population.design(frame)@self.population.coef_+offset

    def predict_proba(self, frame: pd.DataFrame, *, intended_kicker_ids: Sequence[str | None] | None = None) -> np.ndarray:
        return expit(self.predict_logit(frame, intended_kicker_ids=intended_kicker_ids))

    def explain(self, field: float, *, intended_kicker_id: str | None = None) -> dict[str, Any]:
        offset = self.lookup(intended_kicker_id)
        frame = pd.DataFrame({"yardline_100": [field]})
        base = self.population.explain(frame)
        eta = base["log_odds"]
        ci = [offset.mean-1.96*offset.standard_error, offset.mean+1.96*offset.standard_error]
        return {"snapshot_game_date": self.game_date, "history_max_date": self.history_max_date,
                "population_history_end": self.population_history_end, "intended_kicker_id": intended_kicker_id,
                "actor_supplied": intended_kicker_id is not None, "population_fallback": offset.n == 0,
                "population_distance_explanation": base, "shrunk_player_log_odds": offset.mean,
                "conditional_offset_standard_error": offset.standard_error,
                "conditional_offset_interval95": ci, "conditional_make_interval95": expit(eta+np.array(ci)).tolist(),
                "history_attempts": offset.n, "history_misses": offset.misses,
                "first_kicker_history_date": offset.first_history_date, "last_kicker_history_date": offset.last_history_date,
                "kicker_history_distance_range": offset.distance_range,
                "history_attempts_in_current_distance_bin": offset.distance_bin_counts[int(np.searchsorted([15, 30, 45], field, side="right"))],
                "approx_data_weight_vs_prior": offset.information/(offset.information+self.prior_precision) if self.prior_precision else 0.,
                "make_probability": float(expit(eta+offset.mean)),
                "uncertainty_limit": "Normal/Laplace conditional on fixed curve/prior; not a full calibrated skill or probability interval",
                "actor_contract": SCHEMA["actor_contract"], "scope": SCHEMA["target"]}


class HistoricalKickerModel:
    def __init__(self, population: MonotoneFieldGoal, training: pd.DataFrame, prior_precision: float | None):
        if prior_precision is not None and prior_precision <= 0:
            raise ValueError("Prior precision must be positive")
        if training.empty or training.game_date.isna().any():
            raise ValueError("Historical dates required")
        self.population = copy.deepcopy(population)
        self.history = training[["game_id", "play_id", "game_date", "yardline_100", "made", "kicker_player_id"]].copy()
        dates = pd.to_datetime(self.history.game_date, errors="raise")
        if dates.isna().any():
            raise ValueError("Historical dates required")
        self.history["game_date"] = dates.dt.strftime("%Y-%m-%d")
        self.population_history_end = str(self.history.game_date.max())
        self.prior_precision = prior_precision
        self.features_ = ["yardline_100"]+(["caller_supplied_intended_kicker_id"] if prior_precision else [])

    def snapshot(self, game_date: str, history: pd.DataFrame | None = None) -> KickerSnapshot:
        day = pd.Timestamp(game_date).strftime("%Y-%m-%d")
        if self.population_history_end >= day:
            raise ValueError("Population curve must use only earlier game dates")
        history = self.history if history is None else history
        # Apply cutoff BEFORE any player grouping, support count or outcome computation.
        history_dates = pd.to_datetime(history.game_date, errors="raise")
        if history_dates.isna().any():
            raise ValueError("Historical dates required")
        past = history.loc[history_dates.lt(pd.Timestamp(day))].copy()
        past["game_date"] = history_dates.loc[past.index].dt.strftime("%Y-%m-%d")
        if not past.made.isin([0, 1]).all():
            raise ValueError("Historical outcomes must be binary")
        if past.duplicated(["game_id", "play_id"]).any():
            raise ValueError("Duplicate historical attempt")
        offsets = {}
        past["population_logit"] = self.population.design(past)@self.population.coef_
        for actor, rows in past.loc[past.kicker_player_id.notna()].groupby("kicker_player_id", sort=True):
            eta, y = rows.population_logit.to_numpy(), rows.made.to_numpy(float)
            n = len(rows)
            precision = self.prior_precision
            if precision is None:
                value, standard_error = 0., 0.
            else:
                def gradient(value, eta=eta, y=y, precision=precision):
                    return float((expit(eta+value)-y).sum()+precision*value)
                # Finite bracket guaranteed by bounded Bernoulli residuals plus L2 prior.
                bound = n/precision+1
                value = float(brentq(gradient, -bound, bound, xtol=1e-11, rtol=1e-12))
                fitted = expit(eta+value)
                standard_error = float(1/np.sqrt(precision+(fitted*(1-fitted)).sum()))
            p = expit(eta+value)
            information = float((p*(1-p)).sum())
            offsets[str(actor)] = KickerOffset(value, standard_error, n, int((1-y).sum()), information,
                                               str(rows.game_date.min()), str(rows.game_date.max()),
                                               (float(rows.yardline_100.min()), float(rows.yardline_100.max())),
                                               tuple(int(v) for v in np.histogram(rows.yardline_100, bins=[0,15,30,45,100])[0]))
        return KickerSnapshot(self.population, offsets, day, str(past.game_date.max()) if len(past) else None,
                              self.prior_precision, self.population_history_end)

    def forecast_games(self, validation: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
        if validation.game_date.isna().any() or validation.game_date.min() <= self.population_history_end:
            raise ValueError("Forecast dates must follow population training history")
        history = self.history.copy()
        rows, examples = [], []
        for day, part in validation.groupby("game_date", sort=True):
            part = part.copy()
            snapshot = self.snapshot(str(day), history)
            ids = part.kicker_player_id.where(part.kicker_player_id.notna(), None).tolist()
            intended = ids if self.prior_precision else None
            part["logit"] = snapshot.predict_logit(part, intended_kicker_ids=intended)
            part["probability"] = expit(part.logit)
            support = [snapshot.lookup(actor) for actor in ids]
            part["prior_kicker_attempts"] = [s.n for s in support]
            part["prior_kicker_misses"] = [s.misses for s in support]
            part["kicker_offset"] = [s.mean for s in support]
            part["offset_standard_error"] = [s.standard_error for s in support]
            part["prior_kicker_distance_bin_attempts"] = [s.distance_bin_counts[int(np.searchsorted([15,30,45], d, side="right"))]
                                                          for s, d in zip(support, part.yardline_100, strict=True)]
            part["kicker_history_max_date"] = [s.last_history_date for s in support]
            part["snapshot_history_max_date"] = snapshot.history_max_date
            part["population_history_end"] = self.population_history_end
            part["caller_actor_assumption"] = self.prior_precision is not None
            rows.append(part)
            if self.prior_precision and len(examples) < 4:
                example = part.iloc[0]
                actor = None if pd.isna(example.kicker_player_id) else str(example.kicker_player_id)
                examples.append(snapshot.explain(float(example.yardline_100), intended_kicker_id=actor))
            # Reveal outcomes only AFTER all predictions on this calendar date.
            history = pd.concat([history, part[self.history.columns]], ignore_index=True)
        return pd.concat(rows, ignore_index=True), examples
