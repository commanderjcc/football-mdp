"""Monotone distance-conditioned make probability, conditional on a clean unblocked FG.

This is a binary submodel, not a replacement for P(mechanism, next field state).
Weather values are game-level source proxies, not timestamped kick measurements.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from football_transition.explainable.tracking import digest, register_dataset, write_json

YEARS = tuple(range(2018, 2025))
SCHEMA = {
    "version": 1,
    "target": "made versus missed, conditional on ordinary nondeleted, penalty-free, unblocked field-goal attempt",
    "distance": "yardline_100 before snap (yards to opponent goal line); uprights are10yards farther, holder location not known",
    "actual_kick_distance": "raw outcome annotation retained for audit only, not an inference feature",
    "roof_indoor": "dome/closed versus outdoors/open; game-level roof status from PFR via nflverse",
    "wind_mph": "nonmissing reported scalar game-level mph for outdoor/open games; no bearing/headwind inferred",
    "temperature_f": "nonmissing reported game-level Fahrenheit for outdoor/open games",
    "weather_status": "retrospective game-level proxy, no kick-time measurement or decision-time publication timestamp",
    "cohorts": {"roof": "known roof, all clean nonblocked ordinary FG outcomes",
                "weather": "roof=outdoors/open, observed wind0..60mph and temperature-40..130F"},
    "no_imputation": "Indoor missing weather is not filled with calm wind/room temperature; separate cohorts",
    "excluded_predictors": ["down", "ydstogo", "clock", "quarter", "score", "team", "kicker", "game_id",
                            "field_goal_result", "actual_kick_distance", "weather_description", "wind_direction"],
    "knots": [0, 15, 30, 45, 100],
    "interaction": "unsigned wind speed times snap-to-goal distance; nonpositive coefficient preserves monotone distance",
}


def prepare_field_goals(root: Path) -> tuple[pd.DataFrame, dict, dict]:
    root = root.resolve()
    output = root/"data/explainable/field_goal"
    output.mkdir(exist_ok=True)
    frames, sources, files, seasons = [], [], [], {}
    cols = ["game_id", "play_id", "season", "play_type", "yardline_100", "kick_distance", "field_goal_result",
            "roof", "wind", "temp", "weather", "penalty", "desc", "play_deleted", "posteam"]
    for year in YEARS:
        path = root/f"data/explainable/raw/play_by_play_{year}.parquet"
        raw = pd.read_parquet(path, columns=cols)
        fg = raw.loc[raw.play_type.eq("field_goal")].copy()
        if fg.duplicated(["game_id", "play_id"]).any():
            raise ValueError("Duplicate FG keys")
        free_kick = fg.desc.fillna("").str.contains(r"fair.?catch kick", flags=re.IGNORECASE, regex=True)
        valid = (fg.field_goal_result.isin(["made", "missed"]) & fg.yardline_100.between(0.01, 99.99)
                 & fg.penalty.eq(0) & fg.play_deleted.fillna(0).eq(0) & ~free_kick & fg.posteam.notna())
        reasons = pd.Series("included", index=fg.index)
        reasons.loc[~fg.field_goal_result.isin(["made", "missed", "blocked"])] = "unknown_or_ambiguous_result"
        reasons.loc[fg.field_goal_result.eq("blocked")] = "blocked_separate_mechanism"
        reasons.loc[fg.penalty.ne(0)] = "penalty_or_missing_penalty_flag"
        reasons.loc[fg.play_deleted.fillna(0).eq(1)] = "deleted"
        reasons.loc[free_kick] = "fair_catch_free_kick_distinct_action"
        reasons.loc[~fg.yardline_100.between(0.01, 99.99) | fg.posteam.isna()] = "missing_actor_or_position"
        out = fg.loc[valid].copy()
        out["made"] = out.field_goal_result.eq("made").astype(int)
        out["roof_indoor"] = out.roof.map({"dome": 1, "closed": 1, "outdoors": 0, "open": 0})
        out["wind_mph"] = pd.to_numeric(out.wind, errors="coerce")
        out["temperature_f"] = pd.to_numeric(out.temp, errors="coerce")
        out["roof_cohort"] = out.roof_indoor.notna()
        out["weather_cohort"] = (out.roof_indoor.eq(0) & out.wind_mph.between(0, 60)
                                  & out.temperature_f.between(-40, 130))
        variation = raw.groupby("game_id")[["roof", "temp", "wind", "weather"]].nunique(dropna=True).max()
        seasons[str(year)] = {
            "raw_field_goals": len(fg), "eligible_binary": len(out), "blocked_raw": int(fg.field_goal_result.eq("blocked").sum()),
            "row_disposition": reasons.value_counts().to_dict(), "roof_cohort": int(out.roof_cohort.sum()),
            "weather_cohort": int(out.weather_cohort.sum()), "outdoor_eligible": int(out.roof_indoor.eq(0).sum()),
            "weather_missing_outdoor": int((out.roof_indoor.eq(0) & ~out.weather_cohort).sum()),
            "max_distinct_values_per_game": variation.to_dict(),
            "kick_distance_minus_start_field": (out.kick_distance-out.yardline_100).value_counts().to_dict(),
            "weather_examples": out.weather.dropna().head(2).tolist(),
            "excluded_keys": fg.loc[~valid, ["game_id", "play_id"]].assign(reason=reasons[~valid]).to_dict("records"),
            "numeric_support": {name: {"min": float(out[name].min()), "max": float(out[name].max()),
                                       "nonmissing": int(out[name].notna().sum())}
                                for name in ["yardline_100", "wind_mph", "temperature_f"]},
        }
        frames.append(out[["season", "game_id", "play_id", "yardline_100", "made", "field_goal_result", "roof",
                           "roof_indoor", "wind_mph", "temperature_f", "kick_distance", "roof_cohort", "weather_cohort"]])
        metadata = json.loads(path.with_suffix(".provenance.json").read_text())
        if digest(path) != metadata["sha256"]:
            raise ValueError(f"Raw source changed: {path}")
        metadata.update({"attribution": "nflverse/nflfastR; game-level environment from PFR per nflreadr dictionary",
                         "terms_reference": "https://nflverse.nflverse.com/"})
        files.append(path)
        sources.append(metadata)
    dictionary = output/"dictionary_pbp.html"
    dictionary_meta = json.loads(dictionary.with_suffix(".provenance.json").read_text())
    if dictionary_meta["sha256"] != digest(dictionary):
        raise ValueError("Dictionary snapshot changed")
    files.append(dictionary)
    sources.append(dictionary_meta)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(output/"kicks.parquet", index=False)
    audit = {"seasons": seasons, "schema": SCHEMA, "rows": len(combined),
             "2025": "not opened, joined, fitted or scored in this batch",
             "decision_time": "No source timestamp guarantees known-before-kick roof/weather; observational proxy comparison only",
             "weather_semantics": "Numeric wind/temp repeat within each game; direction and snap-time changes unavailable",
             "blocked_limitation": "Blocked/ambiguous attempts excluded and counted; model is conditional on clean unblocked attempt"}
    write_json(output/"audit.json", audit)
    manifest = register_dataset(root, files+[output/"kicks.parquet"], sources=sources,
                                recipe={"version": 1, "years": YEARS, "schema": SCHEMA,
                                        "transform_sha256": digest(Path(__file__))},
                                destination=output/"manifest.json")
    return combined, manifest, audit


class MonotoneFieldGoal:
    """Penalized Bernoulli logistic spline with explicitly nonincreasing distance.

    Distance and environment variants share the exact same distance basis,
    regularization strength, optimizer budget, rows and target. Environment adds
    only the declared terms. The L2 penalty is on slopes; intercept is unpenalized.
    """
    def __init__(self, environment: str = "none", penalty: float = 1.0):
        if environment not in {"none", "roof", "weather", "weather_interaction"} or penalty <= 0:
            raise ValueError("Unknown environment or nonpositive regularization")
        self.environment, self.penalty = environment, float(penalty)
        self.knots = np.array(SCHEMA["knots"], dtype=float)
        self.features_ = ["yardline_100"]
        if environment == "roof":
            self.features_.append("roof_indoor")
        elif environment.startswith("weather"):
            self.features_ += ["wind_mph", "temperature_f"]
        self.term_names = ["intercept"]+[f"distance_slope_{a:g}_{b:g}" for a, b in zip(self.knots[:-1], self.knots[1:], strict=True)]
        if environment == "roof":
            self.term_names.append("roof_indoor")
        elif environment.startswith("weather"):
            self.term_names += ["wind_speed_per_10mph", "temperature_per_20F_above60"]
            if environment == "weather_interaction":
                self.term_names.append("wind_speed_x_distance")

    def design(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.features_].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Required physical measurements must be observed; no weather imputation")
        distance = frame.yardline_100.to_numpy(float)
        if ((distance <= 0) | (distance >= 100)).any():
            raise ValueError("Field position must be strictly between goal lines")
        columns = [np.ones(len(frame))]
        for start, end in zip(self.knots[:-1], self.knots[1:], strict=True):
            columns.append(np.clip((distance-start)/10, 0, (end-start)/10))
        if self.environment == "roof":
            indoor = frame.roof_indoor.to_numpy(float)
            if not np.isin(indoor, [0, 1]).all():
                raise ValueError("Known roof category required")
            columns.append(indoor)
        elif self.environment.startswith("weather"):
            wind, temp = frame.wind_mph.to_numpy(float), frame.temperature_f.to_numpy(float)
            if ((wind < 0) | (wind > 60) | (temp < -40) | (temp > 130)).any():
                raise ValueError("Weather outside declared supported units/range")
            columns += [wind/10, (temp-60)/20]
            if self.environment == "weather_interaction":
                columns.append(wind/10*distance/40)
        return np.column_stack(columns)

    def fit(self, frame: pd.DataFrame) -> MonotoneFieldGoal:
        x = self.design(frame)
        y = frame.made.to_numpy(float)
        if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
            raise ValueError("Require both made and missed training outcomes")
        bounds = [(None, None)]+[(None, 0)]*(len(self.knots)-1)
        bounds += [(None, None)]*(x.shape[1]-len(bounds))
        if self.environment == "weather_interaction":
            bounds[-1] = (None, 0)
        def objective(beta):
            logits = x@beta
            loss = float((np.logaddexp(0, logits)-y*logits).sum()+self.penalty/2*(beta[1:]@beta[1:]))
            gradient = x.T@(expit(logits)-y)
            gradient[1:] += self.penalty*beta[1:]
            return loss, gradient
        initial = np.zeros(x.shape[1])
        initial[0] = np.log(y.mean()/(1-y.mean()))
        self.result_ = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7})
        if not self.result_.success:
            raise RuntimeError(f"Optimizer did not converge: {self.result_.message}")
        self.coef_ = self.result_.x
        self.train_support_ = {f: [float(frame[f].min()), float(frame[f].max())] for f in self.features_}
        self.training_rows_ = len(frame)
        self.training_misses_ = int((1-y).sum())
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise ValueError("Fit the model first")
        return expit(self.design(frame)@self.coef_)

    def explain(self, frame: pd.DataFrame) -> dict[str, Any]:
        if len(frame) != 1:
            raise ValueError("Explain one physical configuration")
        contributions = self.design(frame)[0]*self.coef_
        return {"environment": self.environment, "features": self.features_, "penalty": self.penalty,
                "coefficients": dict(zip(self.term_names, self.coef_.tolist(), strict=True)),
                "log_odds_contributions": dict(zip(self.term_names, contributions.tolist(), strict=True)),
                "log_odds": float(contributions.sum()), "make_probability": float(self.predict_proba(frame)[0]),
                "training_rows": self.training_rows_, "training_misses": self.training_misses_,
                "training_support": self.train_support_,
                "outside_training_support": [f for f in self.features_ if not self.train_support_[f][0] <= float(frame[f].iloc[0]) <= self.train_support_[f][1]],
                "iterations": int(self.result_.nit), "converged": bool(self.result_.success),
                "mechanism": "Distance slopes nonpositive; nonpositive wind-distance interaction preserves monotonicity. Unsigned wind main effect/temperature/roof are associations.",
                "scope": "P(made|clean unblocked ordinary FG); not blocked probability, return distribution or full kernel"}
