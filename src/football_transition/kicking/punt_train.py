"""Prepare historical punts, evaluate a frozen future season, then refit a donor snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.explainable.evaluation import paired_game_bootstrap
from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.weather.nflverse_game_weather import game_weather
from football_transition.predictive.chronology import order_plays
from football_transition.predictive.timing_v4_data import evidence

from .model import clock_terms, weather_terms
from .punt import PuntModel, PuntTransition, _clamp_clock
from .train import PBP_RELEASE

COLUMNS = [
    "season", "game_date", "game_id", "play_id", "order_sequence", "play_type", "play_deleted", "penalty",
    "yardline_100", "posteam", "defteam", "game_half", "desc", "punter_player_id",
    "touchback", "punt_blocked", "punt_fair_catch", "punt_downed", "punt_out_of_bounds",
    "touchdown", "td_team", "safety", "posteam_score", "defteam_score",
    "posteam_score_post", "defteam_score_post", "roof", "temp", "wind", "weather",
    "qtr", "quarter_seconds_remaining", "kick_distance", "replay_or_challenge", "aborted_play",
    "extra_point_attempt", "two_point_attempt", "incomplete_pass", "interception", "fumble_lost",
    "field_goal_result", "time_of_day", "end_clock_time",
]


def prepare_punts(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Resolve the observed next possession, including recoveries after a muff.

    The next non-timeout record supplies the settled spot (not kick_distance minus
    return_yards, which is unreliable for muffs and blocks). Never cross a half or
    game boundary. Penalty plays are outside this model's conditional cohort.
    """
    ordered, chronology = order_plays(raw)
    prepared = ordered[["game_id", "play_id", "yardline_100"]].assign(
        action=np.where(ordered.play_type.eq("punt"), "punt", None),
        event="punt", kickoff_touchback_spot=np.nan, yard_bin=0,
    )
    timing = evidence(ordered, prepared)
    ordered = ordered.merge(timing[["game_id", "play_id", "game_clock_seconds", "clock_label_status"]],
                            on=["game_id", "play_id"], validate="one_to_one", sort=False)
    # no_play can be the next pre-snap state; a timeout cannot change possession.
    states = ordered.loc[
        ordered.posteam.notna() & ordered.yardline_100.between(1, 99)
        & (ordered.play_type.isin(["run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike"])
           | (ordered.play_type.eq("no_play") & ordered.penalty.eq(1)))
        & ordered.play_deleted.fillna(0).eq(0)
    ].copy()
    for column in ("posteam", "yardline_100", "game_half"):
        states[f"next_{column}"] = states.groupby("game_id")[column].shift(-1)
    punts = states.loc[states.play_type.eq("punt") & states.penalty.fillna(0).eq(0)].copy()
    # nflverse can retain pre-review flags and the initial description. Only
    # the text after the last reversal states the final ruling.
    description = punts.desc.fillna("")
    reversed_play = description.str.contains(r"\bREVERSED\.", case=False, regex=True)
    final_description = description.str.split(r"(?i)\bREVERSED\.").str[-1]
    for flag, pattern in {
        "touchback": r"\bTouchback\b", "punt_blocked": r"\bBLOCKED\b",
        "punt_fair_catch": r"\bfair catch\b", "punt_downed": r"\bdowned\b",
        "punt_out_of_bounds": r"\bout of bounds\b", "touchdown": r"\bTOUCHDOWN\b",
        "safety": r"\bSAFETY\b",
    }.items():
        # Punt disposition is in the kick sentence, not a later return sentence.
        text = (final_description if flag in {"touchdown", "safety"}
                else final_description.str.strip().str.split(r"\.\s+").str[0])
        punts.loc[reversed_play, flag] = text[reversed_play].str.contains(
            pattern, case=False, regex=True).astype(int)
    punts["final_description"] = final_description
    scoring = punts.touchdown.eq(1) | punts.safety.eq(1)
    known_next = (
        (punts.next_posteam.eq(punts.posteam) | punts.next_posteam.eq(punts.defteam))
        & punts.next_game_half.eq(punts.game_half)
    )
    point_delta = ((punts.posteam_score_post - punts.posteam_score)
                   - (punts.defteam_score_post - punts.defteam_score))
    known_score = scoring & point_delta.isin([-6, -2, 2, 6])
    keep = (~scoring & known_next) | known_score
    audit = {
        "chronology": chronology,
        "raw_punts": int(raw.play_type.eq("punt").sum()),
        "penalty_free_punts_with_start": len(punts),
        "unresolved_or_half_ending": int((~keep).sum()),
        "included": int(keep.sum()),
        "qualified_clock_labels": int(punts.loc[keep, "game_clock_seconds"].notna().sum()),
        "clock_label_status": punts.loc[keep, "clock_label_status"].value_counts().to_dict(),
    }
    punts = punts.loc[keep].copy()
    if punts.game_date.isna().any():
        raise ValueError("Require a date for every punt")
    punts["game_date"] = pd.to_datetime(punts.game_date).dt.date
    punts["outcome"] = np.select(
        [punts.final_description.str.contains(r"\bMUFFS?\b", case=False, regex=True),
         punts.punt_blocked.eq(1), punts.touchback.eq(1), punts.punt_fair_catch.eq(1),
         punts.punt_downed.eq(1), punts.punt_out_of_bounds.eq(1)],
        ["muff", "blocked", "touchback", "fair_catch", "downed", "out_of_bounds"], default="return",
    )
    scoring = punts.touchdown.eq(1) | punts.safety.eq(1)
    point_delta = point_delta.loc[keep]
    retained = np.where(scoring, point_delta.gt(0), punts.next_posteam.eq(punts.posteam))
    punts["possession"] = np.where(retained, "kicking", "receiving")
    punts["points"] = np.where(scoring, point_delta, 0).astype(int)
    # Preserve unknown crossing status on same-team recoveries; support in a
    # neighboring clock cell does not establish that this kick crossed the line.
    punts["clock_stopped"] = np.where(
        punts.points.ne(0) | punts.possession.eq("receiving")
        | (punts.kick_distance.gt(0) & ~punts.punt_blocked.eq(1)), True, None,
    )
    punts["spot"] = np.where(punts.outcome.eq("touchback"), 80, punts.next_yardline_100)
    endpoint = np.where(retained, punts.spot, 100 - punts.spot)
    punts["net"] = punts.yardline_100 - endpoint
    punts["weather_terms"] = [
        list(weather_terms(game_weather(roof=r, temp=t, wind=w, weather=d)))
        for r, t, w, d in punts[["roof", "temp", "wind", "weather"]].itertuples(index=False, name=None)
    ]
    return punts, audit


def fit(
    frame: pd.DataFrame, *, use_weather: bool = True, use_history: bool = True, use_clock_context: bool = True,
) -> PuntModel:
    donors = []
    for row in frame.itertuples():
        donors.append({
            "start": float(row.yardline_100), "weather": row.weather_terms,
            "punter": str(row.punter_player_id) if pd.notna(row.punter_player_id) else None,
            "outcome": row.outcome, "possession": row.possession, "points": int(row.points),
            "net": float(row.net) if row.points == 0 else 0.0,
            "clock_stopped": row.clock_stopped, "blocked": bool(row.punt_blocked == 1),
            "clock_context": list(clock_terms(row.qtr, row.quarter_seconds_remaining))
            if pd.notna(row.qtr) and row.qtr >= 1 and row.qtr % 1 == 0
            and pd.notna(row.quarter_seconds_remaining) and 0 <= row.quarter_seconds_remaining <= 900 else None,
            "game_clock_seconds": int(row.game_clock_seconds) if pd.notna(row.game_clock_seconds) else None,
        })
    if not donors:
        raise ValueError("No eligible training punts")
    return PuntModel(frame.game_date.max(), donors, use_weather, use_history, use_clock_context)


def bucket(state: PuntTransition) -> tuple:
    # Coarse joint endpoint score avoids pretending the small sample identifies exact-yard density.
    spot = None if state.yardline_100 is None else (state.yardline_100 - 1) // 10
    return state.outcome, state.possession, state.points, spot


def evaluate(model: PuntModel, holdout: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    timing_scores = []
    losses, predictions = [], {event: [] for event in ("touchback", "muff", "blocked")}
    for row in holdout.itertuples():
        weather = game_weather(roof=row.roof, temp=row.temp, wind=row.wind, weather=row.weather)
        law = model.predict_proba(row.yardline_100, game_date=row.game_date, weather=weather,
                                  intended_punter_id=row.punter_player_id, include_clock=False,
                                  quarter=int(row.qtr), quarter_seconds_remaining=int(row.quarter_seconds_remaining))
        target = PuntTransition(row.outcome, row.possession, None if row.points else int(row.spot), row.points)
        probability = sum(p for state, p in law.items() if bucket(state) == bucket(target))
        losses.append(-np.log(max(probability, 1e-12)))
        if pd.notna(row.game_clock_seconds):
            weights = model._weights(row.yardline_100, row.game_date, weather, row.punter_player_id,
                                     int(row.qtr), int(row.quarter_seconds_remaining))
            key = (row.outcome, row.possession, row.points, row.clock_stopped, bool(row.punt_blocked == 1))
            clock_law = model._timing_law(key, weights) if key in model._arrays[4] else {None: 1.0}
            clock_law = _clamp_clock(clock_law, int(row.quarter_seconds_remaining))
            if None not in clock_law:
                timing_scores.append((row.game_clock_seconds,
                                      -np.log(max(clock_law.get(int(row.game_clock_seconds), 0), 1e-12)),
                                      sum(t * p for t, p in clock_law.items()),
                                      sum(t * p for t, p in clock_law.items()) - row.game_clock_seconds))
        for event, values in predictions.items():
            values.append(sum(p for state, p in law.items() if state.outcome == event))
    metrics = {"joint_10yard_log_loss": float(np.mean(losses)), "floor": 1e-12}
    metrics["timing"] = {
        "qualified_holdout_labels": int(holdout.game_clock_seconds.notna().sum()),
        "supported_holdout_labels": len(timing_scores),
        "integer_log_loss": float(np.mean([v[1] for v in timing_scores])) if timing_scores else None,
        "mean_observed_seconds": float(np.mean([v[0] for v in timing_scores])) if timing_scores else None,
        "mean_predicted_seconds": float(np.mean([v[2] for v in timing_scores])) if timing_scores else None,
        "mean_absolute_error_seconds": float(np.mean([abs(v[3]) for v in timing_scores])) if timing_scores else None,
    }
    for event, values in predictions.items():
        observed = holdout.outcome.eq(event).to_numpy()
        metrics[event] = {"observed": float(observed.mean()), "predicted": float(np.mean(values)),
                          "brier": float(np.mean((np.asarray(values) - observed) ** 2))}
    return metrics, holdout[["game_id", "play_id"]].assign(action="punt", joint_nll=losses)


def train(raw_root: Path, output: Path, first_season: int = 2021, last_season: int = 2024) -> None:
    if first_season >= last_season:
        raise ValueError("Require at least two seasons")
    parts, sources, audits = [], [], {}
    for season in range(first_season, last_season + 1):
        path = raw_root / f"play_by_play_{season}.parquet"
        raw = pd.read_parquet(path, columns=COLUMNS)
        if raw.empty or not raw.season.eq(season).all():
            raise ValueError(f"Expected season {season} in {path}")
        part, audits[str(season)] = prepare_punts(raw)
        if part.empty:
            raise ValueError(f"No eligible punts in {path}")
        parts.append(part)
        sources.append({"season": season, "url": PBP_RELEASE + path.name, "sha256": digest(path)})
    training, holdout = pd.concat(parts[:-1], ignore_index=True), parts[-1]
    if training.game_date.max() >= holdout.game_date.min() or set(training.game_id) & set(holdout.game_id):
        raise ValueError("Holdout games must follow all fitting games")
    scores, losses = {}, {}
    for name, weather, history, context in (
        ("position", False, False, False), ("position_weather", True, False, False),
        ("position_weather_history", True, True, False), ("position_weather_history_clock", True, True, True),
    ):
        fitted = fit(training, use_weather=weather, use_history=history, use_clock_context=context)
        scores[name], losses[name] = evaluate(fitted, holdout)
    comparison = paired_game_bootstrap(losses["position_weather_history_clock"], losses["position"])
    clock_comparison = paired_game_bootstrap(losses["position_weather_history_clock"],
                                            losses["position_weather_history"])
    full = fit(pd.concat(parts, ignore_index=True))
    write_json(output, {
        "schema_version": 2, "history_through": full.history_through.isoformat(),
        "parameters": {"position_bandwidth_yards": 12, "spot_smoothing_yards": 2,
                       "punter_prior_punts": 80, "clock_smoothing_seconds": 1, "minimum_clock_cell_labels": 10,
                       "clock_label_recipe": "predictive.timing_v4_data.evidence: qualified rule-stop clock observations",
                       "clock_context": "shared clock_terms; Gaussian bandwidth 1 per normalized context term",
                       "clock_support": "0..900; Gaussian smoothing on observed labels; no wall-time fallback", "selection": "fixed before holdout scoring"},
        "sources": sources, "cohort_audits": audits,
        "holdout": {"season": last_season, "training_punts": len(training), "punts": len(holdout),
                    "games": int(holdout.game_id.nunique()), "scores": scores,
                    "full_minus_position": {"difference": comparison["point"],
                                            "game_bootstrap_95_interval": comparison["confidence_interval_95"]},
                    "with_context_minus_without_context": {
                        "difference": clock_comparison["point"],
                        "game_bootstrap_95_interval": clock_comparison["confidence_interval_95"]}},
        "donors": full.donors,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-season", type=int, default=2021)
    parser.add_argument("--last-season", type=int, default=2024)
    args = parser.parse_args()
    train(args.raw_root, args.output, args.first_season, args.last_season)


if __name__ == "__main__":
    main()
