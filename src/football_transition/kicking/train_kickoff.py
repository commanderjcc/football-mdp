"""Reproduce the declared kickoff comparison and fit a portable JSON snapshot."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.chronology import order_plays
from football_transition.core.evaluation import paired_game_bootstrap
from football_transition.mdp_optimized.weather.nflverse_game_weather import game_weather
from football_transition.tracking import digest

from .kickoff import (
    CLOCK_GRID,
    KickoffEndpoint,
    KickoffModel,
    historical_rate,
    history_key,
    rules_for_date,
    support,
)
from .model import WEATHER_TERMS, weather_terms
from .train import PBP_RELEASE

COLUMNS = [
    "season", "week", "game_date", "game_id", "play_id", "play_type", "play_deleted",
    "desc", "kickoff_attempt", "yardline_100", "posteam", "defteam", "down", "qtr",
    "penalty", "touchback", "touchdown", "td_team", "safety", "kicker_player_id",
    "roof", "temp", "wind", "weather", "order_sequence", "timeout",
    "quarter_seconds_remaining", "replay_or_challenge", "aborted_play",
]
FEATURES = ["kick_from_own_yard", *WEATHER_TERMS, "historical_rate"]
CALIBRATION_LAST_WEEK = 9


def prepare_kickoffs(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Use immediate next meaningful state; never search across another snap/half."""
    raw, chronology = order_plays(raw)
    # Administrative records have no physical state; preserve every actual snap,
    # including no_play and tries, so a missing endpoint cannot jump to a later drive.
    administrative_timeout = raw.timeout.eq(1) & raw.down.isna() & raw.yardline_100.isna()
    meaningful = raw.down.notna() | raw.play_type.isin(
        ["kickoff", "extra_point", "two_point_attempt", "field_goal", "punt", "run", "pass", "no_play"]
    )
    meaningful &= ~administrative_timeout
    next_states = raw.loc[meaningful, ["game_id", "posteam", "yardline_100", "down", "qtr"]]
    pointers = pd.Series(np.where(meaningful, raw.index, np.nan), index=raw.index)
    following = pointers.groupby(raw.game_id).transform(lambda x: x.shift(-1).bfill())
    # Kickoffs stop the game clock. Only immediate raw adjacency can identify
    # consumption; endpoint lookup may separately skip administrative records.
    next_clock = raw.groupby("game_id").quarter_seconds_remaining.shift(-1)
    next_quarter = raw.groupby("game_id").qtr.shift(-1)
    rows, rejected = [], Counter()
    candidates = raw[raw.kickoff_attempt.eq(1)]
    for index, r in candidates.iterrows():
        reason = None
        if r.play_type != "kickoff" or r.play_deleted != 0:
            reason = "nullified_or_deleted"
        elif r.penalty != 0:
            reason = "penalty"
        elif pd.isna(r.game_date) or pd.isna(r.posteam) or pd.isna(r.defteam) or r.posteam == r.defteam:
            reason = "missing_identity"
        if reason:
            rejected[reason] += 1
            continue
        day = date.fromisoformat(str(r.game_date)[:10])
        rules = rules_for_date(day)
        kind = "onside" if "onside" in str(r.desc).lower() else "standard"
        # nflverse kickoff yardline_100 is from the receiving team's perspective:
        # it is the kicking team's OWN yard marker, not distance to its target goal.
        origin = r.yardline_100
        endpoint = None
        if r.touchdown == 1 and r.td_team in (r.posteam, r.defteam):
            endpoint = KickoffEndpoint("touchdown", None, None, 6 if r.td_team == r.defteam else -6)
        elif r.safety == 1:
            # Rare safety score identity is not reliably supplied by td_team.
            rejected["unresolved_safety"] += 1
            continue
        elif pd.notna(following[index]):
            nxt = next_states.loc[int(following[index])]
            same_half = (r.qtr <= 2 and nxt.qtr <= 2) or (r.qtr >= 3 and nxt.qtr >= 3)
            if (nxt.game_id == r.game_id and same_half and nxt.down == 1
                    and nxt.posteam in (r.posteam, r.defteam)
                    and pd.notna(nxt.yardline_100) and float(nxt.yardline_100).is_integer()
                    and 1 <= nxt.yardline_100 <= 99):
                side = "kicking" if nxt.posteam == r.defteam else "receiving"
                event = "touchback" if r.touchback == 1 else "possession"
                endpoint = KickoffEndpoint(event, side, int(nxt.yardline_100))
        if endpoint not in support(rules) or pd.isna(origin) or not 1 <= origin <= 99:
            rejected["unresolved_endpoint_or_origin"] += 1
            continue
        current, after = r.quarter_seconds_remaining, next_clock[index]
        duration = np.nan
        clock_status = "observed"
        if (r.replay_or_challenge == 1 or r.aborted_play == 1
                or any(word in str(r.desc).lower() for word in ("penalt", "offsetting", "replay", "review", "challeng"))):
            clock_status = "review_aborted_or_penalty_narrative"
        elif r.qtr != next_quarter[index]:
            clock_status = "period_boundary_or_no_next_record"
        elif pd.isna(current) or pd.isna(after) or not (0 < current <= 900 and 0 <= after <= 900):
            clock_status = "missing_or_invalid_clock"
        elif after == 0:
            clock_status = "period_end_censoring"
        elif current < after or not float(current - after).is_integer():
            clock_status = "negative_or_noninteger_change"
        else:
            duration = int(current - after)
        w = weather_terms(game_weather(roof=r.roof, temp=r.temp, wind=r.wind, weather=r.weather))
        rows.append({
            "game_id": r.game_id, "play_id": r.play_id, "season": int(r.season), "week": int(r.week),
            "game_date": day, "kind": kind, "rules": rules,
            "kicker": "" if pd.isna(r.kicker_player_id) else str(r.kicker_player_id).strip(),
            "kick_from_own_yard": float(origin), **dict(zip(WEATHER_TERMS, w, strict=True)),
            "label": support(rules).index(endpoint), "clock_seconds": duration, "clock_status": clock_status,
            "success": int(endpoint.event == "touchback" if kind == "standard"
                           else endpoint.possession == "kicking" or endpoint.kicking_points > 0),
        })
    frame = pd.DataFrame(rows)
    return frame, {"candidates": len(candidates), "included": len(frame), "excluded": dict(rejected), "chronology": chronology,
                   "clock_labels": frame.clock_status.value_counts().to_dict() if len(frame) else {}}


def add_history(frame: pd.DataFrame, histories: dict | None = None, *, update: bool = True) -> tuple[pd.DataFrame, dict]:
    """Encode strictly earlier dates, or freeze supplied histories for a holdout."""
    counts = {k: list(v) for k, v in (histories or {}).items()}
    frame = frame.sort_values(["game_date", "game_id", "play_id"]).copy()
    frame["historical_rate"] = 0.
    for _, games in frame.groupby("game_date", sort=True):
        for index, r in games.iterrows():
            key = history_key(r.kind, r.rules, r.kicker)
            frame.loc[index, "historical_rate"] = historical_rate(r.kind, counts.get(key, [0, 0]))
        if update:
            for r in games.itertuples():
                if r.kicker:
                    key = history_key(r.kind, r.rules, r.kicker)
                    values = counts.setdefault(key, [0, 0])
                    values[0] += 1
                    values[1] += r.success
    return frame, counts


def fit(frame: pd.DataFrame) -> tuple[KickoffModel, pd.DataFrame]:
    encoded, histories = add_history(frame)
    groups = {}
    for (kind, rules), part in encoded.groupby(["kind", "rules"]):
        groups[f"{kind}|{rules}"] = {
            "features": part[FEATURES].round(6).to_numpy().tolist(), "labels": part.label.tolist(),
            "clock_seconds": [None if pd.isna(x) else int(x) for x in part.clock_seconds],
        }
        if rules == "dynamic_2025":
            groups[f"{kind}|{rules}"]["fit_through"] = part.game_date.max().isoformat()
    if "dynamic_2025" in encoded.rules.values:
        # A 2025-only fit needs the earlier law even when the 2025 artifact
        # has not yet been generated. A supplied 2024 fit takes precedence.
        prior = KickoffModel.load(Path(__file__).with_name("kickoff_model.json"))
        for key, group in prior.groups.items():
            if key.endswith("|dynamic_2024") and key not in groups:
                groups[key] = group
                histories.update({k: v for k, v in prior.histories.items() if k.startswith(f"{key}|")})
    return KickoffModel(encoded.game_date.max(), groups, histories), encoded


def evaluate(model: KickoffModel, holdout: pd.DataFrame) -> dict:
    dynamic = holdout[holdout.rules.eq("dynamic_2025")]
    for kind, games in dynamic.groupby("kind"):
        group = model.groups.get(f"{kind}|dynamic_2025")
        if group is not None and games.game_date.min() <= date.fromisoformat(group["fit_through"]):
            raise ValueError("2025 kickoff evaluation games must follow the calibration")
    encoded, _ = add_history(holdout, model.histories, update=False)
    for kind, games in dynamic.groupby("kind"):
        if f"{kind}|dynamic_2025" not in model.groups:
            encoded.loc[games.index, "historical_rate"] = [
                historical_rate(kind, model.histories.get(history_key(kind, "dynamic_2024", kicker), [0, 0]))
                for kicker in games.kicker
            ]
    scores, metrics = {}, {}
    names = {"action_rules": 0, "location": 1, "location_weather": 5, "location_weather_history": 6}
    for name, dimensions in names.items():
        losses, briers = [], []
        for r in encoded.itertuples():
            query = np.array([getattr(r, x) for x in FEATURES])
            probabilities = model._predict(r.kind, r.rules, query, dimensions)
            losses.append(-np.log(probabilities[r.label]))
            endpoints = support(r.rules)
            # Event includes possession and score identity, but marginalizes yards.
            event_keys = [(e.event, e.possession, e.kicking_points) for e in endpoints]
            observed = event_keys[r.label]
            marginal = Counter()
            for key, p in zip(event_keys, probabilities, strict=True):
                marginal[key] += p
            briers.append(sum((p - (key == observed)) ** 2 for key, p in marginal.items()))
        scored = encoded[["game_id", "play_id", "kind"]].assign(
            action=encoded.kind, joint_nll=losses, event_brier=briers
        )
        scores[name] = scored
        metrics[name] = {
            "joint_log_loss": float(np.mean(losses)), "event_brier": float(np.mean(briers)),
            "by_action": {kind: {"attempts": len(g), "joint_log_loss": float(g.joint_nll.mean()),
                                  "event_brier": float(g.event_brier.mean())}
                          for kind, g in scored.groupby("kind")},
        }
    comparison = paired_game_bootstrap(scores["location_weather_history"], scores["action_rules"])
    return {
        "attempts": len(encoded), "games": int(encoded.game_id.nunique()),
        "first_date": encoded.game_date.min().isoformat(), "scores": metrics,
        "timing": evaluate_timing(model, encoded),
        "full_minus_action_rules": {"joint_log_loss_difference": comparison["point"],
                                    "game_bootstrap_95_interval": comparison["confidence_interval_95"]},
    }


def evaluate_timing(model: KickoffModel, encoded: pd.DataFrame) -> dict:
    scores = {"action_rules": [], "endpoint_context": []}
    coverage = Counter()
    for r in encoded.itertuples():
        if pd.isna(r.clock_seconds):
            coverage[r.clock_status] += 1
            continue
        endpoint = support(r.rules)[r.label]
        query = np.array([getattr(r, x) for x in FEATURES])
        conditional = model._clock_pmf(endpoint, r.kind, r.rules, query)
        if conditional is None:
            coverage["unsupported_event_cell"] += 1
            continue
        coverage["scored"] += 1
        truth = int(r.clock_seconds)
        spatial = model._predict(r.kind, r.rules, query, 6)[r.label]
        for name, pmf in (("action_rules", model._clock_pmf(endpoint, r.kind, r.rules, query, conditional=False)),
                          ("endpoint_context", conditional)):
            nll = -np.log(pmf[truth])
            scores[name].append({
                "game_id": r.game_id, "play_id": r.play_id, "action": r.kind,
                "joint_nll": float(nll), "joint_endpoint_clock_nll": float(nll - np.log(spatial)),
                "crps_seconds": float(((pmf.cumsum() - (CLOCK_GRID >= truth)) ** 2).sum()),
                "zero_time_brier": float((pmf[0] - (truth == 0)) ** 2),
            })
    frames = {name: pd.DataFrame(rows) for name, rows in scores.items()}
    metrics = {}
    for name, frame in frames.items():
        if frame.empty:
            metrics[name] = {"attempts": 0}
            continue
        columns = ["joint_nll", "crps_seconds", "zero_time_brier", "joint_endpoint_clock_nll"]
        metrics[name] = {"attempts": len(frame), **frame[columns].mean().to_dict(),
                         "by_action": {kind: {"attempts": len(g), **g[columns].mean().to_dict()}
                                       for kind, g in frame.groupby("action")}}
    paired = None
    if not frames["endpoint_context"].empty:
        comparison = paired_game_bootstrap(frames["endpoint_context"], frames["action_rules"])
        paired = {"timing_log_loss_difference": comparison["point"],
                  "game_bootstrap_95_interval": comparison["confidence_interval_95"]}
    return {"coverage": dict(coverage), "scores": metrics, "endpoint_context_minus_action_rules": paired}


def train(raw_root: Path, output: Path) -> None:
    sources, frames, attrition = [], [], {}
    for year in range(2021, 2025):
        path = raw_root / f"play_by_play_{year}.parquet"
        raw = pd.read_parquet(path, columns=COLUMNS)
        if raw.empty or not raw.season.eq(year).all():
            raise ValueError(f"Expected season {year} in {path}")
        frame, audit = prepare_kickoffs(raw)
        frames.append(frame)
        attrition[str(year)] = audit
        sources.append({"season": year, "url": PBP_RELEASE + path.name, "sha256": digest(path)})
    full = pd.concat(frames, ignore_index=True)
    early = (full.season < 2024) | (full.week <= 9)
    training, holdout = full[early], full[~early]
    if training.game_date.max() >= holdout.game_date.min() or set(training.game_id) & set(holdout.game_id):
        raise ValueError("Require later, disjoint holdout games")
    model, _ = fit(training)
    results = evaluate(model, holdout)
    fitted, _ = fit(full)
    artifact = {
        "schema_version": 2, "history_through": fitted.history_through.isoformat(),
        "fit_attempts": len(full), "feature_names": FEATURES, "groups": fitted.groups,
        "histories": fitted.histories, "sources": sources,
        "attrition": attrition, "holdout": {"training_attempts": len(training), **results},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"fit_attempts": len(full), "attrition": attrition, "holdout": results}, indent=2))


def train_2025(raw_root: Path, output: Path) -> None:
    path = raw_root / "play_by_play_2025.parquet"
    raw = pd.read_parquet(path, columns=[*COLUMNS, "season_type"])
    training = raw[raw.season_type.eq("REG") & raw.week.between(1, CALIBRATION_LAST_WEEK)]
    frame, attrition = prepare_kickoffs(training)
    model, _ = fit(frame)
    artifact = {
        "source": {"season": 2025, "url": PBP_RELEASE + path.name, "sha256": digest(path)},
        "fit_weeks": [1, CALIBRATION_LAST_WEEK], "fit_games": int(training.game_id.nunique()),
        "fit_through": model.history_through.isoformat(), "attrition": attrition,
        "groups": {k: v for k, v in model.groups.items() if k.endswith("|dynamic_2025")},
        "histories": {k: v for k, v in model.histories.items() if "|dynamic_2025|" in k},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dynamic-2025", action="store_true", help="fit the separate 2025 calibration")
    args = parser.parse_args()
    (train_2025 if args.dynamic_2025 else train)(args.raw_root, args.output)


if __name__ == "__main__":
    main()
