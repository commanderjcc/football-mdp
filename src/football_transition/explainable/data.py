"""Auditable NFL outcome labels, independent of controller state.

The learned contract is P(event, enforced field displacement | action, field position).
Raw next possessions and snap gaps are diagnostics, not learned state variables.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from football_transition.explainable.tracking import digest, register_dataset, write_json

FEATURES = ["action", "yardline_100"]
GAIN_EDGES = (-np.inf, -10, -5, -1, 0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 60, np.inf)
GAIN_LABELS = tuple(f"b{i:02d}" for i in range(len(GAIN_EDGES) - 1))
_COMMON = ("normal", "fumble_lost", "offense_td", "defense_td", "safety", "penalty")
ACTION_EVENTS: dict[str, tuple[str, ...]] = {
    "run": _COMMON,
    "dropback": _COMMON + ("incomplete", "sack", "interception"),
    "kneel": _COMMON,
    "spike": _COMMON + ("incomplete", "sack", "interception"),
    "punt": ("normal", "kick_blocked", "kick_recovered", "offense_td", "defense_td", "safety", "penalty"),
    "kickoff": ("normal", "kick_recovered", "offense_td", "defense_td", "safety", "penalty"),
    "field_goal": ("kick_made", "kick_missed", "kick_blocked", "kick_recovered",
                   "offense_td", "defense_td", "safety", "penalty"),
    "extra_point": ("kick_made", "kick_missed", "kick_blocked", "defensive_two_point", "penalty"),
    "two_point_run": ("two_point_success", "two_point_fail", "defensive_two_point", "penalty"),
    "two_point_pass": ("two_point_success", "two_point_fail", "defensive_two_point", "penalty"),
    "unattributed_penalty": ("penalty",),
}
CONTROLLER_ACTIONS = tuple(a for a in ACTION_EVENTS if a != "unattributed_penalty")
RAW_COLUMNS = [
    "game_id", "play_id", "season", "season_type", "play_type", "play_type_nfl", "play_deleted",
    "posteam", "defteam", "yardline_100", "yards_gained", "qb_dropback", "qb_scramble",
    "qb_kneel", "qb_spike", "two_point_attempt", "two_point_conv_result", "defensive_two_point_conv",
    "defensive_extra_point_conv", "touchdown", "td_team", "safety", "interception", "fumble_lost",
    "sack", "incomplete_pass", "penalty", "penalty_type", "penalty_yards", "penalty_team",
    "first_down_penalty", "punt_blocked", "field_goal_result", "extra_point_result", "touchback",
    "out_of_bounds", "kick_distance", "return_yards", "own_kickoff_recovery", "game_half", "qtr",
    "game_seconds_remaining", "order_sequence", "fumble_recovery_1_team", "fumble_recovery_2_team", "desc", "posteam_score", "posteam_score_post", "defteam_score",
    "defteam_score_post", "home_team", "away_team", "week",
]


def action_support(action: str) -> list[str]:
    """Fixed support specified before fitting; never discover classes on holdouts."""
    return [f"{event}|{label}" for event in ACTION_EVENTS[action] for label in GAIN_LABELS]


def gain_bin(values: Any) -> Any:
    """Integer-yard bins, left-inclusive; b04 is exactly zero for integer gains."""
    arr = np.asarray(values, dtype=float)
    indices = np.searchsorted(np.asarray(GAIN_EDGES), arr, side="right") - 1
    labels = np.asarray(GAIN_LABELS, dtype=object)[np.clip(indices, 0, len(GAIN_LABELS) - 1)]
    labels = np.where(np.isfinite(arr), labels, None)
    if np.isscalar(values):
        return labels.item()
    return labels


def _number(frame: pd.DataFrame, name: str, default: float = 0) -> pd.Series:
    return pd.to_numeric(frame[name], errors="coerce").fillna(default)


def prepare_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Transform one season; missing physical outcomes are quarantined, never imputed as zero."""
    p = raw.copy()
    for name in RAW_COLUMNS:
        if name not in p:
            p[name] = np.nan
    p["_source_row"] = np.arange(len(p))
    if p.order_sequence.notna().all():
        p = p.sort_values(["game_id", "order_sequence", "_source_row"], kind="stable").reset_index(drop=True)
        ordering = "order_sequence_then_original_row"
    else:
        p = p.sort_values(["game_id", "_source_row"], kind="stable").reset_index(drop=True)
        ordering = "original_row_order_missing_order_sequence"
    clock_delta = p.groupby(["game_id", "game_half"], sort=False).game_seconds_remaining.diff()
    if p.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate PBP game_id/play_id keys")
    a = pd.Series(None, index=p.index, dtype=object)
    a.loc[p.play_type.eq("run")] = "run"
    a.loc[p.play_type.eq("pass") | _number(p, "qb_dropback").eq(1) | _number(p, "qb_scramble").eq(1)] = "dropback"
    for source, target in [("punt", "punt"), ("kickoff", "kickoff"), ("field_goal", "field_goal"),
                           ("extra_point", "extra_point"), ("qb_kneel", "kneel"), ("qb_spike", "spike")]:
        a.loc[p.play_type.eq(source)] = target
    a.loc[_number(p, "qb_kneel").eq(1)] = "kneel"
    a.loc[_number(p, "qb_spike").eq(1)] = "spike"
    two = _number(p, "two_point_attempt").eq(1)
    a.loc[two & a.eq("run")] = "two_point_run"
    a.loc[two & a.isin(["dropback", "spike"])] = "two_point_pass"
    a.loc[(p.play_type.eq("no_play") | a.isna()) & _number(p, "penalty").eq(1)] = "unattributed_penalty"
    deleted = _number(p, "play_deleted").eq(1)
    a.loc[deleted] = None
    actor = p.posteam.copy()
    opponent = p.defteam.copy()
    kickoff = a.eq("kickoff")
    actor.loc[kickoff] = p.loc[kickoff, "defteam"]
    opponent.loc[kickoff] = p.loc[kickoff, "posteam"]
    field = pd.to_numeric(p.yardline_100, errors="coerce")
    field.loc[kickoff] = 100 - field.loc[kickoff]
    eligible = a.notna() & actor.notna() & opponent.notna() & field.between(0, 100)
    # The next physical record can be a penalty. Administrative timeouts/period ends are skipped.
    has_action = a.notna()
    next_rows = p.loc[has_action, ["game_id", "game_half", "qtr", "posteam", "yardline_100",
                                 "game_seconds_remaining"]].groupby("game_id", sort=False).shift(-1)
    next_rows = next_rows.reindex(p.index)
    same_half = p.game_half.eq(next_rows.game_half) & p.game_half.notna()
    # Tiny unit-test frames may supply qtr rather than game_half.
    same_half |= p.game_half.isna() & p.qtr.le(4) & next_rows.qtr.le(4) & (
        np.ceil(_number(p, "qtr") / 2).eq(np.ceil(pd.to_numeric(next_rows.qtr) / 2)))
    next_actor_same = next_rows.posteam.eq(actor)
    next_actor_opponent = next_rows.posteam.eq(opponent)
    next_field = pd.to_numeric(next_rows.yardline_100, errors="coerce").where(next_actor_same,
                   100 - pd.to_numeric(next_rows.yardline_100, errors="coerce"))
    reliable_next = same_half & (next_actor_same | next_actor_opponent) & next_field.between(0, 100)
    # Kickoffs following scores are NOT end spots of the score. Never derive these from next kickoff.
    next_action = a.loc[has_action].groupby(p.loc[has_action, "game_id"], sort=False).shift(-1).reindex(p.index)
    reliable_next &= ~next_action.eq("kickoff")
    penalty = _number(p, "penalty").eq(1)
    event = pd.Series("normal", index=p.index, dtype=object)
    event.loc[_number(p, "incomplete_pass").eq(1)] = "incomplete"
    event.loc[_number(p, "sack").eq(1)] = "sack"
    event.loc[_number(p, "interception").eq(1)] = "interception"
    event.loc[_number(p, "fumble_lost").eq(1)] = "fumble_lost"
    for action, column in [("field_goal", "field_goal_result"), ("extra_point", "extra_point_result")]:
        selected = a.eq(action)
        event.loc[selected] = "kick_missed"
        event.loc[selected & p[column].isin(["good", "made"])] = "kick_made"
        event.loc[selected & p[column].eq("blocked")] = "kick_blocked"
    event.loc[a.eq("punt")] = "normal"
    event.loc[a.eq("punt") & _number(p, "punt_blocked").eq(1)] = "kick_blocked"
    event.loc[kickoff] = "normal"
    kick_actions = a.isin(["punt", "kickoff", "field_goal"])
    # Recoveries are physical events, never inferred from next possession (which leaks downs).
    recovered_team = p.desc.astype("string").fillna("").str.findall(r"(?i)recovered by ([A-Z]{1,3})-").str[-1]
    recovered_team = recovered_team.fillna(p.fumble_recovery_2_team).fillna(p.fumble_recovery_1_team)
    recovered = kick_actions & recovered_team.eq(actor) & ~event.eq("kick_made")
    recovered |= kickoff & _number(p, "own_kickoff_recovery").eq(1)
    event.loc[recovered] = "kick_recovered"
    blocked = a.eq("punt") & _number(p, "punt_blocked").eq(1)
    blocked |= a.eq("field_goal") & p.field_goal_result.eq("blocked")
    ambiguous_blocked = blocked & ~(recovered_team.eq(actor) | recovered_team.eq(opponent))
    event.loc[two] = "two_point_fail"
    event.loc[two & p.two_point_conv_result.eq("success")] = "two_point_success"
    event.loc[penalty] = "penalty"
    # Official successful scoring results stand even when a post-play/declined penalty is recorded.
    event.loc[a.eq("field_goal") & p.field_goal_result.eq("made")] = "kick_made"
    event.loc[a.eq("extra_point") & p.extra_point_result.eq("good")] = "kick_made"
    event.loc[two & p.two_point_conv_result.eq("success")] = "two_point_success"
    event.loc[_number(p, "safety").eq(1)] = "safety"
    td = _number(p, "touchdown").eq(1)
    event.loc[td & p.td_team.eq(actor)] = "offense_td"
    event.loc[td & p.td_team.eq(opponent)] = "defense_td"
    defensive_try = (_number(p, "defensive_two_point_conv").eq(1)
                     | _number(p, "defensive_extra_point_conv").eq(1))
    event.loc[defensive_try] = "defensive_two_point"
    # Gain measures end position after returns and accepted enforcement, in original actor coordinates.
    gain = pd.Series(np.nan, index=p.index)
    gain_source = pd.Series(None, index=p.index, dtype=object)
    gain.loc[reliable_next] = (field - next_field).loc[reliable_next]
    gain_source.loc[reliable_next] = "next_physical_record"
    scrimmage = a.isin(["run", "dropback", "kneel", "spike"])
    clean_scrimmage = scrimmage & ~penalty & ~_number(p, "interception").eq(1) & ~_number(p, "fumble_lost").eq(1)
    gained = pd.to_numeric(p.yards_gained, errors="coerce")
    gain.loc[clean_scrimmage] = gained.loc[clean_scrimmage]
    gain_source.loc[clean_scrimmage & gained.notna()] = "yards_gained"
    # A score itself determines its endpoint even at the end of a half/game.
    gain.loc[event.eq("offense_td")] = field.loc[event.eq("offense_td")]
    gain.loc[event.isin(["defense_td", "safety"])] = field.loc[event.isin(["defense_td", "safety"])] - 100
    gain_source.loc[event.isin(["offense_td", "defense_td", "safety"])] = "scoring_endpoint"
    # Trys/FG makes end the phase: their next kickoff spot is not physical displacement.
    terminal_kick = a.eq("field_goal") & event.eq("kick_made")
    try_action = a.isin(["extra_point", "two_point_run", "two_point_pass"])
    gain.loc[terminal_kick | try_action] = 0
    gain_source.loc[terminal_kick | try_action] = "phase_end_no_displacement"
    # NFL touchbacks have a known field spot when the source supplies a next physical record.
    # Do not hard-code kickoff touchback rules across the 2024/2025 changes.
    intrinsic_change = _number(p, "interception").eq(1) | _number(p, "fumble_lost").eq(1)
    intrinsic_change.loc[a.isin(["punt", "kickoff"])] = True
    intrinsic_change.loc[a.eq("field_goal")] = ~event.loc[a.eq("field_goal")].eq("kick_made")
    intrinsic_change.loc[event.eq("kick_recovered")] = False
    intrinsic_change.loc[event.isin(["offense_td", "defense_td", "safety", "defensive_two_point"])] = False
    offense_points = pd.Series(0, index=p.index)
    defense_points = pd.Series(0, index=p.index)
    offense_points.loc[event.eq("offense_td")] = 6
    defense_points.loc[event.eq("defense_td")] = 6
    defense_points.loc[event.eq("safety")] = 2
    offense_points.loc[a.eq("field_goal") & event.eq("kick_made")] = 3
    offense_points.loc[a.eq("extra_point") & event.eq("kick_made")] = 1
    offense_points.loc[event.eq("two_point_success")] = 2
    defense_points.loc[event.eq("defensive_two_point")] = 2
    penalty_side = pd.Series("none", index=p.index)
    penalty_side.loc[penalty & p.penalty_team.eq(actor)] = "offense"
    penalty_side.loc[penalty & p.penalty_team.eq(opponent)] = "defense"
    penalty_side.loc[penalty & ~p.penalty_team.eq(actor) & ~p.penalty_team.eq(opponent)] = "unknown"
    gap = _number(p, "game_seconds_remaining", np.nan) - pd.to_numeric(next_rows.game_seconds_remaining)
    gap = gap.where(same_half & gap.between(0, 120))
    out = pd.DataFrame({
        "season": p.season, "game_id": p.game_id, "play_id": p.play_id,
        "source_row": p._source_row, "source_order_sequence": p.order_sequence,
        "action": a, "yardline_100": field, "event": event, "gain": gain,
        "source_posteam": actor, "source_defteam": opponent,
        "source_yardline_100": p.yardline_100, "next_yardline_100": field - gain,
        "possession_changed": intrinsic_change, "observed_next_possession_changed": next_actor_opponent,
        "offense_points": offense_points, "defense_points": defense_points,
        "penalty": penalty, "penalty_type": p.penalty_type,
        "penalty_yards": pd.to_numeric(p.penalty_yards), "penalty_side": penalty_side,
        "first_down_penalty": penalty & penalty_side.eq("defense") & p.penalty_type.isin([
            "Defensive Pass Interference", "Defensive Holding", "Illegal Contact", "Roughing the Passer",
            "Roughing the Kicker", "Unnecessary Roughness", "Face Mask"]),
        "observed_first_down_penalty": _number(p, "first_down_penalty").eq(1),
        "incomplete_pass": _number(p, "incomplete_pass").eq(1),
        "out_of_bounds": _number(p, "out_of_bounds").eq(1),
        "touchback": _number(p, "touchback").eq(1),
        "kick_distance": pd.to_numeric(p.kick_distance), "return_yards": pd.to_numeric(p.return_yards),
        "observed_next_snap_seconds": gap, "gain_source": gain_source,
    })
    valid_event = pd.Series([ac is not None and ev in ACTION_EVENTS.get(ac, ())
                            for ac, ev in zip(a, event, strict=True)], index=p.index)
    valid_gain = gain.notna() & gain.between(field - 100, field) & np.isclose(gain, gain.round())
    # Phase-ending try gains are set to zero; raw scoring endpoints are not modeled as yards.
    ambiguous_blocked &= ~event.isin(["offense_td", "defense_td", "safety"])
    keep = eligible & valid_event & valid_gain & ~ambiguous_blocked
    reasons = pd.Series("included", index=p.index)
    reasons.loc[~a.notna()] = "administrative_or_unsupported_play_type"
    reasons.loc[a.notna() & ~eligible] = "missing_actor_or_field_position"
    reasons.loc[eligible & ~valid_event] = "unsupported_event_for_action"
    reasons.loc[eligible & valid_event & gain.isna()] = "unknown_enforced_endpoint"
    reasons.loc[eligible & valid_event & gain.notna() & ~valid_gain] = "invalid_enforced_endpoint"
    reasons.loc[eligible & ambiguous_blocked] = "ambiguous_blocked_kick_recovery"
    out = out.loc[keep].copy()
    out["season"] = out.season.astype(int)
    out["gain"] = out.gain.astype(int)
    out["gain_bin"] = gain_bin(out.gain)
    out["target"] = out.event + "|" + out.gain_bin
    audit = {
        "raw_rows": len(p), "prepared_rows": len(out),
        "ordering": ordering,
        "duplicate_order_sequence": int(p.duplicated(["game_id", "order_sequence"]).sum()),
        "clock_increases_within_half": p.loc[clock_delta.gt(0), ["game_id", "play_id"]].assign(
            seconds_increased=clock_delta.loc[clock_delta.gt(0)]).to_dict(orient="records"), "raw_games": int(p.game_id.nunique()),
        "prepared_games": int(out.game_id.nunique()), "row_disposition": reasons.value_counts().to_dict(),
        "raw_play_type_counts": p.play_type.fillna("null").value_counts().to_dict(),
        "action_counts": out.action.value_counts().to_dict(),
        "event_counts": out.event.value_counts().to_dict(),
        "gain_source_counts": out.gain_source.value_counts().to_dict(),
        "quarantined_keys": p.loc[a.notna() & ~keep, ["game_id", "play_id"]].assign(
            reason=reasons.loc[a.notna() & ~keep]).to_dict(orient="records"),
        "warnings": ["Snap gap is observed policy-dependent elapsed time, not live-play duration.",
                     "unattributed_penalty is an exogenous diagnostic, not a selectable action.",
                     "Broad realized action labels cannot identify intended trick plays or defensive calls."],
    }
    return out.reset_index(drop=True), audit


def _participation_audit(root: Path, frame: pd.DataFrame) -> dict[str, Any]:
    reports = {}
    for season in sorted(frame.season.unique()):
        path = root / "data/explainable/raw" / f"pbp_participation_{season}.parquet"
        if not path.exists():
            continue
        part = pd.read_parquet(path)
        keys = ["nflverse_game_id", "play_id"]
        duplicates = int(part.duplicated(keys).sum())
        if duplicates:
            raise ValueError(f"Duplicate participation keys: {path}")
        subset = frame.loc[frame.season.eq(season), ["game_id", "play_id", "action"]]
        joined = subset.merge(part, how="left", left_on=["game_id", "play_id"], right_on=keys, validate="1:1")
        fields = {}
        for name in ["offense_formation", "offense_personnel", "defenders_in_box", "defense_personnel",
                     "number_of_pass_rushers", "route", "defense_man_zone_type", "defense_coverage_type"]:
            if name in joined:
                present = joined[name].notna() & joined[name].astype(str).str.strip().ne("")
                fields[name] = {"nonmissing": int(present.sum()), "fraction": float(present.mean()),
                                "examples": joined.loc[present, name].value_counts().head(12).to_dict()}
        reports[str(season)] = {"source_rows": len(part), "duplicate_keys": duplicates,
                                "prepared_rows": len(joined),
                                "matched_rows": int(joined.nflverse_game_id.notna().sum()), "fields": fields}
    return reports


def prepare_dataset(root: Path, seasons: tuple[int, ...] = tuple(range(2018, 2026))) -> tuple[
    pd.DataFrame, dict[str, Any], dict[str, Any]
]:
    root = root.resolve()
    processed = root / "data/explainable/processed"
    processed.mkdir(parents=True, exist_ok=True)
    frames, audits, source_files, sources = [], {}, [], []
    for season in seasons:
        path = root / "data/explainable/raw" / f"play_by_play_{season}.parquet"
        columns = [c for c in RAW_COLUMNS if c in pq.read_schema(path).names]
        frame, audit = prepare_frame(pd.read_parquet(path, columns=columns))
        frames.append(frame)
        audits[str(season)] = audit
        source_files.append(path)
    for season in seasons:
        path = root / "data/explainable/raw" / f"pbp_participation_{season}.parquet"
        if path.exists():
            source_files.append(path)
    for path in source_files:
        participation = "participation" in path.name
        url = ("https://github.com/nflverse/nflverse-data/releases/download/"
               f"{'pbp_participation' if participation else 'pbp'}/{path.name}")
        metadata = path.with_suffix(".provenance.json")
        if metadata.exists():
            source = json.loads(metadata.read_text())
            if source.get("sha256") != digest(path):
                raise ValueError(f"Download provenance hash does not match {path}")
        else:
            source = {"url": url, "retrieved_at": None,
                      "first_registered_at": datetime.now(UTC).isoformat(),
                      "retrieval_note": "Preexisting local snapshot; retrieval time was not recorded.",
                      "sha256": digest(path)}
        source.update({"attribution": "FTN Data via nflverse" if participation else "nflverse / nflfastR",
                       "license": "CC-BY-SA-4.0" if participation else "See upstream terms; no blanket license assumed",
                       "license_reference": "https://nflreadr.nflverse.com/reference/load_participation.html"
                       if participation else "https://github.com/nflverse/nflverse-data"})
        sources.append(source)
    combined = pd.concat(frames, ignore_index=True)
    audit = {"seasons": audits, "participation": _participation_audit(root, combined),
             "total_prepared_rows": len(combined), "predictors": FEATURES,
             "special_teams_regimes": {
                 "2018-2023": "Historical kickoff; touchbacks generally at receiving 25.",
                 "2024": "Dynamic kickoff introduced; qualifying end-zone touchbacks at receiving 30.",
                 "2025": "Dynamic kickoff retained; qualifying end-zone touchbacks at receiving 35.",
                 "benchmark_implication": "Kickoffs in validation/test are out of training regime. "
                 "A stationary action/field model cannot identify these changes. "
                 "Use explicit rules and collect current-regime data before deployment."},
             "policy_exclusions": ["down", "ydstogo", "clock", "score", "timeouts", "quarter", "goal_to_go",
                                   "team identifiers", "observed next possession", "observed snap gap"]}
    destination = processed / "transitions.parquet"
    combined.to_parquet(destination, index=False)
    write_json(processed / "audit.json", audit)
    manifest = register_dataset(root, source_files + [destination], sources=sources,
                               recipe={"version": 1, "name": "physical-outcomes-2018-2025-v1",
                                       "seasons": list(seasons), "predictors": FEATURES,
                                       "gain_edges": [str(v) for v in GAIN_EDGES],
                                       "action_events": ACTION_EVENTS,
                                       "endpoint": "original_actor_enforced_displacement",
                                       "ordering": "order_sequence_then_original_row",
                                       "recoveries": "explicit_raw_recovery_only_never_next_possession",
                                       "clock": "diagnostic_only_not_a_target"},
                               destination=processed / "manifest.json")
    return combined, manifest, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--seasons", nargs="+", type=int, default=list(range(2018, 2026)))
    args = parser.parse_args()
    frame, manifest, _audit = prepare_dataset(args.root, tuple(args.seasons))
    print(json.dumps({"rows": len(frame), "dataset_id": manifest["dataset_id"],
                      "audit": str(args.root / "data/explainable/processed/audit.json"),
                      "action_counts": frame.action.value_counts().to_dict()}, indent=2))


if __name__ == "__main__":
    main()
