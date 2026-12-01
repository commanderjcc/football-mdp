"""Outcome-only penalty attribution audit; no narrative or tactical predictors.

A PBP record is not a counted ready-for-play decision opportunity. Narrative
labels provide evidence, not verified intended calls or a complete officiating feed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_transition.explainable.tracking import digest, register_dataset, write_json

YEARS = tuple(range(2018, 2025))
RULES = {
    "version": 1,
    "candidate": "penalty flag1 OR narrative penalty/penalties/offsetting mention; all other raw rows retained for denominators",
    "clauses": "case-insensitive 'Penalty on' boundaries; separate declined/offsetting/enforced/flagged/unknown evidence",
    "no_snap": "no_play/NoPlay, no live evidence, and explicit before-snap text or FalseStart/Encroachment/NeutralZoneInfraction/DelayOfGame",
    "live_evidence": "raw live play_type, or explicit pre-foul pass/sack/scramble/run-location/kick/aborted-play narrative",
    "action": "raw broad action or explicit pre-foul realized play narrative; not inferred from foul name, formation or next play",
    "unknown": "unresolved timing/actor/disposition/action retained; no narrative evidence is treated as proof of a snap or no-snap",
    "denominator": "PBP physical-action records, not ready-for-play or latent intended-action exposures",
    "nullification": "live evidence plus no_play/NoPlay/NULLIFIED and not declined-only; accepted and offsetting distinguished separately",
    "model_features": ["chosen_action", "yardline_100"],
    "outcome_only_fields": ["desc", "penalty_type", "penalty_team", "penalty_yards", "next_state", "raw_play_type", "qb_scramble"],
    "no_hazard_claim": "Identification audit/allocations only; no unbiased action-conditioned penalty hazard inferred from observed-action subset",
}
RAW_COLUMNS = ["season", "game_id", "play_id", "order_sequence", "play_type", "desc", "penalty", "penalty_type",
               "penalty_team", "penalty_yards", "posteam", "defteam", "yardline_100", "play_deleted", "qb_dropback",
               "qb_scramble", "qb_kneel", "qb_spike", "two_point_attempt", "first_down_penalty"]
NO_SNAP_TYPES = {"False Start", "Encroachment", "Neutral Zone Infraction", "Delay of Game", "Defensive Delay of Game"}
LIVE_TYPES = {"run", "pass", "punt", "kickoff", "field_goal", "extra_point", "qb_kneel", "qb_spike"}


def disposition_evidence(description: Any, flag: bool) -> dict[str, Any]:
    text = description if isinstance(description, str) else ""
    pieces = re.split(r"\bpenalty on\s+", text, flags=re.IGNORECASE)[1:]
    statuses, teams, snippets = [], [], []
    for piece in pieces:
        if re.search(r"\boffset(?:ting|s|ted)?\b", piece, re.IGNORECASE):
            status = "offsetting"
        elif re.search(r"\bdeclined\b", piece, re.IGNORECASE):
            status = "declined"
        elif re.search(r"\benforced\b", piece, re.IGNORECASE):
            status = "explicit_enforcement"
        elif len(pieces) == 1 and flag:
            status = "single_flagged_acceptance_not_independently_verified"
        else:
            status = "unresolved"
        statuses.append(status)
        match = re.match(r"([A-Z]{2,3})(?:-|,|\s)", piece)
        teams.append(match[1] if match else None)
        snippets.append(piece)
    unique = set(statuses)
    if not statuses:
        row = "flagged_no_parseable_clause" if flag else "mention_without_parseable_clause"
    elif unique == {"declined"}:
        row = "declined_only"
    elif unique == {"offsetting"}:
        row = "offsetting_only"
    elif unique <= {"explicit_enforcement", "single_flagged_acceptance_not_independently_verified"}:
        row = "accepted_evidence"
    elif "offsetting" in unique:
        row = "compound_with_offsetting"
    elif "declined" in unique and unique & {"explicit_enforcement", "single_flagged_acceptance_not_independently_verified"}:
        row = "mixed_accepted_and_declined"
    else:
        row = "unresolved_or_compound"
    return {"disposition": row, "clause_count": len(pieces), "clause_statuses": statuses,
            "clause_teams": teams, "clauses": snippets}


def audit_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = raw.copy().reset_index(drop=True)
    for name in RAW_COLUMNS:
        if name not in p:
            p[name] = np.nan
    if p.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate raw PBP keys")
    description = p.desc.astype("string").fillna("")
    flag = pd.to_numeric(p.penalty, errors="coerce").eq(1)
    mention = description.str.contains(r"\bpenalt(?:y|ies)\b|\boffsetting\b", case=False, regex=True)
    candidate = flag | mention
    # Only action text before the first foul clause can identify a realized play.
    prefix = description.str.split(r"(?i)\bpenalty on\b", n=1, regex=True).str[0]
    scrambled = prefix.str.contains(r"\bscrambl(?:e|es|ed)\b", case=False, regex=True)
    passed = prefix.str.contains(r"\bpass(?:es)?\b|\bsacked\b|\bscrambl(?:e|es|ed)\b", case=False, regex=True)
    rushed = prefix.str.contains(r"\b(?:left|right) (?:end|guard|tackle)\b|\bup the middle\b", case=False, regex=True)
    kneel = prefix.str.contains(r"\bkneels\b|\bknelt\b", case=False, regex=True)
    spike = prefix.str.contains(r"\bspikes\b|\bspiked\b", case=False, regex=True)
    punt = prefix.str.contains(r"\bpunts? \d", case=False, regex=True)
    field_goal = prefix.str.contains(r"\d+ yard field goal|field goal is", case=False, regex=True)
    kickoff = prefix.str.contains(r"\bkicks? \d+ yards? from", case=False, regex=True)
    extra = prefix.str.contains(r"\bextra point\b", case=False, regex=True)
    aborted = prefix.str.contains(r"\baborted\b", case=False, regex=True)
    action = pd.Series("unknown", index=p.index)
    basis = pd.Series("unidentified", index=p.index)
    mapping = {"run": "run", "pass": "dropback", "punt": "punt", "field_goal": "field_goal",
               "kickoff": "kickoff", "extra_point": "extra_point", "qb_kneel": "kneel", "qb_spike": "spike"}
    for source, value in mapping.items():
        take = p.play_type.eq(source)
        action.loc[take], basis.loc[take] = value, "raw_observed_broad_action"
    numeric = lambda name: pd.to_numeric(p[name], errors="coerce").fillna(0)
    action.loc[p.play_type.eq("run") & (numeric("qb_scramble").eq(1)|numeric("qb_dropback").eq(1))] = "dropback"
    for mask, value in [(field_goal, "field_goal"), (kickoff, "kickoff"), (punt, "punt"), (extra, "extra_point"),
                        (rushed, "run"), (passed, "dropback"), (kneel, "kneel"), (spike, "spike")]:
        take = action.eq("unknown") & mask & candidate
        action.loc[take], basis.loc[take] = value, "explicit_pre_foul_narrative_broad_action"
    # Only explicit scrambles override a raw run; a later lateral/pass mention is not a designed-call label.
    action.loc[action.eq("run") & scrambled] = "dropback"
    conflict = basis.eq("explicit_pre_foul_narrative_broad_action") & passed & rushed & ~scrambled
    action.loc[conflict], basis.loc[conflict] = "unknown", "conflicting_pre_foul_action_tokens"
    action.loc[numeric("qb_kneel").eq(1)] = "kneel"
    action.loc[numeric("qb_spike").eq(1)] = "spike"
    try_play = numeric("two_point_attempt").eq(1)
    action.loc[try_play & action.eq("run")] = "two_point_run"
    action.loc[try_play & action.eq("dropback")] = "two_point_pass"
    nullified = p.play_type.eq("no_play") | description.str.contains(r"\bno play\b|\bnullified\b", case=False, regex=True)
    live = p.play_type.isin(LIVE_TYPES) | passed | rushed | kneel | spike | punt | field_goal | kickoff | extra | aborted
    before_snap = description.str.contains(r"\bprior to (?:the )?snap\b|\bbefore (?:the )?snap\b", case=False, regex=True)
    no_snap = candidate & nullified & ~live & (p.penalty_type.isin(NO_SNAP_TYPES)|before_snap)
    snap_conflict = candidate & nullified & live & (p.penalty_type.isin(NO_SNAP_TYPES)|before_snap)
    postplay = description.str.contains(r"\bafter (?:the )?play\b|\bbetween downs\b|\bdead ball\b|\bdead-ball\b", case=False, regex=True)
    timing = pd.Series("not_a_penalty_candidate", index=p.index)
    timing.loc[candidate] = "snap_or_timing_unresolved"
    timing.loc[candidate & live & ~nullified] = "live_play_evidence_not_nullified"
    timing.loc[candidate & live & nullified] = "live_play_nullification_evidence"
    timing.loc[candidate & postplay] = "postplay_or_deadball_text_evidence"
    timing.loc[no_snap] = "presnap_no_snap_evidence"
    timing.loc[snap_conflict] = "conflicting_snap_evidence"
    # Retain literal live/nullified/postplay flags even when display categories differ.
    parsed = {i: disposition_evidence(p.desc.iloc[i], bool(flag.iloc[i])) for i in p.index[candidate]}
    dispositions = pd.Series("no_candidate", index=p.index)
    clause_count = pd.Series(0, index=p.index)
    clause_teams_known = pd.Series(False, index=p.index)
    clause_actor_sides_known = pd.Series(False, index=p.index)
    clause_rows = []
    foul_vocabulary = sorted(p.penalty_type.dropna().astype(str).unique(), key=len, reverse=True)
    actor, opponent = p.posteam.copy(), p.defteam.copy()
    ko = action.eq("kickoff")
    actor.loc[ko], opponent.loc[ko] = p.loc[ko, "defteam"], p.loc[ko, "posteam"]
    field = pd.to_numeric(p.yardline_100, errors="coerce")
    field.loc[ko] = 100-field[ko]
    for i, evidence in parsed.items():
        dispositions.iloc[i] = evidence["disposition"]
        clause_count.iloc[i] = evidence["clause_count"]
        teams = evidence["clause_teams"]
        ac = actor.iloc[i] if pd.notna(actor.iloc[i]) else None
        op = opponent.iloc[i] if pd.notna(opponent.iloc[i]) else None
        clause_teams_known.iloc[i] = bool(teams) and all(team is not None for team in teams)
        clause_actor_sides_known.iloc[i] = action.iloc[i] != "unknown" and bool(teams) and ac is not None and op is not None and all(team is not None and team in {ac, op} for team in teams)
        for j, (status, team, clause) in enumerate(zip(evidence["clause_statuses"], teams, evidence["clauses"], strict=True)):
            foul_type = next((name for name in foul_vocabulary if re.search(r",\s*"+re.escape(name)+r"(?:,|\.)", clause, re.IGNORECASE)), None)
            yards = re.search(r",\s*(\d+)\s+yards?\b", clause, re.IGNORECASE)
            clause_rows.append({"season": p.season.iloc[i], "game_id": p.game_id.iloc[i], "play_id": p.play_id.iloc[i],
                                "clause_index": j, "status": status, "team_token": team,
                                "relative_side": "actor" if team is not None and team == ac else "opponent" if team is not None and team == op else "unknown",
                                "clause_text": clause, "listed_foul_type": foul_type,
                                "listed_yards_not_net_enforcement": int(yards[1]) if yards else None,
                                "enforcement_spot_text": bool(re.search(r"\benforced at\b", clause, re.IGNORECASE))})
    valid_actor = actor.notna() & opponent.notna() & actor.ne(opponent)
    valid_field = field.between(.01, 99.99)
    deleted = numeric("play_deleted").eq(1)
    declined_only = dispositions.eq("declined_only")
    live_nullified = candidate & live & nullified & ~declined_only & ~no_snap & ~snap_conflict
    ordinary_known = action.isin(["run", "dropback"]) & ~try_play & valid_actor & valid_field & ~deleted
    # Do not turn administrative rows with borrowed narration into a clean-play denominator.
    ordinary_record = ordinary_known & ~snap_conflict & (p.play_type.isin(["run", "pass"]) | (candidate & live))
    possible_unknown = (candidate & action.eq("unknown") & ~try_play & valid_actor & valid_field & ~deleted
                        & ~no_snap & ~declined_only & (nullified | ~live))
    single_fields = (p.penalty_type.notna() & p.penalty_team.notna() & pd.to_numeric(p.penalty_yards, errors="coerce").notna())
    out = pd.DataFrame({"season": p.season, "game_id": p.game_id, "play_id": p.play_id,
                        "raw_play_type": p.play_type.fillna("null"), "order_sequence": p.order_sequence,
                        "yardline_100": field, "candidate": candidate, "penalty_flag": flag, "narrative_mention": mention,
                        "observed_action": action, "action_basis": basis, "timing_evidence": timing,
                        "live_evidence": live, "no_snap_evidence": no_snap, "snap_evidence_conflict": snap_conflict, "nullification_text_or_code": nullified,
                        "postplay_text": postplay, "disposition": dispositions, "clause_count": clause_count,
                        "clause_teams_known": clause_teams_known, "clause_actor_sides_known": clause_actor_sides_known,
                        "source_actor": actor, "source_opponent": opponent,
                        "actor_role_basis": np.where(ko, "identified_kickoff_kicker", np.where(action.ne("unknown"), "identified_action_source_possession", "nominal_source_possession_unknown_phase")),
                        "penalty_type": p.penalty_type, "penalty_team": p.penalty_team,
                        "penalty_yards": pd.to_numeric(p.penalty_yards, errors="coerce"),
                        "structured_single_fields_present": single_fields,
                        "source_penalty_side_known": p.penalty_team.eq(actor)|p.penalty_team.eq(opponent),
                        "live_nullified_penalty": live_nullified,
                        "ordinary_record_with_known_broad_action": ordinary_record,
                        "potential_unknown_action_nullification": possible_unknown,
                        "deleted": deleted, "valid_actor_and_field": valid_actor & valid_field})
    out["season"] = out.season.astype(int)
    clauses = pd.DataFrame(clause_rows, columns=["season", "game_id", "play_id", "clause_index", "status", "team_token", "relative_side", "clause_text", "listed_foul_type", "listed_yards_not_net_enforcement", "enforcement_spot_text"])
    return out, clauses


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    p = frame.loc[frame.candidate]
    known = frame.loc[frame.ordinary_record_with_known_broad_action]
    counts = {action: {"records": int(known.observed_action.eq(action).sum()),
                       "nullified_records": int((known.observed_action.eq(action)&known.live_nullified_penalty).sum())}
              for action in ["run", "dropback"]}
    missing = p.loc[p.observed_action.eq("unknown")]
    return {"raw_rows": len(frame), "raw_type_counts": frame.raw_play_type.value_counts().to_dict(),
            "candidate_rows": len(p), "penalty_flag_rows": int(p.penalty_flag.sum()),
            "mention_without_flag_rows": int((p.narrative_mention&~p.penalty_flag).sum()),
            "deleted_candidates": int(p.deleted.sum()), "timing_counts": p.timing_evidence.value_counts().to_dict(),
            "disposition_counts": p.disposition.value_counts().to_dict(),
            "timing_by_disposition": pd.crosstab(p.timing_evidence, p.disposition).to_dict(),
            "action_basis_counts": p.action_basis.value_counts().to_dict(),
            "known_broad_action_candidates": int(p.observed_action.ne("unknown").sum()),
            "unknown_action_candidates": len(missing), "known_no_snap_candidates": int(p.no_snap_evidence.sum()),
            "conflicting_snap_evidence": int(p.snap_evidence_conflict.sum()),
            "potential_unknown_action_pool": int(p.potential_unknown_action_nullification.sum()),
            "unknown_action_by_penalty_type": missing.penalty_type.fillna("missing").value_counts().to_dict(),
            "ordinary_action_record_counts": counts,
            "identifiability": {"source_actor_and_field": int(p.valid_actor_and_field.sum()),
                                "structured_team": int(p.penalty_team.notna().sum()),
                                "structured_type": int(p.penalty_type.notna().sum()),
                                "structured_yards": int(p.penalty_yards.notna().sum()),
                                "structured_fields_and_single_clause": int((p.structured_single_fields_present&p.clause_count.eq(1)).sum()),
                                "all_clause_teams_parsed": int(p.clause_teams_known.sum()),
                                "all_clause_actor_sides_known": int(p.clause_actor_sides_known.sum()),
                                "multiple_clauses": int(p.clause_count.gt(1).sum()),
                                "prepared_endpoint_available": int(p.prepared_endpoint_available.sum()) if "prepared_endpoint_available" in p else 0,
                                "true_ready_for_play_opportunities": None, "verified_intended_action": None,
                                "full_compound_enforcement_and_clock": None},
            "not_identified": ["No complete intended run/pass labels before every accepted/offsetting/deadball event",
                               "No ready-for-play opportunity count or risk duration for no-snap/deadball exposure",
                               "One structured foul tuple cannot encode every compound/disposition/clock ruling",
                               "Conflicting no-snap foul types and live narrative are retained outside clean ordinary-record fractions"]}


def allocation_sensitivity(frame: pd.DataFrame, *, include_no_snap: bool = False) -> list[dict]:
    known = frame.loc[frame.ordinary_record_with_known_broad_action]
    nr = int(known.observed_action.eq("run").sum())
    npass = int(known.observed_action.eq("dropback").sum())
    kr = int((known.observed_action.eq("run")&known.live_nullified_penalty).sum())
    kp = int((known.observed_action.eq("dropback")&known.live_nullified_penalty).sum())
    pool = frame.potential_unknown_action_nullification.copy()
    if include_no_snap:
        pool |= frame.candidate & frame.no_snap_evidence & frame.observed_action.eq("unknown") & frame.valid_actor_and_field & ~frame.deleted
    m = int(pool.sum())
    result = []
    fractions = [("observed_subset_only_not_population_hazard", None), ("none_of_pool_are_ordinary_live_nullifications", -1),
                 ("all_pool_assumed_run_nullifications", 1.), ("pool75percent_run", .75),
                 ("pool50percent_run", .5), ("pool25percent_run", .25),
                 ("all_pool_assumed_dropback_nullifications", 0.),
                 ("allocate_by_observed_action_record_fraction", nr/(nr+npass) if nr+npass else .5)]
    for name, fraction in fractions:
        r = 0. if fraction is None or fraction < 0 else m*fraction
        p = 0. if fraction is None or fraction < 0 else m*(1-fraction)
        run_rate = (kr+r)/(nr+r) if nr+r else None
        pass_rate = (kp+p)/(npass+p) if npass+p else None
        result.append({"scenario": name, "pool_kind": "no_snap_plus_uncertain_records_one_opportunity_assumption" if include_no_snap else "possibly_live_unknown_action_records", "unknown_pool": m, "assumed_pool_run_fraction": fraction,
                       "run_records": nr, "dropback_records": npass, "known_run_nullifications": kr,
                       "known_dropback_nullifications": kp, "allocated_run_records": r, "allocated_dropback_records": p,
                       "run_nullification_record_fraction": run_rate, "dropback_nullification_record_fraction": pass_rate,
                       "run_minus_dropback": run_rate-pass_rate if run_rate is not None and pass_rate is not None else None,
                       "status": "assumption-dependent record fractions; not identified hazards or sharp bounds"})
    return result


def prepare_audit(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    root = root.resolve()
    output = root/"data/explainable/penalties"
    output.mkdir(exist_ok=True)
    frames, clauses, files, sources = [], [], [], []
    for year in YEARS:
        path = root/f"data/explainable/raw/play_by_play_{year}.parquet"
        f, c = audit_frame(pd.read_parquet(path, columns=RAW_COLUMNS))
        frames.append(f)
        clauses.append(c)
        metadata = json.loads(path.with_suffix(".provenance.json").read_text())
        if metadata["sha256"] != digest(path):
            raise ValueError("Raw snapshot/provenance hash mismatch")
        metadata.update({"attribution": "nflverse/nflfastR; narrative and structured records retained unchanged",
                         "terms_reference": "https://nflverse.nflverse.com/"})
        files.append(path)
        sources.append(metadata)
    combined, clause_frame = pd.concat(frames, ignore_index=True), pd.concat(clauses, ignore_index=True)
    original = root/"data/explainable/processed/transitions.parquet"
    original_manifest = json.loads((original.parent/"manifest.json").read_text())
    if digest(original) != next(f["sha256"] for f in original_manifest["files"] if f["path"] == str(original.relative_to(root))):
        raise ValueError("Original outcome bytes changed")
    endpoint = pd.read_parquet(original, filters=[("season", "<=", 2024)], columns=["game_id", "play_id", "gain", "gain_source"])
    endpoint = endpoint.rename(columns={"gain": "prepared_gain", "gain_source": "prepared_gain_source"})
    combined = combined.merge(endpoint, on=["game_id", "play_id"], how="left", validate="1:1")
    combined["prepared_endpoint_available"] = combined.prepared_gain.notna()
    combined.to_parquet(output/"records.parquet", index=False)
    clause_frame.to_parquet(output/"clauses.parquet", index=False)
    audit = {"rules": RULES, "overall": summarize(combined),
             "seasons": {str(y): summarize(combined.loc[combined.season.eq(y)]) for y in YEARS},
             "clause_status_counts": clause_frame.status.value_counts().to_dict(),
             "clause_fields": {"type_parsed_against_season_vocabulary": int(clause_frame.listed_foul_type.notna().sum()),
                               "listed_yardage_token": int(clause_frame.listed_yards_not_net_enforcement.notna().sum()),
                               "enforcement_spot_text": int(clause_frame.enforcement_spot_text.sum())},
             "clauses": len(clause_frame), "2025": "not opened, joined, fitted or scored"}
    write_json(output/"audit.json", audit)
    manifest = register_dataset(root, files+[original, output/"records.parquet", output/"clauses.parquet"], sources=sources,
                                recipe={"version": 1, "years": YEARS, "rules": RULES,
                                        "original_endpoint_dataset_id": original_manifest["dataset_id"],
                                        "transform_sha256": digest(Path(__file__))}, destination=output/"manifest.json")
    return combined, clause_frame, manifest, audit
