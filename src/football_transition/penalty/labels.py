"""Identify one-foul scrimmage opportunities from nflverse records."""

from __future__ import annotations

import re

import pandas as pd

from football_transition.core.live_time import POSSIBLE_PRE_SNAP_FOULS, PRE_SNAP_FOULS

from .model import context
from .rules import Side

EXCLUDED_FLAGS = (
    "punt_attempt", "kickoff_attempt", "field_goal_attempt", "extra_point_attempt",
    "two_point_attempt", "qb_kneel", "qb_spike", "play_deleted", "special_teams_play",
)
COLUMNS = (
    "season", "game_id", "play_id", "play_type", "qtr", "down", "ydstogo", "yardline_100",
    "posteam", "defteam", "home_team", "desc", "qb_dropback", "pass_length",
    "penalty", "penalty_team", "penalty_type", "penalty_yards", "safety", *EXCLUDED_FLAGS,
)
PENALTY = re.compile(r"\bpenalty\s+(?:on\s+([^,]+),\s*([^,.;]+)|declined\b)", re.IGNORECASE)
FLAG = re.compile(r"\bpenalty on\b|\bpenalty declined\b|\boffsetting\b", re.IGNORECASE)
EXCLUDED_NARRATIVE = re.compile(
    r"\b(?:punts?|kickoffs?|kicks (?:on|\d+ yards)|field goal|extra point|two-point|"
    r"spikes?|kneels?|fair catch|free kick)\b", re.IGNORECASE,
)
PASS = re.compile(r"\b(?:pass(?:es)?|sacked|scrambles?)\b", re.IGNORECASE)
RUN = re.compile(r"\b(?:left|right) (?:end|guard|tackle)\b|\bup the middle\b", re.IGNORECASE)
DEPTH = re.compile(r"\bpass(?:es)?(?: incomplete)? (short|deep)\b", re.IGNORECASE)
SNAP_PREFIX = re.compile(
    r"\b(?:pass(?:es)?|sacked|scrambles?|aborted|fumbles?|tackled)\b|\bfor (?:-?\d+ yards?|no gain)\b",
    re.IGNORECASE,
)
POTENTIAL_WHISTLE = re.compile(
    rf"{POSSIBLE_PRE_SNAP_FOULS}|Illegal Formation|(?:Offensive )?Offside|Too Many Men on Field",
    re.IGNORECASE,
)
CERTAIN_WHISTLE = re.compile(PRE_SNAP_FOULS, re.IGNORECASE)

OFFENSE_FAMILIES = {
    "offensive holding": "offense_holding_10",
    "offensive pass interference": "offense_pass_interference_10",
    "intentional grounding": "intentional_grounding",
    **dict.fromkeys((
        "illegal shift", "illegal motion", "ineligible downfield pass", "illegal formation",
        "offensive offside", "offensive too many men on field", "illegal substitution", "illegal touch pass",
    ), "offense_live_5"),
}
DEFENSE_FAMILIES = {
    "defensive pass interference": "defense_pass_interference",
    **dict.fromkeys(("defensive holding", "illegal contact", "illegal use of hands"), "defense_holding_5"),
    **dict.fromkeys((
        "defensive offside", "defensive too many men on field", "illegal substitution",
    ), "defense_live_5_no_first"),
}
PERSONAL = frozenset({
    "roughing the passer", "unnecessary roughness", "face mask", "horse collar tackle", "taunting",
    "unsportsmanlike conduct", "illegal blindside block", "tripping", "low block", "chop block",
    "lowering the head to make forcible contact", "illegal crackback", "illegal peelback", "clipping",
})


def family_for(kind: str, side: Side, *, whistle: bool, dead_ball: bool) -> str:
    kind = kind.lower().strip()
    if whistle:
        if side == "offense" and kind in {
            "false start", "delay of game", "illegal formation", "offensive offside",
            "offensive too many men on field", "illegal substitution",
        }:
            return "offense_presnap_5"
        if side == "defense" and kind in {
            "defensive offside", "offside", "encroachment", "neutral zone infraction",
            "defensive too many men on field", "too many men on field", "illegal substitution",
        }:
            return "defense_presnap_5"
        return f"{side}_presnap_other"
    if kind in PERSONAL:
        if side == "defense":
            return "defense_personal_15"
        return "offense_personal_15_dead_ball" if dead_ball else "offense_personal_15"
    families = OFFENSE_FAMILIES if side == "offense" else DEFENSE_FAMILIES
    return families.get(kind, f"{side}_live_other")


def label_opportunities(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    descriptions = raw.desc.fillna("")
    marked = raw.penalty.eq(1) | raw.penalty_type.notna() | descriptions.str.contains(FLAG)
    cohort = raw.play_type.isin(["run", "pass"]) | (raw.play_type.eq("no_play") & marked)
    cohort &= ~(raw[list(EXCLUDED_FLAGS)].eq(1).any(axis=1))
    before_foul = descriptions.str.split(r"(?i)\bpenalty on\b", n=1).str[0]
    cohort &= ~before_foul.str.contains(EXCLUDED_NARRATIVE)
    cohort &= ~descriptions.str.contains(r"\b(?:two-point conversion|extra point is)\b", case=False)
    cohort &= raw.qtr.between(1, 4)
    p = raw.loc[cohort]
    records = []
    for row in p.itertuples(index=True):
        desc = descriptions[row.Index]
        prefix = before_foul[row.Index]
        flagged = bool(marked[row.Index])
        status = "clean"
        family = "none"
        dpi_yards = None
        declined_only = False
        if flagged:
            status, family, dpi_yards, declined_only = _label_flag(row, desc, prefix)
        valid_context = (
            pd.notna(row.posteam) and pd.notna(row.defteam) and pd.notna(row.home_team)
            and row.down in (1, 2, 3, 4) and pd.notna(row.ydstogo) and row.ydstogo > 0
            and pd.notna(row.yardline_100) and 0 < row.yardline_100 < 100
        )
        if not valid_context and status == "clean":
            status = "missing_context"

        depth = row.pass_length
        dropback = row.play_type == "pass" or row.qb_dropback == 1 or bool(PASS.search(prefix))
        if depth not in ("short", "deep"):
            match = DEPTH.search(prefix)
            depth = match[1].lower() if match else None
        if dropback:
            call = {"short": "short_pass", "deep": "long_pass"}.get(depth, "unknown")
        elif row.play_type == "run" or RUN.search(prefix):
            call = "run"
        else:
            call = "unknown"
        if "_presnap_" in family:
            call = "unknown"
        home = row.posteam == row.home_team if valid_context else None
        records.append({
            "game_id": row.game_id, "play_id": row.play_id, "family": family, "flagged": flagged,
            "status": status, "declined_only": declined_only, "call": call, "dropback": dropback,
            "home": home, "dpi_yards": dpi_yards,
            "yardline_100": row.yardline_100, "safety": row.safety == 1,
            "context": context(row.down, row.ydstogo, row.yardline_100, home) if valid_context else None,
        })
    frame = pd.DataFrame.from_records(records)
    clean = frame.status.eq("clean")
    presnap = frame.family.str.contains("_presnap_")
    return frame.loc[clean].reset_index(drop=True), {
        "opportunities": len(frame), "clean": int(clean.sum()), "clean_share": float(clean.mean()),
        "flagged": int(frame.flagged.sum()),
        "clean_flagged": int((clean & frame.flagged).sum()),
        "clean_presnap": int((clean & presnap).sum()),
        "clean_declined_only": int((clean & frame.declined_only).sum()),
        "status": {str(k): int(v) for k, v in frame.status.value_counts().items()},
        "unknown_call_among_clean_snaps": int((clean & ~presnap & frame.call.eq("unknown")).sum()),
    }


def _label_flag(row: tuple, desc: str, prefix: str) -> tuple[str, str, float | None, bool]:
    if re.search(r"\boffsetting\b", desc, re.IGNORECASE):
        return "offsetting", "none", None, False
    matches = list(PENALTY.finditer(desc))
    if len(matches) > 1:
        return "multiple_flags", "none", None, False
    match = matches[0] if matches else None
    declined = bool(re.search(r"\bdeclined\b", desc, re.IGNORECASE))
    team, kind = (match.groups() if match else (None, None))
    narrative_team = team.split("-", 1)[0].split()[0] if team and team.strip() else None
    if row.penalty == 1 and not declined:
        kind = row.penalty_type if pd.notna(row.penalty_type) else kind
        narrative_team = row.penalty_team if pd.notna(row.penalty_team) else narrative_team
    if narrative_team is None or not kind:
        return "unresolved_flag", "none", None, declined
    if narrative_team == row.posteam:
        side: Side = "offense"
    elif narrative_team == row.defteam:
        side = "defense"
    else:
        return "unresolved_flag", "none", None, declined
    kind = kind.strip()
    snapped = row.play_type != "no_play" or bool(SNAP_PREFIX.search(prefix) or RUN.search(prefix))
    whistle = bool(CERTAIN_WHISTLE.fullmatch(kind) or (not snapped and POTENTIAL_WHISTLE.fullmatch(kind)))
    suffix = desc[match.end():] if match else desc
    dead_ball = bool(re.search(r"\b(?:dead.ball|after the play|between downs)\b", suffix, re.IGNORECASE))
    dead_ball |= row.play_type in {"run", "pass"} and not declined and bool(
        re.search(r"\benforced at\b", suffix, re.IGNORECASE)
        and not re.search(r"\bno play\b", suffix, re.IGNORECASE)
    )
    family = family_for(kind, side, whistle=whistle, dead_ball=dead_ball)
    dpi = None
    if (family == "defense_pass_interference" and not declined
            and pd.notna(row.penalty_yards) and row.penalty_yards > 0):
        # A recorded spot at the 1 may be an end-zone foul. Treat it as
        # reaching the goal when fitting the discrete spot-distance law.
        dpi = row.yardline_100 if row.yardline_100 - row.penalty_yards <= 1 else row.penalty_yards
    return "clean", family, dpi, declined
