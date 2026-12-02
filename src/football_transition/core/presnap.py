"""Conservative pre-snap schema across NGS and FTN participation providers.

These fields describe alignment/personnel at the snap; they do not establish
that a controller can freely choose defensive responses or identify causality.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

YEARS = tuple(range(2020, 2025))
FEATURE_GROUPS = {
    "formation": ["formation"],
    "personnel": ["off_rb", "off_te", "off_wr", "off_ol", "def_db"],
    "box": ["box_count", "box_surplus"],
    "interactions": ["box_x_heavy", "box_x_compressed", "receiver_x_db"],
}
FEATURE_SCHEMA = {
    "version": 1,
    "formation": "PBP shotgun 0/1; participation PISTOL overrides to category2; otherwise0=under-center1=shotgun",
    "off_rb": "RB+FB; missing old QB defaults1, absent old OL inferred11-QB-skill; validate11 total",
    "off_te": "TE count; roster-position count, not guaranteed alignment or eligible route",
    "off_wr": "WR count", "off_ol": "OL or C+G+T+OT+OG; no mixed summary/detailed tokens",
    "def_db": "DB or CB+FS+SS+S+NB; require11 defensive players; no mixing summary/subtypes",
    "box_count": "Recorded at snap; integer1..11; zero/null invalid, never a light box",
    "box_surplus": "box_count minus(off_ol+off_te), potential line/TE blockers; not actual blocking assignments",
    "box_x_heavy": "box_surplus * indicator(off_te>=2 or off_ol>=6)",
    "box_x_compressed": "box_surplus * indicator(yardline_100<=20)",
    "receiver_x_db": "off_wr minus def_db; coarse spacing matchup, not coverage call",
    "excluded": ["down", "ydstogo", "score", "clock", "quarter", "timeouts", "team", "route",
                 "number_of_pass_rushers", "was_pressure", "time_to_throw", "coverage", "air_yards"],
}


def parse_tokens(value: Any) -> dict[str, int] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    result = {}
    for item in value.upper().split(","):
        match = re.fullmatch(r"\s*(\d+)\s+([A-Z]+)\s*", item)
        if match is None or match[2] in result:
            return None
        result[match[2]] = int(match[1])
    return result


def offense_counts(value: Any) -> dict[str, int] | None:
    counts = parse_tokens(value)
    allowed = {"QB", "RB", "FB", "TE", "WR", "OL", "C", "G", "T", "OT", "OG"}
    if not counts or set(counts) - allowed or ("OL" in counts and set(counts) & {"C", "G", "T", "OT", "OG"}):
        return None
    rb = counts.get("RB", 0) + counts.get("FB", 0)
    te, wr, qb = counts.get("TE", 0), counts.get("WR", 0), counts.get("QB", 1)
    has_line = bool(set(counts) & {"OL", "C", "G", "T", "OT", "OG"})
    ol = sum(counts.get(name, 0) for name in ["OL", "C", "G", "T", "OT", "OG"]) if has_line else 11-qb-rb-te-wr
    if qb != 1 or rb+te+wr+ol+qb != 11 or not 5 <= ol <= 7 or not 0 <= rb <= 3 or not 0 <= te <= 4:
        return None
    return {"off_rb": rb, "off_te": te, "off_wr": wr, "off_ol": ol}


def defense_count(value: Any) -> int | None:
    c = parse_tokens(value)
    allowed = {"DL", "LB", "DB", "DE", "DT", "NT", "ILB", "MLB", "OLB", "CB", "FS", "SS", "S", "NB"}
    groups = [{"DL", "DE", "DT", "NT"}, {"LB", "ILB", "MLB", "OLB"}, {"DB", "CB", "FS", "SS", "S", "NB"}]
    if not c or set(c)-allowed or sum(c.values()) != 11:
        return None
    if any(summary in c and bool((group-{summary}) & set(c)) for summary, group in zip(["DL", "LB", "DB"], groups)):
        return None
    db = sum(c.get(k, 0) for k in groups[-1])
    return db if 2 <= db <= 8 else None


def normalize_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    off = {value: offense_counts(value) for value in out.offense_personnel.dropna().unique()}
    for name in FEATURE_GROUPS["personnel"][:-1]:
        out[name] = out.offense_personnel.map({k: v[name] if v else np.nan for k, v in off.items()})
    out["def_db"] = out.defense_personnel.map({v: defense_count(v) for v in out.defense_personnel.dropna().unique()})
    shotgun = pd.to_numeric(out.shotgun, errors="coerce")
    out["formation"] = shotgun.where(shotgun.isin([0, 1]))
    out.loc[out.offense_formation.eq("PISTOL"), "formation"] = 2
    box = pd.to_numeric(out.defenders_in_box, errors="coerce")
    out["box_count"] = box.where(box.between(1, 11) & box.eq(box.round()))
    out["box_surplus"] = out.box_count - out.off_ol - out.off_te
    out["box_x_heavy"] = out.box_surplus * (out.off_te.ge(2) | out.off_ol.ge(6)).astype(float)
    out["box_x_compressed"] = out.box_surplus * out.yardline_100.le(20).astype(float)
    out["receiver_x_db"] = out.off_wr - out.def_db
    return out
