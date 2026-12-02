"""Offense attack bearings from the defended-goal statements in official NFL gamebooks.

Each gamebook's play-by-play section records the toss result, e.g. "SF elects to
Receive, and TB elects to defend the south goal." That line starts the first half;
a second line starts the third quarter. Teams change ends after quarters 1 and 3,
so one line fixes the compass direction of both teams for two quarters. The
compass label names an end only coarsely, so the venue's measured field axis
resolves it to a bearing. Overtime and any unresolvable game stay unknown.
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

GAMEBOOK_URL = "https://www.nflgsis.com/{season}/{kind}/{week:02d}/{gsis}/Gamebook.pdf"
USER_AGENT = "test-football-model-research/0.1 (github.com/commanderjcc/test-football-model)"
_DEFEND = re.compile(r"\b([A-Z]{2,3})\s+elects\s+to\s+defend\s+the\s+(north|south|east|west)\s+goal", re.IGNORECASE)
_LABEL_BEARING = {"north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0}
# GSIS club codes that differ from nflverse team abbreviations.
_GSIS_TEAM = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
# A label more than this far from the nearer end does not identify an end.
MAX_LABEL_OFFSET_DEG = 67.5


@dataclass(frozen=True)
class DefendedGoal:
    team: str
    label: str


def defended_goals(text: str) -> list[DefendedGoal]:
    """Defended-goal statements in gamebook order: first half, second half, then any overtime."""
    flat = " ".join(text.split())
    return [DefendedGoal(_GSIS_TEAM.get(m[1].upper(), m[1].upper()), m[2].lower()) for m in _DEFEND.finditer(flat)]


def _angle(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def end_bearing(label: str, field_axis_deg: float | None) -> float | None:
    """Bearing from midfield toward the labelled end zone, if the label identifies an end."""
    if field_axis_deg is None or pd.isna(field_axis_deg) or label not in _LABEL_BEARING:
        return None
    target = _LABEL_BEARING[label]
    end = min((field_axis_deg % 180, field_axis_deg % 180 + 180), key=lambda e: _angle(e, target))
    return end if _angle(end, target) <= MAX_LABEL_OFFSET_DEG else None


def attack_bearing(
    goals: list[DefendedGoal], *, offense: str, defense: str, quarter: int, field_axis_deg: float | None
) -> float | None:
    """Compass bearing the offense moves toward in regulation, or None when unresolved."""
    if quarter not in (1, 2, 3, 4) or len(goals) < 2:
        return None
    goal = goals[0] if quarter <= 2 else goals[1]
    defended = end_bearing(goal.label, field_axis_deg)
    if defended is None or {goal.team} - {offense, defense}:
        return None
    # The statement's team defends that end in quarters 1 and 3; its opponent attacks it.
    toward = defended if goal.team == defense else (defended + 180) % 360
    if quarter in (2, 4):
        toward = (toward + 180) % 360
    return toward


def gamebook_text(pdf: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)


def fetch_gamebook(game: pd.Series, cache_dir: Path) -> Path | None:
    """Download and cache one public gamebook PDF. Returns None when no URL pattern resolves."""
    target = cache_dir / f"{int(game.gsis)}.pdf"
    if target.exists():
        return target
    if game.game_type == "REG":
        candidates = [("REG", int(game.week))]
    else:
        week = int(game.week) - 18
        candidates = [("POST", week), ("POST", week + 1)]
    for kind, week in candidates:
        url = GAMEBOOK_URL.format(season=int(game.season), kind=kind, week=week, gsis=int(game.gsis))
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            raise
        finally:
            time.sleep(1)
        if payload.startswith(b"%PDF"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            return target
    return None


def gamebook_table(games: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """One row per game: gamebook URL resolution and the first/second-half defended goals."""
    rows = []
    for game in games.itertuples():
        pdf = fetch_gamebook(pd.Series(game._asdict()), cache_dir)
        goals = defended_goals(gamebook_text(pdf)) if pdf else []
        rows.append({
            "game_id": game.game_id, "gsis": int(game.gsis), "gamebook": pdf is not None,
            "statements": len(goals),
            "first_half_team": goals[0].team if goals else None,
            "first_half_goal": goals[0].label if goals else None,
            "second_half_team": goals[1].team if len(goals) > 1 else None,
            "second_half_goal": goals[1].label if len(goals) > 1 else None,
        })
    return pd.DataFrame(rows)


def goals_from_row(row: pd.Series) -> list[DefendedGoal]:
    goals = []
    for half in ("first_half", "second_half"):
        team, label = row.get(f"{half}_team"), row.get(f"{half}_goal")
        if isinstance(team, str) and isinstance(label, str):
            goals.append(DefendedGoal(team, label))
        else:
            break
    return goals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=Path("data/weather/nflverse_games.csv"))
    parser.add_argument("--game-ids", type=Path, required=True, help="Text file with one nflverse game_id per line")
    parser.add_argument("--cache", type=Path, default=Path("data/weather/gamebooks"))
    parser.add_argument("--output", type=Path, default=Path("data/weather/gamebook_goals.csv"))
    args = parser.parse_args()
    wanted = set(args.game_ids.read_text().split())
    games = pd.read_csv(args.games)
    gamebook_table(games.loc[games.game_id.isin(wanted)], args.cache).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
