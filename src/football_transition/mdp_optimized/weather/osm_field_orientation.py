"""Field long-axis bearings from OpenStreetMap pitch outlines (ODbL), fetched through Overpass."""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "test-football-model-research/0.1 (github.com/commanderjcc/test-football-model)"
SEARCH_RADIUS_M = 300
# The NFL grid shares the long axis of the soccer pitch at the international venues used 2021–2024.
FALLBACK_SPORTS = ("soccer", "rugby", "multi")
EARTH_RADIUS_M = 6_371_008.8
# The Bills played 2021–2024 at the stadium east of the venue coordinate. Current OSM maps its
# replacement there instead, so search the historical site as mapped mid-study.
SEARCH_OVERRIDES = {"BUF00": (42.7738, -78.7869, "2024-06-01T00:00:00Z")}


def _local_xy(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Equirectangular east/north metres about the outline's mean point, adequate at pitch scale."""
    lat0 = math.radians(float(np.mean(lat)))
    east = np.radians(lon - np.mean(lon)) * math.cos(lat0) * EARTH_RADIUS_M
    north = np.radians(lat - np.mean(lat)) * EARTH_RADIUS_M
    return np.column_stack([east, north])


def _hull(points: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull."""
    pts = sorted(set(map(tuple, points.round(6))))
    if len(pts) < 3:
        return np.asarray(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    upper: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def long_axis(lat: list[float], lon: list[float]) -> tuple[float, float, float] | None:
    """Bearing (0–180°, clockwise from true north) of the minimum-area rectangle's long side.

    Returns (bearing, long side m, short side m), or None for a degenerate outline.
    """
    hull = _hull(_local_xy(np.asarray(lat, float), np.asarray(lon, float)))
    if len(hull) < 3:
        return None
    best = None
    for start, end in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        dx, dy = end - start
        angle = math.atan2(dy, dx)
        rotation = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        rotated = hull @ rotation.T
        width, height = rotated.max(axis=0) - rotated.min(axis=0)
        if best is None or width * height < best[0]:
            best = (width * height, angle, width, height)
    _, angle, width, height = best
    if width < height:  # Long side is perpendicular to the edge direction.
        angle += math.pi / 2
        width, height = height, width
    # Math angle from +east counterclockwise -> compass bearing clockwise from north.
    bearing = (90 - math.degrees(angle)) % 180
    return bearing, float(width), float(height)


def choose_pitch(elements: list[dict], lat: float, lon: float) -> tuple[dict, str] | None:
    """Prefer the American-football pitch nearest the venue point, else a nearest fallback-sport pitch."""
    def distance(element: dict) -> float:
        geometry = element.get("geometry") or []
        mid_lat = np.mean([g["lat"] for g in geometry])
        mid_lon = np.mean([g["lon"] for g in geometry])
        return math.hypot(math.radians(mid_lat - lat) * EARTH_RADIUS_M,
                          math.radians(mid_lon - lon) * math.cos(math.radians(lat)) * EARTH_RADIUS_M)

    ways = [e for e in elements if e.get("type") == "way" and len(e.get("geometry") or []) >= 4]
    for wanted in ("american_football", *FALLBACK_SPORTS):
        matches = [e for e in ways if wanted in (e.get("tags", {}).get("sport") or "").split(";")]
        if matches:
            return min(matches, key=distance), wanted
    return None


def overpass(lat: float, lon: float, cache: Path, date: str | None = None) -> list[dict]:
    """Return pitch ways near a point (optionally as mapped at a past date), cached as the raw Overpass JSON."""
    if not cache.exists():
        attic = f'[date:"{date}"]' if date else ""
        query = f'[out:json][timeout:60]{attic};way(around:{SEARCH_RADIUS_M},{lat},{lon})["leisure"="pitch"];out tags geom;'
        request = urllib.request.Request(
            OVERPASS_URL, data=urllib.parse.urlencode({"data": query}).encode(),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = response.read()
                json.loads(payload)
                break
            except (OSError, ValueError):
                if attempt == 5:
                    raise
                time.sleep(15 * 2**attempt)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(payload)
        time.sleep(2)
    return json.loads(cache.read_bytes())["elements"]


def orient_venues(venues: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    rows = []
    for venue in venues.itertuples():
        lat, lon, date = SEARCH_OVERRIDES.get(venue.stadium_id, (venue.latitude_deg, venue.longitude_deg, None))
        cache = cache_dir / f"{venue.stadium_id}{'@' + date[:10] if date else ''}.json"
        chosen = choose_pitch(overpass(lat, lon, cache, date), lat, lon)
        if chosen is None:
            rows.append({"stadium_id": venue.stadium_id})
            continue
        element, sport = chosen
        geometry = element["geometry"]
        axis = long_axis([g["lat"] for g in geometry], [g["lon"] for g in geometry])
        rows.append({
            "stadium_id": venue.stadium_id,
            "field_axis_deg": None if axis is None else round(axis[0], 1),
            "orientation_source": f"osm:way/{element['id']}:{sport}" + (f"@{date[:10]}" if date else ""),
            "pitch_long_m": None if axis is None else round(axis[1]),
            "pitch_short_m": None if axis is None else round(axis[2]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venues", type=Path, default=Path("reports/weather/venues.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/weather/overpass"))
    args = parser.parse_args()
    print(orient_venues(pd.read_csv(args.venues), args.cache).to_csv(index=False))


if __name__ == "__main__":
    main()
