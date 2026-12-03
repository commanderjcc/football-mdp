"""Snap-time weather from the IEM archives of NOAA ASOS 1-minute data, with METAR fallback.

Each venue maps to its nearest ASOS station with a 1-minute archive (US) and to the
nearest METAR station (all venues). A play takes the 1-minute observation nearest
its UTC timestamp within two minutes. Otherwise it takes the nearest routine or
special METAR within an hour. Each play records which resolution it used, and a
missing observation stays unknown.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

IEM = "https://mesonet.agron.iastate.edu"
ONE_MINUTE_URL = f"{IEM}/cgi-bin/request/asos1min.py"
METAR_URL = f"{IEM}/cgi-bin/request/asos.py"
NETWORK_URL = f"{IEM}/geojson/network/{{network}}.geojson"
USER_AGENT = "test-football-model-research/0.1 (github.com/commanderjcc/test-football-model)"
ONE_MINUTE_NETWORK = "ASOS1MIN"
INTERNATIONAL_NETWORKS = ("GB__ASOS", "DE__ASOS", "MX__ASOS", "BR__ASOS")
MAX_STATION_KM = 40.0
ONE_MINUTE_TOLERANCE = pd.Timedelta(minutes=2)
METAR_TOLERANCE = pd.Timedelta(minutes=60)
PRECIP_WINDOW_MIN = 15
PRECIP_MIN_MINUTES = 12
KNOT_MPH = 1.150779
STUDY_START, STUDY_END = "2021-09-01", "2025-02-15"
ONE_MINUTE_VARS = ["tmpf", "sknt", "drct", "gust_sknt", "ptype", "precip"]
METAR_VARS = ["tmpf", "sknt", "drct", "gust", "wxcodes"]


def _get(url: str, params: list[tuple[str, str]]) -> bytes:
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            if not payload.startswith(b"Too many requests"):
                time.sleep(1)
                return payload
        except (OSError, http.client.HTTPException):
            if attempt == 4:
                raise
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"IEM kept rate-limiting {url}")


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    p1, p2 = math.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def network_stations(network: str, cache_dir: Path) -> pd.DataFrame:
    path = cache_dir / f"{network}.geojson"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(NETWORK_URL.format(network=network), []))
    rows = [
        {**{k: f["properties"].get(k) for k in ("sid", "sname", "archive_begin", "archive_end")},
         "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1], "network": network}
        for f in json.loads(path.read_bytes())["features"]
    ]
    return pd.DataFrame(rows)


def nearest_station(lat: float, lon: float, stations: pd.DataFrame) -> tuple[str, float] | None:
    """Nearest station whose archive spans the study seasons, within MAX_STATION_KM."""
    began = pd.to_datetime(stations.archive_begin, errors="coerce")
    ended = pd.to_datetime(stations.archive_end, errors="coerce")
    usable = stations.loc[began.le(STUDY_START) & (ended.isna() | ended.ge(STUDY_END))]
    if usable.empty:
        return None
    distance = haversine_km(lat, lon, usable.lat.to_numpy(), usable.lon.to_numpy())
    best = int(np.argmin(distance))
    if distance[best] > MAX_STATION_KM:
        return None
    return str(usable.sid.iloc[best]), round(float(distance[best]), 1)


def map_stations(venues: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    one_minute = network_stations(ONE_MINUTE_NETWORK, cache_dir)
    international = pd.concat([network_stations(n, cache_dir) for n in INTERNATIONAL_NETWORKS], ignore_index=True)
    rows = []
    for venue in venues.itertuples():
        row = {"stadium_id": venue.stadium_id}
        us = nearest_station(venue.latitude_deg, venue.longitude_deg, one_minute)
        if us:
            # US 1-minute sites also report METAR under the same identifier.
            row.update(asos_1min_station=us[0], metar_station=us[0], station_km=us[1])
        else:
            metar = nearest_station(venue.latitude_deg, venue.longitude_deg, international)
            if metar:
                row.update(metar_station=metar[0], station_km=metar[1])
        rows.append(row)
    return pd.DataFrame(rows)


def window(times: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Download window covering the game's play timestamps plus the METAR tolerance."""
    return (times.min() - METAR_TOLERANCE).floor("min"), (times.max() + METAR_TOLERANCE).ceil("min")


def fetch_one_minute(station: str, start: pd.Timestamp, end: pd.Timestamp, path: Path) -> Path:
    if not path.exists():
        params = [("station", station), *[("vars", v) for v in ONE_MINUTE_VARS],
                  ("sts", start.strftime("%Y-%m-%dT%H:%MZ")), ("ets", end.strftime("%Y-%m-%dT%H:%MZ")),
                  ("sample", "1min"), ("what", "download"), ("tz", "UTC")]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(ONE_MINUTE_URL, params))
    return path


def fetch_metar(station: str, start: pd.Timestamp, end: pd.Timestamp, path: Path) -> Path:
    if not path.exists():
        params = [("station", station), *[("data", v) for v in METAR_VARS],
                  ("sts", start.strftime("%Y-%m-%dT%H:%MZ")), ("ets", end.strftime("%Y-%m-%dT%H:%MZ")),
                  ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "empty"),
                  ("report_type", "3"), ("report_type", "4")]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(METAR_URL, params))
    return path


def precip_flags(code: object) -> tuple[bool | None, bool | None]:
    """(rain, snow) from a 1-minute precipitation-identifier code. Unknown or missing returns (None, None)."""
    code = code.strip().upper() if isinstance(code, str) else ""
    if code == "NP":
        return False, False
    if code[:1] == "R":
        return True, False
    if code[:1] == "S":
        return False, True
    return None, None  # "P" (unidentified), "?n" (sensor state), "M" (missing), empty.


def present_weather_flags(wxcodes: object) -> tuple[bool, bool] | tuple[None, None]:
    """(rain, snow) from METAR present-weather groups. An empty group means none was reported."""
    if not isinstance(wxcodes, str) or not wxcodes.strip():
        return False, False
    groups = wxcodes.upper().split()
    if any("UP" in g for g in groups):
        return None, None
    rain = any(("RA" in g or "DZ" in g) for g in groups)
    snow = any(("SN" in g or "SG" in g) for g in groups)
    return rain, snow


def read_one_minute(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, na_values=["M", ""], keep_default_na=True, dtype={"ptype": str})
    frame = frame.rename(columns={"valid(UTC)": "valid"})
    frame["valid"] = pd.to_datetime(frame.valid, utc=True)
    for column in ["tmpf", "sknt", "drct", "gust_sknt", "precip"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("valid").reset_index(drop=True)


def read_metar(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"wxcodes": str})
    frame["valid"] = pd.to_datetime(frame.valid, utc=True)
    for column in ["tmpf", "sknt", "drct", "gust"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("valid").reset_index(drop=True)


def _nearest(times: pd.DataFrame, obs: pd.DataFrame, columns: list[str], tolerance: pd.Timedelta) -> pd.DataFrame:
    if obs.empty:
        empty = pd.DataFrame(np.nan, index=times.index, columns=columns)
        return empty.assign(valid=pd.Series(pd.NaT, index=times.index, dtype="datetime64[ns, UTC]"))
    joined = pd.merge_asof(times.reset_index().sort_values("utc"), obs[["valid", *columns]],
                           left_on="utc", right_on="valid", direction="nearest", tolerance=tolerance)
    return joined.set_index("index").reindex(times.index)[[*columns, "valid"]]


def snap_weather(utc: pd.Series, one_minute: pd.DataFrame | None, metar: pd.DataFrame | None) -> pd.DataFrame:
    """Per-play weather at the snap timestamps of one game, with the resolution used per variable group."""
    times = pd.DataFrame({"utc": utc})
    out = pd.DataFrame(index=utc.index)
    out["wind_resolution"] = "unknown"
    out["precip_resolution"] = "unknown"
    for column in ["wind_mph", "wind_from_deg", "temperature_f", "precip_in_15min", "station_offset_min"]:
        out[column] = np.nan
    out["rain_now"] = pd.Series(pd.NA, index=utc.index, dtype="boolean")
    out["snow_now"] = pd.Series(pd.NA, index=utc.index, dtype="boolean")
    valid_time = times.utc.notna()
    times = times.loc[valid_time]

    if one_minute is not None and not one_minute.empty:
        wind_obs = one_minute.dropna(subset=["sknt", "drct", "tmpf"])
        near = _nearest(times, wind_obs, ["sknt", "drct", "tmpf"], ONE_MINUTE_TOLERANCE)
        hit = near.sknt.notna()
        idx = near.index[hit]
        out.loc[idx, "wind_mph"] = near.sknt[hit] * KNOT_MPH
        out.loc[idx, "wind_from_deg"] = near.drct[hit] % 360
        out.loc[idx, "temperature_f"] = near.tmpf[hit]
        out.loc[idx, "wind_resolution"] = "asos_1min"
        out.loc[idx, "station_offset_min"] = (near.valid[hit] - times.utc[hit]).dt.total_seconds() / 60

        flags = one_minute.ptype.map(precip_flags)
        # Match the nearest observation first, so an unknown code there is not replaced by an older one.
        typed = one_minute.assign(rain=[f[0] for f in flags], snow=[f[1] for f in flags])
        near = _nearest(times, typed, ["rain", "snow"], ONE_MINUTE_TOLERANCE)
        hit = near.rain.notna()
        out.loc[near.index[hit], "rain_now"] = near.rain[hit].astype(bool).to_numpy()
        out.loc[near.index[hit], "snow_now"] = near.snow[hit].astype(bool).to_numpy()
        out.loc[near.index[hit], "precip_resolution"] = "asos_1min"

        series = one_minute.set_index("valid").precip
        for index, when in times.utc.items():
            minutes = series.loc[when.floor("min") - pd.Timedelta(minutes=PRECIP_WINDOW_MIN - 1): when.floor("min")]
            if minutes.notna().sum() >= PRECIP_MIN_MINUTES:
                out.loc[index, "precip_in_15min"] = minutes.sum()

    if metar is not None and not metar.empty:
        missing = times.loc[out.loc[times.index, "wind_resolution"].eq("unknown")]
        obs = metar.loc[metar.sknt.notna() & (metar.drct.notna() | metar.sknt.eq(0)) & metar.tmpf.notna()]
        near = _nearest(missing, obs, ["sknt", "drct", "tmpf"], METAR_TOLERANCE)
        hit = near.sknt.notna()
        idx = near.index[hit]
        out.loc[idx, "wind_mph"] = near.sknt[hit] * KNOT_MPH
        out.loc[idx, "wind_from_deg"] = near.drct[hit].fillna(0) % 360
        out.loc[idx, "temperature_f"] = near.tmpf[hit]
        out.loc[idx, "wind_resolution"] = "metar"
        out.loc[idx, "station_offset_min"] = (near.valid[hit] - missing.utc[hit]).dt.total_seconds() / 60

        missing = times.loc[out.loc[times.index, "precip_resolution"].eq("unknown")]
        flags = metar.wxcodes.map(present_weather_flags)
        typed = metar.assign(rain=[f[0] for f in flags], snow=[f[1] for f in flags])
        near = _nearest(missing, typed, ["rain", "snow"], METAR_TOLERANCE)
        hit = near.rain.notna()
        out.loc[near.index[hit], "rain_now"] = near.rain[hit].astype(bool).to_numpy()
        out.loc[near.index[hit], "snow_now"] = near.snow[hit].astype(bool).to_numpy()
        out.loc[near.index[hit], "precip_resolution"] = "metar"
    return out


def fetch_all(plays: pd.DataFrame, stations: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """Download each exposed game's window once per source. Returns a manifest row per file."""
    stations = stations.set_index("stadium_id")
    rows = []
    for game_id, game in plays.groupby("game_id"):
        stadium = game.stadium_id.iloc[0]
        if stadium not in stations.index or game.utc.isna().all():
            continue
        start, end = window(game.utc.dropna())
        venue = stations.loc[stadium]
        sources = [("asos_1min", venue.get("asos_1min_station"), fetch_one_minute),
                   ("metar", venue.get("metar_station"), fetch_metar)]
        for source, station, fetch in sources:
            if not isinstance(station, str):
                continue
            path = fetch(station, start, end, cache_dir / source / station / f"{game_id}.csv")
            rows.append({"game_id": game_id, "source": source, "station": station,
                         "start": start.isoformat(), "end": end.isoformat(), "path": str(path)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venues", type=Path, default=Path("reports/weather/venues.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/weather/iem"))
    args = parser.parse_args()
    print(map_stations(pd.read_csv(args.venues), args.cache / "networks").to_csv(index=False))


if __name__ == "__main__":
    main()
