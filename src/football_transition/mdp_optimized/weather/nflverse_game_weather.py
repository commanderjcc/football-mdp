"""Weather inputs for scrimmage research with explicit exposure and measurement semantics."""

from __future__ import annotations

import calendar
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from numbers import Real
from typing import Literal

Exposure = Literal["exposed", "sheltered", "unknown"]

_COMPASS = {
    name: index * 22.5
    for index, name in enumerate(["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])
}
_TEXT_TEMP = re.compile(r"\btemp:\s*([+-]?\d+(?:\.\d+)?)\s*°?\s*F\b", re.IGNORECASE)
_TEXT_WIND = re.compile(
    r"\bwind:\s*(?:([A-Z]+)\s+)?(\d+(?:\.\d+)?)\s*mph\b", re.IGNORECASE
)
_METADATA = re.compile(r"\b(?:temp|humidity|wind)\s*:", re.IGNORECASE)
_RAIN = re.compile(r"\b(?:rain(?:y|ing)?|drizzle|showers?)\b", re.IGNORECASE)
_SNOW = re.compile(r"\b(?:snow(?:y|ing)?|flurr(?:y|ies))\b", re.IGNORECASE)
_UNCERTAIN = re.compile(
    r"\b(?:forecast\w*|chance|threat|possible|potential|may|might|expected|later|no|not|without|ending)\b",
    re.IGNORECASE,
)
_DRY_SKY = re.compile(
    r"(?:(?:mostly|partly|partially|scattered|a few) )?"
    r"(?:sunny|cloudy|clouds|clear(?: skies)?|fair|overcast)",
    re.IGNORECASE,
)
_SHELTERED_TEXT = re.compile(r"\b(?:indoors?|controlled climate|dome)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ReportedWeather:
    """Parsed NFL game-description fields, including the sky description when supplied."""

    temperature_f: float | None
    wind_mph: float | None
    wind_from_deg: float | None
    sky: str


@dataclass(frozen=True)
class GameWeather:
    """Retrospective game-level proxy for field exposure, with no publication timestamp."""

    exposure: Exposure
    temperature_f: float | None = None
    wind_mph: float | None = None
    wind_from_deg: float | None = None
    rain_reported: bool | None = None
    snow_reported: bool | None = None


@dataclass(frozen=True)
class SolarPosition:
    """Geometric sun angle with true north as 0° and clockwise azimuth."""

    azimuth_deg: float
    elevation_deg: float


def _finite_number(value: object, low: float, high: float) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool) and low <= value <= high:
        return float(value)
    return None


def parse_report(weather: object) -> ReportedWeather:
    """Extract only fields with supported units and a recognizable compass bearing."""
    text = weather.strip() if isinstance(weather, str) else ""
    temp = _TEXT_TEMP.search(text)
    wind = _TEXT_WIND.search(text)
    temperature_f = _finite_number(float(temp[1]), -60, 140) if temp else None
    wind_mph = _finite_number(float(wind[2]), 0, 150) if wind else None
    bearing = _COMPASS.get((wind[1] or "").upper()) if wind and wind_mph else None
    sky = _METADATA.split(text, maxsplit=1)[0].strip(" ,.")
    return ReportedWeather(temperature_f, wind_mph, bearing, sky)


def _precipitation(sky: str) -> tuple[bool | None, bool | None]:
    if _UNCERTAIN.search(sky):
        return None, None
    if _DRY_SKY.fullmatch(sky) or sky.casefold() == "dry":
        return False, False
    snow = bool(_SNOW.search(sky))
    # A generic shower qualifies as rain in isolation, but may be a snow shower.
    rain_text = re.sub(r"\bsnow\s+showers?\b", "", sky, flags=re.IGNORECASE)
    rain = bool(_RAIN.search(rain_text))
    return True if rain else None, True if snow else None


def game_weather(*, roof: object, temp: object, wind: object, weather: object) -> GameWeather:
    """Read NFL/PFR game metadata. Sheltered and unresolved exposure suppress field values."""
    report = parse_report(weather)
    roof = roof.strip().casefold() if isinstance(roof, str) else ""
    if roof in {"dome", "closed"}:
        return GameWeather("sheltered")
    if roof not in {"outdoors", "open"} or _SHELTERED_TEXT.search(report.sky):
        return GameWeather("unknown")

    temperature_f = _finite_number(temp, -60, 140)
    wind_mph = _finite_number(wind, 0, 150)
    if temperature_f is None:
        temperature_f = report.temperature_f
    if wind_mph is None:
        wind_mph = report.wind_mph
    rain, snow = _precipitation(report.sky)
    return GameWeather("exposed", temperature_f, wind_mph, report.wind_from_deg if wind_mph else None,
                       rain, snow)


def field_relative_bearing(bearing_deg: float | None, offense_heading_deg: float | None) -> float | None:
    """Signed source angle from the offense's verified true heading. Right is positive."""
    bearing = _finite_number(bearing_deg, 0, 360)
    heading = _finite_number(offense_heading_deg, 0, 360)
    if bearing is None or heading is None:
        return None
    return (bearing - heading + 180) % 360 - 180


def solar_position(
    latitude_deg: float | None, longitude_deg: float | None, when: datetime | None
) -> SolarPosition | None:
    """NOAA fractional-year approximation, without atmospheric refraction.

    Supply an offset-aware time for the instant of interest. A scheduled or live
    decision-time input can be used prospectively. An archived play time gives a
    retrospective estimate. Venue coordinates describe geometry, not shade.
    """
    lat = _finite_number(latitude_deg, -90, 90)
    lon = _finite_number(longitude_deg, -180, 180)
    if lat is None or lon is None or when is None or when.utcoffset() is None:
        return None
    utc = when.astimezone(UTC)
    day = utc.timetuple().tm_yday
    days = 366 if calendar.isleap(utc.year) else 365
    hours = utc.hour + (utc.minute + (utc.second + utc.microsecond / 1e6) / 60) / 60
    year_angle = math.tau / days * (day - 1 + (hours - 12) / 24)
    c1, s1 = math.cos(year_angle), math.sin(year_angle)
    c2, s2 = math.cos(2 * year_angle), math.sin(2 * year_angle)
    c3, s3 = math.cos(3 * year_angle), math.sin(3 * year_angle)
    equation_of_time = 229.18 * (0.000075 + 0.001868 * c1 - 0.032077 * s1 - 0.014615 * c2 - 0.040849 * s2)
    declination = 0.006918 - 0.399912 * c1 + 0.070257 * s1 - 0.006758 * c2 + 0.000907 * s2
    declination += -0.002697 * c3 + 0.00148 * s3
    hour_angle = math.radians((hours * 60 + equation_of_time + 4 * lon) % 1440 / 4 - 180)
    latitude = math.radians(lat)
    # Resolve the solar direction into an observer's local horizon coordinates.
    east = -math.cos(declination) * math.sin(hour_angle)
    north = (
        math.cos(latitude) * math.sin(declination)
        - math.sin(latitude) * math.cos(declination) * math.cos(hour_angle)
    )
    up = math.sin(latitude) * math.sin(declination) + math.cos(latitude) * math.cos(declination) * math.cos(hour_angle)
    azimuth = math.degrees(math.atan2(east, north)) % 360
    elevation = math.degrees(math.asin(max(-1, min(1, up))))
    return SolarPosition(azimuth, elevation)
