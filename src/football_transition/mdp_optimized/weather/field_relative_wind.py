"""Wind and sun relative to the field axis and, when known, the offense's attack direction."""

from __future__ import annotations

import numpy as np

GLARE_MAX_ELEVATION_DEG = 20.0
GLARE_MAX_AXIS_OFFSET_DEG = 30.0


def _offset(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest absolute angle between bearings, in degrees."""
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180)


def axis_components(wind_mph, wind_from_deg, field_axis_deg) -> tuple[np.ndarray, np.ndarray]:
    """Sign-free |along-field| and |cross-field| wind speed. Calm wind is zero in both."""
    speed = np.asarray(wind_mph, float)
    angle = np.radians(np.asarray(wind_from_deg, float) - np.asarray(field_axis_deg, float))
    along = np.where(speed == 0, 0.0, np.abs(speed * np.cos(angle)))
    cross = np.where(speed == 0, 0.0, np.abs(speed * np.sin(angle)))
    return along, cross


def headwind(wind_mph, wind_from_deg, attack_deg) -> np.ndarray:
    """Wind against the offense along its attack bearing in mph. Negative values are tailwind.

    Meteorological direction is where the wind blows from, so wind from the end the
    offense attacks blows in its face.
    """
    speed = np.asarray(wind_mph, float)
    value = speed * np.cos(np.radians(np.asarray(wind_from_deg, float) - np.asarray(attack_deg, float)))
    return np.where(speed == 0, 0.0, value)


def glare(sun_azimuth_deg, sun_elevation_deg, field_axis_deg) -> np.ndarray:
    """1 when the sun is up but low and within the axis tolerance of either end of the field, else 0.

    Missing inputs return NaN.
    """
    elevation = np.asarray(sun_elevation_deg, float)
    axis_offset = np.minimum(_offset(sun_azimuth_deg, field_axis_deg),
                             _offset(sun_azimuth_deg, np.asarray(field_axis_deg, float) + 180))
    value = ((elevation > 0) & (elevation <= GLARE_MAX_ELEVATION_DEG)
             & (axis_offset <= GLARE_MAX_AXIS_OFFSET_DEG)).astype(float)
    return np.where(np.isnan(elevation) | np.isnan(axis_offset), np.nan, value)
