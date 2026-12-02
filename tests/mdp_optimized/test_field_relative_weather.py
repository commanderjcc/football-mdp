import math

import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.weather.asos_minute_weather import (
    KNOT_MPH,
    precip_flags,
    present_weather_flags,
    snap_weather,
)
from football_transition.mdp_optimized.weather.field_relative_wind import axis_components, glare, headwind
from football_transition.mdp_optimized.weather.gamebook_attack_direction import (
    attack_bearing,
    defended_goals,
    end_bearing,
)
from football_transition.mdp_optimized.weather.osm_field_orientation import long_axis

GAMEBOOK = """TB wins the coin toss and elects to defer. SF elects to Receive, and TB elects to
defend the south goal. ... TB elects to Receive, and SF elects to defend the North goal."""


def _rectangle(bearing_deg: float, lat=40.0, lon=-75.0, long_m=110.0, short_m=49.0):
    """Lat/lon corners of a pitch whose long axis has the given compass bearing."""
    b = math.radians(bearing_deg)
    along = np.array([math.sin(b), math.cos(b)])  # east, north
    across = np.array([math.cos(b), -math.sin(b)])
    corners = [s * along * long_m / 2 + t * across * short_m / 2 for s, t in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
    lats = [lat + c[1] / 111_195 for c in corners]
    lons = [lon + c[0] / (111_195 * math.cos(math.radians(lat))) for c in corners]
    return lats, lons


@pytest.mark.parametrize("bearing", [0.0, 23.0, 90.0, 133.5, 179.0])
def test_long_axis_recovers_rectangle_bearing(bearing):
    axis, long_side, short_side = long_axis(*_rectangle(bearing))
    assert min(abs(axis - bearing % 180), 180 - abs(axis - bearing % 180)) < 0.2
    assert long_side == pytest.approx(110, abs=0.5) and short_side == pytest.approx(49, abs=0.5)


def test_gamebook_defended_goals_fix_attack_bearing_by_quarter():
    goals = defended_goals(GAMEBOOK)
    assert [(g.team, g.label) for g in goals] == [("TB", "south"), ("SF", "north")]
    axis = 10.0  # Field runs 10°/190°: "south" is the 190° end, "north" is the 10° end.
    assert end_bearing("south", axis) == 190 and end_bearing("north", axis) == 10
    assert end_bearing("east", axis) is None  # A label 80° off either end identifies neither.
    # Q1: TB defends south, so SF attacks south and TB attacks north.
    assert attack_bearing(goals, offense="SF", defense="TB", quarter=1, field_axis_deg=axis) == 190
    assert attack_bearing(goals, offense="TB", defense="SF", quarter=1, field_axis_deg=axis) == 10
    # Ends switch after Q1.
    assert attack_bearing(goals, offense="SF", defense="TB", quarter=2, field_axis_deg=axis) == 10
    # Q3: SF defends north, so TB attacks north; Q4 switches.
    assert attack_bearing(goals, offense="TB", defense="SF", quarter=3, field_axis_deg=axis) == 10
    assert attack_bearing(goals, offense="TB", defense="SF", quarter=4, field_axis_deg=axis) == 190
    for kwargs in [{"quarter": 5, "field_axis_deg": axis}, {"quarter": 1, "field_axis_deg": None}]:
        assert attack_bearing(goals, offense="SF", defense="TB", **kwargs) is None
    assert attack_bearing(goals, offense="SF", defense="KC", quarter=1, field_axis_deg=axis) is None
    assert attack_bearing(goals[:1], offense="SF", defense="TB", quarter=1, field_axis_deg=axis) is None


def test_wind_components_are_relative_to_field_and_offense():
    along, cross = axis_components([10, 10, 0], [0, 90, 45], [0, 0, 0])
    np.testing.assert_allclose(along, [10, 0, 0], atol=1e-9)
    np.testing.assert_allclose(cross, [0, 10, 0], atol=1e-9)
    # Wind from the north into an offense attacking north is a headwind; attacking south, a tailwind.
    np.testing.assert_allclose(headwind([10, 10, 10], [0, 0, 90], [0, 180, 0]), [10, -10, 0], atol=1e-9)
    assert np.isnan(headwind([10], [0], [np.nan])[0])
    assert np.isnan(axis_components([10], [0], [np.nan])[0][0])


def test_glare_needs_low_sun_near_either_field_end():
    result = glare([5, 185, 5, 90, 5, np.nan], [10, 10, 30, 10, -2, 10], [0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(result[:5], [1, 1, 0, 0, 0])
    assert np.isnan(result[5])


def test_precipitation_codes_keep_unknown_distinct_from_dry():
    assert precip_flags("NP") == (False, False)
    assert precip_flags("R-") == (True, False) and precip_flags("S+") == (False, True)
    for code in ["P", "?0", "M", None, ""]:
        assert precip_flags(code) == (None, None)
    assert present_weather_flags("-RA BR") == (True, False)
    assert present_weather_flags("-SN") == (False, True)
    assert present_weather_flags("UP") == (None, None)
    assert present_weather_flags(None) == (False, False)


def test_snap_weather_prefers_one_minute_then_metar_then_unknown():
    t0 = pd.Timestamp("2024-11-03T18:00Z")
    minutes = pd.date_range(t0 - pd.Timedelta(minutes=20), t0 + pd.Timedelta(minutes=5), freq="min")
    one_minute = pd.DataFrame({"valid": minutes, "tmpf": 50.0, "sknt": 10.0, "drct": 200.0, "gust_sknt": np.nan,
                               "ptype": "R-", "precip": 0.01})
    metar = pd.DataFrame({"valid": [t0 + pd.Timedelta(minutes=50)], "tmpf": [45.0], "sknt": [0.0],
                          "drct": [np.nan], "gust": [np.nan], "wxcodes": ["-SN"]})
    utc = pd.Series([t0, t0 + pd.Timedelta(minutes=30), t0 + pd.Timedelta(hours=3), pd.NaT], index=[7, 8, 9, 10])
    out = snap_weather(utc, one_minute, metar)
    assert out.wind_resolution.tolist() == ["asos_1min", "metar", "unknown", "unknown"]
    assert out.loc[7, "wind_mph"] == pytest.approx(10 * KNOT_MPH) and out.loc[7, "wind_from_deg"] == 200
    assert out.loc[7, "precip_in_15min"] == pytest.approx(0.15)
    assert out.loc[8, "wind_mph"] == 0 and out.loc[8, "station_offset_min"] == 20
    assert bool(out.loc[7, "rain_now"]) and not bool(out.loc[8, "rain_now"]) and bool(out.loc[8, "snow_now"])
    assert out.precip_resolution.tolist() == ["asos_1min", "metar", "unknown", "unknown"]
    assert pd.isna(out.loc[9, "rain_now"]) and np.isnan(out.loc[9, "wind_mph"])


def test_snap_weather_with_only_missing_station_rows_is_unknown():
    t0 = pd.Timestamp("2024-11-03T18:00Z")
    one_minute = pd.DataFrame({"valid": [t0], "tmpf": [np.nan], "sknt": [np.nan], "drct": [np.nan],
                               "gust_sknt": [np.nan], "ptype": ["M"], "precip": [np.nan]})
    metar = pd.DataFrame({"valid": [t0], "tmpf": [np.nan], "sknt": [np.nan], "drct": [np.nan],
                          "gust": [np.nan], "wxcodes": ["UP"]})
    out = snap_weather(pd.Series([t0]), one_minute, metar)
    assert out.wind_resolution.tolist() == ["unknown"] and out.precip_resolution.tolist() == ["unknown"]


def test_nearest_unknown_precipitation_is_not_replaced_by_an_older_known_code():
    t0 = pd.Timestamp("2024-11-03T18:00Z")
    metar = pd.DataFrame({"valid": [t0 - pd.Timedelta(minutes=30), t0], "tmpf": [40.0, 40.0], "sknt": [5.0, 5.0],
                          "drct": [180.0, 180.0], "gust": [np.nan, np.nan], "wxcodes": [None, "UP"]})
    out = snap_weather(pd.Series([t0]), None, metar)
    assert out.precip_resolution.tolist() == ["unknown"] and pd.isna(out.rain_now.iloc[0])
    # A 1-minute sensor-state code at the snap falls through to METAR rather than to an older 1-minute code.
    one_minute = pd.DataFrame({"valid": [t0 - pd.Timedelta(minutes=1), t0], "tmpf": 40.0, "sknt": 5.0,
                               "drct": 180.0, "gust_sknt": np.nan, "ptype": ["NP", "?0"], "precip": 0.0})
    metar.loc[1, "wxcodes"] = "-RA"
    out = snap_weather(pd.Series([t0]), one_minute, metar)
    assert out.precip_resolution.tolist() == ["metar"] and bool(out.rain_now.iloc[0])
