from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.weather.nflverse_game_weather import (
    field_relative_bearing,
    game_weather,
    solar_position,
)
from football_transition.mdp_optimized.weather.nflverse_game_weather_study import (
    COLUMNS,
    attach_weather,
    physical_plays,
)


def test_shelter_and_conflicting_exposure_never_imply_calm_or_dry():
    for roof, description, exposure in [
        ("closed", "Sunny Temp: 66 F, Wind: W 5 mph", "sheltered"),
        ("outdoors", "N/A Indoors Temp: 66 F, Wind: W 5 mph", "unknown"),
        (None, "Rain, Wind: N 0 mph", "unknown"),
    ]:
        weather = game_weather(roof=roof, temp=66, wind=5, weather=description)
        assert weather.exposure == exposure
        assert weather.temperature_f is weather.wind_mph is weather.wind_from_deg is None
        assert weather.rain_reported is weather.snow_reported is None


def test_numeric_values_take_precedence_and_text_preserves_compass_direction():
    weather = game_weather(roof="open", temp=62, wind=5, weather="Rain Temp: 61° F, Humidity: 55%, Wind: WNW 8 mph")
    assert weather.temperature_f == 62
    assert weather.wind_mph == 5
    assert weather.wind_from_deg == 292.5
    assert weather.rain_reported is True
    assert weather.snow_reported is None
    fallback = game_weather(roof="outdoors", temp=np.nan, wind=None, weather="Wind: NE 7 mph, Temp: -2° F")
    assert (fallback.temperature_f, fallback.wind_mph, fallback.wind_from_deg) == (-2, 7, 45)
    assert field_relative_bearing(fallback.wind_from_deg, 90) == -45
    assert field_relative_bearing(fallback.wind_from_deg, 270) == 135
    assert field_relative_bearing(fallback.wind_from_deg, None) is None


def test_missing_calm_and_reported_precipitation_stay_distinct():
    calm = game_weather(roof="outdoors", temp=None, wind=0, weather="Clear Temp: 70 F, Wind: E 0 mph")
    assert calm.wind_mph == 0
    assert calm.wind_from_deg is None
    assert calm.rain_reported is calm.snow_reported is False
    missing = game_weather(roof="outdoors", temp=None, wind=None, weather="Temp: 70 F, Wind: mph")
    assert missing.wind_mph is missing.wind_from_deg is missing.rain_reported is missing.snow_reported is None
    snow = game_weather(roof="outdoors", temp=None, wind=None, weather="Snow showers, Wind: VRB 7 mph")
    assert snow.snow_reported is True
    assert snow.rain_reported is snow.wind_from_deg is None
    assert snow.wind_mph == 7
    forecast = game_weather(roof="outdoors", temp=None, wind=None, weather="Mostly cloudy with rain forecasted")
    assert forecast.rain_reported is forecast.snow_reported is None


def test_solar_geometry_with_offset_and_crossing_midnight():
    local = datetime(2024, 6, 21, 18, 0, tzinfo=timezone(timedelta(hours=-7)))
    solar = solar_position(40, -105, local)
    assert solar == solar_position(40, -105, datetime(2024, 6, 22, 1, 0, tzinfo=UTC))
    assert solar is not None
    # June solstice, hour angle ~90 degrees late in the day at 105 W.
    assert solar.elevation_deg == pytest.approx(15, abs=1)
    assert solar.azimuth_deg == pytest.approx(288, abs=1)
    assert solar_position(None, -105, local) is None
    assert solar_position(40, -105, local.replace(tzinfo=None)) is None


def test_ordinary_cohort_and_solar_join_preserve_unknowns():
    common = dict.fromkeys(COLUMNS)
    common.update(game_id="game", season=2024, play_type="run", play_type_nfl="RUSH", roof="outdoors",
                  temp=65, wind=7, weather="Clear Wind: N 7 mph", stadium_id="VENUE", game_date="2024-09-08",
                  yardline_100=50, time_of_day="2024-09-09T02:00:00.123Z", posteam="A", defteam="B")
    changes = [
        {"sack": 1, "fumble_lost": 1, "yards_gained": -5},
        {"qb_scramble": 1, "yards_gained": 7},
        {"penalty": 1, "yards_gained": 15},
        {"play_type_nfl": "PUNT", "yards_gained": 8},
        {"play_type": "no_play"},
        {"touchdown": 1, "yards_gained": 50, "time_of_day": "2024-09-08T13:00:00"},
    ]
    raw = pd.DataFrame([common | change | {"play_id": i} for i, change in enumerate(changes)])
    plays = physical_plays(raw)
    assert plays.play_id.tolist() == [0, 1, 5]
    assert plays.action.tolist() == ["dropback", "dropback", "run"]
    assert plays.outcome.iloc[:2].tolist() == ["turnover", "gain_5_9"]
    assert pd.isna(plays.outcome.iloc[2])
    venues = pd.DataFrame({"stadium_id": ["VENUE"], "latitude_deg": [43.0], "longitude_deg": [-79.0]})
    joined, games = attach_weather(plays, venues)
    assert len(games) == 1
    assert joined.sun_elevation_deg.iloc[0] < 0
    assert joined.sun_up.iloc[0] == joined.sun_north.iloc[0] == 0
    assert pd.isna(joined.sun_azimuth_deg.iloc[2])
    assert pd.isna(joined.sun_up.iloc[2])
    with pytest.raises(ValueError, match="varies"):
        attach_weather(plays.assign(wind=[0, 10, 10]), venues)
