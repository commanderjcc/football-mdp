"""Run the bounded weather ablation specified in reports/weather/protocol.md."""

from __future__ import annotations

import argparse
import warnings
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from football_transition.explainable.evaluation import paired_game_bootstrap
from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.weather.nflverse_game_weather import (
    game_weather,
    parse_report,
    solar_position,
)

TRAIN_YEARS = (2021, 2022, 2023)
HOLDOUT_YEAR = 2024
KEYS = ["game_id", "play_id", "action"]
GAME_FIELDS = ["roof", "temp", "wind", "weather", "stadium_id", "game_date"]
EXCLUDED_FLAGS = (
    "penalty", "play_deleted", "qb_kneel", "qb_spike", "extra_point_attempt", "two_point_attempt",
    "defensive_two_point_attempt", "kickoff_attempt", "punt_attempt", "field_goal_attempt",
)
COLUMNS = [
    "game_id", "play_id", "season", "time_of_day", "play_type", "play_type_nfl", "yardline_100", "yards_gained",
    "qb_dropback", "qb_scramble", "touchdown", "td_team", "posteam", "defteam", "safety",
    "interception", "fumble_lost", "sack", "incomplete_pass", *EXCLUDED_FLAGS, *GAME_FIELDS,
]
WEATHER = [
    "temperature_f", "wind_mph", "wind_from_east_mph", "wind_from_north_mph",
    "rain_reported", "snow_reported", "sun_east", "sun_north", "sun_up",
]


def physical_plays(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep the physical cohort and label the broad action and observable outcome separately."""
    eligible = (
        raw.play_type.isin(["run", "pass"])
        & ~raw.play_type_nfl.isin(["PENALTY", "XP_KICK", "PAT2", "KICK_OFF", "FREE_KICK", "PUNT", "FIELD_GOAL"])
        & ~raw[list(EXCLUDED_FLAGS)].eq(1).any(axis=1)
    )
    plays = raw.loc[eligible].copy()
    if plays.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate physical play keys")
    dropback = plays.play_type.eq("pass") | plays[["qb_dropback", "qb_scramble", "sack"]].eq(1).any(axis=1)
    plays["action"] = np.where(dropback, "dropback", "run")

    gains = pd.cut(plays.yards_gained, [-np.inf, 0, 4, 9, np.inf],
                   labels=["gain_nonpositive", "gain_1_4", "gain_5_9", "gain_10_plus"])
    td = plays.touchdown.eq(1)
    flags = [
        td & plays.td_team.notna() & plays.td_team.eq(plays.posteam),
        (td & plays.td_team.notna() & plays.td_team.eq(plays.defteam)) | plays.safety.eq(1),
        td,
        plays[["interception", "fumble_lost"]].eq(1).any(axis=1),
        plays.sack.eq(1),
        plays.incomplete_pass.eq(1),
    ]
    outcomes = ["offense_td", "defense_td_or_safety", None, "turnover", "sack", "incomplete"]
    plays["outcome"] = np.select([flag.to_numpy(dtype=bool, na_value=False) for flag in flags],
                                 outcomes, default=gains.astype(object))
    return plays


def attach_weather(plays: pd.DataFrame, venues: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join game context and compute daylight geometry only from dated, offset-bearing play times."""
    it_varies = plays.groupby("game_id")[GAME_FIELDS + ["season"]].nunique(dropna=False).gt(1)
    if it_varies.any().any():
        raise ValueError("Game-level weather, venue or date metadata varies within a game")
    games = (
        plays[["game_id", "season", *GAME_FIELDS]].drop_duplicates("game_id")
        .merge(venues[["stadium_id", "latitude_deg", "longitude_deg"]], how="left", validate="many_to_one")
    )
    context = [
        asdict(game_weather(roof=row.roof, temp=row.temp, wind=row.wind, weather=row.weather))
        for row in games.itertuples()
    ]
    games = games.join(pd.DataFrame(context, index=games.index))
    plays = plays.merge(games.drop(columns=["season", *GAME_FIELDS]), on="game_id", validate="many_to_one")

    iso = plays.time_of_day.str.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)")
    utc = pd.to_datetime(plays.time_of_day.where(iso), format="ISO8601", errors="coerce", utc=True)
    date = pd.to_datetime(plays.game_date, format="%Y-%m-%d", errors="coerce", utc=True)
    utc = utc.where((utc.dt.normalize() - date).abs().le(pd.Timedelta(days=1)))
    plays["utc"] = utc
    solar_columns = ["sun_azimuth_deg", "sun_elevation_deg", "sun_azimuth_shift_deg", "sun_elevation_shift_deg"]
    plays[solar_columns] = np.nan
    exposed = plays.exposure.eq("exposed") & utc.notna()
    geometry = []
    for lat, lon, when in zip(plays.loc[exposed, "latitude_deg"], plays.loc[exposed, "longitude_deg"],
                              utc.loc[exposed], strict=True):
        solar = solar_position(lat, lon, when)
        if solar is None:
            geometry.append((np.nan, np.nan, np.nan, np.nan))
            continue
        shifted = solar_position(lat, lon, when + timedelta(minutes=15))
        assert shifted is not None  # Same verified coordinates and offset-aware time.
        angle_error = abs((shifted.azimuth_deg - solar.azimuth_deg + 180) % 360 - 180)
        geometry.append((
            solar.azimuth_deg, solar.elevation_deg, angle_error, abs(shifted.elevation_deg - solar.elevation_deg)
        ))
    if geometry:
        plays.loc[exposed, solar_columns] = geometry

    wind_angle = np.deg2rad(plays.wind_from_deg.astype(float))
    plays["wind_from_east_mph"] = plays.wind_mph * np.sin(wind_angle)
    plays["wind_from_north_mph"] = plays.wind_mph * np.cos(wind_angle)
    plays.loc[plays.wind_mph.eq(0), ["wind_from_east_mph", "wind_from_north_mph"]] = 0.0
    sol_angle = np.deg2rad(plays.sun_azimuth_deg)
    sol_elevation = np.deg2rad(plays.sun_elevation_deg)
    plays["sun_east"] = np.where(sol_elevation <= 0, 0, np.sin(sol_angle) * np.cos(sol_elevation))
    plays["sun_north"] = np.where(sol_elevation <= 0, 0, np.cos(sol_angle) * np.cos(sol_elevation))
    plays["sun_up"] = np.sin(sol_elevation).clip(lower=0)
    return plays, games


def score_pair(train: pd.DataFrame, test: pd.DataFrame, *, adjust_venue: bool) -> dict:
    venue_ids = sorted(train.stadium_id.dropna().unique())

    def field(frame: pd.DataFrame) -> np.ndarray:
        yard = frame.yardline_100.to_numpy() / 100
        hinges = np.stack([np.ones(len(frame)), yard, *[(yard - h).clip(0) for h in (.1, .25, .5, .75)]], axis=1)
        dropback = frame.action.eq("dropback").to_numpy()[:, None]
        blocks = [hinges * ~dropback, hinges * dropback]
        if adjust_venue:
            blocks.append(frame.stadium_id.to_numpy()[:, None] == np.asarray(venue_ids)[None, :])
        return np.concatenate(blocks, axis=1)

    features = StandardScaler().fit(train[WEATHER].astype(float))

    def weather_matrix(frame: pd.DataFrame) -> np.ndarray:
        scaled = features.transform(frame[WEATHER].astype(float))
        enriched = np.column_stack([np.nan_to_num(scaled), np.isnan(scaled)])
        dropback = frame.action.eq("dropback").to_numpy()[:, None]
        return np.column_stack([enriched * ~dropback, enriched * dropback])

    x_train, x_test = field(train), field(test)
    scores = []
    for fit, predict in [(x_train, x_test),
                         (np.column_stack([x_train, weather_matrix(train)]),
                          np.column_stack([x_test, weather_matrix(test)]))]:
        model = LogisticRegression(C=1, max_iter=500)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(fit, train.outcome)
        index = pd.Index(model.classes_).get_indexer(test.outcome)
        if (index < 0).any():
            raise ValueError("Holdout has an endpoint absent from training")
        nll = -model.predict_log_proba(predict)[np.arange(len(index)), index]
        scores.append(test[KEYS].assign(joint_nll=nll))
    baseline, weather = scores
    delta = paired_game_bootstrap(weather, baseline, seed=20241201)
    return {
        "fit": support(train), "holdout": support(test),
        "field_action_nll": baseline.joint_nll.mean(), "with_weather_nll": weather.joint_nll.mean(),
        "delta_nll": delta["point"], "game_cluster_ci95": delta["confidence_interval_95"],
    }


def support(frame: pd.DataFrame) -> dict:
    return {
        "plays": len(frame), "games": int(frame.game_id.nunique()), "venues": int(frame.stadium_id.nunique()),
        "action_counts": frame.action.value_counts().to_dict(), "outcome_counts": frame.outcome.value_counts().to_dict(),
    }


def differences(values: pd.Series) -> dict:
    values = values.dropna()
    return {
        "pairs": len(values), "different": int(values.gt(0).sum()),
        "median_absolute": float(values.median()) if len(values) else None,
        "p90_absolute": float(values.quantile(.9)) if len(values) else None,
        "max_absolute": float(values.max()) if len(values) else None,
    }


def availability(plays: pd.DataFrame, games: pd.DataFrame) -> dict:
    outdoor = plays.loc[plays.exposure.eq("exposed")]
    outdoor_games = games.loc[games.exposure.eq("exposed")].copy()
    reports = [parse_report(v) for v in outdoor_games.weather]
    text = pd.DataFrame([asdict(r) for r in reports], index=outdoor_games.index)
    fields = ["temperature_f", "wind_mph", "wind_from_deg", "rain_reported", "snow_reported"]
    outdoors = {field: {"games": int(outdoor_games[field].count()), "plays": int(outdoor[field].count())}
                for field in fields}
    outdoors["sun_azimuth_deg"] = {
        "games": int(outdoor.loc[outdoor.sun_azimuth_deg.notna(), "game_id"].nunique()),
        "plays": int(outdoor.sun_azimuth_deg.count()),
    }
    return {
        "all": support(plays),
        "game_exposure": games.exposure.value_counts().to_dict(),
        "play_exposure": plays.exposure.value_counts().to_dict(),
        "availability_exposed": outdoors,
        "missing_outcomes": int(plays.outcome.isna().sum()),
        "missing_field": int((~plays.yardline_100.between(0, 100)).sum()),
        "sacks": int(plays.sack.eq(1).sum()), "scrambles": int(plays.qb_scramble.eq(1).sum()),
        "turnover_flags": int(plays[["interception", "fumble_lost"]].eq(1).any(axis=1).sum()),
        "calm_games": int(outdoor_games.wind_mph.eq(0).sum()),
        "dry_sky_proxy_games": int((outdoor_games.rain_reported.eq(False) & outdoor_games.snow_reported.eq(False)).sum()),
        "rain_reported_games": int(outdoor_games.rain_reported.eq(True).sum()),
        "snow_reported_games": int(outdoor_games.snow_reported.eq(True).sum()),
        "temperature_disagreement_f": differences((outdoor_games.temp - text.temperature_f).abs()),
        "wind_speed_disagreement_mph": differences((outdoor_games.wind - text.wind_mph).abs()),
        "solar_azimuth_15min_shift_deg": differences(outdoor.sun_azimuth_shift_deg),
        "solar_elevation_15min_shift_deg": differences(outdoor.sun_elevation_shift_deg),
        "unmapped_solar_venues": sorted(outdoor.loc[outdoor.latitude_deg.isna(), "stadium_id"].dropna().unique()),
    }


def run(raw_root: Path, venue_csv: Path) -> dict:
    paths = [raw_root / f"play_by_play_{year}.parquet" for year in (*TRAIN_YEARS, HOLDOUT_YEAR)]
    raw = pd.concat((pd.read_parquet(path, columns=COLUMNS) for path in paths), ignore_index=True)
    plays, games = attach_weather(physical_plays(raw), pd.read_csv(venue_csv))
    numeric = plays[["temperature_f", "wind_mph"]].notna().all(axis=1)
    matched = plays.loc[numeric & plays.outcome.notna() & plays.yardline_100.between(0, 100)]
    train = matched.loc[matched.season.isin(TRAIN_YEARS)]
    test = matched.loc[matched.season.eq(HOLDOUT_YEAR)]
    known_venues = train.stadium_id.dropna().unique()
    return {
        "train_years": TRAIN_YEARS, "holdout_year": HOLDOUT_YEAR,
        "pbp_sha256": {path.name: digest(path) for path in paths},
        "venue_csv_sha256": digest(venue_csv),
        "availability": {
            "fit": availability(plays.loc[plays.season.isin(TRAIN_YEARS)], games.loc[games.season.isin(TRAIN_YEARS)]),
            "holdout": availability(plays.loc[plays.season.eq(HOLDOUT_YEAR)], games.loc[games.season.eq(HOLDOUT_YEAR)]),
        },
        "outdoor": score_pair(train, test, adjust_venue=False),
        "outdoor_venue_adjusted": score_pair(train.loc[train.stadium_id.notna()],
                                             test.loc[test.stadium_id.isin(known_venues)], adjust_venue=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--venues", type=Path, default=Path("reports/weather/venues.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/weather/results.json"))
    args = parser.parse_args()
    write_json(args.output, run(args.raw_root, args.venues))


if __name__ == "__main__":
    main()
