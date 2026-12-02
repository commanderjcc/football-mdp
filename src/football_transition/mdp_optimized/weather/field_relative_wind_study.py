"""Run the snap-time, field-relative weather comparison in reports/weather/protocol.md."""

from __future__ import annotations

import argparse
import hashlib
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from football_transition.explainable.evaluation import paired_game_bootstrap
from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.weather.asos_minute_weather import (
    METAR_URL,
    ONE_MINUTE_URL,
    fetch_all,
    read_metar,
    read_one_minute,
    snap_weather,
)
from football_transition.mdp_optimized.weather.field_relative_wind import axis_components, glare, headwind
from football_transition.mdp_optimized.weather.gamebook_attack_direction import (
    GAMEBOOK_URL,
    attack_bearing,
    end_bearing,
    goals_from_row,
)
from football_transition.mdp_optimized.weather.nflverse_game_weather_study import (
    COLUMNS,
    HOLDOUT_YEAR,
    KEYS,
    TRAIN_YEARS,
    WEATHER,
    attach_weather,
    physical_plays,
    support,
)

SNAP = [
    "snap_temperature_f", "snap_wind_mph", "along_wind_mph", "cross_wind_mph", "headwind_mph",
    "rain_now", "snow_now", "precip_in_15min", "glare",
]
SEED = 20241201


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snap_features(plays: pd.DataFrame, venues: pd.DataFrame, goals: pd.DataFrame, cache: Path,
                  *, fetch: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach snap-time station weather, field-relative wind, glare and attack bearing to exposed plays."""
    plays = plays.merge(venues[["stadium_id", "field_axis_deg"]], on="stadium_id", how="left", validate="many_to_one")
    exposed = plays.loc[plays.exposure.eq("exposed")]
    stations = venues[["stadium_id", "asos_1min_station", "metar_station"]]
    if fetch:
        fetch_all(exposed, stations, cache)
    station = stations.set_index("stadium_id")
    parts, manifest = [], []
    for game_id, game in exposed.groupby("game_id"):
        stadium = game.stadium_id.iloc[0]
        frames = {}
        for source, reader in (("asos_1min", read_one_minute), ("metar", read_metar)):
            sid = station[f"{source}_station" if source == "asos_1min" else "metar_station"].get(stadium)
            path = cache / source / str(sid) / f"{game_id}.csv"
            if isinstance(sid, str) and path.exists():
                frames[source] = reader(path)
                manifest.append({"game_id": game_id, "source": source, "station": sid,
                                 "rows": len(frames[source]), "sha256": _sha256(path),
                                 "retrieved_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()})
        parts.append(snap_weather(game.utc, frames.get("asos_1min"), frames.get("metar")))
    snap = pd.concat(parts) if parts else pd.DataFrame()
    plays = plays.join(snap.add_prefix("snap_").rename(columns={
        "snap_wind_resolution": "wind_resolution", "snap_precip_resolution": "precip_resolution",
        "snap_rain_now": "rain_now", "snap_snow_now": "snow_now", "snap_precip_in_15min": "precip_in_15min",
    }))

    plays = plays.merge(goals, on="game_id", how="left", validate="many_to_one")
    bearings = []
    for row in plays.itertuples():
        if row.exposure != "exposed" or not isinstance(row.first_half_team, str):
            bearings.append(np.nan)
            continue
        value = attack_bearing(goals_from_row(pd.Series(row._asdict())), offense=row.posteam, defense=row.defteam,
                               quarter=int(row.qtr) if pd.notna(row.qtr) else 0, field_axis_deg=row.field_axis_deg)
        bearings.append(np.nan if value is None else value)
    plays["attack_bearing_deg"] = bearings
    plays["along_wind_mph"], plays["cross_wind_mph"] = axis_components(
        plays.snap_wind_mph, plays.snap_wind_from_deg, plays.field_axis_deg)
    plays["headwind_mph"] = headwind(plays.snap_wind_mph, plays.snap_wind_from_deg, plays.attack_bearing_deg)
    plays["glare"] = glare(plays.sun_azimuth_deg, plays.sun_elevation_deg, plays.field_axis_deg)
    return plays, pd.DataFrame(manifest)


def _design(train: pd.DataFrame, columns: list[str], *, gate: bool):
    """Training-standardized block with knownness flags. A gate zeroes it for sheltered plays."""
    open_air = train.exposure.eq("exposed") if gate else pd.Series(True, index=train.index)
    scaler = StandardScaler().fit(train.loc[open_air, columns].astype(float))

    def matrix(frame: pd.DataFrame) -> np.ndarray:
        scaled = scaler.transform(frame[columns].astype(float))
        block = np.column_stack([np.nan_to_num(scaled), np.isnan(scaled)]).astype(float)
        if gate:
            exposed = frame.exposure.eq("exposed").to_numpy(float)[:, None]
            block = np.column_stack([block * exposed, exposed])
        dropback = frame.action.eq("dropback").to_numpy()[:, None]
        return np.column_stack([block * ~dropback, block * dropback])

    return matrix


def score_arms(train: pd.DataFrame, test: pd.DataFrame, arms: dict[str, tuple[list[str], bool]],
               *, adjust_venue: bool) -> dict:
    venue_ids = sorted(train.stadium_id.dropna().unique())

    def field(frame: pd.DataFrame) -> np.ndarray:
        yard = frame.yardline_100.to_numpy() / 100
        hinges = np.stack([np.ones(len(frame)), yard, *[(yard - h).clip(0) for h in (.1, .25, .5, .75)]], axis=1)
        dropback = frame.action.eq("dropback").to_numpy()[:, None]
        blocks = [hinges * ~dropback, hinges * dropback]
        if adjust_venue:
            blocks.append(frame.stadium_id.to_numpy()[:, None] == np.asarray(venue_ids)[None, :])
        return np.concatenate(blocks, axis=1)

    def nll(x_train: np.ndarray, x_test: np.ndarray) -> pd.DataFrame:
        model = LogisticRegression(C=1, max_iter=500)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x_train, train.outcome)
        index = pd.Index(model.classes_).get_indexer(test.outcome)
        if (index < 0).any():
            raise ValueError("Holdout has an endpoint absent from training")
        return test[KEYS].assign(joint_nll=-model.predict_log_proba(x_test)[np.arange(len(index)), index])

    base_train, base_test = field(train), field(test)
    control = nll(base_train, base_test)
    result = {"fit": support(train), "holdout": support(test), "control_nll": control.joint_nll.mean(), "arms": {}}
    for name, (columns, gate) in arms.items():
        matrix = _design(train, columns, gate=gate)
        scored = nll(np.column_stack([base_train, matrix(train)]), np.column_stack([base_test, matrix(test)]))
        delta = paired_game_bootstrap(scored, control, seed=SEED)
        result["arms"][name] = {"nll": scored.joint_nll.mean(), "delta_nll": delta["point"],
                                "game_cluster_ci95": delta["confidence_interval_95"]}
    return result


def _counts(frame: pd.DataFrame, column: str) -> dict:
    return {str(k): int(v) for k, v in frame[column].value_counts(dropna=False).items()}


def _quantiles(values: pd.Series) -> dict:
    values = values.dropna().abs()
    if values.empty:
        return {"n": 0}
    return {"n": len(values), "median": float(values.median()), "p90": float(values.quantile(.9)),
            "max": float(values.max())}


def coverage(plays: pd.DataFrame) -> dict:
    """Exposed-play coverage by season for each new input."""
    out = {}
    for season, frame in plays.loc[plays.exposure.eq("exposed")].groupby("season"):
        out[int(season)] = {
            "plays": len(frame), "games": int(frame.game_id.nunique()),
            "wind_resolution": _counts(frame, "wind_resolution"),
            "precip_resolution": _counts(frame, "precip_resolution"),
            "precip_15min_known": int(frame.precip_in_15min.notna().sum()),
            "field_axis_known": int(frame.field_axis_deg.notna().sum()),
            "gamebook_parsed_games": int(frame.loc[frame.first_half_team.notna(), "game_id"].nunique()),
            "attack_bearing_known": int(frame.attack_bearing_deg.notna().sum()),
            "headwind_known": int(frame.headwind_mph.notna().sum()),
            "along_cross_known": int(frame.along_wind_mph.notna().sum()),
            "glare_known": int(frame.glare.notna().sum()), "glare_plays": int(frame.glare.eq(1).sum()),
            "rain_now_plays": int(frame.rain_now.eq(True).sum()), "snow_now_plays": int(frame.snow_now.eq(True).sum()),
            "rain_now_games": int(frame.loc[frame.rain_now.eq(True), "game_id"].nunique()),
            "snow_now_games": int(frame.loc[frame.snow_now.eq(True), "game_id"].nunique()),
            "station_offset_min_by_resolution": {
                str(k): _quantiles(g.snap_station_offset_min) for k, g in frame.groupby("wind_resolution")
            },
        }
    return out


def gamebook_checks(goals: pd.DataFrame, games: pd.DataFrame, venues: pd.DataFrame) -> dict:
    """How many defended-goal labels identify an end of the measured field axis, and their angular offsets."""
    merged = goals.merge(games[["game_id", "stadium_id"]].drop_duplicates(), on="game_id", how="left").merge(
        venues[["stadium_id", "field_axis_deg"]], on="stadium_id", how="left")
    label = {"north": 0, "east": 90, "south": 180, "west": 270}
    offsets, unresolved = [], 0
    for row in merged.itertuples():
        for goal in (row.first_half_goal, row.second_half_goal):
            if not isinstance(goal, str):
                continue
            end = end_bearing(goal, row.field_axis_deg)
            if end is None:
                unresolved += 1
            else:
                offsets.append(abs((end - label[goal] + 180) % 360 - 180))
    return {"games": len(goals), "gamebooks": int(goals.gamebook.sum()),
            "with_both_halves": int(goals.second_half_goal.notna().sum()),
            "labels_resolved": len(offsets), "labels_unresolved": unresolved,
            "label_to_end_offset_deg": _quantiles(pd.Series(offsets, dtype=float))}


def bdb_direction_check(plays: pd.DataFrame, bdb_dir: Path) -> dict:
    """Compare gamebook-derived attack bearings with BDB tracking playDirection (2022 weeks 1–9).

    The tracking frame's compass orientation is undocumented, so agreement means a single
    left/right-to-bearing mapping per venue explains every play there.
    """
    direction = pd.concat(
        pd.read_parquet(path, columns=["gameId", "playId", "playDirection"]).drop_duplicates(["gameId", "playId"])
        for path in sorted(bdb_dir.glob("tracking_week_*.parquet"))
    )
    columns = ["old_game_id", "play_id", "stadium_id", "attack_bearing_deg", "field_axis_deg"]
    keyed = plays.loc[plays.attack_bearing_deg.notna(), columns]
    keyed = keyed.assign(gameId=pd.to_numeric(keyed.old_game_id), playId=keyed.play_id.astype(int))
    joined = keyed.merge(direction, on=["gameId", "playId"], how="inner")
    toward_axis = ((joined.attack_bearing_deg - joined.field_axis_deg % 180 + 180) % 360 - 180).abs() < 90
    joined["same"] = toward_axis == joined.playDirection.eq("right")
    share = joined.groupby("stadium_id").same.mean()
    matched = joined.groupby("stadium_id").same.agg(lambda s: max(s.sum(), len(s) - s.sum()))
    return {"plays": len(joined), "games": int(joined.gameId.nunique()), "venues": int(joined.stadium_id.nunique()),
            "plays_matching_venue_mapping": int(matched.sum()),
            "min_venue_share": float(np.maximum(share, 1 - share).min()) if len(share) else None}


def run(raw_root: Path, venue_csv: Path, goals_csv: Path, games_csv: Path, cache: Path, bdb_dir: Path | None,
        *, fetch: bool) -> tuple[dict, pd.DataFrame]:
    paths = [raw_root / f"play_by_play_{year}.parquet" for year in (*TRAIN_YEARS, HOLDOUT_YEAR)]
    raw = pd.concat((pd.read_parquet(path, columns=[*COLUMNS, "qtr", "old_game_id"]) for path in paths),
                    ignore_index=True)
    venues = pd.read_csv(venue_csv)
    goals = pd.read_csv(goals_csv)
    plays, _ = attach_weather(physical_plays(raw), venues)
    plays, iem_manifest = snap_features(plays, venues, goals, cache, fetch=fetch)

    known = plays.outcome.notna() & plays.yardline_100.between(0, 100)
    in_train, in_test = plays.season.isin(TRAIN_YEARS), plays.season.eq(HOLDOUT_YEAR)
    switch = plays.loc[known & plays.exposure.isin(["exposed", "sheltered"])]
    exposed = plays.loc[known & plays.exposure.eq("exposed") & plays[["temperature_f", "wind_mph"]].notna().all(axis=1)]
    arms_exposed = {"game_level_compass": (WEATHER, False), "snap_field_relative": (SNAP, False)}
    known_venues = exposed.loc[in_train, "stadium_id"].dropna().unique()
    exposed_test = exposed.loc[in_test]

    results = {
        "train_years": TRAIN_YEARS, "holdout_year": HOLDOUT_YEAR, "seed": SEED, "snap_features": SNAP,
        "pbp_sha256": {path.name: digest(path) for path in paths},
        "venue_csv_sha256": digest(venue_csv), "nflverse_games_sha256": digest(games_csv),
        "gamebook_goals_sha256": digest(goals_csv),
        "sources": {
            "asos_1min": f"{ONE_MINUTE_URL}?station=<asos_1min_station>&vars=tmpf,sknt,drct,gust_sknt,ptype,precip"
                         "&sts=<start>&ets=<end>&sample=1min&what=download&tz=UTC",
            "metar": f"{METAR_URL}?station=<metar_station>&data=tmpf,sknt,drct,gust,wxcodes&sts=<start>&ets=<end>"
                     "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=empty&report_type=3&report_type=4",
            "gamebook": GAMEBOOK_URL,
            "iem_files": len(iem_manifest),
            "iem_combined_sha256": hashlib.sha256(
                "".join(iem_manifest.sort_values(["game_id", "source"]).sha256).encode()).hexdigest(),
        },
        "coverage": coverage(plays),
        "gamebook_checks": gamebook_checks(goals, plays[["game_id", "stadium_id"]], venues),
        "roof_switch": score_arms(switch.loc[in_train], switch.loc[in_test],
                                  {"snap_field_relative": (SNAP, True)}, adjust_venue=False),
        "exposed": score_arms(exposed.loc[in_train], exposed_test, arms_exposed, adjust_venue=False),
        "exposed_venue_adjusted": score_arms(
            exposed.loc[in_train & exposed.stadium_id.notna()],
            exposed_test.loc[exposed_test.stadium_id.isin(known_venues)], arms_exposed, adjust_venue=True),
    }
    if bdb_dir is not None:
        results["bdb_direction_check"] = bdb_direction_check(plays, bdb_dir)
    return results, iem_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--venues", type=Path, default=Path("reports/weather/venues.csv"))
    parser.add_argument("--goals", type=Path, default=Path("data/weather/gamebook_goals.csv"))
    parser.add_argument("--games", type=Path, default=Path("data/weather/nflverse_games.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/weather/iem"))
    parser.add_argument("--bdb", type=Path, default=None, help="Directory with BDB 2025 tracking_week_*.parquet")
    parser.add_argument("--fetch", action="store_true", help="Download missing IEM windows before scoring")
    parser.add_argument("--output", type=Path, default=Path("reports/weather/field_relative_results.json"))
    parser.add_argument("--manifest", type=Path, default=Path("reports/weather/iem_manifest.csv"))
    args = parser.parse_args()
    results, manifest = run(args.raw_root, args.venues, args.goals, args.games, args.cache, args.bdb,
                               fetch=args.fetch)
    write_json(args.output, results)
    manifest.sort_values(["game_id", "source"]).to_csv(args.manifest, index=False)


if __name__ == "__main__":
    main()
