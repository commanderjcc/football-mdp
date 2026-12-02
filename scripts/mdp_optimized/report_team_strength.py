"""Evaluate the fixed team-strength ablation on the nflverse 2024 season."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import (
    ACTIONS,
    HALF_LIFE_DAYS,
    LEAGUE_SEEDS,
    PRIOR_PLAYS,
    RAW_COLUMNS,
    pregame_strengths,
    prepare_strength_plays,
)

HISTORY_SEASONS = (2021, 2022, 2023)
HOLDOUT_SEASON = 2024
BOOTSTRAP_SEED = 42
REPLICATES = 2000
VARIANTS = ("league", "offense_only", "defense_only", "both_adjusted", "both_unadjusted")


def coverage(plays: pd.DataFrame) -> dict:
    return {
        "plays": len(plays),
        "games": plays.game_id.nunique(),
        "missing_yards": int(plays.yards_gained.isna().sum()),
        "missing_offense": int(plays.posteam.isna().sum()),
        "missing_defense": int(plays.defteam.isna().sum()),
        **{
            flag: {"positive": int(plays[flag].eq(1).sum()), "missing": int(plays[flag].isna().sum())}
            for flag in ("sack", "qb_scramble", "interception", "fumble_lost")
        },
    }


def forecast(history: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    # Snapshot calls enforce earlier-date ordering even though the frame
    # contains data for the entire evaluation period.
    frames = []
    for day, games in holdout.groupby("game_date"):
        snapshot = pregame_strengths(history, day)
        for (action, offense, defense), plays in games.groupby(["action", "posteam", "defteam"], dropna=False):
            matchup = snapshot.matchup(action, offense, defense)
            league = matchup.league_yards
            attack = matchup.offense.strength
            prevention = matchup.defense.strength
            frames.append(plays.assign(
                history_max_date=snapshot.history_max_date,
                offense_weighted_plays=matchup.offense.weighted_plays,
                defense_weighted_plays=matchup.defense.weighted_plays,
                league=league,
                offense_only=league + attack,
                defense_only=league - prevention,
                both_adjusted=league + attack - prevention,
                both_unadjusted=league + matchup.offense.unadjusted_strength - matchup.defense.unadjusted_strength,
            ))
    return pd.concat(frames, ignore_index=True)


def compare(scored: pd.DataFrame) -> dict:
    errors = scored[list(VARIANTS)].sub(scored.yards_gained, axis=0)
    squared = errors.pow(2)
    by_game = squared.groupby(scored.game_id).sum()
    counts = scored.groupby("game_id").size().to_numpy()
    # Each draw uses the same games for every variant and retains play weighting.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(0, len(counts), size=(REPLICATES, len(counts)))
    sizes = counts[picks].sum(axis=1)
    comparisons = {}
    for variant, control in (
        *((variant, "league") for variant in VARIANTS if variant != "league"),
        ("both_adjusted", "both_unadjusted"),
    ):
        delta = by_game[variant] - by_game[control]
        draws = delta.to_numpy()[picks].sum(axis=1) / sizes
        comparisons[f"{variant}_minus_{control}"] = {
            "mse_delta": float(delta.sum() / len(scored)),
            "ci_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return {
        **coverage(scored),
        "offense_cold_start": int(scored.offense_weighted_plays.eq(0).sum()),
        "defense_cold_start": int(scored.defense_weighted_plays.eq(0).sum()),
        "models": {
            variant: {
                "rmse_yards": float(np.sqrt(squared[variant].mean())),
                "mae_yards": float(errors[variant].abs().mean()),
            }
            for variant in VARIANTS
        },
        "comparisons_yards_squared": comparisons,
    }


def run(raw_dir: Path) -> dict:
    frames = []
    inputs = {}
    for season in (*HISTORY_SEASONS, HOLDOUT_SEASON):
        path = raw_dir / f"play_by_play_{season}.parquet"
        raw = pd.read_parquet(path, columns=list(RAW_COLUMNS))
        if not raw.season.eq(season).all():
            raise ValueError(f"Unexpected source season in {path.name}")
        plays = prepare_strength_plays(raw)
        frames.append(plays)
        inputs[str(season)] = {
            "url": f"https://github.com/nflverse/nflverse-data/releases/download/pbp/{path.name}",
            "sha256": digest(path),
            "raw_records": len(raw),
            "cohort": coverage(plays),
        }
    history = pd.concat(frames, ignore_index=True)
    holdout = history.loc[history.season.eq(HOLDOUT_SEASON)]
    predictions = forecast(history, holdout)
    if len(predictions) != len(holdout) or predictions.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Forecasts must cover exactly the holdout plays")
    scored = predictions.loc[predictions.yards_gained.notna()]
    return {
        "source": "nflverse / nflfastR public NFL play-by-play",
        "terms": "https://nflverse.nflverse.com/#data",
        "actual_snapshot_download_time": None,
        "inputs": inputs,
        "protocol": {
            "history_seasons": HISTORY_SEASONS,
            "holdout_source_season": HOLDOUT_SEASON,
            "holdout_dates": [holdout.game_date.min(), holdout.game_date.max()],
            "last_history_date_at_first_forecast": str(predictions.iloc[0].history_max_date),
            "half_life_days": HALF_LIFE_DAYS,
            "prior_plays_per_role_and_action": PRIOR_PLAYS,
            "league_yards_seeds": dict(LEAGUE_SEEDS),
            "game_bootstrap": {"replicates": REPLICATES, "seed": BOOTSTRAP_SEED},
        },
        "effects": {
            "pooled": compare(scored),
            **{action: compare(scored.loc[scored.action.eq(action)]) for action in ACTIONS},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("reports/team-strength/benchmark.json"))
    args = parser.parse_args()
    write_json(args.output, run(args.raw_dir))


if __name__ == "__main__":
    main()
