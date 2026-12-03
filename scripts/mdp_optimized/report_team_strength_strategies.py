"""Compare pregame team-strength strategies on the fixed nflverse 2024 holdout.

See reports/team-strength-strategies/protocol.md for the fixed protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logit, logsumexp
from sklearn.linear_model import LogisticRegression

from football_transition.core.plays import GAIN_LABELS, action_support, prepare_frame
from football_transition.core.plays import RAW_COLUMNS as KERNEL_COLUMNS
from football_transition.mdp_optimized.team_strength import game_dominance, rare_event_rates
from football_transition.mdp_optimized.team_strength.epa_ridge import (
    RAW_COLUMNS as STRENGTH_COLUMNS,
)
from football_transition.mdp_optimized.team_strength.epa_ridge import (
    pregame_epa_strengths,
    prepare_epa_plays,
)
from football_transition.mdp_optimized.team_strength.market_implied import GAME_COLUMNS, implied_points
from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import (
    ACTIONS,
    HALF_LIFE_DAYS,
    PRIOR_PLAYS,
    pregame_strengths,
)
from football_transition.tracking import digest, write_json

BURN_IN_SEASONS = (2021,)
TRAIN_SEASONS = (2022, 2023)
HOLDOUT_SEASON = 2024
BAND_EDGES = (0, 5, 10, 20, 50, 80, 95, 99)
L2_C = 1.0
TABLE_MIX = 0.01
TABLE_PSEUDOCOUNT = 0.5
GAIN_PRIOR_PLAYS = 50
TILT_L2 = 1.0
GAIN_SCORES = np.linspace(-1, 1, len(GAIN_LABELS))
BOOTSTRAP_SEED = 20241201
REPLICATES = 2000
RIDGES = ("yards", "epa", "success")
PREREGISTERED = ("league", "yards_ridge", "epa_ridge", "success_ridge", "market_implied", "rare_event_rates")
# Added after the 2024 holdout had been scored (see protocol.md, addendum), so it
# is reported but never enters the recommendation.
STRATEGIES = (*PREREGISTERED, "dominance_rating")
DOMINANCE_COLUMNS = ["dominance_for", "dominance_against"]
REFERENCE = "yards_ridge"


def strategy_columns(strategy: str, action: str) -> list[str]:
    if strategy == "league":
        return []
    if strategy == "market_implied":
        return ["implied_for", "implied_against"]
    if strategy == "dominance_rating":
        return DOMINANCE_COLUMNS
    if strategy == "rare_event_rates":
        return [f"{event}_{side}" for event in rare_event_rates.ACTION_EVENTS[action]
                for side in ("offense", "defense")]
    ridge = strategy.removesuffix("_ridge")
    return [f"{ridge}_offense", f"{ridge}_defense"]


def load_season(raw_dir: Path, season: int) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    path = raw_dir / f"play_by_play_{season}.parquet"
    wanted = {*KERNEL_COLUMNS, *STRENGTH_COLUMNS, *GAME_COLUMNS, *game_dominance.RAW_COLUMNS}
    raw = pd.read_parquet(path, columns=sorted(wanted & set(pq.read_schema(path).names)))
    if not raw.season.eq(season).all():
        raise ValueError(f"Unexpected source season in {path.name}")
    plays = rare_event_rates.rare_event_flags(prepare_epa_plays(raw))
    kernel, _ = prepare_frame(raw)
    kernel = kernel[["game_id", "play_id", "action", "yardline_100", "event", "gain_bin", "target"]]
    plays = plays.merge(kernel.rename(columns={"action": "kernel_action"}), on=["game_id", "play_id"], how="left")
    market = implied_points(raw).rename(columns={"team": "posteam"})
    plays = plays.merge(market, on=["game_id", "posteam"], how="left")
    source = {
        "url": f"https://github.com/nflverse/nflverse-data/releases/download/pbp/{path.name}",
        "sha256": digest(path),
        "raw_records": len(raw),
        "strength_cohort": len(plays),
        "games": int(plays.game_id.nunique()),
        "missing_market_line": int(plays.implied_for.isna().sum()),
    }
    return plays, source, game_dominance.game_dominance(raw)


def pregame_features(history: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """Attach every strategy's features from one snapshot per calendar date."""
    frames = []
    for day, games in plays.groupby("game_date"):
        ridges = {
            "yards": pregame_strengths(history, day),
            "epa": pregame_epa_strengths(history, day, "epa"),
            "success": pregame_epa_strengths(history, day, "success"),
        }
        rates = rare_event_rates.pregame_rates(history, day)
        for (action, offense, defense), rows in games.groupby(["action", "posteam", "defteam"]):
            values = {"league_yards": ridges["yards"].league[action],
                      "history_max_date": str(ridges["yards"].history_max_date)}
            for name, snapshot in ridges.items():
                matchup = snapshot.matchup(action, offense, defense)
                values[f"{name}_offense"] = matchup.offense.strength
                values[f"{name}_defense"] = matchup.defense.strength
                values[f"{name}_cold_start"] = min(matchup.offense.weighted_plays,
                                                   matchup.defense.weighted_plays) == 0
            for event in rare_event_rates.ACTION_EVENTS[action]:
                league, attack, prevention = rates.matchup(action, event, offense, defense)
                values[f"{event}_offense"] = logit(attack.rate) - logit(league)
                values[f"{event}_defense"] = logit(prevention.rate) - logit(league)
            frames.append(rows.assign(**values))
    return pd.concat(frames, ignore_index=True)


def bands(frame: pd.DataFrame) -> np.ndarray:
    band = pd.cut(frame.yardline_100, BAND_EDGES, labels=False)
    if band.isna().any():
        raise ValueError("Every scored play needs a yardline inside the fixed bands")
    return band.to_numpy(dtype=int)


def standardized(frame: pd.DataFrame, columns: list[str], center: pd.Series, scale: pd.Series) -> np.ndarray:
    return ((frame[columns] - center) / scale).to_numpy().reshape(len(frame), len(columns))


def gain_tables(train: pd.DataFrame, events: list[str]) -> np.ndarray:
    """P(gain bin | event, field band): band counts pooled toward the action's event table."""
    shape = (len(events), len(BAND_EDGES) - 1, len(GAIN_LABELS))
    counts = np.zeros(shape)
    np.add.at(counts, (pd.Index(events).get_indexer(train.event), bands(train),
                       pd.Index(GAIN_LABELS).get_indexer(train.gain_bin)), 1)
    pooled = counts.sum(axis=1, keepdims=True) + TABLE_PSEUDOCOUNT
    pooled /= pooled.sum(axis=2, keepdims=True)
    return (counts + GAIN_PRIOR_PLAYS * pooled) / (counts.sum(axis=2, keepdims=True) + GAIN_PRIOR_PLAYS)


def tilted(base: np.ndarray, shift: np.ndarray) -> np.ndarray:
    logits = np.log(base) + shift[:, None] * GAIN_SCORES
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def fit_tilt(base: np.ndarray, observed: np.ndarray, features: np.ndarray) -> np.ndarray:
    """One ridge-penalized coefficient per feature shifting the gain-bin distribution."""
    if features.shape[1] == 0 or len(observed) == 0:
        return np.zeros(features.shape[1])

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        probability = tilted(base, features @ beta)
        loss = -np.log(probability[np.arange(len(observed)), observed]).sum() + 0.5 * TILT_L2 * beta @ beta
        gradient = -features.T @ (GAIN_SCORES[observed] - probability @ GAIN_SCORES) + TILT_L2 * beta
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Gain tilt failed to converge: {result.message}")
    return result.x


def score_action(train: pd.DataFrame, test: pd.DataFrame, action: str,
                 strategies: tuple[str, ...] = STRATEGIES) -> tuple[pd.DataFrame, dict]:
    """Per-play joint/event NLL and squared yards error for every strategy."""
    support = pd.Index([label for label in action_support(action) if not label.startswith("penalty|")])
    events = list(dict.fromkeys(support.str.split("|").str[0]))
    event_mask = support.str.split("|").str[0].to_numpy() == test.event.to_numpy()[:, None]
    target_index = support.get_indexer(test.target)
    if (target_index < 0).any() or (support.get_indexer(train.target) < 0).any():
        raise ValueError("A target lies outside the fixed non-penalty action support")
    counts = train.target.value_counts().reindex(support, fill_value=0).to_numpy()
    table = (counts + TABLE_PSEUDOCOUNT) / (counts.sum() + TABLE_PSEUDOCOUNT * len(support))
    gains = gain_tables(train, events)
    train_band, test_band = bands(train), bands(test)
    train_bin = pd.Index(GAIN_LABELS).get_indexer(train.gain_bin)
    one_hot = np.arange(1, len(BAND_EDGES) - 1)
    rows = np.arange(len(test))
    losses = {"yards_ridge_native_se": (
        test.league_yards + test.yards_offense - test.yards_defense - test.yards_gained).pow(2).to_numpy()}
    fits = {}
    for strategy in strategies:
        columns = strategy_columns(strategy, action)
        center, scale = train[columns].mean(), train[columns].std()
        x_train, x_test = standardized(train, columns, center, scale), standardized(test, columns, center, scale)
        model = LogisticRegression(C=L2_C, max_iter=2000)
        model.fit(np.column_stack([train_band[:, None] == one_hot, x_train]), train.event)
        event_probability = np.zeros((len(test), len(events)))
        event_probability[:, pd.Index(events).get_indexer(model.classes_)] = model.predict_proba(
            np.column_stack([test_band[:, None] == one_hot, x_test]))
        joint = np.empty((len(test), len(events), len(GAIN_LABELS)))
        tilts = {}
        for e, event in enumerate(events):
            seen = train.event.eq(event).to_numpy()
            beta = fit_tilt(gains[e, train_band[seen]], train_bin[seen], x_train[seen])
            tilts[event] = dict(zip(columns, beta.tolist(), strict=True))
            joint[:, e] = event_probability[:, [e]] * tilted(gains[e, test_band], x_test @ beta)
        probability = (1 - TABLE_MIX) * joint.reshape(len(test), -1) + TABLE_MIX * table
        losses[f"{strategy}_joint"] = -np.log(probability[rows, target_index])
        losses[f"{strategy}_event"] = -np.log((probability * event_mask).sum(axis=1))
        # Yards: rolling league mean plus a linear map of centered features fit on training plays.
        coefficients = np.zeros(len(columns))
        if columns:
            coefficients = np.linalg.lstsq((train[columns] - center).to_numpy(),
                                           (train.yards_gained - train.league_yards).to_numpy(), rcond=None)[0]
        prediction = test.league_yards + (test[columns] - center).to_numpy() @ coefficients
        losses[f"{strategy}_se"] = (prediction - test.yards_gained).pow(2).to_numpy()
        fits[strategy] = {"features": columns, "event_lbfgs_iterations": int(model.n_iter_.max()),
                          "event_converged": bool(model.n_iter_.max() < model.max_iter),
                          "gain_tilts": tilts,
                          "yards_coefficients": dict(zip(columns, coefficients.tolist(), strict=True))}
    return test.assign(**losses), fits


def summarize(rows: pd.DataFrame, games: pd.Index, draws: np.ndarray, strategies: tuple[str, ...] = STRATEGIES) -> dict:
    counts = rows.game_id.value_counts().reindex(games, fill_value=0).to_numpy()
    sizes = counts[draws].sum(axis=1)

    def interval(column: str, control: str) -> dict:
        delta = rows[column] - rows[control]
        by_game = delta.groupby(rows.game_id).sum().reindex(games, fill_value=0).to_numpy()
        ci = np.percentile(by_game[draws].sum(axis=1) / sizes, [2.5, 97.5]).tolist()
        return {"difference": float(delta.mean()), "ci95": ci, "upper_below_zero": ci[1] < 0}

    summary = {"plays": len(rows), "games": int(rows.game_id.nunique()), "models": {}, "comparisons": {}}
    for strategy in strategies:
        summary["models"][strategy] = {
            "joint_nll": float(rows[f"{strategy}_joint"].mean()),
            "event_nll": float(rows[f"{strategy}_event"].mean()),
            "rmse_yards": float(np.sqrt(rows[f"{strategy}_se"].mean())),
        }
    summary["models"]["yards_ridge_native"] = {"rmse_yards": float(np.sqrt(rows.yards_ridge_native_se.mean()))}
    pairs = [(s, "league") for s in strategies if s != "league"]
    pairs += [(s, REFERENCE) for s in strategies if s not in ("league", REFERENCE)]
    for strategy, control in pairs:
        summary["comparisons"][f"{strategy}_minus_{control}"] = {
            metric: interval(f"{strategy}_{suffix}", f"{control}_{suffix}")
            for metric, suffix in (("joint_nll", "joint"), ("event_nll", "event"), ("mse_yards", "se"))
        }
    summary["comparisons"]["yards_ridge_native_minus_league"] = {
        "mse_yards": interval("yards_ridge_native_se", "league_se")}
    return summary


def decide(pooled: dict) -> dict:
    comparisons = pooled["comparisons"]
    beats_league = [s for s in PREREGISTERED[1:] if comparisons[f"{s}_minus_league"]["joint_nll"]["upper_below_zero"]]
    beats_reference = [s for s in beats_league if s != REFERENCE
                       and comparisons[f"{s}_minus_{REFERENCE}"]["joint_nll"]["upper_below_zero"]]
    if beats_reference:
        choice = min(beats_reference, key=lambda s: pooled["models"][s]["joint_nll"])
    elif REFERENCE in beats_league:
        choice = REFERENCE
    else:
        choice = "league"
    return {"beats_league": beats_league, f"beats_{REFERENCE}": beats_reference, "recommended": choice}


def run(raw_dir: Path, train_seasons=TRAIN_SEASONS, holdout_season=HOLDOUT_SEASON,
        burn_in_seasons=BURN_IN_SEASONS) -> dict:
    seasons = (*burn_in_seasons, *train_seasons, holdout_season)
    loaded = {season: load_season(raw_dir, season) for season in seasons}
    history = pd.concat([loaded[season][0] for season in seasons], ignore_index=True)
    scored_seasons = history.season.isin((*train_seasons, holdout_season))
    checkpoint_date = game_dominance.latest_training_game_date()
    forecast_plays = history.loc[scored_seasons]
    if pd.to_datetime(forecast_plays.game_date).dt.normalize().le(pd.Timestamp(checkpoint_date)).any():
        raise ValueError(f"Forecast dates must be strictly after the win-probability training cutoff {checkpoint_date}")
    features = pregame_features(history, forecast_plays)
    dominance = game_dominance.pregame_team_dominance(
        pd.concat([loaded[season][2] for season in seasons], ignore_index=True))
    features = features.merge(dominance[["game_id", "team", *DOMINANCE_COLUMNS]]
                              .rename(columns={"team": "posteam"}), on=["game_id", "posteam"], how="left")
    usable = (features.target.notna() & features.kernel_action.eq(features.action)
              & features.yards_gained.notna() & features.implied_for.notna()
              & features.posteam.notna() & features.defteam.notna())
    cohort = {str(season): {"plays": int(features.season.eq(season).sum()),
                            "scored": int((usable & features.season.eq(season)).sum())}
              for season in (*train_seasons, holdout_season)}
    features = features.loc[usable]
    train = features.loc[features.season.isin(train_seasons)]
    test = features.loc[features.season.eq(holdout_season)]
    strategies = STRATEGIES
    unavailable = {}
    dominance_scales = train.groupby("action")[DOMINANCE_COLUMNS].std().reindex(ACTIONS)
    if not dominance_scales.gt(0).to_numpy().all():
        strategies = PREREGISTERED
        unavailable["dominance_rating"] = "Pregame dominance features lack variation in at least one training action"
    scored, fits = [], {}
    for action in ACTIONS:
        losses, fits[action] = score_action(train.loc[train.action.eq(action)], test.loc[test.action.eq(action)],
                                            action, strategies)
        scored.append(losses)
    scored = pd.concat(scored, ignore_index=True)
    games = pd.Index(sorted(scored.game_id.unique()))
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(games), size=(REPLICATES, len(games)))
    groups = {"pooled": scored.index == scored.index, **{a: scored.action.eq(a).to_numpy() for a in ACTIONS}}
    effects = {name: summarize(scored.loc[mask], games, draws, strategies) for name, mask in groups.items()}
    return {
        "source": "nflverse / nflfastR public NFL play-by-play",
        "terms": "https://nflverse.nflverse.com/#data",
        "inputs": {str(season): loaded[season][1] for season in seasons},
        "protocol": {
            "burn_in_seasons": burn_in_seasons, "train_seasons": train_seasons,
            "holdout_season": holdout_season,
            "holdout_dates": [str(test.game_date.min()), str(test.game_date.max())],
            "last_history_date_at_first_forecast": test.sort_values("game_date").history_max_date.iloc[0],
            "half_life_days": HALF_LIFE_DAYS, "ridge_prior_plays": PRIOR_PLAYS,
            "rate_prior_plays": rare_event_rates.PRIOR_PLAYS,
            "dominance_prior_games": game_dominance.PRIOR_GAMES,
            "dominance_checkpoint_latest_training_game_date": checkpoint_date,
            "explosive_yards": dict(rare_event_rates.EXPLOSIVE_YARDS),
            "field_band_edges": BAND_EDGES, "l2_c": L2_C, "table_mix": TABLE_MIX,
            "table_pseudocount": TABLE_PSEUDOCOUNT, "gain_prior_plays": GAIN_PRIOR_PLAYS,
            "tilt_l2": TILT_L2,
            "game_bootstrap": {"replicates": REPLICATES, "seed": BOOTSTRAP_SEED},
        },
        "cohort": cohort,
        "unavailable_strategies": unavailable,
        "holdout_cold_start_plays": {r: int(test[f"{r}_cold_start"].sum()) for r in RIDGES},
        "holdout_events": test.event.value_counts().to_dict(),
        "fits": fits,
        "effects": effects,
        "decision": decide(effects["pooled"]),
    }


def tables(benchmark: dict) -> str:
    """Markdown tables for results.md, generated from the benchmark JSON."""
    lines = [line for name, reason in benchmark.get("unavailable_strategies", {}).items()
             for line in (f"`{name}` unavailable. {reason}.", "")]
    for group, effect in benchmark["effects"].items():
        lines += [f"### {group} ({effect['plays']:,} plays, {effect['games']} games)", "",
                  "| Strategy | Joint NLL (nats) | Event NLL (nats) | RMSE (yards) |", "| --- | ---: | ---: | ---: |"]
        for name, model in effect["models"].items():
            cells = [f"{model[m]:.4f}" if m in model else "—" for m in ("joint_nll", "event_nll", "rmse_yards")]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "| Comparison | Δ joint NLL, mnats (95% CI) | Δ event NLL, mnats (95% CI) | Δ MSE, yards² (95% CI) |",
                  "| --- | ---: | ---: | ---: |"]
        for name, metrics in effect["comparisons"].items():
            cells = []
            for metric in ("joint_nll", "event_nll", "mse_yards"):
                if metric not in metrics:
                    cells.append("—")
                    continue
                m = metrics[metric]
                scale, digits = (1000, 2) if metric != "mse_yards" else (1, 4)
                low, high = (v * scale for v in m["ci95"])
                cells.append(f"{m['difference'] * scale:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
            lines.append(f"| {name.replace('_minus_', ' − ')} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path,
                        default=Path("reports/team-strength-strategies/benchmark.json"))
    args = parser.parse_args()
    benchmark = run(args.raw_dir)
    write_json(args.output, benchmark)
    print(tables(benchmark))


if __name__ == "__main__":
    main()
