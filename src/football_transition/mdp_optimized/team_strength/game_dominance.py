"""Pregame team strength from game dominance.

Ported from https://forgejo.tail15dad5.ts.net/Arctic/dominance at revision
0c6e4cb95d807e58ffbada9215786adae4efc69f.

Game dominance measures how securely a game's winner controlled it. A mirror-
symmetric network gives the home win probability before every regulation
scrimmage play. Dominance is 0.5 plus the area of the lead the eventual winner
never gave back, reported from the home side: near 1 is a wire-to-wire home win,
near 0 the same for the away team, and a regulation tie is exactly 0.5.

Only the pieces needed for a feature are ported: the network (run in NumPy, no
torch), the nflverse game-state builder and the dominance integral.
dominance's season-long PyMC strengths are deliberately not used. They are a
full-season smoother, so a week's strength already reflects later games.

The rating is instead rolled forward like the other strategies. Before each
calendar date, ``logit(dominance) ~ home_advantage + strength_home -
strength_away`` is refit by weighted ridge on games from strictly earlier
dates, with the shared 180-day half-life.

``nfl_winprob.json`` holds weights trained with dominance's own trainer on
the 2016-2020 seasons, including the February 7, 2021 Super Bowl.
dominance's published checkpoint is trained through the 2025 season.
A game's own dominance never enters its own pregame rating.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from football_transition.mdp_optimized.team_strength.opponent_adjusted_rolling import HALF_LIFE_DAYS

WEIGHTS_PATH = Path(__file__).with_name("nfl_winprob.json")
WINPROB_FEATURES = (
    "firstPossession", "possession", "deficit", "halfMinutesRemaining", "minutesRemaining",
    "yardsToGoal", "down", "distance", "homeTimeouts", "awayTimeouts",
)
SCRIMMAGE_PLAY_TYPES = ("pass", "run", "punt", "field_goal", "no_play", "qb_kneel", "qb_spike")
PRIOR_GAMES = 4.0
LOGIT_CLIP = 1e-4
RAW_COLUMNS = (
    "game_id", "play_id", "game_date", "home_team", "away_team", "location", "home_score", "away_score",
    "qtr", "play_type", "posteam", "posteam_score", "defteam_score", "game_seconds_remaining",
    "half_seconds_remaining", "yardline_100", "down", "ydstogo",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
)


@cache
def _checkpoint() -> dict:
    return json.loads(WEIGHTS_PATH.read_text())


def latest_training_game_date() -> str:
    """ISO calendar date of the last game used to train the win-probability network."""
    return _checkpoint()["latest_training_game_date"]


@cache
def _network() -> dict[str, np.ndarray]:
    state = _checkpoint()["state_dict"]
    return {name: np.asarray(value, dtype=np.float32) for name, value in state.items()}


def home_win_probability(states: pd.DataFrame) -> np.ndarray:
    """Home win probability per game state; matches dominance's torch inference within 1e-5."""
    net = _network()
    x = states[list(WINPROB_FEATURES)].to_numpy(dtype=np.float32) / net["feature_weights"]

    def logits(inputs: np.ndarray) -> np.ndarray:
        hidden = np.maximum(inputs @ net["lin.weight"].T + net["lin.bias"], 0)
        hidden = np.maximum(hidden @ net["hidden_layers.0.weight"].T + net["hidden_layers.0.bias"], 0)
        return hidden @ net["out.weight"].T + net["out.bias"]

    home, mirrored = logits(x), logits(x @ net["A"] + net["b"])
    margin = 0.5 * (home[:, 1] + mirrored[:, 0]) - 0.5 * (home[:, 0] + mirrored[:, 1])
    return expit(margin.astype(np.float64)).round(5)


def _spread_tied_timestamps(minutes: np.ndarray, games: np.ndarray) -> np.ndarray:
    """Spread tied times toward the next timestamp, using zero at each game's end."""
    minutes = minutes.astype(float).copy()
    start = 0
    for i in range(1, len(minutes) + 1):
        game_ended = i == len(minutes) or games[i] != games[start]
        if game_ended or minutes[i] != minutes[start]:
            if i - start > 1:
                end_time = 0 if game_ended else minutes[i]
                minutes[start:i] = np.linspace(minutes[start], end_time, i + 1 - start)[:-1]
            start = i
    return minutes


def regulation_results(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per game: date, teams, home-field flag and the regulation result (1, 0 or 0.5)."""
    games = raw.groupby("game_id", sort=True).agg(
        game_date=("game_date", "first"), home_team=("home_team", "first"), away_team=("away_team", "first"),
        location=("location", "first"), home_score=("home_score", "first"),
        away_score=("away_score", "first"), last_quarter=("qtr", "max"),
    ).reset_index()
    if games[["game_date", "home_team", "away_team", "home_score", "away_score"]].isna().any().any():
        raise ValueError("Every game needs a date, both teams and a final score")
    margin = games.home_score - games.away_score
    # Overtime only follows a regulation tie.
    games["regulation_home_win"] = np.where(
        games.last_quarter.gt(4), 0.5, np.select([margin > 0, margin < 0], [1.0, 0.0], 0.5))
    games["home_advantage"] = games.location.ne("Neutral").astype(int)
    return games[["game_id", "game_date", "home_team", "away_team", "home_advantage", "regulation_home_win"]]


def win_probability_states(raw: pd.DataFrame) -> pd.DataFrame:
    """dominance's nflverse ``build_plays``: regulation scrimmage states in game-clock order."""
    pbp = raw.sort_values(["game_id", "play_id"], kind="stable")
    first = pbp.dropna(subset=["posteam"]).groupby("game_id").first()
    first_possession = (first.posteam == first.away_team).astype(int)
    pbp = pbp.loc[pbp.play_type.isin(SCRIMMAGE_PLAY_TYPES) & pbp.qtr.le(4) & pbp.posteam.notna()]
    home_ball = pbp.posteam == pbp.home_team
    states = pd.DataFrame({
        "game_id": pbp.game_id,
        "firstPossession": pbp.game_id.map(first_possession),
        "possession": home_ball.astype(int),
        "deficit": np.where(home_ball, pbp.posteam_score - pbp.defteam_score,
                            pbp.defteam_score - pbp.posteam_score),
        "minutesRemaining": pbp.game_seconds_remaining / 60,
        "halfMinutesRemaining": pbp.half_seconds_remaining / 60,
        "yardsToGoal": pbp.yardline_100,
        "down": pbp.down,
        "distance": pbp.ydstogo,
        "homeTimeouts": np.where(home_ball, pbp.posteam_timeouts_remaining, pbp.defteam_timeouts_remaining),
        "awayTimeouts": np.where(home_ball, pbp.defteam_timeouts_remaining, pbp.posteam_timeouts_remaining),
    }).dropna()
    states = states.sort_values(["game_id", "minutesRemaining"], ascending=[True, False], kind="stable")
    states = states.reset_index(drop=True)
    states["minutesRemaining"] = _spread_tied_timestamps(states.minutesRemaining.to_numpy(),
                                                         states.game_id.to_numpy())
    states[list(WINPROB_FEATURES)] = states[list(WINPROB_FEATURES)].astype(float)
    return states


def dominance(minutes_remaining: np.ndarray, home_win_prob: np.ndarray, regulation_home_win: float) -> float:
    """Home-perspective dominance of one game from its chronological win-probability path."""
    t = np.concatenate([[0.0], 1 - np.asarray(minutes_remaining, float) / 60, [1.0]])
    p = np.concatenate([[0.5], np.asarray(home_win_prob, float), [regulation_home_win]])
    if np.diff(t).min() < 0:
        raise ValueError("Plays must be in chronological order")
    if regulation_home_win == 0.5:
        return 0.5
    home_won = regulation_home_win != 0
    winner = p if home_won else 1 - p
    secured = np.minimum.accumulate(np.clip(winner - 0.5, 0, None)[::-1])[::-1]
    curve = 0.5 + secured
    value = float(np.sum((curve[:-1] + curve[1:]) * np.diff(t)) / 2)
    return value if home_won else 1 - value


def game_dominance(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per game in nflverse play-by-play with its home-perspective dominance."""
    games = regulation_results(raw)
    states = win_probability_states(raw)
    result = games.set_index("game_id").regulation_home_win
    # Keep the inference batch size independent of how many other games were loaded.
    values = {
        game_id: dominance(game.minutesRemaining.to_numpy(), home_win_probability(game), result[game_id])
        for game_id, game in states.groupby("game_id", sort=False)
    }
    games["dominance"] = games.game_id.map(values)  # NaN for a game without usable states.
    return games


def _fit_ratings(past: pd.DataFrame, weight: np.ndarray) -> tuple[float, dict[str, float]]:
    """Weighted ridge on logit dominance; home advantage is unpenalized."""
    teams = pd.Index(sorted(set(past.home_team) | set(past.away_team)))
    home, away = teams.get_indexer(past.home_team), teams.get_indexer(past.away_team)
    rows = np.arange(len(past))
    design = np.zeros((len(past), len(teams) + 1))
    design[:, 0] = past.home_advantage
    design[rows, home + 1] = 1.0
    design[rows, away + 1] = -1.0
    target = logit(past.dominance.clip(LOGIT_CLIP, 1 - LOGIT_CLIP)).to_numpy()
    penalty = np.full(len(teams) + 1, PRIOR_GAMES)
    penalty[0] = 1e-9
    normal = design.T @ (weight[:, None] * design) + np.diag(penalty)
    solution = np.linalg.solve(normal, design.T @ (weight * target))
    return float(solution[0]), dict(zip(teams, solution[1:].tolist(), strict=True))


def pregame_team_dominance(games: pd.DataFrame, half_life_days: float = HALF_LIFE_DAYS) -> pd.DataFrame:
    """One row per game and team with pregame dominance ratings for the team and its opponent.

    ``games`` is ``game_dominance`` output, possibly spanning several seasons.
    Ratings for a date use only games with known dominance on strictly earlier
    dates, so same-day games never inform each other. Every game gets rows.
    Positive means stronger, in logit-dominance units; a team without history
    gets 0. ``dominance_home_advantage`` is the fitted home edge, already
    applied only when the team is at home.
    """
    dates = pd.to_datetime(games.game_date).dt.normalize()
    if dates.isna().any() or games.game_id.duplicated().any():
        raise ValueError("Pregame dominance requires one dated row per game")
    rows = []
    for day, today in games.groupby(dates, sort=True):
        eligible = (dates.lt(day) & games.dominance.notna()).to_numpy()
        past = games.loc[eligible]
        home_edge, ratings = 0.0, {}
        if len(past):
            weight = np.exp2(-(day - dates.loc[eligible]).dt.days.to_numpy() / half_life_days)
            home_edge, ratings = _fit_ratings(past, weight)
        for game in today.itertuples():
            for team, opponent, at_home in ((game.home_team, game.away_team, game.home_advantage),
                                            (game.away_team, game.home_team, 0)):
                rows.append({"game_id": game.game_id, "team": team,
                             "dominance_for": ratings.get(team, 0.0),
                             "dominance_against": ratings.get(opponent, 0.0),
                             "dominance_home_advantage": home_edge * at_home})
    return pd.DataFrame(rows)
