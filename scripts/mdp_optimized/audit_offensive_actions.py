"""Reproduce the offensive-action label audit from the pinned 2022 inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.offensive_actions import bdb_tracking_receiver_depth as tracked
from football_transition.mdp_optimized.offensive_actions.bdb_route_rules import label_offensive_action
from football_transition.mdp_optimized.offensive_actions.bdb_run_concept import label_run_concept

KEYS = ["gameId", "playId"]
PROTOCOL = Path(__file__).resolve().parents[2] / "reports" / "offensive-actions"
DEVELOPMENT = (1, 2, 3, 4, 5, 6)
HOLDOUT = (7, 8, 9)
SNAP_OFFSETS = (0, 6, 12, 18, 24)
RELEASE = {"pass_forward", "pass_shovel"}
SACK = {"qb_sack", "qb_strip_sack"}
STOP = RELEASE | SACK | {"handoff", "fumble", "qb_slide", "lateral"}
PBP_EXCLUSIONS = [
    "play_deleted", "aborted_play", "penalty", "qb_kneel", "qb_spike", "two_point_attempt",
    "extra_point_attempt", "field_goal_attempt", "kickoff_attempt", "punt_attempt",
]
PLAY_CHART = KEYS + [
    "possessionTeam", "playNullifiedByPenalty", "qbKneel", "qbSpike", "rushLocationType", "isDropback",
    "pff_runPassOption", "passResult", "pff_runConceptPrimary",
]
THRESHOLD_GRID = np.round(np.arange(0, 30.05, 0.1), 1)
PLAYER_CHART = KEYS + ["nflId", "teamAbbr", "penaltyNames", "wasRunningRoute", "routeRan"]
PBP = [
    "old_game_id", "play_id", "game_id", "season", "season_type", "week", "play_type", "yardline_100",
    "qb_dropback", "qb_scramble", "sack", "interception", "fumble_lost", "run_location", "run_gap",
    "pass_length", "air_yards",
    "passer_player_id", "rusher_player_id", "receiver_player_id", *PBP_EXCLUSIONS,
]


def checked_inputs(root: Path, pbp: Path, *, player_crosswalk: Path | None = None) -> dict[str, Path]:
    manifest = json.loads((PROTOCOL / "inputs.json").read_text())
    paths = {name: root / name for name in manifest}
    paths["play_by_play_2022.parquet"] = pbp
    for name, path in paths.items():
        if name == "nflverse_players.parquet" and player_crosswalk is not None:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[name]["sha256"]:
                raise ValueError(f"Input differs from the archived snapshot: {path}")
    if player_crosswalk is not None:
        paths["nflverse_players.parquet"] = player_crosswalk
    return paths


def load_plays(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    games = pd.read_csv(paths["games.csv"], usecols=["gameId", "season", "week"])
    if not games.season.eq(2022).all() or set(games.week) != set(DEVELOPMENT + HOLDOUT):
        raise ValueError("Expected 2022 weeks 1–9 in the BDB game table")
    plays = pd.read_csv(paths["plays.csv"], usecols=PLAY_CHART).merge(
        games, on="gameId", how="left", validate="m:1",
    )
    pbp = pd.read_parquet(paths["play_by_play_2022.parquet"], columns=PBP)
    pbp = pbp.loc[pbp.season.eq(2022) & pbp.season_type.eq("REG")].copy()
    plays["old_game_id"] = plays.gameId.astype(str)
    plays = plays.merge(
        pbp, left_on=["old_game_id", "playId"], right_on=["old_game_id", "play_id"],
        how="left", validate="1:1", suffixes=("", "_pbp"),
    )
    if plays.game_id.isna().any() or not plays.week.eq(plays.week_pbp).all():
        raise ValueError("Unmatched BDB play or week mismatch")

    ftn = pd.read_parquet(
        paths["ftn_charting_2022.parquet"],
        columns=["nflverse_game_id", "nflverse_play_id", "is_screen_pass", "is_rpo"],
    ).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    plays = plays.merge(ftn, on=["game_id", "play_id"], how="left", validate="1:1", indicator="ftn_join")
    player_play = pd.read_csv(paths["player_play.csv"], usecols=PLAYER_CHART)
    if player_play.duplicated(KEYS + ["nflId"]).any():
        raise ValueError("Duplicate BDB player/play key")
    assessed = player_play.merge(plays[KEYS + ["possessionTeam"]], on=KEYS, how="left", validate="m:1")
    if assessed.possessionTeam.isna().any():
        raise ValueError("BDB player/play row without a play")
    flagged = player_play.loc[player_play.penaltyNames.notna(), KEYS].drop_duplicates().assign(player_penalty=True)
    plays = plays.merge(flagged, on=KEYS, how="left", validate="1:1")
    clean = (
        plays.play_type.isin(["run", "pass"])
        & ~plays[PBP_EXCLUSIONS].eq(1).any(axis=1)
        & plays.playNullifiedByPenalty.eq("N")
        & ~plays[["qbKneel", "qbSpike", "player_penalty"]].eq(True).any(axis=1)
    )
    joined_counts = {
        "bdb_games": int(plays.gameId.nunique()),
        "bdb_plays_joined_to_pbp": len(plays),
        "eligible": int(clean.sum()),
    }
    plays = plays.loc[clean].copy()

    players = pd.read_csv(paths["players.csv"], usecols=["nflId", "position"])
    ids = pd.read_parquet(paths["nflverse_players.parquet"], columns=["nfl_id", "gsis_id"]).dropna()
    if ids.nfl_id.duplicated().any() or ids.gsis_id.duplicated().any():
        raise ValueError("Nonunique nflverse player crosswalk")
    ids = ids.astype({"nfl_id": "int64"}).rename(columns={"nfl_id": "nflId"})
    players = players.merge(ids, on="nflId", how="left", validate="1:1")
    offense = assessed.loc[assessed.teamAbbr.eq(assessed.possessionTeam)].merge(
        players, on="nflId", how="left", validate="m:1",
    )
    elig_offense = offense.merge(plays[KEYS], on=KEYS, validate="m:1")
    for role in ("passer", "rusher", "receiver"):
        name = f"{role}_player_id"
        matched = elig_offense.dropna(subset=["gsis_id"])[KEYS + ["gsis_id"]].rename(columns={"gsis_id": name})
        plays = plays.merge(matched.assign(known=True), on=KEYS + [name], how="left", validate="1:1")
        plays[f"{role}_matched"] = plays.pop("known").eq(True)

    routes = elig_offense.loc[
        elig_offense.wasRunningRoute.eq(1) & elig_offense.routeRan.notna(),
    ].groupby(KEYS).routeRan.agg(tuple).rename("routes")
    plays = plays.join(routes, on=KEYS)
    plays["routes"] = [route_set if isinstance(route_set, tuple) else () for route_set in plays.routes]
    runners = elig_offense.loc[elig_offense.wasRunningRoute.eq(1), KEYS + ["nflId"]]
    return plays, players, runners, joined_counts


def apply_labels(plays: pd.DataFrame) -> pd.DataFrame:
    plays = plays.copy()
    plays["family"] = np.where(plays.isDropback.eq(True), "dropback", "run")
    plays["conditional"] = plays.pff_runPassOption.eq(1) | plays.is_rpo.eq(True)
    plays["charted_screen"] = plays.is_screen_pass.eq(True)
    plays["route_screen"] = plays.routes.map(lambda routes: "SCREEN" in routes)
    evidence = plays[["family", "rushLocationType", "routes", "charted_screen", "conditional"]]
    labels = [
        label_offensive_action(
            family, run_location=location, routes=routes, screen_charted=screen, run_pass_option=rpo,
        )
        for family, location, routes, screen, rpo in evidence.itertuples(index=False, name=None)
    ]
    plays["baseline"] = [label.baseline for label in labels]
    plays["concept"] = [label.concept for label in labels]
    plays["evidence"] = [label.evidence for label in labels]
    plays["run_direction"] = [label.run_direction for label in labels]
    plays["run_design"] = plays.pff_runConceptPrimary.map(label_run_concept)
    return plays


def outcome_strata(plays: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select(
        [plays.qb_scramble.eq(1), plays.sack.eq(1), plays.passResult.isin(["C", "I", "IN"]), plays.family.eq("run")],
        ["scramble", "sack", "throw", "run"], default="other_dropback",
    ), index=plays.index)


def count_values(values: pd.Series) -> dict[str, int]:
    return {str(key): int(n) for key, n in values.fillna("unknown").value_counts().items()}


def game_intervals(rows: pd.DataFrame, metrics: dict[str, tuple[str, str]]) -> dict:
    columns = sorted({field for ratio in metrics.values() for field in ratio})
    totals = rows.groupby("gameId")[columns].sum()
    if len(totals) < 2:
        return {name: None for name in metrics}
    rng = np.random.default_rng(20221201)
    draws = rng.integers(0, len(totals), size=(10_000, len(totals)))
    samples = totals.to_numpy()[draws].sum(axis=1)
    out = {}
    for name, (numerator, denominator) in metrics.items():
        top, bottom = samples[:, columns.index(numerator)], samples[:, columns.index(denominator)]
        ratios = top[bottom > 0] / bottom[bottom > 0]
        out[name] = np.quantile(ratios, [0.025, 0.975]).tolist() if len(ratios) else None
    return out


def coverage_summary(plays: pd.DataFrame) -> dict:
    result = {
        "games": int(plays.gameId.nunique()),
        "plays": len(plays),
        "ftn_matched": int(plays.ftn_join.eq("both").sum()),
        "turnovers": int((plays.interception.eq(1) | plays.fumble_lost.eq(1)).sum()),
        "baseline": count_values(plays.baseline),
        "concept": count_values(plays.concept),
        "evidence": count_values(plays.evidence),
        "player_join": {
            role: {"pbp_id": int(plays[f"{role}_player_id"].notna().sum()),
                   "on_bdb_offense": int(plays[f"{role}_matched"].sum())}
            for role in ("passer", "rusher", "receiver")
        },
        "family_disagreements": int(plays.isDropback.ne(
            plays.qb_dropback.eq(1) | plays.qb_scramble.eq(1) | plays.play_type.eq("pass"),
        ).sum()),
    }
    result["observed_outcomes"] = {
        outcome: {
            "plays": len(group), "charted_route_sets": int(group.routes.map(bool).sum()),
            "charted_screens": int(group.charted_screen.sum()), "route_screens": int(group.route_screen.sum()),
            "concept": count_values(group.concept), "evidence": count_values(group.evidence),
        }
        for outcome, group in plays.groupby("outcome")
    }
    return result


def run_comparison(plays: pd.DataFrame) -> dict:
    plays = plays.loc[plays.family.eq("run") & ~plays.conditional].copy()
    plays["gap_baseline"] = np.select(
        [plays.run_location.eq("middle") | plays.run_gap.eq("guard"), plays.run_gap.isin(["tackle", "end"])],
        ["interior", "outside"], default="unknown",
    )
    matched = plays.loc[plays.gap_baseline.ne("unknown") & plays.run_direction.notna()].assign(
        correct=lambda rows: rows.gap_baseline.eq(rows.run_direction), one=1,
    )
    return {
        "matched_plays": len(matched), "games": int(matched.gameId.nunique()),
        "bdb_location": count_values(plays.run_direction), "pbp_gap_rule": count_values(plays.gap_baseline),
        "agreement": int(matched.correct.sum()),
        "agreement_95ci": game_intervals(matched, {"agreement": ("correct", "one")})["agreement"],
        "pairs": {
            name: count_values(rows.gap_baseline) for name, rows in matched.groupby("run_direction")
        },
    }


def screen_comparison(plays: pd.DataFrame) -> dict:
    matched = plays.loc[plays.outcome.eq("throw") & plays.is_screen_pass.notna()].copy()
    matched["true_positive"] = matched.charted_screen & matched.route_screen
    a = int(matched.true_positive.sum())
    b, c = int(matched.route_screen.sum()), int(matched.charted_screen.sum())
    return {
        "matched_throws": len(matched), "games": int(matched.gameId.nunique()),
        "tp": a, "fp": b - a, "fn": c - a, "tn": len(matched) - b - c + a,
        "precision": a / b if b else None, "recall": a / c if c else None,
        "game_95ci": game_intervals(matched, {"precision": ("true_positive", "route_screen"),
                                             "recall": ("true_positive", "charted_screen")}),
    }


def tracking_windows(path: Path, plays: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    cols = KEYS + ["nflId", "frameId", "frameType", "club", "playDirection", "x", "y", "event"]
    tracking = pd.read_parquet(
        path, columns=cols, filters=[("frameType", "in", ["SNAP", "AFTER_SNAP"])],
    )
    tracking = tracking.merge(plays[KEYS + ["possessionTeam", "outcome"]], on=KEYS, validate="m:1")
    anchors = tracking.loc[tracking.club.eq("football")].copy()
    snaps = anchors.loc[anchors.frameType.eq("SNAP"), KEYS + ["frameId", "x", "y", "playDirection"]].rename(
        columns={"frameId": "snap", "x": "line", "y": "ball_y", "playDirection": "direction"},
    )
    first_stop = anchors.loc[anchors.event.isin(STOP)].sort_values("frameId").drop_duplicates(KEYS)
    # A release window requires a release marker, and a sack window requires a sack marker.
    # The first stop still censors earlier fumbles, handoffs, slides and other releases.
    terminal = anchors.loc[
        (anchors.outcome.eq("throw") & anchors.event.isin(RELEASE))
        | (anchors.outcome.eq("sack") & anchors.event.isin(SACK)),
        KEYS,
    ].drop_duplicates()
    snaps = snaps.merge(first_stop[KEYS + ["frameId"]], on=KEYS, validate="1:1").merge(
        terminal, on=KEYS, validate="1:1",
    )
    snaps = snaps.loc[snaps.frameId.gt(snaps.snap + SNAP_OFFSETS[-1]) & snaps.direction.isin(["left", "right"])]
    skill = players.loc[players.position.isin(["WR", "TE", "RB", "FB"]), ["nflId", "position"]]
    movement = tracking.loc[tracking.club.eq(tracking.possessionTeam), KEYS + ["nflId", "frameId", "x", "y"]]
    movement = movement.merge(snaps.drop(columns="frameId"), on=KEYS, validate="m:1").merge(
        skill, on="nflId", validate="m:1",
    )
    movement["offset"] = movement.frameId - movement.snap
    movement = movement.loc[movement.offset.isin(SNAP_OFFSETS)].copy()
    sign = np.where(movement.direction.eq("right"), 1, -1)
    movement["depth"] = sign * (movement.x - movement.line)
    movement["lateral"] = sign * (movement.y - movement.ball_y)
    cols = KEYS + ["nflId", "position", "offset", "depth", "lateral"]
    return movement[cols].sort_values(KEYS + ["nflId", "offset"])


def movement_reference(movement: pd.DataFrame) -> pd.DataFrame:
    index = KEYS + ["nflId"]
    start = movement.loc[movement.offset.eq(0), index + ["depth", "lateral"]]
    end = movement.loc[movement.offset.eq(SNAP_OFFSETS[-1]), index + ["depth", "lateral"]]
    endpoints = end.merge(start, on=index, suffixes=("", "_start"), validate="1:1")
    active = endpoints.loc[
        endpoints.depth.sub(endpoints.depth_start).ge(3)
        | endpoints.lateral.sub(endpoints.lateral_start).abs().ge(4),
    ].assign(downfield=lambda rows: rows.depth.ge(12))
    stats = active.groupby(KEYS).agg(active=("nflId", "size"), deep=("downfield", "sum"), max_depth=("depth", "max"))
    stats["reference"] = np.select(
        [stats.active.ge(2) & stats.deep.ge(2), stats.active.ge(2) & stats.max_depth.lt(10)],
        ["long_pass", "short_pass"], default="unknown",
    )
    return stats.reset_index()[KEYS + ["reference"]]


def depth_comparison(plays: pd.DataFrame) -> dict:
    labeled = plays.loc[plays.reference.isin(["short_pass", "long_pass"])].copy()
    labeled["baseline_correct"] = labeled.baseline.eq(labeled.reference).astype(int)
    labeled["concept_correct"] = labeled.concept.eq(labeled.reference).astype(int)
    labeled["delta"] = labeled.concept_correct - labeled.baseline_correct
    labeled["one"] = 1
    matched = labeled.loc[labeled.baseline.notna() & labeled.concept.notna()]
    return {
        "reference_plays": len(labeled), "reference_games": int(labeled.gameId.nunique()),
        "reference_counts": count_values(labeled.reference),
        "assigned": {"baseline": int(labeled.baseline.notna().sum()), "concept": int(labeled.concept.notna().sum())},
        "correct_counting_unknown_as_miss": {
            "baseline": int(labeled.baseline_correct.sum()), "concept": int(labeled.concept_correct.sum()),
        },
        "delta_counting_unknown_as_miss_95ci": game_intervals(labeled, {"delta": ("delta", "one")})["delta"],
        "matched_plays": len(matched), "matched_games": int(matched.gameId.nunique()),
        "matched_reference_counts": count_values(matched.reference),
        "matched_correct": {"baseline": int(matched.baseline_correct.sum()), "concept": int(matched.concept_correct.sum())},
        "matched_delta_95ci": game_intervals(matched, {"delta": ("delta", "one")})["delta"],
        "matched_by_reference": {
            ref: {
                "plays": len(rows), "baseline_correct": int(rows.baseline_correct.sum()),
                "concept_correct": int(rows.concept_correct.sum()),
            } for ref, rows in matched.groupby("reference")
        },
    }


def tracked_depths(path: Path, plays: pd.DataFrame, runners: pd.DataFrame, cap_frames: int) -> pd.DataFrame:
    dropbacks = plays.loc[plays.outcome.isin(["throw", "sack", "scramble"]), KEYS + ["outcome"]]
    tracking = pd.read_parquet(
        path, columns=KEYS + ["nflId", "frameId", "frameType", "club", "playDirection", "x", "event"],
        filters=[("frameType", "in", ["SNAP", "AFTER_SNAP"])],
    ).merge(dropbacks[KEYS], on=KEYS)
    points = tracked.depth_time_points(tracking.loc[tracking.club.eq("football")], dropbacks, cap_frames)
    return tracked.route_runner_depths(tracking.merge(runners, on=KEYS + ["nflId"]), points)


def attach_depths(plays: pd.DataFrame, depths: pd.DataFrame, threshold: float) -> pd.DataFrame:
    plays = plays.merge(depths.drop(columns="outcome"), on=KEYS, how="left", validate="1:1")
    plays["mean_depth"] = plays.mean_depth.astype(float)
    evidence = plays[["family", "rushLocationType", "charted_screen", "conditional", "mean_depth"]]
    labels = [
        tracked.label_offensive_action(
            family, run_location=location, screen_charted=screen, run_pass_option=rpo, mean_depth=depth,
            threshold=threshold,
        )
        for family, location, screen, rpo, depth in evidence.itertuples(index=False, name=None)
    ]
    plays["tracked"] = [label.action for label in labels]
    plays["tracked_evidence"] = [label.evidence for label in labels]
    return plays


def depth_scoring_throws(plays: pd.DataFrame) -> pd.DataFrame:
    """Non-RPO, non-FTN-screen throws with an nflverse pass length."""
    throws = plays.loc[
        plays.outcome.eq("throw") & ~plays.conditional & ~plays.charted_screen & plays.pass_length.notna(),
    ].copy()
    throws["deep"] = throws.pass_length.eq("deep")
    return throws


def balanced_accuracy(deep: pd.Series, called_long: pd.Series) -> float:
    return float((called_long[deep].mean() + (~called_long[~deep]).mean()) / 2)


def rank_auc(score: pd.Series, deep: pd.Series) -> float:
    ranks = score.rank()
    positives, negatives = int(deep.sum()), int((~deep).sum())
    return float((ranks[deep].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def fit_development(throws: pd.DataFrame) -> dict:
    measured = throws.loc[throws.mean_depth.notna()]
    scores = [balanced_accuracy(measured.deep, measured.mean_depth.ge(cut)) for cut in THRESHOLD_GRID]
    best = int(np.argmax(scores))
    crossing = measured.loc[measured.source.eq("ball_crossing")]
    called_long = measured.mean_depth.ge(THRESHOLD_GRID[best])
    return {
        "throws": len(throws), "measured_throws": len(measured), "deep": int(measured.deep.sum()),
        "threshold_yards": float(THRESHOLD_GRID[best]), "balanced_accuracy": scores[best],
        "mean_depth_auc": rank_auc(measured.mean_depth, measured.deep),
        "accuracy": float(called_long.eq(measured.deep).mean()),
        "always_short_accuracy": float((~measured.deep).mean()),
        "time_point_sources": count_values(measured.source),
        "crossing_throws": len(crossing),
        "median_crossing_frames": float(crossing.frame.sub(crossing.snap).median()),
        "deep_mean_depth_quartiles": measured.loc[measured.deep, "mean_depth"].quantile([0.25, 0.5, 0.75]).tolist(),
        "short_mean_depth_quartiles": measured.loc[~measured.deep, "mean_depth"].quantile([0.25, 0.5, 0.75]).tolist(),
    }


def rule_scores(rows: pd.DataFrame, label: str) -> dict:
    called = rows[label]
    assigned = called.notna()
    return {
        "assigned": int(assigned.sum()), "correct": int(rows[f"{label}_correct"].sum()),
        "deep_called_long": int(called[rows.deep].eq("long_pass").sum()),
        "short_called_short": int(called[~rows.deep].eq("short_pass").sum()),
        "balanced_accuracy_on_assigned": balanced_accuracy(rows.deep[assigned], called[assigned].eq("long_pass"))
        if assigned.any() else None,
    }


def tracked_depth_comparison(throws: pd.DataFrame) -> dict:
    rows = throws.assign(always_short="short_pass", one=1, deep_air=throws.air_yards.ge(15))
    truth = np.where(rows.deep, "long_pass", "short_pass")
    rules = ["tracked", "concept", "baseline", "always_short"]
    for rule in rules:
        rows[f"{rule}_correct"] = rows[rule].eq(truth).astype(int)
    for rule in rules[1:]:
        rows[f"tracked_minus_{rule}"] = rows.tracked_correct - rows[f"{rule}_correct"]
    matched = rows.loc[rows.tracked.notna() & rows.concept.notna()]
    measured = rows.loc[rows.tracked.notna()]
    deltas = {f"tracked_minus_{rule}": (f"tracked_minus_{rule}", "one") for rule in rules[1:]}
    return {
        "throws": len(rows), "games": int(rows.gameId.nunique()), "deep": int(rows.deep.sum()),
        "time_point_sources": count_values(rows.source),
        "mean_depth_auc": rank_auc(measured.mean_depth, measured.deep),
        "all_throws": {rule: rule_scores(rows, rule) for rule in rules},
        "all_throws_delta_95ci": game_intervals(rows, deltas),
        "matched_with_concept": {
            "plays": len(matched), "deep": int(matched.deep.sum()),
            **{rule: rule_scores(matched, rule) for rule in rules},
            "delta_95ci": game_intervals(matched, deltas),
        },
        "air_yards_15_agreement": {
            "plays": int(measured.air_yards.notna().sum()),
            "correct": int(measured.tracked.eq(np.where(measured.deep_air, "long_pass", "short_pass"))[
                measured.air_yards.notna()].sum()),
        },
    }


def no_throw_labels(plays: pd.DataFrame) -> dict:
    out = {}
    for outcome, rows in plays.loc[plays.outcome.isin(["sack", "scramble"])].groupby("outcome"):
        timed = rows.loc[rows.source.notna()]
        out[outcome] = {
            "plays": len(rows), "time_point": len(timed), "time_point_sources": count_values(timed.source),
            "with_route_runners": int(timed.runners.gt(0).sum()),
            "tracked": count_values(rows.tracked), "tracked_evidence": count_values(rows.tracked_evidence),
            "tracked_by_source": {
                source: count_values(group.tracked) for source, group in timed.groupby("source")
            },
            "seconds_to_time_point_quartiles": (timed.frame - timed.snap).div(10).quantile([0.25, 0.5, 0.75]).tolist()
            if len(timed) else None,
        }
    return out


def reference_agreement(windows: pd.DataFrame) -> dict:
    labeled = windows.loc[windows.reference.isin(["short_pass", "long_pass"])]
    return {
        outcome: {
            "reference_plays": len(rows), "tracked_assigned": int(rows.tracked.notna().sum()),
            "tracked_agreements": int(rows.tracked.eq(rows.reference).sum()),
            "by_reference": {ref: count_values(group.tracked) for ref, group in rows.groupby("reference")},
        }
        for outcome, rows in [*labeled.groupby("outcome"), ("pooled", labeled)]
    }


def blind_sample(windows: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1922)
    throws = windows.loc[windows.outcome.eq("throw")]
    groups = [windows.loc[windows.outcome.eq("sack")], throws.loc[throws.concept.isna()],
              throws.loc[throws.concept.notna()]]
    sample = pd.concat([
        group.sort_values(KEYS).sample(n=min(8, len(group)), random_state=rng) for group in groups
    ]).sample(frac=1, random_state=rng)
    return sample.assign(case=[f"B{i:02}" for i in range(1, len(sample) + 1)])


def blind_check(
    sample: pd.DataFrame, movement: pd.DataFrame, packet: Path | None, votes_path: Path | None,
) -> dict | None:
    if packet is not None:
        masked = sample[KEYS + ["case"]].merge(movement, on=KEYS, validate="1:m")
        masked["track"] = masked.groupby("case").nflId.rank(method="dense").astype(int)
        masked[["case", "track", "position", "offset", "depth", "lateral"]].to_csv(
            packet, index=False, float_format="%.3f",
        )
    if votes_path is None:
        return None
    votes = pd.read_csv(votes_path, dtype=str)
    if set(votes.case) != set(sample.case) or not votes.vote.isin(["long_pass", "short_pass", "unknown"]).all():
        raise ValueError("Blind votes must cover the generated cases exactly using the declared labels")
    joined = sample.merge(votes, on="case", validate="1:1")
    supported = joined.loc[joined.vote.ne("unknown") & joined.baseline.notna() & joined.concept.notna()]
    return {
        "reviewed": len(joined), "outcomes": count_values(joined.outcome),
        "votes": count_values(joined.vote), "matched_plays": len(supported),
        "baseline_agreements": int(supported.baseline.eq(supported.vote).sum()),
        "concept_agreements": int(supported.concept.eq(supported.vote).sum()),
        "sack_votes": count_values(joined.loc[joined.outcome.eq("sack"), "vote"]),
    }


def development_depths(paths: dict[str, Path], plays: pd.DataFrame, runners: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fix the no-throw cap and the long threshold on weeks 1–6, then label those weeks with them."""
    depths = pd.concat([
        tracked_depths(paths[f"tracking_week_{week}.parquet"], plays.loc[plays.week.eq(week)], runners,
                       tracked.NO_THROW_CAP_FRAMES)
        for week in DEVELOPMENT
    ], ignore_index=True)
    fit = fit_development(depth_scoring_throws(attach_depths(plays, depths, tracked.LONG_DEPTH_YARDS)))
    cap = int(fit["median_crossing_frames"])
    if cap != tracked.NO_THROW_CAP_FRAMES or fit["threshold_yards"] != tracked.LONG_DEPTH_YARDS:
        raise ValueError(f"Development fit differs from the frozen labeler constants: {cap}, {fit['threshold_yards']}")
    return attach_depths(plays, depths, tracked.LONG_DEPTH_YARDS), fit


def audit(paths: dict[str, Path], packet: Path | None, votes: Path | None) -> tuple[pd.DataFrame, dict]:
    plays, players, runners, joined = load_plays(paths)
    plays = apply_labels(plays)
    plays["outcome"] = outcome_strata(plays)
    development, fit = development_depths(paths, plays.loc[plays.week.isin(DEVELOPMENT)], runners)
    holdout_depths = pd.concat([
        tracked_depths(paths[f"tracking_week_{week}.parquet"], plays.loc[plays.week.eq(week)], runners,
                       tracked.NO_THROW_CAP_FRAMES)
        for week in HOLDOUT
    ], ignore_index=True)
    holdout = attach_depths(plays.loc[plays.week.isin(HOLDOUT)], holdout_depths, tracked.LONG_DEPTH_YARDS)
    depth_eligible = holdout.loc[
        holdout.yardline_100.ge(20) & ~holdout.conditional & ~holdout.route_screen & ~holdout.charted_screen
        & ((holdout.outcome.eq("throw") & holdout.is_screen_pass.eq(False)) | holdout.outcome.eq("sack")),
    ]
    movement = pd.concat([
        tracking_windows(
            paths[f"tracking_week_{week}.parquet"], depth_eligible.loc[depth_eligible.week.eq(week)], players,
        ) for week in HOLDOUT
    ], ignore_index=True)
    reference = movement_reference(movement)
    windows = depth_eligible.merge(movement[KEYS].drop_duplicates(), on=KEYS, validate="1:1").merge(
        reference, on=KEYS, how="left", validate="1:1",
    )
    summary = {
        "joined": joined, "development": coverage_summary(development), "holdout": coverage_summary(holdout),
        "holdout_runs": run_comparison(holdout), "holdout_screens": screen_comparison(holdout),
        "depth_eligible_by_outcome": count_values(depth_eligible.outcome),
        "tracking_windows_by_outcome": count_values(windows.outcome),
        "holdout_depth": {name: depth_comparison(group) for name, group in windows.groupby("outcome")},
        "blinded_diagnostic": blind_check(blind_sample(windows), movement, packet, votes),
        "tracked_depth": {
            "development_fit": fit,
            "development_labels": count_values(development.tracked),
            "holdout_labels": count_values(holdout.tracked),
            "holdout_evidence": count_values(holdout.tracked_evidence),
            "holdout_throws": tracked_depth_comparison(depth_scoring_throws(holdout)),
            "holdout_no_throw": no_throw_labels(holdout),
            "holdout_movement_reference": reference_agreement(windows),
        },
    }
    summary["holdout_depth"]["pooled"] = depth_comparison(windows)
    labeled = pd.concat([development, holdout]).merge(reference, on=KEYS, how="left", validate="1:1")
    return labeled, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--pbp", type=Path, required=True, help="Pinned nflverse play_by_play_2022.parquet")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON output")
    parser.add_argument("--labels", type=Path, help="Optional local per-play parquet output")
    parser.add_argument("--blind-packet", type=Path, help="Optional local masked tracking CSV")
    parser.add_argument("--blind-votes", type=Path, help="Optional case,vote CSV after the blind review")
    args = parser.parse_args()
    plays, summary = audit(checked_inputs(args.raw_root, args.pbp), args.blind_packet, args.blind_votes)
    if args.labels is not None:
        fields = KEYS + [
            "game_id", "week", "family", "outcome", "baseline", "concept", "evidence", "reference", "source",
            "runners", "mean_depth", "tracked", "tracked_evidence", "run_direction", "run_design",
        ]
        plays[fields].to_parquet(args.labels, index=False)
    args.output.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
