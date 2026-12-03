"""Fit and audit latent short/deep calls and export posteriors and blinded film plays."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from audit_pass_depth import (
    JOIN,
    KEYS,
    PBP_EXCLUSIONS,
    THRESHOLDS,
    decimal,
    game_ci,
    interval,
    loss,
    pct,
    table,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from football_transition.core.presnap import offense_counts
from football_transition.mdp_optimized.offensive_actions.bdb_tracking_skill_player_depth import (
    SKILL_POSITIONS,
)
from football_transition.mdp_optimized.offensive_actions.latent_pass_depth import (
    Evidence,
    fit_latent_pass_depth,
)
from football_transition.mdp_optimized.offensive_actions.pass_depth import (
    anchor_throws,
    landmark_depths,
    tracking_endpoints,
)

YEARS = range(2021, 2026)
PRE_SNAP = ["down", "ydstogo", "yardline_100", "shotgun"]
PERSONNEL = ["off_rb", "off_te", "off_wr", "off_ol"]
PBP = [
    *JOIN, "old_game_id", "game_date", "season", "week", "season_type", "play_type", "qb_dropback",
    "sack", "qb_scramble", "air_yards", "posteam", "defteam", "posteam_score", "defteam_score", "desc",
    "qtr", "time", *PRE_SNAP, *PBP_EXCLUSIONS,
]
CHART = ["read_thrown", "is_screen_pass", "is_rpo", "is_throw_away"]
READS = ["first", "designed", "later", "checkdown", "drill", "throwaway", "unresolved"]
READ_CODES = {"1": "first", "DES": "designed", "2": "later", "CHK": "checkdown", "SD": "drill"}
OUTCOMES = ["throw", "sack", "scramble", "other"]
TIME_EDGES = [1.5, 2.5, 3.5, 5.0]
DEPTH_EDGES = [2.0, 5.0, 8.0, 12.0]
OFFSETS = (15, 25)


def load_dropbacks(pbp_root: Path, ftn_root: Path) -> pd.DataFrame:
    seasons = []
    for year in YEARS:
        pbp = pd.read_parquet(pbp_root / f"play_by_play_{year}.parquet", columns=PBP)
        pbp = pbp.loc[
            pbp.season.eq(year) & pbp.play_type.isin(["run", "pass"])
            & (pbp.qb_dropback.eq(1) | pbp.play_type.eq("pass") | pbp[["sack", "qb_scramble"]].eq(1).any(axis=1))
            & ~pbp[PBP_EXCLUSIONS].eq(1).any(axis=1),
        ].copy()
        pbp["outcome"] = np.select(
            [pbp.qb_scramble.eq(1), pbp.sack.eq(1), pbp.play_type.eq("pass")],
            ["scramble", "sack", "throw"], default="other",
        )
        part = pd.read_parquet(
            pbp_root / f"pbp_participation_{year}.parquet",
            columns=["nflverse_game_id", "play_id", "offense_formation", "offense_personnel", "time_to_throw"],
        ).rename(columns={"nflverse_game_id": "game_id"})
        pbp = pbp.merge(part, on=JOIN, how="left", validate="1:1")
        ftn = pd.DataFrame(columns=[*JOIN, *CHART, "ftn_matched"])
        if 2022 <= year <= 2024:
            ftn = pd.read_parquet(
                ftn_root / f"ftn_charting_{year}.parquet",
                columns=["nflverse_game_id", "nflverse_play_id", *CHART],
            ).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
            ftn["ftn_matched"] = True
        seasons.append(pbp.merge(ftn, on=JOIN, how="left", validate="1:1"))
    return pd.concat(seasons, ignore_index=True)


def bdb_evidence(rows: pd.DataFrame, bdb_root: Path, players_path: Path) -> pd.DataFrame:
    games = pd.read_csv(bdb_root / "games.csv", usecols=["gameId", "season", "week"])
    if not games.season.eq(2022).all() or set(games.week) != set(range(1, 10)):
        raise ValueError("Expected BDB 2022 weeks 1–9")
    plays = pd.read_csv(
        bdb_root / "plays.csv", usecols=KEYS + ["possessionTeam", "pff_runPassOption", "playNullifiedByPenalty"],
    ).merge(games[["gameId", "week"]], on="gameId", validate="m:1")
    plays["old_game_id"] = plays.gameId.astype(str)
    plays["play_id"] = plays.playId
    plays = rows.loc[rows.season.eq(2022), JOIN + ["old_game_id", "week", "outcome"]].merge(
        plays, on=["old_game_id", "play_id", "week"], validate="1:1",
    )
    positions = pd.read_csv(players_path, usecols=["nflId", "position"])
    all_evidence = []
    for week, group in plays.groupby("week"):
        eligible = group.loc[group.playNullifiedByPenalty.eq("N") & group.outcome.ne("other")]
        tracking = pd.read_parquet(
            bdb_root / f"tracking_week_{week}.parquet",
            columns=KEYS + ["nflId", "frameId", "frameType", "club", "playDirection", "x", "event"],
            filters=[("frameType", "in", ["SNAP", "AFTER_SNAP"])],
        ).merge(eligible[KEYS + ["possessionTeam"]], on=KEYS, validate="m:1")
        endpoints = tracking_endpoints(tracking, eligible)
        snap_offense = tracking.loc[
            tracking.frameType.eq("SNAP") & tracking.club.eq(tracking.possessionTeam), KEYS + ["nflId"],
        ].merge(positions, on="nflId", how="left", validate="m:1")
        roster = snap_offense.groupby(KEYS).agg(count=("nflId", "size"), known=("position", "count"))
        complete = roster.loc[roster["count"].eq(11) & roster.known.eq(11)].reset_index()[KEYS]
        players = snap_offense.loc[snap_offense.position.isin(SKILL_POSITIONS), KEYS + ["nflId"]]
        runners = players.merge(complete, on=KEYS, validate="m:1")
        landmarks = landmark_depths(tracking, eligible, runners, offsets=OFFSETS, endpoints=endpoints)
        latest = landmarks.sort_values("offset").drop_duplicates(KEYS, keep="last")
        # If a fumble stopped the snapshot window early, elapsed time to the
        # outcome itself is ambiguous and supplies no timing observation.
        timing = endpoints.loc[endpoints.end.eq(endpoints.expected), KEYS + ["snap", "end"]]
        timing = timing.assign(tracked_seconds=(timing.end - timing.snap) / 10)
        all_evidence.append(
            group.merge(timing[KEYS + ["tracked_seconds"]], on=KEYS, how="left", validate="1:1")
            .merge(latest[KEYS + ["offset", "second_deepest"]], on=KEYS, how="left", validate="1:1")
        )
    return pd.concat(all_evidence, ignore_index=True)[
        JOIN + ["tracked_seconds", "offset", "second_deepest", "pff_runPassOption"]
    ]


def prior_features(rows: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """A same-day firewall also keeps doubleheaders and concurrent games out of the prior."""
    observed = rows.outcome.eq("throw") & np.isfinite(rows.air_yards)
    daily = (
        rows.assign(n=observed, deep=observed & rows.air_yards.ge(threshold))
        .groupby(["posteam", "game_date"], dropna=False)[["n", "deep"]].sum().sort_index()
    )
    earlier = daily.groupby(level="posteam").cumsum() - daily
    tendency = ((earlier.deep + 30 * 0.15) / (earlier.n + 30)).rename("earlier_deep")
    features = rows.join(tendency, on=["posteam", "game_date"])[PRE_SNAP + ["offense_formation", "earlier_deep"]]
    counts = rows.offense_personnel.map(offense_counts)
    for name in PERSONNEL:
        features[name] = counts.map(lambda value, column=name: value[column] if value else np.nan)
    features["offense_formation"] = features.offense_formation.fillna("unknown")
    return features


def design_matrix(features: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(StandardScaler(), SimpleImputer(strategy="constant", fill_value=0)),
         PRE_SNAP + PERSONNEL + ["earlier_deep"]),
        ("formation", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["offense_formation"]),
    ])
    transformer.fit(features.loc[train])
    return np.column_stack((np.ones(len(features)), transformer.transform(features)))


def encode_evidence(rows: pd.DataFrame) -> tuple[Evidence, ...]:
    outcome = pd.Categorical(rows.outcome, categories=OUTCOMES).codes
    raw_read = rows.read_thrown.astype("string").str.strip().map(READ_CODES).fillna("unresolved")
    read = raw_read.mask(rows.is_throw_away.eq(True), "throwaway").where(
        rows.outcome.eq("throw") & rows.ftn_matched.eq(True),
    )
    seconds = rows.tracked_seconds.where(
        rows.tracked_seconds.gt(0), rows.time_to_throw.where(rows.outcome.eq("throw")),
    )
    elapsed = np.where(seconds.gt(0) & np.isfinite(seconds), np.searchsorted(TIME_EDGES, seconds), -1)
    depth = np.where(
        rows.second_deepest.notna() & (elapsed >= 0),
        np.searchsorted(DEPTH_EDGES, rows.second_deepest), -1,
    )
    n_time = len(TIME_EDGES) + 1
    # Separate depth tables by outcome, elapsed bin and landmark.
    trajectory_context = (outcome * n_time + np.maximum(0, elapsed)) * 2 + rows.offset.eq(25).to_numpy(int)
    return (
        Evidence("outcome", outcome, np.zeros(len(rows), dtype=int), (1, len(OUTCOMES))),
        Evidence("read", pd.Categorical(read, categories=READS).codes, np.zeros(len(rows), dtype=int), (1, len(READS))),
        Evidence("timing", elapsed, outcome, (len(OUTCOMES), n_time)),
        Evidence("trajectory", depth, trajectory_context, (len(OUTCOMES) * n_time * 2, len(DEPTH_EDGES) + 1)),
    )


def subset(evidence: tuple[Evidence, ...], select: np.ndarray) -> tuple[Evidence, ...]:
    return tuple(Evidence(e.name, e.code[select], e.context[select], e.shape) for e in evidence)


def fit_and_predict(features, evidence, anchors, train, *, hide=False):
    x = design_matrix(features, train)
    fit = fit_latent_pass_depth(x[train], subset(evidence, train), anchors[train])
    observed = np.full(len(features), np.nan) if hide else anchors
    return fit, fit.predict(x, evidence, observed), x


def calibration(rows, evidence, anchors, features, train, holdout, name, threshold):
    fit, p, x = fit_and_predict(features, evidence, anchors, train, hide=True)
    trajectory = evidence[-1]
    control_evidence = (*evidence[:-1], replace(trajectory, code=np.full(len(rows), -1)))
    portable = fit.predict(x, control_evidence, np.full(len(rows), np.nan))
    first_read = rows.read_thrown.astype("string").str.strip().eq("1").fillna(False)
    test = holdout & np.isfinite(anchors) & first_read.to_numpy(bool)
    actual = anchors[test]
    game = rows.loc[test, "game_id"].reset_index(drop=True)
    nll = loss(actual, p[test])
    base = loss(actual, np.nanmean(anchors[train]))
    no_track = loss(actual, portable[test])
    summary = pd.DataFrame({"loss": nll, "gain": base - nll, "trajectory_gain": no_track - nll, "n": 1})
    ci = game_ci(summary, game)
    table(
        ["Cut", "Holdout", "Anchors", "Games", "Mean p", "Deep proxy", "Log loss [95% CI]",
         "Gain over training prevalence [95% CI]", "Gain over masking trajectory [95% CI]", "EM iterations"],
        [[threshold, name, len(actual), game.nunique(), pct(p[test].mean()), pct(actual.mean()),
          *(f"{decimal(summary[column].mean())} {interval(ci[:, i], decimal)}"
            for i, column in enumerate(["loss", "gain", "trajectory_gain"])),
          f"{fit.iterations}{'' if fit.converged else ' (limit)'}"]],
    )
    reliability = pd.DataFrame({
        "bin": pd.cut(p[test], np.linspace(0, 1, 11), include_lowest=True),
        "p": p[test], "deep": actual, "game": game, "n": 1,
    })
    bins = []
    for bin_, group in reliability.groupby("bin", observed=True):
        in_bin = reliability.bin.eq(bin_)
        counts = reliability[["deep", "n"]].where(in_bin, 0)
        limits = game_ci(counts, game)[:, 0]
        bins.append([
            f"{max(0, bin_.left):.1f}–{bin_.right:.1f}", len(group), pct(group.p.mean()),
            f"{pct(group.deep.mean())} {interval(limits, pct)}",
        ])
    table(["Probability bin", "N", "Mean p", "Observed deep [95% CI]"], bins)


def weighted_rates(outcome, deep):
    event = np.column_stack([outcome == "sack", outcome == "scramble"])
    weights = np.column_stack([1 - deep, deep])
    return (weights.T @ event) / weights.sum(axis=0)[:, None]


def outcome_audit(rows, p, threshold):
    comparisons = []
    for season, group in rows.groupby("season"):
        reference = p[group.index]
        outcome = group.outcome.to_numpy()
        stress = np.isin(outcome, ["sack", "scramble"])
        for multiplier in (0.5, 1.0, 2.0):
            adjusted = np.where(stress, multiplier * reference / (1 + (multiplier - 1) * reference), reference)
            rates = weighted_rates(outcome, adjusted)
            comparisons.append([
                threshold, season, multiplier, *(pct(x) for x in rates.T.ravel()),
            ])
    table(["Cut", "Season", "Nonthrow odds", "Short sack", "Deep sack", "Short scramble", "Deep scramble"],
          comparisons)


def write_film(rows: pd.DataFrame, probability: np.ndarray, output: Path, ids_path: Path) -> None:
    eligible = rows.loc[rows.outcome.isin(["sack", "scramble"])].assign(
        p_deep=probability[rows.outcome.isin(["sack", "scramble"]).to_numpy()],
    )
    # Rank within season and outcome so the sample covers both events even
    # when the absolute probabilities differ sharply between them.
    rank = eligible.groupby(["season", "outcome"]).p_deep.rank(method="first", pct=True)
    eligible["stratum"] = pd.cut(rank, [0, 1/3, 2/3, 1], labels=["low", "middle", "high"])
    sample = (
        eligible.groupby(["season", "outcome", "stratum"], observed=True).sample(n=1, random_state=5515)
        .sort_values(JOIN)
    )
    sample[JOIN + ["season", "outcome", "stratum", "p_deep"]].to_csv(output / "key.csv", index=False)
    blind = sample.assign(
        score=sample.posteam_score.astype(int).astype(str) + "–" + sample.defteam_score.astype(int).astype(str),
        down_distance=sample.down.astype(int).astype(str) + " & " + sample.ydstogo.astype(int).astype(str),
    ).rename(columns={
        "qtr": "quarter", "time": "clock", "posteam": "offense", "defteam": "defense", "desc": "description",
    })
    blind[JOIN + [
        "quarter", "clock", "offense", "defense", "score", "down_distance", "description",
    ]].to_csv(output / "blinded.csv", index=False)
    sample[JOIN].to_csv(ids_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbp-root", type=Path, required=True)
    parser.add_argument("--ftn-root", type=Path, required=True)
    parser.add_argument("--bdb-root", type=Path, required=True)
    parser.add_argument("--players", type=Path, help="BDB players.csv if stored separately from the tracking files")
    parser.add_argument("--output", type=Path, default=Path("data/pass-depth-film"))
    parser.add_argument("--film-ids", type=Path, default=Path("reports/pass-depth/latent-film-ids.csv"))
    args = parser.parse_args()

    all_rows = load_dropbacks(args.pbp_root, args.ftn_root)
    tracking = bdb_evidence(all_rows, args.bdb_root, args.players or args.bdb_root / "players.csv")
    all_rows = all_rows.merge(tracking, on=JOIN, how="left", validate="1:1")
    rpo = all_rows.is_rpo.eq(True) | all_rows.pff_runPassOption.eq(1)
    all_rows["eligibility"] = np.select([rpo, all_rows.is_screen_pass.eq(True)], ["known_rpo", "known_screen"],
                                       default="short_deep_candidate")
    rows = all_rows.loc[all_rows.eligibility.eq("short_deep_candidate")].reset_index(drop=True)
    evidence = encode_evidence(rows)
    export = all_rows[JOIN + ["season", "season_type", "week", "outcome", "eligibility"]].copy()
    export["screen_rpo_charted"] = (
        (all_rows.is_screen_pass.notna() & all_rows.is_rpo.notna()) | rpo | all_rows.is_screen_pass.eq(True)
    )

    print("## Coverage\n")
    is_anchor = anchor_throws(rows, "code_1")
    counts = rows[["season", "outcome"]].assign(
        read=evidence[1].code >= 0, timing=evidence[2].code >= 0,
        tracked_timing=rows.tracked_seconds.gt(0), early=(evidence[3].code >= 0) & rows.offset.eq(15),
        late=(evidence[3].code >= 0) & rows.offset.eq(25), anchor=is_anchor,
    )
    table(["Season", "Clean", "Known screen", "Known RPO", "Candidate", "Unknown screen/RPO",
           "Anchors", "Read", "Timing"], [
        [year, len(group), group.eligibility.eq("known_screen").sum(), group.eligibility.eq("known_rpo").sum(),
         counts.season.eq(year).sum(), (~group.screen_rpo_charted).sum(), counts.loc[counts.season.eq(year), "anchor"].sum(),
         counts.loc[counts.season.eq(year), "read"].sum(), counts.loc[counts.season.eq(year), "timing"].sum()]
        for year, group in export.groupby("season")
    ])
    bdb = counts.loc[rows.season.eq(2022) & rows.week.le(9)]
    table(["2022 weeks 1–9", "Candidate", "Tracked timing", "Latest 1.5 s", "Latest 2.5 s"], [
        [outcome, len(group), *group[["tracked_timing", "early", "late"]].sum()]
        for outcome, group in bdb.groupby("outcome")
    ])
    for e in evidence:
        export = export.merge(rows[JOIN].assign(**{f"used_{e.name}": (e.code >= 0) & ~is_anchor}), on=JOIN,
                              how="left", validate="1:1")
        export[f"used_{e.name}"] = export[f"used_{e.name}"].eq(True)
    export["used_prior"] = export.eligibility.eq("short_deep_candidate") & export.used_outcome
    export = export.merge(rows[JOIN + ["offset"]].rename(columns={"offset": "trajectory_frame_offset"}), on=JOIN,
                          how="left", validate="1:1")
    timing_source = np.select(
        [rows.tracked_seconds.gt(0) & (evidence[2].code >= 0), evidence[2].code >= 0],
        ["bdb_event", "participation_throw"], default="missing",
    )
    export = export.merge(rows[JOIN].assign(timing_source=timing_source), on=JOIN, how="left", validate="1:1")
    proxy = rows.read_thrown.astype("string").str.strip().where(is_anchor, "none")
    export = export.merge(rows[JOIN].assign(anchor_read=proxy), on=JOIN, how="left", validate="1:1")
    args.output.mkdir(parents=True, exist_ok=True)
    for threshold in THRESHOLDS:
        anchors = np.where(is_anchor, rows.air_yards.ge(threshold).astype(float), np.nan)
        features = prior_features(rows, threshold)
        print(f"## {threshold}-yard cut\n\n### Chronological first-read calibration\n")
        in_2022 = rows.season.eq(2022)
        calibration(
            rows, evidence, anchors, features,
            (rows.season.lt(2022) | (in_2022 & rows.week.le(6))).to_numpy(),
            (in_2022 & rows.week.between(7, 9)).to_numpy(), "2022 weeks 7–9", threshold,
        )
        calibration(
            rows, evidence, anchors, features, rows.season.lt(2024).to_numpy(),
            rows.season.eq(2024).to_numpy(), "2024 season", threshold,
        )
        full = np.ones(len(rows), dtype=bool)
        fit, p, x = fit_and_predict(features, evidence, anchors, full)
        print("### Full-cohort fits and prior-odds sensitivity\n")
        fits = []
        for multiplier in (0.5, 1.0, 2.0):
            # Perturb the prior for every play, preserving the fit and known
            # anchors. This is distinct from the nonthrow-only stress test.
            adjusted = fit.predict(x, evidence, anchors, odds_multiplier=multiplier)
            fits.append([multiplier, pct(adjusted.mean()), *(pct(x) for x in weighted_rates(
                rows.outcome.to_numpy(), adjusted,
            ).T.ravel())])
        print(f"EM iterations: {fit.iterations}. Converged: {fit.converged}.\n")
        table(["Prior odds", "Deep mass", "Short sack", "Deep sack", "Short scramble", "Deep scramble"], fits)
        print("### Nonthrow-only allocation stress by season\n")
        outcome_audit(rows, p, threshold)
        column = "p_deep" if threshold == 15 else "p_deep_20"
        export = export.merge(rows[JOIN].assign(**{column: p}), on=JOIN, how="left", validate="1:1")
        if threshold == 15:
            write_film(rows, p, args.output, args.film_ids)
    export.to_parquet(args.output / "posteriors.parquet", index=False)


if __name__ == "__main__":
    main()
