"""Kickoff, try, fourth-down and seed-matched consecutive-possession benchmark for issue 76.

Run from the repository root; see reports/regulation-benchmark/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from possession_paths import features, kickoff_cohort, simulate_path
from possession_timing import comparison_diagnostics
from validate_drives import start_state

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.kernel.sampler import ScrimmageKernel
from football_transition.kicking.kickoff import support
from football_transition.kicking.train_kickoff import CALIBRATION_LAST_WEEK, evaluate, fit, prepare_kickoffs
from football_transition.transition import Models, step
from football_transition.transition.empirical_policy import FOURTH, EmpiricalPolicy, _dist, _field
from football_transition.transition.tries import TryModel, count_tries


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observed_conversion(row):
    """A defensive return touchdown is not an offensive conversion."""
    return ((row.first_down == 1 and row.touchdown != 1) or
            (row.touchdown == 1 and row.td_team == row.posteam))


def simulated_conversion(before, after):
    scrimmage = after.phase == "scrimmage" or (after.phase == "period_end" and
                                                after.resume_phase == "scrimmage")
    return after.offense == before.offense and ((scrimmage and after.down == 1) or after.phase == "try")


def fourth_down(raw, policy, kernels, models, seed, batches):
    """Fourth-down choice and forced-go conversion, stratified by distance and field position.

    Choice: the policy is a lookup table, so its exact stratum probabilities are
    compared with observed counts (no Monte Carlo needed). Conversion: every
    clean observed go attempt is replayed once per (kernel draw, batch) with go
    forced, so within-draw and between-draw variation can be separated.
    """
    rows = raw[(raw.qtr.isin([1, 2, 3, 4])) & (raw.down == 4) & raw.season_type.eq("REG")
               & raw.play_type.isin(["run", "pass", "punt", "field_goal"])
               & raw.yardline_100.between(1, 99) & raw.ydstogo.gt(0)
               & raw.posteam.notna() & raw.defteam.notna() & raw.penalty.eq(0)].copy()
    rows = rows.sort_values(["game_id", "order_sequence"])
    rows["dist"] = _dist(rows.ydstogo.to_numpy(float))
    rows["field"] = _field(rows.yardline_100.to_numpy(float))
    rows["choice"] = np.where(rows.play_type.isin(["run", "pass"]), "go", rows.play_type)
    strata = []
    log_lik = {"policy": 0.0, "pooled_evaluation_rates": 0.0}
    pooled = rows.choice.value_counts(normalize=True)
    for (d, f), g in rows.groupby(["dist", "field"]):
        p = policy.fourth[d, f]
        observed = g.choice.value_counts()
        expected = {c: float(p[i] * len(g)) for i, c in enumerate(FOURTH)}
        strata.append({"distance": DIST_LABELS[d], "field": FIELD_LABELS[f], "n": len(g),
                       "observed": {c: int(observed.get(c, 0)) for c in FOURTH},
                       "policy_expected": expected})
        for i, c in enumerate(FOURTH):
            log_lik["policy"] += observed.get(c, 0) * float(np.log(p[i]))
            log_lik["pooled_evaluation_rates"] += observed.get(c, 0) * float(np.log(pooled.get(c, 1e-9)))
    go = rows[rows.choice.eq("go")]
    conversion = {DIST_LABELS[d]: {"attempts": len(g), "observed": int(sum(observed_conversion(r) for r in g.itertuples()))}
                  for d, g in go.groupby("dist")}
    draws = []
    for draw, kernel in kernels:
        for batch in range(batches):
            rng = np.random.default_rng([seed, 4, draw, batch])
            counts = Counter()
            for row in go.itertuples():
                state = replace(start_state(row), down=4, yards_to_go=float(row.ydstogo))
                distance = int(_dist(state.yards_to_go))
                call = OFFENSE[int(rng.choice(4, p=policy.offense[3, distance]))]
                defense = DEFENSE[int(rng.choice(4, p=policy.defense[3, distance]))]
                result = step(state, call, defense, rng, kernel=kernel, models=models)
                label = DIST_LABELS[row.dist]
                if result.info.get("foul") or result.info.get("foul_unadministered"):
                    counts[(label, "penalty_excluded")] += 1
                else:
                    counts[(label, "eligible")] += 1
                    counts[(label, "converted")] += int(simulated_conversion(state, result.state))
            draws.append({"draw": draw, "batch": batch,
                          "rate": {lab: counts[(lab, "converted")] / max(counts[(lab, "eligible")], 1)
                                   for lab in conversion},
                          "eligible": {lab: counts[(lab, "eligible")] for lab in conversion},
                          "penalty_excluded": {lab: counts[(lab, "penalty_excluded")] for lab in conversion}})
    for lab, entry in conversion.items():
        entry["observed_rate"] = entry["observed"] / entry["attempts"]
        entry["simulated_rate"] = float(np.mean([d["rate"][lab] for d in draws]))
        entry["variance"] = variance_split([(d["draw"], d["rate"][lab]) for d in draws])
    return {"cohort": {"decisions": len(rows), "go_attempts": len(go)},
            "choice_strata": strata, "choice_log_likelihood": log_lik,
            "conversion_by_distance": conversion, "conversion_batches": draws,
            "note": "Regular season, regulation, no-penalty plays. Observed conversion: first down or offensive TD. "
                    "Simulated plays with a foul are excluded from the simulated denominator."}


CONTINUOUS = ("start0_yardline", "elapsed_seed_0", "start1_yardline", "start1_yardline_after_kickoff",
              "start1_yardline_no_kickoff", "elapsed_0_1", "start2_yardline", "start2_yardline_after_kickoff",
              "start2_yardline_no_kickoff", "elapsed_1_2", "points_for", "points_against")
CATEGORICAL = ("status", "result0", "result1", "start1_same_team", "start1_after_kickoff")
DIST_LABELS = ("<=1", "2-3", "4-6", "7-10", "11+")
FIELD_LABELS = ("1-10", "11-20", "21-30", "31-40", "41-50", "51-60", "61-70", "71-99")


def variance_split(values):
    """Within-draw (batch-to-batch) versus between-draw variance of a batch statistic.

    ``values`` is [(draw, value)] with an equal number of batches per draw. The
    variance of draw means includes Monte Carlo noise of about within/batches;
    ``parameter_component`` subtracts it (floored at zero).
    """
    groups: dict = {}
    for draw, value in values:
        groups.setdefault(draw, []).append(value)
    batch = np.array([groups[d] for d in sorted(groups)], dtype=float)
    if batch.ndim != 2 or batch.shape[1] < 2 or batch.shape[0] < 2:
        return None
    within = float(np.mean(np.var(batch, axis=1, ddof=1)))
    between = float(np.var(batch.mean(axis=1), ddof=1))
    return {"draws": batch.shape[0], "batches": batch.shape[1], "within_draw": within,
            "between_draw_means": between, "parameter_component": max(between - within / batch.shape[1], 0.0),
            "draw_means": [float(x) for x in batch.mean(axis=1)]}


def randomized_pit(observed: float, simulated: np.ndarray, u: float) -> float:
    """Rank of the observation among itself and the simulations; uniform if calibrated."""
    return float((np.sum(simulated < observed) + u * (np.sum(simulated == observed) + 1)) / (len(simulated) + 1))


def pit_summary(pits: np.ndarray, inside: list[bool]) -> dict:
    """Seed-level calibration; needs at least five simulations of a seed to score it."""
    if len(pits) == 0:
        return {"pit_seeds": 0}
    return {"pit_seeds": len(pits), "pit_mean": float(pits.mean()),
            "pit_deciles": np.histogram(pits, bins=10, range=(0, 1))[0].tolist(),
            "pit_ks": float(np.max(np.abs(np.sort(pits) - (np.arange(1, len(pits) + 1) - 0.5) / len(pits)))),
            "central_80_coverage": float(np.mean(inside))}


def compare_paths(observed: list[dict], simulated: list[list[dict]], quarters: list[int], rng) -> dict:
    """Seed-matched comparison of observed paths with simulated paths from the same seeds.

    ``simulated`` holds one list per (draw, batch) job, aligned with ``observed``.
    Cohort-level: observed vs pooled simulated distributions. Seed-level: the
    randomized PIT of each observed value within its own seed's simulations
    (uniform if calibrated) and the log score of observed categories.
    """
    n_seeds = len(observed)
    if n_seeds == 0 or not simulated or any(len(job) != n_seeds for job in simulated):
        raise SystemExit("path comparison requires simulated paths aligned with a non-empty observed cohort")
    out = {"seeds": n_seeds, "simulations_per_seed": len(simulated), "continuous": {}, "categorical": {}}
    for key in CONTINUOUS:
        obs = np.array([o[key] for o in observed if o[key] is not None], dtype=float)
        sims = np.array([job[i][key] for job in simulated for i in range(n_seeds) if job[i][key] is not None], dtype=float)
        if len(obs) < 2 or len(sims) < 2:
            out["continuous"][key] = {"observed_n": len(obs), "simulated_n": len(sims)}
            continue
        pits, inside = [], []
        for i, o in enumerate(observed):
            if o[key] is None:
                continue
            per_seed = np.array([job[i][key] for job in simulated if job[i][key] is not None], dtype=float)
            if len(per_seed) < 5:
                continue
            pits.append(randomized_pit(o[key], per_seed, rng.random()))
            lo, hi = np.quantile(per_seed, [0.1, 0.9])
            inside.append(lo <= o[key] <= hi)
        pits = np.array(pits)
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        out["continuous"][key] = {
            "observed_n": len(obs), "observed_mean": float(obs.mean()),
            "observed_mean_se": float(obs.std(ddof=1) / np.sqrt(len(obs))),
            "simulated_mean": float(sims.mean()), "difference": float(sims.mean() - obs.mean()),
            "observed_quantiles": dict(zip(map(str, quantiles), np.quantile(obs, quantiles).tolist())),
            "simulated_quantiles": dict(zip(map(str, quantiles), np.quantile(sims, quantiles).tolist())),
            **pit_summary(pits, inside),
            "by_seed_quarter": {str(q): {
                "observed_mean": float(np.mean([o[key] for o, qq in zip(observed, quarters) if qq == q and o[key] is not None] or [np.nan])),
                "simulated_mean": float(np.mean([job[i][key] for job in simulated for i in range(n_seeds)
                                                  if quarters[i] == q and job[i][key] is not None] or [np.nan]))}
                for q in (1, 2, 3, 4)}}
    for key in CATEGORICAL:
        obs = Counter(str(o[key]) for o in observed)
        sims = Counter(str(job[i][key]) for job in simulated for i in range(n_seeds))
        total = sum(sims.values())
        categories = sorted(set(obs) | set(sims))
        seed_ll, marginal_ll = [], []
        for i, o in enumerate(observed):
            per_seed = Counter(str(job[i][key]) for job in simulated)
            alpha = 0.5
            seed_ll.append(np.log((per_seed[str(o[key])] + alpha) / (len(simulated) + alpha * len(categories))))
            marginal_ll.append(np.log((sims[str(o[key])] + alpha) / (total + alpha * len(categories))))
        out["categorical"][key] = {
            "observed": {c: obs[c] / n_seeds for c in categories},
            "observed_se": {c: float(np.sqrt(obs[c] / n_seeds * (1 - obs[c] / n_seeds) / n_seeds)) for c in categories},
            "simulated": {c: sims[c] / total for c in categories},
            "seed_log_score": float(np.mean(seed_ll)),
            "pooled_simulated_log_score": float(np.mean(marginal_ll))}
    out.update(comparison_diagnostics(observed, simulated, quarters))
    return out


def batch_statistics(job: list[dict]) -> dict:
    def mean(key):
        values = [x[key] for x in job if x[key] is not None]
        return float(np.mean(values)) if values else float("nan")
    return {"start1_yardline": mean("start1_yardline"), "elapsed_0_1": mean("elapsed_0_1"),
            "elapsed_1_2": mean("elapsed_1_2"), "points_for": mean("points_for"),
            "points_against": mean("points_against"),
            "result0_touchdown": float(np.mean([x["result0"] == "touchdown" for x in job])),
            "result0_downs": float(np.mean([x["result0"] == "downs" for x in job]))}


_WORKER: dict = {}


def _simulate_job(job):
    draw, batch = job
    w = _WORKER
    kernel = w["kernel"].draw(draw, np.random.default_rng([w["seed"], 1, draw]))
    rng = np.random.default_rng([w["seed"], 2, draw, batch])
    flags, out = Counter(), []
    for seed in w["seeds"]:
        models = w["models"]
        if w["game_dates"]:
            models = replace(models, game_date=w["game_dates"][seed["game_id"]])
        path, f = simulate_path(seed["state"], seed["observed"].receiver, w["policy"], kernel, models, rng,
                                seed_after_kickoff=seed["after_kickoff"])
        flags.update(f)
        out.append(features(path))
    return draw, batch, out, dict(flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--season", type=int, default=2024, help="evaluation season")
    parser.add_argument("--fit-seasons", type=int, nargs="+", default=[2021, 2022, 2023],
                        help="seasons for the policy and try refits (must precede --season)")
    parser.add_argument("--seed-mode", choices=("kickoff", "first_snap"), default="kickoff",
                        help="simulate the kick (2025 uses weeks 10–18) or start at the receiving team's first snap")
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()
    if min(args.draws, args.batches, args.workers) <= 0 or args.batches < 2 or args.draws < 2:
        parser.error("need at least two draws and two batches, and a positive worker count")
    fit_seasons = tuple(sorted(args.fit_seasons))
    if max(fit_seasons) >= args.season:
        parser.error("fit seasons must precede the evaluation season")
    seasons = (*fit_seasons, args.season)
    evaluation = pd.read_parquet(args.raw_root / f"play_by_play_{args.season}.parquet")
    calibrated_2025 = args.season == 2025 and args.seed_mode == "kickoff"
    kickoff_calibration = Path("src/football_transition/kicking/kickoff_2025_model.json")
    game_dates = {}
    # Previous runs used a post-fit prediction date with explicit 2024 rules.
    models = Models.load(kickoff_rules=None if calibrated_2025 else "dynamic_2024")
    if calibrated_2025:
        evaluation = evaluation[evaluation.season_type.eq("REG") & evaluation.week.gt(CALIBRATION_LAST_WEEK)]
        game_dates = {r.game_id: date.fromisoformat(str(r.game_date)[:10])
                      for r in evaluation[["game_id", "game_date"]].drop_duplicates().itertuples(index=False)}
        calibration = json.loads(kickoff_calibration.read_text())
        if not game_dates or min(game_dates.values()) <= date.fromisoformat(calibration["fit_through"]):
            parser.error("2025 kickoff evaluation must follow the packaged kickoff calibration")

    if args.season > 2025 and args.seed_mode == "kickoff":
        parser.error("this benchmark supports kickoff seeding through the 2025 season")
    if calibrated_2025:
        test, _ = prepare_kickoffs(evaluation)
        kickoff_result = {key: calibration[key] for key in ("fit_weeks", "fit_through", "fit_games")}
        kickoff_result["evaluation"] = evaluate(models.kickoff, test)
    elif args.season <= 2024:
        # Kickoff endpoint model: developmental split already used in the kickoff study.
        frames = [prepare_kickoffs(pd.read_parquet(args.raw_root / f"play_by_play_{s}.parquet"))[0]
                  for s in fit_seasons]
        frames.append(prepare_kickoffs(evaluation)[0])
        kickoff = pd.concat(frames, ignore_index=True)
        train = kickoff[(kickoff.season < args.season) | (kickoff.week <= 9)]
        test = kickoff[(kickoff.season == args.season) & (kickoff.week >= 10)]
        assert set(train.game_id).isdisjoint(test.game_id)
        model, _ = fit(train)
        kickoff_result = {"training_games": int(train.game_id.nunique()), "test_games": int(test.game_id.nunique()),
                          "evaluation": evaluate(model, test),
                          "events": {kind: {"n": len(g), "events": dict(Counter(support(r.rules)[r.label].event
                                     for r in g.itertuples()))} for kind, g in test.groupby("kind")}}
    else:
        # Keep the published first-snap baseline's metadata. This mode uses the pre-2025 kickoff model.
        kickoff_result = {"skipped": "2025 kickoff rules (touchback at the 35) are outside the kickoff model's support"}

    counts = count_tries(args.raw_root, fit_seasons)
    tries = TryModel({k: (v["made"], v["attempts"]) for k, v in counts.items()})
    try_results = {}
    for kind, col, yes in [("extra_point", "extra_point_result", "good"),
                           ("two_point", "two_point_conv_result", "success")]:
        rows = evaluation[evaluation[col].notna()]
        try_results[kind] = {"n": len(rows), "observed_success": float(rows[col].eq(yes).mean()),
                             "predicted_success": tries.mean(kind), "outcomes": rows[col].value_counts().to_dict()}

    policy = EmpiricalPolicy.from_files(args.dataset, args.raw_root, fit_seasons)
    kernel = ScrimmageKernel.load(args.kernel_dir)
    models.tries = tries
    models.try_probabilities = tries.probabilities()
    draw_ids = [int(i) for i in np.random.default_rng(args.seed).choice(kernel.n_draws, size=args.draws, replace=False)]

    # Consecutive possessions: every supported kickoff seeds observed and simulated paths.
    seeds, excluded = kickoff_cohort(evaluation, args.seed_mode)
    if not seeds:
        raise SystemExit("no eligible kickoff seeds; the path comparison cannot run")
    _WORKER.update(kernel=kernel, policy=policy, models=models, seeds=seeds, seed=args.seed, game_dates=game_dates)
    jobs = [(d, b) for d in draw_ids for b in range(args.batches)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        finished = sorted(pool.map(_simulate_job, jobs), key=lambda x: (draw_ids.index(x[0]), x[1]))
    simulated = [job[2] for job in finished]
    flags = sum((Counter(job[3]) for job in finished), Counter())
    observed = [features(seed["observed"]) for seed in seeds]
    quarters = [seed["state"].quarter for seed in seeds]
    comparison = compare_paths(observed, simulated, quarters, np.random.default_rng([args.seed, 3]))
    stats = [(job[0], batch_statistics(job[2])) for job in finished]
    uncertainty = {key: variance_split([(d, st[key]) for d, st in stats]) for key in stats[0][1]}

    fourth = fourth_down(evaluation, policy,
                         [(d, kernel.draw(d, np.random.default_rng([args.seed, 1, d]))) for d in draw_ids],
                         models, args.seed, args.batches)

    output = {"scope": (f"{'holdout' if args.season > 2024 else 'developmental'}: "
                        f"{args.season} regular-season kickoff seeds; see README for component provenance"),
              "seed": args.seed, "season": args.season, "fit_seasons": list(fit_seasons), "kernel_draws": draw_ids,
              "batches": args.batches,
              "seed_mode": args.seed_mode, "kickoff": kickoff_result,
              "tries": try_results,
              "paths": {"cohort": {"seeds": len(seeds), "games": len({s["game_id"] for s in seeds}),
                                   "excluded_kickoffs": excluded,
                                   "observed_status": dict(Counter(o["status"] for o in observed))},
                        "simulation_flags": dict(flags), "comparison": comparison,
                        "batch_statistics": [{"draw": d, "batch": job[1], **st} for (d, st), job in zip(stats, finished)],
                        "uncertainty": uncertainty},
              "fourth_down": fourth,
              "inputs_sha256": {str(p.name): sha(p) for p in [*(args.raw_root / f"play_by_play_{s}.parquet" for s in seasons),
                  args.dataset, args.kernel_dir / "cells.npz", args.kernel_dir / "conjugate.npz",
                  *(Path("src/football_transition") / p for p in ["penalty/penalty_model.json", "kicking/punt_model.json",
                    "kicking/kickoff_model.json", "kicking/model.json", "transition/between_play_clock.json"]) ]}}
    if calibrated_2025:
        output["evaluation_weeks"] = sorted(int(week) for week in evaluation.week.unique())
        output["inputs_sha256"][kickoff_calibration.name] = sha(kickoff_calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, default=float) + "\n")
    print(f"Wrote {args.output}; {len(seeds)} kickoff seeds; {len(jobs)} simulated batches")


if __name__ == "__main__":
    main()
