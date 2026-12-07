"""End-of-half AI-coach tournament in the full simulator (cf. Melville et al.'s AI World Series).

Each scenario is a real end-of-half situation: the first scrimmage snap with
two minutes or less left in Q2 or Q4 of a regular-season game. Every
pairing plays each scenario from both seats. With the same seed for both
seats, coach X's score is half of [U_A(X as A) + 1 - U_A(Y as A)], where
U_A is team A's win probability at the end of the half. A score above ½
means X outperformed Y from identical situations.

uv run python scripts/game/tournament.py --season 2024 --scenarios 150 --reps 4 --workers 6
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.dataset import DEFENSE
from football_transition.core.rules import GameState
from football_transition.game.coaches import EmpiricalCoach, Planner, SolverCoach
from football_transition.game.play import HalfContext, play_half
from football_transition.game.value import DEFAULT_PATH, WinProbability, receives_second_half
from football_transition.kernel.sampler import ScrimmageKernel
from football_transition.transition import Models
from football_transition.transition.clock import EmpiricalClockPolicy
from football_transition.transition.empirical_policy import EmpiricalPolicy

PAIRS = (("possession", "empirical"), ("lindsey", "empirical"), ("possession", "lindsey"))
SNAPS = ("run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play")
MARGIN_LIMIT = {2: 14, 4: 16}
_W: dict = {}


def scenarios(raw_root: Path, season: int) -> pd.DataFrame:
    """First snap at or under 2:00 of each Q2 and Q4, with competitive margins."""
    pbp = pd.read_parquet(raw_root / f"play_by_play_{season}.parquet")
    rows = pbp[pbp.season_type.eq("REG") & pbp.qtr.isin([2, 4]) & pbp.down.isin([1, 2, 3, 4])
               & pbp.posteam.notna() & pbp.play_type.isin(SNAPS) & pbp.quarter_seconds_remaining.between(1, 120)
               & pbp.yardline_100.between(1, 99)]
    rows = rows.sort_values(["game_id", "order_sequence"]).groupby(["game_id", "qtr"]).head(1).copy()
    rows["margin"] = rows.posteam_score - rows.defteam_score
    rows = rows[np.abs(rows.margin) <= rows.qtr.map(MARGIN_LIMIT)]
    rows["receives"] = receives_second_half(rows)
    rows["second_half_receiver"] = np.where(rows.receives == 1, rows.posteam, rows.defteam)
    cols = ["game_id", "qtr", "posteam", "defteam", "yardline_100", "down", "ydstogo", "posteam_score",
            "defteam_score", "quarter_seconds_remaining", "posteam_timeouts_remaining",
            "defteam_timeouts_remaining", "margin", "second_half_receiver"]
    return rows[cols].reset_index(drop=True)


def start_state(row) -> GameState:
    return GameState(row.posteam, row.defteam, float(row.yardline_100), int(row.down),
                     float(min(row.ydstogo, row.yardline_100)), int(row.posteam_score), int(row.defteam_score),
                     int(row.qtr), float(row.quarter_seconds_remaining),
                     offense_timeouts=int(row.posteam_timeouts_remaining),
                     defense_timeouts=int(row.defteam_timeouts_remaining))


def _init(args: dict) -> None:
    kernel = ScrimmageKernel.load(args["kernel_dir"])
    models = Models.load()
    leaf = WinProbability.load(args["leaf"])
    calls = tuple(c for c in DEFENSE if not (args["no_prevent"] and c == "prevent"))
    planner = Planner(kernel.params, models, leaf, horizon=120, cache_dir=args["cache_dir"], leaf_path=args["leaf"],
                      defense_calls=calls, keep=2)
    policy = EmpiricalPolicy.from_files(args["dataset"], args["raw_root"], tuple(range(2021, args["season"])))
    coaches = {"empirical": EmpiricalCoach(policy, EmpiricalClockPolicy(models.clock)),
               "lindsey": SolverCoach(planner, "lindsey"), "possession": SolverCoach(planner, "possession")}
    _W.update(kernel=kernel, models=models, planner=planner, coaches=coaches)


def _solve(key: tuple) -> tuple:
    started = time.time()
    _W["planner"].tables(*key)
    return key, time.time() - started


def planning_keys(kinds: set[str], margin_cap: dict[int, int]) -> list[tuple]:
    """Every (kind, quarter, margin, receives) a solver coach can query; margins beyond the cap are clamped."""
    keys = [(k, 4, m, False) for m in range(-margin_cap[4], margin_cap[4] + 1) for k in sorted(kinds)]
    keys += [(k, 2, m, r) for m in range(-margin_cap[2], margin_cap[2] + 1) for r in (False, True)
             for k in sorted(kinds)]
    return sorted(keys, key=lambda key: (abs(key[2]), key))


def _play(task: dict) -> dict:
    w = _W
    row = pd.Series(task["scenario"])
    state = start_state(row)
    context = HalfContext(int(row.qtr), row.second_half_receiver if row.qtr == 2 else None)
    a, b = row.posteam, row.defteam
    coach_a, coach_b = w["coaches"][task["a"]], w["coaches"][task["b"]]
    planner: Planner = w["planner"]
    receives_a = context.quarter == 2 and context.second_half_receiver == a
    started = time.time()
    result = play_half(state, a, {a: coach_a, b: coach_b}, context, kernel=w["kernel"], models=w["models"],
                       rng=np.random.default_rng(task["seed"]),
                       end_value=lambda m: planner.end_value(context.quarter, m, receives_a))
    actions = {f"{'A' if team == a else 'B'}:{name}": n for (team, name), n in result.actions.items()}
    return {**{k: task[k] for k in ("scenario_id", "pair", "seat", "rep", "seed", "a", "b")},
            "quarter": int(row.qtr), "start_margin": int(row.margin), "utility_a": result.utility,
            "final_margin_a": result.margin, "plays": result.plays, "status": result.status, "actions": actions,
            "seconds": time.time() - started}


def summarize(records: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for (pair, quarter), group in records.groupby(["pair", "quarter"]):
        x, y = pair.split("|")
        ok = group.groupby(["scenario_id", "rep"]).status.transform(lambda s: (s == "complete").all())
        group = group[ok]
        first = group[group.seat == 0].set_index(["scenario_id", "rep"]).utility_a
        second = group[group.seat == 1].set_index(["scenario_id", "rep"]).utility_a
        score = (0.5 * (first + 1 - second.reindex(first.index))).groupby(level=0).mean()
        boot = [score.sample(len(score), replace=True, random_state=int(rng.integers(1 << 31))).mean()
                for _ in range(n_boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append({"pair": pair, "x": x, "y": y, "quarter": int(quarter), "scenarios": int(score.size),
                    "games": len(group), "x_score": float(score.mean()), "ci95": [float(lo), float(hi)],
                    "dropped_games": int((~ok).sum())})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset/scrimmage.parquet"))
    parser.add_argument("--kernel-dir", type=Path, default=Path("data/kernel"))
    parser.add_argument("--leaf", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/game/tables"))
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--scenarios", type=int, default=150, help="per quarter")
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--pairs", default=",".join(f"{x}|{y}" for x, y in PAIRS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-prevent", action="store_true", help="solver coaches never call or plan for Prevent")
    parser.add_argument("--output", type=Path, default=Path("reports/end-of-half-game/tournament"))
    args = parser.parse_args()

    pool = scenarios(args.raw_root, args.season)
    rng = np.random.default_rng(args.seed)
    chosen = pd.concat([g.sample(min(args.scenarios, len(g)), random_state=int(rng.integers(1 << 31)))
                        for _, g in pool.groupby("qtr")]).reset_index(drop=True)
    chosen["scenario_id"] = np.arange(len(chosen))
    tasks = []
    for pair in args.pairs.split(","):
        x, y = pair.split("|")
        for row in chosen.itertuples(index=False):
            for rep in range(args.reps):
                seed = int(rng.integers(1 << 62))
                for seat, (a, b) in enumerate(((x, y), (y, x))):
                    tasks.append({"scenario": row._asdict(), "scenario_id": row.scenario_id, "pair": pair,
                                  "seat": seat, "rep": rep, "seed": seed, "a": a, "b": b})
    # Group work by planning key so each worker's table cache is reused.
    tasks.sort(key=lambda t: (t["scenario"]["qtr"], t["scenario"]["margin"], t["pair"], t["scenario_id"]))
    init = {k: getattr(args, k) for k in ("kernel_dir", "leaf", "cache_dir", "dataset", "raw_root", "season",
                                          "no_prevent")}
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    records = []
    kinds = {name for pair in args.pairs.split(",") for name in pair.split("|")} - {"empirical"}
    with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(init,)) as workers:
        # Solve every planning key once, spread across workers, before any game needs it.
        keys = planning_keys(kinds, Planner.MARGIN_CAP)
        for i, (key, seconds) in enumerate(workers.imap_unordered(_solve, keys), 1):
            print(f"solved {i}/{len(keys)} {key} in {seconds:.0f}s", flush=True)
        for i, record in enumerate(workers.imap(_play, tasks, chunksize=8), 1):
            records.append(record)
            if i % 200 == 0:
                print(f"{i}/{len(tasks)} games, {time.time() - started:.0f}s", flush=True)
    frame = pd.DataFrame(records)
    frame.to_json(args.output / "games.jsonl", orient="records", lines=True)
    chosen.to_csv(args.output / "scenarios.csv", index=False)
    summary = {"season": args.season, "scenarios_per_quarter": args.scenarios, "reps": args.reps,
               "solver_defense_calls": "no Prevent" if args.no_prevent else "all four",
               "seed": args.seed, "scenario_pool": {int(q): int(n) for q, n in pool.qtr.value_counts().items()},
               "status": frame.status.value_counts().to_dict(), "results": summarize(frame)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for r in summary["results"]:
        print(f"Q{r['quarter']} {r['x']:>10} vs {r['y']:<10} score {r['x_score']:.3f} "
              f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] n={r['scenarios']}")


if __name__ == "__main__":
    main()
