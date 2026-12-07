"""Compare simulated drive outcomes with 2024 NFL drives that start after a kickoff.

Empirical cohort: 2024 PBP (REG + POST) drives with ``drive_start_transition ==
"KICKOFF"`` (touchbacks included) that start in Q1 or Q3 and have a first-down
scrimmage snap. Kick-return touchdowns therefore fall outside the cohort. Each
empirical drive's first-snap state (field position, quarter clock, score) seeds
``--reps`` simulated drives using the stub kernel fitted on 2021–2023 only.
The kicking models' history runs through February 2025, so they are in-sample.

    uv run python scripts/transition/validate_drives.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.rules import GameState
from football_transition.kernel.sampler import ScrimmageKernel
from football_transition.transition import (
    DRIVE_RESULTS,
    EmpiricalScrimmageKernel,
    Models,
    baseline_policy,
    simulate_drive,
)
from football_transition.transition.empirical_policy import EmpiricalPolicy

NFLVERSE_RESULT = {"Touchdown": "touchdown", "Field goal": "field_goal", "Punt": "punt",
                   "Turnover": "turnover", "Opp touchdown": "turnover", "Turnover on downs": "downs"}
SNAPS = {"run", "pass", "no_play", "punt", "field_goal", "qb_kneel", "qb_spike"}


def empirical_drives(raw_root: Path, season: int) -> pd.DataFrame:
    pbp = pd.read_parquet(raw_root / f"play_by_play_{season}.parquet")
    # nflverse splits a possession when the kicking team recovers a muff or
    # return fumble. Join those segments to match simulate_drive's boundary.
    # Tries have no down and must not end a drive (as in possession_paths).
    snaps = pbp[pbp.posteam.notna() & pbp.play_type.isin(SNAPS) & pbp.down.isin([1, 2, 3, 4])]
    snaps = snaps.sort_values(["game_id", "order_sequence"])
    groups = snaps.groupby(["game_id", "fixed_drive"], sort=False)
    starts, ends = groups.head(1), groups.tail(1)
    segments = starts.set_index(["game_id", "fixed_drive"])[["posteam", "drive_start_transition",
                                                            "fixed_drive_result", "drive_play_count"]].copy()
    end_types = ends.set_index(["game_id", "fixed_drive"]).play_type
    for game_id, drive in reversed(segments.index.tolist()):
        previous = (game_id, drive - 1)
        if (previous in segments.index and end_types.get(previous) == "punt"
                and segments.at[(game_id, drive), "drive_start_transition"] in {"MUFFED_PUNT", "FUMBLE"}
                and segments.at[previous, "posteam"] == segments.at[(game_id, drive), "posteam"]):
            segments.at[previous, "fixed_drive_result"] = segments.at[(game_id, drive), "fixed_drive_result"]
            segments.at[previous, "drive_play_count"] += segments.at[(game_id, drive), "drive_play_count"]
            end_types[previous] = end_types[(game_id, drive)]
    pbp = pbp[(pbp.drive_start_transition == "KICKOFF") & pbp.drive_quarter_start.isin([1, 3])
              & pbp.posteam.notna() & pbp.play_type.isin(SNAPS) & (pbp.down == 1)]
    first = pbp.sort_values(["game_id", "order_sequence"]).groupby(["game_id", "fixed_drive"]).head(1)
    first = first[first.qtr.isin([1, 3]) & first.yardline_100.between(1, 99)]
    first = first.drop(columns=["fixed_drive_result", "drive_play_count"]).join(
        segments[["fixed_drive_result", "drive_play_count"]], on=["game_id", "fixed_drive"])
    # simulate_drive labels any drive ending in a punt "punt", even one that scores.
    ended_in_punt = end_types.reindex(pd.MultiIndex.from_frame(first[["game_id", "fixed_drive"]])).eq("punt")
    result = first.fixed_drive_result.map(NFLVERSE_RESULT).fillna("other")
    return first.assign(result=result.where(~ended_in_punt.to_numpy(), "punt"))


def start_state(row) -> GameState:
    return GameState(row.posteam, row.defteam, float(row.yardline_100), 1,
                     float(min(row.ydstogo, row.yardline_100)), int(row.posteam_score), int(row.defteam_score),
                     int(row.qtr), float(row.quarter_seconds_remaining),
                     offense_timeouts=int(row.posteam_timeouts_remaining),
                     defense_timeouts=int(row.defteam_timeouts_remaining))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset/scrimmage.parquet"))
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--kernel", choices=("empirical", "bayes"), default="bayes")
    parser.add_argument("--kernel-dir", type=Path, default=Path("data/kernel"))
    parser.add_argument("--policy", choices=("baseline", "empirical"), default="empirical")
    parser.add_argument("--draws", type=int, default=0,
                        help="Fix this many posterior draws (one per replicate set) to propagate parameter uncertainty")
    parser.add_argument("--output", type=Path, default=Path("reports/transition/drive_validation.json"))
    args = parser.parse_args()

    drives = empirical_drives(args.raw_root, args.season)
    train = tuple(range(2021, args.season))
    if args.kernel == "bayes":
        kernel = ScrimmageKernel.load(args.kernel_dir)
        kernel_name = f"Bayesian ScrimmageKernel ({args.kernel_dir})"
    else:
        kernel = EmpiricalScrimmageKernel.load(args.dataset, seasons=train)
        kernel_name = f"EmpiricalScrimmageKernel seasons 2021-{args.season - 1}"
    policy = (EmpiricalPolicy.from_files(args.dataset, args.raw_root, train) if args.policy == "empirical"
              else baseline_policy)
    models = Models.load()
    rng = np.random.default_rng(args.seed)
    simulated, details, plays = Counter(), Counter(), []
    per_draw = []
    kernels = [kernel] if args.draws == 0 else [
        kernel.draw(int(i), rng) for i in rng.choice(kernel.n_draws, args.draws, replace=False)]
    for k in kernels:
        draw_counts = Counter()
        for row in drives.itertuples():
            for _ in range(args.reps):
                drive = simulate_drive(start_state(row), policy, rng, kernel=k, models=models)
                simulated[drive.result] += 1
                draw_counts[drive.result] += 1
                details[drive.detail] += 1
                plays.append(drive.plays)
        total = sum(draw_counts.values())
        per_draw.append({r: draw_counts[r] / total for r in DRIVE_RESULTS})

    n_emp, n_sim = len(drives), sum(simulated.values())
    observed = drives.result.value_counts()
    rows = []
    for result in DRIVE_RESULTS:
        emp, sim = observed.get(result, 0) / n_emp, simulated[result] / n_sim
        row = {"result": result, "empirical": emp, "simulated": sim, "difference": sim - emp,
               "empirical_se": float(np.sqrt(emp * (1 - emp) / n_emp))}
        if len(per_draw) > 1:
            between = np.array([d[result] for d in per_draw])
            row["posterior_sd_between_draws"] = float(between.std(ddof=1))
            row["simulation_sd_within_draw"] = float(np.sqrt(sim * (1 - sim) / (n_sim / len(per_draw))))
            row["posterior_90"] = [float(v) for v in np.percentile(between, [5, 95])]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("result")
    print(f"{n_emp} empirical {args.season} drives; {n_sim} simulated "
          f"({kernel_name}, {args.policy} policy, empirical between-play clock)")
    print(table.to_string(float_format=lambda v: f"{v:+.3f}" if v < 0 else f"{v:.3f}"))
    print(f"mean plays/drive: empirical {drives.drive_play_count.mean():.2f}, simulated {np.mean(plays):.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "season": args.season, "cohort": "KICKOFF-start drives, Q1/Q3, first-down snap",
        "kernel": kernel_name, "policy": args.policy, "posterior_draws": args.draws, "per_draw": per_draw,
        "between_play_clock": "EmpiricalClockPolicy + BetweenPlayClock (2022-2023)", "reps": args.reps, "seed": args.seed,
        "empirical_drives": n_emp, "simulated_drives": n_sim,
        "rates": rows, "simulated_detail": dict(details),
        "empirical_nflverse_results": drives.fixed_drive_result.value_counts().to_dict(),
        "mean_plays": {"empirical": float(drives.drive_play_count.mean()), "simulated": float(np.mean(plays))},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
