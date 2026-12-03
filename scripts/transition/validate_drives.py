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
from football_transition.transition import (
    DRIVE_RESULTS,
    EmpiricalScrimmageKernel,
    Models,
    baseline_policy,
    simulate_drive,
)
from football_transition.transition.drive import BETWEEN_PLAY_RUNOFF

NFLVERSE_RESULT = {"Touchdown": "touchdown", "Field goal": "field_goal", "Punt": "punt",
                   "Turnover": "turnover", "Opp touchdown": "turnover", "Turnover on downs": "downs"}
SNAPS = {"run", "pass", "no_play", "punt", "field_goal", "qb_kneel", "qb_spike"}


def empirical_drives(raw_root: Path, season: int) -> pd.DataFrame:
    pbp = pd.read_parquet(raw_root / f"play_by_play_{season}.parquet")
    pbp = pbp[(pbp.drive_start_transition == "KICKOFF") & pbp.drive_quarter_start.isin([1, 3])
              & pbp.posteam.notna() & pbp.play_type.isin(SNAPS) & (pbp.down == 1)]
    first = pbp.sort_values(["game_id", "order_sequence"]).groupby(["game_id", "fixed_drive"]).head(1)
    first = first[first.qtr.isin([1, 3]) & first.yardline_100.between(1, 99)]
    return first.assign(result=first.fixed_drive_result.map(NFLVERSE_RESULT).fillna("other"))


def start_state(row) -> GameState:
    return GameState(row.posteam, row.defteam, float(row.yardline_100), 1,
                     float(min(row.ydstogo, row.yardline_100)), int(row.posteam_score), int(row.defteam_score),
                     int(row.qtr), float(row.quarter_seconds_remaining))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset/scrimmage.parquet"))
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--output", type=Path, default=Path("reports/transition/drive_validation.json"))
    args = parser.parse_args()

    drives = empirical_drives(args.raw_root, args.season)
    kernel = EmpiricalScrimmageKernel.load(args.dataset, seasons=tuple(range(2021, args.season)))
    models = Models.load()
    rng = np.random.default_rng(args.seed)
    simulated, details, plays = Counter(), Counter(), []
    for row in drives.itertuples():
        for _ in range(args.reps):
            drive = simulate_drive(start_state(row), baseline_policy, rng, kernel=kernel, models=models)
            simulated[drive.result] += 1
            details[drive.detail] += 1
            plays.append(drive.plays)

    n_emp, n_sim = len(drives), sum(simulated.values())
    observed = drives.result.value_counts()
    rows = []
    for result in DRIVE_RESULTS:
        emp, sim = observed.get(result, 0) / n_emp, simulated[result] / n_sim
        rows.append({"result": result, "empirical": emp, "simulated": sim, "difference": sim - emp,
                     "empirical_se": float(np.sqrt(emp * (1 - emp) / n_emp))})
    table = pd.DataFrame(rows).set_index("result")
    print(f"{n_emp} empirical {args.season} drives; {n_sim} simulated "
          f"(stub kernel 2021–{args.season - 1}, baseline policy, {BETWEEN_PLAY_RUNOFF:.0f}s placeholder runoff)")
    print(table.to_string(float_format=lambda v: f"{v:+.3f}" if v < 0 else f"{v:.3f}"))
    print(f"mean plays/drive: empirical {drives.drive_play_count.mean():.2f}, simulated {np.mean(plays):.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "season": args.season, "cohort": "KICKOFF-start drives, Q1/Q3, first-down snap",
        "kernel": f"EmpiricalScrimmageKernel seasons 2021-{args.season - 1}", "policy": "baseline_policy",
        "between_play_runoff_placeholder": BETWEEN_PLAY_RUNOFF, "reps": args.reps, "seed": args.seed,
        "empirical_drives": n_emp, "simulated_drives": n_sim,
        "rates": rows, "simulated_detail": dict(details),
        "empirical_nflverse_results": drives.fixed_drive_result.value_counts().to_dict(),
        "mean_plays": {"empirical": float(drives.drive_play_count.mean()), "simulated": float(np.mean(plays))},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
