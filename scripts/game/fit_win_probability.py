"""Fit the end-of-half game's win-probability leaf and score it on a held-out season.

uv run python scripts/game/fit_win_probability.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from football_transition.game.value import DEFAULT_PATH, TRAIN_SEASONS, WinProbability, read_pbp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--holdout", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--report", type=Path, default=Path("reports/end-of-half-game/win_probability.json"))
    args = parser.parse_args()
    pbp = read_pbp(args.raw_root, (*TRAIN_SEASONS, args.holdout))
    model = WinProbability.fit(pbp, TRAIN_SEASONS)
    model.save(args.output)
    report = {"train_seasons": list(TRAIN_SEASONS), "holdout_season": args.holdout,
              "train": model.evaluate(pbp[pbp.season.isin(TRAIN_SEASONS)]),
              "holdout": model.evaluate(pbp[pbp.season.eq(args.holdout)])}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    for split in ("train", "holdout"):
        for subset, s in report[split].items():
            print(f"{split:8s} {subset:18s} rows={s['rows']:7d} log_loss={s['log_loss']:.4f} brier={s['brier']:.4f}")


if __name__ == "__main__":
    main()
