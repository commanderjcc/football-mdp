"""Developmental 2024 kickoff and consecutive-possession benchmark for issue 76.

Run from the repository root; see reports/regulation-benchmark/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from validate_drives import empirical_drives, start_state

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.core.rules import advance_period
from football_transition.kernel.sampler import ScrimmageKernel
from football_transition.kicking.kickoff import support
from football_transition.kicking.train_kickoff import evaluate, fit, prepare_kickoffs
from football_transition.transition import Models, step
from football_transition.transition.clock import EmpiricalClockPolicy
from football_transition.transition.empirical_policy import EmpiricalPolicy, _dist
from football_transition.transition.tries import TryModel, count_tries


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rollout(state, policy, kernel, models, rng):
    """Continue two scrimmage possessions, including intervening try/kickoff.

    Stop at halftime: starting a new half would require a separately supplied
    kickoff receiver. Never reset a simulated state to a real drive start.
    """
    clock_policy = EmpiricalClockPolicy(models.clock)
    starts, flags = [], Counter()
    previous_offense = None
    needs_start = True
    for _ in range(300):
        if state.phase == "period_end":
            if state.quarter in (2, 4):
                return starts, dict(flags), "half_end"
            state = advance_period(state)
        if state.phase == "scrimmage" and (needs_start or state.offense != previous_offense):
            starts.append({"team": state.offense, "yardline_100": state.yardline_100,
                           "quarter": state.quarter, "seconds": state.seconds_remaining,
                           "scores": state.scores, "timeouts": {state.offense: state.offense_timeouts,
                                                                   state.defense: state.defense_timeouts}})
            if len(starts) == 3:
                return starts, dict(flags), "two_possessions_complete"
            previous_offense = state.offense
            needs_start = False
        action, defense = policy(state, rng)
        before = state
        result = step(state, action, defense, rng, kernel=kernel, models=models)
        state = result.state
        for key in ("rules_gap", "foul_unadministered", "timing_fallback"):
            if result.info.get(key):
                flags[key] += 1
        if before.phase == "scrimmage" and state.phase in ("try", "kickoff", "free_kick"):
            needs_start = True
        if before.phase in ("kickoff", "free_kick"):
            needs_start = True
        if state.phase == "scrimmage":
            state = models.clock.advance(state, clock_policy(state, rng), rng).state
    return starts, dict(flags), "play_limit"


def observed_conversion(row):
    """A defensive return touchdown is not an offensive conversion."""
    return ((row.first_down == 1 and row.touchdown != 1) or
            (row.touchdown == 1 and row.td_team == row.posteam))


def simulated_conversion(before, after):
    scrimmage = after.phase == "scrimmage" or (after.phase == "period_end" and
                                                after.resume_phase == "scrimmage")
    return after.offense == before.offense and ((scrimmage and after.down == 1) or after.phase == "try")


def fourth_down(raw, policy, kernel, models, rng):
    rows = raw[(raw.qtr.isin([1, 2, 3, 4])) & (raw.down == 4)
               & raw.play_type.isin(["run", "pass", "punt", "field_goal"])
               & raw.yardline_100.between(1, 99) & raw.ydstogo.gt(0)
               & raw.posteam.notna() & raw.defteam.notna() & raw.penalty.eq(0)].copy()
    rows = rows.sort_values(["game_id", "order_sequence"])
    choices = Counter()
    predicted = Counter()
    conversions = Counter()
    for row in rows.itertuples():
        state = replace(start_state(row), down=4, yards_to_go=float(row.ydstogo))
        observed = "go" if row.play_type in {"run", "pass"} else row.play_type
        choices[observed] += 1
        action, _ = policy(state, rng)
        predicted[action if action in {"punt", "field_goal"} else "go"] += 1
        if observed == "go" and conversions["attempts"] < 300:
            # Draw the ordinary call distribution conditional on a go decision.
            distance = int(_dist(state.yards_to_go))
            call = OFFENSE[int(rng.choice(4, p=policy.offense[3, distance]))]
            defense = DEFENSE[int(rng.choice(4, p=policy.defense[3, distance]))]
            result = step(state, call, defense, rng, kernel=kernel, models=models)
            after = result.state
            conversions["attempts"] += 1
            conversions["observed"] += int(observed_conversion(row))
            if result.info.get("foul") or result.info.get("foul_unadministered"):
                conversions["simulated_penalty_excluded"] += 1
                if after.offense == state.offense and after.phase == "scrimmage" and after.down == 4:
                    conversions["simulated_replayed_down"] += 1
            else:
                conversions["simulated_eligible"] += 1
                conversions["simulated"] += int(simulated_conversion(state, after))
    return {"choice_observed": dict(choices), "choice_simulated": dict(predicted),
            "conversion_first_300_go_attempts": dict(conversions),
            "caveat": "Conditional go calls use fourth-down call distribution; observed and simulated penalty plays excluded; developmental."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()
    if min(args.games, args.draws, args.batches) <= 0:
        parser.error("games, draws and batches must be positive")
    raw = {s: pd.read_parquet(args.raw_root / f"play_by_play_{s}.parquet") for s in (2021, 2022, 2023, 2024)}
    # Developmental split already used in the published kickoff study.
    frames = [prepare_kickoffs(raw[s])[0] for s in raw]
    kickoff = pd.concat(frames, ignore_index=True)
    train = kickoff[(kickoff.season < 2024) | (kickoff.week <= 9)]
    test = kickoff[(kickoff.season == 2024) & (kickoff.week >= 10)]
    assert set(train.game_id).isdisjoint(test.game_id)
    model, _ = fit(train)
    kicks = evaluate(model, test)
    kinds = {kind: {"n": len(g), "events": dict(Counter(support(r.rules)[r.label].event
                    for r in g.itertuples()))} for kind, g in test.groupby("kind")}
    counts = count_tries(args.raw_root, (2021, 2022, 2023))
    tries = TryModel({k: (v["made"], v["attempts"]) for k, v in counts.items()})
    try_results = {}
    for kind, col, yes in [("extra_point", "extra_point_result", "good"),
                           ("two_point", "two_point_conv_result", "success")]:
        rows = raw[2024][raw[2024][col].notna()]
        try_results[kind] = {"n": len(rows), "observed_success": float(rows[col].eq(yes).mean()),
                             "predicted_success": tries.mean(kind), "outcomes": rows[col].value_counts().to_dict()}
    starts = empirical_drives(args.raw_root, 2024)
    starts = starts.sort_values(["game_id", "order_sequence"]).groupby("game_id").head(1).head(args.games)
    policy = EmpiricalPolicy.from_files(args.dataset, args.raw_root, (2021, 2022, 2023))
    kernel = ScrimmageKernel.load(args.kernel_dir)
    models = Models.load()
    models.tries = tries
    models.try_probabilities = tries.probabilities()
    rng = np.random.default_rng(args.seed)
    draw_ids = rng.choice(kernel.n_draws, size=args.draws, replace=False)
    fourth = fourth_down(raw[2024], policy, kernel, models, rng)
    results = []
    for index in draw_ids:
        fixed = kernel.draw(int(index), rng)
        for batch in range(args.batches):
            runs = [rollout(start_state(row), policy, fixed, models, rng) for row in starts.itertuples()]
            completed = [x for x in runs if x[2] == "two_possessions_complete"]
            results.append({"draw": int(index), "batch": batch, "runs": len(runs),
                            "status": dict(Counter(x[2] for x in runs)),
                            "flags": dict(sum((Counter(x[1]) for x in runs), Counter())),
                            "second_start_yardline_100_mean": float(np.mean([x[0][1]["yardline_100"] for x in completed])) if completed else None,
                            "second_start_seconds_mean": float(np.mean([x[0][1]["seconds"] for x in completed])) if completed else None,
                            "examples": [x[0] for x in completed[:1]]})
    groups = [[r["second_start_yardline_100_mean"] for r in results
               if r["draw"] == int(i) and r["second_start_yardline_100_mean"] is not None] for i in draw_ids]
    # Missing completed batches make a balanced variance comparison unavailable.
    complete = all(len(group) == args.batches for group in groups)
    batch_values = np.array(groups) if complete else None
    within = float(np.mean(np.var(batch_values, axis=1, ddof=1))) if complete and args.batches > 1 else None
    between = float(np.var(batch_values.mean(axis=1), ddof=1)) if complete and args.draws > 1 else None
    output = {"scope": "developmental, selected 2024 data; two possessions from observed first snap, not a full-game holdout",
              "seed": args.seed, "training_games": int(train.game_id.nunique()), "test_games": int(test.game_id.nunique()),
              "kickoff": {"evaluation": kicks, "events": kinds}, "tries": try_results,
              "fourth_down": fourth, "rollout": results, "uncertainty": {"within_batch_variance": within,
                  "between_draw_means_variance_includes_simulation_noise": between},
              "inputs_sha256": {str(p.name): sha(p) for p in [*(args.raw_root / f"play_by_play_{s}.parquet" for s in raw),
                  args.dataset, args.kernel_dir / "cells.npz", args.kernel_dir / "conjugate.npz",
                  *(Path("src/football_transition") / p for p in ["penalty/penalty_model.json", "kicking/punt_model.json",
                    "kicking/kickoff_model.json", "kicking/model.json", "transition/between_play_clock.json"]) ]}}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {args.output}; {len(starts)} starting games; {len(results)} batches")


if __name__ == "__main__":
    main()
