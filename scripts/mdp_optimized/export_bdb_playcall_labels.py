"""Export per-play BDB play-call labels from a local labeler checkout.

Use the same checkout for the environment and labeler, for example::

    uv run --locked python scripts/mdp_optimized/export_bdb_playcall_labels.py \
        offense --checkout . --bdb-root data/playcall-imputation/raw/bdb \
        --output data/playcall-imputation/labels/offense.parquet

The output keeps play keys, the week and the action, plus a JSON sidecar with the checkout SHA.
Offense also keeps nullable BDB run direction and design for research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd


def checkout_sha(checkout: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
    ).stdout.strip()


def export_defense(checkout: Path, bdb_root: Path, nflverse_root: Path) -> pd.DataFrame:
    """Run PR #23's tracking-settled defensive study and keep its per-play actions."""
    with tempfile.TemporaryDirectory() as tmp:
        labels = Path(tmp) / "labels.parquet"
        subprocess.run([
            sys.executable, str(checkout / "scripts/mdp_optimized/report_tracking_rushers.py"),
            "--bdb-root", str(bdb_root), "--nflverse-root", str(nflverse_root),
            "--ftn-file", str(bdb_root / "ftn_charting_2022.parquet"),
            "--output", str(Path(tmp) / "results.json"), "--local-labels", str(labels),
        ], check=True)
        frame = pd.read_parquet(labels)
    return frame[["game_id", "play_id", "week", "stratum", "defensive_action"]].astype(
        {"defensive_action": "string", "stratum": "string"},
    )


def export_offense(checkout: Path, bdb_root: Path, *, player_crosswalk: Path | None = None) -> pd.DataFrame:
    """Compose the per-play offensive action from the BDB labelers.

    Throws, sacks and screens use the tracked labeler. Known RPOs are grouped
    with runs and retain their flag. Other non-screen scrambles use skill-player depth.
    """
    alternatives = run_path(str(checkout / "scripts/mdp_optimized/audit_offensive_action_alternatives.py"))
    base = alternatives["base"]
    kwargs = {"player_crosswalk": player_crosswalk} if player_crosswalk is not None else {}
    paths = base["checked_inputs"](bdb_root, bdb_root / "play_by_play_2022.parquet", **kwargs)
    plays = alternatives["prepare"](paths)
    post_snap = run_path(str(checkout / "src/football_transition/mdp_optimized/offensive_actions/post_snap_rpo.py"))
    tracked = run_path(
        str(checkout / "src/football_transition/mdp_optimized/offensive_actions/bdb_tracking_receiver_depth.py"),
    )
    labels = [
        post_snap["label_offensive_action"](
            family, run_location=location, screen_charted=screen, run_pass_option=rpo, mean_depth=depth,
        )
        for family, location, screen, rpo, depth in plays[
            ["family", "rushLocationType", "charted_screen", "conditional", "mean_depth"]
        ].itertuples(index=False, name=None)
    ]
    action = pd.Series([label.action for label in labels], index=plays.index, dtype="string")
    evidence = pd.Series([label.evidence for label in labels], index=plays.index, dtype="string")
    # Older labeler checkouts can still supply the same BDB metadata.
    if "run_direction" in plays:
        direction, design = plays.run_direction, plays.run_design
    else:
        direction = action.map({"interior_run": "interior", "outside_run": "outside"})
        concept = run_path(str(checkout / "src/football_transition/mdp_optimized/offensive_actions/bdb_run_concept.py"))
        design = plays.pff_runConceptPrimary.map(concept["label_run_concept"])
        design = design.replace({"interior_run": "interior", "outside_run": "outside"})
    action = action.mask(plays.family.eq("run"), "run")
    scramble = plays.outcome.eq("scramble") & action.ne("screen").fillna(True)
    depth = plays.skill_mean_depth.astype(float)
    skill = pd.Series(
        np.where(depth.ge(tracked["LONG_DEPTH_YARDS"]), "long_pass", "short_pass"), index=plays.index, dtype="string",
    ).where(depth.notna())
    action = action.mask(scramble, skill)
    evidence = evidence.mask(scramble, "skill_player_depth")
    rpo = plays.conditional.astype(bool)
    action = action.mask(rpo, "run")
    evidence = evidence.mask(rpo, "charted_rpo")
    return pd.DataFrame({
        "game_id": plays.game_id, "play_id": plays.playId.astype("int64"), "week": plays.week,
        "stratum": plays.outcome.astype("string"), "offensive_action": action,
        "offensive_evidence": evidence, "rpo_flag": rpo,
        "run_direction": direction.astype("string"), "run_design": design.astype("string"),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("side", choices=["offense", "defense"])
    parser.add_argument("--checkout", type=Path, required=True, help="Worktree containing the labelers")
    parser.add_argument("--bdb-root", type=Path, required=True, help="BDB CSVs, tracking and pinned PR #16 inputs")
    parser.add_argument("--nflverse-root", type=Path, help="Directory with 2022 PBP and participation (defense)")
    parser.add_argument("--player-crosswalk", type=Path, help="Explicit alternate nflverse player Parquet (offense)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.side == "defense":
        if args.player_crosswalk is not None:
            parser.error("--player-crosswalk requires offense")
        if args.nflverse_root is None:
            parser.error("defense needs --nflverse-root")
        frame = export_defense(args.checkout, args.bdb_root, args.nflverse_root)
    else:
        frame = export_offense(args.checkout, args.bdb_root, player_crosswalk=args.player_crosswalk)
    if frame.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate play keys in the exported labels")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    column = {"offense": "offensive_action", "defense": "defensive_action"}[args.side]
    sidecar = {
        "side": args.side, "checkout_sha": checkout_sha(args.checkout), "plays": len(frame),
        "games": int(frame.game_id.nunique()),
        "actions": {str(k): int(v) for k, v in frame[column].fillna("unknown").value_counts().items()},
    }
    if args.player_crosswalk is not None:
        with args.player_crosswalk.open("rb") as stream:
            sidecar["player_crosswalk_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
