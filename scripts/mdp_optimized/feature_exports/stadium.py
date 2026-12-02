"""Export #12 stadium context per play, using that branch's code.

PYTHONPATH=<stadium checkout>/src uv run --locked python scripts/mdp_optimized/feature_exports/stadium.py \
    --source-tree <stadium checkout> --source-ref origin/t3/football-feature-stadium \
    --schedule <pinned nfldata games.csv> --output <parquet>
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from _provenance import parser, raw_paths, source, write
from football_transition.mdp_optimized.stadium import nflverse_schedule as stadium


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--schedule", type=Path, required=True)
    args = cli.parse_args()
    provenance = source(args.source_tree, args.source_ref, stadium)
    schedule = pd.read_csv(args.schedule, usecols=stadium.SCHEDULE_COLUMNS)
    paths = raw_paths(args.raw_dir)
    frames = [stadium.add_stadium_features(pd.read_parquet(path, columns=["game_id", "play_id", "posteam"]), schedule)
              for path in paths]
    features = pd.concat(frames, ignore_index=True)[["game_id", "play_id", *stadium.STADIUM_FEATURES]]
    write(features, args, provenance, [*paths, args.schedule])


if __name__ == "__main__":
    main()
