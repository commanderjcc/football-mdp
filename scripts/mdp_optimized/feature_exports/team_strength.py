"""Export #11 pregame team-strength ratings per play, using that branch's code.

PYTHONPATH=<strength checkout>/src uv run --locked python scripts/mdp_optimized/feature_exports/team_strength.py \
    --source-tree <strength checkout> --source-ref origin/t3/football-feature-strength --output <parquet>
"""

from __future__ import annotations

import pandas as pd
from _provenance import parser, raw_paths, source, write
from football_transition.mdp_optimized.team_strength import opponent_adjusted_rolling as strength


def main() -> None:
    args = parser(__doc__).parse_args()
    provenance = source(args.source_tree, args.source_ref, strength)
    paths = raw_paths(args.raw_dir)
    history = pd.concat([strength.prepare_strength_plays(pd.read_parquet(path, columns=list(strength.RAW_COLUMNS)))
                         for path in paths], ignore_index=True)
    # As in #11, each game uses one snapshot fit on strictly earlier dates. The
    # play's own broad action selects the run or dropback rating.
    frames = []
    for day, games in history.groupby("game_date"):
        snapshot = strength.pregame_strengths(history, day)
        for (action, offense, defense), plays in games.groupby(["action", "posteam", "defteam"], dropna=False):
            matchup = snapshot.matchup(action, offense, defense)
            frames.append(plays[["game_id", "play_id"]].assign(
                offense_strength=matchup.offense.strength, defense_strength=matchup.defense.strength))
    write(pd.concat(frames, ignore_index=True), args, provenance, paths)


if __name__ == "__main__":
    main()
