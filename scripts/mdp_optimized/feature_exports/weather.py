"""Export #15 game weather and sun geometry per play, using that branch's code.

PYTHONPATH=<weather checkout>/src uv run --locked python scripts/mdp_optimized/feature_exports/weather.py \
    --source-tree <weather checkout> --source-ref origin/t3/football-feature-weather --output <parquet>
"""

from __future__ import annotations

import pandas as pd
from _provenance import parser, raw_paths, source, write
from football_transition.mdp_optimized.weather import nflverse_game_weather_study as study


def main() -> None:
    args = parser(__doc__).parse_args()
    provenance = source(args.source_tree, args.source_ref, study)
    venues = args.source_tree / "reports/weather/venues.csv"
    paths = raw_paths(args.raw_dir)
    raw = pd.concat([pd.read_parquet(path, columns=study.COLUMNS) for path in paths], ignore_index=True)
    plays, _ = study.attach_weather(study.physical_plays(raw), pd.read_csv(venues))
    features = plays[["game_id", "play_id", "exposure", *study.WEATHER]].rename(columns={"exposure": "weather_exposure"})
    # Rain and snow are True/False/None; keep unknown as missing.
    features = features.astype({column: float for column in study.WEATHER})
    write(features, args, provenance, [*paths, venues])


if __name__ == "__main__":
    main()
