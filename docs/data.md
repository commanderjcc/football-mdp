# Dataset guide

The project uses nflverse play-by-play and participation data. The files are upstream snapshots, not a prepared snap-level dataset: play-by-play includes administrative and other non-snap rows, and the distinction between snaps and other records must be resolved in future work. Participation coverage and columns vary by season, and some plays have no participation record.

| Source | Local file | Contents |
| --- | --- | --- |
| [Play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp) | `data/raw/play_by_play_<season>.parquet` | Play-by-play records, including non-snap rows. |
| [Participation](https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation) | `data/raw/pbp_participation_<season>.parquet` | Available player and participation records. |

The play-by-play `game_id` and `play_id` correspond to participation `nflverse_game_id` and `play_id`. Check key uniqueness and missing matches before joining; do not assume participation covers every play. Refer to the upstream [play-by-play dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html) and [participation dictionary](https://nflreadr.nflverse.com/articles/dictionary_participation.html) for field descriptions.

## Download

Python 3.11 or newer is required; there are no third-party dependencies. From the repository root:

```sh
uv run --no-project python scripts/download_data.py --seasons 2021 2022 2023 2024 2025
```

The script downloads both sources for each requested season to `data/raw/`. Existing files are left in place; pass `--force` to replace them with the current upstream versions. Upstream files can change, so rerunning the command does not guarantee byte-identical historical snapshots. A season or source that is unavailable causes the command to fail. Downloaded Parquet files are ignored by Git.
