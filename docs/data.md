# Current preparation: chronology correction

See [the correction guide](chronology-correction.md). Live preparation is recipe
version 2, defaults to `data/processed/chronology-v3/`, and refuses overwrite.
The original dataset described below remains preserved for historical inspection.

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
uv run --no-project python scripts/predictive/download_data.py --seasons 2021 2022 2023 2024 2025
```

The script downloads both sources for each requested season to `data/raw/`. Existing files are left in place; pass `--force` to replace them with the current upstream versions. Upstream files can change, so rerunning the command does not guarantee byte-identical historical snapshots. A season or source that is unavailable causes the command to fail. Downloaded Parquet files are ignored by Git.

## Versioned model dataset

`uv run python -m football_transition.predictive.data` registers existing raw files (or
atomically downloads missing ones), verifies source hashes on reuse, joins
participation with one-to-one key checks, and writes a prepared dataset and audit
under `data/processed/`. Each raw file gets a `.source.json` sidecar. Preexisting
files are marked with unknown actual download time; registration time is not
misrepresented as retrieval time. URLs identify release assets, while SHA-256
identifies the exact bytes. No source records are edited.

Preparation retains 2021–2025 regular season and postseason. It separates tries,
assigns QB scrambles to dropbacks, flips kickoff actor coordinates, infers called
families for identifiable nullified pass/run plays, and excludes administrative
and unidentified rows. The per-season audit reports retained/excluded rows,
participation matches, missing features, outcome counts, and duration coverage.
Offsets with missing `penalty` flags are recognized from no-play descriptions.

Physical turnover/kick locations use the first following official spot within the
same game and half, **including no-play penalty rows**. This prevents absorbing a
subsequent false start into a kick return. The next team never labels a normal
fourth-down failure as a learned turnover. Missing turnover locations remain
missing; they do not train the yard head as zero-yard events.

Participation changed representation around 2023. Normalized candidates map
legacy and detailed personnel notation to RB+FB/TE/WR counts and defensive
DB/front counts, preserving unknown values. Ordinary QB/OL counts are not inferred
from legacy strings. Formation is mapped to common shotgun/under-center/pistol
alignment. These transformations are part of model configuration and source
snapshots; the original input columns remain inspectable.

Data attribution: nflverse and its upstream play-by-play/participation providers,
including NFL Next Gen Stats and FTN where applicable. See the
[nflverse data terms](https://nflverse.nflverse.com/#data) and
[participation release](https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation).
Provider terms can differ; provenance metadata retains those references rather
than assigning an invented blanket license. Model reports/manifests are committed;
raw datasets and fitted artifacts remain local and Git-ignored.

The final kernel also derives target-only `game_clock_seconds` donor marks from
these same hashed raw files. Between-row clocks are used only for rule-guaranteed
stops, with quarter-boundary/censoring checks; ordinary huddle runoff is excluded.
The run configuration records the timing transformation's SHA-256. Wall-clock
play duration, measured game-clock runoff, deterministic zero-time tries and
missing values remain distinct in the output and timing audit.
