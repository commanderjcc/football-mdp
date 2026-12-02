# Offensive action audit input contract

> **2026-12-02** · The [run-action PR](https://github.com/commanderjcc/test-football-model/pulls?q=is%3Apr+head%3At3%2Fmerge-run-actions) collapsed the five-action vocabulary to four. The MDP actions are `run`, `screen`, `short_pass`, and `long_pass` (deep pass). BDB run direction and design remain available as research attributes.

The audit runs from the repository root with Python 3.12+ and the locked project environment. The reusable labeler lives in `football_transition.mdp_optimized.offensive_actions.bdb_route_rules`. Its input family is run or dropback, with optional BDB charted run location, receiver-route multiset, positive FTN screen evidence and conditional/RPO evidence. Its output contains the baseline label, concept label, evidence status and nullable `run_direction`. The optional per-play parquet also contains nullable `run_design` from the PFF concept. Both research fields use `interior` and `outside` when charted. Absent labels use `None`. Each route entry represents one offensive player marked `wasRunningRoute=1`. Duplicate player/play keys fail validation.

The tracked receiver-depth labeler lives in `football_transition.mdp_optimized.offensive_actions.bdb_tracking_receiver_depth`. It keeps the same run, screen and RPO handling and labels other dropbacks long when the mean depth of `wasRunningRoute=1` players past the line of scrimmage, at the frame the ball crosses the line, is at least 8.6 yards. Sacks and scrambles use the earlier of their event and 3.2 seconds after the snap. Both constants were fixed on weeks 1–6, and the audit fails if a refit on those weeks differs.

All data inputs are pinned by URL and SHA-256. The command verifies every hash before loading. BDB files are pinned to the Hugging Face source commit, tracking files to the inspected GitHub mirror commit. Mutable nflverse release URLs require exactly the recorded archived bytes. A changed release must be supplied from an archive or treated as a new experiment. [Pinned inputs](inputs.json)

Required files under an ignored local raw directory are `games.csv`, `plays.csv`, `player_play.csv`, `players.csv`, `nflverse_players.parquet`, `ftn_charting_2022.parquet` and `tracking_week_1.parquet` through `tracking_week_9.parquet`. Supply the pinned `play_by_play_2022.parquet` separately. The tracking files total about 676 MiB. Weeks 1–6 fix the tracked-depth cap and threshold. Weeks 7–9 score the tracked labeler and build the held-out movement reference. The route rules themselves use table charting only.

To download the declared no-cost public snapshots locally, run the following from the repository root. It keeps the raw files in the Git-ignored data directory.

```sh
uv run python - <<'PY'
import hashlib
import json
import urllib.request
from pathlib import Path

root = Path("data/offensive-actions/raw")
root.mkdir(parents=True, exist_ok=True)
manifest = json.loads(Path("reports/offensive-actions/inputs.json").read_text())
for name, source in manifest.items():
    destination = root / name
    if not destination.exists():
        urllib.request.urlretrieve(source["url"], destination)
    with destination.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != source["sha256"]:
        raise ValueError(f"Snapshot mismatch for {name}")
PY
```

The issue #19 alternatives are sibling modules: `bdb_route_typical_depth`, `bdb_route_formation_classifier`, `bdb_run_concept`, `post_snap_rpo` and `bdb_tracking_skill_player_depth`. Reproduce their aggregate results with `uv run python scripts/mdp_optimized/audit_offensive_action_alternatives.py --raw-root data/offensive-actions/raw --pbp data/offensive-actions/raw/play_by_play_2022.parquet --output data/offensive-actions/alternatives-metrics.json`. [Results](alternatives.md)

Generate current aggregate results and optionally save local per-play labels and masked review coordinates. Use the PR #24 snapshot to reproduce the original five-action counts.

```sh
uv run python scripts/mdp_optimized/audit_offensive_actions.py \
  --raw-root data/offensive-actions/raw \
  --pbp data/offensive-actions/raw/play_by_play_2022.parquet \
  --output data/offensive-actions/metrics.json \
  --labels data/offensive-actions/labels.parquet \
  --blind-packet data/offensive-actions/blind-packet.csv \
  --blind-votes reports/offensive-actions/blind-votes.csv
uv run pytest -q tests/mdp_optimized/test_offensive_actions.py
uv run ruff check .
```

The masked packet has case, masked player-track number, roster position, frame offset, downfield yards and lateral yards. Plot each player track in offset order to repeat the blinded geometry inspection, then supply a CSV with `case,vote` and votes `short_pass`, `long_pass` or `unknown`. Stored votes reproduce the original review. Their subjective interpretation is described in the results report.

## Provenance and usage terms

- NFL Big Data Bowl 2025 is the upstream competition release for 2022 weeks 1–9. BDB tables contain NFL Next Gen Stats and PFF charting. Official competition data rules govern usage. Public accessibility of a mirror does not establish a permissive redistribution license. The raw tables, tracking coordinates and local per-play outputs remain outside Git. [Official data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/data)
- The tables were retrieved from the public ameau01 mirror at revision `65a26f59784b8632ccb3c8cb45dcb4cb167b9480`. The inspected erikhall6373 mirror supplies the three held-out tracking parquet files at revision `3bec32fb823073f4aa59feb2efa82a725e9e3e60`. These mirrors offer download access without a paid account. Their availability supplies no additional usage rights. [Hugging Face mirror](https://huggingface.co/datasets/ameau01/Big-Data-Bowl-2025/tree/main/big-data-bowl-data) · [GitHub mirror](https://github.com/erikhall6373/big_data_bowl_2025/tree/main/data)
- FTN Data via nflverse supplies independent screen/RPO charting under CC BY-SA 4.0. Attribute FTN Data via nflverse when using these derived screen diagnostics. The aggregate screen results in this directory are shared under CC BY-SA 4.0. [Source documentation](https://github.com/nflverse/nflreadr/blob/main/R/load_ftn_charting.R) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
- nflverse supplies the 2022 PBP archive and NFL-ID/GSIS-ID crosswalk. Only IDs from the current player archive enter the study, with no present-day ratings or player performance. nflverse data and underlying providers retain their stated terms. [Data and source terms](https://nflverse.nflverse.com/#data)

The report includes aggregate counts, subjective case votes and code. It does not redistribute source descriptions, player rows or tracking coordinates.
