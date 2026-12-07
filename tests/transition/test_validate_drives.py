import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/transition/validate_drives.py"
spec = importlib.util.spec_from_file_location("validate_drives", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_empirical_drives_join_kicking_team_recovery(monkeypatch):
    common = {"game_id": "game", "drive_quarter_start": 1, "qtr": 1,
              "yardline_100": 70, "down": 1}
    rows = [
        common | {"fixed_drive": 1, "order_sequence": 1, "posteam": "A", "play_type": "run",
                  "drive_start_transition": "KICKOFF", "fixed_drive_result": "Punt", "drive_play_count": 2},
        common | {"fixed_drive": 1, "order_sequence": 2, "posteam": "A", "play_type": "punt",
                  "drive_start_transition": "KICKOFF", "fixed_drive_result": "Punt", "drive_play_count": 2},
        common | {"fixed_drive": 2, "order_sequence": 3, "posteam": "A", "play_type": "run",
                  "drive_start_transition": "MUFFED_PUNT", "fixed_drive_result": "Touchdown", "drive_play_count": 1},
        common | {"fixed_drive": 3, "order_sequence": 4, "posteam": "B", "play_type": "run",
                  "drive_start_transition": "KICKOFF", "fixed_drive_result": "Punt", "drive_play_count": 1},
        # B punts, recovers its own muff and punts again; the kick scores (nflverse: Touchdown).
        common | {"fixed_drive": 3, "order_sequence": 5, "posteam": "B", "play_type": "punt",
                  "drive_start_transition": "KICKOFF", "fixed_drive_result": "Punt", "drive_play_count": 1},
        common | {"fixed_drive": 4, "order_sequence": 6, "posteam": "B", "play_type": "punt",
                  "drive_start_transition": "MUFFED_PUNT", "fixed_drive_result": "Touchdown", "drive_play_count": 1},
        # nflverse can file the try after a punt-return score under the punting drive.
        common | {"fixed_drive": 4, "order_sequence": 7, "posteam": "A", "play_type": "pass", "down": None,
                  "drive_start_transition": "MUFFED_PUNT", "fixed_drive_result": "Touchdown", "drive_play_count": 1},
    ]
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame(rows))
    drives = module.empirical_drives(Path("unused"), 2024)
    assert list(drives.result) == ["touchdown", "punt"]
    assert list(drives.drive_play_count) == [3, 2]
