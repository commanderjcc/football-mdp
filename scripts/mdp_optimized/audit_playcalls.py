"""Acquire attributed FTN charting, then run the fixed pre-2025 feasibility audit."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

from football_transition.mdp_optimized.playcall_audit import main

if __name__ == "__main__":
    if "--download-ftn" in sys.argv:
        sys.argv.remove("--download-ftn")
        # Reuse the repository's atomic downloader and response/hash provenance.
        download = runpy.run_path(str(Path(__file__).parents[1] / "explainable/download_data.py"))["download"]
        directory = Path("data/playcall-audit/raw")
        if "--ftn-root" in sys.argv:
            directory = Path(sys.argv[sys.argv.index("--ftn-root") + 1])
        for year in [2022, 2023, 2024]:
            name = f"ftn_charting_{year}.parquet"
            download(f"https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/{name}", directory / name)
    main()
