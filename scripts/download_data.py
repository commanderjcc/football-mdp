"""Download unmodified nflverse play-by-play and participation files."""

import argparse
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "pbp": "play_by_play_{season}.parquet",
    "pbp_participation": "pbp_participation_{season}.parquet",
}


def download(url: str, destination: Path, *, force: bool = False) -> None:
    if destination.exists() and not force:
        print(f"Keeping {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(url, headers={"User-Agent": "test-football-model"})
        with urlopen(request, timeout=60) as response, tempfile.NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Downloaded {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", type=int, required=True)
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args()
    for season in args.seasons:
        if season < 1999 or season > 2100:
            parser.error(f"invalid season: {season}")
    for season in args.seasons:
        for release, pattern in SOURCES.items():
            name = pattern.format(season=season)
            url = f"https://github.com/nflverse/nflverse-data/releases/download/{release}/{name}"
            download(url, ROOT / "data" / "raw" / name, force=args.force)


if __name__ == "__main__":
    main()
