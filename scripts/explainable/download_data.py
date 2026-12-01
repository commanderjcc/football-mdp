"""Download unmodified nflverse snapshots with response metadata and SHA-256 provenance."""

import argparse
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "pbp": "play_by_play_{season}.parquet",
    "pbp_participation": "pbp_participation_{season}.parquet",
}


def download(url: str, destination: Path, *, force: bool = False) -> None:
    """Retain upstream bytes; existing files are never assigned a fictitious retrieval time."""
    if destination.exists() and not force:
        print(f"Keeping {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(url, headers={"User-Agent": "test-football-model"})
        sha = hashlib.sha256()
        with urlopen(request, timeout=60) as response, tempfile.NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            metadata = {
                "url": url, "retrieved_at": datetime.now(UTC).isoformat(),
                "http_etag": response.headers.get("ETag"),
                "http_last_modified": response.headers.get("Last-Modified"),
            }
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                sha.update(chunk)
        metadata["sha256"] = sha.hexdigest()
        os.replace(temporary, destination)
        sidecar = destination.with_suffix(".provenance.json")
        sidecar.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Downloaded {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", type=int, required=True)
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args()
    for season in args.seasons:
        if season < 1999 or season > 2100:
            parser.error(f"invalid season: {season}")
    for season in args.seasons:
        for release in args.sources:
            name = SOURCES[release].format(season=season)
            url = f"https://github.com/nflverse/nflverse-data/releases/download/{release}/{name}"
            download(url, ROOT / "data/explainable" / "raw" / name, force=args.force)


if __name__ == "__main__":
    main()
