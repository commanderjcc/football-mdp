"""Local, content-addressed datasets and runs; no tracking service required."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode())
    temporary.replace(path)


def register_dataset(
    root: Path,
    files: list[Path],
    *,
    sources: list[dict[str, Any]],
    recipe: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    """Hash exact bytes, not mutable URLs. Sources include attribution and retrieval time."""
    root = root.resolve()
    manifest = {
        "schema_version": 1,
        "sources": sources,
        "recipe": recipe,
        "files": [
            {"path": str(p.resolve().relative_to(root)), "bytes": p.stat().st_size,
             "sha256": digest(p)}
            for p in sorted(files)
        ],
    }
    # Retrieval timestamps and storage locations do not change content identity.
    identity = {"files": manifest["files"], "recipe": recipe}
    manifest["dataset_id"] = hashlib.sha256(canonical(identity)).hexdigest()
    for item in manifest["files"]:
        archive = root / "data" / "objects" / item["sha256"]
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            temporary = archive.with_suffix(f".{uuid.uuid4().hex}.tmp")
            shutil.copyfile(root / item["path"], temporary)
            if digest(temporary) != item["sha256"]:
                temporary.unlink()
                raise ValueError("Dataset changed while creating immutable snapshot")
            temporary.replace(archive)
        elif digest(archive) != item["sha256"]:
            raise ValueError(f"Corrupted dataset object: {archive}")
        item["snapshot"] = str(archive.relative_to(root))
    write_json(destination, manifest)
    return manifest


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL).decode().strip()


def snapshot(root: Path, destination: Path) -> dict[str, Any]:
    """Archive actual working-tree bytes, including uncommitted and untracked code."""
    names = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").split("\0")
    files = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(set(names)):
            path = root / name
            if not name or not path.is_file() or path.is_symlink():
                continue
            if any(p.startswith(".env") or p in {".git", ".venv", "data", "experiments"}
                   for p in Path(name).parts):
                continue
            payload = path.read_bytes()
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (path.stat().st_mode & 0o777) << 16
            archive.writestr(info, payload)
            files.append({"path": name, "sha256": hashlib.sha256(payload).hexdigest()})
    return {"git_commit": git(root, "rev-parse", "HEAD"),
            "git_dirty": bool(git(root, "status", "--porcelain")),
            "snapshot_sha256": digest(destination), "files": files}


class Run:
    def __init__(
        self, root: Path, *, name: str, dataset: dict[str, Any],
        config: dict[str, Any], splits: dict[str, Any], features: list[str],
    ) -> None:
        self.root = root.resolve()
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:10]
        self.path = self.root / "experiments" / run_id
        self.path.mkdir(parents=True)
        self.manifest: dict[str, Any] = {
            "schema_version": 1, "run_id": run_id, "name": name, "status": "running",
            "started_at": datetime.now(UTC).isoformat(), "config": config,
            "dataset": dataset, "splits": splits, "features": features,
            "code": snapshot(self.root, self.path / "source.zip"),
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "packages": dict(sorted((d.metadata["Name"], d.version)
                                                    for d in importlib.metadata.distributions()
                                                    if d.metadata["Name"]))},
            "metrics": {}, "artifacts": {},
        }
        self.save()

    def save(self) -> None:
        write_json(self.path / "run.json", self.manifest)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        canonical(metrics)  # Reject NaN/infinity before mutating the run.
        self.manifest["metrics"].update(metrics)
        self.save()

    def artifact(self, path: Path) -> None:
        name = str(path.resolve().relative_to(self.path.resolve()))
        self.manifest["artifacts"][name] = {"sha256": digest(path), "bytes": path.stat().st_size}
        self.save()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.manifest["status"] = "failed" if kind else "completed"
        self.manifest["finished_at"] = datetime.now(UTC).isoformat()
        if kind:
            self.manifest["error"] = {"type": kind.__name__, "message": str(value)}
        self.save()


def verify(root: Path, run_path: Path) -> list[str]:
    run = json.loads((run_path / "run.json").read_text())
    expected = [(root / f["path"], f["sha256"]) for f in run["dataset"]["files"]]
    expected += [(root / f["snapshot"], f["sha256"]) for f in run["dataset"]["files"] if "snapshot" in f]
    expected += [(run_path / "source.zip", run["code"]["snapshot_sha256"])]
    expected += [(run_path / n, v["sha256"]) for n, v in run["artifacts"].items()]
    return [str(p) for p, sha in expected if not p.is_file() or digest(p) != sha]


def comparable(runs: list[dict[str, Any]]) -> bool:
    """Do not silently rank results from different data or evaluation protocols."""
    keys = {(r["dataset"]["dataset_id"], canonical(r["splits"])) for r in runs}
    return len(keys) <= 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list", "show", "verify", "compare"])
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--metric", default="validation_nll")
    args = parser.parse_args()
    paths = ([args.root / "experiments" / r for r in args.runs] if args.runs else
             sorted((args.root / "experiments").glob("*/run.json")))
    paths = [p.parent if p.name == "run.json" else p for p in paths]
    runs = [json.loads((p / "run.json").read_text()) for p in paths]
    if args.command == "show":
        print(json.dumps(runs, indent=2))
    elif args.command == "verify":
        errors = {str(p): verify(args.root, p) for p in paths}
        print(json.dumps(errors, indent=2))
        raise SystemExit(int(any(errors.values())))
    else:
        if args.command == "compare":
            runs = [r for r in runs if r["status"] == "completed"]
            if not comparable(runs):
                parser.error("Cannot compare runs with different datasets or split protocols")
            runs.sort(key=lambda r: r["metrics"].get(args.metric, float("inf")))
        for r in runs:
            print(r["run_id"], r["name"], r["status"], r["metrics"].get(args.metric, "-"))


if __name__ == "__main__":
    main()
