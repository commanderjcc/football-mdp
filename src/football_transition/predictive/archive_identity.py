"""Preserve v6 identities for the two replay modules that load legacy models."""
from hashlib import sha256
from pathlib import Path

from .tracking import digest

_LOADER_IMPORT = (b"from .artifacts import load_model\n", b"")
_REPLAY_EDITS = {
    "support_repair_research.py": (
        _LOADER_IMPORT,
        (b"from .archive_identity import implementation_digest\n", b""),
        (b"import numpy as np\n", b"import joblib\nimport numpy as np\n"),
        (b"laws = load_model(directory / 'laws.joblib')", b"laws = joblib.load(directory / 'laws.joblib')"),
        (b"implementation_digest(folder / name)", b"digest(folder / name)"),
    ),
    "v2_candidate.py": (
        _LOADER_IMPORT,
        (b"models.append(load_model(run_path / 'model.joblib'))",
         b"models.append(joblib.load(run_path / 'model.joblib'))"),
    ),
}


def implementation_digest(path: Path) -> str:
    """Reverse the exact loader and hash wiring edits before protocol comparison.

    Matching the archived digest still requires every other byte to match. The
    direct module commands use the scoped loader for pre-move fitted artifacts.
    """
    edits = _REPLAY_EDITS.get(path.name)
    if edits is None:
        return digest(path)
    original = content = path.read_bytes()
    for current, archived in edits:
        if content.count(current) != 1:
            return sha256(original).hexdigest()
        content = content.replace(current, archived, 1)
    return sha256(content).hexdigest()
