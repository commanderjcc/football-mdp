"""Beta-Binomial try models: extra-point and two-point conversion success.

Counts come from nflverse PBP 2021–2025 (all season types): ``extra_point_result``
``good`` versus ``failed``/``blocked``, and ``two_point_conv_result`` ``success``
versus everything else (including the rare defensive ``return``, which this
layer scores as a plain failure). With a Beta(1, 1) prior the posterior is
Beta(1 + made, 1 + missed). Regenerate the stored counts with
``uv run python -m football_transition.transition.tries --raw-root data/raw``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = ("extra_point", "two_point")
SEASONS = tuple(range(2021, 2026))


@dataclass(frozen=True)
class TryModel:
    counts: dict[str, tuple[int, int]]  # kind -> (made, attempts)
    prior: tuple[float, float] = (1.0, 1.0)

    @classmethod
    def load(cls, path: Path | None = None) -> TryModel:
        source = files(__package__).joinpath("try_counts.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        return cls({k: (v["made"], v["attempts"]) for k, v in artifact["counts"].items()})

    def posterior(self, kind: str) -> tuple[float, float]:
        made, attempts = self.counts[kind]
        return self.prior[0] + made, self.prior[1] + attempts - made

    def mean(self, kind: str) -> float:
        a, b = self.posterior(kind)
        return a / (a + b)

    def probabilities(self, rng: np.random.Generator | None = None) -> dict[str, float]:
        """Posterior means, or one joint posterior draw (e.g. once per simulated game) for UQ."""
        if rng is None:
            return {kind: self.mean(kind) for kind in KINDS}
        return {kind: float(rng.beta(*self.posterior(kind))) for kind in KINDS}


def count_tries(raw_root: Path, seasons: tuple[int, ...] = SEASONS) -> dict[str, dict[str, int]]:
    xp_made = xp_n = two_made = two_n = 0
    for season in seasons:
        frame = pd.read_parquet(raw_root / f"play_by_play_{season}.parquet",
                                columns=["extra_point_result", "two_point_conv_result"])
        xp = frame.extra_point_result.dropna()
        two = frame.two_point_conv_result.dropna()
        xp_made += int((xp == "good").sum())
        xp_n += len(xp)
        two_made += int((two == "success").sum())
        two_n += len(two)
    return {"extra_point": {"made": xp_made, "attempts": xp_n},
            "two_point": {"made": two_made, "attempts": two_n}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("try_counts.json"))
    args = parser.parse_args()
    artifact = {"source": "nflverse play_by_play", "seasons": list(SEASONS),
                "counts": count_tries(args.raw_root)}
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(artifact["counts"]))


if __name__ == "__main__":
    main()
