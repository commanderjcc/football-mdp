"""Shrink a Prevent endpoint distribution toward a matched balanced-zone prior."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

PRIOR_STRENGTH = 50.0


@dataclass(frozen=True)
class PooledPrevent:
    probabilities: dict[str, float]
    charted_plays: int
    prior_plays: int
    prior_weight: float

    @property
    def assumption_only(self) -> bool:
        return self.charted_plays == 0


def pool_prevent(
    charted: Mapping[str, int], balanced_zone: Mapping[str, int], *, strength: float = PRIOR_STRENGTH,
) -> PooledPrevent | None:
    """Mix endpoint counts for the same offense action and field stratum.

    The caller defines the Prevent observation cohort and reports its label source.
    For runs the donor must be light-box balanced zone (issue #20).
    No donor means no supported estimate.
    """
    if not isfinite(strength) or strength <= 0:
        raise ValueError("Prior strength must be finite and positive")
    if any(count < 0 for counts in (charted, balanced_zone) for count in counts.values()):
        raise ValueError("Endpoint counts must be nonnegative")
    n = sum(charted.values())
    donor_n = sum(balanced_zone.values())
    if not donor_n:
        return None
    probabilities = {
        endpoint: (charted.get(endpoint, 0) + strength * balanced_zone.get(endpoint, 0) / donor_n)
        / (n + strength)
        for endpoint in sorted(charted.keys() | balanced_zone.keys())
    }
    return PooledPrevent(probabilities, n, donor_n, strength / (n + strength))
