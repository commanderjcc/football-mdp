"""Retrospective evidence for the five reduced offensive actions."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

OffensiveAction = Literal["interior_run", "outside_run", "screen", "short_pass", "long_pass"]

_RUN_LOCATIONS: dict[str, OffensiveAction] = {
    "INSIDE_LEFT": "interior_run",
    "INSIDE_RIGHT": "interior_run",
    "OUTSIDE_LEFT": "outside_run",
    "OUTSIDE_RIGHT": "outside_run",
}
_VERTICAL = {"CORNER", "GO", "POST", "WHEEL"}
_QUICK = {"ANGLE", "FLAT", "HITCH", "SLANT"}
_AMBIGUOUS = {"CROSS", "IN", "OUT"}


@dataclass(frozen=True)
class OffensiveLabels:
    baseline: OffensiveAction | None
    concept: OffensiveAction | None
    evidence: str


def label_offensive_action(
    family: Literal["run", "dropback"],
    *,
    run_location: str | None = None,
    routes: Iterable[str] = (),
    screen_charted: bool = False,
    run_pass_option: bool = False,
) -> OffensiveLabels:
    """Label charting evidence without target selection or endpoint information.

    Routes are a multiset with at most one route per offensive player. An
    unresolved concept remains absent even when the baseline makes a call.
    """
    if run_pass_option:
        return OffensiveLabels(None, None, "conditional_call")
    if family == "run":
        action = _RUN_LOCATIONS.get(run_location) if run_location is not None else None
        return OffensiveLabels(action, action, "charted_run_location" if action else "missing_run_location")
    if family != "dropback":
        raise ValueError(f"Unsupported offensive family: {family!r}")
    if screen_charted:
        return OffensiveLabels("screen", "screen", "ftn_screen")

    route_set = tuple(routes)
    if "SCREEN" in route_set:
        return OffensiveLabels(None, None, "unconfirmed_screen")
    vertical = sum(route in _VERTICAL for route in route_set)
    quick = sum(route in _QUICK for route in route_set)
    ambiguous = sum(route in _AMBIGUOUS for route in route_set)
    if vertical + quick + ambiguous < 2:
        return OffensiveLabels(None, None, "insufficient_routes")
    baseline = "long_pass" if vertical else "short_pass"
    if vertical >= 2 and vertical > quick:
        return OffensiveLabels(baseline, "long_pass", "vertical_concept")
    if quick >= 2 and quick > vertical:
        return OffensiveLabels(baseline, "short_pass", "quick_concept")
    return OffensiveLabels(baseline, None, "ambiguous_depth")
