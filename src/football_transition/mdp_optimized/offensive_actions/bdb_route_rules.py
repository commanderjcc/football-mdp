"""Retrospective evidence for the four reduced offensive actions."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, get_args

OffensiveAction = Literal["run", "screen", "short_pass", "long_pass"]
OFFENSIVE_ACTIONS: tuple[OffensiveAction, ...] = get_args(OffensiveAction)
RunDirection = Literal["interior", "outside"]

_RUN_LOCATIONS: dict[str, RunDirection] = {
    "INSIDE_LEFT": "interior",
    "INSIDE_RIGHT": "interior",
    "OUTSIDE_LEFT": "outside",
    "OUTSIDE_RIGHT": "outside",
}
_VERTICAL = {"CORNER", "GO", "POST", "WHEEL"}
_QUICK = {"ANGLE", "FLAT", "HITCH", "SLANT"}
_AMBIGUOUS = {"CROSS", "IN", "OUT"}


@dataclass(frozen=True)
class OffensiveLabels:
    baseline: OffensiveAction | None
    concept: OffensiveAction | None
    evidence: str
    run_direction: RunDirection | None = None


def charted_run_direction(run_location: str | None) -> RunDirection | None:
    """Return research-only direction from BDB run-location charting."""
    return _RUN_LOCATIONS.get(run_location) if isinstance(run_location, str) else None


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
    if family == "run":
        direction = charted_run_direction(run_location)
        if run_pass_option:
            return OffensiveLabels(None, None, "conditional_call", direction)
        evidence = "charted_run_location" if direction else "missing_run_location"
        return OffensiveLabels("run", "run", evidence, direction)
    if run_pass_option:
        return OffensiveLabels(None, None, "conditional_call")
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
