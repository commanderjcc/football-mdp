"""Label RPOs by what happened after the read, keeping an RPO flag."""

from dataclasses import dataclass
from typing import Literal

from football_transition.mdp_optimized.offensive_actions import bdb_tracking_receiver_depth as tracked
from football_transition.mdp_optimized.offensive_actions.bdb_route_rules import OffensiveAction, RunDirection


@dataclass(frozen=True)
class PostSnapLabel:
    action: OffensiveAction | None
    evidence: str
    run_pass_option: bool
    run_direction: RunDirection | None = None


def label_offensive_action(
    family: Literal["run", "dropback"],
    *,
    run_location: str | None = None,
    screen_charted: bool = False,
    run_pass_option: bool = False,
    mean_depth: float | None = None,
    threshold: float = tracked.LONG_DEPTH_YARDS,
) -> PostSnapLabel:
    """A handoff or keeper takes the run label and a dropback takes the tracked pass label, RPO or not."""
    label = tracked.label_offensive_action(
        family, run_location=run_location, screen_charted=screen_charted, mean_depth=mean_depth, threshold=threshold,
    )
    return PostSnapLabel(label.action, label.evidence, run_pass_option, label.run_direction)
