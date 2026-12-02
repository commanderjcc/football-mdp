"""Interior/outside runs from the designed PFF run concept instead of where the runner went."""

from football_transition.mdp_optimized.offensive_actions.bdb_route_rules import OffensiveAction

# Declared from run-game semantics before holdout scoring. MAN and PULL LEAD name a blocking scheme without a fixed
# point of attack, so they stay unknown with UNDEFINED.
RUN_CONCEPTS: dict[str, OffensiveAction] = {
    "INSIDE ZONE": "interior_run",
    "POWER": "interior_run",
    "COUNTER": "interior_run",
    "TRAP": "interior_run",
    "DRAW": "interior_run",
    "SNEAK": "interior_run",
    "FB RUN": "interior_run",
    "OUTSIDE ZONE": "outside_run",
    "TRICK": "outside_run",
}


def label_run_concept(concept: str | None) -> OffensiveAction | None:
    return RUN_CONCEPTS.get(concept) if isinstance(concept, str) else None
