"""Research-only interior/outside design from the PFF run concept."""

from football_transition.mdp_optimized.offensive_actions.bdb_route_rules import RunDirection

# Declared from run-game semantics before holdout scoring. MAN and PULL LEAD name a blocking scheme without a fixed
# point of attack, so they stay unknown with UNDEFINED.
RUN_CONCEPTS: dict[str, RunDirection] = {
    "INSIDE ZONE": "interior",
    "POWER": "interior",
    "COUNTER": "interior",
    "TRAP": "interior",
    "DRAW": "interior",
    "SNEAK": "interior",
    "FB RUN": "interior",
    "OUTSIDE ZONE": "outside",
    "TRICK": "outside",
}


def label_run_concept(concept: str | None) -> RunDirection | None:
    return RUN_CONCEPTS.get(concept) if isinstance(concept, str) else None
