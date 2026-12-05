"""Physical snaps, elapsed-clock accounting and finer endings for benchmark #76."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from football_transition.transition.special_teams import FIELD_GOAL_DISTANCE_ADD

RESTART_TYPES = ("running", "ready", "snap")
GAP_TYPES = (*RESTART_TYPES, "penalty", "period_boundary", "unknown")
TAIL_TYPES = ("special_teams", "other")
KICK_SNAPS = {"punt", "field_goal"}
OTHER_ENDINGS = (
    "end_of_half_in_range", "end_of_half_out_of_range", "end_of_half_unknown_range",
    "missed_field_goal", "safety", "other",
)
FG_RANGE_YARDS = 60


def half_ending(yardline_100):
    if yardline_100 is None or not 0 <= yardline_100 <= 100:
        return "end_of_half_unknown_range"
    if yardline_100 + FIELD_GOAL_DISTANCE_ADD <= FG_RANGE_YARDS:
        return "end_of_half_in_range"
    return "end_of_half_out_of_range"


@dataclass
class Opportunity:
    seconds: float
    quarter: int
    action: str
    snapped: bool = True
    penalty: bool = False
    restart: str | None = None


def drive_timing(events: list[Opportunity]) -> dict:
    snaps = [event for event in events if event.snapped]
    counts, seconds = Counter(), Counter()
    previous = None
    penalty = False
    for event in events:
        if event.snapped:
            if previous is not None:
                restart = previous.restart
                if not isinstance(restart, str) or restart not in RESTART_TYPES:
                    restart = "unknown"
                kind = (
                    "penalty" if penalty else "period_boundary" if previous.quarter != event.quarter
                    else restart
                )
                counts[kind] += 1
                seconds[kind] += Fraction(previous.seconds) - Fraction(event.seconds)
            previous, penalty = event, event.penalty
        else:
            penalty |= event.penalty
    return {"plays": len(snaps), "gap_counts": dict(counts), "gap_seconds": dict(seconds),
            "first": snaps[0].seconds if snaps else None, "last": snaps[-1] if snaps else None}


def timing_interval(timing, start, end, kickoff):
    """Account for every second from the benchmark start to the next start."""
    start, end = Fraction(start), Fraction(end)
    last = timing["last"]
    if last is None:
        return {**timing, "before_first_snap": start - end, "special_teams": 0, "other": 0}
    tail = Fraction(last.seconds) - end
    # The special-teams interval starts at the terminating kick snap or later free kick.
    special = tail if last.action in KICK_SNAPS else 0 if kickoff is None else Fraction(kickoff) - end
    return {**timing, "before_first_snap": start - Fraction(timing["first"]),
            "special_teams": special, "other": tail - special}


def _side_timing(rows):
    n = len(rows)
    if not n:
        return None
    counts = {key: sum(row["gap_counts"].get(key, 0) for row in rows) for key in GAP_TYPES}
    seconds = {key: sum((Fraction(row["gap_seconds"].get(key, 0)) for row in rows), Fraction()) for key in GAP_TYPES}
    gaps = sum(counts.values())
    return {
        "n": n,
        "plays_per_possession": Fraction(sum(row["plays"] for row in rows), n),
        "gaps_per_possession": Fraction(gaps, n),
        "seconds_per_gap": sum(seconds.values()) / gaps if gaps else Fraction(),
        "by_restart": {key: {
            "gaps": counts[key],
            "seconds_per_gap": seconds[key] / counts[key] if counts[key] else None,
            "seconds_per_all_gaps": seconds[key] / gaps if gaps else Fraction(),
        } for key in GAP_TYPES},
        **{key: sum((Fraction(row[key]) for row in rows), Fraction()) / n
           for key in ("before_first_snap", *TAIL_TYPES)},
        "elapsed": sum((Fraction(row["elapsed"]) for row in rows), Fraction()) / n,
    }


def decompose(observed, simulated):
    """Exact rational accounting before conversion to JSON numbers."""
    obs, sim = _side_timing(observed), _side_timing(simulated)
    out = {"observed": obs, "simulated": sim}
    if obs is None or sim is None:
        return out
    # Midpoint decomposition of the product gaps/possession × seconds/gap.
    mean_gaps = (obs["gaps_per_possession"] + sim["gaps_per_possession"]) / 2
    mean_time = (obs["seconds_per_gap"] + sim["seconds_per_gap"]) / 2
    contributions = {
        "drive_length": (sim["gaps_per_possession"] - obs["gaps_per_possession"]) * mean_time,
        **{key: mean_gaps * (sim["by_restart"][key]["seconds_per_all_gaps"]
                             - obs["by_restart"][key]["seconds_per_all_gaps"]) for key in GAP_TYPES},
        **{key: sim[key] - obs[key] for key in ("before_first_snap", *TAIL_TYPES)},
    }
    difference = sim["elapsed"] - obs["elapsed"]
    if sum(contributions.values()) != difference:
        raise ValueError("possession timing does not reconcile to elapsed game clock")
    return {**out, "difference": difference, "contributions": contributions}


def comparison_diagnostics(observed, simulated, quarters):
    out = {"timing": {}, "other_endings": {}}
    for i in range(2):
        key = f"elapsed_{i}_{i + 1}"
        obs = [(q, row[f"timing{i}"]) for row, q in zip(observed, quarters) if row.get(f"timing{i}") is not None]
        sim = [(q, row[f"timing{i}"]) for job in simulated for row, q in zip(job, quarters)
               if row.get(f"timing{i}") is not None]
        if obs or sim:
            out["timing"][key] = {
                **decompose([row for _, row in obs], [row for _, row in sim]),
                "by_seed_quarter": {str(q): decompose([row for qq, row in obs if qq == q],
                                                     [row for qq, row in sim if qq == q])
                                    for q in range(1, 5)},
            }
        out["other_endings"][f"result{i}"] = {
            "observed": _ending_rates(observed, i),
            "simulated": _ending_rates((row for job in simulated for row in job), i),
        }
    return out


def _ending_rates(rows, i):
    counts = Counter()
    n = 0
    for row in rows:
        n += 1
        if row[f"result{i}"] == "other":
            detail = row.get(f"detail{i}")
            counts[detail if detail in OTHER_ENDINGS else "other"] += 1
    return {"paths": n, "other": sum(counts.values()),
            "categories": {key: {"count": counts[key], "share_of_paths": counts[key] / n} for key in OTHER_ENDINGS}}
