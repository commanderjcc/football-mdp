"""The benchmark must carry state across a score and restart."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "transition"))
import benchmark_76 as benchmark

from football_transition.core.rules import GameState


def test_rollout_carries_score_clock_and_timeouts(monkeypatch):
    states = iter([
        {"phase": "try", "offense_score": 6, "seconds_remaining": 850, "offense_timeouts": 2},
        {"phase": "kickoff", "offense_score": 7},
        {"phase": "scrimmage", "offense": "B", "defense": "A", "offense_score": 0, "defense_score": 7,
             "offense_timeouts": 3, "defense_timeouts": 2, "yardline_100": 75, "seconds_remaining": 845},
        {"phase": "scrimmage", "offense": "A", "defense": "B", "offense_score": 7, "defense_score": 0,
             "offense_timeouts": 2, "defense_timeouts": 3, "yardline_100": 65, "seconds_remaining": 800},
    ])

    def fake_step(state, *args, **kwargs):
        return SimpleNamespace(state=replace(state, **next(states)), info={})

    monkeypatch.setattr(benchmark, "step", fake_step)
    monkeypatch.setattr(benchmark, "EmpiricalClockPolicy", lambda clock: lambda state, rng: None)
    clock = SimpleNamespace(advance=lambda state, decision, rng: SimpleNamespace(state=state))
    state = GameState("A", "B", 75)
    starts, flags, status = benchmark.rollout(state, lambda state, rng: ("run", "balanced_zone"),
                                               None, SimpleNamespace(clock=clock), np.random.default_rng(1))
    assert status == "two_possessions_complete"
    assert flags == {}
    assert [start["team"] for start in starts] == ["A", "B", "A"]
    assert starts[1]["scores"] == {"A": 7, "B": 0}
    assert starts[1]["timeouts"] == {"A": 2, "B": 3}
    assert starts[2]["seconds"] == 800


def test_defensive_touchdown_is_not_a_conversion():
    defensive_td = SimpleNamespace(first_down=1, touchdown=1, td_team="B", posteam="A")
    offensive_td = SimpleNamespace(first_down=0, touchdown=1, td_team="A", posteam="A")
    assert not benchmark.observed_conversion(defensive_td)
    assert benchmark.observed_conversion(offensive_td)


def test_simulated_conversion_excludes_safety_and_accepts_period_end_first_down():
    before = GameState("A", "B", 90, down=4, yards_to_go=1)
    safety = replace(before, phase="free_kick", down=1)
    first_down = replace(before, phase="period_end", resume_phase="scrimmage", down=1, seconds_remaining=0)
    assert not benchmark.simulated_conversion(before, safety)
    assert benchmark.simulated_conversion(before, first_down)
