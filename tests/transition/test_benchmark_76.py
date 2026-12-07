"""Issue 76 benchmark: possession mapping, game-clock arithmetic and conversion labels."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "transition"))
import benchmark_76 as benchmark
import possession_paths as paths

from football_transition.core.rules import GameState
from football_transition.kicking import PuntTransition
from football_transition.transition import Models


def play(order, qtr, qsec, posteam, defteam, play_type, drive, result, transition="KICKOFF",
         yardline=75.0, pos_score=0, def_score=0, **extra):
    return {"game_id": "G", "play_id": float(order), "season": 2025,
            "time_of_day": None, "end_clock_time": None, "order_sequence": float(order), "qtr": qtr, "quarter_seconds_remaining": float(qsec),
            "game_seconds_remaining": float((4 - qtr) * 900 + qsec), "posteam": posteam, "defteam": defteam,
            "play_type": play_type, "fixed_drive": float(drive), "fixed_drive_result": result,
            "drive_start_transition": transition, "yardline_100": yardline, "posteam_score": pos_score,
            "defteam_score": def_score, "home_team": "A", "away_team": "B",
            "total_home_score": extra.pop("home", 0), "total_away_score": extra.pop("away", 0),
            "down": extra.pop("down", np.nan if play_type == "kickoff" else 1), "ydstogo": 10.0,
            **({"yardline_100": 35.0} if play_type == "kickoff" else {}),
            "season_type": "REG", "week": 1, "penalty": extra.pop("penalty", 0), "desc": "",
            "posteam_timeouts_remaining": 3, "defteam_timeouts_remaining": 3, **extra}


def game_pbp(rows):
    return pd.DataFrame(rows)


def test_game_seconds_and_half_boundaries():
    assert paths.game_seconds(1, 900) == 3600
    assert paths.game_seconds(2, 0) == 1800
    assert paths.game_seconds(3, 900) == 1800
    assert paths.game_seconds(4, 12.5) == 12.5
    # The Q3 opening kickoff belongs to the second half; the last Q2 second to the first.
    assert paths.half_of_seconds(paths.game_seconds(3, 900)) == 2
    assert paths.half_of_seconds(paths.game_seconds(2, 1)) == 1
    with pytest.raises(ValueError):
        paths.game_seconds(5, 600)


def test_elapsed_time_spans_a_quarter_break():
    """A drive from Q1 0:40 to a Q2 14:10 start used 40 + 50 seconds, not 900 - 850."""
    a = paths.Possession("A", "B", 75, 1, paths.game_seconds(1, 40), {"A": 0, "B": 0}, "punt")
    b = paths.Possession("B", "A", 80, 2, paths.game_seconds(2, 850), {"A": 0, "B": 0}, "punt")
    path = paths.Path("A", paths.game_seconds(1, 45), {"A": 0, "B": 0}, [a, b], ["punt"], "half_end", {"A": 0, "B": 0})
    out = paths.features(path)
    assert out["elapsed_seed_0"] == 5
    assert out["elapsed_0_1"] == 90


def test_observed_path_follows_kickoff_joins_muffs_and_censors_at_half():
    pbp = game_pbp([
        play(1, 1, 900, "A", "B", "kickoff", 1, "Punt"),
        play(2, 1, 895, "A", "B", "run", 1, "Punt"),
        play(3, 1, 850, "A", "B", "punt", 1, "Punt"),
        # Kicking team A recovers a muff: nflverse opens a new A drive; it continues possession 0.
        play(4, 1, 840, "A", "B", "pass", 2, "Touchdown", transition="MUFFED_PUNT", yardline=20),
        play(5, 1, 830, "A", "B", "kickoff", 3, "Field goal", pos_score=6, home=6),
        play(6, 1, 825, "B", "A", "pass", 3, "Field goal", yardline=70, def_score=7, home=7),
        play(7, 2, 10, "B", "A", "field_goal", 3, "Field goal", yardline=20, def_score=7, home=7, away=3),
        play(8, 3, 900, "B", "A", "kickoff", 4, "Punt", pos_score=3, def_score=7, home=7, away=3),
        play(9, 3, 895, "B", "A", "run", 4, "Punt", pos_score=3, def_score=7, home=7, away=3),
    ])
    games = paths.game_possessions(pbp)
    assert [(p.team, p.result) for p in games["G"]] == [("A", "touchdown"), ("B", "field_goal"), ("B", "punt")]
    halves = paths.half_end_scores(pbp)
    seed = paths.Path("A", 3600.0, {"A": 0, "B": 0})
    observed = paths.observed_path(games["G"], 1.0, seed, halves, "G")
    # Two first-half possessions, then the half ends: the Q3 drive is never counted.
    assert observed.status == "half_end"
    assert [p.team for p in observed.starts] == ["A", "B"]
    assert observed.results == ["touchdown", "field_goal"]
    assert observed.horizon_scores == {"A": 7, "B": 3}
    out = paths.features(observed)
    assert out["start1_same_team"] is False
    assert out["elapsed_0_1"] == 895 - 825
    assert (out["points_for"], out["points_against"]) == (7, 3)
    # Starting from the later kickoff skips the earlier possession.
    later = paths.observed_path(games["G"], 5.0, paths.Path("B", 3530.0, {"A": 7, "B": 0}), halves, "G")
    assert [p.team for p in later.starts] == ["B"]


def test_simulated_path_tracks_kickoffs_clock_and_censoring(monkeypatch):
    """A score leads through a try and kickoff to the opponent; a Q2 end censors the path."""
    drives = iter([
        SimpleNamespace(result="touchdown", detail="touchdown",
                        state=GameState("A", "B", 2, offense_score=6, quarter=1, seconds_remaining=60, phase="try")),
        SimpleNamespace(result="other", detail="end_of_half",
                        state=GameState("B", "A", 40, defense_score=7, quarter=2, seconds_remaining=0,
                                        phase="period_end", resume_phase="scrimmage")),
    ])
    steps = iter([
        GameState("A", "B", 65, offense_score=7, quarter=1, seconds_remaining=60, phase="kickoff"),
        GameState("B", "A", 70, defense_score=7, quarter=1, seconds_remaining=55),
    ])
    monkeypatch.setattr(paths, "simulate_drive", lambda *a, **k: next(drives))
    monkeypatch.setattr(paths, "step", lambda *a, **k: SimpleNamespace(state=next(steps), info={}))
    clock = SimpleNamespace(advance=lambda state, decision, rng: SimpleNamespace(state=state))
    models = SimpleNamespace(clock=clock)
    seed = GameState("A", "B", 75, quarter=1, seconds_remaining=120)
    path, _ = paths.simulate_path(seed, "A", lambda s, r: ("kickoff", "balanced_zone"), None, models,
                                      np.random.default_rng(0), clock_policy=lambda s, r: None,
                                      seed_after_kickoff=True)
    assert path.status == "half_end"
    assert [(p.team, p.transition) for p in path.starts] == [("A", "KICKOFF"), ("B", "KICKOFF")]
    assert path.results == ["touchdown", "other"]
    out = paths.features(path)
    assert out["elapsed_0_1"] == 120 - 55
    assert out["start1_yardline_after_kickoff"] == 70 and out["start1_yardline_no_kickoff"] is None
    assert (out["points_for"], out["points_against"]) == (7, 0)


def test_tries_and_no_play_kickoffs_never_become_possessions_or_seeds():
    """A kick-return TD's two-point try is not a snap; an offsetting-penalty re-kick seeds once."""
    pbp = game_pbp([
        play(1, 1, 900, "A", "B", "kickoff", 1, "Touchdown"),
        # Kick-return TD then a two-point try: down is NaN in nflverse.
        play(2, 1, 888, "A", "B", "run", 1, "Touchdown", yardline=2, down=np.nan, pos_score=6),
        play(3, 1, 888, "B", "A", "kickoff", 2, "Punt", def_score=8, home=8, penalty=np.nan),
        play(4, 1, 888, "B", "A", "kickoff", 2, "Punt", def_score=8, home=8),
        play(5, 1, 880, "B", "A", "run", 2, "Punt", def_score=8, home=8),
        play(6, 1, 820, "B", "A", "punt", 2, "Punt", def_score=8, home=8),
        play(7, 1, 810, "A", "B", "run", 3, "Punt", transition="PUNT", pos_score=8, home=8),
    ])
    games = paths.game_possessions(pbp)
    assert [(p.team, p.drive) for p in games["G"]] == [("B", 2.0), ("A", 3.0)]
    seeds, excluded = paths.kickoff_cohort(pbp, "kickoff")
    assert excluded == {"kick_penalty": 1}
    # The return-TD kick's first possession is the opponent's, after the next kickoff.
    assert [p.team for p in seeds[0]["observed"].starts] == ["B", "A"]
    snap_seeds, snap_excluded = paths.kickoff_cohort(pbp, "first_snap")
    # Kick 1 has no receiving drive of its own, so it cannot borrow kick 4's drive.
    assert snap_excluded == {"kick_penalty": 1, "no_receiving_kickoff_drive": 1}
    assert len(snap_seeds) == 1 and snap_seeds[0]["state"].offense == "B"
    assert snap_seeds[0]["state"].seconds_remaining == 880


def test_compare_paths_scores_each_seed_against_its_own_simulations():
    observed = [{**{k: None for k in benchmark.CONTINUOUS}, **{k: None for k in benchmark.CATEGORICAL},
                 "elapsed_0_1": float(v), "result0": "punt"} for v in (100, 200)]
    sims = [[{**o, "elapsed_0_1": float(v + 10 * j)} for o, v in zip(observed, (90, 260))] for j in range(-2, 3)]
    out = benchmark.compare_paths(observed, sims, [1, 3], np.random.default_rng(0))
    elapsed = out["continuous"]["elapsed_0_1"]
    assert elapsed["pit_seeds"] == 2
    # Seed 0's observation sits above most of its simulations, seed 1's below.
    assert elapsed["by_seed_quarter"]["1"]["observed_mean"] == 100
    assert elapsed["central_80_coverage"] == 0.5
    with pytest.raises(SystemExit):
        benchmark.compare_paths(observed, [sims[0][:1]], [1, 3], np.random.default_rng(0))


def test_variance_split_separates_monte_carlo_from_draw_variation():
    values = [(0, 1.0), (0, 3.0), (1, 5.0), (1, 7.0)]
    out = benchmark.variance_split(values)
    assert out["within_draw"] == 2.0
    assert out["between_draw_means"] == 8.0
    assert out["parameter_component"] == 7.0
    assert benchmark.variance_split([(0, 1.0), (1, 2.0)]) is None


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


def test_simulated_muff_recovery_continues_the_possession(monkeypatch):
    """A kicking-team muff recovery stays one possession, as on the observed side."""
    models = Models.load()
    monkeypatch.setattr(models.punt, "sample", lambda *a, **k: PuntTransition("muff", "kicking", 30))
    calls = []

    def policy(state, rng):
        calls.append(state)
        return ("punt" if len(calls) == 1 else "kneel"), "balanced_zone"

    seed = GameState("A", "B", 70, down=4, yards_to_go=5, quarter=2, seconds_remaining=20)
    path, _ = paths.simulate_path(seed, "A", policy, None, models, np.random.default_rng(0),
                                  seed_after_kickoff=True)
    assert (calls[1].offense, calls[1].down, calls[1].yardline_100) == ("A", 1, 30)
    assert [p.team for p in path.starts] == ["A"]
    assert (path.status, path.results) == ("half_end", ["other"])


def test_punt_return_touchdown_is_a_punt_on_both_sides():
    """nflverse calls a punt-return TD "Opp touchdown"; simulate_drive calls it "punt"."""
    pbp = game_pbp([
        play(1, 1, 900, "A", "B", "run", 1, "Opp touchdown"),
        play(2, 1, 860, "A", "B", "punt", 1, "Opp touchdown"),
        play(3, 1, 850, "A", "B", "run", 2, "Punt", transition="KICKOFF", def_score=7, home=7),
    ])
    assert [p.result for p in paths.game_possessions(pbp)["G"]] == ["punt", "punt"]


def test_pit_never_pins_an_out_of_range_observation_to_zero_or_one():
    sims = np.arange(10.0)
    # Below every simulation: uniform on (0, 1/11), not a point mass at 0; above: (10/11, 1).
    assert benchmark.randomized_pit(-5.0, sims, 0.5) == 0.5 / 11
    assert benchmark.randomized_pit(50.0, sims, 0.5) == 10.5 / 11


def test_physical_snap_count_matches_known_drive_and_constructed_simulation(monkeypatch):
    # Dallas's opening possession, 2025 Week 1 at Philadelphia. The DPI at
    # 11:56 nullified the pass but there was a physical snap. The PAT was a try.
    rows = [
        play(71, 1, 894, "DAL", "PHI", "run", 1, "Touchdown"),
        play(112, 1, 862, "DAL", "PHI", "run", 1, "Touchdown"),
        play(141, 1, 827, "DAL", "PHI", "pass", 1, "Touchdown"),
        play(166, 1, 784, "DAL", "PHI", "run", 1, "Touchdown"),
        play(188, 1, 742, "DAL", "PHI", "pass", 1, "Touchdown"),
        play(213, 1, 716, "DAL", "PHI", "no_play", 1, "Touchdown", penalty=1,
             penalty_type="Defensive Pass Interference"),
        play(247, 1, 712, "DAL", "PHI", "run", 1, "Touchdown"),
        play(270, 1, 712, "DAL", "PHI", "extra_point", 1, "Touchdown", down=np.nan),
    ]
    rows[5]["desc"] = ("(11:56) (No Huddle, Shotgun) 4-D.Prescott pass incomplete short right to "
                       "88-C.Lamb. PENALTY on PHI-8.A.Jackson, Defensive Pass Interference, "
                       "0 yards, enforced at PHI 1 - No Play.")
    observed = paths.game_possessions(game_pbp(rows))["G"][0].timing
    assert observed["plays"] == 7
    assert observed["gap_counts"]["penalty"] == 1

    # Insert a presnap whistle into the constructed drive. It may move the
    # clock but adds no snap. The live foul adds a snap even when accepted.
    opportunities = [
        (894, "run", None), (870, "run", "presnap"), (862, "run", None),
        (827, "short", None), (784, "run", None), (742, "deep", None),
        (716, "short", "live"), (712, "run", None),
    ]
    seed = GameState("DAL", "PHI", 68, seconds_remaining=894)
    action, stage = None, None

    def drive(state, policy, rng, *, kernel, models, clock_policy):
        nonlocal action, stage
        for seconds, action, stage in opportunities:
            snap = replace(state, seconds_remaining=seconds)
            assert policy(snap, rng) == (action, "balanced_zone")
            if models.penalty.sample(snap) is None:
                models.penalty.sample(snap, action)
            models.clock.advance(replace(snap, clock_restart="running"), None, rng)
        return SimpleNamespace(result="touchdown")

    def sample(state, call=None):
        return object() if stage == ("presnap" if call is None else "live") else None

    monkeypatch.setattr(paths, "simulate_drive", drive)
    models = SimpleNamespace(penalty=SimpleNamespace(sample=sample),
                             clock=SimpleNamespace(advance=lambda *args: None))
    _, simulated = paths._measure_drive(seed, lambda *args: (action, "balanced_zone"), None, models, None, None)
    assert simulated["plays"] == observed["plays"]
    assert sum(simulated["gap_counts"].values()) == sum(observed["gap_counts"].values()) == 6
    assert simulated["gap_counts"]["penalty"] == 2


def test_kneel_and_spike_count_but_presnap_penalty_and_tries_do_not():
    rows = [
        play(1, 2, 100, "A", "B", "no_play", 1, "End of half", penalty=1,
             penalty_type="False Start"),
        play(2, 2, 98, "A", "B", "qb_spike", 1, "End of half"),
        play(3, 2, 97, "A", "B", "qb_kneel", 1, "End of half", yardline=41, yards_gained=-1),
        play(4, 2, 96, "A", "B", "run", 1, "End of half", down=np.nan, two_point_attempt=1),
    ]
    possession = paths.game_possessions(game_pbp(rows))["G"][0]
    assert possession.timing["plays"] == 2
    assert possession.timing["gap_counts"] == {"snap": 1}
    assert possession.detail == "end_of_half_in_range"


@pytest.mark.parametrize("missing_restart", [None, np.nan, pd.NA])
def test_clock_components_sum_exactly_overall_and_by_seed_quarter(missing_restart):
    from possession_timing import Opportunity, drive_timing, timing_interval

    def row(start, end, snaps, kickoff=None):
        timing = timing_interval(drive_timing(snaps), start, end, kickoff)
        return {
            **{k: None for k in (*benchmark.CONTINUOUS, *benchmark.CATEGORICAL)},
            "elapsed_0_1": start - end, "timing0": {**timing, "elapsed": start - end},
        }

    observed = [
        row(3050, 3000, [Opportunity(3048, 1, "run", restart="running"), Opportunity(3006, 1, "punt")]),
        row(1790, 1750, [Opportunity(1790, 3, "run", restart="ready"),
                         Opportunity(1760, 3, "pass")], kickoff=1758),
    ]
    simulated = [[
        row(3050, 3020, [Opportunity(3050, 1, "run", penalty=True), Opportunity(3025, 1, "punt")]),
        row(1790, 1770, [Opportunity(1790, 3, "run", restart=missing_restart),
                         Opportunity(1785, 3, "run")]),
    ]]
    comparison = benchmark.compare_paths(observed, simulated, [1, 3], np.random.default_rng(0))
    timing = comparison["timing"]["elapsed_0_1"]
    assert sum(timing["contributions"].values()) == timing["difference"] == -20
    assert timing["difference"] == comparison["continuous"]["elapsed_0_1"]["difference"]
    for quarter in ("1", "3"):
        breakdown = timing["by_seed_quarter"][quarter]
        assert sum(breakdown["contributions"].values()) == breakdown["difference"] == -20
    assert timing["observed"]["special_teams"] == 7
    assert timing["observed"]["other"] == 1
    assert timing["observed"]["before_first_snap"] == 1
    assert timing["observed"]["by_restart"]["running"]["seconds_per_gap"] == 42
    assert timing["observed"]["by_restart"]["ready"]["seconds_per_gap"] == 30
    assert timing["simulated"]["by_restart"]["penalty"]["seconds_per_gap"] == 25
    assert timing["simulated"]["by_restart"]["unknown"]["seconds_per_gap"] == 5


@pytest.mark.parametrize(("result", "yardline", "gain", "detail"), [
    ("Missed field goal", 24, 0, "missed_field_goal"),
    ("Safety", 98, -2, "safety"),
    ("End of half", 43, 1, "end_of_half_in_range"),
    ("End of half", 42, -1, "end_of_half_out_of_range"),
    ("End of half", 42, np.nan, "end_of_half_unknown_range"),
])
def test_observed_other_endings_use_postplay_position(result, yardline, gain, detail):
    rows = [play(1, 2, 20, "A", "B", "run", 1, result, yardline=yardline, yards_gained=gain)]
    assert paths.game_possessions(game_pbp(rows))["G"][0].detail == detail



def test_half_ending_after_grounding_uses_the_enforced_spot():
    # Atlanta's last first-half possession at San Francisco in 2025 Week 7 ended at
    # the SF 35 after 13 yards of grounding enforcement from the SF 22.
    grounding = {"penalty": 1, "penalty_type": "Intentional Grounding", "penalty_team": "ATL",
                 "penalty_yards": 13, "yards_gained": 0}
    in_range = play(1, 2, 17, "ATL", "SF", "pass", 1, "End of half", yardline=22, **grounding)
    lost_range = play(2, 2, 17, "ATL", "SF", "pass", 2, "End of half", yardline=31, **grounding)
    possessions = paths.game_possessions(game_pbp([in_range, lost_range]))["G"]
    assert [p.detail for p in possessions] == ["end_of_half_in_range", "end_of_half_out_of_range"]
