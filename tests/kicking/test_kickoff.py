from datetime import date

import numpy as np
import pandas as pd
import pytest

from football_transition.kicking import KickoffEndpoint, KickoffModel
from football_transition.kicking.kickoff import historical_rate, history_key, support
from football_transition.kicking.train_kickoff import COLUMNS, add_history, prepare_kickoffs
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather


def raw_game(**kick_changes):
    kick = dict.fromkeys(COLUMNS, None)
    kick.update(season=2024, week=1, game_date="2024-09-01", game_id="game", play_id=10,
                play_type="kickoff", play_deleted=0, desc="kicks onside", kickoff_attempt=1,
                yardline_100=35., posteam="R", defteam="K", qtr=1, penalty=0,
                touchback=0, touchdown=0, safety=0, kicker_player_id="kicker", roof="dome", order_sequence=1, timeout=0)
    kick.update(kick_changes)
    nxt = dict.fromkeys(COLUMNS, None)
    nxt.update(game_id="game", play_id=20, play_type="run", down=1, posteam="K", qtr=1,
               yardline_100=54., order_sequence=2, timeout=0)
    return pd.DataFrame([nxt, kick])  # Labels must not depend on input order.


def test_receiving_perspective_and_onside_recovery():
    frame, audit = prepare_kickoffs(raw_game())
    row = frame.iloc[0]
    assert support(row.rules)[row.label] == KickoffEndpoint("possession", "kicking", 54)
    assert row.kick_from_own_yard == 35
    assert row.kind == "onside" and row.success == 1
    assert audit["included"] == 1
    # Recovery alone must never be used as evidence that a standard kick was onside.
    frame, _ = prepare_kickoffs(raw_game(desc="kicks 65 yards"))
    assert frame.iloc[0].kind == "standard"


@pytest.mark.parametrize("spot", [70, 80])
def test_dynamic_touchback_uses_actual_spot(spot):
    raw = raw_game(touchback=1, desc="kicks, Touchback")
    raw.loc[raw.play_id == 20, ["posteam", "yardline_100"]] = ["R", spot]
    frame, _ = prepare_kickoffs(raw)
    assert support("dynamic_2024")[frame.iloc[0].label] == KickoffEndpoint("touchback", "receiving", spot)


def test_scoring_and_safety_kick_touchback():
    frame, _ = prepare_kickoffs(raw_game(touchdown=1, td_team="R"))
    assert support("dynamic_2024")[frame.iloc[0].label] == KickoffEndpoint("touchdown", None, None, -6)
    raw = raw_game(season=2023, touchback=1, yardline_100=20)
    raw.loc[raw.play_id == 20, ["posteam", "yardline_100"]] = ["R", 80]
    frame, _ = prepare_kickoffs(raw)
    assert support("traditional")[frame.iloc[0].label].yardline_100 == 80


@pytest.mark.parametrize("change", ["penalty", "no_play", "half", "intervening_kick", "missing"])
def test_unresolved_or_penalized_kicks_do_not_acquire_later_endpoint(change):
    raw = raw_game(qtr=2)
    if change == "penalty":
        raw.loc[raw.play_id == 10, "penalty"] = 1
    elif change == "no_play":
        raw.loc[raw.play_id == 10, "play_type"] = "no_play"
    elif change == "half":
        raw.loc[raw.play_id == 20, "qtr"] = 3
    elif change == "missing":
        raw.loc[raw.play_id == 20, "yardline_100"] = np.nan
    else:
        extra = raw.loc[raw.play_id == 10].copy()
        extra["play_id"] = 15
        extra["order_sequence"] = 1.5
        extra["kickoff_attempt"] = 0
        raw = pd.concat([raw, extra], ignore_index=True)
    frame, audit = prepare_kickoffs(raw)
    assert frame.empty and sum(audit["excluded"].values()) == 1


def test_same_day_and_frozen_history_cannot_see_results():
    frame = pd.DataFrame([
        {"game_date": date(2024, 1, 1), "game_id": "a", "play_id": 1, "kind": "onside",
             "rules": "dynamic_2024", "kicker": "k", "success": 1},
        {"game_date": date(2024, 1, 1), "game_id": "b", "play_id": 2, "kind": "onside",
             "rules": "dynamic_2024", "kicker": "k", "success": 1},
        {"game_date": date(2024, 1, 2), "game_id": "c", "play_id": 3, "kind": "onside",
             "rules": "dynamic_2024", "kicker": "k", "success": 0},
    ])
    encoded, counts = add_history(frame)
    assert encoded.historical_rate.tolist() == [.1, .1, historical_rate("onside", [2, 2])]
    frozen, after = add_history(frame, counts, update=False)
    assert after == counts
    assert len(set(frozen.historical_rate)) == 1
    assert counts[history_key("onside", "dynamic_2024", "k")] == [3, 2]


def test_packaged_law_sampling_and_input_guards():
    model = KickoffModel.load()
    kwargs = {"kick_type": "standard", "rules": "dynamic_2024", "kick_from_own_yard": 35,
                  "game_date": date(2025, 9, 1)}
    probabilities = model.probabilities(**kwargs)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert all(np.isfinite(p) and p > 0 for p in probabilities.values())
    assert model.sample(rng=np.random.default_rng(7), **kwargs) in probabilities
    assert model.sample(rng=np.random.default_rng(7), **kwargs) == model.sample(
        rng=np.random.default_rng(7), **kwargs)
    sheltered = model.probabilities(**kwargs, weather=GameWeather("sheltered", wind_mph=100))
    assert sheltered == model.probabilities(**kwargs, weather=GameWeather("sheltered", wind_mph=0))
    windy = model.probabilities(**kwargs, weather=GameWeather("exposed", wind_mph=40))
    assert windy != probabilities
    assert model.probabilities(**{**kwargs, "kick_from_own_yard": 20}) != probabilities
    key = next(k for k in model.histories if k.startswith("standard|dynamic_2024|"))
    assert model.probabilities(**kwargs, intended_kicker_id=key.split("|")[2]) != probabilities
    assert model.probabilities(**kwargs, intended_kicker_id="unknown") == probabilities
    onside = model.probabilities(**{**kwargs, "kick_type": "onside"})
    assert sum(p for e, p in onside.items() if e.possession == "kicking") > sum(
        p for e, p in probabilities.items() if e.possession == "kicking")
    for change in ({"kick_type": "fake"}, {"rules": "dynamic_2025"}, {"kick_from_own_yard": np.nan},
                   {"game_date": model.history_through}):
        with pytest.raises(ValueError):
            model.probabilities(**{**kwargs, **change})


def test_archived_chicago_green_bay_corrected_sequence():
    # nflverse 2024_18_CHI_GB: kick 4036 precedes nullified snap 3985,
    # whose pre-snap line is the endpoint before the subsequent penalty.
    raw = raw_game(desc="kicks 65 yards", play_id=4036, order_sequence=3952)
    raw.loc[raw.play_id == 20, ["play_id", "order_sequence", "play_type", "posteam",
                              "yardline_100"]] = [3985, 3985, "no_play", "R", 80]
    later = raw.loc[raw.play_id == 3985].copy()
    later[["play_id", "order_sequence", "yardline_100", "play_type"]] = [4082, 4082, 50, "run"]
    frame, audit = prepare_kickoffs(pd.concat([later, raw], ignore_index=True))
    assert support("dynamic_2024")[frame.iloc[0].label] == KickoffEndpoint("possession", "receiving", 80)
    assert audit["chronology"]["positions_different_from_play_id_sort"] > 0


def test_administrative_timeout_does_not_block_endpoint():
    raw = raw_game()
    timeout = raw.loc[raw.play_id == 10].copy()
    timeout[["play_id", "order_sequence", "play_type", "kickoff_attempt", "yardline_100",
             "down", "timeout"]] = [15, 1.5, "no_play", 0, np.nan, np.nan, 1]
    frame, audit = prepare_kickoffs(pd.concat([raw, timeout], ignore_index=True))
    assert audit["included"] == 1
    assert support("dynamic_2024")[frame.iloc[0].label] == KickoffEndpoint("possession", "kicking", 54)
