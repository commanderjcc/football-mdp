import pandas as pd

from football_transition.penalty.labels import COLUMNS, label_opportunities


def test_scrimmage_labels_preserve_declines_and_separate_nullified_snaps():
    base = dict.fromkeys(COLUMNS)
    base.update(
        season=2024, game_id="game", play_type="no_play", qtr=1, down=2, ydstogo=5, yardline_100=30,
        posteam="BUF", defteam="KC", home_team="BUF",
    )
    examples = [
        {"desc": "(3:00) PENALTY on BUF-90-A.A, False Start, 5 yards, enforced at KC 30 - No Play."},
        {"desc": "(2:40) 17-J.Allen pass incomplete deep left. PENALTY on BUF, Offensive Holding, 10 yards."},
        {"play_type": "run", "desc": "(2:30) 4-J.Cook right end for 4 yards. Penalty on KC, Defensive Offside, declined."},
        {"play_type": "run", "desc": "(2:20) 4-J.Cook right end for 4 yards. PENALTY on BUF, Taunting, "
                                  "15 yards, enforced between downs."},
        {"desc": "(2:10) (Punt formation) PENALTY on BUF, Delay of Game, 5 yards."},
        {"desc": "(2:00) 4-J.Cook right end. Penalty on KC, Defensive Holding, offsetting."},
        {"play_type": "pass", "desc": "(1:50) 17-J.Allen sacked at KC 38."},
    ]
    frame, audit = label_opportunities(pd.DataFrame(
        [dict(base, play_id=i, **example) for i, example in enumerate(examples)]
    ))
    assert audit["opportunities"] == 6
    assert audit["clean"] == 5
    assert audit["status"]["offsetting"] == 1
    assert frame.family.tolist() == [
        "offense_presnap_5", "offense_holding_10", "defense_live_5_no_first",
        "offense_personal_15_dead_ball", "none",
    ]
    assert frame.call.tolist() == ["unknown", "long_pass", "run", "run", "unknown"]
    assert frame.declined_only.sum() == 1
