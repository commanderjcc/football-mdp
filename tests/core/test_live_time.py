import numpy as np
import pandas as pd
import pytest

from football_transition.core.live_time import STATUS_ORDER, live_time_labels

FLAGS = ('fumble', 'penalty', 'replay_or_challenge', 'play_deleted', 'aborted_play', 'incomplete_pass', 'interception',
         'fumble_lost', 'touchdown', 'safety', 'out_of_bounds', 'fumble_out_of_bounds', 'fourth_down_failed',
         'two_point_attempt', 'timeout')


def stamp(seconds):
    if seconds is None:
        return None
    return (pd.Timestamp('2024-09-08T17:00:00Z') + pd.Timedelta(seconds=seconds)).isoformat().replace('+00:00', 'Z')


def frame(rows):
    """rows: dicts with play_type, start, end (seconds after 17:00Z or None), clock, plus optional flags."""
    records = []
    for i, row in enumerate(rows):
        record = {'game_id': row.get('game_id', 'g'), 'season': 2024, 'play_id': float(10 * (i + 1)),
                  'order_sequence': float(i + 1), 'qtr': row.get('qtr', 1),
                  'quarter_seconds_remaining': row.get('clock', 600), 'play_type': row.get('play_type', 'run'),
                  'desc': row.get('desc', ''), 'time_of_day': stamp(row.get('start', 10 * i)),
                  'end_clock_time': stamp(row.get('end', 10 * i + 5)), 'field_goal_result': row.get('fg'),
                  'timeout_team': row.get('timeout_team'), 'penalty_type': row.get('penalty_type')}
        for flag in FLAGS:
            record[flag] = row.get(flag, 0)
        records.append(record)
    return pd.DataFrame(records)


def label(rows):
    return live_time_labels(frame(rows)).set_index('play_id')


def test_live_seconds_from_timestamps_on_running_and_stopping_plays():
    out = label([{'start': 0, 'end': 4.533}, {'start': 40, 'end': 45.1, 'incomplete_pass': 1, 'play_type': 'pass'}])
    assert out.live_seconds.tolist() == pytest.approx([4.533, 5.1])
    assert out.live_label_status.tolist() == ['ok', 'ok']
    assert out.clock_restart.tolist() == ['running', 'snap']
    assert out.clock_running_at_dead.tolist() == [True, False]


def test_game_clock_capped_at_time_left_and_zero_on_tries():
    out = label([{'clock': 3, 'start': 0, 'end': 6.0, 'touchdown': 1, 'play_type': 'pass'},
                 {'clock': 0, 'play_type': 'extra_point', 'start': 30, 'end': 31.5}])
    assert out.live_seconds.iloc[0] == pytest.approx(6.0)
    assert out.game_clock_seconds.tolist() == [3.0, 0.0]
    assert out.live_label_status.tolist() == ['ok', 'try']
    assert np.isnan(out.live_seconds.iloc[1])


@pytest.mark.parametrize('row, status', [
    ({'end': None}, 'missing_timestamp'),
    ({'start': 10, 'end': 10}, 'nonpositive_duration'),
    ({'start': 0, 'end': 45}, 'implausible_duration'),
    ({'penalty': 1}, 'penalty'),
    ({'desc': 'Kansas City challenged the pass completion ruling'}, 'replay_review'),
    ({'play_deleted': 1}, 'deleted_or_aborted'),
    ({'play_type': 'kickoff'}, 'kickoff'),
    ({'play_type': 'no_play'}, 'not_a_snap'),
])
def test_exclusion_statuses(row, status):
    out = label([row])
    assert out.live_label_status.iloc[0] == status
    assert np.isnan(out.live_seconds.iloc[0])
    assert [s for s, _ in STATUS_ORDER].index(status) < len(STATUS_ORDER) - 1


def test_status_precedence_reports_first_reason():
    out = label([{'penalty': 1, 'replay_or_challenge': 1, 'end': None}])
    assert out.live_label_status.iloc[0] == 'penalty'


def test_invalid_duration_does_not_place_dead_ball_near_boundary():
    out = label([{'qtr': 4, 'clock': 305, 'start': 50, 'end': 8, 'out_of_bounds': 1}])
    assert out.live_label_status.iloc[0] == 'nonpositive_duration'
    assert out.clock_stop_reason.iloc[0] == 'unknown_dead_ball_clock'


def test_midnight_crossing_uses_full_timestamp():
    raw = frame([{}])
    raw.loc[0, 'time_of_day'] = '2024-09-08T23:59:58.100Z'
    raw.loc[0, 'end_clock_time'] = '2024-09-09T00:00:03.200Z'
    assert live_time_labels(raw).live_seconds.iloc[0] == pytest.approx(5.1)


@pytest.mark.parametrize('qtr, clock, live, restart, reason', [
    (1, 600, 5, 'ready', 'out_of_bounds_restart_on_ready'),
    (2, 125, 4, 'ready', 'out_of_bounds_restart_on_ready'),
    (2, 124, 5, 'snap', 'two_minute_warning'),
    (2, 110, 5, 'snap', 'out_of_bounds_in_window'),
    (3, 100, 5, 'ready', 'out_of_bounds_restart_on_ready'),
    (4, 305, 6, 'snap', 'out_of_bounds_in_window'),
    (4, 400, 6, 'ready', 'out_of_bounds_restart_on_ready'),
    (5, 290, 6, 'snap', 'out_of_bounds_in_window'),
])
def test_out_of_bounds_windows_use_dead_ball_clock(qtr, clock, live, restart, reason):
    out = label([{'qtr': qtr, 'clock': clock, 'start': 0, 'end': live, 'out_of_bounds': 1}])
    assert out.clock_restart.iloc[0] == restart
    assert out.clock_stop_reason.iloc[0] == reason
    assert not out.clock_running_at_dead.iloc[0]


@pytest.mark.parametrize('row, reason', [
    ({'touchdown': 1}, 'score'),
    ({'play_type': 'field_goal', 'fg': 'made'}, 'score'),
    ({'play_type': 'field_goal', 'fg': 'missed'}, 'change_of_possession'),
    ({'interception': 1, 'play_type': 'pass'}, 'change_of_possession'),
    ({'fumble_lost': 1}, 'change_of_possession'),
    ({'fourth_down_failed': 1}, 'change_of_possession'),
    ({'play_type': 'punt'}, 'change_of_possession'),
    ({'play_type': 'kickoff'}, 'kickoff'),
    ({'play_type': 'qb_spike'}, 'incomplete_pass'),
    ({'clock': 3, 'start': 0, 'end': 5}, 'period_expired'),
    ({'qtr': 4, 'clock': 122, 'start': 0, 'end': 4}, 'two_minute_warning'),
])
def test_clock_stopping_outcomes(row, reason):
    out = label([row])
    assert out.clock_stop_reason.iloc[0] == reason
    assert out.clock_restart.iloc[0] == 'snap'
    assert not out.clock_running_at_dead.iloc[0]


def test_fumble_out_of_bounds_restarts_on_ready_inside_window():
    out = label([{'qtr': 4, 'clock': 100, 'start': 0, 'end': 5, 'fumble': 1, 'fumble_out_of_bounds': 1,
                  'out_of_bounds': 1}])
    assert out.clock_restart.iloc[0] == 'ready'
    assert out.clock_stop_reason.iloc[0] == 'fumble_out_of_bounds_restart_on_ready'
    assert not out.clock_running_at_dead.iloc[0]


@pytest.mark.parametrize('qtr, clock, restart', [(2, 200, 'ready'), (2, 100, 'snap'), (4, 320, None)])
def test_missing_duration_out_of_bounds_unknown_only_near_window_edge(qtr, clock, restart):
    out = label([{'qtr': qtr, 'clock': clock, 'end': None, 'out_of_bounds': 1}])
    assert out.clock_restart.iloc[0] == restart


def test_running_kneel_and_unknown_penalty_or_missing_duration_near_boundaries():
    out = label([{'play_type': 'qb_kneel', 'clock': 700},
                 {'penalty': 1},
                 {'qtr': 2, 'clock': 130, 'end': None}])
    assert out.clock_restart.iloc[0] == 'running'
    assert out.clock_running_at_dead.iloc[0]
    assert pd.isna(out.clock_restart.iloc[1]) and pd.isna(out.clock_running_at_dead.iloc[1])
    assert out.clock_stop_reason.iloc[2] == 'unknown_dead_ball_clock'
    assert pd.isna(out.clock_running_at_dead.iloc[2])


def test_missing_duration_far_from_boundaries_still_gets_rule_flag():
    out = label([{'clock': 700, 'end': None}, {'clock': 700, 'end': None, 'incomplete_pass': 1}])
    assert out.clock_restart.tolist() == ['running', 'snap']


def test_timeout_before_from_timeout_rows_and_challenge_on_previous_play():
    out = label([
        {'clock': 300},
        {'play_type': 'no_play', 'desc': 'Timeout #1 by KC at 04:52.', 'timeout': 1, 'timeout_team': 'KC',
         'clock': 292},
        {'clock': 292, 'desc': 'KC challenged the ruling. (Timeout #2.)', 'timeout': 1, 'timeout_team': 'KC'},
        {'clock': 270},
        {'clock': 240},
        {'play_type': 'no_play', 'desc': 'Timeout #1 by BUF at 03:55.', 'timeout': 1, 'timeout_team': 'BUF',
         'clock': 235},
        {'play_type': 'no_play', 'desc': 'Timeout #3 by KC at 03:55.', 'timeout': 1, 'timeout_team': 'KC',
         'clock': 235},
        {'clock': 235},
    ])
    assert out.timeout_before.tolist() == [False, False, True, True, False, False, False, True]
    assert out.timeout_after_play.tolist() == [False, False, True, False, False, False, False, False]
    assert out.timeout_before_team.iloc[-1] == 'BUF,KC'
    assert out.live_label_status.iloc[1] == 'not_a_snap'


def test_timeout_before_does_not_cross_quarters():
    out = label([
        {'clock': 5},
        {'play_type': 'no_play', 'desc': 'Timeout #1 by KC at 00:02.', 'timeout': 1, 'timeout_team': 'KC',
         'clock': 2},
        {'qtr': 2, 'clock': 900},
    ])
    assert not out.timeout_before.any()


def test_timeout_before_does_not_cross_games():
    # Game g's trailing timeout targets play record 2; game h's second record must not match it.
    out = label([
        {'clock': 30},
        {'play_type': 'no_play', 'desc': 'Timeout #1 by KC at 00:25.', 'timeout': 1, 'timeout_team': 'KC',
         'clock': 25},
        {'game_id': 'h', 'clock': 900},
        {'game_id': 'h', 'clock': 880},
    ])
    assert not out.timeout_before.any()


def test_challenge_timeout_on_no_play_penalty_record_counts_after_it():
    out = label([
        {'clock': 300},
        {'play_type': 'no_play', 'penalty': 1, 'timeout': 1, 'timeout_team': 'BAL',
         'desc': 'PENALTY on KC, Holding, No Play. Baltimore challenged the ruling. (Timeout #1.)'},
        {'clock': 280},
    ])
    assert out.timeout_after_play.tolist() == [False, True, False]
    assert out.timeout_before.tolist() == [False, False, True]


def test_timeout_before_try_and_kickoff():
    out = label([
        {'touchdown': 1, 'clock': 100},
        {'play_type': 'no_play', 'desc': 'Timeout #2 by KC at 01:35.', 'timeout': 1, 'timeout_team': 'KC',
         'clock': 95},
        {'play_type': 'extra_point', 'clock': 95},
        {'play_type': 'no_play', 'desc': 'Timeout #1 by BUF at 01:35.', 'timeout': 1, 'timeout_team': 'BUF',
         'clock': 95},
        {'play_type': 'kickoff', 'clock': 95},
    ])
    assert out.timeout_before.tolist() == [False, False, True, False, True]


def test_timeout_before_carries_through_pre_snap_fouls_to_the_punt():
    out = label([
        {'clock': 300},
        {'play_type': 'no_play', 'desc': 'Timeout #1 by KC at 04:52.', 'timeout': 1, 'timeout_team': 'KC'},
        {'play_type': 'no_play', 'penalty_type': 'False Start', 'penalty': 1},
        {'play_type': 'no_play', 'desc': 'PENALTY on BUF, Encroachment', 'penalty': 1},
        {'play_type': 'punt', 'clock': 280},
        {'clock': 270},
    ])
    assert out.timeout_before.tolist() == [False, False, False, False, True, False]
    assert out.timeout_before_team.iloc[4] == 'KC'
    assert out.timeout_before_team[~out.timeout_before].isna().all()


def test_timeout_before_reaches_field_goal_after_dead_ball_roughness():
    raw = frame([
        {'qtr': 2, 'clock': 2, 'play_type': 'no_play', 'desc': 'Timeout #3 by DET at 00:02.',
         'timeout': 1, 'timeout_team': 'DET', 'end': None},
        {'qtr': 2, 'clock': 2, 'play_type': 'no_play', 'penalty': 1, 'penalty_type': 'Unnecessary Roughness',
         'desc': '(:02) (Field Goal formation) PENALTY on GB-29-R.Douglas, Unnecessary Roughness, '
                 '15 yards, enforced at GB 30 - No Play.', 'end': None},
        {'qtr': 2, 'clock': 2, 'play_type': 'field_goal', 'fg': 'made'},
    ]).assign(play_id=[1961, 1950, 1986])
    out = live_time_labels(raw).set_index('play_id')
    assert out.timeout_before.tolist() == [False, False, True]
    assert out.timeout_before_team.loc[1986] == 'DET'
    assert pd.isna(out.timeout_before_team.loc[1950])


def test_timeout_before_reaches_nullified_kick_with_penalty_only_description():
    raw = frame([
        {'qtr': 4, 'clock': 3, 'play_type': 'no_play', 'desc': 'Timeout #2 by CAR at 00:03.',
         'timeout': 1, 'timeout_team': 'CAR', 'end': None},
        {'qtr': 4, 'clock': 3, 'play_type': 'no_play', 'penalty': 1, 'penalty_type': 'Unnecessary Roughness',
         'desc': '(:03) (Field Goal formation) PENALTY on HOU-4-T.Thomas, Unnecessary Roughness, '
                 '10 yards, enforced at HOU 20 - No Play. Penalty on HOU-4-T.Thomas, Defensive Offside, declined.',
         'end': None},
        {'qtr': 4, 'clock': 3, 'play_type': 'no_play', 'penalty': 1, 'penalty_type': 'Unsportsmanlike Conduct',
         'desc': '(:03) (Field Goal formation) PENALTY on HOU-4-T.Thomas, Unsportsmanlike Conduct, '
                 '5 yards, enforced at HOU 10 - No Play.', 'start': 20, 'end': 22.913},
        {'qtr': 4, 'clock': 3, 'play_type': 'field_goal', 'fg': 'made'},
    ]).assign(play_id=[3939, 3927, 3958, 3988])
    out = live_time_labels(raw).set_index('play_id')
    assert out.timeout_before.tolist() == [False, True, False, False]
    assert out.timeout_before_team.loc[3927] == 'CAR'
    assert pd.isna(out.live_seconds.loc[3927])


@pytest.mark.parametrize('penalty_type', ['Defensive Offside', None])
def test_timeout_before_carries_through_penalty_without_description_or_timing(penalty_type):
    out = label([
        {'play_type': 'no_play', 'desc': 'Timeout #1 by KC at 04:52.', 'timeout': 1, 'timeout_team': 'KC'},
        {'play_type': 'no_play', 'desc': None, 'penalty': 1, 'penalty_type': penalty_type, 'end': None},
        {'play_type': 'punt'},
    ])
    assert out.timeout_before.tolist() == [False, False, True]
    assert out.timeout_before_team.iloc[2] == 'KC'


def test_timeout_before_is_consumed_by_a_timed_snap_without_description():
    out = label([
        {'play_type': 'no_play', 'desc': 'Timeout #1 by KC at 04:52.', 'timeout': 1, 'timeout_team': 'KC'},
        {'play_type': 'no_play', 'desc': None, 'penalty': 1, 'start': 10, 'end': 13},
        {'play_type': 'punt'},
    ])
    assert out.timeout_before.tolist() == [False, True, False]
    assert out.timeout_before_team.iloc[1] == 'KC'


@pytest.mark.parametrize('action', [
    '(:48) (Shotgun) Pass incomplete deep left.',
    '(:48) Lateral 5-White to 82-Crowder. (Shotgun) 82-J.Crowder pass incomplete deep left.',
])
def test_timeout_before_is_consumed_by_a_pass_nullified_by_interference(action):
    out = label([
        {'qtr': 4, 'play_type': 'no_play', 'desc': 'Timeout #3 by CIN at 00:48.', 'timeout': 1,
         'timeout_team': 'CIN'},
        {'qtr': 4, 'play_type': 'no_play', 'penalty_type': 'Defensive Pass Interference', 'penalty': 1,
         'desc': f'{action} PENALTY on CIN, Defensive Pass Interference, No Play.',
         'end': None},
        {'qtr': 4, 'play_type': 'pass'},
    ])
    assert out.timeout_before.tolist() == [False, True, False]
    assert out.timeout_before_team.iloc[1] == 'CIN'
    assert out.timeout_before_team[~out.timeout_before].isna().all()
    assert pd.isna(out.live_seconds.iloc[1])


def test_timeout_before_is_consumed_by_a_nullified_two_point_try_without_timing():
    out = label([
        {'qtr': 4, 'play_type': 'no_play', 'desc': 'Timeout #3 by BAL at 00:00.', 'timeout': 1, 'timeout_team': 'BAL'},
        {'qtr': 4, 'play_type': 'no_play', 'penalty': 1, 'penalty_type': 'Offensive Holding', 'end': None,
         'desc': 'TWO-POINT CONVERSION ATTEMPT. 9-J.Dobbs rushes right end. ATTEMPT SUCCEEDS. '
                 'PENALTY on ARI-70-P.Johnson, Offensive Holding, 10 yards, enforced at BAL 2 - No Play.'},
        {'qtr': 4, 'play_type': 'pass', 'two_point_attempt': 1, 'end': None},
    ])
    assert out.timeout_before.tolist() == [False, True, False]
    assert out.timeout_before_team.iloc[1] == 'BAL'


def test_missing_nullable_penalty_flag_still_allows_description_fallback():
    raw = frame([{}, {'desc': 'PENALTY on KC, Holding'}, {}])
    raw['penalty'] = pd.array([None, None, 1], dtype='Int64')
    out = live_time_labels(raw)
    assert out.live_label_status.tolist() == ['ok', 'penalty', 'penalty']
    assert out.clock_restart.iloc[0] == 'running'
    assert out.clock_restart.iloc[1:].isna().all()


def test_missing_quarter_on_administrative_row_does_not_fail_batch():
    raw = frame([{}, {'play_type': None, 'desc': 'END GAME'}])
    raw['qtr'] = pd.array([1, None], dtype='Int64')
    out = live_time_labels(raw)
    assert out.clock_restart.iloc[0] == 'running'
    assert out.live_label_status.iloc[1] == 'not_a_snap'
