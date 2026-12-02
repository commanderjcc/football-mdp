import numpy as np
import pandas as pd
import pytest

from football_transition.predictive.data import prepare_season
from football_transition.predictive.timing_v4_data import evidence
from football_transition.predictive.timing_v4_models import (
    HIGH,
    LOW,
    RECONSTRUCTION,
    ConditionalTimingKernel,
    TimingDistribution,
    crps_losses,
    labels,
    losses,
)
from football_transition.predictive.timing_v4_research import keep, supported

from .test_transitions import raw_fixture


def raw_timing():
    raw,part=raw_fixture()
    raw['order_sequence']=range(len(raw));raw['qtr']=1
    raw['quarter_seconds_remaining']=[900,895,860,850,840]
    raw['extra_point_attempt']=0;raw['replay_or_challenge']=0;raw['aborted_play']=0
    return raw,part


def test_separate_quantities_and_never_label_running_clock_from_huddle():
    raw,part=raw_timing();prepared,_=prepare_season(raw,part);p=evidence(raw,prepared).set_index('play_id')
    assert p.loc[1,'game_clock_seconds']==5
    assert pd.isna(p.loc[3,'game_clock_seconds'])
    assert p.loc[3,'utc_interval_seconds']==5
    assert p.elapsed_live_seconds.isna().all() and p.between_play_runoff.isna().all()
    assert p.loc[2,'clock_label_status']=='unknown_action'


def test_clock_zero_and_long_observations_retained_without_old_filter():
    raw,part=raw_timing();raw.loc[1,'quarter_seconds_remaining']=839
    prepared,_=prepare_season(raw,part);p=evidence(raw,prepared).set_index('play_id')
    assert p.loc[1,'game_clock_seconds']==61
    raw.loc[1,'quarter_seconds_remaining']=900
    assert evidence(raw,prepare_season(raw,part)[0]).set_index('play_id').loc[1,'game_clock_seconds']==0
    raw.loc[1,'quarter_seconds_remaining']=0
    p=evidence(raw,prepare_season(raw,part)[0]).set_index('play_id')
    assert pd.isna(p.loc[1,'game_clock_seconds']) and p.loc[1,'clock_label_status']=='period_end_censoring'


def test_reconstructed_integer_distribution_and_proper_score():
    np.testing.assert_allclose(RECONSTRUCTION.sum(axis=1),1)
    p=np.zeros((1,len(LOW)));p[0,0]=1
    assert losses(p,[0])[0]==0 and crps_losses(p,[0])[0]==0
    assert crps_losses(p,[900])[0]==900
    p[:]=0;p[0,-1]=1
    assert losses(p,[900])[0]==pytest.approx(np.log(HIGH[-1]-LOW[-1]+1))
    with pytest.raises(ValueError):labels([-.1])


def test_mechanism_distribution_does_not_read_labels_at_prediction():
    frame=pd.DataFrame({'action':['kickoff']*400,'mechanism_event':['touchback']*200+['kickoff']*200,
                        'yardline_100':65.,'kickoff_touchback_spot':25.,'game_clock_seconds':[0.]*200+[6.]*200})
    a=TimingDistribution('action_empirical').fit(frame);b=TimingDistribution('mechanism_empirical').fit(frame)
    assert losses(b.predict(frame),frame.game_clock_seconds).mean()<losses(a.predict(frame),frame.game_clock_seconds).mean()
    original=b.predict(frame);frame.game_clock_seconds=900
    np.testing.assert_array_equal(b.predict(frame),original)


def test_unseen_kickoff_rule_is_not_claimed_as_covered():
    train=pd.DataFrame({'action':['kickoff']*60,'mechanism_event':['touchback']*60,'kickoff_touchback_spot':25.})
    cal=train.iloc[:25].copy();support=set(supported(train,cal))
    assert keep(cal,support).all()
    cal.kickoff_touchback_spot=30
    assert not keep(cal,support).any()


def test_generate_event_before_timing_and_no_wall_fallback():
    calls=[]
    class Mechanism:
        def sample(self,context,n,rng):
            if set(context)-{'action','yardline_100'}:raise ValueError('Unexpected pre-snap inputs')
            calls.append('event')
            return [{'event':'incomplete' if context['action']=='dropback' else 'advance',
                     'live_seconds':8.,'game_clock_seconds':8.,'source':{'game_id':'g','play_id':1.},
                     'requires_rule_resolution':False} for _ in range(n)]
    class Head:
        def predict(self,frame):
            calls.append('timing')
            assert frame.mechanism_event.eq('incomplete').all()
            p=np.zeros((len(frame),len(LOW)));p[:,5]=1;return p
    quality=pd.DataFrame({'game_id':['g'],'play_id':[1.],'clean_mechanism':[True],
                          'punt_crossed_los':[False],'utc_interval_seconds':[3.]})
    k=ConditionalTimingKernel(Mechanism(),Head(),Head(),1.,[('dropback','incomplete',None)],quality)
    s=k.sample({'action':'dropback','yardline_100':50},seed=42)[0]
    assert calls[0]=='event' and s['game_clock_seconds']==5
    assert s['live_seconds'] is None and s['elapsed_live_seconds'] is None and s['between_play_runoff'] is None
    assert s['timestamp_interval_proxy_seconds']==3
    s=k.sample({'action':'run','yardline_100':50},seed=42)[0]
    assert s['game_clock_seconds'] is None and s['requires_timing_resolution']
    s=k.sample({'action':'extra_point','yardline_100':15},seed=42)[0]
    assert s['game_clock_seconds']==0 and s['game_clock_seconds_kind']=='rule_zero_try'
    with pytest.raises(ValueError):k.sample({'action':'dropback','yardline_100':50,'mechanism_event':'incomplete'})


def test_portfolio_wrapper_has_stable_import_path_for_serialization(tmp_path):
    import subprocess

    import joblib

    from football_transition.predictive.timing_v4_portfolio import TimingPortfolio
    instance=TimingPortfolio.__new__(TimingPortfolio)
    instance.provenance={'version':4}
    path=tmp_path/'wrapper.joblib'
    joblib.dump(instance,path)
    code='import joblib,sys; p=joblib.load(sys.argv[1]); assert p.provenance=={"version":4}'
    subprocess.run([__import__('sys').executable,'-c',code,str(path)],check=True)
