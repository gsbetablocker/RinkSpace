"""Action-conditioned 2D checks on synthetic native exposure clocks."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from calibration.program_tracking.body_tracking import exposure_skate_motion as m
from calibration.program_tracking.body_tracking import exposure_image_tracks as a


def timeline(n):
    frame = np.arange(10, 10+n)
    pts = 900+np.arange(n)*40
    t = SimpleNamespace(frame=frame, pts=pts, time_base=[1,1000], exposure_frame=frame)
    return SimpleNamespace(n=n, t=t, frame=frame, pts=pts, height=np.full(n,400.),
                           cut=np.arange(n)==0, rec=dict(source_sha256='x'))


def test_knee_is_not_a_runner_and_flight_beats_support(tmp_path):
    src = timeline(7)
    e = dict(source_sha256='x', ice_contacts=[
        dict(part='knee',side='L',frame_range=[10,12]),
        dict(part='blade',side='R',frame_range=[10,11])],
        reviewed_glides=[dict(side='L',frame_range=[13,16])],
        flights=[dict(takeoff_pts=[1020,1020],landing_pts=[1140,1140],landing_foot='R')])
    path = tmp_path/'contacts.json'
    path.write_text(json.dumps(e),encoding='utf8')
    prior = a.hints(src,path)
    assert not prior['stance_hint'][:3,0].any()
    assert prior['stance_hint'][:2,1].all()
    p = dict(time_base=[1,1000], segments=[
        dict(frame_range=[10,12],pts_range=[900,980],phase='knee_slide',support='-'),
        dict(frame_range=[13,16],pts_range=[1020,1140],phase='single_arc',support='L')])
    tr = m.phases(src,e,p,prior)
    assert tr['role_hint'][0].tolist()==[-1,1]
    assert tr['role_hint'][2].tolist()==[-1,-1]
    assert tr['phase'][4]=='flight' and np.all(tr['role_hint'][4:6]==0)
    assert tr['role_hint'][6,1]==1
    p['segments'][0]['pts_range'][-1] += 1
    with pytest.raises(AssertionError):
        m.phases(src,e,p,prior)


def crossing():
    src = timeline(9)
    c = np.full((9,2,2),80.)
    c[:,0,0] = np.linspace(25,145,9)
    c[:,1,0] = np.linspace(150,30,9)
    body = np.zeros((9,17,3))
    body[:,15:17,:2] = c
    c[3:6,0] = np.nan
    zero = np.zeros((9,2),bool)
    tr = dict(center=c, boot=np.where(np.isfinite(c[:,:,0]),1,3),
              phase_break=src.cut.copy(), phase=np.full(9,'crossover',dtype='U12'),
              body=body, held=zero.copy(),pick=zero.copy(),merged=np.zeros(9,bool))
    return src,tr,np.zeros((9,2,len(m.REASON)),bool)


def test_crossing_preserves_side_without_promoting_hidden_center():
    src,tr,marks = crossing()
    c,kind = m.bridge_centers(src,tr,marks)
    np.testing.assert_allclose(c[3:6,0,0],[70,85,100])
    assert (kind[3:6,0]==4).all()
    assert np.isnan(tr['center'][4,0]).all() and tr['boot'][4,0]==3
    tr['phase'][:] = 'double_arc'
    c,kind = m.bridge_centers(src,tr,marks)
    assert (kind[3:6,0]==8).all() and c[5,0,0]>c[5,1,0]


@pytest.mark.parametrize('stop',['cut','turn','pick','hold','merged'])
def test_no_long_bridge_through_discontinuity_or_rapid_rotation(stop):
    src,tr,marks = crossing()
    if stop=='cut':
        tr['phase_break'][4] = True
    if stop=='turn':
        tr['phase'][:] = 'turn'
    if stop=='pick':
        tr['pick'][:,0] = True
    if stop=='hold':
        tr['held'][:,0] = True
    if stop=='merged':
        tr['merged'][:] = True
    c,kind = m.bridge_centers(src,tr,marks)
    assert not kind.any() and np.isnan(c[3:6,0]).all()


def test_profiles_reward_separate_line_and_preserve_finite_endpoints():
    grey = np.full((192,192),190,np.uint8)
    grey[87:90,50:139] = 108
    grey[95:98,50:139] = 34
    heat = np.zeros((6,96,96),'f')
    heat[0,22:51,23:72] = 1.
    heat[3,45:51,24:27] = heat[4,45:51,67:72] = 1.
    heat[5,46:50,25:71] = 1.
    axis = np.array([[[50.,94.],[138.,94.]]])
    actual,quality,finite = m.profiles(grey,heat,axis,np.array([94,65]),
                                      np.array([180,155]),500)
    assert np.allclose(actual[:,:,1],96,atol=1)
    assert np.allclose(finite[:,:,0],axis[:,:,0],atol=5)
    assert quality[0,1]>.9 and quality[0,9]==1


def test_flow_disallows_cut_and_rejected_anchor():
    src = timeline(6)
    src.cut[3] = True
    steel = np.ones((6,2),int)
    steel[1,0] = 2
    steel[2,0] = 3
    tr = dict(steel=steel,blade=np.zeros((6,2,2,2)),
              flow_quality=np.ones((6,2,2)), manual_check=np.zeros((6,2),bool),
              flow_prediction=np.zeros((6,2,2,2,2)))
    m.update_flow(tr,src.cut)
    assert not tr['flow_quality'][2,0].any() and steel[2,0]==2
    assert tr['flow_quality'][3,0,0]==0
    assert tr['flow_quality'][4,1].min()==1


def test_planar_filter_limits_outlier_without_freezing_arc():
    t = np.arange(25)*.04
    path = np.stack([5*np.sin(t),5*np.cos(t)],1)
    broken = path.copy()
    broken[9] += 2.
    y = m.smooth_path(broken,np.ones(len(t)),.10,5.)
    assert np.max(m.norm(y-path))<.09
    assert np.ptp(y[:,1])>1.8


def test_arc_position_only_when_loaded_and_never_in_a_turn(monkeypatch):
    src = timeline(18)
    src.t.c = np.zeros((18,16))
    src.s = np.arange(18)
    a = np.arange(18)
    center = np.zeros((18,2,2))
    center[:,:,0] = 100+a[:,None]*8
    center[:,:,1] = 200
    null = np.zeros((18,2),bool)
    tr = dict(center=center, steel=null.astype(int), boot=np.ones_like(null,int),
              blade=np.full((18,2,2,2),np.nan), phase_break=src.cut.copy(),
              phase=np.repeat(['single_arc','turn','double_arc'],6),
              role_hint=np.column_stack([np.ones(18),np.repeat([0,0,1],6)]),
              pick=null, merged=np.zeros(18,bool), counts=null.astype(int),
              outline=np.empty((0,2)),rim_guide=np.full((18,2),np.nan))
    tr['rim_guide'][:6,0]=226
    tr['phase_break'][[6,12]]=True
    monkeypatch.setattr(m,'plane_rays',lambda q,uv,z: uv/100.)
    monkeypatch.setattr(m,'project_optical',lambda q,p,z: p*100.)
    axes = m.planar_arcs(src,tr,tr)
    np.testing.assert_allclose(axes[:6,0,:,1],226.,atol=.1)
    assert not m.finite(axes[6:12]).any() and not m.finite(axes[:6,1]).any()
    assert m.finite(axes[12:]).all()
    assert (tr['steel']==0).all()


def test_image_review_never_converts_partial_or_point_to_direct():
    src = timeline(3)
    tr = dict(center=np.ones((3,2,2)), steel=np.ones((3,2),int),boot=np.ones((3,2),int),
              blade=np.ones((3,2,2,2)),review=np.zeros((3,2,2,2)),flags=np.full((3,2),'',dtype='U10'),
              direction_ambiguous=np.zeros((3,2),bool),joint=np.ones((3,17),int),
              body=np.ones((3,17,3)))
    p = dict(checks=[dict(frame=10,exposure=10,pts=900,side='R',action='partial',
                          uv=[[20,30],[40,30]],sigma_px=4)],
             points=[dict(frame=11,pts=940,side='R',xy=[79,44],radius=6)],
             anatomy=[dict(frame=12,pts=980,side='L',center='hidden',joints={})])
    marks = np.zeros((3,2,len(m.REASON)),bool)
    checked,sigma = m.apply_checks(src,tr,p,marks)
    assert checked.sum()==3 and tr['steel'][0,1]==2 and sigma[0,1]==4
    assert tr['steel'][1,1]==0 and tr['read_radius'][1,1]==6
    assert np.isnan(tr['blade'][1,1]).all() and np.isnan(tr['center'][2,0]).all()
    assert tr['boot'][2,0]==3 and tr['joint'][2,15]==0
    p['checks'][0]['pts']+=1
    with pytest.raises(ValueError):
        m.apply_checks(src,tr,p,marks)

