"""Presentation identity, local spline support and shared sensor parameters."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_exposure_clock as review
from rinkspace.review.ptz_inputs import Camera
from rinkspace.session import ptz_exposure_clock as solve


def camera(factor=1):
    t = np.arange(24)*.02
    ticks = 1630464+np.arange(len(t))*256
    rig = np.zeros(43)
    rig[37] = .008
    u = np.arange(-4,len(t)*factor+4,dtype=float)/factor
    return Camera(ticks,rig,np.c_[.001*u,.003*u,np.log(3000.+u)],t,-.08/factor,.02/factor)


def centres(c):
    return solve.curve.spline_basis(c,c.time)@c.ctrl


@pytest.mark.parametrize("factor",[1,4])
@pytest.mark.parametrize("index",[0,9,22])
def test_surge_keeps_all_source_ticks_and_centres(factor,index):
    c = camera(factor)
    delta = np.zeros(len(c.pts)-1,int)
    delta[index] = 2
    before = c.ctrl.copy()
    d = solve.retime(c,delta,.02)
    np.testing.assert_array_equal(c.pts,d.pts)
    np.testing.assert_array_equal(c.ctrl,before)
    np.testing.assert_allclose(centres(c),centres(d),atol=1.e-10,rtol=0)
    np.testing.assert_allclose(np.diff(d.time),(.02+delta*.02))
    assert len(d.ctrl)==len(c.ctrl)+2*factor
    assert solve.retime(d,delta*0,.02) is d


def test_repeat_uses_one_pose_without_losing_either_presentation():
    c = camera()
    delta = np.zeros(len(c.pts)-1,int)
    delta[6:8] = [-1,1]
    d = solve.retime(c,delta,.02)
    expected = centres(c)
    expected[6:8] = expected[6:8].mean(0)
    np.testing.assert_allclose(centres(d),expected,atol=1.e-10,rtol=0)
    assert d.time[6]==d.time[7] and d.pts[7]-d.pts[6]==256
    assert solve.curve.intervals(d)["sampled"][6]==0.


@pytest.mark.parametrize("invalid",[-2,.5,np.nan])
def test_refuse_nonintegral_and_reversed_clock(invalid):
    c = camera()
    with pytest.raises(ValueError):
        solve.retime(c,np.full(len(c.pts)-1,invalid),.02)


def test_raw_step_confirmation_requires_direction_spatial_support_and_repeat_appearance():
    a = np.tile([6.,1.,0.,0.,80.,6.],(26,1))
    a[4,:2] *= 2.
    a[12,:2] = 0.
    a[13,:2] *= 2.
    a[20,:2] = [12.,9.]
    a[22,:2] *= 2.
    a[22,5] = 2
    mad = np.ones(len(a))
    assert not review.classify(a,mad,mad).held.any()
    diff = mad.copy()
    diff[12] = .04
    r = review.classify(a,mad,diff)
    assert np.flatnonzero(r.held).tolist()==[12]
    assert np.flatnonzero(r.surge).tolist()==[4,13]


def test_bounded_shared_readout_reconditions_lens_at_both_limits():
    h = np.array([[4.,1.,.5],[1.,2.,0.],[.5,0.,2.]])
    b = np.array([2.,20.,-30.])
    tau = np.array([.001,.012])
    x = np.array([.05,.8,-.4])
    d = solve.bounded(h,b,x,tau,[0.,19.])
    np.testing.assert_allclose(tau+(x+d)[1:]*.005,[.019,0.],atol=1.e-12)
    np.testing.assert_allclose((h@d)[0],b[0])


def test_mounts_share_only_readout():
    jobs = [NS(v=NS(mount=mount),parent=camera()) for mount in ("A","B","A")]
    M,tau = solve.layout(jobs,False)
    assert len(tau)==2 and M[0].shape==(5,14)
    np.testing.assert_array_equal(M[0][-1],M[2][-1])
    assert not (M[0][:-1]*M[2][:-1]).any()
    assert not (M[0][-1]*M[1][-1]).any()
    jobs[2].parent.rig[37] += .001
    with pytest.raises(ValueError):
        solve.layout(jobs,False)


def test_safe_local_selection_does_not_mask_a_worse_window_with_a_good_motion_average():
    motion = [dict(frame=0,working_sampled=4.,local_sampled=.5,
                   working_match=2.,local_match=.3,working_nearby=.8,local_nearby=.4,
                   working_tail=3.,local_tail=2.)]
    w = dict(target="rail",working_p95=2.,local_p95=2.1,batch="current")
    m = NS(change=np.array([1]))
    d = NS(motion=motion,windows=[w])
    limits = {"flow_px":.1,"material_px":.25}
    assert review.selection("shot",m,d,limits)["action"]=="local"
    d.windows.append(dict(w,batch="archive",local_p95=2.3))
    result = review.selection("shot",m,d,limits)
    assert result["action"]=="review" and result["reason"]=="archive_rail"


def test_local_support_contains_extreme_row_times_at_fine_knot_spacing():
    c = camera(4)
    delta = np.zeros(len(c.pts)-1,int)
    delta[12] = 1
    d = solve.retime(c,delta,.02)
    B,mask = solve.window(d,NS(change=delta,period=.02))
    assert mask.sum()<len(d.pts)
    for t in (d.time[~mask]-.004,d.time[~mask]+.004):
        assert not (solve.curve.spline_basis(d,t)@B[::3,::3]).count_nonzero()


def test_local_clock_reconciles_a_doubled_step_without_smoothing_poses():
    c = camera()
    c.ctrl[14:,0] += .001
    delta = np.zeros(len(c.pts)-1,int)
    delta[9] = 1
    trial = solve.retime(c,delta,.02)
    np.testing.assert_allclose(centres(c),centres(trial),atol=1.e-10,rtol=0)
    t = (trial.time[9]+trial.time[10])*.5
    mid = solve.curve.spline_basis(trial,[t])@trial.ctrl
    assert centres(c)[9,0]<mid[0,0]<centres(c)[10,0]


def test_existing_interval_is_refitted_without_extending_twice():
    c = camera()
    delta = np.zeros(len(c.pts)-1,int)
    delta[9] = 1
    d = solve.retime(c,delta,.02)
    k = round((d.time[9]-d.first)/d.dt)+1
    bad = d.ctrl.copy()
    bad[k,0] += .02
    old = replace(d,ctrl=bad)
    trial = solve.retime(old,delta*0,.02,delta!=0)
    np.testing.assert_array_equal(old.pts,trial.pts)
    np.testing.assert_array_equal(old.time,trial.time)
    np.testing.assert_allclose(centres(old),centres(trial),atol=1.e-10,rtol=0)
    assert solve.curve.intervals(trial)["sampled"][9]<solve.curve.intervals(old)["sampled"][9]


def test_cut_preserves_pose_at_supported_rows_and_refuses_unphysical_offsets():
    c = camera()
    k = round((c.time[-1]-c.first)/c.dt)+1
    c.ctrl[k,0] += .04
    delta = np.zeros(len(c.pts)-1,int)
    mask = np.arange(len(delta))==len(delta)-1
    offset = np.zeros(len(c.pts))
    offset[-5:] = -.002
    trial = solve.retime(c,delta,.02,mask,offset)
    E = solve.curve.spline_basis(c,c.time+offset)
    np.testing.assert_allclose(E@trial.ctrl,E@c.ctrl,atol=1.e-10,rtol=0)
    assert abs(centres(c)[-1,0]-centres(trial)[-1,0])>1.e-5
    with pytest.raises(ValueError):
        solve.retime(c,delta,.02,mask,offset*3)


def test_off_centre_anchor_requires_print_evidence():
    c = camera()
    delta = np.zeros(len(c.pts)-1,int)
    cut = dict(kind="cut",frame=len(delta)-1,cells=5)
    m = NS(timed=c,start=c,change=np.arange(len(delta))==cut["frame"],delta=delta,
           rows=[cut],period=.02)
    assert solve.cut_anchor(m,[],120.)==(c,120.)
    row = NS(name="current",j=np.full(32,len(c.pts)-1),group=np.full(32,2),weight=np.ones(32),
             fixed=np.zeros(32,bool),n=np.tile([1.,0.],(32,1)),uv=np.tile([500.,160.],(32,1)))
    trial,weight = solve.cut_anchor(m,[row],120.)
    assert weight==pytest.approx(25.)
    np.testing.assert_array_equal(trial.time,c.time)


def test_cut_scan_separates_unsupported_start_from_supported_end(monkeypatch,tmp_path):
    c = camera()
    c.ctrl[3,0] += .18
    c.ctrl[-4,0] -= .18
    n = len(c.pts)-1
    v = NS(name="test",camera=lambda:c,pg="p",mount="camera")
    m = NS(rows=[],points=np.empty((0,6)),change=np.zeros(n,bool))
    def sample(v,c,path,flag,stamp):
        assert np.flatnonzero(flag).tolist()==[0,n-1]
        path.write_bytes(b"ok")
        velocity = np.zeros((n,6))
        velocity[[0,-1],4:] = [[45,2],[45,3]]
        return dict(checked=np.array([0,n-1]),points=np.ones((2,5)),
                    offsets=np.array([0,1,2]),flags=np.array([16,16]),velocity=velocity)
    monkeypatch.setattr(review.steps,"sample",sample)
    monkeypatch.setattr(review,"arrays",lambda path:{"table":np.zeros((n,8))})
    assert review.cut_probes(v,tmp_path,m)
    assert [r["kind"] for r in m.rows]==["cut_weak","cut"]
    assert np.flatnonzero(m.change).tolist()==[n-1]
    assert not review.cut_probes(v,tmp_path,m)
    assert len(m.points)==2
