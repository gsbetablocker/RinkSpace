"""Optical controls, smooth local PTZ, and provenance of finite-window observations."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_lens_depth as audit
from rinkspace.session import ptz_lens_depth as solve


def test_units_and_conditional_step():
    rng = np.random.default_rng(5)
    n = solve.base.N
    M = rng.normal(size=(n,n))
    h = M.T@M+np.eye(n)
    rhs = rng.normal(size=n)
    for name in ("pin","fixed","flex","pivot"):
        free = solve.degrees(name)
        result = solve.step(h,rhs,free)
        np.testing.assert_allclose((h@result-rhs)[free],0.,atol=1.e-11)
        assert not result[np.setdiff1d(np.arange(n),free)].any()
        assert result[0]==0.
        if name!="flex":
            assert result[solve.base.PARAMS.index("p1")]==0.
    with pytest.raises(ValueError):
        solve.step(h,rhs,[0])
    with pytest.raises(ValueError):
        solve.step(h,rhs,[3,3])


def test_texture_likelihood_uses_scaled_rig_units():
    j = NS(lens=(np.eye(5),np.arange(5,dtype=float)))
    cfg = dict(texture_weight=2.,sigma=np.ones(5))
    h,b = solve.prior(j,cfg,2.)
    x = np.arange(solve.base.N,dtype=float)*.2
    a,d = solve.fit.calibration(j,"combined",cfg)
    q = x[solve.fit.OPTICS]/solve.fit.UNITS
    assert .5*x@h@x-b@x==pytest.approx(.5*q@a@q-d@q+.5*(x[3]/2.)**2)


def test_taper_is_compact_at_different_focals():
    cam = NS(ctrl=np.zeros((100,3)),first=-.06,dt=.02)
    cam.ctrl[:,2] = np.log(np.linspace(1800.,12000.,100))
    a = solve.taper(cam,.94,7)
    d = (a@np.ones(9)).reshape(-1,3)
    assert not d[:32].any() and not d[68:].any() and d[50,0]>0.
    np.testing.assert_allclose(d[:,0]*np.exp(cam.ctrl[:,2]),d[:,2]*960.)
    np.testing.assert_allclose(d[:,0],d[:,1])


def test_tail_derivative_and_sign():
    rng = np.random.default_rng(8)
    x,v = rng.normal(size=(2,200))
    q,w = solve.upper_tail(x)
    assert q==pytest.approx(solve.upper_tail(-x)[0])
    np.testing.assert_allclose(w,-solve.upper_tail(-x)[1])
    eps = 1.e-5
    finite = (solve.upper_tail(x+eps*v)[0]-solve.upper_tail(x-eps*v)[0])/(2.*eps)
    assert finite==pytest.approx(w@v,abs=1.e-7)


def test_signed_transition_rejects_mask_and_competitor():
    x = np.arange(-28,29)
    raw = np.broadcast_to((x>=11)*80.+35.,(5,3,len(x))).copy()
    raw[1] = 255.-raw[1]
    raw[2] += (x>=-10)*80.
    valid = np.ones((5,len(x)),bool)
    valid[3,32:49] = False
    offsets,ok,*_ = audit.peaks(raw,valid,np.array([1,-1,1,1,-1]))
    np.testing.assert_array_equal(ok,[True,True,False,False,False])
    np.testing.assert_allclose(offsets[:2],10.5,atol=.05)


def test_image_witness_required_and_archive_is_retained():
    n = 9
    z = NS(j=np.array([1]*7+[2,2]),n=np.tile([1.,0.],(n,1)),direct=np.full(n,np.nan),
           current_x=np.full(n,100.),d={"search_uv":np.tile([90.,200.],(n,1))},
           centre=np.full(n,10.),control=np.full(n,11.),radius=5.,change=np.zeros(n),
           clipped=np.ones(n,bool),protected=np.zeros(n,bool),repeat=np.zeros(n,bool),revised=np.zeros(n,bool))
    z.direct[[0,1,7]] = 100.
    z.revised[[0,1,7]] = True
    z.protected[3] = True
    z.repeat[4] = True
    z.n[5] = [0.,1.]
    z.change[6] = -8.
    paired,factor = audit.reliability(z,1.5)
    assert not paired[-1] and paired[2]
    assert np.flatnonzero(factor<1.).tolist()==[2]
    assert 0.<factor[2]<1.
    z.direct[1] = 150.
    assert np.all(audit.reliability(z,1.5)[1]==1.)


def test_adjusted_rows_not_duplicated_or_mutated():
    row = NS(name="archive",j=np.arange(4),uv=np.arange(8).reshape(4,2),
             weight=np.ones(4),partitions=NS(p=np.array([0,2,3])),fixed=np.zeros(4,bool))
    job = NS(data=[row],blocks=[NS(name="archive",j=row.j[:2],uv=row.uv[:2]),
                              NS(name="archive",j=row.j[2:],uv=row.uv[2:])])
    z = NS(local=np.array([1]),j=np.array([2]),d={"uv":row.uv[2:3]},
           factor=np.array([.25]),protected=np.zeros(1,bool),revised=np.zeros(1,bool))
    changed = solve.adjusted_print(job,z)
    assert row.weight.tolist()==[1.,1.,1.,1.]
    assert changed.data[0].weight.tolist()==[1.,1.,.25,1.]
    np.testing.assert_array_equal(np.concatenate([p.weight for p in changed.blocks]),changed.data[0].weight)
    z.protected[0] = True
    with pytest.raises(ValueError):
        solve.adjusted_print(job,z)


def test_selection_checks_actual_proposal_not_previous_local_values():
    m = NS(change=np.array([True]))
    d = NS(motion=[dict(frame=0,working_match=5.,working_nearby=2.,working_tail=8.,working_sampled=2.,
                        proposal_match=.5,proposal_nearby=.4,proposal_tail=.9,proposal_sampled=.1)],
           windows=[dict(target="ice",batch="current",working_p95=5.,local_p95=10.,proposal_p95=5.1)],
           cross=[dict(supported=True,pts=64,next_pts=96,previous=9.,proposal=.8)])
    keys = ("ice","rail","other_print","grid","source","texture_raw","texture_slope")
    checks = {k:np.ones((4,len(solve.MODES))) for k in keys}
    section = [dict(target="ring",working_gap=5.,working_ring=2.,working_toe=-3.,
                    proposal_gap=5.1,proposal_ring=2.1,proposal_toe=-3.)]
    def decide():
        return solve.assess("sample",m,d,checks,dict(material_px=.25,flow_px=.1),
                            dict(pts=64,rings=["ring"]),section)
    assert decide()["action"]=="proposal"
    section[0]["proposal_gap"] = 5.4
    assert "ring_gap" in decide()["reason"]
    section[0]["proposal_gap"] = 5.
    d.windows[0]["proposal_p95"] = 5.26
    assert decide()["action"]=="previous"
    d.windows[0]["proposal_p95"] = 5.
    d.motion[0]["proposal_nearby"] = 2.11
    assert "nearby" in decide()["reason"]


def test_clock_cannot_change_in_fixed_optics_search():
    c = NS(rig=np.zeros(43),time=np.ones(2),pts=np.arange(2))
    other = NS(rig=c.rig.copy(),time=c.time+.01,pts=c.pts)
    with pytest.raises(ValueError,match="incompatible"):
        solve.print_step(NS(parent=c),other,None,None,.25)


def test_mutual_matching_preserves_ticks_and_rejects_multiple_votes():
    j = np.array([0,0,0,1,2,3,3,3])
    x = np.array([20.,15.,21.,33.,33.,1.,26.,1.])
    near = np.array([1,1,0,0,1,0,1,1],bool)
    valid = np.ones(8,bool)
    valid[-1] = False
    i,k = audit.arc_pairs(j,x,near,valid)
    assert i.tolist()==[0] and k.tolist()==[2]


def test_span_cancels_common_displacement():
    z = dict(frame=np.array([2,2,1,1]),pts=np.array([512,512,256,256]),valid=np.ones(4,bool),
             x=np.array([50.,50.,53.,59.]),outer=np.ones(4,bool),near=np.array([True,False]*2),
             y=np.array([[500.,640.],[500.,600.]]*2))
    z["working"] = np.array([[-3.,2.],[-3.,6.]]*2)
    z["selected"] = z["working"]+8.
    loose,strict = audit.separation(NS(name="view",mount="a",pg="b"),z)
    assert loose["frames"]==2 and strict["frames"]==1
    assert loose["working_mid"]==loose["selected_mid"]==7.
    assert strict["working_span"]==strict["selected_span"]==-4.
    assert strict["span_px"]==40.


def test_frame_medians_are_not_weighted_by_number_of_points():
    t = np.r_[np.ones(60),np.zeros(3)]
    y = np.r_[np.ones(60)*4.,np.zeros(3)]
    np.testing.assert_array_equal(audit.per_exposure(t,y),[0.,4.])
