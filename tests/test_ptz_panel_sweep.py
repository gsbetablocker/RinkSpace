"""Fixed-column and paired-exposure checks for the optical sweep."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.session import ptz_panel_sweep as fit
from rinkspace.review import ptz_panel_sweep as obs


def test_row_bound_solves_remaining_conditional_system():
    h = np.array([[5.,2.],[2.,2.]])
    b = np.array([3.,8.])
    step = fit.bounded(h,b,np.array([0.,.5]),0.,1.)
    np.testing.assert_allclose(step,[.4,.5])
    np.testing.assert_allclose(fit.bounded(h,b,np.zeros(2),-10.,10.),np.linalg.solve(h,b))


def test_column_reprojection_includes_horizontal_motion():
    t = np.array([.25,.6,.8])
    g = NS(core=None,at=lambda k,u:(np.c_[u,2.*u,u*0],np.tile([1.,2.,0.],(len(u),1))))
    camera = NS(project=lambda c,j,p,jac:dict(status=np.zeros(len(j)),uv=p[:,:2]*100.,
        jacobian_xyz=np.tile(np.eye(2,3)*100.,(len(j),1,1))))
    def delta(u):
        return np.tile([10.,0.,0.],(len(u),1)),np.zeros((len(u),3))
    r = obs.evaluate(g,camera,"line",np.arange(3),t*100.,t,1.,delta)
    assert r.good.all()
    np.testing.assert_allclose(r.y,t*200.-2.)
    np.testing.assert_allclose(r.world,np.tile([-200.,100.,0.],(3,1)))


def test_tracks_need_both_span_and_count_after_geometry_checks():
    t = np.zeros((48,6))
    t[:,0] = np.repeat([0,4,8],16)
    t[:,2] = np.r_[np.arange(16)*10.,np.arange(16)*42.,np.arange(16)*60.]
    mask = obs.selected_pairs(t,np.arange(48)<43)
    np.testing.assert_array_equal(np.flatnonzero(mask),np.arange(16,32))


def test_pairwise_elimination_keeps_non_similarity_lens_signal():
    n = 64
    rng = np.random.default_rng(35)
    t = np.zeros((n,6))
    t[:,0] = np.repeat([0,4],n//2)
    uv = rng.uniform([100.,200.],[1760.,750.],(n,2))
    b = obs.pair_design(t,uv)
    shift = np.einsum("nij,nj->ni",b.a,np.array([[4.,-1.,3.],[-2.,2.,-1.]])[b.ix])
    np.testing.assert_allclose(obs.remove_pairs(b,shift[:,:,None],np.ones(n)),0.,atol=1.e-12)
    d = np.zeros((n,2,5))
    d[:,1,0] = (uv[:,0]-959.5)*.02
    y = shift+1.3*d[:,:,0]
    x = obs.estimate(t,uv,y,d,[0])
    assert x[0]==pytest.approx(.026,abs=2.e-5)
    h,g = fit.texture_prior((t,uv,y,d))
    assert g[0]/h[0,0]==pytest.approx(1.3)


def test_demean_and_detrend_are_per_exposure():
    x = np.array([50.,80.,140.,20.,60.,70.])
    j = np.repeat([12,19],3)
    a = np.c_[x*(j-15)+j,3.*x+7.]
    assert np.linalg.norm(obs.remove_level(a,j,x,False))>100.
    np.testing.assert_allclose(obs.remove_level(a,j,x,True),0.,atol=1.e-12)


def test_paired_columns_drop_intermittent_support_and_preserve_pts():
    x = np.tile([50,100,150,1300,1600],12)
    j = np.repeat(np.arange(12),5)
    keep = (x!=50)|(j>=2)
    x,j = x[keep],j[keep]
    pts = 13579+np.arange(12)*256
    d = NS(j=j,x=x,y=x,u=x/1920.,c=NS(pts=pts),p=dict.fromkeys(("log_f","pan","tilt"),np.zeros(12)),
           speed=np.zeros((12,3)))
    table = list(obs.source_pairs(d,np.c_[x,x*2.],["a","b"]))
    np.testing.assert_array_equal([r["pts"] for r in table],pts)
    assert all(r["a"]==-1325 and r["b"]==-2650 and r["left"]==r["right"]==2 for r in table)
    assert [r["segment"] for r in table]==[1]*4+[2]*4+[3]*4


def test_knot_refinement_preserves_candidates_at_the_same_native_pts():
    from rinkspace.review.ptz_inputs import Camera
    from rinkspace.session import ptz_curve_repair as curve

    dt = .02
    u = np.arange(-4,31,dtype=float)
    ctrl = np.c_[.01*u+.018*(u>=10),np.zeros(len(u)),np.full(len(u),np.log(1200.))]
    t = np.arange(24)*dt
    c = Camera(np.arange(24)*256,np.zeros(43),ctrl,t,-4.*dt,dt)
    b = curve.bisect(curve.bisect(c))
    stride = np.diff(c.pts)/256
    first = curve.departures(c,source_stride=stride)
    second = curve.departures(b,source_stride=stride)
    assert first[0].any()
    np.testing.assert_array_equal(first[0],second[0])
    np.testing.assert_allclose(first[2],second[2],atol=1.e-9)
    ref = np.tile([12.,0.,0.,0.],(len(t)-1,1))
    packet = dict(velocity=ref*(1.+first[0][:,None]),ref=ref,observed=first[0],possible=first[0])
    np.testing.assert_array_equal(curve.cadence(b,packet,source_stride=stride)[0],first[0])


def test_step_status_and_windows_do_not_bridge_cuts():
    from rinkspace.review import ptz_motion_steps as steps

    active = np.zeros(24,bool)
    active[[0,22]] = True
    wanted,ids = steps.neighbourhood(active)
    assert wanted.min()==0 and wanted.max()==23 and ids.max()==24 and 13 not in ids
    r = [1.,2.,3.,4.,21.,4.]
    assert steps.state(2.,False,True,r,r,True)=="pts_gap"
    assert steps.state(1.,True,False,r,r,True)=="masked"
    assert steps.state(1.,True,True,r,[np.nan]*4,False)=="insufficient"
    assert steps.state(1.,True,True,r,r,False)=="unconfirmed"
    assert steps.state(1.,True,True,r,r,True)=="supported"


def test_raw_match_pack_preserves_failed_cycles():
    from rinkspace.review import ptz_motion_steps as steps

    z = np.array([[15.5,20.,16.,23.,.25,1,1,1,1],[1.,2.,5.,4.,4.,1,0,0,0]])
    p,f = steps.pack(z)
    np.testing.assert_array_equal(np.c_[p,np.unpackbits(f[:,None],axis=1)[:,:4]],z)


def test_window_basis_has_no_motion_outside_the_selected_interval():
    from rinkspace.review.ptz_inputs import Camera
    from rinkspace.session import ptz_curve_repair as curve

    t = np.arange(41)*.02
    ctrl = np.tile([0.,0.,np.log(3000.)],(49,1))
    cam = Camera(np.arange(41)*256,np.zeros(43),ctrl,t,-.08,.02)
    for c in (cam,curve.bisect(cam)):
        B,prior = curve.window_basis(c,8,32)
        delta = np.asarray(B@np.ones(B.shape[1])).reshape(-1,3)
        tick = np.linspace(t[0],t[-1],321)
        v = curve.spline_basis(c,tick)@delta
        np.testing.assert_allclose(v[(tick<=t[8])|(tick>=t[32])],0.,atol=1.e-10)
        assert v[:,0].max()>.9
        assert np.linalg.eigvalsh(prior.toarray()).min()>0.


def test_relative_constraint_only_uses_displacement_and_bounds_pair_weight(monkeypatch):
    from rinkspace.session import ptz_curve_repair as curve,ptz_resection

    monkeypatch.setattr(ptz_resection,"navigation_xyz",
                        lambda board,pose,uv:np.c_[uv,np.ones(len(uv))])
    def predict(core,j,xyz):
        return dict(uv=xyz[:,:2]+np.c_[2.*j,np.zeros(len(j))],status=np.zeros(len(j)))
    cam = NS(time=np.array([0.,.02]),rig=np.zeros(43),project=predict,
             pose=lambda core,t:dict(status=np.zeros(len(t))))
    xy = np.c_[np.linspace(10.,1800.,36),np.arange(36.)+450.]
    track = np.c_[np.zeros(36),xy,xy+[6.,-1.]]
    pair = curve.relative_motion(NS(core=None,board=None),cam,track,180.)
    np.testing.assert_allclose(pair.obs.reshape(-1,2),np.tile([4.,-1.],(36,1)))
    np.testing.assert_allclose(pair.matrix@np.ones(len(pair.j)*2),0.)
    assert pair.weight.sum()==pytest.approx(360.)
