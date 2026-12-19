"""Physical, pixel and timing checks for the installed-panel comparison."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.session import ptz_panel_height as ph
from rinkspace.review import ptz_panel_height as obs


@dataclass(frozen=True)
class Camera:
    rig: np.ndarray


def test_optical_roll_preserves_axes_and_lever_in_world_coordinates():
    r = np.arange(43.)*.001
    r[:9] = np.eye(3).ravel()
    c = Camera(r)
    q = ph.rolled(c,3.).rig
    rotation = q[:9].reshape(3,3)
    for i in (12,18):
        np.testing.assert_allclose(rotation.T@q[i:i+3],r[i:i+3])
    np.testing.assert_array_equal(q[9:12],r[9:12])
    np.testing.assert_array_equal(q[15:18],r[15:18])
    np.testing.assert_array_equal(q[21:],r[21:])
    np.testing.assert_allclose(rotation@rotation.T,np.eye(3),atol=1.e-14)
    np.testing.assert_allclose(ph.rolled(Camera(q),-3.).rig,r,atol=1.e-14)
    assert ph.rolled(c,0.) is c


def test_print_moves_as_a_single_rectangle():
    p = ph.shape.Plane(np.array([1.4,.54]),np.array([[-1.6,-.02],[.004,-.32]]))
    points = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[.5,.5]])
    before = p.coords(points)
    np.testing.assert_allclose(ph.install(p,before,2.,np.zeros(8)),before,atol=1.e-14)
    theta = np.array([5.,7.,3.,16.,6.,51.,80.,60.])
    after = ph.install(p,before,2.,theta)
    width,height = p.size(2.)
    assert np.linalg.norm(after[1]-after[0])*2000 == pytest.approx(width)
    assert np.linalg.norm(after[1]-after[2])*2000 == pytest.approx(height+6.)
    assert (after[1]-after[0])@(after[2]-after[1]) == pytest.approx(0.)
    assert ((after[1]-after[0])-(before[1]-before[0]))[1]*2000 == pytest.approx(16.,abs=.002)
    np.testing.assert_allclose(after[4]-before[4],[0.,.0015],atol=1.e-14)


def test_cap_uses_a_local_taper_and_can_extend_the_native_surface(monkeypatch):
    plane = ph.shape.Plane(np.array([0.,.9]),np.array([[-1.,0.],[0.,-.7]]))
    ch = NS(plane=plane,cut=.2,blend=.01,end=.1,m=1.,g=NS(board=[0.]*5+[1.]))
    t = np.array([0.,.2,.3,.5,1.,1.12])
    b = ph.profile(ch,-t)
    np.testing.assert_allclose(b.sum(axis=1),[0.,.5,1.,1.,1.,0.])
    def floor(g,sz):
        assert (sz[:,1]==0.).all()
        return np.c_[sz[:,0],sz[:,0]*0.,sz[:,1]]
    monkeypatch.setattr(ph.shape,"surface",floor)
    h = np.array([30.,10.,0.,0.,0.,52.,90.,60.])
    upper,lower,kick,toe = [ph.edge_xyz(ch,i,t,h) for i in (0,1,4,5)]
    assert upper[3,2] == pytest.approx(1.02)
    np.testing.assert_allclose(upper[:,2]-lower[:,2],.052)
    np.testing.assert_allclose(kick[:,2],.09-.03*t)
    np.testing.assert_allclose(toe[:,2],0.)
    np.testing.assert_allclose(upper[:,:2],toe[:,:2])


def test_bottom_edge_polarity_and_neighbour_agreement():
    raw = np.full((4,3,3,65),128.,float)
    raw[:,:,0,:34] = 70.
    raw[:,:,0,34:] = 206.
    raw[:,:,1,:34] = 151.
    raw[1,:,1] = 110.
    raw[2,0,0] = np.roll(raw[2,0,0],-5)
    raw[2,2,0] = np.roll(raw[2,2,0],4)
    raw[3,:,0] = raw[3,:,0,::-1].copy()
    reason,y = obs.print_edge(raw)
    assert list(reason)==[0,4,6,4]
    assert y[0] == pytest.approx(1.5,abs=.01)


def test_contrasts_never_cross_native_columns_or_mixed_clocks():
    job = NS(v=NS(name="trial"),c=NS(pts=np.array([110,114],np.int64)))
    y = np.array([[1.,2.,3.,np.nan,np.nan,np.nan],[np.nan,np.nan,np.nan,7.,9.,11.],
                  [5.,6.,8.,12.,14.,17.]])
    d = dict(name=np.array(["trial"]*3),side=np.zeros(3,int),y=y,frame=np.array([0,0,1]),
             station=np.array([.1,.3,.7]),x=np.array([130,150,170]),pts=np.array([110,110,114]))
    cfg = dict(edge_sigma_px=[1.]*6,distance_sigma_px=[1.]*5)
    a = ph.sections(job,d,cfg)
    assert a.op.shape == (21,12)
    np.testing.assert_allclose((a.op@a.y)[12:],[1.,1.,1.,2.,4.,2.,2.,2.,3.])
    assert len(a.weight) == 21 and np.all(a.weight > 0.)
    d["pts"][1] += 1
    with pytest.raises((ValueError,RuntimeError,AssertionError),match="wrong native sections"):
        ph.sections(job,d,cfg)


def test_common_and_per_shot_directions_are_distinct():
    cfg = dict(reference_mm=[0.]*8,prior_mm=[5.]*8,roll_sigma_mrad=2.)
    jobs = [None]*2
    _,_,maps,free = ph.parameters(jobs,cfg,"cap")
    assert free==[0,1,5,6,7]
    _,_,maps,free = ph.parameters(jobs,cfg,"joint")
    assert free==list(range(10))
    np.testing.assert_array_equal(maps[0][:-1],maps[1][:-1])
    assert (maps[0]@np.arange(10))[-1]==8
    assert (maps[1]@np.arange(10))[-1]==9


def test_stripe_deduplication_requires_same_exposure():
    old = NS(j=np.array([2,5]),uv=np.array([[600.,870.],[250.,430.]]))
    new = NS(j=np.array([2,3,5,5]),uv=np.array([[607.,870.],[600.,870.],[250.,438.],[251.,431.]]))
    np.testing.assert_array_equal(obs.distinct(old,new,8.),[False,True,True,False])
    with pytest.raises(ValueError):
        obs.distinct(old,new,0.)


def test_camera_comparison_only_changes_verified_precision(monkeypatch,tmp_path):
    old = NS(j=np.array([1,1,2]),uv=np.ones((3,2)),start=np.zeros((3,2)),n=np.eye(3,2),
             name="current",weight=np.ones(3))
    extra = NS(j=np.array([1,1,2,2,2,2,2]),weight=np.ones(7))
    proof = NS(old=old,new=extra,take=np.arange(3),verified=np.array([True,False,False]),
               add=np.array([False,True,True,True,True,True,True]))
    monkeypatch.setattr(obs,"stripe_readings",lambda *args:proof)
    monkeypatch.setattr(ph,"ready",lambda job,*args:job)
    monkeypatch.setattr(ph,"tagged",lambda *args:None)
    job = NS(data=[old],chart=None)
    guarded = ph.stripe_job(job,{}, {},dict(precision_scale=3.,tail_rise=3.),tmp_path)
    np.testing.assert_array_equal(guarded.data[0].weight,[3.,1.,1.])
    np.testing.assert_array_equal(old.weight,[1.,1.,1.])
    fresh = guarded.data[1]
    assert len(fresh.j)==6 and fresh.weight[0]==3.
    assert np.sum(fresh.weight[1:]**2)==pytest.approx(36.)


def test_recover_exact_column_on_a_slanted_projection(monkeypatch):
    class Lens:
        def project(self,core,j,xyz,jac=False):
            m = np.array([[200.,0.,40.],[10.,0.,-240.]])
            return dict(uv=xyz@m.T,status=np.zeros(len(j),int),
                        jacobian_xyz=np.broadcast_to(m,(len(j),*m.shape)))
    def curve(ch,edge,t,theta):
        return np.c_[t,0.*t,theta[0]+.2*t]
    monkeypatch.setattr(ph,"edge_xyz",curve)
    job = NS(chart=NS(),g=NS(core=None))
    y,ok = ph.column(job,2,np.array([8,9,10]),np.array([60.,164.,268.]),
                     np.array([.14,.64,.93]),Lens(),np.array([.2]))
    np.testing.assert_array_equal(ok,[True,True,False])
    np.testing.assert_allclose(y[:2],-48.-38.*np.array([.25,.75]),atol=1.e-6)
