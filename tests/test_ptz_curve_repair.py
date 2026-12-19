"""Integer exposure ledgers and bounded cubic changes between decoded frames."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import BSpline

from rinkspace.review.ptz_inputs import Camera
from rinkspace.review import ptz_optics_limits as ol
from rinkspace.session import ptz_curve_repair as cp


def camera():
    t=np.array([0,1,2,3,4,6,7,8,9,10,11,12])*.02
    u=np.arange(-3,16,dtype=float)
    ctrl=np.c_[u*.01,u*.002,np.full(len(u),np.log(1200.))]
    rig=np.zeros(43)
    rig[24:28]=[1200.,1.25,959.5,539.5]
    rig[37]=.016
    return Camera(196608+np.arange(len(t))*256,rig,ctrl,t,-.06,.02)


def evaluate(a,t):
    return cp.spline_basis(a,t)@a.ctrl


def test_native_pts_gap_is_distinct_from_local_knot_spacing():
    a=camera()
    a.ctrl[8,:2]+=[.03,-.04]
    a.ctrl[0]=[-10.,1.,2000.]
    b=cp.natural_controls(a)
    np.testing.assert_allclose(evaluate(b,a.time),evaluate(a,a.time),atol=1e-10)
    assert np.linalg.norm(np.diff(b.ctrl,2,0))<np.linalg.norm(np.diff(a.ctrl,2,0))
    assert np.array_equal(b.pts,a.pts)
    assert b.time[5]-b.time[4]==pytest.approx(.04)
    with pytest.raises(ValueError):
        cp.natural_controls(replace(a,time=a.time[::-1]))


def test_subdivision_preserves_rows_and_intervals():
    a=camera()
    rng=np.random.default_rng(558)
    a.ctrl+=rng.normal(scale=.005,size=a.ctrl.shape)
    p=np.linspace(-.008,.248,193)
    b=cp.bisect(cp.bisect(a))
    np.testing.assert_allclose(evaluate(a,p),evaluate(b,p),atol=1.e-12)
    assert b.dt==a.dt/4 and b.first==a.first
    assert np.array_equal(a.pts,b.pts)


def test_motion_bounds_include_subknot_and_off_grid_extrema():
    a=camera()
    a.ctrl[6:11,1]+=[0.,-.041,.06,-.013,.002]
    a.ctrl[6:9,2]+=[.11,-.07,.02]
    out=cp.intervals(a,subdivisions=7)
    u=np.linspace(0.,1.,2601)
    t=a.time[:-1,None]*(1.-u)+a.time[1:,None]*u
    sp=BSpline(np.arange(-2,len(a.ctrl)+2),a.ctrl,3)
    pos=sp((t-a.first)/a.dt)
    fx=np.exp(.5*(pos[:,0,2]+pos[:,-1,2]))
    s=np.c_[fx,fx,fx*0+960.]
    r=(pos-pos[:,:1])*s[:,None,:]
    dr=r-u[None,:,None]*r[:,[-1]]
    v=r[:,-1]/out["chord"][:,None]
    side=dr-(v[:,None]*dr).sum(2)[:,:,None]*v[:,None]
    speed=np.diff(r,axis=1)*(len(u)-1)
    for name,value in (("side_bound",side),("error_bound",dr),("speed_bound",speed)):
        assert (np.linalg.norm(value,axis=2).max(1)<=out[name]+1e-7).all()
    assert (-(speed*v[:,None]).sum(2).min(1)<=out["reverse_bound"]+1e-6).all()
    assert out["side_bound"].max()>20.
    assert len(out["extra"])==len(a.pts)-1


def test_rolling_projection_uses_row_times_for_all_correction_columns():
    a=camera()
    take=np.arange(1,9)
    active=np.zeros(len(a.pts)-1,bool)
    active[3]=True
    d=np.zeros((len(active),3))
    d[3]=[.023,.004,-.002]
    curve,eff,scale=cp.row_model(a,take,active,d,3,.23,active&False)
    x=np.linspace(-1.,1.,3*len(take)+1)
    b=curve(x)
    ref=evaluate(a,a.time)
    ref[take]+=x[:-1].reshape(-1,3)/scale
    np.testing.assert_allclose(evaluate(b,a.time),ref,atol=1e-9)
    i=np.repeat([2,3,4,5],3)
    uv=np.tile(np.array([[600.,0],[750.,520.],[870.,1079.]]),(4,1))
    J=np.random.default_rng(204).normal(size=(len(i),2,3))*1200.
    at=a.time[i]+(uv[:,1]/1079.-.5)*a.rig[37]
    exact=evaluate(b,at)-evaluate(curve(x*0),at)
    effect=eff(i,uv,J)
    np.testing.assert_allclose(effect@x,np.einsum("nij,nj->ni",J,exact),atol=1.e-8)
    assert np.max(abs(effect[:,:,-1]))>1.
    assert np.array_equal(a.pts,b.pts)


def test_motion_jump_requires_independent_inliers_and_direction(monkeypatch):
    a=camera()
    n=len(a.pts)-1
    active=np.ones(n,bool)
    monkeypatch.setattr(cp,"departures",lambda cam:(active,np.ones((n,3)),None,None))
    ref=np.tile([10.,0.,0.,0.],(n,1))
    speed=ref*2
    speed[0]=0.
    speed[1,1]=9.
    speed[2]=ref[2]
    visible=active.copy()
    visible[3]=False
    packet=dict(possible=active,observed=visible,ref=ref,velocity=speed)
    np.testing.assert_array_equal(np.flatnonzero(cp.cadence(a,packet)[0]),np.arange(4,n))
    np.testing.assert_array_equal(np.flatnonzero(cp.plateaus(packet)),[0])


def test_hold_cannot_reverse_across_stationary_exposure():
    a=camera()
    a.ctrl[5:9,0]=[.02,.03,.03,.02]
    n=len(a.time)
    hold=np.zeros(n-1,bool)
    hold[2]=True
    model,_,_=cp.row_model(a,np.arange(n),hold&False,np.zeros((n-1,3)),3,.23,hold)
    b=model(np.zeros(3*n))
    np.testing.assert_allclose(evaluate(a,a.time),evaluate(b,a.time),atol=1.e-9)
    assert cp.intervals(b)["extra"][2]<1.e-8


def test_full_lens_guard_accounts_for_focal_extrema_and_padding():
    a=camera()
    a.ctrl[0,2]=600.
    a.ctrl[6:9,2]+=[.18,-.21,.07]
    lo,hi=ol.zoom_interval(a)
    p=evaluate(a,np.linspace(-.008,.248,4001))[:,2]
    assert lo<=p.min()+1.e-11 and hi>=p.max()-1.e-11
    assert hi<8.
    assert ol.disk_margin(a.rig,(lo,hi))[0]>0.
    a.rig[31]=-1.
    assert ol.disk_margin(a.rig,(lo,hi))[0]<0.
    with pytest.raises(ValueError):
        ol.disk_margin(a.rig,(hi,lo))


def test_endpoint_seed_requires_independent_spatial_motion_and_keeps_middle_exposures():
    cam=camera()
    n=len(cam.time)
    live=np.tile([10.,1.,.5,0.,50.,4.],(n-1,1))
    v=dict(velocity=live,ref=live[:,:4].copy(),observed=np.zeros(n-1,bool),stride=np.diff(cam.time)/cam.dt)
    d=np.tile([.01,.002,0.],(n-1,1))
    take=np.arange(n)
    scale=np.tile([1200.,1200.,960.],(n,1))
    active=np.zeros(n-1,bool)
    hold=np.zeros_like(active)
    def seed():return cp.endpoint_seed(cam,v,take,scale,d,active,hold)
    x=seed()
    np.testing.assert_allclose(x[0],[12.,2.4,0.])
    np.testing.assert_allclose(x[-1],-x[0])
    assert not x[1:-1].any()
    live[-1,5]=2
    v["observed"][0]=True
    assert not seed().any()
    v["observed"][0]=False
    live[0,0]+=12.
    assert not seed().any()
    live[0,0]-=12.
    hold[0]=True
    assert not seed().any()
    hold[:]=False
    active[0]=True
    assert not seed().any()



def test_confirmed_repeat_preserves_pts_real_gaps_and_other_poses():
    c=camera()
    duplicate=np.zeros(len(c.pts)-1,bool)
    assert cp.exposure_chart(c,c,duplicate) is c
    duplicate[2]=True
    a=cp.exposure_chart(c,c,duplicate)
    np.testing.assert_array_equal(a.pts,c.pts)
    np.testing.assert_array_equal(a.time,cp.exposure_times(c.time,duplicate))
    assert a.time[3]==a.time[2] and a.time[5]-a.time[4]==pytest.approx(.04)
    y=evaluate(c,c.time)
    y[2:4]=np.mean(y[2:4],axis=0)
    np.testing.assert_allclose(evaluate(a,a.time),y,rtol=0.,atol=1.e-10)
    with pytest.raises(ValueError):cp.exposure_chart(c,c,duplicate[:-1])
    with pytest.raises(ValueError):cp.exposure_times(c.time,np.ones_like(duplicate))
    with pytest.raises(ValueError):cp.exposure_times(c.time,duplicate.astype(int))


def test_both_material_lists_enter_one_exposure_at_a_confirmed_hold(monkeypatch):
    from types import SimpleNamespace
    c=camera()
    n=len(c.pts)-1
    frame=np.array([0,2,2,3,4,n])
    sample=SimpleNamespace(a=dict(frame=frame,uv=np.ones((len(frame),2))),f=object(),normal=np.arange(len(frame)))
    repeated=np.zeros(n,bool)
    repeated[2]=True
    velocities=np.zeros((n,6))
    velocities[~repeated,0]=4.
    tracked=np.zeros((n,10))
    tracked[:,0]=np.arange(n)
    rec=dict(velocity=velocities,stride=np.ones(n),ref=np.ones((n,4))*5.,
             observed=np.ones(n,bool),possible=np.ones(n,bool),checked=np.arange(n),capture=tracked)
    def joint(cam,b,station,packet,**kw):
        np.testing.assert_array_equal(b.a["frame"],[0,2,2,2,3,n-1])
        np.testing.assert_array_equal(station,np.arange(len(frame)))
        np.testing.assert_array_equal(packet["capture"][:,0],np.arange(n-1))
        np.testing.assert_array_equal(packet["checked"],np.arange(n-1))
        assert len(cam.pts)==n and np.all(np.diff(cam.time)>0)
        values=np.arange(n*3,dtype=float).reshape(n,3)
        return cam,dict(edge_seed=values,correction=values,held=np.zeros(n-1,bool),jumps=np.zeros(n-1,bool),
                        strength=np.ones(n-1))
    monkeypatch.setattr(cp,"joint_rows",joint)
    solved,info,start=cp.exposure_rows(c,sample,np.arange(len(frame)),rec,repeated)
    np.testing.assert_array_equal(solved.pts,c.pts)
    np.testing.assert_array_equal(solved.time,start.time)
    np.testing.assert_array_equal(info["held"],repeated)
    np.testing.assert_array_equal(info["edge_seed"][2],info["edge_seed"][3])
    assert info["strength"][2]==0 and info["strength"].sum()==n-1
    rec["observed"][2]=False
    with pytest.raises(ValueError):cp.exposure_rows(c,sample,np.arange(len(frame)),rec,repeated)


def test_excess_projection_solver_uses_newly_crossed_limits_and_signed_residuals():
    from scipy import sparse
    from scipy.optimize import minimize
    rng=np.random.default_rng(1701)
    M=rng.normal(size=(12,4))
    H=M.T@M+np.eye(4)
    g=np.array([20.,15.,-35.,5.])
    J=rng.normal(size=(27,4))
    e=rng.normal(size=27)
    cap=rng.uniform(.1,1.5,27)
    weight=rng.uniform(.1,9.,27)
    def energy(x):
        return .5*x@H@x+x@g+.5*weight@np.maximum(0.,abs(e+J@x)-cap)**2
    ref=minimize(energy,np.zeros(4),method="BFGS")
    plain=cp.bounded_drift(sparse.csr_matrix(H),g,None)
    np.testing.assert_allclose(plain,-np.linalg.solve(H,g))
    guarded=cp.bounded_drift(sparse.csr_matrix(H),g,[(sparse.csr_matrix(J),e,cap,weight)])
    assert energy(guarded)<energy(plain) and abs(energy(guarded)-ref.fun)<1.e-8
    flip=cp.bounded_drift(sparse.csr_matrix(H),g,[(sparse.csr_matrix(-J),-e,cap,weight)])
    np.testing.assert_allclose(flip,guarded,atol=1.e-9)


def test_motion_bound_keeps_full_reference_and_a_positive_mass_for_large_disagreement():
    from scipy import sparse
    system=(sparse.eye(3),np.zeros(3),np.ones((1,3)))
    row=("line",sparse.eye(3),np.array([1.,2.,50.]),np.ones(3),np.array([-.1,-4.,2.]))
    anchored,bounds=cp.constrain_drift(system,[row],dict(weights={"line":.2}),dict(line=[1.5,.5,.3]))
    np.testing.assert_allclose(bounds[0][2],[1.5,4.5,2.5])
    assert 0<bounds[0][3][2]<bounds[0][3][0]
    assert (anchored[1]>0.).all()
    with pytest.raises(ValueError,match="unknown"):cp.constrain_drift(system,[row],dict(weights={"line":.2}),dict(foreign=[2.,1.,3.]))


def test_absolute_motion_rows_follow_the_predicted_rolling_row_time(monkeypatch):
    c=camera()
    xyz=np.ones((2,3))
    uv=np.array([[80.,0.],[50.,1079.]])
    J=np.tile([[2.,3.,4.],[1.,2.,3.]],(2,1,1))
    monkeypatch.setattr(cp,"measured_frame",lambda *a:(uv,J))
    samples=dict(frame=np.array([4,4]),xyz=xyz,uv=uv+2.,n=np.eye(2),mass=np.ones(2),base=np.ones(2))
    _,A,err,_,_=next(cp.absolute_rows(c,c,None,np.ones_like(c.ctrl),[("edge",samples)]))
    np.testing.assert_allclose(err,[-2.,-2.])
    b=cp.spline_basis(c,c.time[4]+c.rig[37]*np.array([-.5,.5]))
    np.testing.assert_allclose(A@c.ctrl.ravel(),np.sum((b@c.ctrl)*J[[0,1],[0,1]],axis=1))


def test_coarse_centres_and_sparse_basis_jacobian():
    from scipy import sparse
    t=np.arange(12)*.02
    u=np.arange(-2,14,dtype=float)
    ctrl=np.c_[np.sin(u*.4)*.02,np.cos(u*.3)*.01,np.full(len(u),np.log(1500.))]
    rig=np.zeros(43)
    rig[24:28]=[1500.,1.2,959.5,539.5]
    rig[37]=.015
    c0=Camera(1000+np.arange(12)*256,rig,ctrl,t,-.04,.02)
    sub=cp.bisect(cp.bisect(c0))
    back=cp.to_coarse_centres(sub)
    assert back.dt==pytest.approx(.02) and np.array_equal(back.pts,c0.pts)
    np.testing.assert_allclose(evaluate(back,t),evaluate(sub,t),atol=1.e-10)
    take=np.array([2,3,4,5])
    jump=np.array([3])
    controls=cp.centre_basis(back,take,jump)
    scale_vars=np.tile([1500.,1500.,960.],(len(take)+len(jump),1))
    frame=np.array([2,3,4,5])
    uv=np.array([[300.,100.],[900.,540.],[1400.,980.],[600.,250.]])
    J=np.random.default_rng(77).normal(size=(4,2,3))*1000.
    A=cp._sparse_basis_jacobian(back,sparse.csr_matrix(controls),frame,uv,J,scale_vars)
    state=np.linspace(-.5,.5,3*controls.shape[1])
    moved=replace(back,ctrl=back.ctrl+controls@(state.reshape(-1,3)/scale_vars))
    at=back.time[frame]+(uv[:,1]/1079.-.5)*back.rig[37]
    exact=np.einsum("nij,nj->ni",J,evaluate(moved,at)-evaluate(back,at)).ravel()
    np.testing.assert_allclose(A@state,exact,atol=1.e-9)
