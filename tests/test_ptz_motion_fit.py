"""Control, fixed-address and guard tests for the programme-level motion trial."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_motion_report as report, ptz_motion_trial as trial
from rinkspace.review.ptz_inputs import Camera
from rinkspace.session import ptz_curve_repair as curve, ptz_motion_fit as fit


def camera(n=25):
    ctrl = np.random.default_rng(7).normal(0.,.01,(n+4,3))
    ctrl[:,2] += 7.
    rig = np.zeros(43)
    rig[37] = .016
    return Camera(125+np.arange(n)*7,rig,ctrl,np.arange(n)*.02,-.04,.02)


@pytest.mark.parametrize("source_order", [0,1,2])
@pytest.mark.parametrize("fine", [False,True])
def test_zero_change_keeps_native_curve_and_row_times(source_order,fine):
    c = camera()
    for _ in range(source_order):
        c = curve.bisect(c)
    base, mag, order = fit.chart(c,fine=fine)
    updated = fit.apply(c,base,mag,order,np.zeros(mag.size))
    t = np.linspace(-.008,c.time[-1]+.008,999)
    assert np.allclose(curve.spline_basis(updated,t)@updated.ctrl,curve.spline_basis(c,t)@c.ctrl,
                       atol=1.e-10,rtol=0.)
    assert updated.pts is c.pts and updated.time is c.time and updated.rig is c.rig


def test_bad_clock_and_malformed_support_refused():
    c = camera()
    c.dt *= .9
    with pytest.raises(ValueError,match="support"):
        fit.chart(c)


def test_frozen_exposure_includes_readout_and_neighbouring_interval():
    c = camera()
    base, mag, order = fit.chart(c,fine=True)
    lock = fit.protect_knots(c,base,{c.pts[12]},set(c.pts))
    assert lock.any() and (~lock).any()
    cam = fit.apply(c,base,mag,order,np.repeat(~lock,3).astype(float))
    t = np.linspace(c.time[10]-.008,c.time[14]+.008,67)
    assert np.allclose(curve.spline_basis(cam,t)@cam.ctrl,curve.spline_basis(c,t)@c.ctrl,
                       atol=1.e-10,rtol=0.)
    with pytest.raises(ValueError,match="clock"):
        fit.protect_knots(c,base,{c.pts[10]+1},set(c.pts))


def test_solve_guards_and_honours_fixed_columns():
    H = sparse.eye(3)
    limits = [(sparse.csr_matrix([[1.,1.,0.],[0.,1.,0.]]),np.array([-1.,-.1]),np.array([1.,.1]))]
    g = np.array([-2.,-2.,-5.])
    assert np.allclose(fit.constrained(H,g,limits,[True,True,False]),[.9,.1,0.],atol=1.e-5)
    assert np.array_equal(fit.constrained(H,g,limits,[False]*3),np.zeros(3))


def test_trajectory_bounds_act_on_hidden_subframes():
    c = camera()
    c.ctrl[:,0:2] = 0.
    c.ctrl[:,2] = 7.
    base,mag,_ = fit.chart(c,fine=True)
    motion = np.zeros_like(mag)
    motion[10,0] = 15.
    values = list(fit.trajectory_limits(c,base,mag))
    assert len(values)==3
    assert all(np.all(lo<=0) and np.all(hi>=0) for _,lo,hi in values)
    assert any(np.any(abs(M@motion.ravel())>1.) for M,_,_ in values)


def test_patch_identity_ranking_and_last_frame():
    c = camera()
    f = SimpleNamespace(paths={1:dict(layer="advertisement",kind=8)},
                        exact=lambda name,points:np.c_[points,points,points])
    r = dict(pts=c.pts[0],reference=2,measured_x="-4",measured_y=".25",axis_ratio=.02)
    rows = fit.patch_rows(c,f,[r,dict(r,axis_ratio=0.)])
    assert 0 < rows["mass"][1] < rows["mass"][0]
    assert np.array_equal(rows["uv"][0],[-4.,.25])
    with pytest.raises(ValueError,match="clock"):
        fit.patch_rows(c,f,[dict(r,pts=c.pts[-1])])
    with pytest.raises(ValueError,match="point"):
        fit.patch_rows(c,f,[dict(r,reference=-1)])


def test_constant_motion_preserved_and_incoherent_link_downweighted():
    i = np.array([0,0,0,1,1])
    e = np.array([[10.,-5.],[10.,-5.],[-4.,2.],[0.,0.],[0.,0.]])
    wt = fit.balanced_residual(i,e,2,.8)
    assert np.allclose(wt[[0,1,3,4]],1.) and wt[2]<.01


def test_grid_pair_uses_identical_signed_addresses_and_requires_remeasurements():
    def site(t,x,y):
        return dict(pts=t,limit=4.,first=x,second=y,reason="rail_offset",material="top",
                    programme="p",mount="m",shot="k")
    initial = [site(t,5.,5.) for t in range(5)]+[site(5,3.,5.)]
    current = [site(t,5.,5.) for t in range(1,6)]
    result = report.dual_changes(initial,current,1)
    assert result["missing"]==[("rail_offset","top",0)]
    assert result["new"]==[("rail_offset","top",5)] and len(result["crossings"])==1


def test_same_window_loss_stays_in_review_even_when_flags_shrink():
    row = dict(shot="k",programme="p",level="check",evidence="measured",reason="rail_offset",
               material="top",first_pts=100,last_pts=120,peak_pts=110,peak_px=7.,severity=1.75,exposures=3,mount="m")
    status = {100:"clear",110:"weak",120:"check"}
    partial = dict(row,first_pts=120,peak_pts=120,exposures=1)
    q = report.burden([row],[partial],status,[dict(row,status="partial")],10)
    assert (q["to_weak"],q["to_clear"],q["exposures"],q["retained_exposures"])==(1,1,1,3)


def test_selection_rejects_deterioration_despite_apparent_gain():
    base = dict(visits=3,exposures=10,retained_visits=3,retained_exposures=10,checks=16,intervals=7)
    row = dict(base,safe=True,crossed=0,new_motion=0,exposures=7)
    assert report.eligible(base,row)
    for key,value in (("safe",False),("crossed",1),("new_motion",1),("visits",4),("intervals",8)):
        assert not report.eligible(base,dict(row,**{key:value}))


def test_risk_ledger_keeps_distinct_materials_and_missing_data():
    a = ("ice_offset","left",25)
    b = ("ice_offset","right",25)
    result = trial.risk_rows({a:(3.95,4.), b:(4.5,4.)},{a:(4.01,4.)})
    assert {(r["kind"],tuple(r["address"])) for r in result}=={("new",a),("missing",b)}


def test_profiles_compare_the_same_programme_without_crossing_arms():
    assert trial.variants({"motion_profile":"spatial"})==("native","fine")
    assert trial.variants({"motion_profile":"standard"})==("joint","control","protected","flow")


def test_fixed_patch_prediction_is_relative_in_both_axes():
    c = camera()
    class Core:
        @staticmethod
        def project_motion(rig,ctrl,first,dt,height,time,world):
            return dict(uv=world[:,:2]+time[:,None]*[100.,-150.],status=np.zeros(len(time),int))

    rows = dict(frame=np.array([0,4]), xyz=np.array([[45.,18.,0.],[6.,11.,0.]]),
                uv=np.array([[2.,-3.],[1.,-4.]]))
    got = fit.patch_residual(c,SimpleNamespace(core=Core()),rows)
    assert np.allclose(got,[[0.,0.],[1.,1.]])


def test_protection_collects_risk_addresses_before_solving_again():
    risk = dict(clear=[5],direct=[["print","a",10]],witnesses=[],primary=[dict(address=["flow","",20])],
                supplemental=[],severe=[],tail=[],missed_flow=[50],
                materials=[dict(first_pts=25,last_pts=30),dict(layer="print")],local=[[35,45]])
    assert trial.protection_times(risk,5)=={5,10,20,25,30,35,40,45,50}


def test_review_rejects_crossings_even_with_a_smaller_queue():
    r = dict(arm="fine",review_pass=False)
    assert report.choose({"fine":r})=="baseline"
    passed = dict(arm="native",review_pass=True,retained_exposures=90,exposures=88,
                  visits=4,checks=94,clear=60,motion=5)
    assert report.choose({"fine":r,"native":passed})=="native"
