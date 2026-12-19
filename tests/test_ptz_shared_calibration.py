"""Physical parameter scope, simultaneous guards and fixed-column calibration accounting."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_calibration_trial as trial
from rinkspace.session import ptz_shared_calibration as fit


def camera():
    r = np.zeros(43)
    r[:9] = np.eye(3).ravel()
    r[9:15] = [0.,0.,1.,1.,0.,0.]
    r[24:28] = [2400.,1.,960.,540.]
    r[37:39] = [.01,8.]
    return r


def test_shared_rig_chart_preserves_readout_and_separates_optics():
    base = camera()
    assert not set(fit.LENS) & set(fit.HEAD)
    assert set(fit.ARMS["joint"]) == set(fit.NAMES) - {"readout"}
    for arm,names in fit.ARMS.items():
        x = np.array([.3 if h in names else 0. for h in fit.NAMES])
        r = fit.change(base,x,60.)
        assert r[37] == base[37]
        if arm == "lens":
            np.testing.assert_array_equal(r[:22],base[:22])
        if arm == "installation":
            np.testing.assert_array_equal(r[22:],base[22:])
        assert not np.array_equal(r,base)
        pan = r[:9].reshape(3,3) @ r[9:12]
        assert pan @ r[12:15] == pytest.approx(0.,abs=1.e-10)
    with pytest.raises(ValueError,match="readout"):
        fit.change(base,np.ones(len(fit.NAMES)),60.)
    np.testing.assert_array_equal(base,camera())


def problem(e, fixed, col, rows):
    J = np.zeros((len(e),len(fit.NAMES)))
    J[:,fit.NAMES.index(col)] = rows
    return dict(fixed=np.array(fixed,bool),residual=np.array(e,float),jac=J,weight=np.full(len(e),200.))


@pytest.mark.parametrize("sign", [-1.,1.])
def test_zero_crossing_protects_siblings_in_both_directions(sign):
    target = problem([10.*sign],[False],"pivot_x",[-10.])
    sibling = problem([3.8*sign],[False],"pivot_x",[2.])
    packets = [target,sibling]
    H, g = fit.normal(packets)
    raw, guarded, trace = fit.fit(packets,(H,g),"installation")
    j = fit.NAMES.index("pivot_x")
    assert sign*raw[j] > .1
    assert 0. < sign*guarded[j] < .1
    assert trace["faces"] and fit.violation(sibling,guarded) is None
    _, inactive, _ = fit.fit(packets,(H,g),"lens")
    assert inactive[j] == 0.


def test_fixed_landmarks_guard_the_length_not_just_the_two_coordinates():
    fixed = problem([2.7,2.7],[True],"cx",[1.,1.])
    target = problem([12.],[False],"cx",[-10.])
    group = [fixed,target]
    raw, safe, _ = fit.fit(group,fit.normal(group),"lens")
    def error(step):
        return fit.distances(fixed["residual"]+fixed["jac"]@step, fixed["fixed"])[0]
    assert error(raw) > 4.
    assert 3.82 < error(safe) < 4.


def test_interleaved_fixed_landmarks_retain_row_order():
    mask = np.array([False,True,False,True])
    got = fit.distances(np.array([-2.,3.,-7.,5.,4.,12.]),mask)
    np.testing.assert_allclose(got,[2.,5.,7.,13.])


def test_paired_material_is_a_target_and_does_not_replace_source_guards():
    sample = problem([3.9,10.],[False],"k1",[1.,-15.])
    _, step, _ = fit.fit([sample],fit.normal([sample]),"lens")
    assert 0. < step[fit.NAMES.index("k1")] < .1


def test_frozen_station_uses_normal_of_current_camera():
    f = NS(core=None,keys=["path"],at=lambda key,s:(np.zeros((len(s),3)),np.tile([1.,0.,0.],(len(s),1))))
    def cam(slope):
        J = np.array([[[1.,0.,0.],[slope,1.,0.]]])
        return NS(project=lambda *args,**kw:dict(status=np.zeros(1),uv=np.array([[0.,0.]]),jacobian_xyz=J))
    a = dict(frame=np.array([0]),path=np.array([0]),fixed=np.array([False]),uv=np.array([[3.,4.]]))
    response = fit.observations(f,cam(0.),a,dict(station=np.array([.25])))
    assert response(cam(0.))[0] == 4.
    assert response(cam(1.))[0] == pytest.approx(1./np.sqrt(2.))


def test_grouping_keeps_nonadjacent_cuts_in_one_installation():
    m = trial.mounts(dict(shots={"first":{"mount":"high"}, "other":{"mount":"low"}, "last":{"mount":"high"}}))
    assert m == {"high":["first","last"], "low":["other"]}


def test_require_both_reductions_and_zero_new_crossings_with_integer_rounding():
    baseline = dict(guarded_visits=31,guarded_exposures=111)
    goals = trial.targets(baseline)
    assert goals == dict(guarded_visits=27,guarded_exposures=99)
    row = dict(goals,risk_crossed=0)
    assert trial.verdict(baseline,row)["passed"]
    for key in row:
        changed = dict(row)
        changed[key] += 1
        assert not trial.verdict(baseline,changed)["passed"]
