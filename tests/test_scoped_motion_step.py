import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from calibration.program_tracking.body_tracking.programme_source_step import SourceMargins, project_box_halfspaces
from calibration.program_tracking.body_tracking.scoped_motion_domains import local_surface_regressions
from calibration.program_tracking.body_tracking.scoped_motion_step import (
    metric_step, reduce_domains, relative_rotations, target_observations,
)


@pytest.fixture
def slsqp(monkeypatch):
    monkeypatch.setitem(sys.modules, 'clarabel', None)
    return metric_step


def test_slsqp_optimizes_from_a_feasible_initial_step(slsqp):
    hessian = np.diag([1., 4.])
    gradient = np.array([-2., -4.])
    matrix = csr_matrix([[1., 1.]])
    step, report = slsqp(hessian, gradient, -np.ones(2)*3, np.ones(2)*3,
                         matrix, np.ones(1), [], initial=np.zeros(2))
    assert report['success'] and report['halfspaces'] == 1
    assert report['max_constraint_excess'] <= 1.e-8
    np.testing.assert_allclose(step, [.4, .6], atol=2.e-7)


def test_slsqp_recovers_from_an_infeasible_initial_step(slsqp):
    balls = [(np.eye(2), np.zeros(2), 1., 'disk')]
    step, report = slsqp(np.eye(2), [-2., 0.], -np.ones(2), np.ones(2),
                         csr_matrix([[1., 0.]]), np.array([.5]), balls, initial=[1., 1.])
    assert report['success'] and report['norms'] == report['halfspaces'] == 1
    assert report['max_constraint_excess'] <= 1.e-8
    np.testing.assert_allclose(step, [.5, 0.], atol=2.e-6)


def test_slsqp_empty_working_set_solves_unconstrained_quadratic(slsqp):
    hessian = np.array([[3., 1.], [1., 2.]])
    gradient = np.array([-4., 1.])
    step, report = slsqp(hessian, gradient, -np.ones(2)*5, np.ones(2)*5,
                         csr_matrix((0, 2)), np.empty(0), [], initial=[0., 1.])
    assert report['success'] and report['working_solves'] == 1
    np.testing.assert_allclose(step, np.linalg.solve(hessian, -gradient), atol=2.e-7)


def test_slsqp_reports_infeasible_halfspaces(slsqp):
    step, report = slsqp(np.eye(1), np.array([-1.]), np.array([-2.]), np.array([2.]),
                         csr_matrix([[1.], [-1.]]), np.array([0., -1.]), [], initial=[.5])
    assert not report['success'] and report['message']
    assert report['max_constraint_excess'] == pytest.approx(max(step[0], 1.-step[0]))


def test_slsqp_and_clarabel_agree_on_mixed_domains(monkeypatch):
    clarabel = pytest.importorskip('clarabel', reason='The cross-backend comparison needs Clarabel')

    hessian = np.eye(3)
    gradient = np.array([-4., -3., -2.])
    lower, upper = -np.ones(3)*5, np.array([1., 5., 5.])
    matrix, slack = csr_matrix([[0., 1., 0.]]), np.array([.6])
    balls = [(np.eye(3)[1:], np.zeros(2), 1., 'disk')]
    args = hessian, gradient, lower, upper, matrix, slack, balls
    conic, conic_report = metric_step(*args, initial=np.zeros(3))
    assert conic_report['method'] == 'sparse second-order cone'
    monkeypatch.setitem(sys.modules, clarabel.__name__, None)
    step, report = metric_step(*args, initial=np.zeros(3))
    for q, receipt in [(conic, conic_report), (step, report)]:
        excess = max(0., max(lower-q), max(q-upper), (matrix@q-slack).max(), np.linalg.norm(q[1:])-1.)
        assert receipt['success'] and excess <= 1.e-8
        assert receipt['max_constraint_excess'] == pytest.approx(excess, abs=1.e-12)
        np.testing.assert_allclose(q, [1., .6, .8], atol=2.e-7)
    cost = lambda q: q @ hessian @ q / 2 + gradient @ q
    assert cost(step) == pytest.approx(cost(conic), abs=1.e-8)


@pytest.mark.parametrize(('value', 'converged'), [(0., False), (2., True), (np.nan, True)])
def test_slsqp_rechecks_result_and_status(slsqp, monkeypatch, value, converged):
    from calibration.program_tracking.body_tracking import scoped_motion_step

    fit = SimpleNamespace(x=np.array([value]), success=converged, fun=value, message='test status')
    monkeypatch.setattr(scoped_motion_step, 'minimize', lambda *a, **kw: fit)
    args = np.eye(1), np.zeros(1), -np.ones(1), np.ones(1), csr_matrix((0, 1)), np.empty(0), []
    if not np.isfinite(value):
        with pytest.raises(ArithmeticError, match='Nonfinite'):
            slsqp(*args)
    else:
        _, report = slsqp(*args)
        assert not report['success'] and report['message']
        assert report['max_constraint_excess'] == max(0., value-1.)


def test_nonphase_proposal_rejects_a_feasible_but_unconverged_step(monkeypatch, tmp_path, slsqp):
    from calibration.program_tracking.body_tracking import (
        programme_guard_proposals, programme_source_step, scoped_motion_domains, scoped_motion_step,
    )

    # One real root column and no source rows. Isolate the caller's decision
    # from the camera, mesh and detector while still writing its normal receipt.
    x = np.zeros(18)
    column = csr_matrix(([1.], ([0], [17])), shape=(1, len(x)))
    empty = csr_matrix((0, len(x)))
    margins = SourceMargins(empty, np.empty(0), [], [])
    measurements = ([], [], [], empty, [], [], [], empty)
    problem = SimpleNamespace(active_parameter_indices=np.array([17]), log=io.StringIO(),
                              body=SimpleNamespace(state=SimpleNamespace(knots=np.arange(5.))),
                              reference=SimpleNamespace(p={'pts': [0], 'time_base': (1, 12800)}),
                              binding=SimpleNamespace(ratio=1.))
    guards = SimpleNamespace(baseline=None, turn_before=None, torso_before=None, check=None, joint_peaks=None,
                             surface_peak=None, flight_guard=None, dense_flight_guard=None, cavity_trial_guard=None)
    spec = dict(control_tracks={'-1': [0., 4.]}, sha256='synthetic', root_box_m=1., rotation_box_deg=1.,
                run_comparison_trials=False)
    monkeypatch.setattr(scoped_motion_step, 'target_terms',
                        lambda *args: (np.empty(0), empty, measurements, []))
    monkeypatch.setattr(programme_source_step, 'all_source_margins', lambda *args: margins)
    monkeypatch.setattr(programme_guard_proposals, 'ProgrammeGuardProposals',
                        lambda *args, **kwargs: SimpleNamespace(margins=margins))
    monkeypatch.setattr(scoped_motion_domains, 'ScopedMotionDomains',
                        lambda *args: SimpleNamespace(blocks=lambda *args: (margins, None)))
    monkeypatch.setattr(scoped_motion_step, 'minimize', lambda *args, **kwargs:
                        SimpleNamespace(x=np.zeros(1), fun=0., success=False, message='iteration limit'))
    with pytest.raises(ArithmeticError, match='iteration limit'):
        scoped_motion_step.scoped_proposals(problem, dict(jac=column, residual=np.ones(1)), x,
                                            guards, None, None, spec, tmp_path)
    receipt = json.loads((tmp_path / 'scoped_directions.json').read_text(encoding='utf8'))['solvers']['constrained']
    assert not receipt['success'] and receipt['max_constraint_excess'] == 0.


def test_constraint_is_solved_in_the_reprojection_metric():
    hessian = np.diag([1., 100.])
    gradient = -hessian @ np.array([2., 1.])
    lower, upper = np.full(2, -3.), np.full(2, 3.)
    matrix, slack = csr_matrix([[1., 1.]]), np.array([1.])
    legacy, _ = project_box_halfspaces(np.array([2., 1.]), lower, upper, matrix, slack)
    step, receipt = metric_step(hessian, gradient, lower, upper, matrix, slack, [])
    np.testing.assert_allclose(step, [2/101, 99/101], atol=2e-7)
    assert receipt['max_constraint_excess'] < 1.e-8
    cost = lambda x: x@hessian@x/2 + gradient@x
    assert cost(step) < cost(legacy) - 40.


def test_norm_constraint_includes_motion_tangent_to_the_initial_gradient():
    lower, upper = np.full(2, -3.), np.full(2, 3.)
    # x[1] is invisible to a first-order norm plane at the parent state.
    balls = [(np.eye(2), np.array([1., 0.]), 1., 'flight')]
    step, receipt = metric_step(np.eye(2), np.array([0., -2.]), lower, upper,
                                csr_matrix((0, 2)), np.empty(0), balls)
    np.testing.assert_allclose(step, [-1+1/np.sqrt(5), 2/np.sqrt(5)], atol=2.e-7)
    assert receipt['max_constraint_excess'] < 1.e-8


def test_relative_rotation_uses_both_spline_supports_in_the_saved_right_chart():
    from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots, _exp
    from calibration.program_tracking.body_tracking.sequence_skate_state import SequenceState

    knots = clamped_cubic_knots([0., .02, .23, .28, .46, .5])
    count = len(knots)-4
    random = np.random.default_rng(19)
    ref = SimpleNamespace(absolute_curve=AbsoluteMotionCurve(
        knots, np.zeros((count, 3)), _exp(random.normal(scale=.32,size=(count,22,3)))))
    state = SequenceState(ref, (0., .5))
    x = np.r_[np.zeros(17),random.normal(scale=.08,size=state.size)]
    times = [[.21,.31],[.05,.115]]
    tracks = np.array([4,8])
    _, matrix = relative_rotations(state,x,times,tracks,jacobian=True)
    direction = random.normal(size=len(x))
    eps = 2.e-6
    numerical = (relative_rotations(state,x+eps*direction,times,tracks)[0]
                 -relative_rotations(state,x-eps*direction,times,tracks)[0])/(2*eps)
    np.testing.assert_allclose(matrix@direction,numerical.ravel(),rtol=3.e-6,atol=3.e-8)
    actual_tracks = ((matrix.indices-20)%69)//3
    assert set(actual_tracks) == set(tracks)


def test_cavity_norm_only_reduces_frozen_nonzero_residual_without_halfspaces():
    ball = dict(source_id='right_foot_cavity', labels=['right_foot_cavity'],
                offset=np.array([[3.,4.]]),radius=[5.],jacobian=csr_matrix([[1.],[0.]]))
    domains = SourceMargins(csr_matrix((0,1)),np.empty(0),[],[ball])
    J, b, _, balls = reduce_domains(domains,np.array([0]),np.array([1.]),np.array([-2.]),np.array([2.]))
    assert J.shape==(0,1) and b.shape==(0,)
    jac, residual, radius, label = balls[0]
    np.testing.assert_allclose(jac, [[1./3]])
    np.testing.assert_allclose(residual, [1.])
    np.testing.assert_allclose(radius, 1.)
    assert label=='right_foot_cavity'


def test_source_only_holdout_does_not_require_a_detector_derivative():
    body=SimpleNamespace(frames=np.array([0,1]),of=np.array([0]),model_oj=np.array([14]))
    problem=SimpleNamespace(body=body,reference=SimpleNamespace(p={'pts':np.array([1039104,1039360])}))
    fit=dict(pts=1039104,joint=14)
    holdout=dict(pts=1039360,joint=15,fit=False)
    frames,joints,points,rows=target_observations(problem,{'image_regions':[fit,holdout]})
    np.testing.assert_array_equal(frames,[0])
    np.testing.assert_array_equal(joints,[14])
    assert points==[0] and rows==[fit]
    with pytest.raises(ValueError,match='1039360'):
        target_observations(problem,{'image_regions':[fit,dict(holdout,protect_projection=True)]})


def test_collar_recheck_uses_each_reviewed_sample_and_semantic_pair():
    geometry=SimpleNamespace(part_names=['left_shank','left_boot','right_boot'],parts=np.array([0,1,2]))
    scan=dict(source_seconds=np.array([81.38,81.39,81.40]),sample=np.array([0,1,1,2]),
              face_a=np.array([0,1,0,1]),face_b=np.array([1,0,2,0]),initial_gap=np.array([-.007,-.005,-.04,-.03]))
    caps=[dict(parts=['left_shank','left_boot'],source_seconds=81.38,max_penetration_m=.009),
          dict(parts=['left_shank','left_boot'],source_seconds=81.39,max_penetration_m=0.)]
    assert local_surface_regressions(scan,geometry,caps)==[dict(**caps[1],measured_maximum_m=.005)]
