"""Guard tests use synthetic native clocks, strips and constrained motion."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review.ptz_border import REASONS, half_height, scan, qualify
from rinkspace.review.ptz_conflicts import hidden_alerts, inward, minimax, sensitivity
from rinkspace.review.ptz_guard_page import windows
from rinkspace.review.ptz_guard_report import compare, gate, motion_alerts
from rinkspace.session.ptz_limits import Limits, qp, velocity_bounds


def test_cropped_profile_has_two_measured_plateaus():
    y = np.tile(np.where(np.arange(90) < 21, 200, 60).astype(np.uint8), (90, 1))
    planes = y, np.full((45, 45), 128, np.uint8)
    n = np.array([1., 0.])
    status, (valid, raw, x, contrast, width, _) = scan(planes, np.array([18., 40.]), n, [])
    assert status == "ok" and len(valid) < 77 and raw.shape == (3, len(valid))
    assert x == pytest.approx(2.5, abs=.05) and contrast < -100 and width < 10
    assert scan(planes, np.array([18., 40.]), n, [[0, 30, 6, 54]])[0] == "masked"
    assert scan(planes, np.array([-55., 40.]), n, [])[0] == "outside"
    assert not half_height(raw[:, 16:], -1)[-1]
    assert not half_height(np.tile(np.arange(64)*3., (3, 1)), -32)[-1]


def test_broken_sequence_cannot_restart_or_duplicate_a_reading():
    frame = np.repeat(np.arange(1, 5), 4)
    station = np.tile(np.arange(4)/4, 4)
    data = dict(frame=frame, station=station, path=frame*0, seed_frame=frame*0,
                uv=np.c_[np.full(16, 18.), station*100], seed_offset=frame*0,
                reason=np.where(frame == 3, REASONS.index("masked"), 0), offset=frame*1.)
    old = dict(row=np.array([991]), frame=np.array([1]), path=np.array([0]), uv=np.array([[19., 0.]]))
    z = qualify(data, old)
    assert z["accepted"].sum() == 7 and z["reason"][0] == REASONS.index("duplicate")
    assert (z["reason"][frame == 4] == REASONS.index("broken")).all()


def test_clarabel_obeys_signed_limits():
    pytest.importorskip("clarabel")
    h = sparse.diags([1., 1.])
    a = sparse.csr_matrix([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    x = qp(h, np.array([-10., 2.]), a, np.array([2., 2., 4., 1.]))
    np.testing.assert_allclose(x, [2., -1.], atol=1.e-6)


def test_velocity_units_follow_zoom_and_change_only_the_increment():
    fake = SimpleNamespace(ctrl=np.ones((3, 3)), time=np.arange(3.), first=0., dt=1.,
                           pose=lambda core, t:{"fx":np.array([1000., 2000., 3000.])})
    mat, bound = velocity_bounds(SimpleNamespace(c=fake, native=None, motion=sparse.eye(9, format="csr")))
    np.testing.assert_allclose(mat@np.ones(9), 0.)
    np.testing.assert_allclose(mat@np.repeat(np.arange(3)*.001, 3), [1.5, 1.5, .96, 2.5, 2.5, .96])
    assert (bound > 0).all()


def test_fixed_anchor_uses_both_axes_and_curve_only_normal():
    x = Limits.__new__(Limits)
    x.fixed = np.array([True, False])
    x.normals = np.array([[0., 1.], [0., 1.]])
    np.testing.assert_allclose(x.magnitude(np.array([[3., 4.], [13., -4.]])), [5., 4.])


def example(n=3):
    pts = 2**54+3+np.arange(n, dtype=np.int64)*357
    frame = np.repeat(np.arange(n), 4)
    return dict(pts=pts, row=np.arange(len(frame)), kind=frame*0+1, frame=frame,
                uv=np.c_[np.tile(np.arange(4)*20., n), frame*0.], path=frame*0)


def check(sample, values, ref):
    return list(compare(dict(programme="p", shot="s", tb=[1, 90000]), sample,
                        values, values, [["rim", "top", "board"]], ref, 1))


def test_absolute_failure_survives_matching_bad_baseline_and_preserves_pts():
    e = example()
    val = np.full((12, 2), -12.)
    assert not check(e, val, 0)
    hits = check(e, val, None)
    assert [h["pts"] for h in hits] == e["pts"].tolist()
    blocks = list(windows(e["pts"], [dict(h, against="absolute", evidence="track") for h in hits]))
    assert len(blocks) == 1 and blocks[0]["exposures"] == 3


def test_run_needs_spatial_spread_and_continuous_time():
    e = example()
    val = np.tile([1., -5.25], (12, 1))
    assert [h["rule"] for h in check(e, val, 0)] == ["run"]
    val[4:8, 1] = 1.
    assert not check(e, val, 0)
    e["uv"][:, 0] *= .1
    val[:, 1] = 20.
    assert not check(e, val, 0)


def test_whole_shot_gate_and_motion():
    pts = example(5)["pts"]
    speed = np.zeros((5, 2))
    speed[1:4, 1] = 1.2
    midpoint = np.zeros_like(speed)
    hits = list(motion_alerts(pts, speed, midpoint, 0, 1))
    assert len(hits) == 1 and hits[0]["exposures"] == 3
    r = dict(invalid=np.zeros((5, 4, 2), bool), speed=speed, midpoint=midpoint)
    assert gate(r, [dict(hits[0], candidate="guarded")], np.ones(5))[0] == "blocked"
    assert gate(r, [dict(hits[0], candidate="edges")], np.ones(5))[0] == "screened"
    assert gate(r, [], np.zeros(5))[0] == "incomplete"
    r["invalid"][2, 3, 1] = True
    assert gate(r, [], np.ones(5))[0] == "blocked"


def test_inward_print_uses_wall_tangent_and_actual_side():
    n = inward(np.array([[0., 1.], [1., 0.]]), np.array([[2., 0.], [0., -4.]]))
    np.testing.assert_allclose(n, [[0., -1.], [-1., 0.]])
    row = dict(pts=123, pid=5, label="q", evidence="packet", row=7)
    hits = list(hidden_alerts([dict(row, guarded=-.004), dict(row, guarded=.01)]))
    assert len(hits) == 1 and hits[0]["flagged"] == 1
    assert hits[0]["rule"] == "backface"


def test_minimax_eliminates_shared_camera_and_measures_conflict():
    a = np.array([[1., 0., -1.], [1., 0., 1.], [0., 1., -1.], [0., 1., 1.]])
    bias = np.array([4., -2., 3.])
    x, loss = minimax(a, a@bias)
    np.testing.assert_allclose(x, -bias, atol=1.e-8)
    assert loss < 1.e-7
    _, worst = minimax(a, a@bias+[-4., 4., 4., -4.])
    assert worst == pytest.approx(4.)
    base = dict(group="set", programme="p", closure=2., panel_px_cm=1., height_px_cm=-2.,
                stripe_px_cm=1., linear_px=2.)
    records = sensitivity([dict(base, shot="a")]*10+[dict(base, shot="b", closure=4., linear_px=4.)])
    assert records[0]["equivalent_cm"] == pytest.approx(-3.)
    assert records[0]["height"] == pytest.approx(-1.)
