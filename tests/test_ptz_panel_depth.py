"""Material identity, same-exposure depth constraints and physical convergence controls."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_panel_depth as pixels, ptz_material_audit as material
from rinkspace.session import ptz_panel_depth as fit


def test_terminal_does_not_stop_on_a_phone_or_scattered_bright_pixels():
    y = np.full(160, 80.)
    y[28:44] = 175.
    y[96:] = 187.
    blue = np.where(y < 90., 18., 0.)
    assert pixels.terminal(y, blue, True)[0] == pytest.approx(95.5)
    assert pixels.terminal(y, blue*0., True) is None
    y[107] = 120.
    assert pixels.terminal(y, blue, True) is None
    assert pixels.terminal(y[:31], blue[:31], False) is None


def test_trace_requires_two_heights_and_an_adjacent_native_exposure():
    rows = [dict(frame=j, feature="outside", y=h, predicted=51., x=x)
            for j, x in [(3, 62.), (4, 63.), (5, 71.), (8, 63.)] for h in (70., 85.)]
    rows += [dict(frame=9, feature="outside", y=85., predicted=51., x=63.)]
    assert [r["frame"] for r in pixels.trace(rows) if r["valid"]] == [3, 3, 4, 4]


@pytest.mark.parametrize("kind,protect,fixed,gate,delta,change", [
    ("machine", False, False, False, 60., True),
    ("machine", False, False, False, 8., False),
    ("machine", False, False, False, -60., False),
    ("verified", False, False, False, 60., False),
    ("machine", True, False, False, 60., False),
    ("machine", False, True, False, 60., False),
    ("machine", False, False, True, 60., False),
])
def test_originals_never_overwritten(monkeypatch, kind, protect, fixed, gate, delta, change):
    v = SimpleNamespace(name="v")
    cam = SimpleNamespace(pts=np.array([6897], dtype=np.int64))
    uv = np.array([[128., 303.], [129., 335.]])
    a = dict(path=np.ones(2, int), row=np.array([21, 25]), uv=uv.copy(), frame=np.zeros(2, int),
             fixed=np.full(2, fixed), gate_row=np.full(2, gate), protected=np.full(2, protect))
    monkeypatch.setattr(pixels, "vertical", lambda g, code:(1, None, 1))
    monkeypatch.setattr(material, "provenance", lambda *args:([kind], np.zeros(2, int), [True, True]))
    rows = [dict(pts=6897, frame=0, index=i, source=a["row"][i], y=y, x=x+delta, original=x,
                 feature="A.right", sign=1, blue=10., valid=True) for i,(x,y) in enumerate(uv)]
    cfg = dict(automatic=["machine"], repair={"v":"A.right"})
    new, s, ii = pixels.correct(v, None, cam, a, [0., 1.], rows, cfg)
    np.testing.assert_array_equal(a["uv"], uv)
    np.testing.assert_array_equal(new["uv"][:, 1], uv[:, 1])
    np.testing.assert_array_equal(new["uv"][:, 0], uv[:, 0]+(delta if change else 0.))
    assert len(ii) == 2*change
    rows[0]["pts"] += 1
    with pytest.raises(ValueError, match="source pixel"):
        pixels.correct(v, None, cam, a, s, rows, cfg)


def test_support_separates_exposure_material_and_finite_span():
    z = np.zeros((12, 10))
    z[:, 0] = np.repeat([4, 5, 6], 4)
    z[:, 3] = np.tile([10, 42, 74, 106], 3)
    z[:, 9] = 1.
    z[4:8, 3] *= .9
    z[-1, 1] = 1.
    np.testing.assert_array_equal(np.flatnonzero(pixels.stripe_support(z)), np.arange(4))


def test_depth_contrast_rejects_wrong_depth_and_wrong_normal():
    n = np.tile([0., 1.], (16, 1))
    n[::2] *= -1.
    n[-4:] = [1., 0.]
    d = SimpleNamespace(j=np.full(16, 3), n=n, depth=np.repeat([8., 16., 15., 7.], 4),
                        group=np.repeat([0, 1, 0, 0], 4), fixed=np.zeros(16, bool))
    err = n[:, 1, None]*np.repeat([2., -3., 34., 26.], 4)[:, None]
    (axis, j, distance, diff), = list(fit.matched_depth(d, err))
    assert axis == 1 and j == 3 and distance == 8. and diff[0] == 5.
    d.fixed[0] = True
    assert not list(fit.matched_depth(d, err))


def test_guard_only_penalizes_growth_and_saturates_conflicts():
    y = np.array([2., 5., 120.])
    w = np.ones(3)
    a, b = fit.guard_loss(y, w, np.array([5., 2., 110.]))
    normal, weight = fit.guard_loss(y, w, None)
    assert a[0] == normal[0] and b[0] == weight[0]
    assert a[1] < y[1] and b[1] > weight[1] and a[1]*b[1] > y[1]*weight[1]
    assert b[2] < weight[2]*1.01


def test_one_readout_and_programme_shared_rig_increments():
    cfg = dict(shared_sigma=[1.]*fit.N, programme_sigma=[2.]*(fit.N-1), readout_seed_ms=13.)
    maps, x, _ = fit.mapping(["b", "a", "b"], cfg, True)
    x[-1] = .25
    assert (maps["b"]@x)[-1] == .25 and (maps["a"]@x)[-1] == 0.
    assert (maps["b"]@x)[0] == (maps["a"]@x)[0] == 13.


@pytest.mark.parametrize("interval,tau", [([0., 4.], 4.), ([2., 2.], 2.)])
def test_constrained_readout_refits_nuisance_parameter(interval, tau):
    A = np.array([[20., 1.], [1., 3.]])
    x = np.zeros(2)
    dx = fit.step([(A, np.array([240., 6.]), None)], [np.eye(2)], x, x, np.ones(2), interval)
    np.testing.assert_allclose(dx, [tau, (6.-tau)/4.])


def test_dragged_transition_uses_both_plateaus():
    x = np.arange(151)
    y = np.clip(150.+(x-75.)*3.3, 101., 193.)
    r = pixels.terminal(y, 193.-y, True)
    assert r[0] == pytest.approx(75.+(.5*(101.+193.)-150.)/3.3)
    assert r[4] > 18. and r[3]-r[0] > 4.


def test_broken_shoulder_does_not_fall_back_to_short_measurement():
    y = np.clip(150.+(np.arange(151)-75.)*3.3, 101., 193.)
    y[:66] = 137.+np.arange(66)%2*15.
    assert pixels.midpoint(y, 193., 82) is None


def test_aggregate_vote_cannot_exceed_precision_of_the_verified_side():
    g = SimpleNamespace(keys=["a"], exact=lambda *args:np.zeros((2, 3)))
    c = SimpleNamespace(project=lambda *args:{"status":np.zeros(2), "uv":np.array([[8., 2.], [8., 50.]])})
    g.core = None
    readings = [dict(valid=True, index=-1, pid=0, frame=1, x=8., y=y) for y in (10., 21., 33.)]
    packet = dict(path=np.zeros(3, int), frame=np.ones(3, int), weight=np.ones(3))
    cfg = dict(exterior_sigma_px=.5)
    (site,) = pixels.extra_sites(g, c, readings, packet, None, cfg)
    assert site[-1] == 1. and site[3] == 21.
    packet["weight"][0] = 2.
    assert not pixels.extra_sites(g, c, readings, packet, None, cfg)


def test_same_frame_guard_uses_no_interpolated_readings():
    rows = [dict(feature="side", frame=frame, y=y, predicted=0., x=.3) for frame in (11, 13) for y in (23., 64.)]
    assert not any(r["valid"] for r in pixels.trace(rows))
