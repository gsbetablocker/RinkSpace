"""Cross-programme geometry, measurement and clock invariants without media or a GPU."""

from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from rinkspace.review import ptz_balance as pb
from rinkspace.review import ptz_joint as ji
from rinkspace.review import ptz_parallax as pp
from rinkspace.review.ptz_ice import central_chord
from rinkspace.session import ptz_balance as bs
from rinkspace.session import ptz_bundle as ba
from rinkspace.session import ptz_joint as pj
from rinkspace.session import ptz_parallax as pa


def rig():
    v = np.zeros(43)
    v[:9] = np.eye(3).ravel()
    v[9:12] = [0, 0, 1]
    v[12:15] = [1, 0, 0]
    return v


def equation(seed):
    n = len(pa.CAMERA) + 12
    return dict(
        H=np.eye(n),
        g=np.arange(n, dtype=float),
        units=ba.lateral_scales(60),
        rig=seed,
        targets=["one", "two"],
        pts=np.array([125, 381]),
        conditional=np.zeros((6, n + 1)),
        mag=2.0,
        cost=1e6,
    )


def test_shared_rig_is_one_physical_installation_across_different_origins():
    p = rig()
    units = ba.lateral_scales(60.0)
    step = units * np.linspace(-0.25, 0.25, len(units))
    other = ba.mount(p, step)
    np.testing.assert_allclose(pa.rig_difference(p, other), step, atol=1.0e-12)
    origin, J = pa.chart_change(p, other, units)
    np.testing.assert_allclose(ba.mount(other, origin * units), p, atol=1.0e-12)
    test = np.linspace(0, 0.0001, len(step))
    np.testing.assert_allclose(
        ba.mount(other, (origin + J @ test) * units), ba.mount(p, test * units), atol=1.0e-10
    )
    eq = {"a": equation(p), "b": equation(other)}
    groups = {"a": ("p", "installation"), "b": ("q", "installation")}
    out = pa.solve(eq, groups, "full", "compact", tie=("installation",))
    np.testing.assert_allclose(
        ba.mount(p, out["a"][:29] * units), ba.mount(other, out["b"][:29] * units), atol=1.0e-10
    )
    assert np.array_equal(out["a"][29:], out["b"][29:])
    np.testing.assert_array_equal(out["a"][29:][[3, 4, 8, 9]], 0.0)


def test_only_inner_radius_moves_and_mismatched_targets_are_rejected():
    eq = {"a": equation(rig()), "b": equation(rig())}
    groups = {"a": ("p", "first"), "b": ("q", "second")}
    out = pa.solve(eq, groups, "fixed", "inner")
    assert np.flatnonzero(out["a"]).tolist() == [31, 36]
    eq["b"]["targets"].reverse()
    with pytest.raises(ValueError, match="incompatible physical units"):
        pa.solve(eq, groups, "full", "lanes")


def test_gap_uses_simultaneous_centres_only_and_cancels_translation():
    obs = [
        dict(shot=k, pts=t, label=l) for k, t, l in [("a", 5, "L"), ("a", 5, "R"), ("a", 6, "L"), ("b", 6, "R")]
    ]
    residual = np.array([[6.0, 0, 99, 12], [1.0, 0, -3, 8], [45, 0, 0, 0], [3, 0, 0, 0]])
    J = np.ones((4, 4, 2))
    J[0, 0, 1] += 5.0
    J[2] += 300.0
    H, g = pp.pair_information(obs, residual, J)
    np.testing.assert_array_equal(H, [[0.0, 0.0], [0.0, 1.0]])
    np.testing.assert_array_equal(g, [0.0, 1.0])
    with pytest.raises(ValueError, match="duplicate ring"):
        pp.pair_information([obs[0], obs[0]], residual, J)


def test_native_ellipse_fit_with_missing_corner_and_unpainted_spot():
    x, y = np.meshgrid(np.linspace(-1.58, 1.58, 201), np.linspace(-1.6, 1.6, 47))
    rho = np.hypot((x - 0.07) / 0.95, (y + 0.05) / 1.02)
    raw = 184.0 + 2 * x - 39 * cv2.GaussianBlur((rho < 1).astype("f"), (0, 0), 4, sigmaY=2)
    raw[rho < 0.35] = 185.0
    raw[:10, :40] = 0
    ref = dict(rx=200.0, ry=26.0, slope=0.01)
    result = pp.fit_shape(raw.astype("f"), ref)
    np.testing.assert_allclose(
        [result[k] for k in ("dx", "dy", "dw", "dh")], [14.0, -1.16, -20.0, 1.04], atol=0.55
    )
    assert pp.fit_shape(np.zeros_like(raw), ref) is None


def test_central_chord_needs_both_painted_shoulders_and_transverse_span():
    x = np.linspace(-0.58, 0.58, 5)
    a = np.c_[x, np.zeros(5)]
    b = a.copy()
    b[1] = [0.05, 0.0]
    xy = np.stack([a, a, b, a + [0.4, 0.0], np.abs(a)])
    ok = central_chord(xy, np.zeros(2), np.array([0.2, 0.6, 1.2, 1.8]), np.array([0.52, 0.09, 0.52, 0.52, 0.52]))
    assert ok.tolist() == [True, False, False, False, False]


def test_trial_profiles_do_not_change_reference_controls_or_clock():
    @dataclass
    class Camera:
        pts: np.ndarray
        rig: np.ndarray
        ctrl: np.ndarray

    q = equation(rig())
    q["chord"] = q["conditional"].copy()
    q["chord"][:, 0] = 1.0
    c = Camera(q["pts"].copy(), q["rig"].copy(), np.zeros((2, 3)))
    d = np.zeros(len(q["g"]))
    assert np.all(pa.backsubstitute(c, q, d, "chord").ctrl == 0.5)
    assert np.all(pa.backsubstitute(c, q, d, "cross").ctrl == 0.0)
    c.pts[0] += 1
    with pytest.raises(ValueError, match="chart origin"):
        pa.backsubstitute(c, q, d)


def test_parallel_profiles_distinguish_arc_from_line_without_centre_score():
    t = ji.OFFSETS
    curve = 0.15 * t + 0.0008 * t**2
    x = np.arange(-ji.HALF, ji.HALF + 1)

    def image(y):
        dark = np.abs(x - y[:, None]) < 10.0
        return cv2.GaussianBlur((190 - 32 * dark).astype('uint8'), (9, 1), 1.4)

    arc = image(curve)
    stripe = image(t * 0.0)
    assert np.array_equal(arc[len(t) // 2], stripe[len(t) // 2])
    samples = np.stack([arc, stripe, np.zeros_like(arc), arc])
    trace = np.full((4, len(t), 8), np.nan)
    trace[:, :, 2:4] = curve[:, None] + [-10.0, 10.0]
    shifts = np.zeros(samples.shape[:2])
    shifts[-1] = curve
    result = ji.compare_edges(samples, np.full(4, 20.0), trace, np.full(4, 0.4), shifts)
    assert result["state"].tolist() == [1, -1, 0, 0]
    assert result["available"][2] == 0
    samples[:, len(t) // 2] = 0
    masked = ji.compare_edges(samples, np.full(4, 20.0), trace, np.full(4, 0.4), shifts)
    np.testing.assert_array_equal(masked["margin"], result["margin"])


def test_identity_needs_two_nearby_direct_readings_of_same_band_in_same_frame():
    n = 9
    a = dict(
        frame=np.array([1, 1, 1, 2, 1, 1, 1, 1, 1]),
        ring=np.array([4, 4, 4, 4, 3, 4, 4, 4, 4]),
        uv=np.c_[[0.0, 40.0, 30.0, 10.0, 10.0, 10.0, 111.0, 130.0, 10.0], np.zeros(n)],
        width=np.full(n, 10.0),
    )
    test = dict(
        state=np.array([1, 1, 2, 0, 0, 0, 0, 0, -1]),
        mode=np.array([2, 2, 2, 2, 2, 3, 2, 2, 2]),
        margin=np.zeros(n),
        support=np.full(n, 6),
        ring_score=np.full((n, 2), 5.0),
        anchor=np.zeros(n),
    )
    assert ji.confirm(test, a).tolist() == [1, 1, 2, 0, 0, 0, 0, 0, 0]


def test_rebound_edges_preserve_original_midpoint_and_weight_and_one_profile_vote():
    a = dict(
        row=np.arange(3),
        uv=np.array([[1.0, 2.0], [3.0, 7.0], [5.0, 6.0]]),
        path=np.array([1, 2, 3]),
        normal=np.tile([0.0, 1.0], (3, 1)),
        station=np.full(3, 0.5),
        radius=np.full(3, 0.01),
        fixed=np.array([False, False, True]),
        keep=np.ones(3, bool),
        weight=np.array([1.0, 0.2, 1.0]),
        frame=np.arange(3),
    )
    ids = np.array([1])
    edges = np.array([[[3.0, 1.0], [3.0, 13.0]]])
    paths = np.array([[5, 7]])
    seed = np.array([[0.25, 0.75]])
    q = pj.rebind(a, ids, edges, paths, seed)
    assert a['path'].tolist() == [1, 2, 3] and q["path"].tolist() == [1, 5, 3, 7]
    for h in pj.MATERIAL:
        np.testing.assert_array_equal(q[h][[0, 2]], a[h][[0, 2]])
    assert np.sum(q['weight'] ** 2) == pytest.approx(np.sum(a['weight'] ** 2))
    np.testing.assert_allclose(
        ji.combined(np.array([-3.0, 3.0, 2.0, -4.0]), ids, 3), [-3.0, 5.0 / np.sqrt(2), 2.0]
    )
    for bad in ([2], [1, 1]):
        with pytest.raises(ValueError, match="duplicate or fixed"):
            pj.rebind(a, np.array(bad), edges, paths, seed)
    with pytest.raises(ValueError, match="moved profile"):
        pj.rebind(a, ids, edges + 1.0, paths, seed)


def test_joint_prior_and_limits_apply_to_total_motion_and_shared_field():
    qs = {k: equation(rig()) for k in ("a", "b")}
    groups = dict.fromkeys(qs, ("pg", "mount"))
    previous = {k: np.zeros(41) for k in qs}
    for k, q in qs.items():
        q["g"][:] = 0.0
        q["g"][[0, 29]] = -1e6
        previous[k][[0, 29, 30]] = [0.45, 6.9, 2.0]
    out = pa.solve(qs, groups, "full", "lanes", previous=previous, camera_limit=0.5)
    np.testing.assert_allclose(out["a"][[0, 29, 30]], [0.05, 0.1, -120.0 / 62.0])
    assert np.array_equal(out["a"], out["b"])
    assert pj.penalty(previous, groups, 240.0) == pytest.approx(120.0 * (0.45**2 + (6.9 / 2) ** 2 + 1.0))
    previous['a'][30] = 1.0
    with pytest.raises(ValueError, match="changed shared"):
        pa.solve(qs, groups, "full", "lanes", previous=previous)


def test_local_review_splits_horizontals_and_verticals_and_skips_reassigned_rows():
    a = dict(
        fixed=np.zeros(15, bool),
        uv=np.zeros((15, 2)),
        normal=np.vstack([np.tile([1.0, 0.0], (5, 1)), np.tile([0.0, 1.0], (6, 1)), np.tile([1.0, 0.0], (4, 1))]),
    )
    a["fixed"][-1] = True
    base = dict(
        primary=15,
        path=np.zeros(15, int),
        labels=np.array(["banner"]),
        layers=np.array(["advertisement"]),
        frame=np.r_[np.zeros(11, int), np.ones(4, int)],
        pts=np.array([512, 768]),
        rebound=np.zeros(15, bool),
        err=np.full(15, -0.5),
    )
    joint = dict(err=np.r_[np.full(5, -4.0), np.full(6, 0.3), np.full(4, 5.0)])
    alerts = ji.local_changes(a, base, joint)
    assert len(alerts) == 1
    alert = alerts[0]
    assert (alert["pts"], alert["n"], alert["axis"], alert["increase"]) == (512, 5, "x", 3.5)
    base["rebound"][:2] = True
    assert not ji.local_changes(a, base, joint)


def test_pan_localisation_tracks_both_polarities_and_rejects_masked_shoulders():
    y = np.linspace(300, 410, len(pb.STATIONS))
    uv = np.stack([np.full_like(y, 650.0), y], 1)
    offset = 6.0 + 0.015 * (y - y.mean())
    ramp = np.clip(0.5 + (pb.SCAN - offset[:, None]) / 30.0, 0, 1)
    raw = np.array([60.0 + 150 * ramp, 210.0 - 150 * ramp, 60.0 + 150 * ramp]).astype("uint8")
    raw[2, :, :15] = 0
    a = dict(frame=np.arange(3), path=np.ones(3, int), uv=np.repeat(uv[None], 3, 0), raw=raw)
    r = pb.summarise(a)
    assert r["accepted"].tolist() == [True, True, False]
    np.testing.assert_allclose(r["offset"][:2], 6.0, atol=0.13)
    np.testing.assert_allclose(r["slope"][:2], 0.015, atol=0.001)
    np.testing.assert_allclose(r["blur"][:2], 24.0, atol=0.2)
    extra = bs.edge_rows(dict(a, **r), 3.0)
    assert len(extra["frame"]) == 10
    assert np.sum(extra["weight"] ** 2) <= 2 * 3.0**2
    assert np.all(extra["keep"]) and not extra["fixed"].any()


def test_native_readout_fit_separates_panel_lean_from_motion():
    x = np.tile(np.linspace(-0.002, 0.002, 60), 3)
    pid = np.repeat([5, 6, 7], 60)
    y = 0.02 * (pid - 6) + x * 12.5
    y[2] = 0.4
    d, info = pb.timing_fit(x, y, pid)
    assert d == pytest.approx(12.5, abs=0.01) and info > 0.0
    assert pb.timing_fit(x * 0, y, pid) == (0.0, 0.0)


def test_ad_bounds_need_same_edge_and_adjacent_exposures_without_crossing_cut():
    a = dict(
        clock=np.arange(5) * 256,
        frame=np.array([0, 1, 2, 3, 4]),
        path=np.array([2, 2, 7, 8, 8]),
        noise=np.zeros(5),
        speed=np.array([-1200.0, -1300.0, 1500.0, 1400.0, 150.0]),
        blur=np.full(5, 18.0),
        valid=np.ones((5, 35), bool),
        accepted=np.ones(5, bool),
    )
    assert bs.persistent_edges(a).tolist() == [0, 1]
    a["valid"][0] = False
    assert not len(bs.persistent_edges(a))


def test_fixed_readout_survives_large_gradient_and_ring_protection_keeps_prior_gain():
    q = equation(rig())
    q["g"][13] = 1.0e6
    step = pa.solve({"k": q}, {"k": ("p", "head")}, "fixed_readout", "lanes")
    assert step["k"][13] == 0.0

    def row(h, v, p, n=600):
        return dict(programme="p", mount="m", part=h + ":outer", shot="all", n=n, variant=v, p95=p)

    items = [
        row("one", "corrected", 1.5),
        row("one", "joint", 2.3),
        row("two", "corrected", 3.1),
        row("two", "joint", 1.7),
        row("three", "joint", 2.5, 5),
        row("three", "corrected", 1.5, 5),
    ]
    assert bs.protections(items, ["one", "two", "three"]) == {("p", "m", "one:outer"): 5.0}


def test_shared_step_uses_one_fraction_despite_unequal_material_counts():
    blocks = {"circle": [np.tile([1.0, 3.0], (200, 1))], "board": [np.array([[4.0, 3.0]])]}
    step, curves = bs.compromise(blocks, np.linspace(0.0, 1.0, 21))
    assert step == pytest.approx(0.5)
    np.testing.assert_allclose(curves["circle"][[0, 10, -1]], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(curves["board"][[0, 10, -1]], [4.0, 3.5, 3.0])
    assert bs.compromise({}, np.arange(2)) == (1.0, {})


def test_panning_bound_intersects_at_observed_row_and_only_penalises_outside():
    from types import SimpleNamespace

    f = SimpleNamespace(core=None, keys=["edge"], exact=lambda k, u: np.c_[u, u, u])
    y = np.linspace(420.0, 520.0, 35)
    a = dict(
        frame=np.arange(2),
        clock=np.arange(2) * 256,
        path=np.zeros(2, int),
        speed=np.full(2, 1400.0),
        accepted=np.ones(2, bool),
        valid=np.ones((2, 35), bool),
        noise=np.zeros(2),
        blur=np.full(2, 20.0),
        half=np.full(2, 2.0),
        offset=np.full(2, -1.0),
        uv=np.tile(np.c_[np.full(35, 200.0), y], (2, 1, 1)),
    )
    bound = bs.VerticalBound(f, a)
    cam = SimpleNamespace(
        project=lambda *args: dict(
            status=np.zeros(4, int), uv=np.array([[197.0, 420.0], [205.0, 520.0], [212.0, 520.0], [202.0, 420.0]])
        )
    )
    np.testing.assert_allclose(bound.residual(cam), [0.0, 3.0 * (207.0 - 203.7)])
    a["accepted"][:] = False
    empty = bs.VerticalBound(f, a)
    assert empty.weight.size == empty.residual(cam).size == 0


def test_same_exposure_excludes_slow_missing_and_duplicated_views():
    times = np.array([100, 400, 912, 1030, 1242], dtype=np.int64)
    states = dict(
        base=dict(pts=times, err=np.array([3.0, 11.0, 2.0, 1.0, 4.0])),
        joint=dict(pts=times, err=np.array([1.0, 9.0, 1.0, 7.0, 2.0])),
    )
    frame = np.array([2, 1, 3, 2, 1])
    ice = np.array([True, False, True, True, False])

    def row(t, s=1050.0, x=3.0):
        return dict(pts=t, speed=s, base=x, joint=-x * 0.5)

    rows = [row(912, -1000.0), row(400), row(912, -1000.0, 1.0), row(1030, 105.0), row(1242, np.nan)]
    result = pb.same_exposures(rows, frame, ice, states)
    assert len(result) == 1
    only = result[0]
    assert (only["pts"], only["edges"], only["ice"]) == (912, 2, 2)
    assert only["edge_base"] == 2.0 and only["edge_joint"] == 1.0
    assert only["ice_base"] == pytest.approx(2.90) and only["ice_joint"] == pytest.approx(6.70)
    with pytest.raises(ValueError, match="coincident"):
        pb.same_exposures([row(911)], frame, ice, states)


def test_constrained_camera_bases_obey_a_shared_field_cumulative_cap_and_local_guard():
    start = np.zeros(12)
    start[0] = 6.75
    args = (start, [("p", "head"), ("q", "head")], ["first", "second"])
    # Two independent heads, each has at most unit mass on the camera endpoints.
    J = np.zeros((5, 17))
    J[:, 0] = [-3.0, -2.0, -2.0, -0.4, -0.1]
    J[np.arange(5), [1, 13, 14, 15, 16]] = 1.0
    H = {"data": J.T @ J}
    a = bs.region_step(*args, H, dict(data=1), [], 1000.0, 1.0)
    np.testing.assert_allclose(a[[0, 1, 13, 14, 15, 16]], [1.0, 0.25, 0.5, 0.5, 0.4, 0.1], atol=1.0e-4)
    ix = np.r_[0:13, 15:17]
    basis = np.zeros((1, len(ix)))
    basis[0, -2] = 10.0
    guarded = bs.region_step(*args, H, dict(data=1), [(ix, basis, np.zeros(1))], 1000.0, 1.0)
    assert 0.099 < guarded[15] < 0.101
    np.testing.assert_allclose(guarded[[1, 13, 14, 16]], [0.25, 0.5, 0.5, 0.1], atol=1.0e-4)


def test_empty_vertical_evidence_preserves_all_native_rows():
    a = dict(frame=np.empty(0, int))
    stats = pb.summarise(a)
    assert not stats["accepted"].size
    assert bs.edge_rows(stats, 3.0) is None
    assert not bs.persistent_edges(a).size


def test_edge_review_requires_two_valid_agreeing_windows():
    assert pb.compare_windows([[1.0, 2.0, 3.0], [np.nan, 0.0, 0.0]]) == {"status": "insufficient"}
    assert pb.compare_windows([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]) == {"status": "disagree"}
    check = pb.compare_windows([[-5.0, -7.0, 1.0], [-4.0, -6.0, 2.0]])
    assert check["status"] == "consistent"
    assert check["change"] == -5.0 and check["vs_registered"] == -3.0


def test_replay_preserves_exact_readout_after_verifying_camera_chart(monkeypatch):
    @dataclass
    class Camera:
        pts: np.ndarray
        rig: np.ndarray
        ctrl: np.ndarray

    initial = rig()
    initial[37] = 0.0015
    c = Camera(np.arange(3), initial, np.zeros((6, 3)))
    monkeypatch.setattr(ji, "load_camera", lambda *args: c)
    monkeypatch.setattr(ji, "seed_camera", lambda *args: c)
    units = ba.lateral_scales(60.0)
    delta = np.zeros(len(units))
    delta[13] = 0.014 / units[13]
    stored = ba.mount(initial, units * delta)
    stored[37] = np.nextafter(stored[37], np.inf)
    z = dict(pts=c.pts, grid="hash", rig=stored, ctrl=c.ctrl, delta=delta)
    got = ji.check_camera(dict(grid_hash="hash"), "s", dict(units=units), z)
    np.testing.assert_array_equal(got.rig, stored)
    with pytest.raises(ValueError, match="trial head"):
        ji.check_camera(dict(grid_hash="hash"), "s", dict(units=units), dict(z, rig=initial))
