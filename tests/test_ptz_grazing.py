"""Native-row ice gates, centre response and per-material alarms."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from rinkspace.review import ptz_grazing as gr, ptz_grazing_camera as gc, ptz_line_gallery as gallery
from rinkspace.review.ptz_inputs import Camera
from rinkspace.session import ptz_grazing_fit as gf


def measure(lo, hi, pred, ring=False):
    y = np.arange(1080, dtype=float)
    v = ndimage.gaussian_filter1d(181.0 - 7.0 * ((y >= lo) & (y < hi)), 1.5)
    raw = np.broadcast_to(np.rint(15.0 * v).astype(np.uint16), (1, 1, 3, len(y)))
    return gr.edges(raw, np.array([0]), np.array([0]), np.array([pred]), np.zeros((1, 2)), ring)


def test_window_at_margin_needs_real_shoulders():
    a = measure(1059, 1071, [1054.0, 1054.0])
    assert not a["flags"][0]
    assert a["edges"].mean() == pytest.approx(1064.5, abs=0.15)
    assert measure(1071, 1086, [1060.0, 1060.0])["flags"][0]
    assert measure(1077, 1080, [1079.0, 1079.0])["flags"][0]


def test_same_column_exterior_arcs_and_span():
    a = measure(655, 698, [648.0, 691.0], True)
    assert not a["flags"][0]
    np.testing.assert_allclose(a["edges"][0], [654.5, 697.5], atol=0.2)
    assert measure(655, 673, [648.0, 691.0], True)["flags"][0]


def test_motion_mask_and_unknown_frame_reject_both_arcs():
    q = dict(frame=np.arange(3), col=np.zeros(3, int), edges=np.tile([667.0, 708.0], (3, 1)))
    z = dict(
        offsets=np.array([0, 0, 1, 2]), boxes=np.array([[50.0, 680.0, 90.0, 690.0], [90.0, 680.0, 100.0, 690.0]])
    )
    np.testing.assert_array_equal(gr.occluded(z, q, []), [True, True, False])
    assert gr.occluded(z, q, [[0, 711, 160, 755]]).all()


def test_distinct_exposure_required_no_imputation():
    q = dict(
        frame=np.repeat([0, 1, 5], 4),
        col=np.tile(np.arange(4), 3),
        flags=np.zeros(12, int),
        edges=np.tile([630.0, 640.0], (12, 1)),
        y=np.full((12, 2), 629.0),
    )
    gr.consensus(q, False, np.arange(6))
    np.testing.assert_array_equal(q["flags"], np.repeat([0, 0, 9], 4))
    q["flags"][:] = 0
    gr.consensus(q, False, np.array([0, 0, 1, 2, 3, 4]))
    assert (q["flags"] == 9).all()


def test_stripe_is_one_point_and_arcs_are_two():
    q = dict(
        frame=np.array([1, 2, 3]),
        col=np.arange(3),
        flags=np.array([0, 0, 6]),
        edges=np.array([[700.0, 708.0], [600.0, 632.0], [570.0, 599.0]]),
        station=np.array([[0.5, 0.5], [0.2, 0.8], [0.3, 0.7]]),
        pid=np.array([0, 1, 1]),
        stripes=1,
    )
    r = gr.readings(q)
    np.testing.assert_array_equal(r["branch"], [0, 1, 2])
    np.testing.assert_array_equal(r["y"], [704.0, 600.0, 632.0])


def test_signed_alarm_resets_on_missing_rail_gap_or_reversal():
    def row(i, v):
        return dict(
            programme="test",
            shot="s01",
            mount="side",
            label="stripe",
            branch="centre",
            frame=i,
            pts=361 + i * 7,
            tb_num=1,
            tb_den=350,
            candidate_rel_top=v,
        )

    series = [row(i, v) for i, v in enumerate([6, 5, 4, np.nan, 7, -8, -7, -5, 5, 5, 5]) if i != 9]
    out = gr.alerts(series, "candidate", minimum=3)
    assert [(r["first"], r["last"], r["relative"]) for r in out] == [(361, 375, 5.0), (396, 410, -7.0)]
    interleaved = [dict(row(i, v), label=k) for i in (2, 0, 1) for k, v in (("a", 6), ("b", -4))]
    out = gr.alerts(interleaved, "candidate", minimum=3)
    assert [(r["label"], r["first"], r["last"], r["relative"]) for r in out] == [
        ("a", 361, 375, 6.0),
        ("b", 361, 375, -4.0),
    ]


def test_original_material_comparison_pools_paths_preserves_clocks_and_excludes_auxiliary():
    pts = np.array([19, 31, 51])
    base = np.zeros(6)
    raw = dict(
        pts=pts,
        primary=5,
        labels=np.array(["ad", "ice", "ad"]),
        layers=np.array(["print", "ice", "print"]),
        pid=np.array([0, 1, 0, 2, 2, 1]),
        frame=np.array([0, 1, 2, 2, 2, 1]),
        err=base,
    )
    a = dict(pts=pts, previous=base, err=np.array([9.0, 0.0, 7.0, -10.0, 2.0, 20.0]))
    b = dict(pts=pts, previous=base, err=np.array([8.0, 0.0, -9.0, 12.0, 13.0, 20.0]))
    ad, ice = gr.material_tails(raw, a, b)
    assert (ad["label"], ad["n"], ad["reference_over"], ad["candidate_over"]) == ("ad", 4, 2, 3)
    assert (ad["entered"], ad["recovered"], ad["peak_count"], ad["peak_pts"]) == (2, 1, 3, 51)
    assert (ice["n"], ice["peak_pts"]) == (1, "")


class Toy:
    def project_motion_xyz_jacobian(self, rig, ctrl, first, dt, height, time, world):
        a = np.array([[3.0, 0.0, 9.0], [0.0, 5.0, -60.0]])
        uv = world @ a.T + [920.0, 595.0]
        return dict(uv=uv, row=uv[:, 1], status=np.zeros(len(uv), int), jacobian_xyz=np.tile(a, (len(uv), 1, 1)))

    def evaluate_motion_camera(self, rig, ctrl, first, dt, times):
        return dict(centre=np.zeros((len(times), 3)))


def camera():
    rig = np.zeros(43)
    rig[37] = 0.016
    t = np.array([0.0, 0.02, 0.02, 0.04, 0.06])
    u = np.arange(10)
    return Camera(np.arange(len(t)) * 7 + 33, rig, np.c_[u / 20.0, u * 0.01, 8.0 + u * 0.02], t, -0.06, 0.02)


def test_response_matches_row_root_and_implicit_xyz_derivatives():
    c = camera()
    cam = gc.ResponseCamera(**vars(c), vertical=np.arange(10) * 0.03)
    world = np.array([[0.4, 1.2, 0.2], [0.3, 0.5, 0.2]])
    j = np.array([1, 2])
    p = cam.project(Toy(), j, world, jac=True)
    assert not p["status"].any()
    t = c.time[j] + cam.rig[37] * (p["row"] / 1079.0 - 0.5)
    h = cam.pose(Toy(), t)["centre"][:, 2]
    np.testing.assert_allclose(p["row"], 595.0 + world[:, 1] * 5.0 - 60.0 * (world[:, 2] - h), atol=1.0e-8)
    for i in range(3):
        offset = np.eye(3)[i] * 1.0e-5
        du = (cam.project(Toy(), j, world + offset)["uv"] - cam.project(Toy(), j, world - offset)["uv"]) / 2.0e-5
        np.testing.assert_allclose(p["jacobian_xyz"][:, :, i], du, atol=2.0e-7)
    np.testing.assert_array_equal(cam.pose(Toy(), c.time[j])["centre"][0], cam.pose(Toy(), c.time[j])["centre"][1])


def test_model_is_shared_by_direction_and_zoom_and_preserves_flat_case():
    c = camera()
    g = dict(pan=[0.0, 0.1], zoom=[8.0, 8.1], pan_width=0.2, zoom_width=0.1)
    M = gc.chart(c.ctrl, g)
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    assert gc.adjusted(c, g, np.zeros(4), 60.0) is c
    d = gc.adjusted(c, g, np.ones(4), 60.0)
    np.testing.assert_allclose(d.vertical, 0.01 / 60.0)
    np.testing.assert_array_equal(d.pts, c.pts)
    vec = np.arange(4) * 0.04
    h = gc.adjusted(c, g, vec, 60.0)
    np.testing.assert_allclose(h.vertical, M @ vec / 6000.0)


def test_local_design_matches_native_cubic_update():
    c = camera()
    B = gf.basis(c, 0.035)
    j = np.arange(3 * len(c.time), dtype=float).reshape(-1, 3)
    step = np.sin(np.arange(B.shape[1]))
    raw = gf.local_design(c, c.time, j, B) @ step
    expected = np.sum((gf.cp.spline_basis(c, c.time) @ (B @ step).reshape(-1, 3)) * j, axis=1)
    np.testing.assert_allclose(raw, expected, atol=1.0e-12)


def test_schur_keeps_one_plane_and_one_rig_increment():
    rng = np.random.default_rng(35)
    systems = {}
    for key, head in zip(("one", "two", "three"), ("a", "a", "b")):
        x = rng.normal(size=(15, 9))
        systems[key] = dict(group=head, H=x.T @ x, x=np.zeros((4, 9)))
    s = gf.solve(systems)
    np.testing.assert_array_equal(s["one"][1], s["two"][1])
    np.testing.assert_array_equal(s["one"][1][-2:], s["three"][1][-2:])
    assert not np.allclose(s["one"][1][:-2], s["three"][1][:-2])
    pivot = gf.solve(systems, active=("height",))
    assert all(np.count_nonzero(shift) == 1 for _, shift in pivot.values())


def test_visible_closed_circle_has_no_gallery_seam():
    a = np.linspace(0, 2 * np.pi, 90)
    v = np.c_[300.0 + 35.0 * np.cos(a), 655.0 + 11.0 * np.sin(a), np.zeros_like(a)]
    f = SimpleNamespace(core=None, paths={"k": dict(kind=1, label="ring")}, table=lambda k: (a, v))
    cam = SimpleNamespace(project=lambda core, i, x: dict(uv=x[:, :2], status=np.zeros(len(i), int)))
    line = gallery.projected(f, cam, 0)["ring"][0]
    assert line[:2] == line[-2:] and len(line) > 8


def test_wide_sloped_stripe_has_both_shoulders_and_independent_votes():
    # Centre displaced 6 pixels; steep slope used to remove the entire left half.
    height = np.arange(1080)[None, :]
    origin = 672.0 + np.array([-16, 0, 16])[:, None] * -0.175
    a = ndimage.gaussian_filter1d(185.0 - 20.0 * (abs(height - origin) < 11.5), 1.2, axis=1)
    raw = np.rint(15.0 * a).astype(np.uint16)[None, None]

    def read(at=666.0):
        return gr.wide_band(raw, np.array([0]), np.array([0]), np.full((1, 2), at), np.full((1, 2), -0.175))

    z = read()
    assert z["flags"][0] == 0 and z["edges"].mean() == pytest.approx(672.0, abs=0.45)
    assert np.diff(z["edges"][0])[0] == pytest.approx(23.0, abs=0.8)
    raw[0, 0, :2, :] = 15 * 185
    assert read()["flags"][0]
    assert read(1070.0)["flags"][0]


def test_band_pass_keeps_address_and_never_duplicates_accepted_column(monkeypatch):
    n = 3
    c = SimpleNamespace(pts=np.array([120, 376, 632]), time=np.arange(n) * 0.02)
    f = SimpleNamespace(paths={"key": dict(label="ink", kind=0, layer="ice")})
    raw = dict(x=gr.X, pts=c.pts, tb=[1, 12800], source="test", raw=np.zeros(1))
    old = dict(
        pts=c.pts,
        source="test",
        labels=np.array(["ink"]),
        pid=np.array([0, 0]),
        flags=np.array([0, 7]),
        frame=np.array([0, 1]),
        col=np.array([0, 0]),
    )
    frame = np.repeat(np.arange(n), 6)
    y = np.full((len(frame), 2), 561.0)
    monkeypatch.setattr(
        gr,
        "addresses",
        lambda *a, **kw: dict(y=y, station=y * 0, frame=frame, col=np.tile(np.arange(6), n), slope=y * 0 + 0.18),
    )
    monkeypatch.setattr(
        gr, "wide_band", lambda *a: dict(edges=y + [-9.0, 9.0], flags=np.zeros(len(frame), np.uint8))
    )
    monkeypatch.setattr(gr, "occluded", lambda *a: np.zeros(len(frame), bool))
    z = gr.measure_bands(raw, f, c, old, dict(profile=dict(bands=["ink"]), min_focal=0, hud=[]))
    assert z["flags"][0] == 10 and z["flags"][6] == 0
    r = gr.readings(z)
    assert len(r["x"]) == 17
    np.testing.assert_array_equal(r["y"], 561.0)


def test_optical_surface_has_metric_derivative_and_flat_limit():
    from rinkspace.review.ptz_geometry import optical_model, marking_surface

    sc = dict(
        marking_plane=np.array([-0.0004, 0.0002]),
        metres=60.0,
        optical_width=2.6,
        optical_x=np.array([-5.0, 0.0, 5.0]),
        optical_y=np.array([-4.0, 4.0]),
        optical_cm=np.arange(6) * 0.4,
    )
    xy = np.array([[-0.05, 0.01], [0.04, 0.035], [0.07, -0.025]])
    f = optical_model(sc)
    z, g = f.height(xy, gradient=True)
    np.testing.assert_allclose(marking_surface(np.c_[xy, np.zeros(len(xy))], f)[:, 2], z)
    for j, d in enumerate(np.eye(2) * 1.0e-7):
        np.testing.assert_allclose((f.height(xy + d) - f.height(xy - d)) / 2.0e-7, g[:, j], atol=1.0e-11)
    x = np.c_[xy, np.zeros(len(xy))]
    np.testing.assert_allclose(
        marking_surface(x, optical_model(dict(sc, optical_cm=np.zeros(6)))),
        marking_surface(x, sc["marking_plane"]),
    )
    np.testing.assert_array_equal(marking_surface(x, None), x)
    assert np.all(x[:, 2] == 0)


def test_profile_uses_only_the_bound_ice_material_and_is_shared():
    from rinkspace.session import ptz_marking_profile as mp

    profile = dict(bands=["line"], codes=[402], x=[-2.0, 2.0], y=[-2.0, 2.0], width=2.4)
    packet = dict(ix=np.array([1, 3]), pid=np.array([1, 0]), xy=np.array([[1.0, -5.0], [1.0, 3.0]]))
    f = SimpleNamespace(paths={"a": dict(label="line"), "b": dict(label="ring")}, ids={"a": 1, "b": 0})
    info = mp.response(f, packet, profile)
    j = np.zeros((4, 11))
    j[:, 3] = -2.0
    j[:, 9] = 3.0
    m = mp.columns(info, j, 0)
    np.testing.assert_allclose(m[:, 0], [0, 2.0, 0, 0])
    np.testing.assert_allclose(m[:, 1], [0, -1.0, 0, 0])
    np.testing.assert_allclose(m[:, 2:].sum(1), [0, 3.0, 0, 3.0])
    np.testing.assert_array_equal(mp.columns(info, j[2:], 2), m[2:])
    rng = np.random.default_rng(405)
    sys = {}
    for mount in ("a", "b"):
        x = rng.normal(size=(24, 15))
        sys[mount] = dict(group=mount, H=x.T @ x, x=np.zeros((8, 15)), profile=np.array([2, 6]))
    prior = dict(rig=2.0, plane=3.0, response=1.0, carrier=6.0, profile=4.0)
    a = gf.solve(sys, prior=prior)
    np.testing.assert_array_equal(a["a"][2], a["b"][2])
    assert np.linalg.norm(a["a"][2]) > 0
    b = gf.solve(sys, prior=prior, active=("carrier",))
    np.testing.assert_array_equal(b["a"][2][2:], 0)
    np.testing.assert_array_equal(b["a"][1], 0)


def test_optical_backprojection_keeps_contact_separate():
    from rinkspace.review.ptz_geometry import on_ice, optical_model, marking_surface

    class Pinhole:
        rig = np.zeros(43)
        time = np.zeros(2)

        def pose(self, core, t):
            z = np.zeros(len(t))
            return dict(
                centre=np.tile([0.0, 0.0, -1.0], (len(t), 1)),
                rotation=np.tile(np.eye(3), (len(t), 1, 1)),
                cx=0.0,
                cy=0.0,
                fx=1000.0,
                fy=1000.0,
                k1=z,
                k2=z,
                p1=z,
                p2=z,
                status=z,
            )

        def project(self, core, index, world, jac=False):
            depth = 1.0 + world[:, 2]
            uv = 1000 * world[:, :2] / depth[:, None]
            j = np.tile(np.eye(2, 3) * 1000, (len(uv), 1, 1))
            j[:, :, 2] = -uv
            return dict(uv=uv, jacobian_xyz=j / depth[:, None, None], status=np.zeros(len(uv)))

    sc = dict(
        marking_plane=np.array([-0.0004, 0.0002]),
        metres=60.0,
        optical_width=2.6,
        optical_x=np.array([-5.0, 0.0, 5.0]),
        optical_y=np.array([-4.0, 4.0]),
        optical_cm=np.arange(6) * 0.3,
    )
    f = optical_model(sc)
    p = Pinhole()
    xy = np.array([[0.08, 0.02], [0.01, 0.08]])
    i = np.array([0, 1])
    uv = p.project(None, i, marking_surface(np.c_[xy, [0.0, 0.0]], f))["uv"]
    back, inv = on_ice(None, p, i, uv, plane=f)
    np.testing.assert_allclose(back, xy, atol=1.0e-10)
    for k, s in enumerate(np.eye(2) * 1.0e-3):
        approx = (on_ice(None, p, i, uv + s, plane=f)[0] - on_ice(None, p, i, uv - s, plane=f)[0]) / 0.002
        np.testing.assert_allclose(approx, inv[:, :, k], atol=1.0e-10)
    assert not np.allclose(on_ice(None, p, i, uv)[0], xy)


def test_recovered_stripes_need_repeated_local_support_not_whole_frame_consensus():
    from rinkspace.review.ptz_band_review import local_support

    frame = np.repeat([0, 1], 8)
    col = np.tile([0, 1, 2, 3, 20, 21, 22, 23], 2)
    values = np.tile([0.0, 0.2, 0.2, -0.1, 10.0, 10.2, 10.3, 10.0], 2)
    width = np.full(16, 11.0)
    valid = np.ones(16, bool)
    assert local_support(frame, col, values, width, valid, np.array([0, 1])).all()
    assert not local_support(frame, col, values, width, valid, np.array([0, 0])).any()
    valid[-4:] = False
    m = local_support(frame, col, values, width, valid, np.array([0, 1]))
    assert not m[-4:].any() and not m[4:8].any() and m[:4].all()


def test_background_slope_recovery_preserves_measured_centre():
    t = np.arange(1080.0)
    y = 192.0 + 0.18 * (t - 705) - 9.0 * np.exp(-0.5 * ((t - 705) / 6.0) ** 2)
    raw = np.broadcast_to(np.round(15 * y).astype(np.uint16), (1, 1, 3, len(t)))
    old = (raw, np.array([0]), np.array([0]), np.array([[701.0, 701.0]]), np.zeros((1, 2)))
    assert gr.wide_band(*old)["flags"][0]
    new = gr.wide_band(*old, detrend=True)
    assert not new["flags"][0]
    assert new["edges"].mean() == pytest.approx(705.0, abs=0.18)


def test_stripe_tilt_is_distinct_from_average_and_requires_leverage():
    from rinkspace.session.ptz_marking_profile import stripe_modes
    from rinkspace.review.ptz_band_review import frame_values

    x = np.arange(30, 1920, 60)
    frame = np.zeros(len(x), int)
    M = stripe_modes(frame, x, np.zeros(len(x)), 1, 1)
    np.testing.assert_allclose(M @ np.ones(len(x)), [1.0, 0.0], atol=1.0e-12)
    e = (x - 960.0) / 300.0
    assert abs((M @ e)[0]) < 1.0e-10 and (M @ e)[1] > 1.0
    assert frame_values(x, e)[3] == pytest.approx(1000 / 300)
    assert np.isnan(frame_values(x[:7], e[:7])[3])
    X = stripe_modes(frame, np.full(len(x), 3), e, 1, 1)
    assert (X @ e)[1] == 0.0


def test_old_centres_must_be_bracketed_at_their_own_time():
    from rinkspace.review.ptz_material_recheck import paired_rows

    a = dict(
        path=np.full(6, 4),
        frame=np.array([0, 0, 0, 0, 1, 0]),
        row=np.arange(6),
        uv=np.c_[[35.0, 55.0, 75.0, 195.0, 45.0, 25.0], np.full(6, 110.0)],
    )
    band = dict(
        read_frame=np.array([0, 0, 0]),
        read_x=np.array([30.0, 90.0, 270.0]),
        flags=np.zeros(3),
        edges=np.tile([107.0, 127.0], (3, 1)),
        err=np.zeros(3),
    )
    data = paired_rows(a, 6, 4, band)
    np.testing.assert_array_equal(data["index"], [0, 1, 2])
    assert data["off_centre"].all()
    np.testing.assert_allclose(data["delta"], -7.0)


def test_duplicate_rereads_do_not_add_weight_twice():
    from rinkspace.review.ptz_material_recheck import unique_reads

    a = dict(path=np.array([4]), frame=np.array([0]), uv=np.array([[12.0, 2.0]]))
    q = dict(
        index=np.arange(6),
        rival=np.full(6, 4),
        frame=np.array([0, 0, 0, 0, 1, 0]),
        measured=np.c_[[10.0, 30.0, 32.0, 55.0, 10.0, 80.0], np.full(6, 2.0)],
        contrast=np.arange(6),
        state=np.array(["stripe"] * 5 + ["geometry_only"]),
    )
    use = unique_reads(q, a, 1, [(np.array([0]), np.array([4]), np.array([55]), np.array([2]))])
    np.testing.assert_array_equal(use, [False, False, True, False, True, False])


def test_alternative_requires_neighbours_and_pixels_even_for_a_close_projection(monkeypatch):
    from rinkspace.review import ptz_material_recheck as mr

    n = 6
    x = np.arange(n) * 40.0
    q = dict(
        index=np.arange(n),
        row=np.arange(n),
        pts=np.full(n, 117),
        frame=np.zeros(n, int),
        normal=np.tile([0.0, 1.0], (n, 1)),
        raw=np.zeros((n, 3, 5, 49)),
        seen=np.ones((n, 3), bool),
        uv=np.c_[x, np.full(n, 380.0)],
        names=np.array(["x", "y", "z"]),
        path=np.zeros(n, int),
        prior=np.full(n, 18.0),
        initial=np.full(n, 16.0),
        locked=np.ones(n, bool),
        fixed=np.zeros(n, bool),
        gate=np.zeros(n, bool),
        radius=np.full(n, np.inf),
    )
    obs = np.tile([0.0, 8.0, 9.0, 0.1, 0.2, 0.1], (n, 3, 1))
    q["seen"][3, 0] = False
    q["fixed"][4] = True
    obs[3, 0, 1] = 0.0
    monkeypatch.setattr(mr.policy, "line_test", lambda raw, seen: (seen.all(1), obs, np.zeros((n, 2))))
    monkeypatch.setattr(
        mr,
        "project_lines",
        lambda *args: (np.tile([17.0, 1.0, 12.0], (n, 1)), np.ones((n, 3)), np.full((n, 3), 0.5)),
    )
    monkeypatch.setattr(mr, "rail_gap", lambda *args: np.array([-60.0] * 5 + [10.0]))
    d = mr.decide(q, [(None, None)] * 2, dict(targets=["x", "y", "z"]))
    assert d["state"][:3].tolist() == ["stripe"] * 3
    assert d["state"][3] == "geometry_only" and d["state"][4] != "stripe" and d["state"][5] == "above_rail"
    assert not q["path"].any() and q["locked"].all()


def test_bottom_trace_requires_two_same_exposure_readings_and_repeated_chroma():
    from rinkspace.review.ptz_material_recheck import bottom_evidence

    n = 5
    uv = np.c_[[40.0, 60.0, 80.0, 100.0, 170.0], np.full(n, 197.0)]
    q = dict(
        index=np.arange(n),
        state=np.full(n, "unresolved"),
        rail_gap=np.zeros(n),
        names=np.array(["ice", "board.bottom"]),
        row=np.arange(n),
        clock=np.array([12, 15]),
        frame=np.array([0, 0, 0, 1, 0]),
        uv=uv,
    )
    z = dict(
        path=np.r_[np.zeros(n, int), [1, 1, 1, 1]],
        row=np.arange(n + 4),
        uv=np.vstack([uv, [[25.0, 200.0], [85.0, 200.0], [120.0, 200.0], [195.0, 200.0]]]),
        frame=np.r_[q["frame"], [0, 0, 1, 0]],
    )
    strips = np.full((n, 3, 5, 49), 128, np.uint8)
    strips[:, :, 3, 20:29] = 120
    pixels = dict(q, raw=strips, normal=np.tile([0.0, 1.0], (n, 1)), seen=np.ones((n, 3), bool))
    pixels["seen"][1, 0] = False
    strips[2, 2, 3, :] = 128
    d = bottom_evidence(q, pixels, z, len(z["path"]))
    np.testing.assert_array_equal(d["flag"], [True, False, False, False, False])
    np.testing.assert_allclose(d["delta"], [-3.0, -3.0, -3.0, np.nan, np.nan])
    assert d["left"][0] == n and d["right"][0] == n + 1
    assert (q["state"] == "unresolved").all()


def test_gallery_keeps_old_rows_after_first_cross_frame(tmp_path, monkeypatch):
    """The cross-frame slope statistics must not replace the old-address table."""
    import json

    pts = np.array([701, 708, 715])
    c = SimpleNamespace(pts=pts)
    f = SimpleNamespace(core=None, paths={}, table=None, exact=None)
    w = dict(tb=[1, 350])
    item = ("test", "s01", "main", True, w, f, c, "sha")
    case = dict(programme="test", shot="s01", first=701, pts=708, last=715, labels=["ice.line"], cross=True)
    gr.save_json(tmp_path / "inputs.json", dict(cross="trial"))
    old = dict(primary=3, frame=np.arange(3), labels=np.array(["ice.line"]), pid=np.zeros(3, int))
    source = dict(uv=np.c_[np.arange(3) + 50.0, np.full(3, 310.0)])
    q = dict(
        flags=np.zeros(18),
        frame=np.repeat(np.arange(3), 6),
        col=np.tile(np.arange(0, 18, 3), 3),
        station=np.full((18, 2), 0.5),
        edges=np.tile([300.0, 320.0], (18, 1)),
        pid=np.zeros(18, int),
        stripes=1,
        labels=old["labels"],
    )
    monkeypatch.setattr(gr.cv, "items", lambda *args: [item])
    monkeypatch.setattr(gr, "working_grids", lambda *args: {})
    monkeypatch.setattr(gr, "working", lambda *args: (f, c))
    monkeypatch.setattr(gr.la, "open_camera", lambda *args, **kwargs: (c, w["tb"], {}))
    monkeypatch.setattr(gr.la, "candidate_field", lambda *args: f)
    monkeypatch.setattr(gf, "setup", lambda *args: (None,) * 4)
    monkeypatch.setattr(gf, "primary_view", lambda *args: (old, source["uv"]))
    monkeypatch.setattr(gr, "arrays", lambda *args: q)
    monkeypatch.setattr(gr, "replay", lambda *args: (np.tile(np.arange(6), 3),))
    monkeypatch.setattr(gallery, "projected", lambda *args: {})
    monkeypatch.setattr(
        gr, "frames", lambda *args, **kwargs: ((i, np.zeros((4, 4, 3), np.uint8), None) for i in range(3))
    )
    gr.case_views(None, None, tmp_path, {}, tmp_path, dict(cases=[case], samples=3), [], tmp_path, line_cfg={})
    js = (tmp_path / "index.html").read_text(encoding="utf-8")
    data = json.loads(js.split("const data=")[1].split(", get=id=>")[0])
    assert [v["pts"] for v in data] == pts.tolist()
    assert [v["old"][0] for v in data] == source["uv"].tolist()
    assert all([s["part"] for s in v["stats"]] == ["band", "left", "right"] for v in data)


def test_alternative_path_keeps_finite_segments_separate():
    from rinkspace.review.ptz_material_recheck import rivals

    # Two disjoint lines, one perpendicular crossing and one invalid segment.
    projected = np.array(
        [[-2.0, 1.0], [20.0, 1.0], [47.0, 0.0], [83.0, 0.0], [5.0, -5.0], [5.0, 5.0], [0.0, 0.0], [80.0, 0.0]]
    )
    valid = np.ones(len(projected), bool)
    valid[-1] = False
    u = np.array([[5.0, 0.0], [45.0, 1.0]])
    first, second, pid = rivals(
        projected, valid, np.repeat(np.arange(4), 2), u, np.tile([0.0, 1.0], (2, 1)), np.zeros(2, int)
    )
    np.testing.assert_allclose(first, [1.0, 25.0])
    np.testing.assert_allclose(second, [42.0, np.sqrt(5.0)])
    np.testing.assert_array_equal(pid, [1, 1])


def test_competing_ice_invalidates_support_for_remaining_stripe():
    from rinkspace.review.ptz_material_recheck import screen

    q = dict(
        state=np.full(4, "stripe", dtype="U24"),
        frame=np.zeros(4, int),
        measured=np.c_[[5.0, 45.0, 85.0, 125.0], np.full(4, 1.0)],
        path=np.full(4, 7),
        rival=np.zeros(4, int),
        shift=np.zeros(4),
    )
    p = np.array([[0.0, 0.0], [145.0, 0.0], [3.0, 3.0], [50.0, 3.0]])
    cam = SimpleNamespace(project=lambda core, fr, x: dict(uv=x, status=np.zeros(4, int)))
    screen(q, np.tile([0.0, 1.0], (4, 1)), None, cam, (p, np.repeat([0, 1], 2)), 2.0)
    assert q["proposal"].all()
    assert q["state"].tolist() == ["competing_ice", "competing_ice", "lost_cluster", "lost_cluster"]
    assert np.all(q["path"] == 7)


def test_native_projection_window_preserves_crossing_and_never_connects_far_stations():
    from rinkspace.review.ptz_material_recheck import project_ice

    pose = dict(status=[0], rotation=np.eye(3)[None], centre=np.zeros((1, 3)), fx=[2200.0], fy=[2200.0])
    cam = SimpleNamespace(
        time=np.array([0.0]),
        pose=lambda core, t: pose,
        project=lambda core, i, p: dict(uv=p[:, :2], status=np.zeros(len(i), int)),
    )
    xyz = np.array(
        [[-5.0, 0.0, 1.0], [5.0, 0.0, 1.0], [3.0, -2.0, 1.0], [5.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, -1.0]]
    )
    geometry = xyz, np.repeat([0, 1, 2], 2)
    xy, valid = project_ice(None, cam, 0, geometry, [2500, 2050])
    assert valid.tolist() == [True, True, False, False, False, False]
    assert np.isnan(xy[2:]).all()
    assert project_ice(None, cam, 0, geometry)[1].all()
    with pytest.raises(ValueError):
        project_ice(None, cam, 0, geometry, [90, 120])


def test_evidence_not_residual_and_no_duplicate_precision():
    from rinkspace.session import ptz_observation_trust as ot

    a = dict(uv=np.arange(16).reshape(8, 2), row=np.arange(8) + 85, frame=np.arange(8), path=np.ones(8))
    q = dict(
        **a,
        index=np.arange(8),
        state=np.array(
            [
                "stripe",
                "lost_cluster",
                "geometry_only",
                "above_rail",
                "competing_ice",
                "unresolved",
                "stripe",
                "no_cluster",
            ]
        ),
    )
    pair = np.array([0, 5])
    q.update(
        pair_index=pair,
        pair_off_centre=np.ones(2, bool),
        **{"pair_" + k: a[k][pair] for k in ("row", "frame", "uv")},
    )
    bottom = dict(index=np.array([5]), flag=np.array([True]))
    i, reason = ot.conflicts(q, a, 8, bottom)
    assert i.tolist() == [0, 5, 6]
    assert reason.tolist() == ["stripe", "flank", "stripe"]
    with pytest.raises(ValueError):
        ot.conflicts(q, a, 6, bottom)
    with pytest.raises(ValueError):
        ot.conflicts(dict(q, pair_row=q["pair_row"] + 1), a, 8, bottom)


def test_explicit_protection_is_separate_from_prior_review():
    from rinkspace.session import ptz_observation_trust as ot

    mat = [
        "reviewed_prior_source",
        "manual_source",
        "user",
        "confirmed",
        "frozen",
        "protected",
        "accepted_source",
        "accepted_source",
        "accepted_source",
        "accepted_source",
    ]
    i = np.arange(len(mat))
    a = dict(frame=i, gate_row=i == 6, radius=np.where(i == 7, 0, np.inf), fixed=i == 8)
    assert ot.protection(a, i, mat, i == 9).tolist() == [False] + [True] * 9


def test_bound_precision_keeps_originals_and_rejects_clock_or_address_changes():
    from rinkspace.session import ptz_observation_trust as ot

    q = dict(
        source="native",
        pts=np.array([19, 37]),
        tb=np.array([1, 12800]),
        frame=np.array([0, 0, 1, 1, 1, 1, 1]),
        weight=np.ones(7),
        family=np.array([0, 0, 0, 0, 2, 0, 3]),
        primary=5,
    )
    d = dict(
        source=q["source"],
        clock=q["pts"],
        tb=q["tb"],
        frame=q["frame"][:4],
        weight=np.ones(4),
        reason=np.array(["stripe", "flank", "rail", "stripe"]),
        locked=np.array([0, 0, 0, 1], bool),
        index=np.arange(4),
    )
    policy = dict(stripe=0.125, flank=0.25, rail=0.5)
    np.testing.assert_array_equal(ot.precision(q, d, policy), [0.125, 0.25, 0.5, 1, 1, 1, 1])
    assert np.all(q["weight"] == 1)
    for patch in (
        dict(source="wrong"),
        dict(clock=q["pts"] + 1),
        dict(tb=q["tb"] * 2),
        dict(index=np.array([0, 0, 2, 3])),
        dict(index=np.array([0, 1, 2, 4])),
        dict(index=np.array([0, 1, 2, 5])),
        dict(weight=np.ones(4) * 2),
    ):
        with pytest.raises(ValueError):
            ot.precision(q, dict(d, **patch), policy)
    for bad in [0.0, -0.5, 1.01, np.nan]:
        with pytest.raises(ValueError):
            ot.precision(q, d, dict(policy, rail=bad))


def test_legacy_guard_and_anchor_respect_density_and_precision():
    from rinkspace.session import ptz_observation_trust as ot

    huber = np.full(3, 0.275)
    weight = np.array([0.25, 0.25, 1.5**2])
    guard = ot.penalty(np.array([-8.0, 8.0, 8.0]), 2.0)
    old = ot.contributions(weight, huber, 1.05, guard, None)
    new = ot.contributions(weight, huber, 1.05, guard, np.array([0.25, 1.0, 1.0]))
    for i, (a, b) in enumerate(zip(old, new)):
        np.testing.assert_array_equal(a[1:], b[1:])
        assert b[0] > 0
        assert b[0] / a[0] == pytest.approx(0.0625 if i == 1 else 0.25)
    assert new[1][0] == pytest.approx(0.0625)
    assert old[1][0] == pytest.approx(1.0)


def test_confidence_comparison_uses_unchanged_control(tmp_path):
    from rinkspace.review import ptz_material_recheck as mr
    from rinkspace.review.ptz_inputs import digest

    base = tmp_path / "base.json"
    gr.save_json(base, dict(schema="rinkspace.grazing/1", review={"cases": [1]}, fit={"anchor": 1.05}))
    file = tmp_path / "test.json"
    gr.save_json(
        file,
        dict(
            schema="rinkspace.grazing-confidence/1",
            base=base.name,
            sha256=digest(base),
            confidence={"stripe": 0.1},
            reference={"key": "control"},
        ),
    )
    cfg = gr.recipe(file)
    assert cfg.pop("review") == dict(cases=[1], reference={"key": "control"})
    control = dict(config={k: v for k, v in cfg.items() if k != "confidence"}, response="fixed")
    gr.save_json(tmp_path / "inputs.json", control)
    check = dict(config=cfg, response="fixed", confidence="ledger", confidence_digest="hash")
    mr.baseline(check, tmp_path)
    with pytest.raises(ValueError):
        mr.baseline(dict(check, response="changed"), tmp_path)
    gr.save_json(base, {})
    with pytest.raises(ValueError):
        gr.recipe(file)


def test_normal_profiles_require_two_edges_and_same_exposure_support():
    from rinkspace.review.ptz_material_recheck import confirm_edges

    u = np.arange(-48, 49)
    band = 180.0 - 30.0 * ((u >= -6) & (u <= 24))
    outer = 180.0 - 30.0 * (u >= 0)
    inner = 180.0 - 30.0 * (u < 0)
    curves = np.stack([band, band, band, outer, inner, inner, outer, band, band])
    curves[7, :] = np.nan
    normal = np.tile([0.0, 1.0], (len(curves), 1))
    frames = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1])
    label = np.array(
        ["stripe"] * 3 + ["ring:outer", "ring:middle", "other:middle", "ring:outer", "stripe", "stripe"]
    )
    uv = np.c_[np.arange(len(curves)) * 10, [500, 500, 500, 400, 415, 415, 400, 500, 500]]
    q = dict(
        pair_off_centre=np.ones(3, bool),
        pair_frame=np.zeros(3, int),
        pair_delta=np.full(3, -9.0),
        pair_bounds=np.tile([494, 524], (3, 1)),
    )
    r = confirm_edges(curves, normal, uv, frames, label, "stripe", ["ring:outer", "other:outer"], q)
    assert np.flatnonzero(r["flank"]).tolist() == [0, 1, 2]
    assert np.flatnonzero(r["paired"]).tolist() == [3, 4]
    assert not r["valid"][7]
    np.testing.assert_allclose(((r["left"] + r["right"]) / 2)[:3], 9.0, atol=0.05)
    q["pair_delta"] *= -1
    r = confirm_edges(curves, normal, uv, frames, label, "stripe", ["ring:outer"], q)
    assert not (r["flank"] | r["paired"]).any()


def test_paired_ring_uses_only_released_flank_mass_at_same_pts():
    from rinkspace.session import ptz_observation_trust as ot

    q = dict(
        source="s",
        pts=np.array([50, 60, 70]),
        tb=np.array([1, 600]),
        frame=np.array([0, 0, 1, 1, 2, 2]),
        weight=np.ones(6),
        family=np.zeros(6),
        primary=6,
        err=np.zeros(6),
    )
    d = dict(
        source="s",
        clock=q["pts"],
        tb=q["tb"],
        index=np.arange(6),
        frame=q["frame"],
        weight=q["weight"],
        reason=np.array(["flank", "paired", "rail", "paired", "flank", "paired"]),
        locked=np.array([0, 0, 0, 0, 1, 0], bool),
    )
    policy = dict(flank=0.25, rail=0.5, stripe=0.1, paired_cap=2.0)
    p = ot.precision(q, d, policy, guard=2.0, anchor=1.0)
    np.testing.assert_allclose(p, [0.25, 2.5, 0.5, 1, 1, 1])
    raw, guard, anchor = ot.contributions(q["weight"] ** 2, np.ones(6), 1.0, np.ones(6), p)
    assert raw[1] == 2.5 and guard[1] == 1.0 and anchor[1] == 1.0
    q["err"][0] = 4.0
    p = ot.precision(q, d, policy, guard=2.5, anchor=2.0)
    assert p[1] == 3.0
    with pytest.raises(ValueError):
        ot.precision(q, d, dict(policy, paired_cap=-1.0), guard=1.0, anchor=1.0)


def test_confidence_changes_both_shared_curvature_and_rhs_once():
    # Three scalar rows with unit sensitivity to a common rig translation and
    # zero local sensitivity. The third is an inherited auxiliary observation.
    c = camera()
    jac = np.zeros((3, 3 + len(gf.RIG) + len(gf.PLANE)))
    jac[:, 3] = 1
    q = dict(
        frame=np.arange(3),
        time=c.time[:3],
        J=jac,
        primary=2,
        raw=3,
        weight=np.array([0.5, 1.0, 1.0]),
        err=np.full(3, 8.0),
        family=np.zeros(3),
    )
    cfg = dict(
        profile=dict(bands=[], codes=[], x=[0], y=[0], guard=2.0),
        seconds=0.02,
        sites=dict(ix=np.array([], int), pid=np.array([], int), xy=np.empty((0, 2))),
        field=SimpleNamespace(paths={}),
        anchor=1.0,
    )
    control, _ = gf.linear_system(c, q, **cfg)
    unit, _ = gf.linear_system(c, q, precision=np.ones(3), **cfg)
    np.testing.assert_array_equal(control, unit)
    h, _ = gf.linear_system(c, q, precision=np.array([0.25, 2.0, 1.0]), **cfg)
    measure = (0.25 * 0.25 * 0.275 + 0.25 * 0.25) + (2.0 * 0.275 + 1.0) + 0.275
    hold = 0.25 * 0.25 + 1.0 + 1.0
    assert h[0, 0] == pytest.approx(measure + hold)
    assert h[0, -1] == pytest.approx(measure * 8.0)
    assert q["weight"].tolist() == [0.5, 1.0, 1.0]


def test_annulus_keeps_same_side_edges_and_rejects_isolated_columns(monkeypatch):
    from rinkspace.review import ptz_relative_arcs as arcs

    y = np.arange(1080)
    dark = ((y >= 451) & (y < 469)) | ((y >= 536) & (y < 552))
    line = ndimage.gaussian_filter1d(185.0 - 18.0 * dark, 1.0)
    pts = np.array([1024, 1280])
    pic = np.broadcast_to(np.rint(line * gr.STRIP).astype(np.uint16), (2, len(gr.X), 3, len(y))).copy()
    pic[1, 1:, :, :] = 185 * gr.STRIP
    raw = dict(pts=pts, x=gr.X, raw=pic, offsets=np.arange(3), boxes=np.array([[1550, 0, 1620, 800]] * 2))
    field = SimpleNamespace(paths={k: dict(label=k) for k in ("outer", "middle")})

    def addresses(field, camera, key, *args, **kwargs):
        est = [449.0, 550.0] if key == "outer" else [466.0, 534.0]
        return dict(
            frame=np.repeat([0, 1], 2),
            col=np.tile([0, 1], 2),
            station=np.zeros((4, 2)),
            y=np.tile(est, (4, 1)),
            slope=np.zeros((4, 2)),
        )

    monkeypatch.setattr(gr, "addresses", addresses)
    c = SimpleNamespace(pts=pts)
    d = arcs.annuli(raw, field, c, ["outer", "middle"], [[0, 500, 400, 620]])
    assert np.all(d["flags"][:2] == [0, 4])
    assert d["flags"][2, 0] == 5
    r = arcs.readings(d)
    assert r["frame"].tolist() == [0] * 4 and r["channel"].tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(r["y"], [450.5, 468.5] * 2, atol=0.15)
    with pytest.raises(ValueError):
        arcs.annuli(dict(raw, pts=pts + 1), field, c, ["outer", "middle"], [])


def test_relative_projection_is_paired_per_pts_and_invariant_to_common_vertical_shift():
    from rinkspace.review import ptz_relative_arcs as arcs

    r = dict(frame=np.repeat([0, 1], 4), channel=np.tile(np.arange(4), 2))
    errors = np.array([-3.0, -1.0, 0.0, 2.0] * 2)
    u = arcs.medians(
        3, r, errors, np.array([0, 1]), np.array([2.0, 4.0]), np.array([0, 2]), np.array([[12.0, 4.0], [2.0, 7.0]])
    )
    d = arcs.contrasts(u)
    assert d["near"][0] == 1.0 and d["far"][0] == -2.0 and d["span"][0] == 3.0
    assert d["stripe_gap"][0] == 2.5 and d["word_gap"][0] == 4.5
    assert np.isnan(d["spread"][1:]).all()
    np.testing.assert_allclose(arcs.contrasts(u + 7.0)["spread"], d["spread"])
    summary = arcs.summarize(u, errors)
    assert summary["joint"] == 1 and summary["word_x_rms"] == 12.0
    assert arcs.summarize(u[1:], errors)["spread_rms"] is None


def test_connected_line_and_annulus_have_one_native_centre():
    from rinkspace.session import ptz_marking_profile as mp

    D = np.zeros((6, 4))
    D[0, 0] = D[1, 1] = D[3, 3] = 1.0
    path = dict(kind=1, xy=[2.0, 3.0, 0.0, 4.0, 0.0, 0.0], jac=D)
    m = mp.ring_columns(np.array([[6.0, 3.0], [2.0, -1.0]]), path)
    np.testing.assert_array_equal(m[:, :, :2], [np.eye(2)] * 2)
    np.testing.assert_array_equal(m[:, :, 3], [[1.0, 0.0], [0.0, -1.0]])
    D[:] = 0.0
    D[3, 0] = D[4, 1] = 1.0
    line = dict(kind=0, xy=[-1.0, 0.0, 0.0, 3.0, 0.0, 0.0], jac=D)
    m = mp.ring_columns(np.array([[-1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]), line)
    np.testing.assert_allclose(m[:, :, :2], [np.eye(2) * t for t in [0.0, 0.75, 1.0]])


def test_freeze_annulus_control_retains_other_shared_axes_and_rejects_mixed_priors():
    rng = np.random.default_rng(641)
    system = {}
    for mount in ("a", "b"):
        x = rng.normal(size=(22, 16))
        system[mount] = dict(
            group=mount, H=x.T @ x, x=np.zeros((4, 16)), profile=np.array([2, 7]), arc_prior=np.ones(4)
        )
    prior = dict(rig=2.0, plane=3.0, response=1.0, carrier=6.0, profile=4.0)
    fixed = gf.solve(system, prior=prior, freeze_ring=True)
    fitted = gf.solve(system, prior=prior)
    np.testing.assert_array_equal(fixed["a"][2][-4:], 0.0)
    assert np.linalg.norm(fixed["a"][2][:-4]) > 0
    np.testing.assert_array_equal(fitted["a"][2], fitted["b"][2])
    assert np.linalg.norm(fitted["a"][2][-4:]) > 0
    system["b"]["arc_prior"][1] = 2.0
    with pytest.raises(ValueError):
        gf.solve(system, prior=prior)


def test_board_guard_has_no_ice_or_hidden_frame_support():
    family = np.array([0, 1, 2, 1, 3, 2])
    m = gf.edge_guard(np.array([6.0, 6.0, 6.0, 6.0, 6.0, 80.0]), family, np.arange(6) != 3, 8.0)
    np.testing.assert_array_equal(m[[0, 3, 4]], 0.0)
    assert m[1] == m[2] and m[2] > m[5] > 0.0


def test_relative_control_keeps_trust_and_profiles_bound(tmp_path):
    from rinkspace.review import ptz_material_recheck as mr

    control = dict(config=dict(profile=dict(guard=2.0), confidence=dict(flank=0.25)), confidence="ledger")
    gr.save_json(tmp_path / "inputs.json", control)
    trial = dict(
        control, config=dict(control["config"], profile=dict(guard=2.0, arcs={})), arcs="ann", arc_digest="hash"
    )
    mr.baseline(trial, tmp_path)
    with pytest.raises(ValueError):
        mr.baseline(dict(trial, confidence="changed"), tmp_path)
    with pytest.raises(ValueError):
        mr.baseline(dict(trial, config=dict(trial["config"], confidence={})), tmp_path)


def test_word_contrast_requires_simultaneous_stripe_and_both_branches(monkeypatch):
    from rinkspace.review import ptz_relative_arcs as arcs
    from rinkspace.session import ptz_marking_profile as mp

    c = camera()
    B = gf.basis(c, 0.02)
    r = dict(frame=np.array([0, 0, 0, 0, 1, 1]), channel=np.array([0, 1, 2, 3, 2, 3]), initial=np.zeros(6))
    monkeypatch.setattr(arcs, "readings", lambda data: r)
    monkeypatch.setattr(arcs, "project", lambda *args: (np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6, int)))
    monkeypatch.setattr(gf, "paths", lambda *args: np.zeros((6, 3)))
    monkeypatch.setattr(
        gf, "derivatives", lambda f, c, i, *args: (np.zeros((len(i), 2)), c.time[i], np.zeros((len(i), 11)))
    )
    monkeypatch.setattr(mp, "response", lambda *args: None)
    monkeypatch.setattr(mp, "columns", lambda info, J, start: np.zeros((len(J), 1)))
    f = SimpleNamespace()
    band = dict(
        pts=c.pts,
        err=np.zeros(2),
        read_frame=np.arange(2),
        time=c.time[:2],
        J=np.zeros((2, 11)),
        read_pid=np.zeros(2, int),
        xy=np.zeros((2, 2)),
    )
    word = dict(
        pts=c.pts,
        stable=np.ones(3, bool),
        frame=np.arange(3),
        xyz=np.zeros((3, 3)),
        xy=np.array([[0.0, 2.0], [0.0, 4.0], [0.0, 3.0]]),
    )
    opts = dict(position=0.0, span=0.0, width=0.0, stripe=0.0, print=1.0, word=0.0, centre=0.0)
    profile = dict(bands=[], codes=[], x=[0], y=[0], arcs=opts)

    def solve(w=word, b=band):
        return mp.arc_rows(c, f, dict(pts=c.pts), b, w, B, None, 1.0, profile)

    L, V = solve()
    assert L.shape[0] == 2
    # Word in frame 0 affects two half-mass contrasts. Frame 1 has no far arc.
    np.testing.assert_allclose(V[:, -1], -2.0 * np.sqrt(0.5 * 0.25 * 0.25))
    assert solve(dict(word, stable=np.array([False, True, True]))) is None
    assert solve(b=dict(pts=c.pts)) is None
    with pytest.raises(ValueError):
        solve(dict(word, pts=c.pts + 1))


def test_arc_changes_report_individual_losses_and_reject_unmatched_clocks():
    from rinkspace.review.ptz_relative_arcs import changes

    x = dict(
        programme="test",
        shot="s01",
        mount="main",
        pts=704,
        tb_num=1,
        tb_den=350,
        joint=1,
        spread=1.0,
        far=-1.0,
        near=1.0,
        stripe=0.0,
        word_y=2.0,
        span=2.0,
        stripe_gap=0.0,
        word_gap=2.0,
    )
    a = dict(x, model="reference")
    b = dict(x, model="candidate", spread=0.7, far=-1.2)
    c = dict(x, model="fixed_ring")
    row = changes([c, b, a])[0]
    assert row["growth"] == pytest.approx(-0.3) and row["far_growth"] == pytest.approx(0.2)
    for cases in ([a, b, c, b], [a, dict(b, pts=705), c], [a, dict(b, joint=0), c]):
        with pytest.raises(ValueError):
            changes(cases)
