"""Map control lines into a metric plane, then test new and archived contours."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from rinkspace.review import ptz_circle_metric as metric
from rinkspace.session import ptz_experiment as experiment


def lines(D, axis_dist=3.0, origin=np.zeros(2)):
    n = np.repeat([[1.0, 0], [0, 1]], 14, axis=0)
    nominal = (
        n * np.tile(np.repeat([-axis_dist, axis_dist], 7), 2)[:, None]
        + n[:, ::-1] * np.tile(np.arange(-3, 4), 4)[:, None]
    )
    inputs = []
    for t, b in ((200, [6.0, -2.0]), (300, [-4.0, 3.0])):
        xy = metric.forward(nominal, origin, D, np.array(b))
        inputs.append(
            dict(
                pg=np.full(28, "p"),
                mount=np.full(28, "main"),
                shot=np.full(28, "s"),
                pts=np.full(28, t),
                xy=xy,
                n=n,
                label=np.repeat(["xl", "xr", "yb", "yt"], 7),
                gain=np.ones(28),
                wall=np.zeros(28, bool),
                cm=100 * ((xy - nominal) * n).sum(1),
            )
        )
    return metric.stacked(inputs)


def test_independent_lines_separate_two_scales_and_frame_offsets():
    origin = np.array([1.0, 2.0])
    axes = metric.sight_axes(np.array([3.0, 4.0]))
    ratio = np.array([1.013, 0.978])
    D = axes.T @ np.diag(100 * (1 - 1 / ratio)) @ axes
    v = lines(D, origin=origin)
    frames = {("p", "s", t): ("main", origin - [3, 4], 3000.0) for t in [200, 300]}
    models, stat, coverage = metric.models(v, origin, frames)
    assert all(r["direct"] for r in coverage)
    for mode in ("axes", "affine", "direct"):
        for t, b in [(200, [6, -2]), (300, [-4, 3])]:
            d, shift = models[mode]["p", "s", t]
            np.testing.assert_allclose(d, D, atol=1.0e-11)
            np.testing.assert_allclose(shift, b, atol=1.0e-11)
            np.testing.assert_allclose(metric.ratio(d, axes), 100 * (ratio - 1), atol=1.0e-11)
            np.testing.assert_allclose(
                metric.correction(metric.forward(v.xy, origin, d, shift), (d, shift), origin), v.xy, atol=1.0e-12
            )
    row = next(r for r in stat if r["mode"] == "axes")
    assert row["ratio_pct"] == pytest.approx(100 * (ratio[0] / ratio[1] - 1))
    assert row["p95_cm"] < 1.0e-10


def test_no_direct_scale_or_cross_exposure_parallax_from_one_cross():
    v = lines(np.zeros((2, 2)))
    v = v[np.isin(v.label, ["xl", "yb"])]
    frames = {("p", "s", t): ("main", np.array([-20.0, 0.0]), 3000.0) for t in [200, 300]}
    models, stat, coverage = metric.models(v, np.zeros(2), frames)
    assert len(models["shift"]) == 2 and all(not row["direct"] for row in coverage)
    assert not models["axes"] and not models["direct"] and not models["affine"]
    with pytest.raises(ValueError, match="two line normals"):
        metric.models(v[v.label == "xl"], np.zeros(2), frames)


def test_line_through_target_and_wall_cannot_enter_fit():
    v = lines(np.eye(2))
    v.wall[v.label == "yt"] = True
    good = metric.clear_lines(v, np.array([[3, 0, 0, 1.5]]))
    assert set(v.label[good]) == {"xl", "yb"}
    assert len(metric.filter_lines(v[:2])) == 0


def test_corresponding_true_junction_requires_two_nonparallel_arms():
    ab = np.array([[[-3.0, 0], [3.0, 0]], [[0.0, -2], [0.0, 2]]])
    arms = [NS(xy=np.linspace(a, b, 13) + [0.03, -0.02]) for a, b in ab]
    p, x = metric.intersection(arms, ab)
    np.testing.assert_allclose(p, 0.0)
    np.testing.assert_allclose(x, [0.03, -0.02], atol=1.0e-12)
    assert metric.intersection(arms, ab[[1, 1]]) is None
    ab[1, :, 0] = 4
    assert metric.intersection(arms, ab) is None


def test_panel_requires_both_distinct_arms_and_consistent_windows():
    raw = np.zeros((8, 2, 5, metric.cv.pq.W), np.uint8)
    normals = np.repeat(np.eye(2), 4, axis=0)
    steps = np.tile(np.arange(14.0, 46.0, 8.0), 2)
    shift = normals @ [1.45, -2.2]
    for j, (offset, h) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        u = offset + metric.cv.pq.GRID * h
        raw[:, j, :3] = 160 - 50 * np.tanh(u - shift[:, None, None])
    z = dict(
        frame=np.ones(8, int),
        label=np.zeros(8, int),
        flags=np.full(8, 3),
        raw=raw,
        arm=normals[:, 1].astype(int),
        distance=steps,
        norm=normals,
        uv=normals[:, ::-1] * steps[:, None],
        corner=np.zeros((8, 2)),
    )
    [(i, xy)] = metric.panel_corners(z)
    np.testing.assert_allclose(xy, [1.45, -2.2], atol=0.1)
    z["raw"][:2, 1] = 155
    assert not metric.panel_corners(z)


def arcs():
    a = np.recarray(
        16,
        dtype=[
            ("pg", "U2"),
            ("shot", "U2"),
            ("mount", "U4"),
            ("pts", "i8"),
            ("label", "U4"),
            ("ring", int),
            ("sector", int),
        ],
    )
    a.pg = "p"
    a.shot = np.repeat(["s1", "s2"], 8)
    a.mount = np.repeat(["main", "end"], 8)
    a.pts = np.repeat([256, 512, 768, 1024], 4)
    a.sector = np.tile([0, 60], 8)
    a.label = np.tile(["r1", "r1", "r2", "r2"], 4)
    a.ring = 1
    err = np.zeros((len(a), 6))
    err[8:, :] = np.tile([7.0, -2.0, 3.0, 5.0], 2)[:, None]
    return a, err


def test_diameter_cannot_mix_exposures_or_models_with_missing_values():
    a, err = arcs()
    err[-1, 3] = np.nan
    data = metric.contrasts(a, err)
    assert [(r["label"], r["base"]) for r in data if r["scope"] == "pool"] == [("r1", 5)]
    assert [(r["label"], r["base"]) for r in data if r["scope"] == "all"] == [("r1", 5), ("r2", 8)]
    a.pts[1::2] += 1
    assert not metric.contrasts(a, err)
    assert metric.contrasts(a, err, diameter=False)


def test_same_angle_can_use_different_exposures_but_coincident_cannot():
    a, err = arcs()

    def same():
        return metric.same_angles(metric.contrasts(a, err), ["line", "r1"], ["line", "r2"])

    def concurrent():
        return metric.coincident(a, err, err, ["line", "r1", "r2"])[1]

    assert len(same()) == 1
    assert [r["difference_base"] for r in concurrent() if r["measure"] == "pairs"] == [3]
    a.pts[a.label == "r2"] += 1
    assert len(same()) == 1 and not concurrent()


def test_metric_requires_single_house_under_a_frozen_parent():
    for controls in ([], ["a", "b"]):
        with pytest.raises(ValueError, match="one --circle-control"):
            experiment.run(
                NS(
                    stage="metric",
                    workers=1,
                    faceoff_from="f",
                    faceoff="c",
                    oblique_from="o",
                    circle_control=controls,
                )
            )
    with pytest.raises(ValueError, match="--faceoff-from"):
        experiment.run(NS(stage="metric", workers=1, circle_control=["a"]))


def test_recover_absolute_pixel_scale_without_camera_or_line_stations():
    # A low perspective with shear and translation. Pixel order need not follow line order.
    H = np.array([[24.0, 210.0, 920.0], [27.0, 3.0, 475.0], [0.015, 0.002, 1.0]])
    corners = np.array([[-3.0, -2.0], [-3.0, 2.0], [3.0, 2.0], [3.0, -2.0]])
    lines = np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)
    t = np.array([0.91, 0.42, 0.07, 0.29, 0.75])
    xy = (lines[:, 0, None] + (lines[:, 1] - lines[:, 0])[:, None] * t[:, None]).reshape(-1, 2)
    q = np.c_[xy, np.ones(len(xy))] @ H.T
    uv = q[:, :2] / q[:, 2:]
    arms = np.repeat(lines, len(t), axis=0)
    labels = np.repeat(np.arange(4), len(t))
    h, x, errors = metric.pixel_plane(uv, arms, labels)
    np.testing.assert_allclose(h / h[2, 2], H, atol=1.0e-8)
    np.testing.assert_allclose(errors, 0.0, atol=1.0e-8)

    def image(u):
        p = H @ np.r_[u, 1.0]
        return p[:2] / p[2]

    np.testing.assert_allclose(image(x), np.mean(uv, axis=0), atol=1.0e-8)
    J = np.column_stack([(image(x + dx) - image(x - dx)) / 2.0e-5 for dx in 1.0e-5 * np.eye(2)])
    np.testing.assert_allclose(metric.plane_basis(h, x), J, atol=1.0e-7)
    assert metric.pixel_plane(uv[5:], arms[5:], labels[5:]) is None


def test_contour_validation_uses_only_frozen_line_mappings():
    z = np.array([0.72, -0.69])
    z /= np.linalg.norm(z)
    v = metric.stacked([dict(pg=["a"], shot=["s"], pts=[31], number=[0], unit=z[None], cm=[3.0])])
    centres = np.array([[1.0, -3.0, 0.0, 2.0]])
    origin = np.array([1.0, -3.0])
    test = {m: {} for m in metric.MODES}
    test["axes"]["a", "s", 31] = (np.zeros((2, 2)), 3 * z)
    err = metric.radial(v, centres, test, origin)
    np.testing.assert_allclose(err[0, [0, 3]], [3.0, 0.0], atol=1.0e-10)
    assert np.isnan(err[0, [1, 2, 4, 5]]).all()
    v.cm += 45.0
    next_err = metric.radial(v, centres, test, origin)
    np.testing.assert_allclose(next_err[0, [0, 3]], [48.0, 45.0], atol=1.0e-10)


def test_line_influence_reports_indispensable_direction_instead_of_fabricating_a_scale():
    ab = np.array(
        [
            [[-4.0, -4.0], [-4.0, 4.0]],
            [[4.0, -4.0], [4.0, 4.0]],
            [[-4.0, -4.0], [4.0, -4.0]],
            [[-4.0, 0.0], [4.0, 0.0]],
            [[-4.0, 4.0], [4.0, 4.0]],
        ]
    )
    pts = np.concatenate([np.linspace(p, q, 5) for p, q in ab])
    scales = np.array([35.0, 188.0])
    v = NS(label=np.repeat(np.arange(5), 5), uv=pts * scales + [800.0, 490.0])
    rows = list(metric.line_influence(v, np.repeat(ab, 5, 0), np.zeros(2), np.eye(2), scales))
    assert [r["line"] for r in rows if not r["solvable"]] == [0, 1]
    for r in rows[2:]:
        assert abs(r["without_pct"]) < 1.0e-8 and r["line_px"] < 1.0e-8
