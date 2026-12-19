"""Fixed native support, polarity and joint side-camera regression tests."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_oblique as paint
from rinkspace.session import ptz_oblique as fit, ptz_depth_fit, ptz_experiment


def test_requires_reconciled_source():
    with pytest.raises(ValueError, match="reconciled input"):
        ptz_experiment.run(NS(workers=1, oblique_from="p", reconcile_from=None))


def test_paired_constraints_share_weight_between_edges():
    def system(n):
        z = sparse.csr_matrix((0, 1))
        t = NS(
            i=np.zeros(n, int),
            A=sparse.csr_matrix(np.ones((n, 1))),
            disparity=np.full(n, 4.0),
            gap=z,
            gap0=np.empty(0),
            common=z,
            common0=np.empty(0),
        )
        H, g = fit.guard_pairs(sparse.eye(1), np.zeros(1), t, np.zeros(1), 5.0, 0.5)
        return H.toarray()[0, 0], g[0]

    np.testing.assert_allclose(system(1), [6, 5])
    np.testing.assert_allclose(system(1), system(3))


def test_mixed_limits_respect_only_violating_rows():
    H, g = ptz_depth_fit.limit_change(
        sparse.eye(2),
        np.zeros(2),
        sparse.eye(2, format="csr"),
        np.array([-1.0, 1.0]),
        np.array([0.5, 1.0]),
        np.array([10.0, 20.0]),
        0.25,
    )
    np.testing.assert_allclose(H.toarray(), np.diag([1, 21]))
    np.testing.assert_allclose(g, [0.0, -5.0])


def test_median_sections_do_not_mix_frames_edges_or_duplicate_centre_marks():
    n = 14
    a = dict(
        index=np.arange(n),
        frame=np.repeat([0, 1], [10, 4]),
        pid=np.repeat([1, 2, 1], [6, 4, 4]),
        uv=np.zeros((n, 2)),
        normal=np.tile([0.0, 1.0], (n, 1)),
        goal=np.zeros(n, int),
        used=np.ones(n, bool),
        measured=np.zeros((2, n, 6)),
    )
    a["goal"][6:10] = 2
    a["used"][0] = False
    e = np.array([12.0, -8.0, -7.0, -6.0, -5.0, 92.0, 0, 0, 0, 0, -20.0, -15.0, 4.0, 11.0])
    ix, n = fit.representatives(a, e, a["normal"])
    np.testing.assert_array_equal(ix, [3])
    np.testing.assert_array_equal(n, [4])
    a["used"][:] = False
    assert not fit.representatives(a, e, a["normal"])[0].size


def profiles():
    pos = np.arange(-44, 45)
    raw = np.empty((1, 3, len(pos), 3), np.uint8)
    raw[:] = [180, 128, 128]
    raw[:, :, abs(pos) <= 11] = [156, 136, 126]
    return raw


def test_native_fill_has_two_distinct_outward_edges():
    r = paint.paint_edges(profiles())[0]
    assert r[:, 3].all()
    np.testing.assert_allclose(r[:, 0], [11.5, -11.5], atol=0.7)
    v = paint.paint_edges(profiles()[:, :, ::-1])[0]
    np.testing.assert_allclose(v, r)


def test_shadow_red_stripe_mask_and_inconsistent_tangent_are_not_blue():
    raw = profiles()
    raw[:, :, :, 1:] = 128
    assert not paint.paint_edges(raw)[:, :, 3].any()
    raw = profiles()[:, :, :, [0, 2, 1]]
    assert not paint.paint_edges(raw)[:, :, 3].any()
    raw = profiles()
    raw[:, 1, :, 0] = 0
    assert not paint.paint_edges(raw)[:, :, 3].any()
    raw = profiles()
    raw[:, 0] = np.roll(raw[:, 0], 12, axis=1)
    assert not paint.paint_edges(raw)[:, :, 3].any()


def test_crease_open_arc_has_no_closing_edge_and_reverses_polarity():
    def point(key, u):
        return np.column_stack((20 * np.cos(u * np.pi), 10 * np.sin(u * np.pi), np.zeros(len(u)))), None

    def project(core, frame, xyz):
        return dict(uv=xyz[:, :2], status=np.zeros(len(frame), int))

    f = NS(at=point, core=None, keys=[0, 1])
    c = NS(project=project)
    labels = np.array(["ice.goal_line_left:segment0", "ice.goal_crease_left"])
    pid, st, dist = paint.crease_candidates(
        f, c, np.zeros(2, int), np.zeros((2, 2)), np.array([[0.0, 1.0], [0.0, -1.0]]), np.array([0, 1]), labels
    )
    np.testing.assert_array_equal(pid, [1, 1])
    np.testing.assert_allclose(dist, [[10.0, np.inf], [np.inf, -10.0]])
    np.testing.assert_allclose(np.diag(st), [0.5, 0.5])
    assert np.isnan(st[0, 1])


def test_paint_factor_cannot_replace_source_pixel():
    b = NS(a=dict(frame=np.array([5, 6]), uv=np.array([[12.0, 34.0], [16.0, 36.0]])))
    rows = [dict(row=0), dict(row=1, paint=1, paint_pid=5, paint_station=0.54, paint_x=16.0, paint_y=49.0)]
    pos, ids, a = fit.boundary_data(rows, b)
    assert list(pos) == [1] and list(ids) == [1] and a["frame"][0] == 6
    np.testing.assert_allclose(a["uv"][0], [16.0, 49.0])
    np.testing.assert_allclose(b.a["uv"][1], [16.0, 36.0])


def test_reversing_scan_does_not_change_chosen_section():
    # Third sample is the true median. The scan offsets have opposite signs
    # from the projection normal while the pixel coordinates stay unchanged.
    normal = np.tile([0.0, 1.0], (3, 1))
    a = dict(
        used=np.ones(3, bool),
        goal=np.zeros(3, int),
        frame=np.zeros(3, int),
        index=np.arange(3),
        pid=np.full(3, 4),
        normal=normal,
        measured=np.zeros((2, 3, 6)),
        uv=np.zeros((3, 2)),
    )
    a["measured"][:, :, 0] = [0.9, -0.35, -0.1]
    err = np.array([0.0, 0.6, 0.8])
    i, _ = fit.representatives(a, err, normal)
    assert i.tolist() == [2]
    a["normal"] = -normal
    a["measured"] *= -1.0
    reversed_i, _ = fit.representatives(a, err, normal)
    np.testing.assert_array_equal(i, reversed_i)


def test_motion_regularizer_tracks_measured_motion_and_limits_only_outlier():
    n = 6
    start = 3 * n - 9
    M = sparse.vstack([sparse.csr_matrix((start, n)), sparse.eye(n)], format="csr")
    p = NS(controls=np.zeros(n), b=NS(L=M, offset=np.r_[np.zeros(start), [10000.0, -0.3, 0.2, 0.0, 0.0, 0.0]]))
    x = fit.stabilize(p, sparse.eye(n), np.zeros(n), sparse.csr_matrix((0, n)), np.empty(0))
    assert -1.2 <= x[0] < -0.75
    assert 0.26 < x[1] < 0.31 and -0.22 < x[2] < -0.16
    np.testing.assert_allclose(x[3:], 0.0)


def test_missing_motion_never_invents_an_interval():
    p = NS(controls=np.zeros(6), b=NS(L=sparse.csr_matrix((9, 6)), offset=np.zeros(9)))
    x = fit.stabilize(p, sparse.eye(6), np.zeros(6), sparse.csr_matrix((0, 6)), np.empty(0))
    np.testing.assert_allclose(x, 0.0)


def test_a_full_blue_band_needs_distinct_exposures_and_confirmed_windows(monkeypatch):
    # A stripe scan crossing the blue fill with one physical arc at the far edge.
    labels = np.array(["ice.goal_line_left:segment0", "ice.goal_crease_left"])
    a = dict(
        goal=np.ones(6, int),
        frame=np.zeros(6, int),
        uv=np.zeros((6, 2)),
        normal=np.tile([0.0, 1.0], (6, 1)),
        colour=np.repeat(profiles(), 6, axis=0),
        labels=labels,
        pid=np.zeros(6, int),
        used=np.ones(6, bool),
    )
    ctx = ({"test": {}}, {}, set(), {}, None, None, None, None, None)
    monkeypatch.setattr(paint.marks, "camera", lambda *args: (None, None))
    expected = np.tile([11.0, np.inf], (6, 1))

    def project(*args):
        return np.ones(6, int), np.tile([0.5, np.nan], (6, 1)), expected

    monkeypatch.setattr(paint, "crease_candidates", project)

    def vote():
        return paint.goal_evidence(ctx, "test", "s", a)

    assert not vote()["conflict"].any()
    a["frame"] = np.repeat([1, 2, 3], 2)
    v = vote()
    assert v["conflict"].all() and v["eligible"][:, 0].all() and not v["eligible"][:, 1].any()
    a["used"][-2:] = False
    assert not vote()["conflict"].any()
    a["used"][:] = True
    expected[:, 0] = 42.0
    assert vote()["conflict"].all() and not vote()["eligible"].any()
