"""Depth reconciliation, finite ice markings, and preservation of measured support."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_ice_marks as review
from rinkspace.session import ptz_experiment, ptz_ice_marks as fit


def test_reconciliation_needs_ancestry():
    with pytest.raises(ValueError, match="complete depth inputs"):
        ptz_experiment.run(NS(workers=1, reconcile_from="a", depth_from=None))


def test_arc_budget_has_positive_fallback_and_signed_reread():
    a = NS(
        labels=np.array(["a:outer", "b:outer", "b:inner"]),
        pid=np.array([0, 1, 2, 0]),
        start=np.ones(4),
        used=np.array([True, True, True, False]),
        shift=np.array([[1.0, -2.0, 0.0, np.nan], [3.0, -2.0, 0.0, np.nan]]),
    )
    y, w = fit.arc_objective(a, "a", 2.0)
    np.testing.assert_allclose(y, [2.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(w, [2.0, 1.2, 0.9, 0.16])


def test_median_guard_uses_different_middle_ranks_for_each_version():
    a = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    prior = np.array([-0.5, 1.0, 2.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0])
    now = np.array([4.0, 2.0, -9.0, 5.0, 0.0, -8.0, 4.0, 2.0, 3.0, 5.0, 9.0, 9.0, 9.0, 8.0, 8.0, 8.0, 8.0])
    valid = np.ones(len(a), bool)
    valid[4] = False
    ids, med = fit.median_support(a, valid, prior, now)
    np.testing.assert_array_equal(ids, [[0, 3], [6, 6]])
    np.testing.assert_array_equal(med, [1.5, 1.0])
    assert fit.median_support(a, ~valid, prior, now)[0].shape == (0, 2)
    assert not len(fit.median_support(a, valid, prior, prior)[0])


def readings(y, repeat=1):
    x = np.repeat(np.r_[np.arange(0, 0.5, 0.05), np.arange(1.2, 1.7, 0.05)], 6 * repeat)
    return np.c_[x, np.full_like(x, y)], np.resize(np.arange(6) * 256 + 143, len(x))


def test_ridges_require_different_times_and_programmes():
    p, t = readings(0.1)
    assert not review.ridge_knots({"a": (p, t)})
    assert not review.ridge_knots({"a": (p, t), "b": (p, t * 0)})
    assert not review.ridge_knots({"a": (p, t), "b": readings(0.4)})
    segments = review.ridge_knots({"a": (p, t), "b": readings(0.16, 7)})
    assert len(segments) == 2
    for segment in segments:
        np.testing.assert_allclose(review.knots(segment)[:, 1], 0.13)
        np.testing.assert_allclose(review.knots(segment, "b")[:, 1], 0.1)
        np.testing.assert_allclose(review.knots(segment, "a")[:, 1], 0.16)
        assert all(n["observations"]["b"]["frames"] == 6 for n in segment)


def test_projected_nearest_point_respects_gaps_direction_and_visibility():
    def project(core, frame, xyz):
        return {"uv": xyz[:, :2] * 10.0, "status": (frame == 9).astype(int)}

    line = lambda x: dict(axis=0, pos=x, value=0.5)
    segments = [[line(0.0), line(1.0)], [line(2.0), line(3.0)]]
    world, n, err = review.branch(
        NS(core=None),
        NS(project=project),
        {"metres": 1.0},
        np.array([4, 4, 4, 9, 4]),
        np.array([[6.0, 8.0], [14.0, 5.0], [7.0, 5.0], [9.0, 5.0], [34.0, 5.0]]),
        np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        segments,
    )
    np.testing.assert_allclose(err, [3.0, 4.0, np.inf, np.inf, 4.0])
    np.testing.assert_allclose(world[[0, 1, 4]], [[0.6, 0.5], [1.0, 0.5], [3.0, 0.5]])
    np.testing.assert_allclose(n[0], [0.0, 1.0])


def test_second_stripe_needs_both_sides_without_mask_or_dark_ridge_overlap():
    span = np.arange(-9.0, 9.01, 0.5)
    scan = np.full((6, 6, len(span)), 171, np.uint8)
    scan[:5, :, abs(span - 1.0) <= 0.5] = 149
    scan[1, 3:] = 171
    scan[2, 1, 0] = 0
    scan[3, 3:, abs(span + 2.0) <= 0.5] = 121
    pos, valid = review.second_stripe(scan, span, np.array([10.0, 10.0, 10.0, 10.0, 5.0, 10.0]), np.full(6, 4.0))
    np.testing.assert_array_equal(valid, [True, False, False, False, False, False])
    assert abs(pos[0] - 1.0) <= 0.5


def test_weak_extra_factor_limited_per_frame(monkeypatch):
    n = 13
    a = dict(uv=np.tile([0.0, 4.0], (n, 1)), frame=np.r_[np.zeros(12, int), 1])
    p = NS(b=NS(f=NS(core=None), a=a, w={"metres": 2.0}), delta=np.zeros(30))
    events = [dict(row=i, mark=1, nx=0.0, ny=1.0, ground_x=0.0, ground_y=6.0) for i in range(n)]
    c = NS(project=lambda core, frame, xyz: dict(status=np.zeros(len(frame)), uv=xyz[:, :2]))
    monkeypatch.setattr(
        fit.ps, "local_jacobian", lambda b, c, d, fn_frame, fn: (fn(c), sparse.csr_matrix(np.ones((n, 1))))
    )
    audit = dict(weight_before=np.ones(n))
    H, g = fit.mark_response(p, c, events, audit, sparse.eye(1), np.zeros(1))
    np.testing.assert_allclose(audit["mark_start"], 1.0)
    np.testing.assert_allclose(audit["mark_weight"][:12], 0.35 / np.sqrt(2.0))
    assert audit["mark_weight"][-1] == 0.35
    assert H[0, 0] == pytest.approx(1.0 + 7.0 * 0.35**2)
    assert g[0] == pytest.approx(7.0 * 0.35**2)
    assert fit.mark_response(p, c, [], {}, H, g)[0] is H
    events[0]["ny"] = 0.0
    with pytest.raises(ValueError, match="ridge direction"):
        fit.mark_response(p, c, events, {}, H, g)


def test_cases_include_worst_local_change_and_real_second_stripe():
    pts = [
        dict(programme="a", shot="s", pts=t, label="r", prior_reread=1, joint_reread=v, n=n)
        for t, v, n in ((111, 3.0, 8), (222, 0.2, 20), (333, 10.0, 1))
    ]
    event = dict(programme="a", shot="s", pts=444, label="h", mark=1, second=1)
    assert {r["pts"] for r in review.cases(["a"], [event], pts)} == {111, 222, 444}


def test_centres_radii_and_lanes_revert_separately_on_the_same_field():
    d = np.arange(1.0, 13.0)
    step = np.r_[[100.0, 200.0], d]
    variants = dict(review.rollback(d, step))
    centres = np.array([0, 1, 5, 6])
    radii = np.array([2, 3, 4, 7, 8, 9])
    np.testing.assert_array_equal(variants["undo_centres"][centres], 0.0)
    np.testing.assert_array_equal(variants["undo_centres"][radii], d[radii])
    np.testing.assert_array_equal(variants["undo_radii"][centres], d[centres])
    np.testing.assert_array_equal(variants["undo_radii"][radii], 0.0)
    for tag in ("undo_radii", "undo_centres"):
        np.testing.assert_array_equal(variants[tag][-2:], d[-2:])
    np.testing.assert_array_equal(variants["undo_surface"], 0.0)
    np.testing.assert_array_equal(d, np.arange(1.0, 13.0))


def test_extra_panel_protection_only_on_nonice_regions_and_actual_verticals():
    q = NS(
        side=False,
        median=np.ones(3),
        baseline=np.ones(3),
        layer=np.array(["board", "advertisement", "ice"]),
        D=sparse.eye(4, format="csr")[:3],
        E=sparse.eye(4, format="csr")[3:],
        ed=np.array([1.0]),
    )
    cfg = fit.config({"targets": ["a", "b"]})
    q.targets = np.array([False, False, True])
    for direction in (1.0, -1.0):
        h, g = fit.active_limits(q, np.full(4, direction * 0.22), sparse.eye(4), np.zeros(4), cfg)
        intensity = cfg["border_pull"] + (cfg["border_limit"] if direction == 1.0 else 0.0)
        np.testing.assert_allclose(h.diagonal(), 1 + np.array([intensity, intensity, 0.0, intensity]))
        assert g[2] == 0.0
    q.targets[2] = False
    h, g = fit.active_limits(q, np.full(4, 0.22), sparse.eye(4), np.zeros(4), cfg)
    assert h[2, 2] == 1.0 + cfg["ice_pull"] + cfg["ice_limit"]
    assert g[2] != 0.0


def test_measurement_must_be_supported_by_the_other_programme_and_both_windows(monkeypatch, tmp_path):
    n = 7
    f = NS(core=None)
    c = NS(pts=13 + 256 * np.arange(n))
    monkeypatch.setattr(review, "camera", lambda *a: (f, c))
    monkeypatch.setattr(review, "digest", lambda *a: "id")

    def branch(f, c, w, frame, uv, normal, segment, omit=None):
        pred = np.ones(n)
        pred[3 if omit else 4] = 5.0
        return np.zeros((n, 2)), normal, pred

    monkeypatch.setattr(review, "branch", branch)
    ctx = ({"pg": {"source_sha256": "source"}}, None, None, {}, None, None, None, None, tmp_path)
    scan = np.full((n, 6, 37), 154, np.uint8)
    a = dict(
        index=np.arange(n),
        source="source",
        frame=np.arange(n),
        pts=c.pts.copy(),
        fit="id",
        pid=np.zeros(n, int),
        labels=["line"],
        uv=np.ones((n, 2)),
        normal=np.tile([0.0, 1.0], (n, 1)),
        world=np.zeros((n, 2)),
        measure=np.zeros((2, n, 3)),
        line_error=np.full(n, 10.0),
        scan=scan,
        span=np.arange(-9.0, 9.01, 0.5),
        used=np.ones(n, bool),
    )
    a["measure"][1, 5, 0] = 2.0
    a["used"][6] = False
    result = review.classify(ctx, "pg", "k", {"line": []}, a)
    np.testing.assert_array_equal(result["accepted"], [True] * 3 + [False] * 4)
    a["used"][1] = False
    assert not review.classify(ctx, "pg", "k", {"line": []}, a)["accepted"].any()
    a["pts"][0] += 1
    with pytest.raises(ValueError, match="mark support"):
        review.classify(ctx, "pg", "k", {"line": []}, a)


def test_fixed_material_runs_need_the_same_pts_and_separate_raw_from_ridge(tmp_path):
    key = dict(programme="p", shot="s", path=2, axis="y", first=100, last=1380)
    frames = [dict(key, pts=t, variant="joint") for t in range(100, 1381, 256)]
    review.csv_file(tmp_path / "persistent.csv", frames)
    review.csv_file(tmp_path / "icecheck.csv", [dict(r, status="consistent", joint=8.0) for r in frames])
    review.csv_file(tmp_path / "runs.csv", [dict(key, usable=6, high=6)])
    samples = {("p", "s", r["pts"], 2, "y"): (8.5, 8.5, False, True, 0.9) for r in frames}
    entry = review.dr.fixed_runs(tmp_path, samples)[0]
    assert entry["classification"] == "foreign"
    assert entry["same_label_high"] == entry["reassigned_high"] == 6
    assert entry["with_ridge_high"] == 0
    samples[("p", "s", 101, 2, "y")] = samples.pop(("p", "s", 100, 2, "y"))
    with pytest.raises(ValueError, match="missing fixed exposure"):
        review.dr.fixed_runs(tmp_path, samples)


def test_earlier_runs_keep_native_members_when_neither_new_version_triggers():
    r = dict(programme="p", shot="k", layer="ice", pts="123", path="32", label="line", n="5", axis="y")
    records = review.sr.ice_groups([], [], [], [r])
    result = records["p", "k"][123, 32, "y"]
    assert result["n"] == 5 and result["persistent"] == 1 and result["current"] == 0
    with pytest.raises(ValueError, match="region mapping"):
        review.sr.ice_groups([dict(r, n=6)], [], [], [r])
