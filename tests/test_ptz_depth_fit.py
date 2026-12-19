"""Numerical and evidence invariants for the two-stage depth experiment."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_depth_fit as review
from rinkspace.session import ptz_depth_fit as fit
from rinkspace.session import ptz_parallax as pa


def test_overlap_never_borrows_an_adjacent_exposure():
    i, j = fit.overlap(np.array([13, 11, 21]), np.array([11, 14, 13, 10, 11]))
    assert sorted(zip(i, j)) == [(0, 2), (1, 0), (1, 4)]
    assert not len(fit.overlap(np.arange(4), np.empty(0, int))[0])


def test_depth_is_relative_and_multiple_edges_share_one_budget():
    q = SimpleNamespace(
        pairs=np.array([[0, 1], [2, 3]]),
        clock=np.array([4, 4, 5, 5]),
        vf=np.array([4, 5, 5]),
        B=sparse.csr_matrix(np.tile([[1.0, 2.0], [0.0, 0.0]], (4, 1))),
        E=sparse.csr_matrix([[1.0, -1.0]] * 3),
        xy=np.c_[[4.0, 8.0, 6.0, 8.0], np.zeros(4)],
        z=np.array([3.0, -3.0, -4.0]),
    )
    t = fit.terms(q)
    np.testing.assert_allclose(t.A.toarray(), [[0, 3]] * 3)
    np.testing.assert_allclose(t.disparity, [3.0, 10.0, 11.0])
    np.testing.assert_allclose(t.gap0, [-4.0, -2.0])
    np.testing.assert_allclose(np.bincount(t.i, weights=t.weights), t.support)


def test_shared_geometry_and_separate_programme_heads_preserve_readout():
    nc = len(pa.CAMERA)
    groups = {0: ("first", "a"), 1: ("first", "a"), 2: ("second", "a")}
    blocks = {k: SimpleNamespace(nc=1, side=True) for k in groups}
    parts = {
        k: dict(H=np.eye(nc + 1), g=np.ones(nc + 1) * (1.0 if k < 2 else -1.0), conditional=np.zeros((3, nc + 2)))
        for k in groups
    }
    d = fit.joint(blocks, parts, groups, field=0.1, lateral=0.2, ridge=0.0, fieldridge=0.0)
    np.testing.assert_allclose(d[0], d[1])
    assert d[0][3] < 0 < d[2][3]
    assert d[0][-1] == d[2][-1] == -0.1
    assert all(x[3 + pa.CAMERA.index("readout")] == 0.0 for x in d.values())
    fixed = fit.joint(blocks, parts, groups, field=0.0, selection=())
    assert all(not x.any() for x in fixed.values())


def test_trace_requires_visible_evidence_on_both_sides_and_excludes_origin():
    scores = np.zeros((2, 5, 11))
    scores[1, 0, [0, 1, 3, 4, 5]] = 10.0
    scores[1, 1, [0, 1, 5, 7]] = 10.0
    scores[1, 2, [0, 1, 6, 7]] = 10.0
    scores[1, 3, :] = 10.0
    scores[0, 3, :] = 12.0
    scores[1, 4, :] = np.nan
    select, count, _ = review.trace_competition(scores, np.ones(5, bool), np.full(5, 8.0))
    assert select.tolist() == [False, False, True, False, False]
    assert count.tolist() == [4, 3, 4, 0, 0]


def test_cross_section_rejects_blank_occluded_and_single_flank():
    pixels = np.array(
        [
            [160, 160, 131, 130, 132, 160, 160],
            [160, 160, 131, 130, 132, 130, 130],
            [0, 160, 131, 130, 132, 160, 160],
            [160] * 7,
        ],
        dtype=np.uint8,
    )
    x = review.trace_scores(pixels[:, None, :], np.ones(4, bool)).ravel()
    assert x[0] == 29 and x[1] < 0 and not np.isfinite(x[2]) and x[3] == 0


def test_repeated_points_in_one_frame_are_not_temporal_support():
    clock = np.array([4, 4, 4, 5, 7, 15, 16, 17])
    ok = review.recurring(clock, np.array([1, 1, 1, 1, 1, 1, 1, 0], bool))
    assert ok.tolist() == [True] * 5 + [False] * 3


def test_foreign_needs_two_programmes_and_distinct_native_pts_in_both():
    times = 256 * np.arange(7)
    a = np.zeros((7, 2))
    a[-1] = [1.0, 2.0]
    b = np.full_like(a, 0.04)
    pool = {"a": (a, times), "b": (b, times), "other": (a, np.zeros(7, int))}
    hits = review.repeats(pool)
    assert hits["a"].tolist() == [True] * 6 + [False] and hits["b"].all() and not hits["other"].any()
    pool.pop("b")
    assert not any(x.any() for x in review.repeats(pool).values())
    assert review.foreign_pool(({"empty": {}}, None, None, None, None, None, None, None, None), {}) == ({}, {})


def test_unknown_retains_pixel_and_positive_weight_and_checks_the_clock():
    a = dict(
        fixed=np.array([False]),
        frame=np.array([0]),
        uv=np.array([[19.0, 20.0]]),
        path=np.array([3]),
        weight=np.array([2.0]),
    )
    b = SimpleNamespace(a=a, n_current=1, station=np.array([0.34]))
    c = SimpleNamespace(pts=np.array([10000]))
    r = dict(original=3, row=0, pts=10000, x=19.0, y=20.0, destination=-1, factor=0.05)
    for invalid in (dict(pts=9999), dict(original=2), dict(x=18.0), dict(factor=0.0)):
        with pytest.raises(ValueError):
            fit.change_materials(b, c, [{**r, **invalid}])
    audit = fit.change_materials(b, c, [r])
    assert len(audit["material_ids"]) == 0 and audit["weight_before"][0] == 2.0
    assert b.a["weight"][0] == 0.1 and a["path"][0] == 3 and a["uv"].tolist() == [[19.0, 20.0]]


def test_force_difference_zero_preserves_solution_and_nonzero_is_bounded():
    H = sparse.eye(12, format="csr")
    prior = sparse.eye(9, format="csr")
    np.testing.assert_array_equal(fit.response_step(H, np.zeros(9), prior), np.zeros(9))
    y = fit.response_step(H, np.full(9, 1.0e4), prior)
    np.testing.assert_allclose(y, -0.25)


def test_existing_large_residuals_are_also_protected_but_improvements_remain_free():
    D = sparse.eye(5, format="csr")
    g = np.zeros(5)
    err = np.array([5.0, -5.0, -1.0, 6.0, -6.0])
    d = np.array([4.0, -4.0, 3.0, -3.0, 3.0])
    H, g = fit.limit_change(sparse.csr_matrix((5, 5)), g, D, err, d, 2.0, 0.9)
    np.testing.assert_array_equal(H.diagonal(), [2.0, 2.0, 2.0, 0.0, 0.0])
    np.testing.assert_allclose(g, [-1.8, 1.8, -5.8, 0.0, 0.0])


def test_competing_curve_must_not_invent_extensions_past_endpoints():
    def at(key, t):
        return np.c_[t * 100.0, t * 0, t * 0], np.c_[np.full(len(t), 100.0), t * 0, t * 0]

    def project(core, frames, xyz, jac):
        return dict(status=np.zeros(len(xyz)), uv=xyz[:, :2], jacobian_xyz=np.tile(np.eye(2, 3), (len(xyz), 1, 1)))

    field = SimpleNamespace(core=None, keys=["short"], paths={"short": {"kind": 0}}, at=at)
    a = dict(frame=np.array([6]), uv=np.array([[50.0, 2.0]]), normal=np.array([[0.0, 1.0]]))
    offset, values, s = review.native_trace(
        field, SimpleNamespace(project=project), a, np.array([0]), np.array([0.5])
    )
    assert np.isnan(values[0, abs(offset) > 50]).all()
    np.testing.assert_array_equal(values[0, abs(offset) < 50], -2.0)
    assert s[0] == 0.5


def test_same_support_required_for_depth_comparison(tmp_path):
    before = tmp_path / "depth"
    after = tmp_path / "result"
    before.mkdir()
    after.mkdir()
    sample = dict(
        programme="a", shot="b", pts=100, common=6, gap=3, edge=-2, minus_edge=8, edge_n=1, edge_labels="v"
    )

    def write(folder, row):
        review.csv_file(folder / "synchronous.csv", [dict(row, variant=h) for h in ("prior", "joint")])

    write(before, sample)
    write(after, dict(sample, pts=101))
    with pytest.raises(ValueError, match="changed joint frames"):
        review.compare_depth(["a"], before, after)
    write(after, dict(sample, common=-2, edge=-1, minus_edge=-1))
    v = review.compare_depth(["a"], before, after)["a"]
    assert v["before"]["minus_edge"]["p50"] == 8 and v["resolved"]["minus_edge"]["p50"] == 1
