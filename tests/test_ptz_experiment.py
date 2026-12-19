"""CPU invariants for the native PTZ experiment. No event, video or DLL required."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review.ptz_compare import (NAMES, TITLES, isolated_changes, lines_intersect,
                                          junction_stations, profile)
from rinkspace.review.ptz_experiment_report import (MARGINS, audit_windows, decompose, metric_table,
                                                    regression_segments, union_counts, verdict, worst_change)
from rinkspace.review.ptz_ring_check import RADII, crossing, paired_tips
from rinkspace.session.ptz_experiment import conditional_fit, eliminate, spectrum
from rinkspace.session.ptz_factors import bind_mount, coords, correction_matrix, raw_tips, tips_xy


@pytest.mark.parametrize("n", [12, 13, 55, 56])
def test_cubic_increments_have_no_empty_trailing_column(n):
    a = correction_matrix(n, 6)
    assert np.all(np.asarray(a.sum(axis=0)) > 0)
    np.testing.assert_allclose(a @ np.ones(a.shape[1]), np.tile([.001, .001, .003], n))
    np.testing.assert_allclose((a @ np.tile([0, 1., 0], a.shape[1]//3)).reshape(-1, 3)[:, [0, 2]], 0)


def test_local_elimination_and_back_substitution_equal_full_solve():
    rng = np.random.default_rng(461)
    j = rng.normal(size=(91, 26))
    a = j.T @ j
    g = rng.normal(size=26)
    result = eliminate(sparse.csr_matrix(a), g, 19)
    common = -np.linalg.solve(result["H"], result["g"])
    local = result["conditional"] @ np.r_[1, common]
    np.testing.assert_allclose(np.r_[local, common], -np.linalg.solve(a, g), atol=1e-12)
    np.testing.assert_array_equal(result["raw_H"], a[19:, 19:])


def test_profile_reoptimizes_all_other_coordinates_and_keeps_the_pin():
    a = np.array([[3., 1.], [1., 2.]])
    g = np.array([1., -2.])
    v = conditional_fit(a, g, [1., 2.], {1: .5})
    np.testing.assert_allclose(v, [-.375, .5])
    assert spectrum(np.ones((2, 2)))["rank"] == 1
    assert spectrum(np.diag([1e-14, 1e9]))["rank"] == 2


def test_isolated_updates_use_full_gradient_and_do_not_slice_joint_solution():
    h = np.eye(6)
    h[2, 1] = h[1, 2] = .6
    spec = dict(field_sigma_cm=[1., 1., 1.], targets=["a", "b"])
    delta = isolated_changes(spec, h, np.ones(6))
    np.testing.assert_allclose(delta["radius"], [0, 0, -.5, 0, 0, -.5])
    np.testing.assert_allclose(delta["centres"], [-.5, -.5, 0, -.5, -.5, 0])
    assert not np.allclose(conditional_fit(h, np.ones(6), np.ones(6))[2], delta["radius"][2])


def test_layout_moves_shared_centres_and_just_the_selected_radii_in_cm():
    raw = dict(shared_geometry_options=1023, shared_layout=list(range(155)),
               paths=[dict(label=name+":inner", generated_code=code) for name, code in
                      [("one", 121), ("two", 125), ("front", 105)]])
    values = np.ones(161)
    values[[9, 10, 12]] = [2., 3., 4.]
    a = coords(raw, values, ["one", "two"], 60.)
    assert np.count_nonzero(a) == 6
    np.testing.assert_array_equal(a.argmax(axis=0), [54, 58, 82, 55, 59, 86])
    np.testing.assert_allclose(a.max(axis=0)*6000, [1/2, 1/2, 1/12]*2)
    with pytest.raises(ValueError, match="rear"):
        coords(raw, values, ["front"], 60.)


def test_mount_identity_requires_the_whole_shared_seed():
    a = SimpleNamespace(rig=np.zeros(43))
    assert bind_mount(None, a, a.rig.copy(), None) is a
    other = a.rig.copy()
    other[37] = .003
    with pytest.raises(ValueError, match="physical rig"):
        bind_mount(None, a, other, None)


def test_material_crossings_stay_on_bounded_segments():
    a, b = [0, 0, 0, 2, 0, 0], [.4, -1, 0, .4, 1, 0]
    assert lines_intersect(a, b) == pytest.approx(.2)
    assert lines_intersect(a, a) is None
    assert lines_intersect(a, [3, 1, 0, 3, -1, 0]) is None
    shot = SimpleNamespace(a=dict(path=np.array([0, 0])))
    f = SimpleNamespace(keys=["a", "b"], paths={"a":dict(kind=0, parameters=a), "b":dict(kind=0, parameters=b)})
    st = np.array([.5, .9])
    updated = junction_stations(shot, f, st, np.arange(2), np.array([1, -1]))
    np.testing.assert_allclose(updated, [.2, .9])
    np.testing.assert_allclose(st, [.5, .9])


class AffineCamera:
    def project(self, core, frames, xyz, jac=False):
        mat = np.array([[2., 0., 0.], [0., 1., 0.]])
        return dict(status=np.zeros(len(frames)), uv=xyz @ mat.T,
                    jacobian_xyz=np.broadcast_to(mat, (len(frames), 2, 3)))


def test_replay_profiles_only_sliding_rows_and_preserves_observed_pixels():
    def at(_, st):
        return np.c_[st, st*0, st*0], np.tile([1., 0, 0], (len(st), 1))
    f = SimpleNamespace(period=1., at=at)
    uv = np.array([[1.16, .03], [1.16, .03]])
    x = dict(path=np.zeros(2, int), s=np.full(2, .5), station=np.full(2, .5), radius=np.full(2, .1),
             frame=np.arange(2), uv=uv.copy(), fixed=np.array([False, True]))
    s = SimpleNamespace(a=x, n=2, kind=np.array([0]), native=None)
    empty = np.empty(0, int)
    d, world = profile(s, AffineCamera(), f, [("line", np.arange(2))], empty, empty)
    np.testing.assert_allclose(world[:, 0], [.58, .5])
    np.testing.assert_allclose(d, [.03, np.hypot(.16, .03)])
    np.testing.assert_equal(x["uv"], uv)


def test_readers_and_projected_extrema_are_separate():
    t = np.zeros((5, 13))
    t[:, 2:4] = [[0, -1], [0, 1], [1, -1], [1, 1], [0, 1]]
    t[:, 4:6] = 87
    t[0, 9] = 1
    t[4, 12] = 5
    x = raw_tips(t)
    assert len(x) == 4 and x[0, 9] == 1
    def at(_, st):
        angle = (st+.033)*2*np.pi
        return np.c_[4+np.cos(angle), 7+np.sin(angle), 0*angle], None
    f = SimpleNamespace(at=at, keys=["circle"], core=None)
    _, projected = tips_xy(f, AffineCamera(), x)
    np.testing.assert_allclose(projected, [6, 10, 6, 8], atol=1e-6)
    assert np.all(t[:, 4:6] == 87)


def test_width_and_offset_require_both_sides_of_the_same_ring():
    t = np.zeros((4, 13))
    t[:, :4] = [[0, 0, 0, -1], [0, 0, 0, 1], [1, 0, 0, -1], [1, 1, 0, 1]]
    labels = np.array(["ring:inner", "other:inner"])
    mid, half = decompose(t, labels, "ring", np.array([[8., -2., 10., 9.]]), 2)
    np.testing.assert_equal(mid, [[3., np.nan]])
    np.testing.assert_equal(half, [[-5., np.nan]])
    assert paired_tips(t, labels) == [(0, 0, 0, 1)]
    t[0, 9] = 1
    assert paired_tips(t, labels) == []
    with pytest.raises(ValueError, match="duplicate"):
        decompose(t[[0, 1, 1]], labels, "ring", np.ones((1, 3)), 1)


def test_opposite_arc_reader_ignores_flat_ambiguous_and_masked_signals():
    x = 150 + 20/(1+np.exp(-(RADII-.955)/.012))
    ambiguous = x.copy()
    ambiguous[35:42] = 150
    radius = crossing(np.stack([x, x, x*0, ambiguous]), np.array([True, False, True, True]))
    assert radius[0] == pytest.approx(.955, abs=.002)
    assert np.isnan(radius[1:]).all()


def test_all_trials_are_compared_on_the_same_finite_exposures():
    r = metric_table(np.array([[2., 3., 99.], [1., 2., np.nan], [5., 1., 1.]]))
    assert r["n"] == 2 and r["lost"] == 1 and r["p50"] == [2.5, 1.5, 3.]
    assert r["median_change"] == [0., -1., .5]
    assert metric_table(np.zeros((3, 0)))["p95"] == [None]*3
    assert len(set(NAMES)) == len(TITLES)


def test_regressions_require_continuity_and_union_across_metrics_not_shots():
    v = np.r_[np.ones(5)*2, np.nan, np.ones(6)*2, 1., np.ones(8)*2]
    hits = list(regression_segments(v, np.zeros(len(v)), 1.))
    assert [i.tolist() for i in hits] == [list(range(6, 12)), list(range(13, 21))]
    r = dict(programme="a", shot="one", first_index=4, n=6)
    assert union_counts([r, r | dict(first_index=6), r | dict(shot="two")]) == (2, 14)


def test_regression_blocks_even_when_target_improves():
    small = metric_table(np.array([[5.], [3.]]))
    table = dict.fromkeys((*MARGINS, "right_px", "activity_cm"), small)
    assert not verdict(table, 1, 0, 0)
    assert verdict(table, 1, 3, 0)
    assert verdict(table, 1, 0, 1)
    group = metric_table(np.tile([[2.], [4.]], (1, 20)))
    assert verdict(table, 1, 0, 0, [("side", group)])


def test_single_large_failure_not_hidden_by_sustained_filter():
    a = np.array([np.nan, 1., 351., 4.])
    ref = np.array([1., 1., 2., np.nan])
    assert list(regression_segments(a, ref, 1.)) == []
    assert worst_change(a, ref, 1.) == (2, 349.)
    assert worst_change(ref, a, 1.) is None


def test_recheck_keeps_exact_original_hits_including_repaired_exposures(tmp_path):
    pts = np.arange(100, 155, 5)
    t = np.zeros((2*len(pts), 13))
    t[:, 0] = np.repeat(np.arange(len(pts)), 2)
    t[1::2, 1] = 1
    t[:, 3] = 1
    t[1::2, 4] = 200
    t[1::2, 6:8] = 18
    t[7, 6:8] = 1
    np.savez(tmp_path/"pixels.npz", pts=pts, fx=np.full(len(pts), 1000.), tips=t)
    w = dict(programme="test", shot="xx", epoch="e", mount="side", tb=[1, 1000])
    a = np.zeros((len(NAMES), len(pts)))
    a[0] = 18
    a[:, 3] = np.nan
    matches = list(audit_windows(w, tmp_path, pts, ["a:inner", "b:inner"], ["a", "b"], {"right_px":a}))
    assert len(matches) == 1
    v = matches[0]
    assert v["hits"] == 10 and v["start"] == 100 and v["end"] == 150
    assert v["baseline"] == v["audit_signed"] == 18 and v["joint"] == 0
