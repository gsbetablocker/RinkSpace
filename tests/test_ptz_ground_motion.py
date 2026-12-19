"""Ground errors must be observable, paired and measured on unmodified native support."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_ground_motion as review
from rinkspace.session import ptz_ground_fit as fit


def test_curve_normal_not_pseudopoint_and_smallest_ring_excluded():
    # 1 world unit = 1 m, the y direction appears 10x shorter than x.
    jac = np.array([[100., 0., 0.], [0., 10., 0.]])
    paths = {label: dict(kind=1, label="house:" + label, layer="ice")
             for label in ("outer", "middle", "inner", "center")}
    paths["board"] = dict(kind=0, label="board", layer="board")
    f = SimpleNamespace(paths=paths, keys=list(paths), core=None, at=lambda k, t: (t, None))

    def project(core, index, xyz, jac=False):
        return dict(status=np.zeros(len(index)), jacobian_xyz=jacobians[index])

    jacobians = np.broadcast_to(jac, (6, 2, 3))
    a = dict(keep=np.ones(6, bool), path=np.array([0, 1, 2, 3, 4, 0]), frame=np.arange(6),
             fixed=np.arange(6) == 5)
    z = dict(station=np.zeros(6), normal=np.array([[1., 0.], [0., 1.], [2**-.5, 2**-.5]] * 2),
             duv=np.broadcast_to([3., 4.], (6, 2)))
    mm = fit.ice_scale(f, SimpleNamespace(project=project), a, z, 1.)
    np.testing.assert_allclose(mm[:3], [10., 100., 1000. / np.sqrt(5050)])
    assert np.isnan(mm[3:5]).all()
    np.testing.assert_allclose(mm[5] * 5, np.hypot(30., 400.))


def test_parallel_edges_cannot_infer_2d_translation_even_with_many_observations():
    shape = np.tile([[0., 1.]], (200, 1))
    groups = np.repeat([1, 2], 100)
    d = np.ones(200)
    assert review.translation(shape, d, groups, d) is None
    shape[:100] = [1., 0.]
    shift, spread, rank = review.translation(shape, shape @ [3., -2.], groups, d)
    np.testing.assert_allclose(shift, [3., -2.])
    assert spread < 1.e-10 and rank > .99
    assert review.translation(shape, d, np.zeros_like(groups), d) is None


def test_sensor_jacobian_rejects_grazing_singular_and_air_queries():
    jac = np.array([np.diag([.1, .01]), np.diag([.1, 0]), np.diag([1., 1.])])
    inv = review.metric(jac, np.array([True, True, False]))
    np.testing.assert_allclose(inv[0], np.diag([10., 100.]))
    assert np.isnan(inv[1:]).all()


def test_site_comparison_does_not_replace_missing_with_zero_or_new_points():
    x = np.array([np.nan, 3., 4., 120.])
    y = np.array([10., 1., 2., np.nan])
    rows = review.metrics_table("synthetic", np.ones(len(x), bool),
                                {k: x for k in review.METRICS}, {k: y for k in review.METRICS})
    assert all(r["n"] == 2 and r["lost"] == 1 and r["before_med"] == 3.5 for r in rows)
    assert review.paired(x, y, np.array([True, False, False, True])) == {"n": 0}


def test_local_motion_includes_pairs_starting_outside_and_removes_consensus_outliers():
    tr = dict(idx=np.arange(5), pairs=np.ones((5, 7)), double=np.ones((4, 5)))
    tr["pairs"][0, 6] = 0
    tr["double"][:, 0] = np.arange(4)
    base = dict(miss=np.zeros(4, bool), miss2=np.zeros(4, bool))
    local, flags = review.local_tracks(tr, base, np.arange(6) == 2)
    np.testing.assert_array_equal(local["idx"], [1, 2])
    np.testing.assert_array_equal(local["double"][:, 0], [0, 2])
    assert len(flags[0]) == len(flags[1]) == 2


def test_cuts_need_both_sides_and_compare_bias_not_a_skater_velocity():
    def shot(value):
        return dict(pts=np.arange(8), east_mm=np.full(8, value), north_mm=np.zeros(8))
    old = dict(a=shot(12.), b=shot(32.), c=shot(np.nan))
    new = dict(old, b=shot(15.))
    first, last = review.cut_checks(list(old), old, new, 5)
    assert first["before_mm"] == 20 and first["after_mm"] == 3
    assert "before_mm" not in last and "after_mm" not in last


def test_even_one_new_station_crossing_vetoes_net_improvement():
    with pytest.raises(ValueError, match="new crossing"):
        review.verify.extra.projection_cost(np.array([3.999, 20., -10.]), np.array([-4., 0., 0.]))


def test_better_rms_cannot_mask_a_higher_peak():
    result = review.paired(np.array([10., 10., 10.]), np.array([0., 0., 11.]), np.ones(3, bool))
    assert result["before"] > result["after"] and review.worse_peak(result)
    assert not review.worse_peak(dict(n=0))


def test_nonfinite_offscreen_jacobians_are_never_inverted():
    mat = np.broadcast_to(np.eye(2), (2, 2, 2)).copy()
    mat[0] = np.nan
    inv = review.metric(mat, np.array([False, True]))
    assert np.isnan(inv[0]).all()
    np.testing.assert_array_equal(inv[1], np.eye(2))


def test_protection_includes_the_whole_rolling_shutter_support(monkeypatch):
    from dataclasses import replace
    from rinkspace.review.ptz_inputs import Camera
    t = np.arange(30) * .02
    c = Camera(pts=np.arange(30), rig=np.zeros(43), ctrl=np.zeros((121, 3)), time=t, first=0., dt=.005)
    c.rig[37] = .025
    monkeypatch.setattr(review.fit.model, "chart", lambda cam, **kwargs: (cam, None, None))
    moved = replace(c, ctrl=c.ctrl.copy())
    moved.ctrl[40, 0] = .05
    with pytest.raises(ValueError, match="rolling shutter boundary"):
        review.ensure_unchanged(None, c, moved, np.arange(30) == 10)
    with pytest.raises(ValueError, match="physical parameter"):
        review.ensure_unchanged(None, c, replace(c, rig=c.rig + 1.), np.zeros(30, bool))
