"""Physical and optical confounds must survive independent checks on the same pixels."""
from dataclasses import dataclass

import numpy as np
import pytest

from rinkspace.review import ptz_depth_edges as edges
from rinkspace.review import ptz_depth_samples as sample
from rinkspace.review import ptz_depth_model as model


def wall_ice():
    z = np.zeros((8, len(sample.CELL)))
    z[:, 1] = [0, 0, 1, 1, 2, 3, 4, 6]
    z[:, 8:11] = [[0, 1, -.5], [0, 1, -.4], [0, 1, .3], [0, 1, .2],
                  [0, 1, 0], [1, 0, -.1], [0, 1, .6], [0, 1, .6]]
    z[:, 15] = [.2, .2, .2, .2, .2, 0., .24, .29]
    for j, layer in enumerate([0, 0, 1, 1, 2, 2, 3, 3]):
        z[j, 16+layer] = -z[j, 15]
    z[:, 7] = z[:, 8:11]@[2., 3., -1.]+z[:, 15]*50.
    return z


def test_common_tilt_and_depth_are_distinct():
    z = wall_ice()
    eff, ptz, _ = model.project_out(z)
    assert model.solve_height(eff[-2:]) == pytest.approx(50.)
    assert np.allclose(eff[:, 3:8].sum(1), 0.)
    z[:, 7] += 32.*z[:, 9]
    adjusted, delta, _ = model.project_out(z)
    np.testing.assert_allclose(adjusted, eff, atol=1.e-10)
    np.testing.assert_allclose(delta[:, 0]-ptz[:, 0], [0., 32., 0.], atol=1.e-9)
    assert model.worst(z) > 1.
    assert model.worst(z, ("height",)) < 1.e-8


def test_changing_ice_reference_does_not_relabel_height():
    z = wall_ice()
    z[:, 19] += .01
    with pytest.raises(ValueError, match="gauge"):
        model.project_out(z)
    z = wall_ice()
    z[:, 8] = 0.
    with pytest.raises(ValueError, match="underdetermined"):
        model.project_out(z)
    assert model.solve_height(np.zeros((4, 10))) is None


def test_shared_minimax_must_use_one_physical_offset():
    a, b = wall_ice(), wall_ice()
    b[:, 7] -= 100.*b[:, 15]
    cases = [("a", a, 8.), ("a", b, 8.)]
    assert model.shared_worst(cases, ("height",))[0] > 1.
    value, moves, params, centre = model.shared_worst([cases[0], ("b", b, 8.)], ("height",))
    assert value < 1.e-8
    for n, (k, z) in enumerate((("a", a), ("b", b))):
        delta = model.physical(params, centre, k, 8.)
        assert np.allclose(z[:, 7], z[:, 8:11]@moves[n]+z[:, 13:]@delta)


def test_both_rail_station_and_exposure_must_match():
    a = dict(kind=np.array([0, 0, 0, 1, 1, 1]), station=np.array([3., 4., 5., 3., 5., 6.]),
             frame=np.array([3, 3, 3, 3, 4, 3]), xyz=np.zeros((6, 3)), uv=np.zeros((6, 2)))
    g = np.ones((6, 3))*.2
    p = sample.pairs(a, np.arange(6.), g, np.ones(6), np.ones(6, bool), np.ones(6))
    assert p.shape == (1, len(sample.RAIL))
    assert p[0, 5] == 3. and p[0, 6] == 15.
    assert not len(sample.pairs(a, np.arange(6.), g, np.ones(6), np.zeros(6, bool), np.ones(6)))


def test_transform_rotates_world_axes_but_preserves_tilt_axis_and_ink():
    @dataclass
    class Camera:
        rig: np.ndarray
        ctrl: np.ndarray

    c = Camera(np.r_[np.eye(3).ravel(), 0., 0., 1., 1., 0., 0., 0., 0., .02], np.zeros((6, 3)))
    x, xyz = model.transforms(c, np.zeros((4, 3)), np.array([0, 1, 2, 5]),
                              [0., 0., 60., 6., 12., 0., -6., 1., 0.], np.ones(3), 2000., 60.)
    np.testing.assert_allclose(xyz[:, 2], [.0001, .0002, 0., -.0001])
    assert x.rig[17] == pytest.approx(.021) and c.rig[17] == .02
    assert np.allclose(x.rig[12:15], c.rig[12:15])
    assert x.rig[10] < 0.
    assert np.allclose(x.rig[:9].reshape(3, 3)@x.rig[9:12], c.rig[9:12])
    assert not c.ctrl.any()


def test_chroma_has_its_own_edge_and_can_fail():
    a = np.zeros((20, 5, 49), np.uint8)
    a[:, :3] = 156
    a[:, :3, 34:] = 164
    a[:, 3:] = 128
    a[:, 3, :26] = 134
    (y, _, ok), (c, _, valid) = edges.probe(a)
    assert ok and valid and y == pytest.approx(9.5) and c == pytest.approx(1.5)
    a[:, 3] = 128
    assert not edges.probe(a)[1][-1]
    assert not edges.locate(np.arange(49.), 1.)[-1]


def test_zoom_pairs_require_same_station_and_actual_focal_range():
    i = np.arange(24)
    p = np.zeros((len(i), 6))
    p[:, 5] = np.log(np.where(i < 10, 4000., 6000.))
    a = np.c_[i, i*0, np.full(len(i), 7), np.where(i < 10, 2., 4.),
              np.full(len(i), .1), np.zeros((len(i), 3))]
    d = dict(track=a, pose=p, pts=10+i*37)
    q = np.zeros((len(i), 3))
    pair, = model.zoom_pairs(d, q, ["arc"])
    assert pair["diff_mm"] == pytest.approx(20.)
    assert pair["low_pts"] in d["pts"]
    p[:, 5] = np.log(4000.)
    assert not list(model.zoom_pairs(d, q, ["arc"]))
    p[10:, 5] = np.log(6000.)
    a[10:, 2] = 8
    assert not list(model.zoom_pairs(d, q, ["arc"]))


def test_bounded_model_same_support_and_equal_programme_weight():
    z = wall_ice()
    eff = model.project_out(z)[0]
    other = eff.copy()
    other[:, 0] = -eff[:, 0]
    n = len(eff)
    frame = np.repeat(np.arange(3), n)
    data = (frame, (frame == 2).astype(int), np.full(3*n, "a"), np.full(3*n, 8.),
            np.tile(z[:, 1], 3), np.vstack([eff, eff, other]))
    coeff, _, stats, _ = model.fit_common(data, ("height",))
    assert abs(coeff["a", "height"]) < 1.e-8
    assert stats["rank"] == 1 and stats["boundary"] == 0
    constrained = (*data[:-1], np.tile(eff, (3, 1)))
    constrained[-1][:, 0] *= 10.
    coeff, _, stats, _ = model.fit_common(constrained, ("height",))
    assert coeff["a", "height"] == pytest.approx(200.)
    assert stats["boundary"] == 1

def test_channel_sign_and_missing_control_are_retained():
    n = 16
    rows = np.zeros((n, len(sample.BLUE)))
    rows[:, 2] = rows[:, 5] = -1.
    rows[:, 6] = np.linspace(10., 270., n)
    raw = np.full((n, 3, 5, 49), 128, np.uint8)
    raw[:, 0, :3, 30:] = 150
    raw[:, 0, 3, :25] = 140
    data = dict(blue=rows, profiles=raw, safe=np.tile([True, False, False], (n, 1)),
                checked=np.ones((1, 1), bool))
    v, = edges.compare(data)
    assert v["both"] == 1 and v["control"] == 0
    assert v["y_px"] == pytest.approx(-5.5) and v["difference"] == pytest.approx(5.)


def test_run_boundaries_and_native_clock():
    from rinkspace.review.ptz_depth_report import changes
    rows = [dict(programme="p", shot="s", mount="m", contour="c", model=name, frame=i, pts=37+256*i,
                 time=str(i), absolute=error) for name, error in [("prior", 2.), ("new", 4.)]
            for i in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11)]
    v, = changes(rows)
    assert v["n"] == 6 and v["first"] == 6 and v["change"] == "worse" and v["last_pts"] == 37+256*11
    rows[-1]["pts"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        list(changes(rows))

def test_same_slot_contrasts_preserve_image_column_and_minimum_support():
    from rinkspace.review.ptz_depth_report import run_sites
    frame = np.arange(5)
    a = dict(frame=frame, slot=np.array([3, 3, 3, 4, 4]), material=0*frame,
             uv=np.c_[10.+frame, 800.+frame])
    d = dict(pose=np.ones((5, 6)), track=np.c_[frame, frame*0, a["slot"], frame+1., np.zeros((5, 4))])
    span = dict(programme="p", shot="s", mount="m", contour="c", first=0, last=4, first_pts=97,
                last_pts=481, change="worse")
    row, = run_sites(d, a, [span], ["c"])
    assert row["slot"] == 3 and row["x"] == 11. and row["rest"] == 2.
    assert row["readings"] == 3 and row["first_pts"] == 97
