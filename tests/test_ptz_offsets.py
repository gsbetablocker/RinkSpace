"""Diagnostics must not turn a search prior or a different station into a measured offset."""
import numpy as np
import pytest

from rinkspace.review import ptz_offset_controls as wall
from rinkspace.review import ptz_offset_model as model
from rinkspace.review import ptz_offset_report as report
from rinkspace.review.ptz_offset_sources import confirm


@pytest.mark.parametrize("kind,sign", [(wall.TOP, 1), (wall.FOOT, -1)])
def test_rail_chroma_transition_and_wrong_side(kind, sign):
    raw = np.full((2, 5, 49), 128, np.uint8)
    x = np.arange(-24, 25)
    raw[0, 3] = np.rint(128+sign*20*np.clip(.5+sign*(x-5.)/4., 0., 1.))
    raw[1, 3] = raw[0, 3, ::-1]
    shift, _, use = wall.measure(raw, np.full(2, kind))
    assert use.tolist() == [True, False]
    assert abs(shift[0]-5.) < .15


def test_masked_or_empty_samples():
    planes = [np.zeros((100, 100), np.uint8)]*3
    inv = dict(kind=np.array([wall.TOP]))
    tested, selected, *_ = wall.samples(planes, np.array([0]), np.array([[40., 40.]]),
                                          np.array([[0., 1.]]), [(35, 60, 50, 80)], inv)
    assert not len(tested) and not len(selected)


def test_sign_and_trimming_are_independent_of_distance_to_model():
    uv = np.c_[np.arange(5)*40.+10., np.full(5, 105.)]
    uv[-1, 1] = 83.
    normal = np.tile([0., -1.], (5, 1))
    z = dict(frame=np.zeros(5, int), normal=normal, base=np.c_[uv[:, 0], np.full(5, 95.)],
             uv=uv, material=np.zeros(5, int))
    rows, groups, _ = model.cells(z, 95.-uv[:, 1], np.zeros((5, 3)), ice=True)
    assert groups[0].tolist() == [0, 1, 2, 3]
    assert rows[0, 6] == rows[0, 7] == 10.
    assert rows[0, 1] == 4


def control_cells():
    design = np.array([[0, 1, -.45], [0, 1, -.44], [0, 1, .22], [0, 1, .24],
                       [1, 0, -.5], [1, 0, .4], [0, 1, 0.]])
    a = np.zeros((len(design), len(model.CELL)))
    a[:, 1] = [0, 0, 1, 1, 3, 3, 2]
    a[:, 4] = np.linspace(100., 1800., len(a))
    a[:, 8:] = design
    a[:, 7] = design@[2., -3., 4.]
    return a


def test_common_change_explains_all_materials():
    a = control_cells()
    step, _, rms, tail, _ = model.fit_wall(a)
    np.testing.assert_allclose(step, [2., -3., 4.], atol=1.e-8)
    assert rms < 1.e-8 and tail < 1.e-8
    assert model.bounded(a)[1] < 1.e-8


def test_ice_only_change_is_incompatible_with_same_projected_response():
    a = control_cells()
    one = a[-1].copy()
    one[1] = 4
    one[7] += 9.
    assert np.isclose(model.bounded(np.vstack([a, one]))[1], 4.5)


def test_unconstrained_motion_needs_both_rails_and_horizontal_support():
    a = control_cells()
    assert model.fit_wall(a[a[:, 1] != 3]) is None
    a[:, -1] = a[:, -2]
    assert model.fit_wall(a) is None


def crossing(xy, slots):
    grid = np.array([[0., 0.], [.05, 0.], [.10, 0.], [.15, 0.]])
    t = np.tile([1., 0.], (4, 1))
    return model.plane_crossings(np.asarray(xy), np.asarray(slots), grid, t, t[:, ::-1])


def test_intersection_on_common_physical_normal():
    x = crossing([[.02, .02], [.08, .04]], [0, 1])
    np.testing.assert_allclose(x, [[1., 30., 0., .5]])


@pytest.mark.parametrize("xy,slots", [
    ([[.02, .02], [.08, .04]], [0, 2]),
    ([[.02, .02], [.22, .04]], [0, 1]),
    ([[.08, .02], [.02, .04]], [0, 1]),
    ([[.02, .02], [.08, .04], [.02, .02], [.08, .04]], [0, 1, 2, 3]),
])
def test_no_extrapolation_or_folding(xy, slots):
    assert not len(crossing(xy, slots))


def test_same_station_never_pools_shots_by_frame_count():
    source = dict(programme="a", mount="m", shot="s1", scope="target", contour="c",
                  slot=11, displacement=300., exposures=8)
    peer = dict(source, programme="b", scope="all", displacement=100., exposures=300)
    rows = [source, peer, dict(peer, shot="s2", displacement=200., exposures=3),
            dict(peer, slot=10, displacement=999.), dict(peer, exposures=2, displacement=888.),
            dict(peer, programme="a", mount="other", displacement=-60.)]
    ext, = report.same_normal(rows)
    inside, = report.same_normal(rows, within=True)
    assert ext["other_mm"] == 150. and ext["other_frames"] == 303
    assert inside["other_mm"] == -60. and inside["other"] == "a"


def test_upstream_clock_and_station_identity():
    active = dict(pts=np.array([251, 507]), frame=np.array([1]), path=np.array([5]),
                  slot=np.array([8]), uv=np.array([[11., 3.]]))
    z = dict(active, required=np.ones((2, 1), bool), material=np.array([0]))
    prior = dict(active, observed=np.array([True]))
    confirm(z, prior)
    with pytest.raises(ValueError):
        confirm(z, dict(prior, slot=np.array([7])))
    with pytest.raises(ValueError):
        confirm(z, dict(prior, pts=np.array([251, 508])))
