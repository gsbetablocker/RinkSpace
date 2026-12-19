"""Native support, geometry sensitivities and replay gates for the contact experiment."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_ice_contact as image
from rinkspace.session import ptz_ice_contact as sc


def stripe(shift=11.4):
    k = np.full((4, 8, 1), shift)
    y = 180.-2.*np.exp(-.5*((image.OFF-k)/1.7)**2)
    return dict(sums=np.rint(y*len(image.TAPS)).astype("uint16"), safe=np.ones((4, 8), bool),
                frame=np.arange(4), rival=np.full((4, 8), 40.))


def test_shift_is_measured_on_this_exposure():
    w = stripe()
    w["sums"][0] = stripe(10.1)["sums"][0]
    v = sc.dark_line(w, np.zeros(4), np.ones(4, bool))
    np.testing.assert_allclose(v.dy, [10.1, 11.4, 11.4, 11.4], atol=.12)
    assert v.use.all() and np.all(v.repeat == 3)


def test_requires_two_sides_and_full_clearance_after_shift():
    w = stripe()
    w["sums"][0, 4:] = stripe(-1.)["sums"][0, 4:]
    w["rival"][1, 3] = 25.
    w["safe"][2, :4] = False
    w["sums"][2, :4] = 0
    v = sc.dark_line(w, np.zeros(4), np.ones(4, bool))
    assert v.k.tolist() == [0, 1, 3]
    assert v.agree.tolist() == [False, True, True]
    assert v.clear.tolist() == [False, False, True]
    assert not v.use.any()


def test_no_vote_from_other_columns_in_same_exposure_or_unrelated_station():
    v = sc.repeated(np.array([1, 1, 1, 2, 3, 4, 6]), np.array([0., 0., 0., .1, 1., 0., 0.]),
                    np.array([1., 1., 1., 1., 1., 8., 1.]))
    assert v.tolist() == [1, 1, 1, 2, 0, 0, 1]


def test_empty_or_painted_sector_has_no_measurement():
    w = stripe()
    assert not sc.dark_line(w, np.zeros(4), np.zeros(4, bool)).use.any()
    w = {name:a[:0] for name,a in w.items()}
    assert len(sc.dark_line(w, np.zeros(0), np.zeros(0, bool)).use) == 0


def test_finite_trapezoid_endpoints_not_infinite_lines():
    uv = np.array([[1., 3.], [6., 4.]])
    np.testing.assert_allclose(image.rival_distance(uv, np.array([[0., 0.]]), np.array([[3., 0.]])), [3., 5.])
    assert np.isinf(image.rival_distance(uv, np.empty((0, 2)), np.empty((0, 2)))).all()


def test_contact_rejects_flat_ice_and_reversed_light_transition():
    yellow = np.zeros((4, 3, 49))
    yellow[:, 0] = 168.
    yellow[:, 1:] = 128.
    yellow[:, 1, 13:24] = 116.
    yellow[3, 1] = 128.
    d = np.zeros((4, 2, 15))
    d[:, 1, [3, 8, 11, 12, 13, 14]] = [11., 151., 1., 2., 12., 4.]
    d[1, 1, 12] = -1.
    d[2, 1, 8] = 169.
    r = sc.contact(dict(rails=d, toe_raw=9.*yellow))
    assert r.use.tolist() == [True, False, False, False]
    assert r.colour[0] == pytest.approx(-.5, abs=.01)
    assert r.shift[0] == pytest.approx(-.75, abs=.01)


def test_odd_cancels_common_vertical_shift_and_breathing():
    p = np.array([[0, 1]])
    values = np.array([0., 0., 5., 5., 0., 0., -3., -3.])
    assert sc.bilateral(values, p)[0] == -4.
    k = np.column_stack([values, np.ones(8), np.tile([0., 0., 1., 1.], 2)])
    np.testing.assert_allclose(sc.bilateral(sparse.csr_matrix(k), p).toarray(), [[-4., 0., 0.]])


def test_lateral_estimate_has_no_unobservable_component():
    x = sc.minimum_shift(np.array([[3., 4.]]), np.array([10.]))
    np.testing.assert_allclose(x, [[1.2, 1.6]])
    with pytest.raises(ValueError):
        sc.minimum_shift(np.zeros((1, 2)), np.zeros(1))


def test_joint_print_preserves_a_conflicting_camera():
    rows = []
    for i, target in enumerate([0., 7.]):
        row = dict(mount=str(i))
        for col in ("span", "mid", "odd"):
            row.update({col+"_"+k:v for k,v in zip(("err", "x", "y", "z", "r"),
                                                    (target, 1., 0., 0., 0.))})
        rows.append(row)
    free, guarded = sc.joint_print(rows, .25)
    assert free[0] == pytest.approx(3.5)
    assert guarded[0] == pytest.approx(.25)


def test_camera_choice_cannot_trade_material_or_missing_support_for_odd_gain():
    before = dict(trial="prior", paired_odd_abs=4., span_abs=3.)
    joint = dict(trial="joint", paired_odd_abs=1., span_abs=1., lost=0, flow_growth=0.,
                 material_growth=.26, direct_growth=0.)
    half = dict(joint, trial="joint_2", material_growth=.04, lost=1)
    small = dict(half, trial="joint_4", lost=0, paired_odd_abs=3.5)
    args = dict(parity_mount="end"), dict(flow_px=.1, material_px=.25)
    assert sc.selection(NS(mount="end"), [before, joint, half, small], *args) == "joint_4"
    assert sc.selection(NS(mount="secondary"), [before, joint, half, small], *args) == "prior"


def test_one_view_cannot_suppress_every_other_views_odd_component():
    def observation(mount, target, axis):
        result = dict(mount=mount)
        for key in ("mid", "span", "odd"):
            result.update({key+"_"+k:v for k,v in zip(
                ("err", "x", "y", "z", "r"), (target, *axis))})
        return result
    depth = observation("D", 1., [0., 1., 0., 0.])
    a = observation("A", 1., [1., 0., 0., 0.])
    b = observation("B", 2., [0., 0., 1., 0.])
    x = sc.balanced_print([a, b, depth], "D", .25)
    np.testing.assert_allclose(x[:3], [1., 1., 2.], atol=1.e-7)
    conflict = observation("C", -1., [1., 0., 0., 0.])
    blocked = sc.balanced_print([a, b, depth, conflict], "D", .25)
    assert abs(blocked[0]) < 1.e-8


def test_rival_does_not_relabel_or_add_near_observations(monkeypatch):
    def paths(*args):
        yield 0, np.array([[0., 20.], [0., 70.], [0., 22.]]), np.tile([50., 0.], (3, 1)), np.arange(3)
    monkeypatch.setattr(sc.ring.image, "projected_paths", paths)
    a = NS(far=NS(use=np.array([True]), k=np.array([0])), ok=np.array([True]), near=np.array([False]))
    g = NS(paths={k:dict(label=k) for k in ("target", "other", "crossing")})
    z = dict(line=np.array([0]), pid=np.array([0]), frame=np.array([0]), x=np.array([18.]),
             line_y=np.array([20.]), line_dy=np.array([0.]), line_rival=np.array([2.]))
    row, = sc.competitors(NS(name="view"), g, NS(pts=np.array([77])), z, dict(column=np.array([0])),
                          a, dict(near="target"), dict(lines=["target"]))
    assert row["rival"] == "crossing" and row["pts"] == 77 and not row["usable"]
    assert not a.near.any()
