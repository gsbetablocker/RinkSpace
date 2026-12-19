"""Native direction units, joint camera coupling and independent circular diagnostics."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_circle_views as views
from rinkspace.session import ptz_faceoff as fit, ptz_experiment as experiment, ptz_parallax as pa


@pytest.mark.parametrize("i", range(4))
def test_native_faceoff_directions_leave_other_marks_fixed(i):
    raw = dict(
        shared_layout=[0] * 155,
        shared_geometry_options=1023,
        paths=[dict(label="stripe", measurement="centreline", generated_code=406 + i)],
    )
    values = np.ones(161)
    values[26] = 0.075
    D = pa.faceoff_directions(raw, values, "stripe", 60.0)
    assert np.count_nonzero(D) == 3
    np.testing.assert_allclose(D[[127 + i, 131 + i, 136 + i]] * 60.0 * values[26], np.eye(3) * 0.01)
    raw["paths"][0]["generated_code"] = 405
    with pytest.raises(ValueError, match="faceoff"):
        pa.faceoff_directions(raw, values, "stripe", 60.0)


def test_legacy_camera_does_not_inherit_new_stripe(monkeypatch):
    monkeypatch.setattr(pa, "revised_field", lambda f, core, raw, v: v)
    s = pa.RingDirections(np.zeros(15), np.eye(15), np.empty(0), {}, "stripe")
    b = NS(f=None, core=None)
    np.testing.assert_array_equal(s.shifted(b, np.ones(12)), np.r_[np.ones(12), 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(s.shifted(b, np.ones(15)), np.ones(15))
    with pytest.raises(ValueError):
        s.shifted(b, np.ones(11))


def test_joint_field_and_installation_with_no_observation_on_other_camera():
    nc = len(pa.CAMERA)
    n = 3 + nc + 3

    def block(active):
        R = np.zeros((int(active), n))
        R[:, [0, 3, -3]] = 1.0
        g = np.zeros(n)
        g[0] = 0.25
        H = sparse.diags(np.r_[np.ones(n - 3), np.full(3, float(active))], format="csr")
        return NS(
            nv=3,
            nc=3,
            H=H,
            g=g,
            R=sparse.csr_matrix(R),
            e=np.full(int(active), -1.0),
            P=sparse.eye(3),
            A=sparse.csr_matrix((0, n - 3)),
            local=np.empty(0),
            frame=np.zeros(int(active), int),
            used=np.ones(int(active), bool),
            side=False,
        )

    blocks = {i: block(i in (0, 2)) for i in range(4)}
    groups = {0: "a", 1: "a", 2: "b", 3: "c"}
    config = dict(fit.options(), mount=1.0, field=1.0, control=1.0, cap=1.0)
    d, log = fit.joint(blocks, groups, config)
    assert d[0][0] > 0 and d[0][3] > 0 and d[0][-3] > 0
    for i in range(4):
        np.testing.assert_array_equal(d[i][-3:], log[-1]["field_cm"])
        assert d[i][3 + pa.CAMERA.index("readout")] == 0
    np.testing.assert_array_equal(d[0][3:-3], d[1][3:-3])
    assert not d[3][:-3].any()


def test_refuse_incomplete_successor_arguments():
    with pytest.raises(ValueError, match="supply both"):
        experiment.run(NS(workers=1, faceoff="stripe"))
    with pytest.raises(ValueError, match="circle views require"):
        experiment.run(NS(workers=1, stage="circles", circle_view=["stripe"]))
    with pytest.raises(ValueError, match="circle views require"):
        experiment.run(NS(workers=1, stage="all", circle_control=["ice.control"]))


def test_two_normal_windows_share_one_frame_budget():
    def mass(n):
        q = NS(frame=np.zeros(n, int), used=np.ones(n, bool), e=np.zeros(n), R=sparse.csr_matrix((n, 1)))
        return fit.weighted_readings(q, np.array([0.0]), fit.options()).sum()

    assert mass(8) == pytest.approx(mass(80))
    assert 0 < mass(2) < mass(8)


def test_gradient_peak_both_polarities_and_offset_grids():
    raw = np.zeros((2, 2, 5, views.pq.W), np.uint8)
    for j, (offset, scale) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        y = offset + scale * views.pq.GRID
        raw[:, j, :3] = 160 + 30 * np.array([1.0, -1.0])[:, None, None] * np.tanh((y - 3.0) / 2.0)
    np.testing.assert_allclose(views.gradient_peak(raw, np.array([1.0, -1.0])), [3.0, 3.0], atol=0.15)


def measured():
    rows = []
    for mount, offset in [("main", 1.0), ("end", 3.0)]:
        for t in (1, 2):
            for label in (1, 2):
                for sector, sign in ((0, 1), (views.ANGLES // 2, -1)):
                    rows.append(("p", "k", mount, t, label, sector, offset - label + 7.0 * sign, 2.0, 1.0, 1.0))
    return np.rec.fromrecords(rows, names="pg,shot,mount,pts,label,sector,cm,px,z,gain")


def test_opposite_flanks_cancel_translation_and_require_repeated_native_frames():
    a = measured()
    labels = ["line", "outer", "middle"]
    d = views.opposite_sectors(a, labels)
    assert len(d) == 2 and all(v["difference_cm"] == 4.0 for v in d)
    assert views.opposite_sectors(a[a.pts == 1], labels) == []
    s = views.distances(a, labels)
    assert all(r["change_cm"] == 1.0 for r in s if r["metric"] == "width")
    assert all(r["diff"] == 2.0 for r in views.correspond(a, labels, "test"))


def test_do_not_pair_sectors_across_programmes_or_different_frames():
    a = measured()
    a.pg[a.mount == "main"] = "q"
    assert views.correspond(a, ["a", "b", "c"], "test") == []
    a.pts[a.sector == 0] += 100
    assert not views.opposite_sectors(a, ["a", "b", "c"])


def test_robust_differential_does_not_modify_observations():
    x = np.linspace(-1.0, 1.0, 70)
    A = np.c_[np.ones(len(x)), x]
    y = 2.0 - 3.0 * x
    y[4] += 80.0
    before = y.copy()
    coef, e = views.robust_fit(A, y)
    np.testing.assert_array_equal(y, before)
    np.testing.assert_allclose(coef, [2.0, -3.0], atol=0.1)
    assert np.median(abs(e)) < 0.1 and e[4] > 70


def test_neighbour_uses_exact_programme_and_direction_and_records_missing_support():
    labels = ["stripe:centreline", "target:outer", "target:middle"]
    other = views.control_labels(labels, ["ice.neighbour"])["neighbour"]
    assert other == [labels[0], "ice.neighbour:outer", "ice.neighbour:middle"]

    def sample(names, pg, deg, delta, method="half"):
        return dict(label=names[1], method=method, programme=pg, degrees=deg, difference_cm=delta)

    target = [sample(labels, "p", 3, 5), sample(labels, "q", 9, 10)]
    control = [sample(other, "p", "3.0", -1), sample(other, "q", 3, 6), sample(other, "q", 9, 4, "peak")]
    outer, middle = views.diameter_controls(target, labels, other, control)
    assert outer["sectors"] == 2 and outer["matched"] == 1 and outer["median_cm"] == 2.5
    assert outer["target_cm"] == 5 and outer["control_cm"] == -1
    assert middle["sectors"] == 0 and middle["target_cm"] is None and middle["median_cm"] is None


@pytest.mark.parametrize("names", [["target"], ["a.ctrl", "b.CTRL"], ["../elsewhere"], ["x:outer"]])
def test_reject_invalid_neighbour_labels(names):
    with pytest.raises(ValueError, match="distinct house"):
        views.control_labels(["a:centreline", "target:outer", "target:middle"], names)
