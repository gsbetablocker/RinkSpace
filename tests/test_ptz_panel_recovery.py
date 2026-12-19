"""Same-PTS identity, native recovery and precision accounting on repeated print observations."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_panel_recovery as image
from rinkspace.session import ptz_panel_recovery as fit


def test_closed_outline_picks_requested_intersection_and_never_extrapolates():
    # Horizontal sides at the ends of the vertical interval must not divide by zero.
    def at(key, t):
        vertices = np.array([[2., 0., 1.], [9., 0., 1.], [9., 8., 1.], [2., 8., 1.], [2., 0., 1.]])
        return np.stack([np.interp(t, np.linspace(0., 1., 5), r) for r in vertices.T], axis=1), None
    g = SimpleNamespace(core=None, keys=["box"], paths={"box":{"knots":np.linspace(0., 1., 5)}}, at=at)
    c = SimpleNamespace(project=lambda _, j, xyz:dict(status=np.zeros(len(j)), uv=xyz[:, :2]))
    params = (g, c, 0, np.array([0, 1, 0]), np.array([4., 6., 9.]))
    a, b = [image.intersect(*params, branch) for branch in ("left", "right")]
    np.testing.assert_allclose(a[:2, 0], 2.)
    np.testing.assert_allclose(b[:2, 0], 9.)
    np.testing.assert_allclose(b[:2, 1], [.375, .4375])
    assert np.isnan(a[2]).all() and np.isnan(b[2]).all()


def profiles():
    raw = np.full((5, 3, 81), 128, np.uint8)
    # White surround, blue background, white QR code. The module to its right has no blue transition.
    raw[:, 0] = 165
    raw[:, 0, 40:53] = 55
    raw[:, 1, 40:53] = 150
    raw[:, 0, 60:65] = 35
    raw[1] = raw[1, :, ::-1]
    raw[2, 1:] = 128
    safe = np.ones((5, 81), bool)
    safe[3, 53] = False
    sides = np.array(["qr_left", "qr_right", "qr_left", "qr_left", "neighbour"])
    return raw, safe, sides


def test_competing_qr_modules_have_no_chroma_edge():
    b, h, strong, fall, _, outer = image.read_edges(*profiles())
    np.testing.assert_allclose(h[:2], [12.5, -12.5], atol=.1)
    np.testing.assert_allclose(b[:2], h[:2], atol=.1)
    assert strong.tolist() == [True, True, False, False, False]
    assert outer[0] and outer[4] and not outer[1] and not outer[2]
    assert fall[0] == pytest.approx(-.5, abs=.1)


def test_repeat_support_requires_distance_both_in_y_and_time():
    j = np.array([0, 0, 1, 4, 4, 5, 6])
    y = np.array([0., 20., 8., 0., 3., 1., 2.])
    x = np.zeros(len(y))
    ok = np.ones(len(y), bool)
    assert image.repeats(j, y, x, ok).tolist() == [True, True, False, False, False, False, False]
    x[2] = 3.
    assert not image.repeats(j, y, x, ok).any()


def test_no_action_without_source_identity_or_on_protected_points():
    raw, valid, _ = profiles()
    data = [dict(frame=k//2, y=k%2*25., x=10., projected=22.5, outer=9.7, alt_control=9.8,
                 alt_slope=0., feature="qr_left", batch="archive", prior="outer_left",
                 protected=k == 1, direct=22.5, chroma=22.6) for k in range(4)]
    image.assess(data, np.repeat(raw[:1], 4, 0), np.repeat(valid[:1], 4, 0))
    assert all(r["confirmed"] for r in data)
    assert [r["rebind"] for r in data] == [1, 0, 1, 1]
    assert [r["reread"] for r in data] == [1, 0, 1, 1]


def fixture():
    g = SimpleNamespace(keys=["box", "outer"])
    a = dict(frame=np.array([0, 0, 0, 1]), path=np.array([0, 1, 0, 0]),
             uv=np.array([[8., 4.], [8.2, 4.5], [20., 4.], [8., 4.]]),
             weight=np.array([1., 2., 1., 1.]), row=np.arange(4), keep=np.ones(4, bool),
             fixed=np.zeros(4, bool))
    packets = {"archive": (g, a, np.full(4, .4), np.arange(4)+9, np.zeros(4, bool))}
    rec = [dict(name="test", batch="archive", index=9+i, row=i, path=0, alt_path=1, frame=a["frame"][i],
                x=8., y=4., weight=1., alt_st=.7, at_y=.6, rebind=1, reread=1, luma_x=20.,
                confirmed=1, protected=0) for i in (0, 3)]
    return a, packets, rec


def test_replay_keeps_uv_and_limits_duplicates_across_versions_on_one_exposure():
    a, packets, records = fixture()
    changes = fit.allocate(packets, records, 2.35, 1.5)
    first, last = records
    assert (first["matches"], first["nearby"], first["add"]) == (1, 1, 0)
    assert (last["matches"], last["nearby"], last["add"]) == (0, 0, 1)
    assert len(changes) == 2
    _, _, old, _, modified, st, changed, added = next(fit.changed_packets(
        packets, records, changes, "balanced"))
    assert added == [last]
    assert changed.tolist() == [0, 1, 3]
    np.testing.assert_array_equal(modified["uv"][:4], a["uv"])
    np.testing.assert_array_equal(modified["frame"], [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(st, [.7, .4, .4, .7, .6])
    np.testing.assert_array_equal(old["path"], [0, 1, 0, 0])
    np.testing.assert_array_equal(modified["path"], [1, 1, 0, 1, 0])
    w = modified["weight"]**2
    assert w[0]+w[1] == pytest.approx(4.)
    assert w[3]+w[4] == pytest.approx(1.)


def test_unmodelled_old_module_keeps_positive_weight():
    _, packets, records = fixture()
    r = records[-1]
    r["rebind"] = 0
    fit.allocate(packets, [r], 2.35, 1.5)
    assert 0. < r["retained"] < .1
    assert r["retained"]+r["new_share"] == pytest.approx(1.)


def test_stale_or_protected_binding_fails_closed():
    a, packets, records = fixture()
    a["uv"][0, 0] += .1
    with pytest.raises(ValueError, match="stale"):
        fit.allocate(packets, records, 2.35, 1.5)
    _, packets, records = fixture()
    records[0]["protected"] = 1
    with pytest.raises(ValueError, match="protected"):
        fit.allocate(packets, records, 2.35, 1.5)


def test_short_white_margin_does_not_inherit_an_internal_module():
    raw = np.full((4, 3, 81), 128, np.uint8)
    raw[:, 0] = 72
    raw[:, 0, 51:55] = 180
    raw[:, 1, :51] = 145
    raw[2, 1, :51] = 120
    safe = np.ones((4, 81), bool)
    safe[3, 51] = False
    h, ok = image.short_flank(raw, safe, np.array(["qr_left"]*4), np.full(4, 10.5),
                               np.array([10.5, 13., 10.5, 10.5]))
    assert ok.tolist() == [True, False, False, False]
    assert h[0] == pytest.approx(10.5, abs=.2)


def test_duplicate_cap_uses_same_frame_and_same_physical_path_across_packets():
    _, packets, records = fixture()
    g, a, s, take, protected = packets["archive"]
    a["uv"][1, 0] = 30.
    new = {k:v[[1]].copy() for k,v in a.items()}
    new["uv"][0, 0] = 8.3
    packets["current"] = g, new, s[:1], take[:1], protected[:1]
    changes = fit.allocate(packets, records, 2.35, 1.5)
    assert {c["batch"] for c in changes} == {"current", "archive"}
    assert sum(c["effective"]**2 for c in changes) == pytest.approx(4.)
    assert records[1]["matches"] == 0
