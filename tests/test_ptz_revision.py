"""Observation revisions must come from pixels and preserve clock, source and row identity."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_reread as reread
from rinkspace.review.ptz_bands import SPAN, STEPS, physical_gap
from rinkspace.review.ptz_inputs import digest
from rinkspace.review.ptz_revision_page import direction_support, large_losses, stats
from rinkspace.review.ptz_revision_report import check_packet, side_edges, side_pair


def strips(n=4, line=True, outer=True):
    center = 0 if line else (-9 if outer else 9)
    y = np.where(abs(STEPS-center) < 9, 125, 195).astype(np.uint8)
    return dict(raw=np.tile(y, (n, 3, 5, 1)), hidden=np.zeros((n, 3, len(STEPS)), bool),
                row=np.arange(n), conflict=np.full(n, line), outer=np.full(n, int(outer), np.int8),
                old_width=np.full(n, 17.), gate=np.zeros(n, bool), limited=np.zeros(n, bool),
                gap_cm=np.full(n, 35.), radius_fraction=np.full(n, .5), per_pixel=np.full(n, 1/17),
                frame=np.full(n, 1), path=np.zeros(n, int), target=np.ones(n, int),
                anchor=np.full(n, 0. if line else 7.), uv=np.c_[np.arange(n)*42., np.full(n, 420.)])


def reasons(a):
    return [reread.REASONS[i] for i in reread.screen(a)["reason"]]


def test_gap_is_for_finite_segment_and_protects_real_crossings():
    circle = [0., 0., 0., 2.]
    assert physical_gap([3., 0., 0., 4., 0., 0.], circle, 100.) == pytest.approx(100.)
    assert physical_gap([-3., 0., 0., 3., 0., 0.], circle, 100.) == pytest.approx(-200.)
    a = strips()
    a["gap_cm"][:] = [-35., 0., 9., np.nan]
    assert reasons(a) == ["crossing"]*4


@pytest.mark.parametrize("outer", (True, False))
def test_read_rim_with_opposite_polarity(outer):
    a = strips(1, False, outer)
    assert reasons(a) == ["accepted"]
    b = reread.screen(a)
    assert b["shift"][0] == pytest.approx(7., abs=1.)
    assert np.diff(b["edges"][0, 1]).item() == pytest.approx(17., abs=.5)
    a["raw"][:] = np.where(STEPS > 0, 195, 125)
    assert reasons(a) == ["not_two_flanks"]


def test_annulus_geometry_only_vetoes_never_moves_peak():
    a = strips()
    first = reread.screen(a)
    assert reasons(a) == ["accepted"]*4
    a["radius_fraction"] += .12
    np.testing.assert_equal(first["shift"], reread.screen(a)["shift"])
    a["radius_fraction"] += .5
    assert reasons(a) == ["not_annulus"]*4
    assert reasons(strips(3)) == ["short_arc"]*3
    a = strips()
    a["frame"][0] += 1
    assert reasons(a) == ["short_arc"]*4
    a = strips()
    a["uv"][:, 0] *= .5
    assert reasons(a) == ["short_arc"]*4


def test_refuse_masks_motion_and_protected_rows():
    a = strips()
    a["limited"][0], a["gate"][1] = True, True
    a["hidden"][2, 0, SPAN] = True
    a["raw"][3, 2] = 190
    assert reasons(a) == ["protected", "protected", "obscured", "unstable"]


def test_never_combine_edges_of_two_painted_bands():
    a = strips()
    a["raw"][:] = np.where((abs(STEPS) >= 4) & (abs(STEPS) <= 13), 120, 190)
    a["old_width"][:] = 27.
    assert reasons(a) == ["not_two_flanks"]*4


def test_side_pair_does_not_follow_stronger_stripe_on_same_side():
    a = strips()
    a["raw"][:, :, [0, 4]] = np.where((STEPS <= -15), 64, a["raw"][:, :, [0, 4]])
    assert reasons(a) == ["accepted"]*4
    assert np.all(side_edges(a["raw"], a["outer"], a["anchor"]) < 0)
    np.testing.assert_allclose(side_pair(a["raw"]), 8.5, atol=.6)
    a["raw"][:, :, [0, 4]] = 145
    assert np.isnan(side_pair(a["raw"])).all()
    assert reasons(a) == ["accepted"]*4


def test_revision_keeps_source_indices_clock_disallowed_rows_and_hash(monkeypatch, tmp_path):
    base = tmp_path/"original.npz"
    f = SimpleNamespace(keys=["lane", "outer"], paths={"outer":{"label":"ice.R0:outer"}})
    monkeypatch.setattr(reread, "field", lambda _:f)
    np.savez(base, uv=np.zeros((3, 2)), station=np.array([.2, .3, np.nan]), material=["a"]*3, family=["b"]*3,
             path=["lane"]*3, pts=np.array([2**54+1, 2**54+1, 2**54+3], np.int64), source_row=[4, 3, 8])
    w = dict(packet=str(base), packet_sha256=digest(base))
    data = dict(row=np.array([1, 0]), conflict=np.array([True, True]), accepted=np.array([True, False]),
                station=np.array([.8, .7]), uv=np.array([[3., 8.], [5., 5.]]), target=np.ones(2, int))
    np.savez(tmp_path/"changes.npz", **data)
    reread.write_packet(w, tmp_path, data)
    meta = dict(rim=0, rebound=1)
    check_packet(w, tmp_path, meta, f)
    assert digest(base) == w["packet_sha256"]
    with np.load(tmp_path/"packet.npz") as z:
        assert z["path"].tolist() == ["lane", "outer", "lane"]
        assert z["pts"][0] == 2**54+1
        assert z["family"].tolist() == ["b", "R0", "b"]
        changed = dict(z)
    changed["source_row"][0] = 99
    np.savez(tmp_path/"packet.npz", **changed)
    with pytest.raises(ValueError, match="source_row"):
        check_packet(w, tmp_path, meta, f)
    data["accepted"][:] = False
    reread.write_packet(w, tmp_path, data)
    assert digest(tmp_path/"packet.npz") == w["packet_sha256"]


def test_sharp_loss_is_local_and_fixed_to_the_same_station():
    a = dict(pts=np.array([512]), frame=np.zeros(6, int), path=np.repeat([0, 1], 3), kind=np.ones(6, int),
             row=np.arange(6), uv=np.c_[np.arange(6)*16, np.zeros(6)],
             anchor_err=np.array([[1., 14., 15.]]*3+[[16., 2., 1.]]*3))
    labels = [("x", "near"), ("y", "far")]
    loss, = large_losses(a, labels, 0, 2)
    assert loss["label"] == "near" and loss["median_delta"] == 14.
    assert not list(large_losses(a, labels, 1, 2))
    a["kind"][0] = 4
    assert not list(large_losses(a, labels, 0, 2))
    r = stats([[2., 14., 15.], [1., np.nan, .8]])
    assert r["missing"] == 1 and r["revised_worse_4"] == 1


def test_direction_support_does_not_count_dense_or_revised_points_as_new_paths():
    x, y = [1., 0.], [0., -1.]
    e = dict(pts=np.array([1, 2, 3], np.int64), frame=np.array([0, 0, 0, 0, 1, 1]),
             normal=np.array([x, x, y, x, x, x]), path=np.array([1, 1, 0, 0, 0, 1]),
             kind=np.array([1, 1, 1, 4, 1, 1]))
    counts = direction_support(e, ["A", "B"])
    np.testing.assert_equal(counts["x_paths"], [1, 2, 0])
    np.testing.assert_equal(counts["x_support"], [2, 2, 0])
    np.testing.assert_equal(counts["y_paths"], [1, 0, 0])
