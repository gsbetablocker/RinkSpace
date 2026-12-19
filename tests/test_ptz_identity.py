"""Synthetic identity, collision and common-population checks for PTZ."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review.ptz_identity_page import halfheight, observations, peak_status, unresolved
from rinkspace.review.ptz_identity_policy import decide, ink_measure, ink_test, line_test, neighbours, occupied
from rinkspace.session.ptz_identity import overlay


def strip():
    raw = np.full((1, 3, 5, 49), 180, np.uint8)
    raw[:, :, :3, 20:29] = 125
    raw[:, :, 4, 20:29] = 185
    return raw


def test_line_uses_each_exposure_and_both_flanks():
    raw = strip()
    visible = np.ones((1, 3), bool)
    good, stats, color = line_test(raw, visible)
    assert good[0] and abs(stats[0, 1, 0]) < .15 and color[0, 1] > 2
    assert not line_test(raw, np.array([[0, 1, 1]], bool))[0][0]
    raw[0, 0, :3, 29:] = 125
    assert not line_test(raw, visible)[0][0]


def test_support_does_not_cross_a_cut_or_switch_rivals():
    z = dict(frame=np.ones(4, int), path=np.ones(4, int), rival=np.ones(4, int)*3,
             uv=np.c_[[0, 20, 40, 260], np.zeros(4)])
    def result():
        return neighbours(z, np.ones(4, bool), np.zeros(4))
    assert result().tolist() == [True, True, True, False]
    for k in ("path", "rival", "frame"):
        z[k][1] += 1
        assert not result().any()
        z[k][1] -= 1
    assert not neighbours(z, np.ones(4, bool), np.array([0., 3., 0., 0.])).any()


def test_destination_collision_includes_reviewed_uv_and_proposals():
    d = dict(frame=np.array([3, 3, 3, 4]), index=np.arange(4))
    uv = np.array([[60., 12.], [105., 10.], [107., 10.], [60., 12.]])
    e = dict(path=np.array([1, 1, 1, 1, 4]), frame=np.array([3, 3, 3, 4, 3]),
             uv=np.vstack([uv, [61., 12.]]))
    shot = SimpleNamespace(pixel=e["uv"]+40.)
    near = occupied(d, e, shot, uv, np.full(4, 4), np.ones(4, bool))
    assert near[:3].tolist() == [1., 2., 2.] and near[3] > 6.
    # Do not count the old reading of the glyph itself.
    assert (occupied(d, e, shot, uv[:], np.full(4, 1), np.array([1, 0, 0, 0], bool))[0] > 6.)


def test_ink_halfheight_is_measured_and_mask_does_not_impute():
    x = np.arange(101)
    y = np.clip(np.minimum((x-33)*8, (76-x)*8), 0, 84)+111
    delta = ink_measure(y)
    assert delta == pytest.approx(-31.75)
    d = dict(source=np.array(["letter"]), seen=np.ones((1, 3), bool),
             stroke=np.tile(y, (1, 3, 3, 1)))
    wrong, clear, measured = ink_test(d, np.array([-34.]))
    assert wrong[0] and clear[0] and measured[0, 1] == delta
    d["seen"][0, 0] = False
    wrong, clear, _ = ink_test(d, np.array([-34.]))
    assert wrong[0] and not clear[0]
    d["stroke"][:] = 255-d["stroke"]
    assert not ink_test(d, np.array([-34.]))[0][0]


def problem():
    idx = np.arange(3)
    pts = np.array([2**54+7], dtype=np.int64)
    frame = np.zeros(3, int)
    row = np.array([1, 4, 9])
    path = np.full(3, 1)
    orig = np.c_[np.arange(3)*25., np.full(3, 100.)]
    e = dict(path=path, frame=frame, row=row, pts=pts, uv=orig.copy(), kind=np.ones(3, int),
             normal=np.tile([0., 1.], (3, 1)), anchor_uv=np.repeat(orig[:, :, None], 3, axis=2))
    shot = SimpleNamespace(idx=row, frame=frame, c=SimpleNamespace(pts=pts), pixel=orig.copy(),
                           pid=path, a=dict(uv=orig, s=np.ones(3)*.4), weight=np.ones(3), n=3)
    d = dict(index=idx, frame=frame, source=np.full(3, "ice", "U10"), path=path,
             family=np.full(3, "spot", "U10"), rival=np.full(3, -3), row=row, original=orig.copy(),
             uv=orig, normal=e["normal"], radius=np.full(3, np.inf), gate=np.zeros(3, bool),
             fixed=np.zeros(3, bool), raw=np.repeat(strip(), 3, axis=0), pts=pts[frame],
             seen=np.ones((3, 3), bool), old_error=np.full((3, 2), 14.),
             distance=np.full((3, 2), np.nan), align=np.ones(3), other=np.full(3, np.inf),
             material=np.array(["direct", "reviewed", "direct"]))
    return shot, e, d


def test_spot_is_not_a_fitted_point_and_protection_is_preserved():
    shot, e, d = problem()
    d["fixed"][2] = True
    ch = decide(shot, e, d)
    assert ch["action"].tolist() == ["soft", "keep", "keep"]
    assert np.array_equal(ch["uv"], d["original"]) and np.array_equal(ch["target"], d["path"])
    overlay(shot, e, ch)
    assert shot.weight.tolist() == [.05, 1., 1.] and len(shot.pixel) == 3


def test_backface_keeps_identity_and_has_separate_sensitivity_test():
    shot, e, d = problem()
    d["source"][:] = "back"
    ch = decide(shot, e, d)
    assert (ch["reason"] == "backface").all()
    assert ch["scale"].tolist() == [.05, 1., .05]
    overlay(shot, e, ch, True)
    assert np.all(shot.weight == .05) and np.array_equal(shot.pid, d["path"])
    assert np.array_equal(shot.pixel, d["original"])


@pytest.mark.parametrize("key", ["row", "pts", "path", "weight", "scale"])
def test_overlay_rejects_stale_or_zero_weight_inputs(key):
    shot, e, d = problem()
    ch = decide(shot, e, d)
    ch[key] = ch[key].copy()
    ch[key][0] = 0
    with pytest.raises(ValueError):
        overlay(shot, e, ch)


def test_large_error_alone_cannot_change_a_point():
    shot, e, d = problem()
    d["old_error"][:] = 128.
    d["family"][:] = "unknown"
    assert (decide(shot, e, d)["action"] == "keep").all()


def test_matched_replay_does_not_mutate_old_labels_or_drop_hotspots():
    shot, e, d = problem()
    u = decide(shot, e, d)
    u["action"][0] = "replace"
    u["target"] = np.array([2, 1, 1])
    r = dict(replace=np.array([0]), normal=np.array([[1., 0.]]), errors=np.full((3, 6), 10.),
             anchor_err=np.full((3, 6), 10.), new_errors=np.ones((1, 6)), new_anchor_err=np.ones((1, 6)))
    m, q = observations(e, u, r)
    assert m["path"][0] == 2 and e["path"][0] == 1
    assert (q["anchor_err"][0] == 1).all() and (r["anchor_err"][0] == 10).all()
    prev = [dict(pts=str(e["pts"][0]), pid="1", rule="absolute")]
    rec = list(peak_status(prev, e, u, r, q, [], []))[0]
    assert rec["severe"] == 3 and rec["replaced"] == 1 and rec["matched_limited_alerts"] == 0


def test_scanline_requires_both_backgrounds_and_single_crossing():
    y = np.full((16, 150), 186, np.uint8)
    y[:, 65:] = 88
    x, state, profile = halfheight(y, 70., 6.)
    assert state == "measured" and x == 64.5 and len(profile) == 89
    assert halfheight(y, 40., 6.)[1] == "crop"
    y[:, 77:83] = 186
    assert halfheight(y, 70., 6.)[1] == "multiple"


def test_followup_preserves_native_clock_and_separates_acquisition_from_identity():
    shot, e, d = problem()
    d["family"][:] = "unknown"
    u = decide(shot, e, d)
    d["seen"][:] = False
    peaks = [dict(pts=str(e["pts"][0]), pid="1", severe=3, undecided=3)]
    r = dict(anchor_err=np.full((3, 6), 11.))
    def one():
        return next(unresolved(peaks, d, u, r))
    assert one()["next_check"] == "few_candidates" and one()["source_rows"] == "1 4 9"
    d["family"][:] = "red"
    assert one()["next_check"] == "incomplete_view"
    d["seen"][:] = True
    assert one()["next_check"] == "unstable_profile"
    u["temporal"][:] = True
    assert one()["next_check"] == "ambiguous_or_sparse"
    u["spatial"][:] = True
    assert one()["next_check"] == "weak_chroma"
    peaks[0]["undecided"] = 2
    assert list(unresolved(peaks, d, u, r)) == []
