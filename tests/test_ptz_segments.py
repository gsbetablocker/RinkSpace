"""Deterministic checks for segment evidence and paired PTZ replay."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review.ptz_ice_segments import Window, windows
from rinkspace.review.ptz_segment_links import (
    apply_links, bracket, continuation, decisions, finite_ends, order_test, segments, selections, stable,
)
from rinkspace.review.ptz_segment_report import aligned, window_result


def test_windows_exact_native_clock_and_clipped_halo():
    pts = 2**54+np.arange(15, dtype=np.int64)*211
    v = dict(start=str(pts[0]), pts=str(pts[1]), end=str(pts[2]), source_rows="12 14 16", pid="5",
             severe="3", stable="3")
    events, sampled = windows(pts, [v])
    assert events == [Window(0, 2, 1, 5, (12, 14, 16), 3)]
    assert np.flatnonzero(sampled).tolist() == list(range(9))
    for bad in (dict(v, pts=str(pts[1]+1)), dict(v, stable="2"), dict(v, source_rows="12 14 12")):
        with pytest.raises(ValueError):
            windows(pts, [bad])
    with pytest.raises(ValueError):
        windows(pts.astype(float), [v])


def test_only_original_severe_rows_and_no_duplicate_windows():
    d = dict(frame=np.array([2, 2, 2, 2, 3]), path=np.array([4]*5), row=np.array([1, 2, 4, 5, 9]),
             old_error=np.c_[np.full(5, 13.), [8., -10., -7., 9., -12.]])
    u = dict(temporal=np.ones(5, bool))
    win = Window(2, 3, 2, 4, (1, 2, 5), 3)
    rows, peak, event = selections(d, u, [win])
    assert rows.tolist() == [0, 1, 3, 4] and peak.tolist() == [True, True, True, False]
    assert not event.any()
    with pytest.raises(ValueError):
        selections(d, u, [win, win])
    u["temporal"][0] = False
    with pytest.raises(ValueError):
        selections(d, u, [win])


def band(n=27):
    x = np.arange(n)
    base = np.c_[x*10., x*.1]
    return dict(base=base, uv=base.copy(), path=np.full(n, 2), frame=np.zeros(n, int),
                safe=np.ones(n, bool), live=np.ones(n, bool), score=np.zeros((n, 6)),
                color=np.zeros((n, 2)), station=np.linspace(-.65, .65, n))


def test_run_splits_on_obstruction_width_jump_or_change_of_exposure():
    for cause in ("occlusion", "width", "time", "jump"):
        a = band()
        if cause == "occlusion":
            a["live"][12] = a["safe"][12] = False
        elif cause == "time":
            a["frame"][12:] = 1
        else:
            a["score"][12:, 2 if cause == "width" else 0] = 10.
        _, _, code, info = segments(a)
        assert len(info) == 2 and code[11] != code[13]


def test_mask_or_truncation_is_not_a_finite_end():
    a = band()
    group, run = np.arange(27), np.arange(7, 20)
    a["score"][run, 1] = 10.
    a["live"][:] = False
    a["live"][run] = True
    assert finite_ends(a, group, run)
    assert not finite_ends(a, group[4:], run)
    a["safe"][21] = False
    assert not finite_ends(a, group, run)
    a["safe"][21] = True
    a["score"][:7, 1] = 9.
    assert not finite_ends(a, group, run)


def test_remote_prediction_ignores_the_central_patch():
    x = np.arange(-180., 181., 10.)
    points = np.c_[x, x*0.]
    points[abs(x) < 25, 1] = 15.
    fit = continuation(points, np.zeros(2), np.array([.2, .98]))
    assert fit[0] < 1.e-9 and fit[1] > 10. and min(abs(x[fit[2]])) >= 36
    assert continuation(points[abs(x) < 50], np.zeros(2), np.array([0., 1.])) is None


def test_four_measured_arms_required_for_shallow_crossing():
    x = np.arange(-220., 221., 12.)
    first = np.c_[x, x*0.]
    second = np.c_[x, x*.12]
    assert np.allclose(bracket(first, second, np.zeros(2)), [0., 0.])
    assert bracket(first, second[x >= 0], np.zeros(2)) is None
    assert bracket(first, np.c_[x, x*.03], np.zeros(2)) is None


def test_signed_neighbour_order_is_checked_at_shared_pixels():
    a = band(30)
    first, second = np.arange(15), np.arange(15, 30)
    a["base"][second] = a["base"][first]+[0., 42.]
    a["uv"][:] = a["base"]
    assert order_test(a, first, second)[1:] == (0., 0)
    a["uv"][second, 1] -= 60.
    assert order_test(a, first, second)[2] > 0
    a["base"][second, 0] += 200.
    assert order_test(a, first, second) is None


def trial():
    rows = np.arange(5)
    d = dict(index=rows, frame=np.ones(5, int), uv=np.c_[rows*30., np.zeros(5)],
             family=np.array(["blue", "red", "blue", "spot", "crease"]),
             normal=np.tile([0., 1.], (5, 1)), old_error=np.full((5, 2), 18.),
             distance=np.full((5, 2), 3.), other=np.full(5, np.inf), rival=np.array([3, 4, 3, -2, 7]))
    u = dict(temporal=np.ones(5, bool), strength=np.zeros((5, 3, 6)), action=np.full(5, "keep", "U12"),
             locked=np.zeros(5, bool), proposed=d["uv"].copy(), duplicate_distance=np.full(5, np.inf),
             disputed=np.zeros(5, bool), reason=np.full(5, "", "U28"), scale=np.ones(5))
    u["strength"][:, :, 2] = 12.
    z = np.zeros((5, 13, 8))
    z[:, :, 2:5] = [300., .4, 10.]
    z[:, :, 5] = np.array([-1., .05, .8, 1.2, -1.2])[:, None]
    z[1:3, :, 6] = 1
    return d, u, rows, z


def test_direct_centre_and_two_sided_support_mandatory():
    trace = np.zeros((13, 8))
    assert stable(trace)
    for missing in ([6], [0, 1, 2, 3, 4], [7, 8, 9, 10], [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]):
        v = trace.copy()
        v[missing, 0] = -1
        assert not stable(v)


def test_hue_or_order_but_not_opposite_hue_or_near_crossing():
    d, u, rows, tr = trial()
    result = decisions(d, u, rows, tr, np.empty((0, 11)))
    assert result["line"].tolist() == [True, True, False, False, False]
    assert result["area"].tolist() == [False, False, False, True, True]
    cross = np.array([[1, 3, 1, .3, 10., 0., np.nan, np.nan, 0, 0, 0]])
    tr[1, :, 6] = 0
    assert not decisions(d, u, rows, tr, cross)["line"].any()
    tr[1, :, 6] = 1
    u["temporal"][1] = False
    assert not decisions(d, u, rows, tr, cross)["line"].any()


def test_protection_and_prior_actions_take_precedence_over_segment():
    d, u, rows, tr = trial()
    u["locked"][[0, 3]] = True
    u["action"][1] = "replace"
    changes = decisions(d, u, rows, tr, np.empty((0, 11)))
    out = apply_links(SimpleNamespace(), {}, d, u, rows, changes)
    assert out["action"].tolist() == ["keep", "replace", "keep", "keep", "soft"]
    assert out["scale"].tolist() == [1., 1., 1., 1., .05]
    assert u["scale"].min() == 1.
    assert changes["reason"][:2].tolist() == ["protected", "prior_action"]


def test_compared_arms_are_independent_copies():
    names = ("errors", "anchor_err", "track", "relative", "flow", "border", "speed", "midpoint")
    old = {k:np.arange(6).reshape(1, 6) for k in names}
    new = {k:v+10 for k, v in old.items()}
    a = aligned(old, new)
    assert a["errors"].tolist() == [[10, 3, 4, 13, 14]]
    a["anchor_err"][0, 2] = -1
    assert old["anchor_err"][0, 4] == 4 and new["anchor_err"][0, 2] == 12


def test_no_group_alarm_still_checks_one_survivor_and_other_paths():
    v = dict(pts=211, pid=1, start=211, end=432)
    m = dict(pts=np.array([211, 432]), frame=np.array([0, 1]), kind=np.ones(2), path=np.array([1, 4]))
    q = dict(anchor_err=np.zeros((2, 5)))
    def status(compare=()):
        return window_result(v, m, q, np.array([0]), compare, [4])["window_status"]
    assert status() == "quiet"
    q["anchor_err"][1, 4] = 8.
    assert status() == "residual"
    q["anchor_err"][:, 4] = [-8.5, 0.]
    assert status() == "residual"
    assert status([dict(candidate="limited", start=430, end=445, pid=3)]) == "window_alert"
