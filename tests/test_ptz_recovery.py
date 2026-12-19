import numpy as np
import pytest
from rinkspace.session import ptz_recovery as recovery


def test_precise_native_intervals_break_on_support_gap():
    pts = 101 + np.arange(8) * 256
    detected = recovery.breakdown(
        np.array([4.0, 5.0, 4.0, 10.0, np.nan, 3.0, 6.0]), np.array([8, 9, 10, 7, 10, 11, 12]), pts
    )
    assert [x["intervals"] for x in detected] == [3, 1]
    assert detected[0]["first_pts"] == pts[0] and detected[0]["last_pts"] == pts[3]
    assert detected[0]["peak_pts"] == pts[1]
    assert detected[1]["last_pts"] == pts[-1]


@pytest.mark.parametrize(
    "new,lost,shift,expected",
    [
        ([0.6, 1.0, 1.0, 0.65], False, 0.3, "accept"),
        ([0.6, 1.0, 3.01, 0.65], False, 0.3, "local_tail"),
        ([1.6, 1.0, 1.0, 0.65], False, 0.3, "local_tail"),
        ([0.6, 1.0, 1.0, 0.65], True, 0.3, "insufficient_pairs"),
        ([0.6, 1.0, np.nan, 0.65], False, 0.3, "insufficient_pairs"),
        ([0.6, 1.0, 1.0, 0.65], False, 2.1, "anchor_displaced"),
    ],
)
def test_navigation_refuses_unpaid_tail(new, lost, shift, expected):
    assert (
        recovery.recovery_decision(np.array([0.5, 36.0, 8.0, 0.65]), np.array(new), np.ones(4, bool), lost, shift)
        == expected
    )


def test_gap_uses_live_ticks_only():
    pts = 31 + np.arange(11) * 128
    result = recovery.anchored_gaps(pts, [1, 6], (pts >= pts[2]) & (pts < pts[-1]))
    assert (result["leading"], result["trailing"], result["last_anchor"]) == (0, 3, pts[6])


def test_an_independent_physical_group_is_required():
    frame = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4])
    group = np.array(list("AAABCBBABCAB"))
    dx = np.array([8, 8, 8, 8, 1.0, 8, -8, 9.0, 1.0, -8.0, 5.0, 0.7])
    result = recovery.same_direction(frame, group, dx, 5)
    np.testing.assert_array_equal(np.flatnonzero(result), [3, 4])


def test_shoulder_and_control_windows_have_compact_support():
    pts = 73 + np.arange(12) * 256
    active = np.isin(pts, pts[5:7])
    w = recovery.taper(active, 3)
    np.testing.assert_array_equal(w[active], 1.0)
    assert not w[:3].any() and not w[9:].any()
    assert 0 < w[3] < w[4] < 1
    samples = dict(
        frame=np.array([4, 5, 6, 7, 7]),
        target=np.array([True, True, True, True, False]),
        name=np.repeat("material", 5),
        axis=np.array([0, 0, 0, 1, 1]),
        signal=np.array([4, 5, -5, 6, 6]),
    )
    result = recovery.target_windows(pts, samples, 2)
    assert len(result) == 3
    assert sorted(r["last_pts"] for r in result) == [pts[5], pts[6], pts[7]]
    assert max(r["last_control"] for r in result) < len(pts) + 4


def test_local_rollback_protects_both_endpoints_and_material():
    pts = np.arange(6) * 256
    before = {"r": {"flow_median": np.ones(5)}}
    bad = [dict(first_pts=pts[4], last_pts=pts[5])]
    a = recovery.remove_failed(pts, before, bad, dict(flow_median=np.array([1, 1.6, 1, 1, 1])))
    assert list(np.flatnonzero(a)) == [1, 2, 4, 5]


def test_zoom_that_was_hidden_by_sparse_anchor_selection():
    from rinkspace.session import ptz_resection as nav

    r = np.zeros(43)
    r[24], r[26], r[27], r[38] = 4000.0, 959.5, 539.5, np.log(3500.0)
    r[40] = -4.0
    # An independent pose at the cut reveals a range missed by the sparse matches.
    coarse = np.array([1500.0, 2000.0, 3700.0, 4200.0, 8000.0, 8100.0])
    assert nav.condition_zoom(r, [2200.0, 8000.0], coarse) is r
    measured = nav.measured_envelope(coarse.reshape(3, 2))
    np.testing.assert_equal(measured, [1500.0, 8100.0])
    fixed = nav.condition_zoom(r, [2200.0, 8000.0], measured, measured=True)
    assert nav.lens_domain(fixed, np.geomspace(1500.0, 8100.0, 100))[0].min() >= 0.35
    keep = np.setdiff1d(np.arange(43), [31, 32, 33, 34, 39, 40])
    np.testing.assert_array_equal(r[keep], fixed[keep])
    with pytest.raises(ValueError):
        nav.measured_envelope(np.array([1000.0, np.nan]))


def test_valid_lens_at_exposures_is_not_sufficient(monkeypatch):
    from rinkspace.session import ptz_resection as nav
    from rinkspace.review import ptz_pixels
    from types import SimpleNamespace

    r = np.zeros(43)
    r[24], r[26], r[27], r[38] = 4000.0, 959.5, 539.5, np.log(3500.0)
    r[40] = -4.0
    ptz = np.full((3, 4, 3), np.log(5000.0))
    ptz[0, 3, 2] = np.log(1500.0)
    ptz[2, 1, 2] = np.log(1500.0)
    monkeypatch.setattr(ptz_pixels, "model_samples", lambda c, f: dict(ptz=ptz, invalid=np.zeros((3, 4), bool)))
    focal, margin = nav.trajectory_domain(SimpleNamespace(rig=r), None)
    assert np.all(margin[:, 0] > 0.35)
    assert np.array_equal(np.flatnonzero(np.min(margin, axis=1) < 0.35), [0, 2])
    assert focal.shape == (3, 4)
