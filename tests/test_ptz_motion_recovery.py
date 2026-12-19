"""Synthetic coverage of acquisition and acceptance of camera motion repairs."""

import cv2
import numpy as np
import pytest
from scipy.ndimage import maximum_filter1d

from rinkspace.session import ptz_motion_recovery as fit
from rinkspace.review import ptz_motion_recovery as verify


def test_score_graphic_fringe_and_subject_cannot_vote_for_motion():
    im = np.full((1080, 1920), 120, dtype=np.uint8)
    im[181:247, 12:553] = np.random.default_rng(4).integers(0, 256, (66, 541), dtype=np.uint8)
    left = fit.background(im, [[600, 450, 740, 670]], [[0, 0, 590, 225]])
    _, mask = left
    assert not mask[122, 120] and not mask[250, 335]
    assert mask[200, 120]
    assert not mask[:14].any() and not mask[:, -14:].any()
    assert fit.links(left, left, [0, 0]).shape == (0, 7)
    assert len(verify.matching(left, left)) == 0


def test_tracked_and_independent_correspondence_return_native_pixel_units():
    y = np.random.default_rng(7).integers(0, 256, (1080, 1920), dtype=np.uint8)
    left = fit.background(y, [], [])
    shift = np.array([10, -6])
    end = cv2.warpAffine(y, np.c_[np.eye(2), shift], (1920, 1080))
    right = fit.background(end, [], [])
    lk = fit.links(left, right, shift)
    for pairs in (lk[lk[:, 6] > 0], verify.matching(left, right)):
        assert len(pairs) > 10
        displacement = pairs[:, 2:4] - pairs[:, :2]
        np.testing.assert_allclose(np.median(displacement, axis=0), shift, atol=0.12)


def test_disjoint_repairs_bound_to_shot_and_skip_insufficient_support():
    raw = np.zeros(100)
    raw[[0, 45, 99]] = 3
    counts = np.full(100, 12)
    counts[45] = 11
    reverse = np.zeros(101, bool)
    reverse[14] = True
    a, b = fit.intervals(raw, counts, counts, raw, reverse)
    assert a[:2] == (0, 14) and b[:2] == (99, 99)
    assert a[2][0] and b[2][-1]
    assert not (maximum_filter1d(a[2], 5) & maximum_filter1d(b[2], 5)).any()


def test_motion_comparison_requires_same_measured_support():
    mask = np.array([True, True, True, False])
    count = np.array([20, 11, 12, 12])
    old = np.array([1.5, 30.0, 2.0, 99.0])
    new = np.array([1.2, np.nan, 1.7, 7.0])
    result = fit.score_pair(old, new, count, mask)
    assert (result["links"], result["bad_before"], result["bad_after"]) == (2, 2, 1)
    assert result["before"] == 2 and result["after"] == 1.7
    with pytest.raises(ValueError, match="missing fresh motion"):
        fit.score_pair(old, new, count + 1, mask)
    with pytest.raises(ValueError, match="missing fresh motion"):
        fit.score_pair(old, new, count, ~np.ones_like(mask))
    assert verify.paired_check(None, None, None, np.empty((0, 5))) == {"pairs": 0}


def test_fixed_station_limits_constrain_both_axes_together():
    fixed = np.array([False, True, True])
    args = (fixed, np.array([4.1, 3.9, 3.9]), 2.8)
    blocks = list(fit.original_limits(np.eye(3), np.zeros(3), np.array([1, 2, 2]), *args))
    assert len(blocks) == 13
    np.testing.assert_allclose(blocks[0][2], [4.9, 3.965, 3.965])
    delta = [0, 3, 3]
    assert any((A @ delta > hi).any() for A, lo, hi in blocks[1:])
    with pytest.raises(ValueError, match="unmatched fixed axes"):
        list(fit.original_limits(np.eye(3), np.zeros(3), np.arange(3), *args))


@pytest.mark.parametrize(
    "new, counts, expected",
    [([4.0, 0], 12, "original_crossing"), ([2, 0], 12, "original_rms"), ([0, 0], 11, "unsupported")],
)
def test_better_motion_cannot_buy_loss_of_good_projection(monkeypatch, new, counts, expected):
    monkeypatch.setattr(fit, "corrected_packet", lambda *a: (slice(None), {"err": np.array(new)}))
    monkeypatch.setattr(fit, "flow_summary", lambda *a: (np.zeros(1), np.array([counts])))
    verdict = fit.select_trial(
        None,
        None,
        None,
        {"err": np.array([1.0, 12.0]), "station": np.arange(2)},
        np.array([0]),
        np.zeros((1, 7)),
        np.ones(2, bool),
        None,
        {},
        (np.array([33.0]), np.array([12])),
        {},
    )
    assert verdict == expected
