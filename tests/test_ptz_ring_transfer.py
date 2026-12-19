"""Native-time controls for attributing endpoint residuals across recordings."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_ring_transfer as review
from rinkspace.session import ptz_ring_transfer as transfer

MATCH = dict(x_px=90, y_px=65, relative_f=0.03, move_px=300, zoom=0.15)


def point(t, x, f, dx, *, y=800, side=1, name="a"):
    return dict(
        name=name,
        block=name,
        pts=t,
        x=x,
        f=f,
        dx=dx,
        chord=dx + 1,
        y=y,
        side=side,
        vx=0.0,
        zoom_s=0.0,
        series="replay",
    )


def test_refuse_post_when_display_is_clipped_or_print_is_weak():
    checks = np.ones((5, 6))
    phase = np.tile([460, -15, 115, 1.0], (5, 1))
    conf = dict(interval=[445, 482], delta_max=-5, minimum=3, share=0.6)
    assert review.post_test(checks, phase, conf)[2]
    phase[0, 3] = 0
    phase[1, 0] = 426
    checks[2, 5] = 0
    assert not review.post_test(checks, phase, conf)[2]
    phase[:, 1] = 19
    assert not review.post_test(checks, phase, conf)[2]


def test_a_single_crest_cannot_satisfy_the_two_print_condition():
    group = np.repeat([5, 3], 80)
    normal = np.tile([1.0, 0.0], (160, 1))
    xy = np.c_[np.linspace(50, 1900, 160), np.full(160, 500)]

    def passes():
        return review.support(np.zeros(160, int), group, normal, xy, np.ones(160), 1)[0, 5]

    assert not passes()
    group[:80] = 0
    assert passes()
    normal[:120] = [0.0, 1.0]
    assert not passes()


def test_same_end_same_height_no_reuse_across_sides():
    points = [
        point(0, 200, 10000, 4),
        point(1, 530, 10200, 8),
        point(2, 580, 10000, -5, side=-1),
        point(3, 550, 10000, 1, y=900),
        point(4, 550, 10400, 1),
        point(5, 540, 10000, 13),
    ]
    out = transfer.match(points, MATCH, "position", True, "replay")
    assert len(out) == 1 and out[0]["a_pts"] == 0 and out[0]["b_pts"] == 5
    assert out[0]["dx"] == 9 and out[0]["dx_10k"] == pytest.approx(9.0)
    assert not transfer.match(points, MATCH, "focal", True, "replay")


def test_identical_pts_on_different_native_clocks_and_pure_magnification():
    points = [point(256, 130, 12000, 12), point(256, 120, 9000, 9, name="b")]
    assert not transfer.match(points, MATCH, "focal", True, "common")
    [m] = transfer.match(points, MATCH, "focal", False, "common")
    assert m["ratio"] == pytest.approx(4.0 / 3.0) and m["a"] == "b"
    assert m["dx"] == 3 and m["dx_10k"] == pytest.approx(0.0)


def test_common_assignment_moves_both_readings_and_excludes_weak_programme_poses():
    p = dict(point(10, 400, 10000, 10), series="programme", wall_ok=1, reference=5.0, reference_f=9500.0)
    [r] = transfer.standardized([p, dict(p, wall_ok=0)])
    assert r["chord"] - r["dx"] == p["chord"] - p["dx"] and r["f"] == 9500.0
    assert p["dx"] == 10 and r["dx"] == 5


def test_end_and_sequence_intercepts_do_not_become_a_zoom_or_field_effect():
    rng = np.random.default_rng(42)
    rows = []
    for j in range(5):
        for side in (-1, 1):
            for t in range(12):
                x, y, u, v, z = rng.random(5)
                dx = 20 * j + 30 * side + 2 * x - 3 * z + 5 * y + 4 * u + 6 * v
                a = point(t, 500 * x, 10000 * 1.2**z, dx, y=600 + 100 * y, side=side, name=str(j))
                rows.append(dict(a, vx=1000 * u, zoom_s=v))
    fit = transfer.regression(rows, "dx", False, True, "common")
    assert fit["blocks"] == fit["deletions"] == 5
    assert fit["x500"] == pytest.approx(2.0)
    assert fit["zoom20"] == pytest.approx(-3.0)
    assert fit["zoom20_hi"] == pytest.approx(-3.0)


def test_resampling_one_clip_does_not_multiply_its_weight():
    def part(n, label, y):
        J = np.zeros((n, 15))
        J[:, 5] = 1.0
        return NS(block=label, derivative=J, tip=NS(j=np.arange(n), err=np.full(n, y), chord=np.full(n, y)))

    a = transfer.proposals([part(1, "a", 8.0), part(1, "b", -3.0)], np.ones(15))
    b = transfer.proposals([part(7, "a", 8.0), part(13, "a", 8.0), part(1, "b", -3.0)], np.ones(15))
    for key in a:
        np.testing.assert_allclose(a[key], b[key])


def test_velocity_gates_apply_before_selecting_a_pair():
    cfg = dict(MATCH, motion_px_s=250, motion_log_s=0.1)
    a = point(0, 100, 10000, 10)
    moved = dict(point(1, 540, 10000, 15, name="b"), vx=900.0)
    zooming = dict(point(2, 550, 10000, 15, name="b"), zoom_s=0.8)
    assert not transfer.match([a, moved, zooming], cfg, "position", False, "common_motion")
    [m] = transfer.match(
        [a, moved, zooming, point(3, 600, 10200, 4, name="b")], cfg, "position", False, "common_motion"
    )
    assert m["b_pts"] == 3


def test_pair_uses_the_same_native_exposure_and_signed_diameter():
    left = dict(point(256, 80, 12000, 17, side=-1), paired=1)
    right = dict(point(256, 1400, 12000, 9), paired=1)
    [row] = transfer.paired([right, left])
    assert row["dx_centre"] == 13 and row["dx_diameter"] == -8
    with pytest.raises(ValueError):
        transfer.paired([left, dict(right, pts=512)])
    with pytest.raises(ValueError):
        transfer.paired([left, left, right])
