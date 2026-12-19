"""Keep direct two-edge measurements, fitted intersections and old pixel identities separate."""
import numpy as np
import pytest

from rinkspace.review import ptz_junctions as policy
from rinkspace.review.ptz_junction_report import state
from rinkspace.review.ptz_stripe_tracks import CENTRE as C, HALO as H, OFFSETS


def grid(angle=.27, other=True, location=21., shift=0.):
    shape = (3, 2*H+1, len(OFFSETS))
    normal = np.array([[0., 1.], [-np.sin(angle), np.cos(angle)], [0., 1.]])
    normal = np.broadcast_to(normal[:, None, None], shape+(2,)).copy()
    base = np.array([800., 400.])+policy.tangent(normal)*OFFSETS[None, None, :, None]
    base[2, ..., 0] += location
    base[..., 0] += 2*(np.arange(2*H+1)-H)[None, :, None]
    y = 217.-19.*np.exp(-((np.arange(49)-24.)/3.)**2)
    raw = np.broadcast_to(np.rint(y).astype(np.uint8), shape+(5, 49)).copy()
    if not other:
        raw[1] = 217
    a = dict(pts=np.arange(2*H+1)*251+147, times=np.tile(np.arange(2*H+1), (3, 1)),
             row=np.array([-1, -2, 1]), cases=np.array([[H*251+147, 2, 5]]), group=np.array([0]),
             path=np.array([2, 5, 2]), offset=np.array(shift), s=np.zeros((3, len(OFFSETS))),
             safe=np.ones(shape, bool), projected=np.ones(shape, bool), live=np.ones(shape, bool),
             raw=raw, uv=base.copy(), base=base, normal=normal, strong=np.ones(shape, bool),
             score=np.tile([0., 18., 5., 0., 0., 0.], shape+(1,)), color=np.tile([1., 0.], shape+(1,)))
    return a


def observe(a):
    return policy.observe(a, a["uv"][2:3, H, C].copy(), np.array([False]), np.array([False]))


def test_reconstructed_point_uses_real_arms_and_does_not_move_input():
    a = grid()
    a["raw"][1] = np.roll(a["raw"][1], 2, axis=-1)
    xy = a["uv"].copy()
    z = observe(a)
    assert state(z, 0) == "reconstructed" and z["verdict"][0] == "stripe"
    assert z["xy"][0, H, 0] == pytest.approx(800-2/np.sin(.27), abs=.1)
    assert z["xy"][0, H, 1] == pytest.approx(400, abs=.1)
    assert not z["used"][:, :, C-4:C+5].any()
    assert np.array_equal(xy, a["uv"])


def test_intersection_is_not_a_uniquely_assignable_pixel():
    z = observe(grid(location=0.))
    assert z["accepted"][0] and z["verdict"][0] == "merged"


def test_no_inferred_point_on_an_unbroken_single_stripe():
    z = observe(grid(other=False))
    assert state(z, 0) == "missing_cross" and np.isnan(z["xy"]).all()
    assert z["band"][0].all() and z["verdict"][0] == "stripe"


def test_masking_one_arm_at_target_cannot_be_bridged_or_bypassed():
    a = grid()
    a["safe"][1, H, :C] = False
    z = observe(a)
    assert not z["accepted"][0] and z["verdict"][0] == "unstable_cross"


def test_near_parallel_lines_are_not_reconstructed():
    a = grid(angle=.06)
    z = observe(a)
    assert state(z, 0) == "shallow_angle" and not z["accepted"][0]
    assert policy.intersection(np.eye(2)[[0, 0]], np.zeros(2)) is None


@pytest.mark.parametrize("cut", [slice(0, H), slice(H+1, None), H])
def test_time_needs_current_past_and_future(cut):
    a = grid(other=False)
    a["live"][2, cut, C] = False
    assert observe(a)["verdict"][0] != "stripe"


def test_local_dark_patch_breaks_both_edges_despite_available_far_points():
    a = grid(other=False)
    a["raw"][0, H, C] = np.rint(217.-19.*np.exp(-((np.arange(49)-24.)/6.)**2))
    z = observe(a)
    assert z["both"][0] and not z["band"][0, H]
    assert z["verdict"][0] == "unclear_edges"


def test_one_sided_brightness_step_is_not_a_centre():
    a = grid()
    a["raw"][0, :, :, :, :24] = 208
    a["raw"][0, :, :, :, 24:] = 230
    assert not policy.read_centres(a)["direct"][0].any()


def test_order_checked_only_for_observed_crossings_on_a_shared_path():
    a = grid()
    a = policy.grid_slice(a, [0, 1, 0, 1])
    a["path"][3] += 1
    a["base"][2:, :, :, 0] += 200
    xy = a["base"][::2, :, C].copy()
    status = np.full(xy.shape[:2], "four_arms", "U24")
    xy[:, H] = xy[::-1, H].copy()
    status[1, H-1] = "missing_cross"
    comparisons = policy.check_order(a, xy, status)
    assert (status[:, H] == "swapped").all() and not comparisons[:, H-1].any()
    assert (status[:, H+1] == "four_arms").all()


def test_second_direction_must_be_distinguishable_even_when_unobserved():
    a = grid(angle=.09, other=False)
    z = observe(a)
    assert z["other_rms"][0, H] < 3. and z["verdict"][0] == "unclear_edges"


def test_wrong_colour_vetoes_continuous_band():
    a = grid(other=False)
    a["color"][:] = [0., 2.]
    assert observe(a)["verdict"][0] == "colour_or_order"


def test_off_centre_pixel_is_preserved_even_when_local_reader_agrees():
    a = grid()
    a["uv"][2, H, C, 1] += 2.5
    z = observe(a)
    assert z["raw_shift"][0] == 0. and z["verdict"][0] == "off_centre"


def test_wide_stripe_uses_repeated_far_width_not_overlap():
    from rinkspace.review.ptz_quality import line_readings
    a = grid()
    # A broad trough with both edges visible in each original profile.
    broad = np.full(49, 219, np.uint8)
    broad[17:32] = 192
    broad[24] = 191
    a["raw"][0] = broad
    score, strong, clear = line_readings(a["raw"][0, :, :, :3].reshape(-1, 3, 49).astype(np.float32))
    a["score"][0] = score.reshape(a["score"][0].shape)
    a["strong"][0] = (strong & clear).reshape(a["strong"][0].shape)
    z = observe(a)
    assert z["broad"][0].all() and z["accepted"][0]
    assert z["width"][0, H] == pytest.approx(15., abs=.1)
    a["score"][0, :, :C-4, 2] = 5.
    assert not observe(a)["broad"][0].any()


def test_a_wide_patch_cannot_select_the_wide_reader():
    a = grid()
    a["score"][0, :, C-4:C+5, 2] = 16.
    a["score"][0, H, :, 2] = 16.
    assert not observe(a)["broad"].any()
