"""Native geometry checks, counterfactual isolation and fixed-address accounting."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from rinkspace.review import ptz_ring_audit as audit, ptz_ring_replay as replay, ptz_ring_trials as trials


def image(dx, width, *, tilt=3., b=29., blur=5.):
    y, x = np.mgrid[:210, :880]
    u = (x-433.-dx)/(263.+.5*width)
    r = np.hypot(u, (y-101.7-u*tilt)/b)
    z = 201.-23.*((r<1.) & (r>.56)).astype(float)
    return np.rint(gaussian_filter(z, (1.4, blur))).astype(np.uint8), [433.,100.,263.,b,tilt]


@pytest.mark.parametrize("dx,width", [(0,0),(-16,24),(14,-24),(0,-32),(10,0)])
def test_move_and_width_are_distinct(dx, width):
    im, projected = image(dx, width)
    raw = {}
    got = audit.reread(im, [], projected, raw)
    for method in ("chord","pair"):
        assert abs(got[method+"_dx"]-dx) < 1.
        assert abs(got[method+"_width"]-width) < 1.6
    assert raw["edges"].shape == (3,81)
    assert raw["cuts"].shape == (4,2,5)


def test_occluded_side_cannot_appear_as_a_pair():
    im, projected = image(14, -24)
    got = audit.reread(im, [(100,60,210,140)], projected)
    assert "pair_dx" not in got and "left_dx" not in got and "right_dx" in got
    assert abs(got["chord_dx"]-14.) < 1.
    blank = audit.reread(np.full_like(im,196), [], projected)
    assert "pair_dx" not in blank and "chord_dx" not in blank


def pts(i, sign=1, **options):
    row = dict(programme="a", shot="s01", mount="m", material="house:inner", pts=123+1001*i,
               pair_dx=sign*11., chord_dx=sign*9., pair_width=-18., tip_width=-21., alarm=0)
    row.update(options)
    return row


def test_native_runs_never_bridge_a_gap_or_cut():
    rows = [pts(0),pts(1),pts(3),pts(4),pts(5,-1),pts(6,-1),pts(7,-1),pts(8,-1,shot="s02")]
    groups = replay.supported_windows(rows,1001)
    assert [(r["first_pts"],r["exposures"]) for r in groups] == [(5128,3)]
    assert replay.supported_windows([pts(1),pts(2),pts(3, chord_dx=7.99)],1001)==[]
    assert replay.supported_windows([pts(1),pts(2),pts(3, tip_width=-28.)],1001,width=True)==[]
    with pytest.raises(ValueError):
        replay.supported_windows([pts(0),pts(0)],1001)


def test_loss_is_explicit_and_not_counted_as_a_fix():
    key = ("ring_contour","x",123)
    row, = replay.compare_signals({key:(9.,8.)},{},{key},set())
    assert row["change"]=="lost" and row["original_alarm"]==1 and row["after"] is None
    row, = replay.compare_signals({key:(7.,8.)},{key:(8.,8.)},set(),{key})
    assert row["change"]=="worse"
    assert replay.visits({("a","s01",1),("a","s01",3),("a","s02",5)},2)==dict(visits=2,exposures=3)


def test_independent_evidence_has_separate_failure_modes():
    assert replay.classify(dict(original_dx=-9.,pair_dx=-8.,chord_dx=-10.))=="both_support"
    assert replay.classify(dict(original_dx=9.,pair_dx=-11.))=="opposed"
    assert replay.classify(dict(original_dx=-9.,pair_dx=0.))=="pending"
    assert replay.classify(dict(original_dx=8.,pair_dx=1.,chord_dx=1.))=="quiet_recheck"


@pytest.mark.parametrize("dx,width,shift,expected", [
    (6., -10., 4., "supported"), (8., 1., 4., "centre_over"),
    (6., -12., 4., "width_over"), (6., 1., 1., "sampling_sensitive"),
])
def test_replay_needs_both_fresh_and_fixed_pixel_evidence(dx, width, shift, expected):
    sample = [pts(i, pair_dx=dx, pair_width=width, chord_dx=7.5) for i in range(3)]
    row = dict(sample[0], first_pts=123, last_pts=2125, reason="ring_contour")
    fresh = {replay.address(r):r for r in sample}
    reference = {k:dict(original_dx=10.,joint_dx=shift) for k in fresh}
    assert replay.corroborate(row,1001,fresh,reference)==expected
    del fresh[replay.address(sample[1])]
    assert replay.corroborate(row,1001,fresh,reference)=="incomplete"


def test_missing_searches_stay_in_denominator():
    samples = [pts(i, alarm=1, original_dx=10.) for i in range(2)]
    key = replay.address(samples[0])
    fresh = {key:dict(pair_dx=6.,chord_dx=7.,original_dx=7.)}
    projection = {key:dict(joint_dx=3.)}
    result = list(replay.corresponding(samples, fresh, projection))
    assert len(result)==3
    assert all((r["original"],r["common"],r["missing"])==(2,1,1) for r in result)


def test_trial_cannot_mutate_cached_field_or_change_unmeasured_radii():
    field = SimpleNamespace(paths={x:dict(kind=1, label="a:"+x, parameters=[0.,0.,0.,1.,0.,6.28])
                                   for x in ("inner","center","middle","outer")}, tables={"a":"original"})
    fits = {"joint":{"a":{"parameters":[20.,-10.,-5.,3.]}}}
    trial = trials.trial_field(field, fits, ["a"], 1.)
    assert field.paths["inner"]["parameters"][:4]==[0.,0.,0.,1.]
    assert field.tables=={"a":"original"} and not trial.tables
    assert trial.paths["inner"]["parameters"][:4]==[.02,-.01,0.,.995]
    assert trial.paths["middle"]["parameters"][:4]==[.02,-.01,0.,1.]
    assert trial.paths["outer"]["parameters"][3]==1.003


def test_guarded_fit_keeps_the_original_station():
    # Unconstrained target is 80 mm. This station has 0.2 px/mm sensitivity.
    M = np.eye(5)
    M[0,4] = M[4,0] = 80.
    M[4,4] = 80.**2+1.
    guard = np.array([[.2,0.,0.,0.,-1.]])
    result, active = trials.bounded_fit(M/M[4,4], guard)
    assert active and 13.99 < result[0] < 14.01
    assert np.max(abs(guard[:, :4]@result-guard[:,4])) < 4.


def test_low_zoom_extension_survives_a_shared_camera_increment():
    rig = np.zeros(57)
    rig[:9] = np.eye(3).ravel()
    rig[9] = rig[13] = 1.
    rig[43:] = np.arange(14)
    from rinkspace.review.ptz_inputs import Camera
    c = Camera(np.arange(3),rig,np.zeros((4,3)),np.arange(3.),0.,1.)
    new = trials.optics(c,60.,np.ones(4))
    assert np.array_equal(new.rig[43:],rig[43:]) and not np.array_equal(new.rig[:43],rig[:43])


def test_grid_cross_check_does_not_bridge_opposite_sign_missing_or_a_cut():
    from rinkspace.review.ptz_transfer_check import paired_windows

    def tick(i, shot="s01", x=5., y=4.):
        return dict(programme="test", shot=shot, mount="main", reason="rail_offset",
                    material="top", pts=256*i, first=x, second=y, limit=4.)

    data = [tick(i) for i in range(5)] + [tick(5, y=-6.), tick(6, x=None), tick(7, y=np.nan)]
    data.extend(tick(i) for i in range(8, 12))
    data.extend(tick(i, "s02") for i in range(12, 16))
    one, = paired_windows(data, 256)
    assert (one["first_pts"], one["last_pts"], one["exposures"]) == (0, 1024, 5)


def test_transfer_counts_other_alerts_and_width_separately():
    from rinkspace.review.ptz_transfer_check import annotate

    first = dict(programme="test", shot="s01", first_pts=0, last_pts=512, exposures=3,
                 reason="rail_offset", material="top", metric="dual_rail_offset")
    windows = [first, dict(first, metric="width", first_pts=512, last_pts=1024, reason="ring_width")]
    direct = [dict(first, last_pts=0), dict(first, material="bottom", first_pts=256, last_pts=256)]
    states = {("test", "s01", i*256): dict(status=s)
              for i, s in enumerate(("check", "check", "weak", "clear", "clear"))}
    report = annotate(windows, direct, states, 256)
    assert (first["same"], first["covered"], first["outside"], first["clear_outside"]) == (1, 2, 1, 0)
    assert report["additional"] == dict(exposures=1, visits=1)
    assert report["status_outside"] == {"weak": 1}
    assert not states["test", "s01", 768]["additional"]
    assert states["test", "s01", 768]["width"]


def test_exited_review_can_still_be_weak_and_a_single_grid_excess_blocks_recovery():
    from rinkspace.review.ptz_transfer_check import transitions

    old = dict(programme="test", shot="s01", reason="rail_offset", material="bottom",
               first_pts=0, last_pts=256, exposures=2, status="resolved", level="check", evidence="measured")
    frames = {("test", "s01", t): dict(status="weak", additional=False) for t in (0, 256)}
    pair = [dict(old, pts=t, first=3., second=y) for t, y in ((0, 3.), (256, 4.))]
    for expected, values in (("over", pair), ("missing", pair[:1]), ("supported", [dict(v, second=3.) for v in pair])):
        report = transitions(frames, [old], [], [old], values, 256)
        assert report["left_direct"]["exposures"] == 2 and report["left_status"] == {"weak": 2}
        assert report["resolved_rail_ice"] == {expected: 1}
        assert old["grid_verdict"] == expected


def test_patch_motion_gates_span_and_requires_a_common_direction():
    from rinkspace.review.ptz_transfer_check import motion_state

    def sample(i, dx):
        return dict(x=150*i, dx=dx, dy=0.)

    assert motion_state([sample(i, 3) for i in range(4)])["state"] == "sparse"
    assert motion_state([sample(i, 1.4) for i in range(5)])["state"] == "below"
    assert motion_state([sample(i, (-1)**i*3) for i in range(6)])["state"] == "mixed"
    assert motion_state([sample(i, 1.6 if i < 4 else -.3) for i in range(6)])["state"] == "repeat"


def test_patch_finds_source_translation_without_camera_motion():
    from rinkspace.review.ptz_transfer_check import track_patch

    random = np.random.default_rng(18)
    a = random.integers(0, 255, (340, 770), dtype=np.uint8)
    b = np.roll(a, (3, -81), axis=(0, 1))
    matched, score = track_patch(a, b, 333, 145)
    assert score > .999
    assert np.allclose(matched, [252, 148], atol=.01)
    assert track_patch(np.zeros_like(a), b, 333, 145) is None
    assert track_patch(a, b, 12, 145) is None


def test_patch_axes_reject_a_sliding_edge():
    from rinkspace.review.ptz_transfer_check import patch_axes

    y, x = np.mgrid[:100, :100]
    edge = (y > 50).astype(np.uint8)*220
    corner = ((y > 50) & (x > 50)).astype(np.uint8)*220
    assert patch_axes(edge, 50, 50) < .01
    assert patch_axes(corner, 50, 50) > .1


def test_contrast_and_two_axis_selection_keep_separate_spatial_support():
    from rinkspace.review.ptz_transfer_check import select_patches

    y, x = np.mgrid[:9, :9]
    edge = (y > 4).astype(np.uint8)*220
    corner = ((y > 4) & (x > 4)).astype(np.uint8)*110
    choices = select_patches(np.array([20, 30, 220, 350]),
                             np.stack([edge, corner, corner, np.zeros_like(corner)]))
    assert choices == {0: "contrast", 1: "texture", 2: "both"}
