from dataclasses import replace

import numpy as np
import pytest

from rinkspace.exposure_camera import ExposureCamera, interpolate_q16, motion_normal_equations


def test_correspondence_blocks_match_weighted_displacement_jacobian():
    rng = np.random.default_rng(32)
    a, b = np.array([2, 0, 1, 0, 2]), np.array([4, 2, 2, 3, 4])
    ja, jb = rng.normal(size=(2, 5, 2, 3))
    residual = rng.normal(size=(5, 2))
    w = np.array([.1, .2, 4., 0., 1.])
    h, g = motion_normal_equations(6, a, b, ja, jb, residual, w)
    ref = np.zeros((5, 2, 6, 3))
    ref[np.arange(5), :, a] = -ja
    ref[np.arange(5), :, b] = jb
    j = ref.reshape(10, 18)
    np.testing.assert_allclose(h.toarray(), (j.T * w.repeat(2)) @ j, atol=1.e-12)
    np.testing.assert_allclose(g, (j.T * w.repeat(2)) @ residual.ravel(), atol=1.e-12)
    with pytest.raises(ValueError):
        motion_normal_equations(6, a, a, ja, jb, residual, w)
    with pytest.raises(ValueError):
        motion_normal_equations(6, a, b, ja, jb, residual, -w)
    h, g = motion_normal_equations(6, a[:0], b[:0], ja[:0], jb[:0], residual[:0], w[:0])
    assert h.shape == (18, 18) and h.nnz == 0 and np.array_equal(g, np.zeros(18))


def sample():
    c = np.zeros((6, 16))
    c[:, 6] = [1000., 2000., 4000., 2000., 4000., 1200.]
    return ExposureCamera(
        frame=np.array([8, 9, 9, 10, 10, 11]),
        pts=np.array([267, 300, 300, 334, 334, 367]),
        time_base=np.array([1, 1000]),
        exposure_frame=np.array([8, 9, 9, 9, 9, 11]),
        shot=np.array(["a", "a", "b", "a", "b", "c"]),
        weight=np.array([1., .2, .8, .2, .8, 1.]),
        c=c,
    )


def test_layers_preserve_clock_and_cuts():
    track = sample()
    assert track.rows_at(300).tolist() == [1, 2]
    with pytest.raises(KeyError):
        track.rows_at(301)
    with pytest.raises(TypeError):
        track.rows_at(.30)
    i, j, t, q = track.midpoints()
    assert list(zip(i, j)) == [(0, 1), (1, 3), (2, 4)]
    assert t.tolist() == [567, 634, 634]
    np.testing.assert_array_equal(q[1:], track.c[[1, 2]])


def test_short_rotation_arc_and_radial_scaling():
    a, b = sample().c[[0, 1]]
    a[5], b[5] = np.deg2rad([179., -179.])
    a[7], b[7] = .1, .4
    a[11], b[11] = .01, .64
    m = interpolate_q16(a, b, .5)
    assert abs(m[5]) == pytest.approx(np.pi)
    assert m[6] == pytest.approx(np.sqrt(a[6] * b[6]))
    assert m[7] == pytest.approx(.2)
    assert m[11] == pytest.approx(.08)
    np.testing.assert_array_equal(interpolate_q16(a, b, 0.), a)
    np.testing.assert_array_equal(interpolate_q16(a, b, 1.), b)
    with pytest.raises(ValueError):
        interpolate_q16(a, b, 1.5)


def test_conflicting_records_are_rejected():
    track = sample()
    changed = track.c.copy()
    changed[3, 6] += 1.
    for args in (
        dict(c=changed), dict(weight=np.ones(6)),
        dict(shot=np.array(["a", "a", "a", "a", "b", "c"])),
        dict(pts=np.arange(6)), dict(pts=track.pts / 1000.),
        dict(frame=np.array([6, 9, 9, 10, 10, 11])),
        dict(exposure_frame=np.array([8, 9, 9, 8, 8, 11])),
    ):
        with pytest.raises(ValueError):
            replace(track, **args)


def timed():
    # A dissolve followed by a repeat, with delayed action in the second layer.
    return replace(sample(), motion_rate=np.array([25, 1]),
                   motion_tick=np.array([10, 11, 11, 11, 11, 12], dtype=np.int64),
                   delay_ms=np.array([0, 0, 60, 0, 60, 0], dtype=np.int64))


def test_native_and_motion_clocks_are_independent(tmp_path):
    old = sample()
    path = tmp_path / "layers.npz"
    np.savez(path, **{k: v for k, v in vars(old).items() if v is not None})
    legacy = ExposureCamera.load(path)
    assert not legacy.has_motion_clock
    with pytest.raises(ValueError, match="motion clock"):
        legacy.motion_axis()
    with pytest.raises(ValueError, match="motion clock"):
        legacy.motion_midpoints()
    np.savez(path, **vars(timed()), unrelated=np.array([False]))
    track = ExposureCamera.load(path)
    assert track.has_motion_clock
    for a, b in zip(legacy.midpoints(), track.midpoints()):
        np.testing.assert_array_equal(a, b)
    assert track.rows_at(334).tolist() == [3, 4]
    assert track.motion_ns.tolist() == [400000000, 440000000, 380000000,
                                        440000000, 380000000, 480000000]
    axis = track.motion_axis()
    assert axis.order.tolist() == [2, 4, 0, 1, 3, 5]
    assert axis.sample_rows.tolist() == [2, 0, 1, 5]
    assert axis.row_to_state.tolist() == [1, 2, 0, 2, 0, 3]
    np.testing.assert_allclose(axis.seconds, [.38, .4, .44, .48])
    np.testing.assert_array_equal(axis.to_layers(axis.time_ns), track.motion_ns)
    with pytest.raises(ValueError, match="motion state"):
        axis.to_layers(track.c)
    i, j, ns2, q = track.motion_midpoints()
    assert list(zip(i, j, ns2)) == [(0, 1, 840000000)]
    np.testing.assert_allclose(q[0], legacy.midpoints()[3][0])


def test_same_action_time_combines_body_states_not_camera_rows():
    track = replace(timed(), delay_ms=np.array([0, 0, 0, 0, 0, 40], dtype=np.int64))
    axis = track.motion_axis()
    assert len(axis.time_ns) == 2
    assert axis.sample_rows.tolist() == [0, 1, 2, 5]
    assert axis.row_to_state.tolist() == [0, 1, 1, 1, 1, 1]
    assert not np.array_equal(track.c[1], track.c[2])


def test_motion_intervals_cross_repeats_but_never_cuts():
    reference = sample().c[[0, 1, 1, 2, 3, 5]]
    track = ExposureCamera(
        frame=np.arange(6), pts=np.array([0, 33, 67, 100, 133, 167]),
        time_base=np.array([1, 1000]), exposure_frame=np.array([0, 1, 1, 3, 4, 5]),
        shot=np.array(["a"] * 4 + ["b"] * 2), weight=np.ones(6), c=reference,
        motion_tick=np.array([0, 1, 1, 2, 3, 4], dtype=np.int64),
        motion_rate=np.array([25, 1]), delay_ms=np.array([0]*4+[60]*2, dtype=np.int64))
    i, j, ns2, q = track.motion_midpoints()
    assert list(zip(i, j)) == [(0, 1), (1, 3), (4, 5)]
    assert ns2.tolist() == [40000000, 120000000, 160000000]
    np.testing.assert_allclose(q[1], interpolate_q16(track.c[1], track.c[3], .5))
    assert track.motion_axis().row_to_state.tolist() == [0, 1, 1, 3, 2, 4]
    # Exact rate conversion must not accumulate per-period rounding.
    ntsc = replace(track, motion_rate=np.array([30000, 1001]))
    assert ntsc.motion_ns[4] == 40100000


def test_reject_inconsistent_motion_registration():
    track = timed()
    for args in (
        dict(delay_ms=None), dict(motion_tick=None),
        dict(motion_rate=np.array([25, 0])), dict(motion_rate=np.array([25.])),
        dict(motion_tick=track.motion_tick.astype(float)),
        dict(motion_tick=np.array([10, 11, 12, 12, 12, 13], dtype=np.int64)),
        dict(motion_tick=np.array([10, 11, 11, 11, 11, 11], dtype=np.int64)),
        dict(motion_tick=track.motion_tick + 1_000_000_000_000),
        dict(delay_ms=np.zeros(4, dtype=np.int64)),
        dict(delay_ms=np.array([0, 0, 60, 1, 60, 0], dtype=np.int64)),
    ):
        with pytest.raises(ValueError):
            replace(track, **args)


def test_world_motion_uses_ordered_states_then_gathers_playback_layers():
    from calibration.program_tracking.body_tracking.programme_world_motion import (
        ProgrammeMotion, world_root,
    )

    track = timed()
    axis = track.motion_axis()
    t = axis.seconds
    n = len(t)
    q = np.zeros((n, 9, 4))
    q[:, :, 3] = 1.
    root = np.column_stack([3*t, -2*t, np.zeros(n)])
    states = dict(motion_state_ns=axis.time_ns, local_quaternion=q,
                  pelvis_world_m=root, parents=np.array([-1] + [0] * 8),
                  rest=np.zeros((9, 3)), mount_local_m=np.zeros((2, 6, 3)),
                  mass_ids=[0], mass_offsets=np.zeros((1, 3)), mass_fraction=np.ones(1))
    fitted = ProgrammeMotion.from_exposures(track, states)
    np.testing.assert_allclose(fitted.xyz(t, 1), np.tile([3., -2., 0.], (n, 1)), atol=1.e-12)
    np.testing.assert_allclose(fitted.com_acceleration(t), 0., atol=1.e-10)
    for pts in (300, 334):
        np.testing.assert_allclose(fitted.at_source_pts(pts)['com'], root[[2, 0]])
    with pytest.raises(ValueError, match="from_exposures"):
        ProgrammeMotion(dict(states, pts=np.arange(n), time_base=[1, 30]))
    with pytest.raises(ValueError, match="motion_state_ns"):
        ProgrammeMotion.from_exposures(track, dict(states, motion_state_ns=axis.time_ns[::-1]))
    gear = fitted(t)['skates']
    # The true interval sequence is 20, 40, 40 ms. Constant speed should
    # incur no acceleration prior, despite unequal intervals and a reversed cut.
    gear[:, :, 5, :2] += [0.15, -0.10]
    contact = np.zeros((n, 2, 3))
    contact[:, :, 0] = 1.
    result = world_root(root, np.tile([0., 0., 1.], (n, 1)), np.full(n, .01),
                        gear, root, axis, [], np.ones(n, bool),
                        glide_state=(np.ones((n, 2)), contact))
    np.testing.assert_allclose(result, root, atol=1.e-10)
