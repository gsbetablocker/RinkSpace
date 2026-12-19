"""Regression cases for the continuous-pose audit."""
import numpy as np
import pytest

from calibration.program_tracking.body_tracking import programme_clearance as pc


def test_windowed_clock_and_boundary_hit_match_serial():
    class LocalPool:
        imap_unordered = staticmethod(map)

    n = 12
    root = np.zeros((n, 3))
    root[:, 2] = 0.25
    root[5, 2] = -.02
    rest = np.random.default_rng(19).normal(size=(22, 3)) * .05
    rest[7] = [-.3, 0., 0.]
    rest[8] = [.3, 0., 0.]
    rest[0] = 0.
    packet = dict(
        pts=5120+np.arange(n)*256, time_base=np.array([1, 12800]),
        pelvis_world_m=root, rest=rest, parents=np.zeros(22, dtype=int),
        local_quaternion=np.tile([0., 0., 0., 1.], (n, 22, 1)),
        mass_ids=np.array([0]), mass_offsets=np.zeros((1, 3)), mass_fraction=np.array([1.]),
        mount_local_m=np.zeros((2, 6, 3)),
        skate_mesh_local_m=np.array([np.eye(3), np.eye(3)])*.01,
        skate_mesh_faces=np.array([[0, 1, 2]]),
    )
    serial = pc.checks(pc.native_iter(packet, 6), 6)
    for stride in (17, 30):
        result = pc.parallel_sweep(packet, 6, LocalPool(), stride=stride)
        assert result["n"] == serial["n"] == 67
        assert result["low"] == pytest.approx(serial["low"])
        assert result["hits"].keys() == serial["hits"].keys()
        for key, values in result["hits"].items():
            np.testing.assert_allclose(values, serial["hits"][key])
        assert 5. in result["hits"]["ice0"]


def test_interior_crossing_between_separated_samples():
    points = np.zeros((2, 22, 3))
    points[:, 1] = [-1., 0., 0.]
    points[:, 4] = [1., 0., 0.]
    points[:, 2] = [[0., -1., .03], [0., -1., -.03]]
    points[:, 5] = [[0., 1., .03], [0., 1., -.03]]
    assert pc.crossing_intervals(points)[(4, 5)].tolist() == [0]
    points[:, [2, 5], 0] += 1.3
    assert (4, 5) not in pc.crossing_intervals(points)


def test_arm_through_hardware_and_near_miss():
    face = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    p = np.array([[.2, .2, -.1], [.7, .7, -.1], [.2, .2, -.1]])
    q = np.array([[.2, .2, .1], [.7, .7, .1], [.2, .2, -.01]])
    assert pc.segment_triangle(p, q, face).tolist() == [True, False, False]
    assert pc.segment_triangle(q, p, face).tolist() == [True, False, False]


def test_upper_deformation_only_applies_to_upper_vertices():
    packet = dict(
        skate_mesh_local_m=np.zeros((2, 6, 3)),
        skate_mesh_faces=np.arange(6).reshape(2, 3),
        skate_mesh_parts=np.array(["upper", "outsole"]),
        skate_upper_basis_local_m=np.ones((2, 1, 3, 3)),
        skate_upper_coefficients=np.array([[[0.], [0.]], [[.02], [.03]]]),
    )
    left, right = pc.mesh_samples(packet, np.array([.25, .5, .75]))
    np.testing.assert_allclose(left[0][:, 0, 0], [.005, .01, .015])
    np.testing.assert_allclose(right[0][:, 0, 0], [.0075, .015, .0225])
    assert not left[0][:, 3:].any()


def test_reject_missing_points_in_sweep():
    joints = np.zeros((1, 22, 3))
    joints[0, 7, 2] = np.nan
    sample = (joints, np.zeros((1, 2, 3)), np.zeros((1, 2, 3, 3)), [])
    with pytest.raises(ValueError, match="Non-finite pose"):
        pc.checks([(np.zeros(1), sample)], 20)


def test_flight_repair_requires_matching_clock_and_reviewed_range():
    source = dict(pts=np.arange(30), time_base=np.array([1, 50]))
    with pytest.raises(ValueError, match="exit angles"):
        pc.refine_flight_order(source, source, [], {}, slice(2, 28), 6, 16, [0.1])
    with pytest.raises(ValueError, match="padded"):
        pc.refine_flight_order(source, source, [], {}, slice(2, 28), 2, 16)
    with pytest.raises(ValueError, match="source clock"):
        pc.refine_flight_order(source, dict(source, pts=source["pts"] + 1), [], {}, slice(2, 28), 6, 16)


def test_release_sweep_keeps_short_shin_runner_crossings():
    # A narrow 4 mm face passes a moving shin between two 1 ms samples.
    face = np.array([[[0., -.002, 0.], [0., .002, 0.], [0., 0., .01]]])

    def hits(sub):
        t = np.arange(sub + 1) / sub
        y = .20 * (t - .08)
        p = np.column_stack((np.full_like(y, -.1), y, np.full_like(y, .003)))
        return pc.segment_triangle(p, p + [.2, 0., 0.], face)

    assert not hits(20).any()
    assert hits(pc.RELEASE_SUBDIVISIONS).any()


def test_invalid_review_ranges_and_contact_readings():
    source = {"pts": np.arange(30)}
    with pytest.raises(ValueError, match="contact"):
        pc.fit_observed_skate(source, {}, 1, {7: [2, 4, 8, 5]}, [8])
    with pytest.raises(ValueError, match="context"):
        pc.fit_observed_skate(source, {}, 1, {1: [2, 4, 8, 5]}, [1])
    with pytest.raises(ValueError, match="contact"):
        pc.fit_observed_skate(source, {}, 1, {4: [2, np.nan, 8, 5]}, [])
    with pytest.raises(ValueError, match="trunk"):
        pc.fit_reviewed_trunk(source, {}, 3, 30, None, None, None)
    with pytest.raises(ValueError, match="arm"):
        pc.fit_observed_arm(source, {}, 8, 8, None, None, None, 1)


def test_arm_fade_preserves_joins_without_resetting_an_ending_gesture():
    ids = np.arange(28)
    both = pc._arm_fit_fade(ids, 8, 19, len(ids))
    np.testing.assert_array_equal(both[[0, 1, -2, -1]], 0)
    np.testing.assert_array_equal(both[8:20], 1)
    for start, end in [(0, 19), (8, 27), (0, 27)]:
        w = pc._arm_fit_fade(ids, start, end, len(ids))
        np.testing.assert_array_equal(w[start:end + 1], 1)
        assert w[0] == float(start == 0)
        assert w[-1] == float(end == len(ids) - 1)
