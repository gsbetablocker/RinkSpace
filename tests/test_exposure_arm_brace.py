"""Arm IK at moving contacts and time coupling of the six local variables."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking import exposure_arm_brace as brace
from calibration.program_tracking.body_tracking import exposure_arm_roll as roll


@pytest.mark.parametrize("side", [0, 1])
def test_rotating_shoulder_closes_at_the_requested_palm(side):
    rng = np.random.default_rng(101)
    n = 8
    rest = rng.normal(size=(55, 3)) / 10.
    ids = roll.CHAINS[side]
    parents = np.arange(55)-1
    parents[ids[0]] = 9
    p = dict(rest=rest, parents=parents)
    joints = rng.normal(size=(n, 55, 3))
    r = Rotation.random(n*55, random_state=rng).as_matrix().reshape(n, 55, 3, 3)
    for a, b in zip(ids[:-1], ids[1:]):
        joints[:, b] = joints[:, a]+r[:, a]@(rest[b]-rest[a])
    orbit = brace.ArmOrbit(p, joints, r, side)
    wrist = joints[:, ids[-1]]
    palm = r[:, ids[-1]]
    original = orbit.validate(np.zeros((n, 6)), wrist, palm)
    prev = r[:, np.r_[9, ids[:-1]]]
    np.testing.assert_allclose(prev @ original, r[:, ids], atol=1.e-12)
    wrist = wrist + np.array([.0001, -.0002, .00004])
    palm = palm @ Rotation.from_rotvec([.12, .15, -.08]).as_matrix()
    x = np.tile([.04, -.05, .1, 17., -23., 40.], (n, 1))
    local = orbit.validate(x, wrist, palm)
    pos, rot = joints[:, ids[0]], r[:, 9]
    for i, bone in enumerate(ids):
        rot = rot @ local[:, i]
        if i < 3:
            pos = pos+rot@(rest[ids[i+1]]-rest[bone])
    np.testing.assert_allclose(pos, wrist, atol=1.e-12)
    np.testing.assert_allclose(rot, palm, atol=1.e-12)
    with pytest.raises(ValueError, match='outside reach'):
        orbit.validate(x, wrist+10., palm)


def test_temporal_solver_matches_linear_least_squares():
    x = np.arange(14.).reshape(7, 2)
    data = np.cos(x)
    actual, _ = brace.solve(lambda y, scale: y-data, x, [2., 2.], [1., 1.], [1.])
    eye = np.eye(7)
    d1 = np.diff(eye, axis=0)/2
    d2 = np.diff(eye, n=2, axis=0)
    expected = np.linalg.solve(eye+d1.T@d1+d2.T@d2, data)
    np.testing.assert_allclose(actual, expected, atol=1.e-6)


def test_chest_blend_fades_inside_brace_and_preserves_other_contacts():
    from calibration.program_tracking.body_tracking.exposure_body_review import _brace_window, _skin_mix
    t = np.arange(12, dtype=float)
    select = np.array([2, 3, 0])
    primary = np.array([1., .4, .2, 0.], dtype=np.float32)
    packet = dict(arm_brace_states=np.arange(1, 11), arm_brace_blend=primary)
    assert _brace_window(packet, t, select) is None
    packet.update(arm_brace_chest_blend=np.array([.5, 1., 1., 0.], dtype=np.float32),
                  arm_brace_chest_window=np.array([2, 4, 7, 9]))
    window = _brace_window(packet, t, select)
    mix = _skin_mix(t, primary[select], window)[:, :, 0]
    np.testing.assert_allclose(mix[:, 0], [.2, .2, .2, .6, 1., 1., 1., 1., .6, .2, .2, .2])
    np.testing.assert_array_equal(mix[:, 1], 0.)
    np.testing.assert_array_equal(mix[:, 2], 1.)
    packet['arm_brace_chest_window'][1] = 2
    with pytest.raises(ValueError, match="skin window"):
        _brace_window(packet, t, select)


def test_clearance_is_free_only_and_preserves_contact_and_prior(tmp_path, monkeypatch):
    from calibration.program_tracking.body_tracking import body_prior
    from calibration.program_tracking.body_tracking.programme_world_motion import quat_matrices
    fake = tmp_path / 'model.npz'
    np.savez(fake, weights=np.eye(55))
    monkeypatch.setattr(body_prior, 'SMPLX_MODEL', fake)
    rng = np.random.default_rng(25)
    rest = rng.normal(size=(55, 3))*.1
    states = np.arange(3, 10)
    held = np.array([False, False, True, True, True, False, False])
    q0 = np.tile([0., 0., 0., 1.], (14, 55, 1))
    prior = dict(rest=rest, parents=np.zeros(55, dtype=int), local_quaternion=q0,
                 motion_state_ns=np.arange(14)*40000000,
                 contact_curve_ns=np.array([440000000, 480000000]))

    class Motion:
        exposure_camera = object()
        packet = prior
        times = np.arange(14)*.04

        def __call__(self, t):
            return dict(joints=np.tile(rest, (len(t), 1, 1)),
                        rotations=np.tile(np.eye(3), (len(t), 55, 1, 1)))

    offset = np.zeros((len(states), 3))
    offset[5] = [-.0005, 0., -.001]
    args = (Motion(), states, held, np.zeros((3, 6)), np.tile(rest[20], (3, 1)),
            np.tile(np.eye(3), (3, 1, 1)), None, 0, 4)
    out = brace.bake(*args, free_offset_m=offset)
    q = out['local_quaternion']
    np.testing.assert_array_equal(prior['local_quaternion'][..., 3], 1.)
    np.testing.assert_array_equal(q[10:], q0[10:])
    np.testing.assert_array_equal(q[:, roll.CHAINS[1]], q0[:, roll.CHAINS[1]])
    pos, rot = np.tile(rest[13], (len(states), 1)), np.eye(3)
    for a, b in zip([13, 16, 18], [16, 18, 20]):
        rot = rot @ quat_matrices(q[states, a])
        pos = pos+rot@(rest[b]-rest[a])
    np.testing.assert_allclose(pos, rest[20]+offset, atol=2.e-14)
    offset[held] = .002
    with pytest.raises(ValueError, match="during contact"):
        brace.bake(*args, free_offset_m=offset)
    prior["contact_curve_ns"][0] = 320000000
    with pytest.raises(ValueError, match="previous contact"):
        brace.bake(*args)
