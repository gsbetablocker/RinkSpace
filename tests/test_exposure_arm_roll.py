"""Invariants of fixed-centre transport and the handed wrist/elbow metrics."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking import exposure_arm_roll as roll
from calibration.program_tracking.body_tracking.programme_anatomy import hinge_angles
from calibration.program_tracking.body_tracking.programme_world_motion import quat_matrices


def test_transport_preserves_oblique_bones_and_hand():
    rng = np.random.default_rng(53)
    segments = rng.normal(size=(3, 3))
    shaft = segments / np.linalg.norm(segments, axis=-1, keepdims=True)
    original = Rotation.random(80, random_state=rng).as_quat().reshape(20, 4, 4)
    edited = roll.transport(original, shaft, rng.normal(size=(20, 3)))
    old, new = quat_matrices(original), quat_matrices(edited)
    before = after = np.eye(3)
    for i in range(4):
        before = before @ old[:, i]
        after = after @ new[:, i]
        if i < 3:
            np.testing.assert_allclose(before @ segments[i], after @ segments[i], atol=2.e-14)
    np.testing.assert_allclose(before, after, atol=2.e-14)
    for side in [0, 1]:
        metrics = roll.measures(edited, shaft, side)
        np.testing.assert_allclose(metrics['bend'], new[:, 2, 2, 0]*(1-2*side), atol=1.e-14)
        np.testing.assert_allclose(metrics['lateral'], new[:, 3, 2, 0], atol=1.e-14)
        np.testing.assert_allclose(metrics['twist'], np.degrees(hinge_angles(new[:, :3], shaft)[0]), atol=1.e-12)


def test_spline_has_compact_support_and_keeps_every_core_knot():
    t = 1000. + np.arange(11)*.04
    core = (np.arange(11) >= 3) & (np.arange(11) <= 7)
    a = roll.sample_basis(t, core, t)
    np.testing.assert_allclose(a[core], np.eye(len(t))[core], atol=1.e-14)
    np.testing.assert_array_equal(a[[0, -1]], 0.)
    outside = np.r_[t[0]-.01, t[-1]+.01]
    np.testing.assert_array_equal(roll.sample_basis(t, core, outside), 0.)
    core[4] = False
    with pytest.raises(ValueError, match="contiguous"):
        roll.sample_basis(t, core, t)
