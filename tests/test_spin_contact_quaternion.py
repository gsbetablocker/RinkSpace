"""A resolved spin can flip the quaternion sheet of existing downstream contact controls."""
import numpy as np
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking.programme_spin_projection import transport_contact_signs


def test_later_contact_keeps_same_interpolated_orientation_after_a_full_turn():
    original = np.zeros((7, 2, 4))
    original[..., 3] = 1.
    edited = original.copy()
    angle = np.r_[0., .5, 1., 1.5, 2., 2., 2.] * np.pi
    edited[:, 1] = Rotation.from_rotvec(angle[:, None] * [0., 0., 1.]).as_quat()
    delta = np.zeros((5, 2, 4))
    delta[1::2, :, 0] = .02
    rate = np.zeros_like(delta)
    rate[2, :, 0] = .03
    packet = dict(pts=np.arange(7)*4, local_quaternion=edited,
                  contact_curve_pts=np.arange(16, 25, 2), contact_curve_joints=np.arange(2),
                  contact_curve_quat_delta=delta.copy(), contact_curve_quat_rate=rate.copy())
    transport_contact_signs(packet, original)

    native = np.array([4, 4, 5, 5, 6])
    for key, controls in [('contact_curve_quat_delta', delta), ('contact_curve_quat_rate', rate)]:
        np.testing.assert_array_equal(packet[key][:, 0], controls[:, 0])
        np.testing.assert_array_equal(packet[key][:, 1], -controls[:, 1])
    for i, frame in enumerate(native):
        before = Rotation.from_quat(original[frame] + delta[i]).as_matrix()
        after = Rotation.from_quat(edited[frame] + packet['contact_curve_quat_delta'][i]).as_matrix()
        np.testing.assert_allclose(before, after, rtol=0, atol=1.e-14)

