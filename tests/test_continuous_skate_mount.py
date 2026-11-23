import numpy as np
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking.continuous_skate_mount import ContinuousSkateMount


def test_pelvis_refinement_preserves_world_skates_in_full_and_compact_queries():
    mount = ContinuousSkateMount.__new__(ContinuousSkateMount)
    mount.ratio = 1.3
    mount.jump_curves = []
    mount.bones = np.array([
        [[.09, 0, 0], [-.09, 0, 0]],
        [[0, -.39, 0], [0, -.39, 0]],
        [[0, -.36, 0], [0, -.36, 0]],
    ])
    mount.set_pelvis_offset([0., .1, .2], [[0., 0., 0.], [.008, -.01, .005], [0., 0., 0.]])
    times = np.array([-.01, 0., .045, .1, .145, .2, .22])
    root = np.zeros((len(times), 3))
    full = np.broadcast_to(np.eye(3), (len(times), 22, 3, 3)).copy()
    full[:, 0] = Rotation.from_rotvec([.2, .3, -.1]).as_matrix()
    full[:, 4:6] = Rotation.from_rotvec([[.8, 0., 0.], [.67, 0., 0.]]).as_matrix()
    full[:, 7:9] = Rotation.from_rotvec([-.21, .19, .22]).as_matrix()
    ids = [0, 1, 2, 4, 5, 7, 8]
    compact = full[:, ids].copy()

    def ankles(p, r):
        q = r[:, :1]
        h = q @ r[:, 1:3]
        k = h @ r[:, 3:5]
        offsets = sum((a @ v[..., None])[..., 0] for a, v in zip((q, h, k), mount.bones))
        return (p[:, None] + offsets) * mount.ratio, k @ r[:, 5:7]

    original_position, original_rotation = ankles(root, compact)
    narrow_p = root.copy()
    mount.apply_pelvis_offset(times, root, full, ids[1:])
    mount.apply_pelvis_offset(times, narrow_p, compact, list(range(1, 7)))
    np.testing.assert_allclose(full[:, ids], compact, atol=1.e-13)
    np.testing.assert_array_equal(root, narrow_p)
    np.testing.assert_allclose(ankles(narrow_p, compact)[0], original_position, atol=1.e-12)
    np.testing.assert_allclose(ankles(narrow_p, compact)[1], original_rotation, atol=1.e-12)
    np.testing.assert_array_equal(root[[0, 1, -2, -1]], 0.)
    np.testing.assert_allclose(mount.jump_position_derivative(times[2:5], 1),
                               mount.pelvis_offset(times[2:5], 1) / mount.ratio)
