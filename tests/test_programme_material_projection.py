from types import SimpleNamespace

import numpy as np

from calibration.program_tracking.body_tracking import programme_motion_overlay as overlay


def test_sensor_rows_at_programme_ends_use_available_motion(monkeypatch):
    class BoundedMotion:
        times = np.array([10., 11., 12.])

        def __call__(self, seconds):
            assert np.all((seconds >= self.times[0]) & (seconds <= self.times[-1]))
            # Two world points fall on the top and bottom sensor rows.
            return np.stack((np.column_stack((seconds, np.zeros(3), np.ones(3))),
                             np.column_stack((seconds, np.full(3, 1079.), np.ones(3)))), axis=1)

    pose = dict(rotation=np.tile(np.eye(3), (3, 1, 1)), centre=np.zeros((3, 3)))
    for key in ('k1', 'k2', 'p1', 'p2', 'cx', 'cy'):
        pose[key] = np.zeros(3)
    pose['fx'] = pose['fy'] = np.ones(3)
    monkeypatch.setattr(overlay, 'camera_nodes', lambda camera: (pose, pose, pose))
    camera = SimpleNamespace(info={'metres_per_scene_unit': 1.},
                             readout_times=lambda frames: np.full(len(frames), .2))
    projected = overlay.project_material(camera, BoundedMotion(), np.arange(3), lambda v: v)
    np.testing.assert_allclose(projected[:, :, 0], [[10., 10.1], [10.9, 11.1], [11.9, 12.]])
