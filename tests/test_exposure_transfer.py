"""Synthetic checks for feature transfer in native pixels."""
import numpy as np

from rinkspace.exposure_transfer import (
    angles, camera_series, integrate_motion, look, motion_step, rays, static_mask,
)
from rinkspace.rink_optics import project_optical


def _camera(p):
    q = np.zeros(16)
    q[:3] = [.3, 18., 3.]
    q[3:6] = look([p[0], p[1], .003])
    q[6:11] = [np.exp(p[2]), .23, -.08, 960., 540.]
    q[12:16] = [.002, -.003, .001, .0002]
    return q


def _scene():
    p = np.array([[-.13, .13, np.log(4312.)], [-.127, .131, np.log(4300.)],
                  [-.128, .128, np.log(4307.)]])
    q = np.stack([_camera(row) for row in p])
    xy = np.array(np.meshgrid(np.linspace(70, 1850, 10), np.linspace(100, 980, 8))).reshape(2, -1).T
    xyz = q[0, :3] + 18*rays(q[0], xy)
    uv = np.stack([project_optical(k, xyz) for k in q])
    return p, q, uv, xyz


def test_axes_and_distorted_rays():
    p, q, uv, xyz = _scene()
    np.testing.assert_allclose(angles(q)[:, :2], p[:, :2], atol=1e-12)
    for v, pts in zip(q, uv):
        # Optical depth along the new axis changes when the camera pans.
        directions = rays(v, pts)
        depth = ((xyz-v[:3])*directions).sum(1) / (directions**2).sum(1)
        np.testing.assert_allclose(v[:3]+depth[:, None]*directions, xyz, atol=1e-7)
    mask = static_mask((40, 40), [10, 10, 20, 22], [(1, 4, 6, 8)], padding=1)
    assert mask[9, 12] == 0 and mask[5, 4] == 0 and mask[2, 3] == 255


def test_flow_walk_uses_both_sides_of_anchor():
    p, q, uv, xyz = _scene()
    n = uv.shape[1]
    flow = np.vstack([np.c_[np.full(n, i), uv[i], uv[i+1], np.zeros((n, 2))] for i in range(2)])
    flow[5, 3:5] += 900.
    pred, support = integrate_motion(flow, np.array([80, 81, 83]), p[1], 1, _camera)
    projected = np.stack([project_optical(_camera(row), xyz) for row in pred])
    assert np.max(np.linalg.norm(projected-uv, axis=2)) < .1
    assert np.all(support[:, 0] >= n-1)
    fallback = np.arange(4.)
    result, count, residual = motion_step(q[0], flow[:4, 1:], fallback)
    assert count == 0 and np.isnan(residual)
    np.testing.assert_equal(result, fallback)


def test_camera_series_reduces_native_pixel_error():
    p, q, uv, xyz = _scene()
    seed = np.stack([_camera(row + [.0006, -.0003, .001]) for row in p])
    ties = np.vstack([np.c_[np.full(len(xyz), i), pts, xyz, np.zeros((len(xyz), 3)),
                             np.full(len(xyz), i)] for i, pts in enumerate(uv)])
    result, _ = camera_series(seed, ties, np.empty((0, 11)), np.full(len(p)-1, 80))
    adjusted = np.stack([project_optical(cam, xyz) for cam in result])
    assert np.max(np.abs(adjusted-uv)) < .05



def test_grid_fit_uses_relative_flow_and_shared_mount():
    from rinkspace.exposure_transfer import refine_grid

    p, q, uv, xyz = _scene()
    n = len(xyz)
    seed = np.stack([_camera(row + [delta, -.0008, .001])
                     for row, delta in zip(p, [.001, -.001, .001])])
    points = np.vstack([np.c_[np.full(n, i), uv[i], xyz, np.ones(n)] for i in (0, 2)])
    normals = np.c_[np.ones(n), uv[1], xyz, np.zeros(n), np.ones((n, 2))]
    flow = np.vstack([np.c_[np.full(n, i), uv[i], uv[i+1], xyz, np.ones(n)]
                      for i in (0, 1)])
    flow[0, 3:5] += 100.
    isolated, _ = refine_grid(seed, points, normals, flow[:0], mount='locked')
    result, delta = refine_grid(seed, points, normals, flow, mount='locked')
    prediction = np.stack([project_optical(cam, xyz) for cam in result])
    # The central exposure has only vertical normals, so its horizontal
    # correction must come from the displacements to both neighbours.
    before = project_optical(isolated[1], xyz)[:, 0] - uv[1, :, 0]
    assert np.median(np.abs(before)) > 5.
    assert np.median(np.abs(prediction[1] - uv[1])) < .1
    assert np.max(np.abs(prediction - uv)) < .2
    np.testing.assert_allclose(np.diff(delta[:, 5:], axis=0), 0., atol=1e-10)


def test_grid_fit_rejects_flow_beyond_last_exposure():
    from rinkspace.exposure_transfer import refine_grid

    _, q, _, _ = _scene()
    flow = np.ones((1, 9))
    flow[0, 0] = len(q)-1
    with np.testing.assert_raises(ValueError):
        refine_grid(q, np.empty((0, 7)), np.empty((0, 9)), flow)



def test_triangulation_needs_distinct_centres_and_recovers_native_control():
    from rinkspace.exposure_transfer import triangulate_control

    _, q, _, xyz = _scene()
    target = xyz[45]

    def observe(cameras):
        points = np.vstack([project_optical(c, target[None]) for c in cameras])
        return np.c_[np.arange(len(cameras)), points, np.ones(len(cameras))]

    with np.testing.assert_raises(ValueError):
        triangulate_control(q, observe(q), target)
    q[0, 0] -= 2.
    q[2, 0] += 2.
    start = target + [.45, -.7, .18]
    point, err, angle = triangulate_control(q, observe(q), start)
    np.testing.assert_allclose(point, target, atol=1.e-7)
    np.testing.assert_allclose(err, 0., atol=1.e-6)
    assert 10. < angle < 20.
    invalid = observe(q)
    invalid[0, 0] = .5
    with np.testing.assert_raises(ValueError):
        triangulate_control(q, invalid, target)


def test_disjoint_grid_shots_share_centre_but_not_temporal_constraints():
    from rinkspace.exposure_transfer import refine_grid

    p, q, uv, xyz = _scene()
    seed = q.copy()
    seed[1] = _camera(p[1] + [.001, -.0005, .001])
    count = len(xyz)
    anchors = np.c_[np.zeros(count), uv[0], xyz, np.ones(count)]
    pairs = np.c_[np.zeros(count), np.ones(count), uv[0], uv[1], np.ones(count)]
    empty = np.empty((0, 9))
    result, delta = refine_grid(seed, anchors, empty, empty, mount='locked',
                                breaks=[2], bearing_pairs=pairs)
    np.testing.assert_allclose(delta[2, :5], 0., atol=1.e-11)
    np.testing.assert_allclose(np.diff(result[:, :3], axis=0), 0., atol=1.e-12)
    assert np.median(np.linalg.norm(project_optical(result[1], xyz)-uv[1], axis=1)) < .1
    with np.testing.assert_raises_regex(ValueError, 'Bearing pair crosses'):
        refine_grid(seed, anchors, empty, empty, breaks=[1], bearing_pairs=pairs)
    flow = np.c_[np.ones(count), uv[1], uv[2], xyz, np.ones(count)]
    with np.testing.assert_raises_regex(ValueError, 'Flow crosses'):
        refine_grid(seed, anchors, empty, flow, breaks=[2])



def test_control_network_fixes_survey_and_adjusts_only_mounted_cameras():
    from rinkspace.exposure_transfer import refine_control_network

    _, q, _, xyz = _scene()
    points = xyz[::4]
    survey = q.copy()
    survey[0, 0] -= 2.
    survey[2, 0] += 2.
    truth = np.vstack([survey, q[:2]])
    count = len(points)
    readings = np.vstack([
        np.c_[np.arange(count), np.full(count, k), project_optical(c, points),
              np.full(count, 1. if k < 3 else .05), np.ones(count)]
        for k, c in enumerate(truth)])
    initial = truth.copy()
    initial[3:, 9] += 1.8
    mount = dict(indices=np.arange(3, 5), seed=initial[3:], mount='locked',
                 points=np.empty((0, 7)), normals=np.empty((0, 9)), flow=np.empty((0, 9)))
    cameras, coords, angles_deg, states = refine_control_network(
        initial, points + [.1, -.2, .03], readings, [mount])
    np.testing.assert_array_equal(cameras[:3], survey)
    assert len(states) == 1 and min(angles_deg) > 8.
    assert np.max(abs(coords - points)) < .002
    for i in (3, 4):
        residual = project_optical(cameras[i], points) - project_optical(truth[i], points)
        assert np.max(abs(residual)) < .06
    with np.testing.assert_raises_regex(ValueError, 'overlapping'):
        refine_control_network(initial, points, readings, [mount, mount])

