import numpy as np
import pytest

from rinkspace.rink_bundle import project
from rinkspace.rink_optics import (
    OpticalNetwork, ZoomProfile, adjust_optics, extended, lens_samples, plane_rays, project_optical,
    apparent_print, linearize_optical, update_optical,
)


def camera(x, f):
    return np.array([x, 1., 35., 3.1, -.01, .1, f, -.05, .01, 950., 560.,
                     .006, .001, -.0007, .002, -.0008])


def test_print_depth_is_bounded_by_view_angle_and_surveyed_depth():
    p = np.array([[0., 0., -.025], [2., 0., -.025], [12., 16., -.025], [8., 6., 0.]])
    original = p.copy()
    c = np.array([0., 0., 1.])
    result = apparent_print(c, p, .3)
    np.testing.assert_array_equal(p, original)
    np.testing.assert_array_equal(result[:, :2], p[:, :2])
    np.testing.assert_allclose(result[:, 2], [-.025, -.025, -.015, 0.])
    np.testing.assert_array_equal(apparent_print(4*c, p, .3), p)
    with pytest.raises(ValueError):
        apparent_print(c, -p, .3)


def test_indexed_motion_derivative_including_skew_and_distortion():
    q = np.stack([camera(1., 2100.), camera(3., 5200.), camera(-1., 4300.)])
    q[1, 11] = 0.
    q[2, 7:9] = [-4., 2.]
    i = np.array([1, 0, 1, 2, 2])
    x = np.array([[2., 6., -.02], [8., 10., 1.], [-2., 13., 0.],
                  [32., 6., .1], [0., 2., .5]])
    u, j = linearize_optical(q, i, x)

    def native(d):
        cams = update_optical(q, np.broadcast_to(d, (len(q), 10)))
        return np.vstack([project_optical(cams[k], [p]) for k, p in zip(i, x)])

    np.testing.assert_allclose(u, native(np.zeros(10)), atol=1.e-9)
    assert np.isnan(j[3]).all() and np.isfinite(j[[0, 1, 2, 4]]).all()
    for k, d in enumerate(np.eye(10)*1.e-6):
        np.testing.assert_allclose(j[:, :, k], (native(d)-native(-d))/2.e-6,
                                   rtol=2.e-6, atol=5.e-6)
    with pytest.raises(ValueError):
        linearize_optical(q, i-1, x)


def test_optical_rays_and_derivatives():
    c = camera(2., 1080.)
    p = np.array([[-14., 9.], [3., 1.], [22., -10.]])
    z = np.array([1., -.02, 0.])
    np.testing.assert_allclose(project_optical(extended(c[:11]), p, z), project(c[:11], p, z))
    uv = project_optical(c, p, z)
    xy, A, B, D = plane_rays(c, uv, z, derivatives=True)
    np.testing.assert_allclose(xy, p, atol=1.e-10)
    h = 1.e-6
    for j, v in enumerate(np.eye(16)*h):
        diff = (plane_rays(c+v, uv, z)-plane_rays(c-v, uv, z))/(2*h)
        np.testing.assert_allclose(B[:, :, j], diff, atol=1.e-7)
    for j, v in enumerate(np.eye(2)*h):
        diff = (plane_rays(c, uv+v, z)-plane_rays(c, uv-v, z))/(2*h)
        np.testing.assert_allclose(A[:, :, j], diff, atol=1.e-7)
    diff = (plane_rays(c, uv, z+h)-plane_rays(c, uv, z-h))/(2*h)
    np.testing.assert_allclose(D, diff, atol=1.e-7)
    c[7:9], c[11:] = [-1., 0.], 0.
    assert np.isnan(project_optical(c, [[50., 0.]])).all()
    assert np.isnan(plane_rays(c, [[1900., 560.]])).all()


def test_zoom_variable_projection():
    z = ZoomProfile(range(5), [400., 780.], np.ones(6))
    cams = np.vstack([camera(1., f) for f in [950., 1030., 1320., 1800., 2600.]])
    s = np.r_[np.zeros(11), cams.ravel()]
    r, J = z(s)
    for j in (17, 18, 20, 22, 24):
        h = 1.e-4 if j == 17 else 1.e-6
        dx = np.eye(len(s))[j]*h
        np.testing.assert_allclose(J[:, j], (z(s+dx)[0]-z(s-dx)[0])/(2*h), atol=3.e-6)
    assert r.ndim == 1 and np.isfinite(z.predict(s, 1250)).all()
    assert np.isnan(z.predict(s, [800, 3000])).all()
    model = ZoomProfile(range(5), [380., 620., 880.], np.ones(7))
    c = model.camera_at(s, camera(2., 1510.)[:7])
    np.testing.assert_allclose(lens_samples(c[None], model.radii)[0], model.predict(s, 1510))
    with pytest.raises(ValueError):
        model.camera_at(s, camera(2., 3000.)[:7])
    s[17::16] = 1000.
    with pytest.raises(ValueError):
        z(s)


def test_metric_gradient_width_and_scale():
    c0, c1 = camera(-5., 1200.), camera(8., 999.)
    s = np.r_[30., 8., 1.2, -.03, .01, np.zeros(4), -.02, 0., c0, c1]
    xy = np.array([[-3., 15.], [7., 15.], [13., -15.]])
    rims = [(project_optical(c, xy), np.zeros(3, int), np.full(3, .4)) for c in (c0, c1)]
    pts = np.array([[-8., 7.], [4., 8.], [13., -5.]])
    uv = [project_optical(c, pts, s[9]) for c in (c0, c1)]
    ties = np.column_stack((np.zeros(3), np.ones(3), *uv, np.ones(3)))
    groups = [(np.array([0, 0, 1]), np.array([.5, .5, .25]))]*2
    net = OpticalNetwork(60, rims, ties, rim_groups=groups)
    x = s.copy()
    x[0] -= .1
    scale = np.zeros_like(s)
    scale[0] = 1.
    result, history = adjust_optics(net, x, scale, (s, np.full_like(s, np.inf)))
    assert abs(result[0]-30.) < 1.e-7 and history[-1] < history[0]
    x[11] += .03
    loss, H, g = net.linearize(x)
    assert loss > 0
    np.testing.assert_allclose(H, H.T, atol=1.e-8)
    for k in [0, 9, 11, 13, 14, 17, 19, 22, 24]:
        h = 1.e-7
        v = np.eye(len(s))[k]*h
        numeric = (net.linearize(x+v, normal=False)[0]-net.linearize(x-v, normal=False)[0])/(2*h)
        np.testing.assert_allclose(g[k], numeric, rtol=3.e-5, atol=1.e-4)
    x[:10] *= 1.1
    x[11:].reshape(2, 16)[:, :3] *= 1.1
    larger = OpticalNetwork(66, rims, ties, rim_groups=groups)
    np.testing.assert_allclose(larger.linearize(x)[0], loss, atol=1.e-8)
