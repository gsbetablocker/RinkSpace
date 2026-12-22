import numpy as np
import cv2
import pytest

from rinkspace.rink_bundle import board_surface, boundary, inverse_jacobian, project, residuals, surface_fit, unproject
from rinkspace.rink_edges import read_board_profiles, contour_support_count
from rinkspace.rink_texture import Patch, _peak, correlate


def camera(x):
    return np.array([x, 0., 30., np.pi, 0., 0., 800., -.07, .03, 944., 572.])


def empty():
    return np.empty((0, 2)), np.empty(0, int), np.empty(0)


def test_native_roundtrip():
    c = camera(3)
    points = np.array([[-21., -15.], [21., 15.], [30., 4.], [3., 0.]])
    z = np.array([0., 1., 1., 0.])
    uv = project(c, points, z)
    assert np.allclose(unproject(c, uv, z), points, atol=1.e-10)
    J = inverse_jacobian(c, uv.tolist(), z)
    assert J.shape == (4, 2, 2)
    assert np.allclose(J[-1], np.diag([30/800, -30/800]))
    # A ray past the first fold of a radial model is ambiguous.
    c[7:9] = [-1., 0.]
    assert np.isnan(unproject(c, [[1880, 572]])).all()
    assert (project(c, [[30., 0.]]) < 0).all()
    c[7:9] = [-2., 1.]
    assert (project(c, [[44., 0.]]) < 0).all()


def test_signed_contact_circle_and_lips():
    sh = np.array([30., 8., 1.2, .04, -.12])
    x = np.array([[22., 15.], [-30.04, 5.], [-22., -14.88], [25., 11.], [0., 14.]])
    d, n = boundary(x, sh, 60., np.array([0, 1, 2, 0, 0]))
    assert np.allclose(d, [0., 0., 0., -3., -1.])
    assert np.allclose(n, [[0, 1], [-1, 0], [0, -1], [.6, .8], [0, 1]])


def test_board_arclength_and_sign():
    shape = [30., 8., 1.2, -.05, -.11]
    p = 4*(22+7)+2*np.pi*8
    s = np.linspace(-p, p, 20001)
    x = board_surface(s, 0, shape, 60)
    assert np.allclose(x[::2500, :2], [[0, 15], [30, 0], [0, -15], [-30, 0]]*2+[[0, 15]])
    assert np.allclose(np.linalg.norm(np.diff(x, axis=0), axis=1), p/10000)
    y = board_surface(s, 1.2, shape, 60, offset=-.05)
    assert np.allclose(boundary(y[:, :2], shape, 60, 1)[0], 0)


def test_fit_restores_rim_height_and_position():
    cams = np.stack([camera(0), camera(1)])
    pts = np.array([[a, b] for a in range(-15, 16, 3) for b in [-15., 15.]])
    rims = [(project(c, pts, 1.2), np.ones(len(pts), int), np.full(len(pts), .25)) for c in cams]
    floor = np.array([[-4., 4.], [3., -5.], [1., 2.], [8., -5.]])
    ties = np.column_stack((np.zeros(4), np.ones(4), project(cams[0], floor),
                            project(cams[1], floor), np.ones(4)*.4))
    sh = np.array([30., 8., .98, 0., 0.])
    cams[1, 0] += .4
    scales = np.zeros(27)
    scales[[2, 16]] = 1.
    opt, C, status = surface_fit(cams, sh, 60., rims, ties, scales)
    assert status.success
    assert abs(opt[2] - 1.2) < .001
    assert abs(C[1, 0] - 1.) < .001
    E, T = residuals(C, opt, 60., rims, ties)
    assert np.max(abs(np.concatenate(E))) < .01
    assert np.max(T) < .01
    ties[0, 0] = 1
    with pytest.raises(ValueError, match="indices"):
        surface_fit(cams, sh, 60., rims, ties, scales)
    assert not len(residuals(cams, sh, 60., [empty(), empty()], [])[1])


def test_subpixel_and_cycle():
    y, x = np.mgrid[-3:4, -3:4]
    p, _, ok = _peak((1-(x+.24)**2-1.5*(y-.31)**2-.3*(x+.24)*(y-.31)).astype('f'))
    assert ok and np.allclose(p, [2.76, 3.31])
    assert not _peak((3*x).astype('f'))[-1]
    ref = np.random.default_rng(21).normal(121, 32, (220, 220)).astype('f')
    other = cv2.warpAffine(ref, np.float32([[1, 0, 3], [0, 1, -2]]), (220, 220))
    valid = np.ones_like(ref, bool)
    patch = Patch((-5, -5, 6, 6), 20)
    c = camera(0.)
    matches = correlate(patch, (ref, valid), (other, valid), c, c, search_m=.4)
    m = matches[matches[:, -1] == 1]
    assert len(m) > 20
    xy = unproject(c, m[:, 2:4])-unproject(c, m[:, :2])
    assert np.allclose(np.median(xy, axis=0), [.15, .10], atol=.004)
    assert not len(correlate(patch, (ref, valid), (ref, ~valid), c, c))


def test_blue_contact_and_mask():
    img = np.full((84, 100, 3), 209, np.uint8)
    img[:40] = [161, 63, 8]
    g = np.array([[22, 38], [42, 39], [72, 41]])
    mask = np.zeros(img.shape[:2], bool)
    mask[:, 70:] = True
    d = read_board_profiles(img, g, np.tile([0., 1.], (3, 1)), 'blue_foot', excluded=mask)
    assert np.array_equal(d['use'], [True, True, False])
    assert np.max(abs(d['uv'][:2, 1]-39.5)) < .15
    assert np.isnan(d['uv'][2]).all()
    assert np.array_equal(contour_support_count([1., 1.1, 8., .9], [1, 1, 1, 0]), [1, 1, 0, 0])
