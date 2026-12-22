import cv2
import numpy as np
import pytest

from rinkspace.metric_scale import estimate_uniform_scale
from rinkspace.rink_bundle import board_surface
from rinkspace.rink_optics import LipProfile, _wall, project_optical
from rinkspace.rink_transfer import (
    align_patches, band, low_fit, pack, refit_transfer, unpack_camera,
)


def test_bidirectional_shift_and_mask():
    rng = np.random.default_rng(12)
    g = cv2.GaussianBlur(rng.normal(120, 35, (185, 192)).astype("f"), (0, 0), 1.4)
    h = cv2.warpAffine(g, np.float32([[1, 0, 1.3], [0, 1, -0.8]]), (192, 185))
    mask = np.ones_like(g)
    mask[:35] = 0
    a, b = (band(img, mask, lower=1) for img in (g, h * 1.25 + 14))
    assert np.isfinite(a).all() and not np.any(a[:35])
    seed = np.array([[78., 81.], [121., 116.]])
    out, check = align_patches(a, b, mask, mask, seed, seed, 54)
    np.testing.assert_allclose(out, seed + [1.3, -.8], atol=.07)
    assert (check[:, 0] > .98).all() and (check[:, 3] < .1).all()
    with pytest.raises(ValueError):
        band(g, mask[:-1])


def test_transfer_replay_and_uniform_scale(tmp_path):
    c = np.array([0., 0., 36., 3.1, .01, -.1, 1060., .04, -.004, 951., 551.,
                  0., .001, -.001, 0., 0.])
    state = np.r_[29.4, 8., 1.17, -.04, -.01, np.zeros(4), -.02, 0.]
    x = np.random.default_rng(2).uniform([-15, -10], [15, 10], (42, 2))
    uv = project_optical(c, x, state[9])
    foot = project_optical(c, board_surface(np.linspace(-77, 77, 40), 0., state, 60.))
    np.testing.assert_allclose(unpack_camera(pack(c)), c)
    gain = estimate_uniform_scale([60., state[0]])
    scaled = c.copy()
    scaled[:3] *= gain
    np.testing.assert_allclose(project_optical(scaled, gain*x, gain*state[9]), uv)
    seed = c.copy()
    seed[:2] += [.02, -.05]
    weights = np.full(len(x), .005)
    sd = np.ones(len(foot))
    args = dict(x=x, uv=uv, foot=foot, shape=state, length=60., sig=weights,
                foot_sig=sd, prior=pack(c), strength=np.ones(13))
    cam, fit = low_fit(seed, **args)
    assert fit.success
    np.testing.assert_allclose(cam, c, atol=1.e-7)
    archive = dict(views=np.array([1033]), frame=np.array([31]), initial=seed[None],
                   shape=state, length=60., xy_0=x, uv_0=uv, foot_0=foot,
                   sig_0=weights, foot_sig_0=sd, prior=pack(c)[None], strength=np.ones((1, 13)),
                   max_iter=50, time_base=[1, 1000], source_sha256='source')
    path = tmp_path / "fit.npz"
    assert refit_transfer(archive, path)["points"] == len(x)
    with np.load(path) as saved:
        np.testing.assert_allclose(saved["c"][0], c, atol=1.e-7)
        assert saved["views"].tolist() == [1033]
        assert saved["time_base"].tolist() == [1, 1000]
    with pytest.raises(ValueError):
        low_fit(seed, **dict(args, sig=-weights))
    with pytest.raises(ValueError):
        refit_transfer(dict(archive, views=np.array([0, 0])), path)


def test_spatial_transfer_replay(tmp_path):
    c = np.array([0., -1., 25., 3., .01, .02, 990., .01, 0., 964., 542.,
                  0., 0., 0., .0025, 0.])
    init = c.copy()
    init[14] = 0.
    state = np.r_[29., 8., 1.2, -.04, -.01, np.zeros(4), -.022, 0.]
    x = np.random.default_rng(8).uniform([-10, -7], [10, 7], (45, 2))
    uv = project_optical(c, x, state[9])
    foot = project_optical(c, board_surface(np.linspace(-74, 74, 40), 0., state, 60.))
    xyz = board_surface(np.linspace(-74, 74, 23), 1., state, 60.)
    target = project_optical(c, xyz)
    factors = np.broadcast_to(np.eye(2)*5., (len(xyz), 2, 2))
    archive = dict(schema="rinkspace.rink_transfer.v2", views=np.array([101]),
                   time_base=[1, 1000], source_sha256="input", length=60., shape=state,
                   initial=init[None], prior=pack(init)[None], strength=np.ones((1, 13)),
                   xy_0=x, uv_0=uv, foot_0=foot, sig_0=np.full(len(x), .001),
                   foot_sig_0=np.full(len(foot), .3), max_iter=70,
                   spatial_counts=np.array([len(xyz)]), aspect_sigma=np.array([.01]),
                   xyz_0=xyz, xyz_uv_0=target, xyz_whitener_0=factors)
    path = tmp_path / "spatial.npz"
    assert refit_transfer(archive, path)["spatial_anchors"] == len(xyz)
    with np.load(path) as saved:
        fitted = saved["c"][0]
        np.testing.assert_allclose(fitted[14], c[14], atol=2.e-5)
        np.testing.assert_allclose(project_optical(fitted, xyz), target, atol=.01)
    for bad in [dict(xyz_0=xyz[:-1]), dict(xyz_whitener_0=factors*0),
                dict(aspect_sigma=np.array([-1.])), dict(xyz_uv_0=target + np.nan)]:
        with pytest.raises(ValueError):
            refit_transfer(dict(archive, **bad), path)


def test_lip_side_derivative_and_contact():
    lip = LipProfile([[-4, 0], [0, .03], [4, 0]], -1)
    state = np.r_[30., 8., 1., -.04, -.01, np.zeros(6)]
    pts = np.array([[1., -15.], [1., -15.], [1., 15.], [5., -15.]])
    kinds = np.array([0, 1, 2, 2])
    d, n, _ = _wall(pts, state, 60., kinds, lip)
    original = _wall(pts, state, 60., kinds)[0]
    np.testing.assert_allclose(original - d, [0., lip.offset(1., -15.), 0., 0.])
    h = np.array([1.e-5, 0.])
    num = (_wall(pts+h, state, 60., kinds, lip)[0] -
           _wall(pts-h, state, 60., kinds, lip)[0]) / (2*h[0])
    np.testing.assert_allclose(n[:, 0], num, atol=1.e-8)
    with pytest.raises(ValueError):
        LipProfile([[-4, .01], [0, .02], [4, 0]], 1)
