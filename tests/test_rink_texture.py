import cv2
import numpy as np
import pytest

from rinkspace.rink_optics import extended
from rinkspace.rink_texture import (
    DETAIL_WINDOW, PARTIAL_WINDOW, TextureWindow, register_artwork, remeasure_pairs,
)


def test_register_non_square_artwork_pixels():
    mask = np.zeros((160, 80), np.float32)
    cv2.ellipse(mask, (29, 70), (20, 42), 10, 0, 340, 1., 6)
    cv2.rectangle(mask, (49, 80), (68, 117), 1., -1)
    dst = np.zeros((180, 260), np.float32)
    dst[41:121, 51:211] = cv2.resize(mask, (160, 80), interpolation=cv2.INTER_AREA)
    mat, score = register_artwork(dst, mask, (49, 42, 209, 122))
    xy = np.array([[29., 70., 1.], [55., 104., 1.]])
    assert score > .97
    np.testing.assert_allclose(xy @ mat[:2].T, (xy[:, :2] + .5)*[2., .5]+[50.5, 40.5], atol=.3)
    with pytest.raises(ValueError):
        register_artwork(dst, mask, (1, 10, 100, 95))
    with pytest.raises(ValueError):
        register_artwork(dst, mask*0, (49, 42, 209, 122))


def images():
    img = np.random.default_rng(37).normal(110, 65, (300, 400)).astype('f')
    img = cv2.GaussianBlur(img, (5, 5), .95)
    cam = np.array([0., 0., 25., np.pi, 0., 0., 700., 0., 0., 199., 149.])
    offset = np.array([2.35, -1.44])
    other = cv2.warpAffine(img, np.column_stack((np.eye(2), offset)), (400, 300),
                           flags=cv2.INTER_CUBIC)
    return img, .82*other+15, cam, offset


@pytest.mark.parametrize('window', [TextureWindow(), DETAIL_WINDOW, PARTIAL_WINDOW])
def test_remeasure_follows_native_texture(window):
    first, second, cam, shift = images()
    a = np.array([[170., 135.], [205., 128.], [181., 150.], [260., 168.]])
    # The image moves despite equal cameras. Start from deliberately mismatched seeds.
    seeds = np.column_stack((a, a + [1., -.5]))
    measured = remeasure_pairs(first, second, cam, cam, seeds, window=window, batch_size=2)
    assert measured.accepted.all()
    np.testing.assert_array_equal(measured.uv[:, :2], a)
    assert np.max(abs(measured.uv[:, 2:]-a-shift)) < .16
    assert np.max(measured.cycle_px) < .12
    assert np.min(measured.ncc) > .96
    reverse = remeasure_pairs(second, first, extended(cam), extended(cam),
                              np.column_stack((a+shift, a)), z=-.025, window=window)
    assert reverse.accepted.all()
    assert np.max(abs(reverse.uv[:, 2:]-a)) < .16


def test_visibility_and_rejections_keep_all_rows():
    first, second, cam, _ = images()
    uv = np.array([[2., 4., 3., 5.], [140., 100., 140., 100.],
                   [200., 150., 200., 150.]])
    read = remeasure_pairs(first, second, cam, cam, uv, allowed=[True, False, True])
    assert list(read.status) == ['truncated', 'occlusion', 'ok']
    flat = np.full(first.shape, 189, np.uint8)
    bad = remeasure_pairs(flat, flat, cam, cam, uv)
    assert not bad.accepted.any()
    assert bad.uv.shape == (3, 4)
    assert not len(remeasure_pairs(flat, flat, cam, cam, uv[:0]).uv)


def test_remeasure_input_validation():
    a, b, c, _ = images()
    with pytest.raises(ValueError, match='UV'):
        remeasure_pairs(a, b, c, c, np.ones((4, 3)))
    with pytest.raises(ValueError, match='visibility'):
        remeasure_pairs(a, b, c, c, np.ones((1, 4)), allowed=[True, False])
    with pytest.raises(ValueError, match='single-channel'):
        remeasure_pairs(np.zeros((12, 15, 3), np.uint8), b, c, c, np.ones((1, 4)))
    with pytest.raises(ValueError, match='window'):
        TextureWindow(step=0)
