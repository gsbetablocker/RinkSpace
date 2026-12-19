"""Registration probes, precision conservation and independent readout witnesses."""
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_panel_blur as blur
from rinkspace.session import ptz_panel_blur as session


def texture():
    # A textured interior between two bright borders.
    a = np.full((184, 146), 61., np.float32)
    a[12:172, 22:124] = 190.
    rng = np.random.default_rng(44)
    a[20:164, 28:118] = np.repeat(np.repeat(rng.choice([40., 189.], (24, 15)), 6, axis=0), 6, axis=1)
    q = np.array([[22., 12.], [124., 12.], [124., 172.], [22., 172.]])
    return cv2.GaussianBlur(a, (3, 3), .8), q


def test_motion_integral_is_centred_and_preserves_intensity():
    image, _ = texture()
    v = np.array([16.4, -3.5])
    np.testing.assert_allclose(blur.smear(image, v), blur.smear(image, -v), atol=1.e-4)
    np.testing.assert_allclose(blur.smear(image, v).sum(), image.sum(), rtol=1.e-6)
    np.testing.assert_allclose(blur.smear(image, v*0), image, atol=1.e-4)


@pytest.mark.parametrize("delta", [-3., 0., 3.])
def test_shear_survives_blur_gain_and_translation(delta):
    image, quad = texture()
    motion = np.array([18., 2.])
    source = blur.smear(image, motion)
    observed = .85*blur.displaced(source, quad, 1.5, -.6, delta)+12.
    for side in (-1, 0, 1):
        p, _, corr, _ = blur.align(source, observed, quad, 17., side)
        assert corr > .99 and abs(p[1]-delta) < .2 and abs(p[0]-1.5) < .15


def test_frame_excluded_from_interior_measurement():
    source, q = texture()
    changed = source.copy()
    changed[:, :38] = 0.
    changed[:, -38:] = 240.
    p, _, corr, _ = blur.align(source, changed, q, 18.)
    assert corr > .999 and abs(p[1]) < .01


def test_replay_respects_mask_and_sign():
    source, q = texture()
    y = np.linspace(30., 155., 17)
    grid = np.c_[y*0+22., y]
    ok = np.arange(len(y)) > 0
    hit = blur.replay_peak(source, grid, y*0., y*0.+.06, 1., ok)
    assert np.isnan(hit[0]) and np.nanmedian(hit) == pytest.approx(-.5, abs=.2)
    assert blur.differential(y, np.where(y < 75., 2., np.nan), 100.) is None


def test_weak_or_masked_chroma_is_not_a_corroboration():
    c = np.full((2, 17, 2, 65), 128, np.uint8)
    safe = np.ones((2, 17), bool)
    assert blur.blue(c, safe, 0, 1, 1.) is None
    safe[0, 3] = False
    c[:, :, 0, :32] = 165
    assert blur.blue(c, safe, 0, 1, 1.) is None


def test_disagreement_cannot_overwrite_a_measured_upright():
    row = dict(status="measured", feature="qr_left", gain=1., texture_cc=.95, left_cc=.96, right_cc=.97,
               texture_test=.1, left_test=.15, right_test=.1, margin_px=1., opposite_px=.9, texture_px=1.,
               colour_px=1.1, raw=5., reference_px=-.5, repeat_error=.25)
    w, reason = blur.precision(row, 1.5)
    assert w == pytest.approx(.1) and reason == "colour"
    assert blur.precision(dict(row, colour_px=None), 1.5)[1] == "opposite"
    assert blur.precision(dict(row, colour_px=-3.), 1.5) == (1., "colour_conflict")
    assert blur.precision(dict(row, texture_test=2.), 1.5) == (1., "probe")
    assert blur.precision(dict(row, texture_px=-5.), 1.5) == (1., "texture_conflict")
    assert blur.precision(dict(row, repeat_error=2.), 1.5) == (1., "reference")
    assert blur.precision(dict(row, colour_px=None, right_test=2.), 1.5) == (1., "weak_colour")
    assert row["raw"] == 5.


def test_synthetic_bias_requires_a_usable_original_fit():
    y = np.linspace(0., 140., 17)
    x = np.full(17, np.nan)
    x[::3] = y[::3]*.06
    assert blur.differential(y, x, 140.) is None
    x[1::3] = y[1::3]*.06
    assert blur.differential(y, x, 140.) == pytest.approx(8.4)


def test_blurred_texture_measures_motion_without_using_frame_gradient():
    source, q = texture()
    velocity = np.array([16., 1.])
    target = blur.displaced(blur.smear(source, velocity*.95), q, 1.5, .25, -2.5)
    data = dict(uv=np.stack([q, q]), lo=np.zeros((2, 2)), y0=source, y1=target,
                velocity=np.stack([velocity*0., velocity]))
    notes, _, _ = blur.register(data, 0, 1)
    assert notes["texture"] == pytest.approx(-2.5, abs=.25)
    assert notes["texture_test"] < .5 and notes["texture_cc"] > .98


def test_only_auxiliary_contrast_scales():
    cuts = SimpleNamespace(part=np.repeat(["left", "qr_left"], 3), j=np.full(6, 4),
                           uv=np.c_[np.zeros(6), np.arange(6)])
    op = sparse.eye(4), np.ones((4, 2)), np.arange(4.)
    records = [dict(feature="qr_left", frame=4, precision=.25)]
    a, d, y = session.discount(op, cuts, records)
    np.testing.assert_allclose(a.diagonal(), [1., .5, 1., 1.])
    np.testing.assert_allclose(d[:, 0], a.diagonal())
    np.testing.assert_allclose(y, [0., .5, 2., 3.])
    np.testing.assert_array_equal(op[2], np.arange(4.))
    with pytest.raises(ValueError, match="duplicate"):
        session.discount(op, cuts, records*2)


def test_reference_elimination_is_per_side_and_scale():
    design = np.arange(10.).reshape(5, 2)
    groups = np.array([1, 1, 1, 2, 2])
    ratios = np.array([1., 1.1, .9, 1., .8])
    shift = np.where(groups == 1, 11., -23.)
    a = session.centred(design, ratios, groups)
    b = session.centred(design+(shift*ratios)[:, None], ratios, groups)
    np.testing.assert_allclose(a, b, atol=1.e-12)


def test_timing_and_model_slots_do_not_change_the_working_camera():
    @dataclass
    class Camera:
        ctrl: np.ndarray
        rig: np.ndarray
    c = Camera(np.ones((3, 3)), np.zeros(40))
    fits = {key:{"response":np.ones((3, 3, 11))} for key in session.VERSIONS}
    solutions = {key:{"ptz":np.zeros(10), "split":np.ones(10)*i} for i,key in enumerate(session.VERSIONS)}
    cameras, delta = session.comparison(c, c, fits, solutions, 15.)
    assert c.rig[37] == 0. and cameras[4].rig[37] == 0. and cameras[-1].rig[37] == .015
    assert np.all(cameras[3].ctrl == 2.) and np.all(cameras[-1].ctrl == 32.)
    assert np.all(list(delta.values())[-1] == 3.)
    assert list(session.named(delta)) == list(session.COLUMNS)
