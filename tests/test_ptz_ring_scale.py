"""Image evidence and physical replay safeguards for same-column ring measurements."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_ring_scale as image
from rinkspace.session import ptz_ring_scale as scale


def test_four_edges_separate_translation_diameter_and_print_width():
    y = np.array([[5., 5., 5., 5.], [-2., -2., 2., 2.], [-1., 1., -1., 1.]])
    np.testing.assert_allclose(scale.contrasts(y),
                               [[5., 0., 0., 0., 0.], [0., 4., 4., 4., 0.], [0., 0., 2., -2., 2.]])


def test_line_pairs_must_share_column_and_differ_in_identity():
    z = dict(line=np.array([0, 0, 0, 0, 1, 1, 2]), pid=np.array([3, 2, 7, 5, 3, 3, 5]),
             line_y=np.array([405., 200., 415., 140., 500., 100., 900.]))
    ix, iy = scale.pairs(z, np.arange(7) != 3, 55.)
    assert set(zip(ix, iy)) == {(1, 0), (1, 2)}
    x, y = scale.pairs(z, np.zeros(7, bool), 55.)
    assert not len(x) and not len(y)


def test_line_scale_retains_extrapolation_and_sign():
    y = np.array([400., 700.])
    offset, slope, fraction = scale.estimate(y, np.array([500., 500.]), np.array([900., 900.]),
                                             np.array([2., 2.]), np.array([-6., -6.]))
    np.testing.assert_allclose(offset, [4., -2.])
    np.testing.assert_allclose(slope, [-.02, -.02])
    np.testing.assert_allclose(fraction, [-.25, .5])
    with pytest.raises(ValueError):
        scale.estimate(y, y, y, y, y)


def test_dark_trough_moving_onto_another_path_is_vetoed():
    z = dict(score=np.array([[10.8, 5., 9.], [.3, 5., 9.], [.3, 1., 7.]]),
             line_ok=np.ones(3, bool), line_rival=np.array([11.5, 11.5, np.inf]))
    seed, valid = scale.line_mask(z)
    assert seed.tolist() == [True, True, False]
    assert valid.tolist() == [False, True, False]


def test_profile_rejects_hud_border_and_missing_mask():
    y = np.full((1080, 1920), 145, np.uint8)
    x = np.array([3., 100., 300., 400.])
    args = (x, np.array([200., 180., 190., 1073.]), np.zeros(4), 44)
    mask, raw = image.profiles(y, [[110., 130., 120., 220.]], *args)
    assert mask.tolist() == [False, False, True, False]
    assert np.all(raw[2] == 145) and not raw[~mask].any()
    assert not image.profiles(y, None, *args)[0].any()


def test_profile_derivative_including_blur_and_slope():
    p = np.array([[-5., 9., 1.35, 173., .05, 12.], [-8., 8., 2.6, 163., -.09, 18.]])
    x = np.arange(-25, 26)
    _, jac = scale.optical(p, x)
    for i, delta in enumerate(np.eye(p.shape[1])*1.e-5):
        a, b = [scale.optical(p+d, x)[0] for d in (delta, -delta)]
        np.testing.assert_allclose(jac[:, :, i], (a-b)*.5e5, atol=4.e-8)


def test_blur_recovered_without_attraction_to_old_point():
    x = np.arange(-image.HALF, image.HALF+1)
    params = np.array([[1.5, 13.5, 1.7, 172., .03, 16.], [-9., 6., 2., 173., -.04, 20.]])
    light = scale.optical(params, x)[0]
    raw = np.repeat(light[:, None], 3, axis=1)
    r = scale.fit_strip(raw, np.array([[-6., 6.], [-8., 8.]]), np.full(2, 20.))
    assert (r[:, 1] == 1).all()
    np.testing.assert_allclose(r[:, 4:7], params[:, :3], atol=1.e-4)
    raw[1, [0, 2]] = 155.
    assert not scale.peaks(raw, params[:, :2])[1][1]


def test_different_signed_offsets_on_both_halves_and_weak_data():
    x = np.arange(-image.HALF, image.HALF+1)
    p = np.array([[1., 13., 1.7, 172., .03, 16.], [-6., 10., 2., 173., -.04, 20.]])
    raw = np.repeat(scale.optical(p, x)[0][:, None], 3, axis=1)
    z = dict(edge=np.tile([300., 312., 354., 370.], (3, 1)), safe=np.array([[1, 1], [0, 1], [1, 1]], bool),
             raw=np.stack([raw, raw, raw*0.+144.]), inner=np.full((3, 2), np.nan))
    d = scale.bands(z)
    assert scale.accepted(z, d).tolist() == [True, False, False]
    np.testing.assert_allclose(d["fit"][0], [7., 7., 2., 2.], atol=1.e-4)
    assert np.isnan(d["fit"][1, :2]).all()


def test_seam_and_tangent_in_fixed_column_reprojection():
    def at(key, station):
        assert np.all((station >= 0.) & (station < 1.))
        t = station*2.*np.pi
        return np.c_[np.sin(t), np.cos(t), t*0], 2.*np.pi*np.c_[np.cos(t), -np.sin(t), t*0]

    def project(core, j, xyz, jac):
        matrix = np.array([[100., 0., 0.], [0., 10., 0.]])
        return dict(status=j*0, uv=xyz@matrix.T, jacobian_xyz=np.tile(matrix, (len(j), 1, 1)))

    j = np.zeros(3, int)
    g = NS(at=at, keys=["ring"], core=None)
    y = scale.circle_intersections(g, NS(project=project), j, np.array([1., -1., 100.]), j,
                                   np.array([.999, .001, .25]))
    np.testing.assert_allclose(y[:2], 10.*np.sqrt(1.-.01**2), atol=1.e-5)
    assert np.isnan(y[2])


def test_fixed_points_keep_both_axes_and_sliding_points_use_normal():
    delta = np.array([[1., 2.], [-3., 4.]])
    jac = np.arange(12).reshape(2, 2, 3)
    y, a, w = scale.normal_rows(delta, jac, np.tile([0., 1.], (2, 1)),
                                np.array([False, True]), np.array([.2, .5]))
    np.testing.assert_allclose(y, [2., -3., 4.])
    np.testing.assert_allclose(a, jac.reshape(-1, 3)[1:])
    np.testing.assert_allclose(w, [.2, .5, .5])


def test_summary_does_not_upweight_a_dense_frame():
    z = scale.summarise(np.array([0, 0, 0, 1, 2]), y=np.array([7., 8., 9., -2., -3.]))
    assert z["frames"] == 3 and z["n"] == 5 and z["y"] == -2. and z["y_abs"] == 3.


def test_mirrored_columns_are_paired_only_within_a_native_exposure():
    frame = np.array([2, 2, 3, 4, 4, 4, 4])
    fraction = np.array([-.4, .4, -.4, .4, -.5, .5, 0.])
    valid = np.ones(len(frame), bool)
    valid[4] = False
    assert scale.symmetric_columns(frame, fraction, valid).tolist() == [[0, 1]]
    assert scale.symmetric_columns(frame, fraction, ~valid).shape == (0, 2)


def test_replay_checks_worst_family_and_profile_even_if_pooled_error_decreases():
    material = [dict(name="a", group="all", selected_p95=5., half_p95=4.),
                dict(name="a", group="outer", selected_p95=3., half_p95=3.25),
                dict(name="a", group="middle", selected_p95=3., half_p95=3.4)]
    rows = [dict(name="a", trial=mode, lost=0, mid_p95=p, span_p95=2.)
            for mode, p in (("selected", 1.), ("half", 1.3))]
    result, = scale.regressions(material, rows, ["selected", "half"], .25)
    assert result["shot_up"] == result["shot_over"] == 0
    assert result["family_over"] == result["profile_over"] == 1
    assert result["family_measure"] == "middle" and result["profile_measure"] == "mid_p95"
    with pytest.raises(ValueError):
        list(scale.regressions(material, rows[:1], ["selected", "half"], .25))


def test_blue_control_must_have_luminance_and_chroma_evidence():
    light = np.full((1080, 1920), 172, np.uint8)
    u = np.full((540, 960), 128, np.uint8)
    v = u.copy()
    light[:600] -= 16
    p = ([], np.array([650.]), np.array([595.]), np.array([0.]))
    assert image.colour((light, u, v), *p)[0, 3] == 0
    u[:300] += 9
    result = image.colour((light, u, v), *p)[0]
    assert result[3] == 1 and abs(result[0]-4.5) < .6
