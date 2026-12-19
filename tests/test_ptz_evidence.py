"""Portable tests for the evidence path. No event-specific assets are needed."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review.ptz_materials import (DIRECTIONS, OFFSETS, SIGN, collect, crossing_positions,
                                            fit_diameters, houses, readers)
from rinkspace.review.ptz_mounts import line_pair, measure_change, rank_seeds
from rinkspace.review.ptz_evidence_report import robust_circles, screen_decision
from rinkspace.review.ptz_audit import save_json
from rinkspace.session.ptz_experiment import save_arrays


def test_reject_nonconcentric_material_metadata():
    f = SimpleNamespace(paths={s:dict(kind=1, label="ring:"+s, parameters=[0, 0, 0, j+1])
                               for j,s in enumerate(("center", "inner", "middle", "outer"))})
    names, layout = houses(f)
    assert names == ["ring"]
    np.testing.assert_allclose(layout[0], [0, 0, 0, 1, 2, 3, 4])
    f.paths["outer"]["parameters"][0] = .05
    with pytest.raises(ValueError, match="concentric"):
        houses(f)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_fractional_levels_give_correct_order_for_either_polarity(sign):
    r = np.arange(-24, 25)
    y = 150.+sign*22/(1+np.exp(-(r-2.3)/2))
    v = crossing_positions(y[None], np.array([sign]), np.ones(1), 7.)[0]
    assert v[0] < v[1] < v[2]
    assert v[1] == pytest.approx(2.3, abs=.05)
    assert v[3] == pytest.approx(2.3, abs=.15)


def test_flat_multiple_and_wrong_polarity_do_not_create_a_boundary():
    r = np.arange(-24, 25)
    s = np.where(r > 0, 184., 153.)
    y = np.array([s*0, -s, np.where((r > -12) & (r < -5), 184., s), s])
    v = crossing_positions(y, np.ones(4), np.ones(4), 7.)
    assert np.isnan(v[:3, 1]).all()
    assert np.isfinite(v[3, 1])


def test_radii_channels_cannot_substitute_luma_for_chroma():
    signal = np.full((1, 4, 2, 49, 3), 128.)
    signal[0, :, :, :, 0] = (145.+SIGN[:, None]*24/(1+np.exp(-OFFSETS/1.5)))[:, None]
    flags = np.zeros((1, 4, 2), np.uint8)
    flags[0, :, 1] = 2
    v = readers(signal, flags)
    assert np.isnan(v[0, :, 1]).all()
    assert np.isnan(v[0, :, 0, 5]).all()
    np.testing.assert_allclose(v[0, :, 0, 1], 0., atol=.02)


def test_derived_ray_flags_preserve_occluded_and_outside_samples():
    uv = np.zeros((1, 3, 49, 2), np.float32)
    uv[:, :, :, 0] = np.linspace(10, 70, 49)
    uv[0, :, :, 1] = np.array([15, 30, 60])[:, None]
    uv[0, 2, 0, 0] = 0
    data, flags, _ = collect([np.ones((80, 80), np.uint8)]*3, [(35, 29, 45, 32)],
                             uv, np.zeros((1, 3, 49)))
    assert data.shape == (1, 3, 49, 3)
    np.testing.assert_array_equal(flags, [[0, 2, 1]])


def test_opposing_diameters_separate_real_radius_from_centre():
    centre = np.array([6., -8.])
    along = DIRECTIONS[:, :2]@centre
    measured = along+np.sqrt(63.**2-centre@centre+along**2)
    result, n = fit_diameters((measured-66.)[None], np.array([66.]), DIRECTIONS)
    np.testing.assert_allclose(result[0], [6., -8., -3., 0.], atol=1.e-9)
    assert n[0] == 24


def test_opposite_support_must_span_two_directions():
    d = np.full((2, 48), np.nan)
    d[0, :24] = 2.
    d[1, :5] = d[1, 24:29] = 1.
    fit, n = fit_diameters(d, np.array([50., 50.]), DIRECTIONS)
    np.testing.assert_array_equal(n, [0, 5])
    assert np.isnan(fit).all()


def test_ice_circle_recomputed_after_changing_camera():
    x = DIRECTIONS[:, :2]*51.7+[3., -4.5]
    missing = x.copy()
    missing[9:] = np.nan
    result = robust_circles(np.stack([x, missing]))
    np.testing.assert_allclose(result[0], [3., -4.5, 51.7], atol=1e-7)
    assert np.isnan(result[1]).all()


def test_crossing_requires_brackets_and_clear_intersection_angle():
    t = np.linspace(-50, 50, 9)
    a = np.c_[t, 0*t]+[500, 300]
    b = np.c_[t*.3, t]+[500, 300]
    np.testing.assert_allclose(line_pair(a, b)[0], [500, 300])
    assert line_pair(a, b[4:]) is None
    assert line_pair(a, a+[0, 1]) is None
    assert line_pair(a[:3], b) is None


def test_crossing_keeps_source_indexes_after_rejection():
    a = np.c_[np.linspace(-70, 70, 11), np.zeros(11)]
    a[5, 1] = 16.
    b = np.c_[np.zeros(11), np.linspace(-70, 70, 11)]
    uv, i, j = line_pair(a, b)
    np.testing.assert_allclose(uv, 0, atol=1e-10)
    assert 5 not in i and 5 in j


def test_no_frames_cannot_be_a_passing_score():
    a = measure_change(np.array([np.nan]), np.array([4.]), 1.)
    assert a["lost"] == 1 and a["risk"] is None
    group = dict(near_n=80, far_n=70, fixed_n=0, inferred_n=0, lost=0, failure=False, worst=0)
    assert "support" in screen_decision(group)
    group.update(inferred_n=12)
    assert screen_decision(group) == ["no_direct_ice"]
    group.update(fixed_n=2)
    assert not screen_decision(group)


def test_persistent_and_single_frame_peak_both_count():
    b = np.full(1000, 2.)
    x = b.copy()
    x[40:46] += 5.
    assert measure_change(x, b, 1.)["risk"] == 5.
    x[42] = np.nan
    brief = measure_change(x, b, 1.)
    assert brief["sustained"] == 0 and brief["lost"] == 1
    x[801] += 300.
    assert measure_change(x, b, 1.)["risk"] == 30.


def test_minimax_rejects_dropped_observations_and_keeps_a_single_seed_per_installation(tmp_path):
    from rinkspace.review.ptz_mounts import SCALES
    items = []
    for j in range(2):
        dest = tmp_path/f"shot{j}"
        dest.mkdir()
        w = dict(epoch="session", mount="side", programme="p", shot=dest.name, tb=[1, 1000])
        x = np.ones((4, 20))
        x[1, 5:11] += 10 if j else 0
        x[2] += .5
        x[3, 0] = np.nan
        save_arrays(dest/"seeds.npz", names=["baseline", "old", "balanced", "missing"],
                    pts=np.arange(20), **dict.fromkeys(SCALES, x))
        save_json(dest/"screen.json", dict(failures={}))
        items.append((w, None, None, dest))
    selected = rank_seeds(items, tmp_path)
    assert len(selected) == 1 and selected[0]["candidate"] == "balanced"
