"""Motion sensitivity, correlated reference errors and raw panel identity."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

from rinkspace.review import ptz_panel_motion as image
from rinkspace.session import ptz_panel_motion as fit


def test_blur_preserves_independent_translations_and_tilt():
    x = np.arange(-32., 33.)
    raw = np.where(x < 0, 165., 36.)
    src = np.tile(raw, (17, 1))
    shift = np.r_[np.full(7, -2.), np.zeros(3), np.full(7, 3.)]
    target = uniform_filter1d(np.stack([np.interp(x-d, x, raw) for d in shift]), 23, axis=1)
    target[[1, 2, 14, 15]] = 235.
    left = image.match(src, target, 1.)
    right = image.match(201.-src, 201.-target, 1.)
    assert left.trusted() and right.trusted()
    np.testing.assert_allclose(left.motion, [-2., 3.], atol=.1)
    assert left.width[0] == pytest.approx(23., abs=.2)
    res = image.pair_results(left, right)
    assert res["expand"] == pytest.approx(6., abs=.1)
    assert res["shrink"] == pytest.approx(-6., abs=.1)
    assert res["fractional"] == pytest.approx(5.75, abs=.1)
    assert res["translate"] == pytest.approx(3., abs=.1)


def test_rejected_profile_does_not_become_a_zero_shift():
    src = np.full((17, 65), 120.)
    assert not image.match(src, src, 1.).trusted()
    src[:, 32:] = 17.
    clipped = np.copy(src)
    clipped[:, :46] = 120.
    assert not image.match(src, clipped, 1.).trusted()
    with pytest.raises(ValueError):
        image.match(src, src, .5)


def test_signed_midpoint_requires_intervening_region_free_of_strokes():
    raw = np.full((2, 17, 65), 40., dtype=float)
    raw[:, :, 35:] = 180.
    raw[1, :, 40:45] = 92.
    np.testing.assert_allclose(image.midpoint(raw, 1)[0], [2.5, 2.5])
    np.testing.assert_allclose(image.midpoint(raw[:, :, ::-1], -1)[0], [-2.5, -2.5])
    assert np.isnan(image.midpoint(raw, 1)[1]).all()


def test_repeated_references_do_not_multiply_precision_or_mix_sides():
    links = [SimpleNamespace(part=k, reference=j, ratio=r)
             for k, j, r in [("left", 3, .8), ("right", 3, 1.), ("left", 3, 1.2), ("left", 4, 1.1)]]
    M, W = fit.relative_matrix(links)
    r = np.array([link.ratio for link in links])
    test = np.c_[r, -2*r, np.ones(4), np.full(4, -2.)]
    np.testing.assert_allclose(M@test.ravel(), 0.)
    cov = np.eye(4)+np.diag(r**2)
    cov[0, 2] = cov[2, 0] = r[0]*r[2]
    np.testing.assert_allclose(W@np.kron(cov, np.eye(2))@W.T, np.eye(8), atol=1.e-12)


def test_opposite_needs_blue_saturation_and_correct_order():
    a = np.full((3, 3, 65), 128., float)
    a[:, 0] = 170.
    a[:, 0, 32:44] = 45.
    a[[0, 2], 1, 32:44] = 150.
    a[2, 0] = 220.-a[2, 0]
    found, *_ = image.opposite(a, np.full(3, 12.))
    assert found.tolist() == [True, False, False]


def test_material_repeats_must_be_visible_distinct_and_from_same_batch(monkeypatch):
    y = np.full((92, 128), 180, np.uint8)
    y[:, 48:60] = 35
    u = np.full((46, 64), 128, np.uint8)
    u[:, 24:30] = 150
    chroma = np.full_like(u, 128)
    monkeypatch.setattr(image, "frames", lambda w, pts: [(0, (y, u, chroma), True)])
    monkeypatch.setattr(image.panel.edges, "mask_data", lambda v: None)
    monkeypatch.setattr(image.panel.edges, "occlusions", lambda *args: [(45, 74, 54, 85)])
    rows = [dict(x=48., y=h, frame=0, model_x=60., alternative=.5, batch=batch, locked=1)
            for h, batch in [(10, "current"), (25, "current"), (50, "archive"),
                             (52, "archive"), (79, "archive")]]
    image.inspect_rows(SimpleNamespace(w={}), SimpleNamespace(pts=np.array([123])), rows)
    assert [r["identity"] for r in rows] == ["outer_left", "outer_left", "single", "single", "masked"]
    assert all(r["locked"] == 1 and r["x"] == 48. for r in rows)


def test_secondary_sections_count_once_and_do_not_create_a_midpoint():
    data = {key:np.array([np.nan]) for key in fit.LEDGER}
    data.update(frame=np.array([1]), pid=np.array([7]), pts=np.array([512]), panel=np.array(["P"]),
                side=np.array(["left"]), reason=np.array(["no_anchor"]))
    view = SimpleNamespace(name="shot", pg="p", mount="m")
    row = dict(pts=512, path=7, panel="P", side="left", reason="accepted", reference=256, speed=32.,
               gradient=-1., profile=.2, fractional_ok=1, fractional=.02)
    z = fit.combine(view, data, [row])
    first = next(fit.side_summary(z))
    assert first["n"] == first["checked"] == first["segmented"] == 1
    assert first["paired"] == first["verified"] == 0
    assert data["reason"][0] == "no_anchor"
    with pytest.raises(ValueError, match="bad short edge"):
        fit.combine(view, data, [row, row])


def test_raw_cross_check_never_extrapolates_or_crosses_sides_and_exposures():
    inputs = [dict(pts=pt, feature=k, x=x, y=y, batch="current", row=i)
              for i, (pt, k, x, y) in enumerate([(1, "left", 20., 4.), (1, "left", 24., 16.),
                                                  (1, "right", 22., 11.), (2, "left", 22., 9.)])]
    older = [dict(pts=1, feature="left", batch="archive", x=10., y=y, direct=-12., chroma=a)
             for y, a in [(10., -12.3), (19., 1.5)]]
    fit.cross_check(inputs+older)
    a, b = older
    assert (a["before"], a["after"], a["current"]) == (0, 1, -12.)
    assert a["agree"] and a["displaced"]
    assert not b["agree"] and "displaced" not in b and "current" not in b


def test_signed_seed_distance_accounts_for_slope_and_search_height():
    row = dict(x=13., y=20., direct=-4., direct_slope=.75)
    sample = dict(search_uv=[10., 24.])
    assert fit.seed_distance(row, sample, "direct") == pytest.approx(-8.)


def test_registered_seed_is_joined_by_origin_and_checked_on_both_channels(tmp_path):
    folder = tmp_path/"packets"
    folder.mkdir()
    packet = folder/"shot.npz"
    np.savez(packet, path=["P"], source_sha256="video", geometry_sha256="ice")
    path = tmp_path/"evidence.npz"
    data = np.array([(13, "P", "contrast", [10., 4.], [11., 4.], [-1., 0.], 1., [-1., 0.])],
                    dtype=[("pts", "i8"), ("path", "U8"), ("material", "U16"), ("uv", "f8", 2),
                           ("search_uv", "f8", 2), ("search_normal", "f8", 2), ("offset_px", "f4"),
                           ("normal", "f8", 2)])
    np.savez(path, rows=data, geometry_sha256="ice", source_sha256="video", camera_sha256="camera",
             time_base_num=1, time_base_den=100)
    profile = dict(file=path.name, sha256=fit.digest(path), radius_px=5., camera="camera", material="contrast")
    v = SimpleNamespace(prior=dict(packet=packet), w=dict(source_sha256="video", tb=[1, 100]))
    r = dict(x=10., y=4., pts=13, row=0, batch="archive", material="contrast", agree=True,
             direct=-10., chroma=-9., direct_slope=0., chroma_slope=0.)
    fit.attach_seeds(v, [r], profile)
    assert r["unreachable"] == 1 and r["seed_direct"] == -9.
    r.update(direct=-6.25, chroma=-5.75)
    fit.attach_seeds(v, [r], profile)
    assert r["unreachable"] == 0
    v.w["tb"] = [1, 101]
    with pytest.raises(ValueError, match="different search inputs"):
        fit.attach_seeds(v, [r], profile)
