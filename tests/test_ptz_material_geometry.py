"""Guard the physical meaning and accounting of the cross-view geometry experiments."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_material_geometry as geo
from rinkspace.review import ptz_material_report as report


def test_same_frame_and_column_or_missing():
    result = geo.closest(np.array([0, 1, 2, 3]), np.array([78., 80., 90., 60.]),
                         np.array([1, 0, 2]), np.array([79., 115., 93.]), 10.)
    np.testing.assert_array_equal(result, [-1, 0, 2, -1])
    assert geo.closest(np.array([1]), np.array([100.]), [], [], 1.)[0] == -1


def test_both_native_detectors_agree_on_displaced_band_but_reject_blank():
    raw = np.full((2, 3, 101), 15 * 195, np.uint16)
    raw[0, :, 47:62] = 15 * 120
    z = geo.band_centres(raw)
    assert z["agree"].tolist() == [True, False]
    for method in ("gradient", "half"):
        assert z[method][0].mean() == pytest.approx(4., abs=.05)


def test_vertical_intercept_uses_both_axes_and_tangent():
    f = NS(keys=["line"], core=None,
           at=lambda key, s:(np.zeros((1,3)), np.array([[1.,.5,0.]])))
    cam = NS(project=lambda *args, **kwargs:dict(jacobian_xyz=np.array([[[2.,0.,0.],[0.,2.,-3.]]]),
                                                 status=np.array([0]), uv=np.array([[40.,90.]])))
    row = geo.vertical(f, cam, .001, np.array([0]), np.array([0]), np.array([.5]),
                       np.array([[42.,95.]]), 1, np.array([8]))[0]
    got = dict(zip(geo.FIELDS, row))
    assert got["error"] == 4.
    assert [got[h] for h in ("jx","jy","jz")] == [-1.,2.,-3.]


def test_optical_overlay_symmetric_endpoints_and_physical_contact_unchanged():
    line = dict(parameters=[1., 1., 0., 1., -1., 0.], label="stripe", kind=0)
    wall = dict(label="wall", kind=7)
    f = NS(paths={"p":line, "w":wall}, tables={"p":"cached"}, marking_plane=np.zeros(2))
    g = geo.displaced(f, .01, ["stripe"], [2., -3., -.5])
    np.testing.assert_allclose(g.paths["p"]["parameters"], [1.2, 1., -.05, .7, -1., -.05])
    assert not g.tables and f.tables["p"] == "cached"
    assert g.paths["w"] is wall
    assert f.paths["p"]["parameters"] == [1.,1.,0.,1.,-1.,0.]
    assert not np.any(f.marking_plane)
    with pytest.raises(ValueError):
        geo.displaced(f, 1., ["stripe"], [np.nan, 0.])


def system():
    # Two opposite views distinguish lateral displacement from optical height.
    return np.array([[0, 0, 0, 0, 2, 1, -1, 0, 1],
                     [0, 1, 1, 1, -1, 1, -1, 0, 1],
                     [0, 0, 0, 0, 0, -1, -1, 0, 1],
                     [0, 1, 1, 1, 3, -1, -1, 0, 1]], float)


def test_fit_equalizes_repeated_rows_and_bounds_apparent_depth():
    data = system()
    ids = np.array([0,0,1,1])
    np.testing.assert_allclose(geo.estimate(data, ids, 1, depth=True), [1.,-2.,-1.], atol=1.e-7)
    d = np.repeat(data, [33, 1, 1, 1], axis=0)
    j = np.repeat(ids, [33, 1, 1, 1])
    np.testing.assert_allclose(geo.estimate(d, j, 1), [1.,-2.], atol=1.e-7)
    data[:,4] *= -1.
    assert abs(geo.estimate(data, ids, 1, depth=True)[-1]) < 1.e-6
    with pytest.raises(ValueError, match="unidentified"):
        geo.estimate(d[:33], j[:33], 1, depth=True)


def test_envelope_protects_both_signs_and_excludes_already_failing_rows():
    extra = system()[0].copy()
    extra[4] = -4.
    v, count = report.envelope(np.vstack([system(), extra]))
    assert count == 4
    for row in system():
        _, _, _, s, e, dx, dz, _, _ = row
        predicted = v @ [dx*(1-s), dx*s, dz*(1-s), dz*s]
        np.testing.assert_allclose([min(predicted),max(predicted)], [e-4., e+4.], atol=1.e-8)
    with pytest.raises(ValueError, match="unbounded"):
        report.envelope(system()[:2])


def test_matched_never_mixes_programmes_or_weights_repeated_columns_as_frames(tmp_path):
    groups = [["one","a","left"], ["two","a","left"]]
    for who, key, _ in groups:
        (tmp_path/who).mkdir()
        rows = np.zeros((4,len(geo.FIELDS)))
        rows[:,4] = [1,1,7,7]
        rows[:,5] = [45,50,53,45]
        rows[:,0] = [0,0,0,1]
        rows[:,10] = [4,6,-1,-10]
        rows[:,12] = 3.5
        np.savez(tmp_path/who/(key+".npz"), points=rows, fx=[5110.,5110.], labels=["line"])
    result = list(report.matched(tmp_path, groups, ["line"], "one"))
    assert [r["scope"] for r in result] == ["programme","reference"]
    assert all(r["samples"] == 1 and r["median_px"] == 6 and r["y_from_m"] == 2 for r in result)


def test_guard_blocks_fragmentation_and_regression_even_if_exposure_total_improves():
    base = dict(exposures=100, visits=5, checks=108, weak=20, retained_exposures=100,
                retained_visits=5, intervals=8, guarded_exposures=101, guarded_visits=6)
    good = dict(base, exposures=60, visits=3, checks=78, retained_exposures=80)
    assert report.decision(base, good)["advance"]
    for patch in (dict(risk_crossed=1), dict(risk_downgraded=1), dict(visits=6),
                  dict(weak=51), dict(retained_exposures=100), dict(intervals=10), dict(guarded_visits=8)):
        assert not report.decision(base, dict(good, **patch))["advance"]


@pytest.mark.parametrize("name", ["..", "../other", "a/b", "tmp.txt", None])
def test_run_id_stays_in_audit_folder(name):
    with pytest.raises(ValueError):
        report.component(name)


def test_letter_only_alignment_handles_rotation_and_rejects_unpaired_ink():
    words = np.array([(0, "ad", "ok", "a", 100., 40., 3., -2.),
                      (0, "ad", "ok", "b", 1100., 40., -1., 1.),
                      (1, "ad", "ok", "a", 130., 40., 2., 8.),
                      (1, "ad", "bad", "b", 1150., 40., 20., 5.),
                      (1, "other", "ok", "a", 1300., 40., 2., 8.)],
                     dtype=[("frame","i4"), ("label","U9"), ("status","U9"), ("word","U9"),
                            ("x","f8"), ("y","f8"), ("dx","f8"), ("dy","f8")])
    a, b = report.word_alignment(words, "ad", 2)
    assert np.isnan(a[1]) and np.isnan(b[1])
    np.testing.assert_allclose(a[0], .996+.003j)
    np.testing.assert_allclose(a[0]*(1100+40j)+b[0], 1099+41j)
    # A pure horizontal pan changes the intercept of a sloped ice line.
    assert report.after_alignment(200., 50., .5, 3., 1., 4.+5j) == pytest.approx(0.)


def test_dual_reference_runs_require_three_columns_without_missing_or_sign_flip():
    pts = 100 + np.arange(15)*8
    rows = [dict(pts=t, line="stripe", panel="sign", columns=3, ice_top=6, ice_ad=5,
                 new_top=6, new_ad=5) for t in pts]
    rows[5]["columns"] = 2
    rows[8]["ice_top"] = -6
    rows[9]["ice_ad"] = -5
    rows[12]["new_top"] = None
    old = report.confirmed_columns(rows, pts, "baseline")[1]
    assert {t for _,_,t in old} == set(pts[:5]) | set(pts[10:])
    active, new = report.confirmed_columns(rows, pts, "new")
    assert {t for _,_,t in new} == set(pts[:5]) | set(pts[6:12])
    assert ("stripe","sign",pts[12]) not in active
    issue = dict(level="check", evidence="measured", reason="ice_vs_blue", material="stripe",
                 first_pts=pts[0], last_pts=pts[4])
    result = report.guard_counts(rows, pts, "new", [issue], [], dict.fromkeys(pts,"clear"), 8)
    assert result["risk_unread"] == 1
    assert result["risk_false_exit"] == 5
    assert result["guarded_exposures"] == 12
    assert result["guarded_visits"] == 2


def test_dual_reference_runs_do_not_cross_panel_or_ice_identity():
    rows = [dict(pts=t, line="stripe", panel="A" if t<4 else "B", columns=5, ice_top=7, ice_ad=6)
            for t in range(8)]
    assert not report.confirmed_columns(rows, np.arange(8), "baseline")[1]
    rows[4].update(panel="A", line="different")
    assert not report.confirmed_columns(rows, np.arange(8), "baseline")[1]
