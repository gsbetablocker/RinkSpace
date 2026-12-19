from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_house_review as review
from rinkspace.review import ptz_house_edges as edges
from rinkspace.session import ptz_house_fit as fit
from rinkspace.session.ptz_curve_repair import spline_basis


def test_only_concentric_boundaries_move_and_tables_are_invalidated():
    names = ["center", "inner", "middle", "outer"]
    paths = {i:dict(label="ice.target:"+name, kind=1, parameters=[3, -2, 0, i+1])
             for i, name in enumerate(names)}
    paths[4] = dict(label="ice.target_connection", kind=2, parameters=[4, 5, 6])
    f = SimpleNamespace(paths=paths, tables={"stale":True})
    g = fit.translated(f, "ice.target", [2, -4, -.5], .5)
    assert f.tables and not g.tables
    assert f.paths[4] == g.paths[4]
    for i in range(4):
        np.testing.assert_allclose(g.paths[i]["parameters"], [3.04, -2.08, -.01, i+1])
        assert f.paths[i]["parameters"] == [3, -2, 0, i+1]
    paths[3]["parameters"][2] = .001
    with pytest.raises(ValueError, match="non-concentric"):
        fit.translated(f, "ice.target", np.zeros(3), 1.)
    del paths[3]
    with pytest.raises(ValueError, match="missing"):
        fit.translated(f, "ice.target", np.zeros(3), 1.)


def test_ptz_jacobian_with_row_time_and_log_focal_scaling():
    rng = np.random.default_rng(976)
    c = SimpleNamespace(ctrl=rng.normal(size=(52, 3)), dt=.02, first=-.06)
    b = fit.basis(c, .16)
    t = np.array([-.032, .0032, .079, .8, .935])
    J = rng.normal(size=(len(t), 3))
    step = rng.normal(size=b.shape[1])
    value = fit.local_design(c, t, J, b)@step
    knots = (b@step).reshape(-1, 3)
    direct = (spline_basis(c, t)@(c.ctrl+knots))-(spline_basis(c, t)@c.ctrl)
    np.testing.assert_allclose(value, (J*direct).sum(axis=1), atol=1.e-14)


def test_ellipse_centre_response_ignores_shear_and_width():
    t = np.arange(64)*np.pi/32
    xy = np.c_[400+320*np.cos(t), 820+14*np.sin(t)+9*np.cos(t)]
    change = np.c_[1.4+2*np.cos(t), -.7+.4*np.sin(t)-2*np.cos(t)]
    J = fit.centre_response(xy)
    model = np.einsum("ijk,jk->i", J, change)
    finite = (fit.conic(xy+1.e-4*change)[:2]-fit.conic(xy)[:2])*1.e4
    np.testing.assert_allclose(model, [1.4, -.7], atol=1.e-10)
    np.testing.assert_allclose(model, finite, atol=1.e-7)


def test_shared_translation_and_conditional_ptz_match_full_normal_equations():
    rng = np.random.default_rng(54)
    prior = [10., 9., .85]
    H = np.zeros((9, 9))
    H[-3:, -3:] = np.diag(np.reciprocal(np.square(prior)))
    g = np.zeros(9)
    pieces = []
    for offset in (0, 3):
        a = rng.normal(size=(3, 12, 6))
        a[0, :, 3:] = 0.
        blocks = [row.T@row for row in a]
        grad = np.stack([row.T@rng.normal(size=12) for row in a])
        problem = dict(H=[sparse.csr_matrix(b) for b in blocks], g=grad, P=sparse.eye(3))
        pieces.append(fit.condense(problem, strength=4., anchor=.5, local=3., smooth=2.))
        idx = np.r_[offset:offset+3, 6:9]
        training = 1.5*blocks[0]+3*blocks[1]+4*blocks[2]
        training[:3, :3] += 2.01*np.eye(3)
        H[np.ix_(idx, idx)] += training
        g[idx] += np.array([1., 3., 4.])@grad
    delta = fit.joint(pieces, prior)
    local = [p["conditional"]@np.r_[1., delta] for p in pieces]
    np.testing.assert_allclose(np.concatenate([*local, delta]), np.linalg.solve(H, -g), atol=1.e-12)


def test_correction_cannot_exchange_house_or_contour_for_other_material():
    def table(x, y):
        return [dict(group=key, trial_p95=val, base_p95=2.) for key, val in (("house", x), ("ice", y))]
    before = dict(contour_frame=[10], contour_before=np.array([[2., 1.]]), contour_after=np.array([[1., 1.]]))
    a = table(1.7, 2.5)
    b = table(1.8, 1.99)
    assert fit.needs_correction(a) and not fit.needs_correction(b)
    assert fit.accept_change(a, b, before, before)
    assert not fit.accept_change(a, table(2.1, 1.9), before, before)
    assert not fit.accept_change(a, b, before, dict(before, contour_after=np.array([[2.2, 0.]])))


def test_report_pools_rows_and_preserves_failed_readings():
    x = np.array([[1., 0.]]*100)
    y = np.array([[12., 9.]])
    values = list(review.summaries({("current", "ice"):x, ("current", "house"):y,
                                    ("archive", "house"):y}))
    cur, history = values[-2:]
    assert cur["n"] == 101 and cur["base_p95"] == 1. and cur["trial_ge8"] == 1
    assert history["n"] == 1 and history["trial_p95"] == 9.
    with pytest.raises(ValueError, match="unpaired"):
        review.metrics([0.], [np.nan])


def test_four_component_readings_stay_on_the_original_pts(monkeypatch):
    v = SimpleNamespace(pg="programme", shot="segment", mount="main")
    f = SimpleNamespace(paths={"band":{"label":"ice.target:outer"}}, keys=["band"])
    raw = np.zeros((1, 23))
    raw[0, [0, 3, 12, 13, -1]] = [1, 22, 7., -1., 8.]
    c = SimpleNamespace(pts=np.array([123, 379]), pan=0.)
    t = SimpleNamespace(pan=4.)
    g = SimpleNamespace()
    def project(cam, shape, rows):
        return rows[:, 12:14]-np.array([cam.pan, .5 if shape is g else 0.])
    monkeypatch.setattr(review, "contour_errors", project)
    item, = review.components(v, c, t, f, g, raw, project(t, g, raw))
    assert item["pts"] == 379 and item["sectors"] == 22 and item["arc"] == 8.
    assert [item[key+"_x"] for key in ("base", "paint", "ptz", "joint")] == [7., 7., 3., 3.]
    assert [item[key+"_y"] for key in ("base", "paint", "ptz", "joint")] == [-1., -1.5, -1., -1.5]


def test_replay_rejects_changed_pair_and_per_shot_displacement(tmp_path):
    path = tmp_path/"parameters"
    path.mkdir()
    v = SimpleNamespace(name="test")
    file = path/"test.npz"
    np.savez(file, delta_cm=np.ones(3))
    manifest = dict(shots={"test":{"sha256":fit.digest(file)}}, delta_cm=[0., 0., 0.])
    with pytest.raises(ValueError, match="per-shot"):
        review.replay_shot(v, tmp_path, manifest)
    np.savez(file, delta_cm=np.zeros(3))
    with pytest.raises(ValueError, match="unbound"):
        review.replay_shot(v, tmp_path, manifest)


def test_periodic_crossings_return_top_and_bottom_and_keep_missing_support():
    angle = np.arange(512)*2*np.pi/512.
    xy = np.c_[180*np.cos(angle), 50+12*np.sin(angle)+3*np.cos(angle)]
    for direction in (1, -1):
        trace = np.roll(xy[::direction], 43, axis=0)
        crossings = edges.intersections(trace, np.array([-205., 0., 90., 210.]))
        assert np.isnan(crossings[:, [0, 3]]).all()
        np.testing.assert_allclose(crossings[:, 1, 0], [38, 62], atol=1.e-6)
        ids = np.rint(crossings[:, 1, 1]*len(trace)).astype(int) % len(trace)
        np.testing.assert_allclose(trace[ids, 1], crossings[:, 1, 0])


def test_branch_change_needs_both_edges_and_respects_locks():
    n = 7
    z = dict(y=np.tile(np.arange(10, 90, 10.), (n, 1)), pid=np.full(n, 12), row=np.arange(n),
             paths=np.array([12, 11, 10, 28, 28, 10, 11, 12]), uv=np.tile([100., 20.2], (n, 1)),
             valid=np.ones((n, 8), bool), pair=np.ones((n, 8), bool), frame=np.arange(n),
             support=np.full((n, 8), 4), clear=np.ones(n, bool), station=np.full((n, 8), .72))
    z["peak"] = z["y"]+.4
    z["pair"][1, 1] = False
    z["clear"][2] = False
    z["y"][3, 2] = 22.
    z["support"][4, 1] = 2
    rows = dict(row=np.arange(n), uv=z["uv"], frame=z["frame"], path=z["pid"], station=np.ones(n),
                weight=np.ones(n), fixed=np.zeros(n, bool), protected=np.arange(n)==5, gate_row=np.arange(n)==6)
    target, init = edges.apply(z, rows, np.ones(n))
    np.testing.assert_array_equal(target["path"], [11]+[12]*6)
    np.testing.assert_array_equal(rows["path"], np.full(n, 12))
    np.testing.assert_array_equal(init, [.72]+[1.]*6)
    assert target["uv"] is rows["uv"] and target["weight"].min() > 0.
    assert target["weight"][1] < 1. and (target["weight"][[2,5,6]] == 1.).all()
    with pytest.raises(ValueError, match="stale"):
        edges.apply(z, dict(rows, frame=rows["frame"]+1), init)


def test_adjacent_columns_must_have_the_correct_polarity(monkeypatch):
    heights = np.arange(40., 200., 20.)
    def grid(g, c, j, paths, x):
        return np.stack((np.tile(heights, (len(x), 1)), np.zeros((len(x), 8))), axis=2)
    monkeypatch.setattr(edges, "edge_grid", grid)
    im = np.full((240, 1920), 182, np.uint8)
    for y in heights[::2].astype(int):
        im[y:y+20] = 160
    x = np.array([70., 120.])
    def sample(im, boxes):
        return edges.measure(None, None, 0, [], x, im, boxes)
    q = sample(im, [[103., 0., 140., 220.]])
    assert q["pair"][0].all() and not q["pair"][1].any()
    assert not sample((342-im.astype(int)).astype("uint8"), [])["pair"].any()
    im[40:60] = 182
    im[40:60, 69:72] = 160
    assert not sample(im, [])["pair"][0, 0]


def test_two_sided_read_is_independent_of_initial_width_and_horizontal_offset():
    from scipy.special import ndtr
    row = np.zeros(23)
    row[7:17] = [480., 48., 290., 11., 0., 28., 0., 36., 0., 0.]
    profile = 164+18*ndtr((abs(np.arange(960.)-472.)-290.)/5.)
    im = np.tile(profile.round().astype("uint8"), (96, 1))
    cuts = edges.probe(im, np.zeros(2), row)
    factor = edges.tip_factor(cuts, row)
    assert factor[5] == 1 and abs(factor[0]+8.) < .15 and factor[7] > 0.
    row[[12,14]] = [-14., -27.]
    np.testing.assert_allclose(cuts, edges.probe(im, np.zeros(2), row))
    im[:, :400] = 0
    missing = edges.tip_factor(edges.probe(im, np.zeros(2), row), row)
    assert not missing[5] and missing[7] == 0 and missing[6] > 0.
    target, weight = edges.merge_horizontal(np.array([8., 9.]), np.ones(2),
                                             np.arange(2), np.stack((factor, missing)))
    assert target[0] < -7. and target[1] == 9. and 0. < weight[1] < .2


def test_unstable_width_or_off_axis_disagreement_cannot_add_precision():
    row = np.zeros(23)
    row[9] = 320.
    cuts = np.ones((5, 2, 7))
    cuts[:, :, 0] = -9.
    cuts[4, :, 0] = 3.
    factor = edges.tip_factor(cuts, row)
    assert factor[4] and not factor[5] and not factor[7]
    cuts[1, 0, 0] -= 9.
    assert not edges.tip_factor(cuts, row)[4]


def test_unavailable_masks_keep_raw_and_carry_no_edge_evidence(monkeypatch):
    pkt = dict(pts=np.array([112]), row=np.array([20]), path=np.array([2]), uv=np.array([[20., 80.]]),
               paths=np.array([1, 2, 3, 4, 4, 3, 2, 1]))
    monkeypatch.setattr(edges, "eligible", lambda *args:pkt)
    monkeypatch.setattr(edges, "mask_data", lambda *args:None)
    monkeypatch.setattr(edges, "occlusions", lambda *args:None)
    monkeypatch.setattr(edges, "frames", lambda *args:[(0, (), None)])
    z = edges.collect(SimpleNamespace(w={}), None, SimpleNamespace(pts=np.array([112])))
    z["pid"] = z.pop("path")
    d = edges.classify(z)
    assert not d["rebound"].any() and not d["resolved"].any()
    np.testing.assert_array_equal(d["precision"], np.ones(1))


def test_hidden_revised_regression_reaches_second_ptz_solve(monkeypatch):
    v = SimpleNamespace(mount="main", camera=lambda:object(), settings={"options":{"main":{}}})
    monkeypatch.setattr(fit, "equations", lambda v:{})
    monkeypatch.setattr(fit, "guarded_step", lambda *args:"initial")
    first = [dict(layer="current", group="house", base_p95=3., trial_p95=2.7),
             dict(layer="revised", group="house", base_p95=2., trial_p95=2.1)]
    second = [first[0], dict(first[1], trial_p95=1.96)]
    def measure(v, c, trial, delta, **kwargs):
        return (first if trial == "initial" else second), dict(contour_frame=[])
    monkeypatch.setattr(review, "grouped", measure)
    def protect(*args, revised):
        assert revised
        return "adjusted"
    monkeypatch.setattr(fit, "protect", protect)
    assert fit.solve_shot(v, np.zeros(3)) == ("adjusted", "protected")


def test_time_votes_require_current_pixels_both_sides_and_clear_material():
    n = 6
    q = np.tile(np.arange(10., 90., 10.), (n, 1))
    z = dict(y=q, peak=q+.2, pid=np.full(n, 12), paths=np.array([12, 11, 10, 9, 9, 10, 11, 12]),
             uv=np.tile([100., 20.1], (n, 1)), valid=np.ones_like(q, bool), pair=np.ones_like(q, bool),
             support=np.full_like(q, 3), clear=np.ones(n, bool), station=np.full_like(q, .7),
             adjacent=np.full((n, 2, 4), .1), paired_next=np.ones((n, 2, 4), bool),
             clearance=np.array([9., 9., 9., 1., 9., 9.]))
    z["adjacent"][1, 1, 2:] = np.nan
    z["valid"][2, 1] = False
    z["support"][3] = 5
    z["y"][4, [0, 7]] = np.nan
    z["pid"][5] = 9
    z["y"][5, [3, 4]] = np.nan
    d = edges.classify(z)
    np.testing.assert_array_equal(d["rebound"], [True, False, False, False, False, False])
    assert d["conflict"][3] and d["rival_ice"][3]
    assert np.isinf(d["previous_gap"][4:]).all() and np.all(d["precision"][4:] == 1.)
    assert d["source"][5] == 3


def test_new_native_pixels_have_exact_parent_and_cannot_duplicate_or_override_locks():
    n = 7
    q = np.tile(np.arange(10., 90., 10.), (n, 1))
    z = dict(y=q, peak=q+.2, pid=np.full(n, 12), paths=np.array([12, 11, 10, 9, 9, 10, 11, 12]),
             row=np.arange(n), uv=np.c_[[10., 11., 30., 40., 50., 60., 30.], np.full(n, 1.)],
             frame=np.zeros(n, int), valid=np.ones_like(q, bool), pair=np.ones_like(q, bool),
             support=np.full_like(q, 4), clear=np.ones(n, bool), station=np.full_like(q, .7),
             renew=np.arange(n) < 6)
    z["uv"][-1, 1] = 10.
    a = dict(row=z["row"], uv=z["uv"].copy(), path=z["pid"], frame=z["frame"],
             fixed=np.arange(n) == 3, protected=np.arange(n) == 4, gate_row=np.arange(n) == 5)
    b = edges.supplement(z, a)
    np.testing.assert_allclose(b["uv"], [[10., 10.2]])
    np.testing.assert_array_equal(b["row"], [0])
    np.testing.assert_array_equal(a["uv"], z["uv"])
    assert edges.supplement(dict(z, renew=np.zeros(n, bool)), a) is None


def test_bilateral_witness_requires_real_pairs_and_two_sided_time():
    raw = np.zeros((3, 23))
    stamps = np.array([550, 806, 1062])
    cuts = np.ones((3, 5, 2, 7))
    cuts[:, 4, :, 6] = 0.
    values = np.zeros((3, 8))
    values[:, 4] = 1.
    assert np.isfinite(edges.witnessed_tips(raw, cuts, values, stamps, 256)).tolist() == [False, True, False]
    cuts[1, 3, 0, 6] = 0.
    assert np.isnan(edges.witnessed_tips(raw, cuts, values, stamps, 256)).all()


@pytest.mark.parametrize("side", [-1, 1])
def test_link_derivative_and_replay_cancel_fractional_radius_but_retain_motion(side):
    raw = np.zeros((2, 23))
    raw[:, 9] = [400., 410.]
    cuts = np.zeros((2, 5, 2, 7))
    for i, s in enumerate((-1, side)):
        q = cuts[i, :, (s+1)//2]
        q[:, [1, 6]] = [9., 1.]
        q[:, 0] = i+3.+s*.01*raw[i, 9]
    def links(times):
        return edges.tip_links(raw, cuts, np.zeros((2, 8)), np.array(times), 256)
    link = links([1200, 1456])
    assert len(link) == 1 and not len(links([1200, 1200])) and not len(links([1200, 5000]))
    A, y, w = next(fit.link_rows(sparse.eye(6, format="csr"), np.array([2, 5]), np.array([2, 5]), link))
    delta = np.array([[3., 99., 4.], [4., -99., 4.1]])
    np.testing.assert_allclose(A@delta.ravel(), y, atol=1.e-10)
    np.testing.assert_allclose(A@np.array([0., 0., 4., 0., 0., 4.1]), 0., atol=1.e-10)
    pairs = {}
    review.check_links(link, delta, pairs)
    expected = "same_side_motion" if side == -1 else "cross_time"
    assert abs(pairs["flat", expected][0, 1]) < 1.e-9 and w[0] > 0
    raw[1, 1] += 1
    assert not len(links([1200, 1456]))


def test_half_width_derivative_flat_ellipses():
    t = np.arange(64)*np.pi/32
    xy = np.c_[550+416*np.cos(t), 918+12*np.sin(t)+14*np.cos(t)]
    diff = np.c_[2.-6.*np.cos(t), -1.+np.sin(t)+3*np.cos(t)]
    W = fit.centre_response(xy, with_radius=True)
    np.testing.assert_allclose(np.einsum("ijk,jk->i", W, diff), [2., -1., -6.], atol=1.e-9)


def test_mirrored_brightness_uses_neither_solved_centre_nor_inferred_hidden_edge():
    from rinkspace.review.ptz_ring_check import mirror_read
    row = np.zeros(23)
    row[7:12] = [470., 55., 300., 11., 0.]
    x = np.arange(960.)-463.
    profile = 184.-19.*np.clip(1.-(x/300.)**2, 0., 1.)**.5
    image = np.tile(profile.round().astype("uint8"), (112, 1))
    shift, evidence = mirror_read(image, row)
    assert shift == -7 and np.all(evidence[:, 1] > .99)
    row[12:17] = [45., -6., -50., 3., 2.]
    assert mirror_read(image, row)[0] == shift
    image[:, :400] = 0
    assert mirror_read(image, row)[0] is None
    assert mirror_read(np.full_like(image, 160), row)[0] is None


def test_blurred_annulus_full_jacobian_and_constant_image_gradient():
    from rinkspace.review import ptz_house_print as print_fit
    axes = [(410., 44., 301., 13., 3.2), (411., 43.5, 202., 8.8, 2.2)]
    p = np.array([-7., 2., -.02, .012, .2, -.125, 14., 1.7, 181., 3., 1., 19., 16., 5., -2.])
    inputs = np.arange(60., 780., 16.), np.arange(24., 68., 3.), axes
    J = print_fit.blurred(p, *inputs, jac=True)
    for col, d in enumerate(np.eye(len(p))*1.e-6):
        fd = (print_fit.blurred(p+d, *inputs)-print_fit.blurred(p-d, *inputs))/(2.e-6)
        np.testing.assert_allclose(J[:, :, col], fd, rtol=1.e-5, atol=2.e-6)


def test_native_blurred_fit_recovers_smaller_aperture_without_moving_centre():
    from rinkspace.review import ptz_house_print as print_fit
    row = np.zeros(23)
    row[7:12] = [410., 48., 248., 18., 3.]
    small = [410., 48., 88., 6.4, 1.1]
    row[12:21] = [5., 0., 0., 0., 0., -.20, 18., 1.7, 19.]
    truth = np.array([-3., 1., -.012, -.015, .2, -.28, 10., 1.9, 180., 4., -1., 20., 17., 5., -2.])
    image = print_fit.blurred(truth, np.arange(830), np.arange(96), (row[7:12], small)).T
    p, mad, _, ok, _ = print_fit.fit_print(image, [], row, small, False)
    assert ok and mad < .05
    np.testing.assert_allclose(p[:8], truth[:8], atol=.15)
    assert abs(p[5]-truth[5]) < .01
    assert print_fit.fit_print(image, [(0., 0., 830., 96.)], row, small, False) is None


def test_radius_columns_are_local_to_one_contour_and_preserve_ring_order():
    paths = {i:dict(label="ice.target:"+label, kind=1, parameters=[2., 0., 0., i+1.])
             for i, label in enumerate(fit.RADII)}
    f = SimpleNamespace(paths=paths, keys=list(paths), tables={})
    g = fit.translated(f, "ice.target", [2., 0., 0., 0., 1., 0., -3.], 1.)
    assert [r["parameters"][3] for r in g.paths.values()] == [1., 2.01, 3., 3.97]
    with pytest.raises(ValueError, match="crossed"):
        fit.translated(f, "ice.target", [0., 0., 0., 115., 0., 0., 0.], 1.)
    xyz = np.array([[2., 2., 0.], [-2., 0., 0.], [50., 1., 2.]])
    J = np.tile([4., -3., 2.], (3, 1))
    response = fit.radial_response(f, np.array([1, 3, 8]), xyz, J, np.array([True, True, False]))
    np.testing.assert_allclose(response[:, 3:], [[0, -3, 0, 0], [0, 0, 0, -4], [0, 0, 0, 0]])
    both = fit.radial_response(f, np.array([1, 3, 8]), xyz, np.repeat(J[:, None], 2, axis=1),
                               np.array([True, True, False]))
    np.testing.assert_allclose(both[:, 0], response)


def test_scan_pairing_changes_only_when_both_geometric_crossings_are_absent():
    y = np.tile(np.arange(10., 90., 10.), (4, 1))
    y[1, 3:5] = np.nan
    y[2, 1:7] = np.nan
    y[3, 3] = np.nan
    data = dict(y=y, peak=y+.3, valid=np.isfinite(y), support=np.full_like(y, 5),
                contrast=np.full_like(y, 10.))
    valid, mate = edges.scan_pairs(data)
    assert valid[0].all() and mate[0, 2] == 3
    assert valid[1, 2] and mate[1, 2] == 5
    assert valid[2, 0] and mate[2, 0] == 7
    assert not valid[3, 2] and mate[3, 2] == 3
    data["valid"][0, 3:5] = False
    assert not edges.scan_pairs(data)[0][0, 2]


def test_rescan_temporal_consensus_cannot_jump_a_pts_gap_or_impute():
    frame = np.arange(6)
    pts = np.array([1000, 1256, 1512, 4000, 4256, 4512])
    y = np.ones((6, 1, 1))
    data = dict(y=y, peak=y+.5, station=y*.2, photometric=np.ones_like(y, bool))
    np.testing.assert_array_equal(edges.sequence_votes(pts, frame, data, 256).ravel(),
                                  [False, True, False, False, True, False])
    data["photometric"][1] = False
    data["station"][5] += .1
    assert not edges.sequence_votes(pts, frame, data, 256).any()


def test_partial_radius_refits_translation_instead_of_zeroing_free_solution():
    from rinkspace.session.ptz_experiment import subset_house_solution
    h = np.eye(7)*3.
    h[0, 3] = h[3, 0] = 1.
    h[0, 5] = h[5, 0] = 1.
    g = np.array([-5., 1., 0., 2., 0., 6., -2.])
    sigma = np.ones(7)
    all_free = subset_house_solution([dict(H=h, g=g)], sigma, [])
    only_centre = subset_house_solution([dict(H=h, g=g)], sigma, [0])
    np.testing.assert_allclose(only_centre[:4], np.linalg.solve(h[:4, :4]+np.eye(4), -g[:4]))
    assert np.all(only_centre[4:] == 0.) and abs(all_free[0]-only_centre[0]) > .1
    with pytest.raises(ValueError, match="radius"):
        subset_house_solution([dict(H=h, g=g)], np.ones(3), [0])


def test_scan_precision_is_limited_per_exposure_and_already_measured_points_are_skipped():
    n = 41
    x = np.arange(n)*10.
    data = dict(x=x[None, :], clock=np.array([5]), paths=np.arange(8),
                peak=np.full((1, n, 8), 15.), station=np.full((1, n, 8), .5), valid=np.zeros((1, n, 8), bool))
    data["valid"][:, :, 1] = True
    old = dict(path=np.array([1]), frame=np.array([5]), uv=np.array([[0., 15.1]]))
    points = edges.sampled(data, old, None)
    assert len(points["row"]) == n-1 and np.all(points["uv"][:, 0] >= 10.)
    assert np.sum(points["weight"]**2) == pytest.approx(.6**2*20.)
    assert edges.sampled(data, old, points) is None


def test_opening_requires_both_sides_clear_raw_pixels_and_no_missing_time():
    from rinkspace.review import ptz_house_aperture as opening
    yy, xx = np.mgrid[-65:66, -180:181]
    rho = np.hypot(xx/120, yy/24)
    image = np.where((rho < 1) & (rho > .27), 145, 183).astype(np.uint8)
    curve = np.array([180., 65., 120., 24., 0.])
    for offset in (-2., 0., 2.):
        _, reads, valid = opening.measure(image, [], curve, start_bias=offset, recenter=True)
        assert valid[9]
        np.testing.assert_allclose(reads[9, :2, 0], [58.5, 71.5], atol=.15)
    assert not opening.measure(image, [[172, 69, 188, 77]], curve)[2][9]
    image[65:84] = 183
    assert not opening.measure(image, [], curve)[2][9]
    stamps = np.array([17, 18, 19, 90, 91])*256
    keep = opening.temporal(stamps, 256, np.tile(reads, (5, 1, 1, 1)),
                            np.tile(valid, (5, 1)), np.tile(curve, (5, 4, 1)))
    np.testing.assert_array_equal(keep[:, 9], [False, True, False, False, False])


def test_direct_repeats_in_another_exposure_are_independent():
    from rinkspace.review.ptz_house_aperture import novelty
    uv = np.array([[3., 9.], [3., 9.], [4., 9.], [3., 4.]])
    known = np.array([[7., 3., 10.]])
    np.testing.assert_array_equal(novelty([7, 8, 8, 8], uv, known), [False, True, False, True])


@pytest.mark.parametrize(("radius", "scatter"), [(1., 0.), (.8, 0.), (1., .2), (.84, .17)])
def test_photometry_identifies_radius_only_conditionally_on_reference(radius, scatter):
    from rinkspace.review import ptz_house_aperture as opening
    shape = np.array([0., 0., 56., 11., -.8])
    reference = np.array([1.03, .96, 7., 1.9])
    x, y = np.arange(-104, 105, 4), np.arange(-22, 23)
    mask = np.hypot(x[:, None]/56., (y+.8*x[:, None]/56.)/11.) < 1.94
    p = np.r_[4., 1.2, 156., .7, 1.1, 16., .16, radius, scatter**2, 0., .3, .1, -.4]
    observed = opening.light(p, x, y, shape, reference)
    results = opening.photo(x, y, observed, mask, shape, reference, [0., 1.])
    measured = results[opening.ARMS.index("both")]
    assert measured[7] == pytest.approx(radius, abs=.001)
    assert np.sqrt(measured[8]) == pytest.approx(scatter, abs=.002)
    # A common change in the reference PSF can exactly absorb the entire added variance.
    alternate = reference.copy()
    alternate[2:] = np.hypot(reference[2:], shape[2:4]*reference[:2]*scatter)
    p[8] = 0.
    np.testing.assert_allclose(opening.light(p, x, y, shape, alternate), observed, atol=1.e-10)


def test_signed_opening_profile_jacobian():
    from rinkspace.review.ptz_house_aperture import light
    p = np.r_[1., -2., 154., .4, -1., 13., .31, .78, .03, .08, .6, -.2, .05]
    args = (np.arange(-75, 76, 9), np.arange(-18, 19, 3), [1., 2., 65., 9., 2.], [1.02, .96, 11., 1.7])
    jac = light(p, *args, jac=True)
    for j, step in enumerate(np.eye(len(p))*1.e-6):
        diff = (light(p+step, *args)-light(p-step, *args))/2.e-6
        np.testing.assert_allclose(jac[..., j], diff, atol=5.e-6, rtol=1.e-5)


def test_aperture_repeat_requires_three_full_pairs_in_the_same_frame():
    from rinkspace.review.ptz_house_aperture import reliable_pairs
    initial = np.ones((3, 4), bool)
    initial[2, :2] = False
    repeat = np.ones((3, 4, 2), bool)
    repeat[0, 0, 0] = False
    repeat[1, 2:, 1] = False
    good = reliable_pairs(initial, repeat)
    np.testing.assert_array_equal(good.sum(1), [3, 0, 0])


def test_shared_aperture_profile_keeps_short_programmes_visible():
    from rinkspace.review.ptz_house_aperture import sensitivity, RADIUS_GRID, SPREAD_GRID
    a = np.ones((1, len(RADIUS_GRID), len(SPREAD_GRID)))
    b = np.repeat(a, 20, axis=0)
    a[:, 1, 2] = .1
    b[:, 4, 1] = .5
    subset = {"complete": {"first": [a], "second": [b]}, "empty": {"first": [a[:0]]}}
    result = {r["group"]:r for r in sensitivity(subset)}
    assert result["programmes"]["ratio"] == RADIUS_GRID[1]
    assert result["pooled"]["ratio"] == RADIUS_GRID[4]
    assert result["programmes"]["spread"] == SPREAD_GRID[2]


def test_relative_prior_does_not_use_current_edge_or_its_recurrence_frames():
    from rinkspace.session.ptz_opening_fit import neighbours
    pts = np.arange(20, dtype=np.int64)*256
    observed, prior = np.ones(20), np.zeros(20)
    observed[6:11] = 25.
    y, n = neighbours(pts, 256, observed, prior)
    assert n[8] == 13 and y[8] == pytest.approx(.85)
    y, n = neighbours(pts[[0, 1, 12]], 256, observed[:3], prior[:3])
    assert not y.any() and not n.any()


@pytest.mark.parametrize("radius", [.68, .80, 1.])
def test_two_sided_cuts_recover_known_tangent_after_blur_and_reject_occlusion(radius):
    from rinkspace.review.ptz_house_print import disk
    from rinkspace.session import ptz_opening_fit as solve
    shape = np.array([190., 50., 80., 6., -.24])
    painted = shape.copy()
    painted[2:] *= radius
    y, x = np.mgrid[:101, :381]
    mass, _ = disk(x[0], y[:, 0], painted, 9., 1.8, False)
    image = np.rint(145.+.002*x+.25*(y-50)+17.*mass.T).astype(np.uint8)
    for mode, sample in enumerate(solve.cuts(image, [], shape, 0.)):
        tips, ok = solve.direct_tips(np.tile(sample, (5, 1, 1, 1, 1)),
                                     np.tile(shape, (5, 1)), np.arange(5)*256, 256)
        assert not ok[[0, 4]].any() and ok[1:4].all()
        # The half-light edge is inside the true support of the projected ellipse.
        distance = tips[2:3, :, 0].mean(1)/shape[2]
        assert distance[0] < radius
        actual = solve.recover_width(distance, np.array([.12]), np.array([.30]), np.array([mode]))
        assert actual[0] == pytest.approx(radius, abs=.01)
    hidden = solve.cuts(image, [[110., 40., 148., 64.]], shape, 0.)
    assert not hidden[:, :, 0, :, 3].any()
    assert hidden[:, :, 1, :, 3].all()


def test_opening_pair_whitening_retains_singletons_without_replaying_the_old_side():
    from rinkspace.session.ptz_opening_fit import pair_transform
    normal = np.array([[0., -1.], [0., 1.], [0., -1.], [0., 1.]])
    keep = np.array([True, True, True, False, False, True])
    matrix = pair_transform(keep, normal)
    assert matrix.shape == (4, 4)
    # Equal vertical shifts give no width response.
    np.testing.assert_allclose(matrix@np.array([-1., 1., -1., 1.]), [0., .55*np.sqrt(2), .7, .7])
    np.testing.assert_allclose(matrix@np.array([1., 1., 0., 0.]), [-np.sqrt(2), 0., 0., 0.])


def test_relinearized_opening_rows_use_absolute_coefficients_and_preserve_sealed_normals():
    from rinkspace.session.ptz_opening_fit import add_information
    block = dict(g=np.zeros((3, 2)), H=[sparse.csr_matrix((2, 2)) for _ in range(3)])
    J = sparse.csr_matrix([[1., 2.], [2., -1.]])
    point, target = np.array([7., 3.]), np.array([1., -2.])
    out = add_information(block, [(J, J@(target-point)), None], point)
    np.testing.assert_allclose(out["H"][1]@target+out["g"][1], np.zeros(2), atol=1.e-10)
    assert not block["g"].any() and block["H"][1].nnz == 0


def test_opening_limits_recover_both_unsampled_tips_with_shear():
    from rinkspace.review.ptz_experiment_report import horizontal_limits
    t = (np.arange(48)+.4)*2*np.pi/48
    trace = np.c_[300.+140.*np.cos(t), 545.+2.2*np.sin(t)+7.*np.cos(t)]
    assert trace[:, 0].min() > 160.1 and trace[:, 0].max() < 439.9
    np.testing.assert_allclose(horizontal_limits(trace), [160., 440.], atol=.002)
    np.testing.assert_allclose(horizontal_limits(trace[::-1]), [160., 440.], atol=.002)


def test_rim_shift_requires_common_heights_on_both_visible_sides():
    from rinkspace.review.ptz_house_separation import rim_summary
    data = np.ones((2, 8, 4))
    data[0, :, 0] = 11.
    data[1, :, 0] = 5.
    assert rim_summary(data, 100.)[4:].tolist() == [8., -3.]
    data[0, [0, 1], 3] = 0
    data[1, [2, 3], 3] = 0
    result = rim_summary(data, 100.)
    assert result[:2].tolist() == [11., 5.]
    assert np.isnan(result[4:]).all()
    data[0, :, 3] = 0
    assert np.isnan(rim_summary(data, 100.)[[0, 4, 5]]).all()


def test_shift_from_other_ice_requires_lateral_information():
    from rinkspace.review.ptz_house_separation import material_offset
    normals = np.tile([[0., 1.]], (18, 1))
    assert np.isnan(material_offset(normals, np.ones(18))[0])
    normals[:7] = [1., 0.]
    shift = [7.5, -1.1]
    np.testing.assert_allclose(material_offset(normals, normals@shift)[:2], shift, atol=1.e-6)


def test_independent_marginals_recover_anisotropic_radii_and_shift_from_native_blurred_disk():
    from rinkspace.review.ptz_house_separation import marginal_read, stable_marginals
    from rinkspace.review.ptz_house_print import disk
    x = np.arange(440)
    y = np.arange(94)
    curve = np.array([217., 47., 82., 10., 0.])
    profile, _ = disk(x, y, (224., 46., 62., 8.8, 0.), 10., 1.25, False)
    image = np.rint(165.+22.*profile.T).astype("uint8")
    r = marginal_read(image, [], curve, 10., 1.25)
    assert stable_marginals(r)
    assert r["ref_x_radius"] == pytest.approx(62./82., abs=.025)
    assert r["ref_y_radius"] == pytest.approx(.88, abs=.025)
    assert r["ref_x_center"]*82. == pytest.approx(7., abs=.5)
    assert r["ref_y_center"]*10. == pytest.approx(-1., abs=.25)
    assert marginal_read(image, [[220, 35, 243, 59]], curve, 10., 1.25) is None
    r["more_x_radius"] += .4
    assert not stable_marginals(r)


def test_rim_profile_recovers_bilateral_ink_and_excludes_blocked_side():
    from rinkspace.review.ptz_house_separation import rim_measure, rim_summary
    from rinkspace.review.ptz_house_print import disk
    curves = np.array([[480, 70, 130, 16, 1], [480, 70, 250, 31, 2], [480, 70, 384, 47, 3]], float)
    image = np.full((960, 140), 195.)
    for sign, shape in zip([-1., 1., -1.], curves):
        image += 20.*sign*disk(np.arange(960), np.arange(140), shape+[6., 0., 0., 0., 0.], 7., 1., False)[0]
    image = np.rint(image.T).astype("uint8")
    out = rim_measure(image, [], curves)
    for curve, data in zip(curves, out):
        assert rim_summary(data, curve[2])[4] == pytest.approx(6., abs=.8)
    hidden = rim_measure(image, [[0, 0, 370, 139]], curves)
    assert np.isnan(rim_summary(hidden[0], curves[0, 2])[4])


def test_common_offset_is_scored_on_alternate_camera_axes():
    from rinkspace.review.ptz_house_separation import transfer
    samples = []
    for mount, J in zip(("a", "b"), (np.eye(2), np.array([[0., -2.], [1., 0.]]))):
        xy = J@[2., 1.]
        samples.append(dict(programme=mount, mount=mount, x=xy[0], y=xy[1], world_x=2., world_y=1.,
                            j00=J[0, 0], j01=J[0, 1], j10=J[1, 0], j11=J[1, 1]))
    rows = transfer(samples)
    assert all(r["x_med"] == r["y_med"] == 0. for r in rows if r["fitted"] != "concentric")
    assert transfer([]) == []


def test_native_chord_at_fixed_x_is_shear_aware_and_needs_three_columns():
    from rinkspace.session.ptz_house_local import midpoint, midpoint_weights
    t = np.arange(48)*np.pi/24
    trace = np.c_[410+261*np.cos(t), 200+16*np.sin(t)-5*np.cos(t)]
    x = np.array([[455., 460., 465.]])
    curve = fit.conic(trace)
    true_y = 200-5*(x-410)/261
    samples = dict(x=x, y=(true_y[:, None]+.7).copy())
    assert midpoint(samples, curve[None, None])[0, 0] == pytest.approx(.7)
    samples["y"][0, 0, 0] = np.nan
    assert np.isnan(midpoint(samples, curve[None, None])[0, 0])
    delta = np.c_[1.5+2*np.cos(t), -3+4*np.cos(t)+np.sin(t)]
    W = midpoint_weights(trace, 460.)
    def value(pts):
        cx, cy, a, _, k = fit.conic(pts)
        return cy+k*(460.-cx)/a
    numeric = (value(trace+.0001*delta)-value(trace-.0001*delta))/.0002
    assert (W*delta).sum() == pytest.approx(numeric, abs=1.e-6)


def test_local_deterioration_survives_cancellation_and_gaps():
    from rinkspace.session.ptz_house_local import affected, bands
    idx = np.arange(32)
    old = np.r_[np.ones(16), np.zeros(16)]
    new = old[::-1]
    assert np.median(abs(new)) == np.median(abs(old))
    flags = affected({"red":(idx, old)}, {"red":(idx, new)})
    assert ("red", 16) in flags and ("red", 0) not in flags
    assert not affected({"opening":(idx, old)}, {"opening":(idx, new)})
    assert not list(bands(idx*5, old, new))
    assert not list(bands(idx, old, np.full_like(new, np.nan)))


def test_oblique_ends_are_separate_and_a_mask_is_not_white_ice():
    from rinkspace.review.ptz_house_print import disk
    from rinkspace.session.ptz_house_local import cap_fit
    x, y = np.arange(960), np.arange(140)
    curve = np.array([490., 72., 316., 11., 3.])
    ink = disk(x, y, curve+[-7., 2., 0., 0., 0.], 7., 1.8, False)[0]
    pixels = 188.+.002*x[:, None]-(18.+5.*(x[:, None]-490.)/316.)*ink
    image = np.rint(pixels.T).astype("uint8")
    for side in (-1, 1):
        a = cap_fit(image, [], curve, side)
        assert a[-1] == 1 and a[0] == pytest.approx(-7., abs=1.)
        assert a[1] == pytest.approx(2., abs=.20)
    assert cap_fit(image, None, curve, 1) is None
    assert cap_fit(image, [[148, 55, 153, 85]], curve, -1) is None
    assert cap_fit(image, [[148, 55, 153, 85]], curve, 1)[-1] == 1.
    assert cap_fit(np.full_like(image, 188), [], curve, -1) is None


def test_cap_uncertainty_and_temporal_support_cannot_invent_a_pair():
    from rinkspace.session.ptz_house_local import cap_targets
    z = np.zeros((9, 3, 2, 10))
    z[..., -1] = 1.
    z[..., 0] = -6.
    z[1, 2, :, 0] = 1.
    z[2, 1, :, 0] = 2.
    z[3, 0, 0, 6] = 22.
    z[3, 2, :, 0] = -5.
    data = dict(fits=z, status=np.r_[1, np.full(8, 3)], idx=np.r_[np.arange(8), 60],
                base=np.tile([500., 200., 300., 10., -3.], (9, 1)))
    use, dx, sigma = cap_targets(data)
    assert np.flatnonzero(use).tolist() == [3, 4, 5, 6, 7]
    assert dx[3] == -5. and np.all(sigma >= 2.5)


def test_local_dual_can_limit_an_anchor_while_correcting_other_dimension():
    from rinkspace.session.ptz_house_local import constrained_steps
    J = sparse.eye(2, format="csr")
    guard = (sparse.csr_matrix(np.tile([1., 0.], (50, 1))), np.full(50, -2.), 2.25, .95, .12, 1.e-7)
    x = list(constrained_steps(J, J, np.array([4., 4.]), 100., [guard]))[-1]
    assert .22 < x[0] < .28 and x[1] > 3.9


def test_splitting_band_edges_recovers_relative_shift_without_moving_whole_house():
    from rinkspace.review.ptz_house_profile import decouple
    from rinkspace.review.ptz_house_print import blurred
    outer = np.array([455., 66., 280., 10., 2.6])
    inner = np.array([454.7, 65.6, 184., 6.5, 1.7])
    initial = np.array([-2., 1., .01, .02, -.06, 0., 5., 1.9, 179., 1., .35, 14., 13., 4., 1.])
    x, y = np.arange(920), np.arange(136)
    for shift in (0., -6.):
        data = blurred(initial, x, y, (outer, inner+[shift, 0., 0., 0., 0.])).T
        for variable in (False, True):
            r = decouple(data, [], outer, inner, initial, free_contrast=variable)
            assert r["ok"] and r["diff"] == pytest.approx(shift, abs=.4)
            assert r["dx"] == pytest.approx(-2., abs=.2)


def test_outer_and_central_band_regions_are_disjoint_at_the_native_address():
    from rinkspace.review.ptz_house_profile import profile_windows
    boxes = profile_windows(480., 320.)
    assert not boxes["whole"]
    assert boxes["central"][0][2] > boxes["tips"][0][0]
    assert boxes["central"][1][0] < boxes["tips"][0][2]


def _blue_example():
    curves = np.array([[480., 75., 340., 42., 2.1], [480., 75., 224., 27.7, 1.4],
                       [480., 75., 118., 14.6, .72], [480., 75., 41., 5.1, .26]])
    p = np.array([0., 0., 0., 0., 0., 6., 1.3, 185., 1., 0., 28., 1., 0., 16., 0., 0., 0., 0.])
    return curves, p


def test_blue_signed_paired_chords_require_both_branches_and_both_flanks():
    from rinkspace.review import ptz_house_blue as blue
    curves, p = _blue_example()
    image = blue.annulus_image(p, np.arange(960), np.arange(150), curves).T
    pair = curves[1::-1]
    raw = blue.read_rims(image, [], pair)
    masked = blue.read_rims(image, [[0, 0, 959, 74]], pair)
    for i, (q, x) in enumerate(zip(pair, blue.sample_columns(pair), strict=True)):
        fit, n, _, tail = blue.chord_fit(q, x, raw[i, ..., 0], raw[i, ..., 4] == 1)
        assert fit == pytest.approx(q, abs=.25)
        assert n == len(x) and tail < .05
        assert not masked[i, 0, :, 4].any()
        assert blue.chord_fit(q, x, masked[i, ..., 0], masked[i, ..., 4] == 1) is None
        assert blue.chord_fit(q, x, raw[i, ..., 0], (raw[i, ..., 4] == 1) & (x > 405)) is None


def test_blue_relative_displacement_removes_shared_pose_and_inverts_native_scale():
    from rinkspace.review import ptz_house_blue as blue
    ideal = _blue_example()[0][1::-1]
    J = np.array([[.3, -1.3, .04], [.06, .05, -.02], [.02, .01, 1.6],
                  [-.01, .001, .16], [0., .01, .002]])
    delta = np.array([1.5, -.9, -2.])
    moved = ideal.copy()
    moved[0] += J@delta
    common = np.array([[.97, 0.], [.027, 1.046]])
    fitted = []
    for item in moved:
        axes = common@blue.linear(item)
        fitted.append(np.r_[common@item[:2]+[32., -6.], axes[0, 0], axes[1, 1], axes[1, 0]])
    diff = blue.relative(ideal, fitted)
    assert diff == pytest.approx(J@delta)
    assert blue.displacement(diff, J) == pytest.approx([1.5, -.9, -2., -2., -2.])


def test_blue_sector_missing_arc_not_supplied_by_symmetry_or_long_shot():
    from rinkspace.review import ptz_house_blue as blue
    angles = np.deg2rad([-2., 2., 15.])
    values = blue.angular_width(angles, np.array([80., 90., 110.]), np.array([0, 1, 1]))
    assert values[:, 0] == pytest.approx([80., 90.])
    assert np.isnan(values[0, 1]) and np.isnan(values[:, 12]).all()
    records = [dict(programme=pg, angle=a, extra=m) for pg, m, n in (("a", 12., 60), ("b", 2., 3),
               ("c", 1., 3)) for a in range(0, 345, 15) for _ in range(n)]
    stats, coefficients = blue.summarize_sectors(records)
    assert coefficients == pytest.approx([2., 0., 0., 0., 0.])
    assert all(r["angle"] != 345 for r in stats)
    assert blue.summarize_sectors(records[:60])[1] is None


@pytest.mark.parametrize("split,red", [(False, False), (False, True), (True, True)])
def test_blue_native_radiance_derivative(split, red):
    from rinkspace.review import ptz_house_blue as blue
    q, p = _blue_example()
    p[15:] = [-5.5, .35, .027]
    if split:
        p = np.r_[p, 2., -3., -4., 1.]
    x, y = np.arange(90, 877, 27), np.arange(28, 129, 3)
    jac = blue.annulus_image(p, x, y, q, red, True)
    for i, vec in enumerate(np.eye(len(p))):
        hi, lo = [blue.annulus_image(p+d*vec, x, y, q, red) for d in (1.e-6, -1.e-6)]
        np.testing.assert_allclose(jac[..., i], (hi-lo)/2.e-6, rtol=1.e-5, atol=2.e-6)


def test_blue_free_fit_recovers_relative_motion_across_sampling_phases():
    from rinkspace.review import ptz_house_blue as blue
    q, p = _blue_example()
    p[15:] = [-5.5, .35, .027]
    p[5:7] = [7., 1.4]
    image = blue.annulus_image(p, np.arange(960), np.arange(150), q).T
    first = blue.patch(image, [], q[0])
    second = blue.patch(image, [], q[0], stagger=True)
    assert not np.intersect1d(first[0], second[0]).size
    for data in (first, second):
        learned, metrics = blue.optical_fit(data, q, free=True)
        assert metrics["ok"] and learned[15:] == pytest.approx(p[15:], abs=.01)
    fixed, _ = blue.optical_fit(first, q, split=True)
    assert not fixed[15:18].any()


def test_blue_comparison_pairs_successes_with_matching_light_model():
    from rinkspace.review import ptz_house_blue as blue
    a = dict(programme="sample", mount="end", full=1, stock_cost=8., stock_ok=1, combined_cost=7.,
             combined_ok=1, base_light_cost=5., base_light_ok=1, pred_light_cost=6., pred_light_ok=1)
    b = dict(a, full=0, combined_ok=0, base_light_ok=0)
    scores = [r for r in blue.score([a, b]) if r["programme"] == "all" and not r["full_only"]]
    assert len(scores) == 2
    assert [r["n"] for r in scores] == [1, 1]
    assert [r["wins"] for r in scores] == [1, 0]
    assert [r["change_pct"] for r in scores] == pytest.approx([-12.5, 20.])


def test_blue_robustness_is_independent_of_trial_and_never_crosses_a_cut():
    from rinkspace.review.ptz_house_blue import outer_agreement
    base = dict(use=1, full=1, trial=-5., cap=0., ends=1., free=.1, wide=1., split=0., stagger=-.5, tol=2.)
    rows = [dict(base, name="first", frame=i) for i in range(4)]
    rows.extend(dict(base, name="second", frame=i, wide=2.3) for i in range(4, 8))
    rows.extend([dict(base, name="first", frame=4, split=None),
                 dict(base, name="first", frame=5, full=0), dict(base, name="first", frame=6, use=0),
                 dict(base, name="first", frame=17)])
    outer_agreement(rows)
    assert [r["consistent"] for r in rows] == [1]*4+[0]*8
    assert [r["consistent_relaxed"] for r in rows] == [1]*8+[0]*4
    assert rows[8]["vote"] == "missing"
    assert all(r["vote"] == "base" for r in rows[:8])
    rows[0]["trial"] = 1.
    outer_agreement(rows)
    assert rows[0]["vote"] == "mixed" and rows[0]["consistent"]


def test_anchor_support_never_depends_on_target_or_inferred_crossing():
    from rinkspace.review import ptz_house_anchors as anchors
    n = 8
    a = dict(frame=np.array([0]*7+[1]), target=np.arange(n) == 0, inferred=np.arange(n) == 1,
             region=np.arange(n) == 2, name=np.arange(n).astype(str), archive=np.arange(n) == 3,
             normal=np.tile([1., 0.], (n, 1)), weight=np.ones(n), signal=np.tile([1., 4., 1., 0.], (n, 1)),
             xyz=np.zeros((n, 3)), family=np.array(["ice"]*5+["board", "advertisement", "ice"]))
    a.update({k:np.zeros((n, 2)) for k in ("uv", "base", "trial_uv")})
    data = anchors.select(a, 0)
    subsets = anchors.choices(data)
    assert data["name"].tolist() == ["3", "4", "5", "6"]
    assert subsets["all"].sum() == 4 and subsets["current"].sum() == 3
    assert data["name"][subsets["ice"]].tolist() == ["4"]
    assert data["name"][subsets["boards"]].tolist() == ["5", "6"]


def test_board_registration_returns_sample_minus_template():
    import cv2
    from rinkspace.review import ptz_house_anchors as anchors
    ref = np.random.default_rng(13).normal(size=(49, 241)).astype(np.float32)
    ref = cv2.GaussianBlur(ref, (0, 0), 1.4)
    sample = 1.7*np.roll(ref, (2, -7), axis=(0, 1))+1.4
    r = anchors.align_print(ref, sample)
    assert r[:2] == pytest.approx([-7., 2.], abs=.04)
    assert r[2] > .999
    assert anchors.align_print(ref, np.zeros_like(ref)) is None


@pytest.mark.parametrize("left,right,consistent", [(4, 4, True), (6, -6, False)])
def test_source_tip_closure_distinguishes_translation_from_shape(left, right, consistent):
    import cv2
    from rinkspace.review import ptz_house_anchors as anchors
    ref = np.random.default_rng(14).normal(160., 20., (39, 499)).astype(np.float32)
    ref = cv2.GaussianBlur(ref, (0, 0), 1.)
    shifted = np.column_stack([np.roll(ref[:, :240], left, 1), np.roll(ref[:, 240:], right, 1)])
    row = anchors.tip_pair(ref, shifted, 192.)
    assert row["raw_status"] == "ok"
    assert row["raw_left"] == pytest.approx(left, abs=.05)
    assert row["raw_right"] == pytest.approx(right, abs=.05)
    assert anchors.consistent_tips(row, 3.) == consistent
    assert not anchors.consistent_tips(dict(row, narrow_status="cycle"), 3.)


def test_anchor_window_cannot_assert_geometry_when_materials_disagree():
    from rinkspace.review import ptz_house_anchors as anchors
    prior = {("s", 1):dict.fromkeys(("cap", "ends", "free", "stagger", "wide", "split"), "0.1")}
    exposure = dict(name="s", frame=1, pts=20, use=1, full=1)
    base = dict(**exposure, status="ok", dx=0., shifted=-5., gain=1.5, transverse=10)
    fits = [dict(**base, mode=m) for m in ("all", "boards", "checked", "balanced")]
    def decision():
        return anchors.evidence(prior, [exposure], fits)[0]["reason"]
    assert decision() == "current"
    fits[-1].update(dx=5., shifted=0.)
    assert decision() == "mixed"
    fits[0]["gain"] = 220.
    assert decision() == "weak_camera"
    exposure["full"] = 0
    assert decision() == "partial"


def test_ice_only_transition_rows_without_horizontal_information_fail_rank():
    from rinkspace.review import ptz_house_anchors as anchors
    from rinkspace.review.ptz_inputs import Camera
    c = Camera(np.array([0]), np.zeros(43), np.zeros((4, 3)), np.array([0.]), 0., .02)
    c.pose = lambda core, t:dict(log_f=[np.log(5000.)])
    core = SimpleNamespace(project_motion=lambda *args:dict(uv=np.zeros((8, 2)), status=np.zeros(8, int)))
    d = dict(xyz=np.zeros((8, 3)), uv=np.zeros((8, 2)), normal=np.tile([0., 1.], (8, 1)),
             name=np.array(["a", "b"]*4), source=np.zeros(8, bool), weight=np.ones(8), family=np.full(8, "ice"))
    r = anchors.fit_bias(c, core, 0, c.rig, d, np.ones(8, bool), None, None, None)
    assert r["status"] == "rank" and r["transverse"] == 0


def test_native_support_needs_both_flanks_or_the_signed_ring_edge_and_clear_masks():
    from rinkspace.session import ptz_house_support as support
    y = np.arange(96.)[:, None]-48.
    band = 188.-20.*np.exp(-.5*((y-1.)/3.2)**2)
    edge = 180.-15.*np.tanh(y/2.5)
    img = np.repeat(np.hstack([band, edge, edge, edge]), 64, axis=1).astype(np.uint8)
    xy = np.c_[[32., 96., 160., 224.], np.full(4, 48.)]
    n = np.tile([0., 1.], (4, 1))
    signs = np.array([0., -1., 1., 0.])
    a = support.verify(img, [], xy, n, signs)
    np.testing.assert_array_equal(a[:, 1], [1, 1, 0, 0])
    assert a[0, 2] == pytest.approx(1., abs=.1)
    b = support.verify(img, [[30., 55., 34., 60.]], xy, -n, -signs)
    np.testing.assert_array_equal(b[:, 1], [0, 1, 0, 0])
    assert not support.verify(img, None, xy, n, signs).any()


def test_path_elimination_matches_explicit_least_squares_keeps_all_original_rows():
    from rinkspace.session import ptz_house_support as support
    rng = np.random.default_rng(32)
    group = np.repeat([0, 1, 2], [16, 1, 10])
    y, scale = rng.normal(size=(2, len(group)))
    weight = rng.uniform(.2, 1., len(group))
    verified = np.arange(len(y)) % 3 != 0
    w, U, offset = support.correlation(y, weight, group, verified, scale)
    Z = np.eye(3)[group]*scale[:, None]
    D = np.diag(w)
    Q = D-(U.T@U).toarray()
    expected = np.linalg.inv(np.diag(1./w)+4.*Z@Z.T)
    np.testing.assert_allclose(Q, expected, atol=1.e-13)
    np.testing.assert_allclose(offset, np.linalg.solve(Z.T@D@Z+np.eye(3)/4., Z.T@D@y))
    assert np.min(np.linalg.eigvalsh(Q)) > 0.
    assert not Q[group == 0][:, group == 2].any()


def test_local_tip_motion_keeps_precision_but_common_shift_has_finite_uncertainty():
    from rinkspace.session import ptz_house_support as support
    frame = np.array([0, 2, 3, 4, 5, 44])
    radius = np.array([300., 300., 140., 240., 340., 300.])
    sigma = np.array([2., 2., 1.8, 2.4, 3.4, 3.])
    reason = np.array(["relative", "relative", "relative", "partial", "shared", "relative"])
    W = support.horizontal_filter(frame, radius, sigma, reason).toarray()
    cov = np.diag(sigma**2)
    cov[:3, :3] += .03**2*np.outer(radius[:3], radius[:3])
    cov[3, 3] += (.03*radius[3])**2
    cov[5, 5] += (.03*radius[5])**2
    np.testing.assert_allclose(W.T@W, np.linalg.inv(cov), atol=1.e-14)
    x = np.array([1., -1., 0., 0., 0., 0.])
    np.testing.assert_allclose(W@x, x/sigma)
    assert np.linalg.norm(W@abs(x)) < np.linalg.norm(W@x)


def test_two_tip_reliability_needs_distinct_native_partners_across_programmes():
    from rinkspace.session import ptz_house_support as support
    records = {(k, j):dict(pts=512*j, tol=2., span=2.8, use=1, full=1)
               for k in ("a", "b") for j in (0, 2, 3, 4)}
    checks = {k:dict(pts=r["pts"], methods=6, gain=2., transverse=5) for k, r in records.items()}
    pairs = [dict(first="a", frame_a=0, pts_a=0, second=k, frame_b=j, pts_b=512*j,
                  rigid3=1, raw_cm=2., methods_prediction=1.) for k, j in records if j]
    def level(rows, other="other"):
        return support.reliable(records, checks, rows, {"a":"same", "b":other})["a", 0]["reason"]
    assert level(pairs[:1]*5) == "unconfirmed"
    assert level(pairs[:3]) == level(pairs, "same") == "relative"
    assert level(pairs) == "shared"
    assert level(pairs[:-1]+[dict(pairs[-1], rigid3=0)]) == "relative"
    checks["a", 0].update(gain=220.)
    assert level(pairs) == "camera"
    with pytest.raises(ValueError, match="clock"):
        level([dict(pairs[0], pts_a=256)])


def test_common_field_update_revisits_passing_windows_and_respects_nonzero_baseline():
    from rinkspace.session import ptz_house_step as step
    ix = np.arange(16)
    old = np.ones(16)
    source = {"cap":(ix, old), "red":(ix, -old)}
    def probe(scale):
        cap, red = old+scale*5., -old+scale*1.9
        return list(step.limits(source, {"cap":(ix, cap), "red":(ix, red)}))
    a, history = step.guarded_fraction(probe)
    assert 0.38 < a <= .4 and history[-1]["passed"] and not probe(a)
    assert step.guarded_fraction(lambda x:[])[0] == 1.
    def changed(scale):
        if scale == 1.:
            return [dict(fraction=.5, family="cap")]
        if scale > .25:
            return [dict(fraction=.5, family="red")]
        return []
    assert step.guarded_fraction(changed)[0] == .25


def test_field_step_interpolates_spline_coefficients_only_within_same_camera():
    from dataclasses import replace
    from rinkspace.review.ptz_inputs import Camera
    from rinkspace.session import ptz_house_step as step
    c = Camera(np.array([200, 456]), np.zeros(43), np.zeros((6, 3)), np.array([0., .02]), 0., .02)
    t = replace(c, ctrl=c.ctrl+1.)
    np.testing.assert_allclose(step.move(c, t, .375).ctrl, .375)
    np.testing.assert_array_equal(c.ctrl, np.zeros_like(c.ctrl))
    for other in (replace(t, pts=c.pts+1), replace(t, dt=.025), replace(t, rig=c.rig+1.)):
        with pytest.raises(ValueError, match="clock"):
            step.move(c, other, .375)


def test_outer_only_step_measurement_survives_unresolved_inner_contours(monkeypatch):
    from rinkspace.session import ptz_house_step as step
    v = SimpleNamespace(name="cam")
    c = SimpleNamespace(pts=np.array([117, 373, 629]))
    caps = dict(idx=np.array([0, 1, 2]), base=np.array([[40.], [50.], [60.]]))
    checks = {"cam":{1:dict(pts=373, mid=-3.)}}
    monkeypatch.setattr(step.local, "readback", lambda *args:{})
    monkeypatch.setattr(step.local, "cap_projection", lambda *args:np.array([[48., 0., 25., 4., 0.]]))
    a = step.observed(v, None, c, (None, caps), checks)
    np.testing.assert_allclose(a["complete"][1], [-1.])
    checks["cam"][1]["pts"] = 374
    with pytest.raises(ValueError, match="complete tips"):
        step.observed(v, None, c, (None, caps), checks)


def test_conditional_repair_respects_each_material_windows_and_motion():
    from rinkspace.session import ptz_house_step as step
    old = np.array([.18, .08])
    improved = dict(base_p95=4., trial_p95=3.9)
    assert step.acceptable([improved], old, old, [])
    assert not step.acceptable([improved, dict(improved, trial_p95=4.001)], old, old, [])
    assert not step.acceptable([improved], old, old, ["outer"])
    assert not step.acceptable([improved], old+[0., .006], old, [])
    assert not step.acceptable([improved], old+[.021, 0.], old, [])


def test_stripe_rescan_finds_both_signs_and_abstains_on_competing_dips():
    from rinkspace.review import ptz_house_depth as depth
    x = np.arange(-34, 35)
    def dip(center):
        return 18.*np.exp(-.5*((x-center)/2.)**2)
    source = np.stack([dip(-6.), dip(8.), dip(0.)+dip(14.), dip(19.), np.zeros_like(x)])
    scan = depth.locate(np.repeat(170.-source[:, None, :], 3, axis=1))
    np.testing.assert_array_equal(scan[:, 5], [1, 1, 0, 0, 0])
    np.testing.assert_allclose(scan[:2, :3], [[-6.]*3, [8.]*3], atol=.1)


def test_ring_response_and_finite_path_step_ignore_preexisting_optical_offset_in_radius():
    from rinkspace.review import ptz_house_depth as depth
    paths = {i:dict(kind=1, parameters=[0., 0., 0., i+1.]) for i in range(2)}
    paths[2] = dict(kind=0, parameters=[5., 1., 0., 5., -1., 0.])
    g = SimpleNamespace(keys=[0, 1, 2], paths=paths, tables={"a":1})
    ids = np.arange(3)
    A = depth.design(g, ids, ids, np.array([0., .25, 0.]),
                     np.array([[1., 0., -.02], [0., 2., -.02], [5., 1., -.02]]),
                     np.tile([2., 3., 50.], (3, 1)))
    np.testing.assert_allclose(A, [[2., 3., 2., 0., 50.], [2., 3., 0., 3., 50.], [2., -1., 0., 0., 50.]])
    params = {"ring":depth.coefficients([1., 2., 3., 4., -5.]), "line":depth.coefficients([7., 2., 9.])}
    trial = depth.shifted(g, ids, ["ring", "line"], 1, params, 1.)
    np.testing.assert_allclose(trial.paths[0]["parameters"], [.001, .002, -.005, 1.003])
    np.testing.assert_allclose(trial.paths[1]["parameters"], [.001, .002, -.005, 2.004])
    np.testing.assert_allclose(trial.paths[2]["parameters"], [5.006, 1., .009, 5.008, -1., .009])
    assert g.tables and not trial.tables and g.paths[0]["parameters"] == [0., 0., 0., 1.]


def test_depth_profile_fits_separate_shapes_and_detects_unobservable_single_view():
    from rinkspace.review import ptz_house_depth as depth
    rng = np.random.default_rng(17)
    blocks = {}
    for cols in [3, 5]:
        X = rng.normal(size=(128, cols))
        m = rng.normal(size=cols)
        m[-1] = -6.2
        blocks[cols] = X, X@m, np.ones(128)
    assert depth.shared(blocks) == pytest.approx(-6.2, abs=.001)
    X = np.c_[np.ones(128), X[:, 1], np.full(128, -8.)]
    with pytest.raises(ValueError, match="unobservable"):
        depth.shared({0:(X, X@np.ones(3), np.ones(128))})


def test_depth_paired_frames_do_not_borrow_missing_or_uninformative_support():
    from rinkspace.review import ptz_house_depth as depth
    ids = np.repeat(np.arange(4), [4, 2, 4, 3])
    a = np.select([ids == 2, ids == 3], [.01, -.4], default=.3)
    result = depth.frame_offsets(ids, 2.*a, a, 5)
    np.testing.assert_allclose(result, [2., np.nan, np.nan, 2., np.nan], equal_nan=True)
    deficient = depth.walls(np.zeros(20, int), np.ones((20, 3)), np.ones(20), np.ones(20),
                            np.arange(20) % 2, 2)
    assert np.isnan(deficient).all()


def test_stripe_ablation_preserves_head_axes_and_fits_only_paired_exposures():
    from rinkspace.review import ptz_house_depth as depth
    from rinkspace.review.ptz_inputs import Camera
    rig = np.zeros(43)
    rig[:9] = np.eye(3).ravel()
    rig[11] = rig[12] = 1.
    rig[17] = .03
    rig[22:24] = .01
    rig[31:38] = .002
    rig[38] = 7.
    rig[39:] = .01
    c = Camera(np.array([100, 356]), rig, np.zeros((6, 3)), np.array([0., .02]), 0., .02)
    cases = depth.stripe_cases(c, 10.)
    tilted = cases["roll"].rig
    assert abs(tilted[12:15]@(tilted[:9].reshape(3, 3)@tilted[9:12])) < 1.e-10
    np.testing.assert_allclose(cases["height"].rig[17], .031)
    np.testing.assert_allclose(cases["aspect"].rig[28], .01)
    assert not cases["brown"].rig[31:37].any() and not cases["brown"].rig[39:].any()
    assert cases["brown"].rig[38] == 7. and cases["readout"].rig[37] == 0. and c.rig[37] == .002
    assert not cases["pupil"].rig[22:24].any() and c.rig[22] == .01
    rows = [dict(name="left", base=3., probe=2.)]*5+[dict(name="right", base=-3., probe=-2.)]
    missing = dict(name="right", base=-25., probe=np.nan)
    assert depth.stripe_scale(rows+[missing], "probe") == pytest.approx(3.)
    assert depth.stripe_scale([missing], "probe") is None


def test_broadcast_unused_range_keeps_integer_pts_and_disjoint_intervals():
    from rinkspace.review import ptz_house_corners as corner
    cfg = {"step": 256, "duration": 4096}
    w = {"first": 256, "last": 1024, "anchor": 512}
    np.testing.assert_array_equal(corner.unused(w, cfg, [(0, 256), (1280, 2048)]), [256, 512, 768, 1024])
    for bad, excluded in [(dict(w, first=257), []), (dict(w, anchor=513), []), (w, [(1024, 1280)])]:
        with pytest.raises(ValueError):
            corner.unused(bad, cfg, excluded)


def test_corner_scan_recovers_dark_mark_with_local_ramp_and_ignores_flat_or_masked():
    from rinkspace.review import ptz_house_corners as corner
    x = np.arange(260.)
    image = np.tile((183.+.04*x-15.*np.exp(-.5*((x-137.)/10.)**2)).astype(np.uint8), (128, 1))
    p = np.c_[np.full(80, 130.), np.arange(20, 100)]
    n = np.tile([-.6, .8], (len(p), 1))
    r = corner.stripe(image, p, n, [], "edge2_back")
    assert r["accepted"] and r["shift"] == pytest.approx(7., abs=1.)
    assert r["vertical"] == pytest.approx(-.75*r["shift"])
    assert not corner.stripe(image, p, n, [[90, 0, 160, 127]], "edge2_back")["accepted"]
    assert not corner.stripe(np.full_like(image, 172), p, n, [], "edge2_front")["accepted"]


def test_corner_uses_both_sides_and_infers_crossing():
    from rinkspace.review import ptz_house_corners as corner
    g = SimpleNamespace(core=None)
    c = SimpleNamespace(project=lambda *args: {"uv": np.array([[200., 300.]]), "status": [0]})
    grid = (None, None, None, np.zeros((2, 3)))
    row = dict(bar0=dict(nx=0., ny=1., accepted=1, vertical=3.),
               edge0_back=dict(nx=-.5, ny=1., x=150., y=275., accepted=1, vertical=1.),
               edge0_front=dict(nx=-.5, ny=1., x=250., y=325., accepted=1, vertical=1.))
    r = corner.intersection(g, c, 0, grid, row, [], 0)
    assert r["accepted"] and r["dx"] == pytest.approx(4.) and r["dy"] == pytest.approx(3.)
    for key, value in (("vertical", 8.), ("x", 150.), ("accepted", 0)):
        bad = dict(row, edge0_back=dict(row["edge0_back"], **{key: value}))
        if key == "x":
            bad["edge0_back"].update(x=245., y=320.)
        assert not corner.intersection(g, c, 0, grid, bad, [], 0)["accepted"]


def test_corner_same_x_interpolation_is_independent_of_bar_and_does_not_extrapolate():
    from rinkspace.review import ptz_house_corners as corner
    refs = dict(F1_a=[50., 100., -3.], F2_a=[250., 100., 1.],
                B0=[100., 300., 1.], B1=[200., 300., 3.])
    row = dict(bar2=dict(accepted=1, x=150., y=200., vertical=4.),
               F1=dict(accepted=1), F2=dict(accepted=1))
    r = corner.local_test(row, "bar2", refs)
    assert r["predicted"] == pytest.approx(.5)
    assert r["relative"] == pytest.approx(3.5)
    row["bar2"]["vertical"] = -10.
    assert corner.local_test(row, "bar2", refs)["predicted"] == pytest.approx(.5)
    for x, y in [(205., 200.), (150., 305.), (40., 100.)]:
        row["bar2"].update(x=x, y=y)
        assert not corner.local_test(row, "bar2", refs)


def test_corner_model_sign_units_and_invariance_to_duplicate_frames():
    from rinkspace.session import ptz_corner_fit as joint
    rows = [dict(name=str(i), kx=kx, kz=kz, station=s, relative=kx*(2.+(s-.5)*3.)+kz*4.)
            for i, (kx, kz, s) in enumerate(((1., -2., .1), (1., -2., .9), (-1., -1., .2), (2., -3., .8)))]
    for cohort in (rows, rows+rows[:1]*30):
        A, y, w, fits = joint.profile(cohort)
        np.testing.assert_allclose(fits["all"], [2., 3., 4.], atol=1.e-6)
        np.testing.assert_allclose(w.sum(), 4.)
    x = np.zeros((2, 3))
    changed = joint.shifted_xyz(x, np.array([0., 1.]), np.array([2., 3., 4.]), 1.)
    np.testing.assert_allclose(changed, [[.005, 0., .004], [.035, 0., .004]])
    assert not x.any()


def test_projected_wall_needs_a_visible_cell_at_the_exact_pts():
    from rinkspace.session import ptz_corner_fit as trial

    def board(name, stations):
        return np.c_[stations, np.full(len(stations), 2. if name == "foot" else 1.), stations*0.]

    def project(core, indices, xyz):
        assert np.unique(indices).size == 1
        return {"uv": xyz[:, :2], "status": indices > 0}

    g = SimpleNamespace(core=None, period=10., exact=board,
                        paths={"foot": dict(label="board.bottom", layer="board"),
                               "top": dict(label="board.top", layer="board")})
    pts = np.array([[4.5, 1.5], [4.5, .9], [4.5, 2.1], [4.5, 1.5]])
    hit = trial.board_hits(g, SimpleNamespace(project=project), np.array([0, 0, 0, 1]), pts)
    np.testing.assert_array_equal(hit, [True, False, False, False])


def test_material_correction_needs_image_and_temporal_evidence():
    from rinkspace.review import ptz_material_audit as m
    n = 9
    d = dict(row=np.arange(n), frame=np.arange(n), path=np.zeros(n, int), candidate=np.ones(n, int),
             names=np.array(["review_stripe_pair", "native", "reviewed_prior_source"]), mat=np.zeros(n, int),
             locked=np.zeros(n, bool), board=np.zeros(n, bool), board_both=np.zeros(n, bool),
             signed=np.full(n, 14.), signed_control=np.full(n, 13.), gap=np.ones(n), control_gap=np.ones(n),
             original_line=np.ones(n, bool), candidate_line=np.ones(n, bool), next=np.full(n, 7.),
             duplicate=np.full(n, 15.), n=np.tile([0., 1.], (n, 1)))
    t = dict(state=np.zeros((n, 21), int), offset=np.zeros((n, 21)), deep=np.zeros(n, bool))
    t["state"][:, 12:] = 2
    t["state"][0, 19:] = 0
    t["state"][1, 13:19] = 0
    d["candidate_line"][2] = False
    d["locked"][3] = True
    d["duplicate"][4] = 2.
    d["mat"][5:7] = [1, 2]
    d["board"][7] = d["board_both"][7] = t["deep"][7] = True
    out = m.classify(d, t, np.empty((0, 10)))
    assert out["reason"].tolist() == ["unresolved", "unresolved", "mixed", "protected", "mixed",
                                     "protected", "protected", "off_ice", "rebind"]
    columns = np.zeros((7, 10))
    columns[:, [0, 5, 9]] = [8., 15., 1.]
    columns[:, 3] = np.arange(7)*80.
    assert m.classify(d, t, columns)["reason"][-1] == "real_displacement"


def test_native_column_search_retains_a_real_displacement_near_bottom():
    from rinkspace.review import ptz_material_audit as m
    y = np.arange(1080.)
    image = np.broadcast_to((180.-19.*np.exp(-.5*((y-1057.)/4.)**2))[:, None], (1080, 240))
    result = m.stripe_columns(image, [[30, 1030, 60, 1080]], np.array([45, 150]), np.array([1070., 1070.]))
    assert result[:, -1].tolist() == [0., 1.]
    assert result[1, 2] == pytest.approx(1057., abs=.1)


def test_material_address_and_camera_contribution_are_reversible():
    from rinkspace.review import ptz_material_audit as m
    c = SimpleNamespace(pts=np.array([256, 512]))
    a = dict(row=np.arange(2), frame=np.arange(2), path=np.zeros(2, int), uv=np.eye(2), weight=np.ones(2),
             keep=np.ones(2, bool), fixed=np.zeros(2, bool))
    st = np.array([.2, .7])
    d = dict(index=np.arange(2), row=a["row"], path=a["path"], xy=a["uv"], weight=a["weight"],
             frame=a["frame"], locked=np.zeros(2, bool), reason=np.array(["rebind", "mixed"]), pts=c.pts,
             target=np.ones(2, int), station=st, target_s=1.-st, original_line=a["keep"],
             candidate_line=a["keep"], duplicate=np.full(2, 5.))
    ii, updated, loc, r = m.revised(a, st, c, d)
    assert ii.tolist() == [0, 1] and loc.tolist() == [.8] and r.tolist() == [0]
    assert updated["path"].tolist() == [1] and a["path"].tolist() == [0, 0]
    np.testing.assert_array_equal(updated["uv"], a["uv"][:1])
    with pytest.raises(ValueError, match="stale"):
        m.revised(a, st, c, dict(d, pts=c.pts+1))
    rows = [(sparse.eye(2, format="csr"), np.array([4., 5.]), np.array([2., 3.]), np.array([False, True]))]
    H, b = m.alter(sparse.eye(2), np.zeros(2), 1., rows)
    np.testing.assert_allclose(H.diagonal(), [5., 4.])
    np.testing.assert_allclose(b, [-8., -15.])
    K, h = m.alter(H, b, -1., rows)
    np.testing.assert_allclose(K.toarray(), np.eye(2))
    np.testing.assert_allclose(h, 0.)


def test_annular_pixels_need_the_same_branch_on_a_separate_frame():
    from rinkspace.session import ptz_zoom_fit as zoom
    data = np.zeros((8, 11))
    data[:, :4] = [[1, 0, 17, 6], [1, 1, 17, 6], [2, 0, 17, 0], [2, 1, 17, 6],
                   [3, 0, 10, 2], [3, 0, 10, 2], [4, -1, 14, 6], [4, 0, 14, 6]]
    data[:-1, -1] = 1.
    assert zoom.paired(data).tolist() == [1]


def test_zoom_rates_use_real_seconds_and_short_shots_have_no_cross_cut_motion():
    from rinkspace.session import ptz_zoom_fit as zoom
    t = np.array([0., .02, .06, .08])
    pose = lambda core, x: dict(pan=x*.25, tilt=-x, log_f=2*x, fx=np.exp(2*x), status=np.zeros(len(x), int))
    for n in (1, 4):
        c = SimpleNamespace(time=t[:n], pts=np.rint(t[:n]*12800).astype(np.int64), pose=pose)
        rates, fx = zoom.motion(c, None)
        np.testing.assert_allclose(rates, np.tile([.25, -1., 2.], (n, 1))*(n > 1))
        fast, use = zoom.window(c, rates, [])
        assert fast.sum() == use.sum() == (n if n > 1 else 0)


def test_synchronous_cohort_deduplicates_stripes_and_requires_depth_span():
    from rinkspace.session import ptz_zoom_fit as zoom
    def datum(label, distance, error, probe="direct"):
        r = dict(name="one", pg="test", mount="end", pts=256, zoom=.8, board_n=6, print_n=8,
                 wall_z=40., board_dy=.1, print_dy=-.3, rival=0., probe=probe, label=label, z=distance)
        for name in ("working", "control", "revised", "base", "delay", "focus", "angular",
                     "global_time", "row", "focal_row", "pupil"):
            r[name] = error
        return r
    data = [datum("x", 20., -6., "wide"), datum("x", 20., -3.), datum("y", 34., 1.)]
    assert not zoom.synchronous(data[:2])
    assert not zoom.synchronous([data[0], datum("z", 22., 1.)])
    assert not zoom.synchronous([data[0], dict(data[2], print_n=2)])
    assert zoom.synchronous(data)[0]["base"] == -7.
    data.append(dict(data[2], pts=512, row=np.nan))
    stats = zoom.comparisons(data)
    item = next(r for r in stats if r["cohort"] == r["depth"] == "all" and r["probe"] == "direct"
                and r["mode"] == "row" and r["speed"] == "fast")
    assert item["missed"] == item["pairs"] == 1
    assert item["before"] == item["after"] == 2.


def test_physical_sites_reject_gaps_and_keep_wrapped_arcs_together():
    from rinkspace.review import ptz_edge_motion as edge
    rows = np.array([[1, 2, -1, .100, 600, -2., 3], [1, 2, -1, .108, 632, -1., 4],
                     [1, 2, -1, .120, 760, -1., 6], [1, 2, -1, .124, 792, 4., 7]])
    sites = edge.stations(rows)
    np.testing.assert_allclose(sites[:, 0], [25, 26, 27])
    np.testing.assert_allclose(sites[1], [26, 3, 4, .5, -1.5])
    rows[:, 2:4] = np.array([[0, .98], [0, .99], [0, 0], [0, .01]])
    rows[:, 4:6] = np.column_stack([np.arange(0, 128, 32), np.zeros(4)])
    np.testing.assert_array_equal(edge.stations(rows)[:, 0], [98, 99, 0, 1])
    rows[:, 2] = [0, 0, 1, 1]
    blocks = edge.resample(rows, 4)
    assert not np.any((blocks[:, 4] < 5) & (blocks[:, 5] >= 5))


def test_edge_motion_rejects_competing_peaks_before_consensus(monkeypatch):
    from rinkspace.review import ptz_edge_motion as edge
    from rinkspace.review import ptz_house_depth as depth
    stripe = np.array([[0, 2, .4, 25, 600., 602., 6., 9., 1., 1.],
                       [0, 2, .5, 57, 630., 634., 6., 9., 1., 1.],
                       [0, 2, .6, 89, 670., 705., 6., 9., 1., 1.]])
    monkeypatch.setattr(depth, "alternatives", lambda *a:(np.array([10., 2., 30.]), np.array([4, 4, 5])))
    good, audit = edge.ice_pixels(None, None, stripe, np.empty((0, 9)))
    np.testing.assert_array_equal(audit[:, -1], [1, 0, 0])
    np.testing.assert_allclose(good, [[0, 2, -1, .4, 25, 2., 0]])


def test_vertical_support_does_not_imply_full_ptz_or_two_depths():
    from rinkspace.session import ptz_edge_motion as motion
    j = np.zeros(9, int)
    board = np.arange(9) < 3
    xy = np.c_[np.arange(9)*64., np.zeros(9)]
    w = motion.support(j, board, xy, np.where(board, 1., 2.), np.zeros((9, len(motion.TERMS))))
    assert w[0, 9] and w[0, 10] == 1.5
    p = np.array([[0, pid, side, .3, i*96, 2.-pid, i, z] for i in range(6)
                  for pid, side, z in [(0, 0, 8.), (0, 1, 16.), (1, -1, 13.)]])
    a = dict(wall=w, sites=np.empty((0, len(motion.SITE))), rates=np.array([[.1, .1, -.7]]),
             idx=[0], pts=[512], fx=[6000.], points=p, labels=["circle", "band"])
    base = dict(name="one", pg="example", mount="main")
    assert not motion.expose(base, a, set())[2]
    p[p[:, 1] == 1, -1] = 14.
    result = motion.expose(base, a, set())[2][0]
    assert result["supported"] and not result["full_pair"] and result["difference"] == 1.
    assert not motion.support(j, board, xy/10., np.zeros(9), np.zeros((9, len(motion.TERMS))))[0, 9]


def test_replay_speeds_do_not_bridge_an_unsupported_exposure():
    from rinkspace.session import ptz_edge_motion as motion
    t = np.arange(15)/60.
    def pose(core, time):
        return dict(pan=time, tilt=-time, log_f=.75*time, fx=np.exp(.75*time), status=np.zeros(len(t), int))
    c = SimpleNamespace(pts=np.arange(15)*256, time=t, pose=pose)
    rates, _ = motion.replay_rates(c, None, np.arange(15) != 7)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(rates[:, 2])), [3, 11])
    np.testing.assert_allclose(rates[[3, 11], 2], .75)


def test_same_columns_are_insufficient_and_dense_interpolation_does_not_add_support():
    from rinkspace.session import ptz_edge_motion as motion
    def block(key, columns=5, row=960.):
        x = np.zeros((5, len(motion.SITE)))
        x[:, 2] = -1
        x[:, 4] = np.arange(5) % columns
        x[:, 5] = x[:, 4]+1
        x[:, 8] = np.arange(5)*48.
        x[:, 9] = row
        return {}, x, key+np.arange(5), np.zeros((5, 8))
    a = block(10)
    assert motion.overlap(a, block(10), "reverse_close")
    assert motion.overlap(a, block(20), "reverse") is None
    assert motion.overlap(a, block(10, columns=2), "reverse") is None
    assert motion.overlap(a, block(10, row=400.), "reverse_close") is None


def test_brightness_dip_requires_two_visible_flanks_and_excludes_occlusions():
    from rinkspace.review import ptz_edge_motion as edge
    y = np.arange(180)
    image = np.tile((176.-14.*np.exp(-.5*((y-154.5)/5.)**2)+.04*y)[:, None], (1, 80))
    r = edge.dip(image, 40, 164., 155., [])
    assert r[-1] and abs(r[0]-154.5) < .05
    assert not edge.dip(image[:161], 40, 164., 155., [])[-1]
    assert not edge.dip(image, 40, 164., 155., [[30, 155, 55, 169]])[-1]


def test_synchronous_columns_require_individual_depth_and_exact_sensor_neighbours():
    from rinkspace.session import ptz_edge_motion as motion
    p = np.array([[0, pid, side, .3, i*32+25-pid, dy, i, z] for i in range(4)
                  for pid, side, z, dy in [(0, -1, 10., -6.), (1, 1, 16., 3.)]])
    a = dict(points=p, labels=["band", "circle"])
    r = dict(name="one", pg="test", mount="end", frame=0, pts=512, zoom=-.7, fast=1, supported=1,
             near="band", near_side=-1, far="circle", far_side=1, difference=-9.)
    c = motion.common_columns(a, [r])[0]
    assert c["resolved"] and c["common"] == 4 and c["delta"] == -9.
    p[1, 7] = 15.9
    assert motion.common_columns(a, [r])[0]["common"] == 3
    p[3, 4] -= 1
    c = motion.common_columns(a, [r])[0]
    assert not c["resolved"] and c["common"] == 2 and np.isnan(c["delta"])


def test_shot_site_contrast_removes_station_offset_and_equalises_frame_mass():
    from rinkspace.session import ptz_edge_motion as motion
    blocks = []
    for i in range(6):
        base = dict(name="shot", zoom=.15*i)
        n = 2 if i < 5 else 1
        data = np.zeros((n, len(motion.SITE)))
        delta = np.zeros((n, 8))
        delta[:, 0] = [5., -3.][:n]
        blocks.append((base, data, np.arange(n), delta))
    _, vals, weights, _, _, _, count = motion.contrasts(blocks)
    assert count == 6 and np.all(vals == 0.)
    np.testing.assert_allclose([weights[:2].sum(), weights[-1], weights.sum()], [1/6, 1/6, 1.])


def test_arc_clearance_requires_both_edges_and_preserves_ambiguous_columns(tmp_path, monkeypatch):
    from rinkspace.review import ptz_edge_motion as edge, ptz_house_depth as depth
    cols = 24+32*np.arange(5)
    arc = np.array([[0, 0, 1, .1, x, 3., i, 30.] for i, x in enumerate(cols)])
    band = np.array([[0, 2, -1, .2, x+1, -5., i, 20.] for i, x in enumerate(cols)])
    clock = np.array([1024])
    (tmp_path/"sites").mkdir()
    (tmp_path/"native").mkdir()
    np.savez(tmp_path/"sites"/"one.npz", points=np.vstack((arc, band)), labels=["r:outer", "r:middle", "b"],
             wall=np.ones((0, 12)), idx=np.array([0]), pts=clock, fx=[5000.], rates=np.ones((1, 3)))
    raw = np.array([[0, 0, 1, x, .1, 900., 903., 882., 880.] for x in cols])
    np.savez(tmp_path/"native"/"one.npz", ring=raw)
    monkeypatch.setattr(edge, "field", lambda w:SimpleNamespace(core=SimpleNamespace()))
    v = SimpleNamespace(name="one", pg="test", mount="end", camera=lambda:SimpleNamespace(pts=clock), w={})
    def alternate(g, c, pid, j, uv):
        d = np.full(5, 12.)
        if pid == 1:
            d[2] = 2.
        return d, np.full(5, 2)
    monkeypatch.setattr(depth, "alternatives", alternate)
    row = edge.paired_columns(v, tmp_path)[0]
    assert row["columns"] == 5 and row["clear"] == 4 and row["rivals"] == "b"
    assert row["resolved"] and row["outer"] == -8. and row["mate"] == -7. and row["average"] == -7.5
    assert not row["supported"]


def test_arc_joint_edges_keep_orientation_and_separate_crossing_and_blur():
    from scipy.special import ndtr
    from rinkspace.review import ptz_arc_scale as arc

    x = np.arange(-24., 136.)
    site = np.zeros((4, 11))
    site[:, 2] = [0, 1, 0, 0]
    site[:, 6:9] = [[101, 122, 155], [170, 149, 116], [101, 122, 155], [101, 122, 155]]
    site[:, 9:] = np.nan
    site[2, 9] = 110.
    strip = 193.+.02*x-39.*(ndtr((x-3.)/2.)-ndtr((x-23.)/2.))
    cross = strip-11.*np.exp(-.5*((x-9.)/4.36)**2)
    rows = arc.fit(dict(site=site, raw=np.vstack((strip, strip, cross, np.full_like(strip, 160.)))))
    np.testing.assert_allclose(rows[:3, 4:6], [[3, 2], [-3, -2], [3, 2]], atol=.06)
    np.testing.assert_allclose(rows[:3, 7], 2., atol=.05)
    assert rows[2, 11] > 10. and rows[2, 8] < rows[2, 17]
    assert rows[:, 14].tolist() == [1, 1, 1, 0]


def test_arc_stripe_control_recovers_subpixel_centre_and_requires_both_flanks():
    from rinkspace.review import ptz_arc_scale as arc

    x = np.arange(-32., 33.)
    band = 160.+.12*x-35.*np.exp(-.5*((x-1.4)/4.)**2)
    m = arc.gaussian(np.stack((band, np.where(x < 7., band, 0.), np.full_like(x, 163.))), np.zeros(3))
    np.testing.assert_allclose(m[0, :3], [1.4, 35., 4.], atol=.05)
    assert m[:, -1].tolist() == [1, 0, 0]


def test_arc_pairing_requires_both_branches_in_the_same_columns_and_well_conditioned_normals():
    from rinkspace.session import ptz_arc_scale as trial

    rows = np.zeros((12, 11))
    rows[:, 2] = np.repeat([0, 1], 6)
    rows[:, 3] = np.tile(np.arange(6)*32, 2)
    rows[:, 5] = 1.
    rays = np.ones((12, 2, 17))
    rays[2, 1, 2] = .3
    bundle = dict(obs=rows, rays=rays)
    keep = trial.accepted(bundle)
    assert keep.sum() == 10 and not keep[2] and not keep[8]
    rows[6:, 3] += 4.
    assert not trial.accepted(bundle).any()
    assert len(trial.coherent(np.arange(7)*32., np.array([[11., 12.]]*6+[[1., 0.]]), 4, 64.)) == 6


def test_arc_scale_design_distinguishes_zoom_states_and_matches_by_shot_frame_column_edge():
    from rinkspace.session import ptz_arc_scale as trial

    obs = np.zeros((5, 11))
    obs[:, 0] = [9100, 9100, 9100, 9100, 9101]
    obs[:, 1] = [0, 0, 0, 0, 2]
    obs[:, 2] = [0, 1, 1, 0, -1]
    obs[:, 3] = [4, 4, 18, 18, 4]
    obs[:, 7:9] = [[4., 5.], [-2., -1.], [3., 2.], [9., 8.], [2., 50.]]
    rays = np.ones((len(obs), 2, 17))
    info = dict(mount="fixed", idx=np.array([9100, 9101]), fx=np.array([8000., 16000.]))
    data, keys, w, labels = trial.matrix([(info, obs, rays), (info, obs[::-1], rays[::-1])])
    assert len(w) == 18 and np.isclose(w.sum(), 2.)
    np.testing.assert_allclose(w[keys[:, 2] == 2], .5)
    np.testing.assert_allclose(data[keys[:, 2] == 2, 0], 2.)
    np.testing.assert_allclose(data[keys[:, 2] == 2, 2+labels.index("fixed_zoom")], np.log(2.))
    a, b = trial.paired_indices(keys)
    assert np.array_equal(keys[a][:, [0, 1, 4, 5]], keys[b][:, [0, 1, 4, 5]])
    np.testing.assert_allclose(data[b, 0]-data[a, 0], -6.)
    with pytest.raises(ValueError, match="unmatched"):
        trial.paired_indices(keys[1:])


def test_arc_radius_trial_preserves_working_paths_and_optical_plane():
    from rinkspace.session import ptz_arc_scale as trial

    g = SimpleNamespace(keys=["a", "b"], paths={"a":dict(parameters=[3, 2, 0, 1.]), "b":dict(parameters=[3, 2, 0, .5])},
                        tables={"cached":1}, marking_plane=np.array([-.0003, 0.]))
    result = trial.resized(g, [0, 1], 60., [-6., -3.])
    assert result.paths["a"]["parameters"][3] == pytest.approx(.999)
    assert result.paths["b"]["parameters"][3] == pytest.approx(.4995)
    assert not result.tables and g.tables and g.paths["a"]["parameters"][3] == 1.
    assert np.array_equal(result.marking_plane, g.marking_plane)


def test_arc_side_audit_does_not_snap_a_historical_point_to_a_nearby_prediction():
    from rinkspace.review import ptz_arc_scale as arc

    im = np.full((60, 100), 135, np.uint8)
    im[:, 50:] = 165
    x = np.array([50., 30.])
    n = np.array([1., 0.])
    assert arc.side_contrast(im, [], x, n)["state"] == "supported"
    assert arc.side_contrast(im, [], x-8*n, n)["state"] == "uncertain"
    assert arc.side_contrast(im, [], x, -n)["state"] == "uncertain"
    assert arc.side_contrast(im, [[50, 26, 70, 46]], x, n)["state"] == "masked"
    assert arc.side_contrast(im, [], x-45*n, n)["state"] == "clipped"


def test_arc_scale_uses_signed_vertical_distance_and_exact_same_columns():
    from rinkspace.session import ptz_arc_scale as trial

    obs = np.zeros((15, 11))
    obs[:, 1] = np.repeat([0, 0, 2], 5)
    obs[:, 2] = np.repeat([0, 1, -1], 5)
    obs[:, 3] = np.tile([0, 16, 32, 48, 80], 3)
    rays = np.ones((15, 2, 17))
    rays[:5, :, 0] = [400, 410]
    rays[5:10, :, 0] = [460, 450]
    rays[10:, :, 0] = 230.
    # Common image translation plus a one percent vertical stretch. The stripe is above the midpoint.
    obs[:, 7:9] = 5.+.01*rays[:, :, 0]
    obs[10:, 8] = 100.
    order = np.random.default_rng(1).permutation(len(obs))
    result = trial.column_scale(obs[order], rays[order])
    assert result["columns"] == 5 and result["delta"] == pytest.approx(-2.)
    assert result["scale"] == pytest.approx(.01) and result["size"] == pytest.approx(.5)
    assert result["scaled"] == pytest.approx(0., abs=1.e-6)
    rays[10:, :, 0] = 435.
    assert not trial.column_scale(obs, rays)
    rays[10:, :, 0] = 230.
    obs[10:, 3] += 1
    assert not trial.column_scale(obs, rays)


def test_arc_cache_refuses_incompatible_programme_marking_plane(tmp_path, monkeypatch):
    from rinkspace.review import ptz_arc_scale as arc

    model = SimpleNamespace(core=SimpleNamespace(), marking_plane=np.array([-.0003, 0.]))
    view = SimpleNamespace(w=dict(geometry=dict(value_sha256="same"), mask_sha256="mask", source_sha256="media",
                                  tb=[1, 90]), camera_sha="ctrl", settings=dict(policy="test"),
                           name="view", pg="programme", mount="main", camera=lambda:SimpleNamespace(pts=np.array([0])))
    monkeypatch.setattr(arc, "field", lambda w:model)
    monkeypatch.setattr(arc, "paths", lambda g, spec:(np.arange(8).reshape(2, 4), 8, 9))
    monkeypatch.setattr(arc, "visibility", lambda *args:np.ones((1, 5), bool))
    monkeypatch.setattr(arc, "scan_key", lambda:"fixture")
    monkeypatch.setattr(arc, "capture", lambda *args:{})
    (tmp_path/"native").mkdir()
    assert arc.scan(view, {}, tmp_path)["window"] == 1
    model.marking_plane = None
    with pytest.raises(ValueError, match="local trial inputs"):
        arc.scan(view, {}, tmp_path)


def test_convergence_same_physical_rays_not_only_screen_or_focal_length():
    from rinkspace.session import ptz_convergence as fit

    plan = dict(focus=.05, x_px=120, y_px=108, ground_m=.10, columns=2)

    def rays(frame, offset=0., ring=0, fx=10000.):
        values = []
        for x in (300, 380, 460):
            station = np.zeros((5, 2))
            station[:, 0] = .01*x
            station[3, 1] = offset
            values.append(dict(x=x, y=500, frame=frame, ring=ring, fx=fx, station=station))
        return values
    a, b = rays(1), rays(3, .05, fx=10499.)
    assert not fit.compatible(a, rays(2, .101), plan)
    assert not fit.compatible(a, rays(2, ring=1), plan)
    assert not fit.compatible(a, rays(2, fx=10501.), plan)
    assert not fit.compatible(a, b[:1], plan)
    result = fit.compatible(a+rays(2), b, plan)
    assert len(result) == 1 and len(result[0]) == 3
    assert len({r[1] for r in result[0]}) == len({r[2] for r in result[0]}) == 3


def test_convergence_signed_separation_uses_both_boundaries_and_one_band():
    from rinkspace.session import ptz_convergence as fit

    frames = np.repeat([0, 1], 5)
    cols = np.full(10, 400.)
    site = dict(j=frames, obs=np.c_[cols, cols], group=np.tile([0, 0, 0, 0, 2], 2),
                side=np.tile([0, 1, 0, 1, 0], 2), paired=np.ones(10, bool),
                branch=np.tile([0, 0, 1, 1, -1], 2))
    site["obs"][-1, 0] += 1.
    indices = fit.intersections(site, 0)
    assert np.array_equal(indices, np.arange(5)[None])
    assert not len(fit.intersections(site, 1))
    y = np.tile([2., 4., 3., 7., -2.], 2)
    assert fit.gap(y+10., indices) == pytest.approx([-6.])


def test_convergence_illumination_and_polarity_for_both_panel_edges():
    from rinkspace.review import ptz_convergence as scan

    raw = np.full((4, 3, 41), 210)
    raw[0, :, 23:] = 150
    raw[1, :, :23] = 150
    raw[2] = raw[0]
    raw[3] = raw[1]
    raw[3, 0, 16:] = 210
    steps = scan.ad_steps(raw, np.array([0, 1, 1, 1]))
    assert np.allclose(steps[:2, 0], 2.5, atol=.1)
    assert np.array_equal(steps[:, -1], [1., 1., 0., 0.])


def test_convergence_flanks_require_narrowing_and_both_polarities():
    from rinkspace.review import ptz_convergence as scan

    grid = np.linspace(-.19, .19, 121)
    cuts = np.tile([0, 0, 1, 500, 500, 200, 25, 0, 3, 0], (5, 1))
    raw = np.broadcast_to(np.where(grid < 0, 150., 180.), (5, 3, len(grid))).copy()
    u = np.array([.8, .84, .88, .92, .96])
    profiles = np.zeros((5, 7, 11))
    profiles[:, :5, 0] = 500.+200.*u
    profiles[:, :5, 5] = 50.*np.sqrt(1.-u*u)
    profiles[:, :5, 7:9] = 1.
    profiles[:, :5, 9] = 20.
    profiles[1, :5, 7] = -.6
    profiles[2, :5, 5] = 21.
    raw[3] = raw[3, :, ::-1]
    fits = np.ones((5, 3, 10))
    fits[4, 1, 0] = 9.
    a = scan.apparent(cuts, profiles, raw, grid)
    b = scan.closure(cuts, profiles, fits, raw, grid)
    assert np.array_equal(a, [1, 0, 0, 0, 1])
    assert np.array_equal(b["status"], [0, 6, 6, 8, 5])


def test_convergence_tail_constraint_includes_new_outliers_and_has_zero_as_fallback():
    from rinkspace.session import ptz_convergence as fit

    baseline = np.zeros(40)
    baseline[:2] = 2.
    probe = np.tile(baseline[:, None], (1, 5))
    probe[2:, 1] += .2
    step = fit.safe_step(lambda d:d-[5., 0., 0., 0.], np.full(4, 10.), dict(guard=probe))
    assert step[0] <= 1.+1.e-5
    assert np.allclose(step[1:], 0., atol=1.e-5)


def test_convergence_opposite_house_uses_its_own_station_pairs_with_locked_frames():
    from rinkspace.session import ptz_convergence as fit

    limits = dict(focus=.05, x_px=128, y_px=108, ground_m=.10, columns=2)

    def second(j, x, err):
        return dict(ring=1, frame=j, x=x, y=700., station=np.full((4, 2), x*.01),
                    residual=np.full(len(fit.MODES), err))
    a = dict(opposite={4:[second(4, 1712, 3.), second(4, 1728, 5.)]})
    b = dict(opposite={8:[second(8, 1712, 2.), second(8, 1728, 2.)]})
    u, v = dict(frame=4, fx=9000., x=80), dict(frame=8, fx=9010., x=86)
    dx = (np.ones(len(fit.MODES)), np.full(len(fit.MODES), -3.))
    row = {}
    fit.compare_other(row, a, b, u, v, dx, limits)
    assert row["other_columns"] == 2
    assert row["matched_second_control"] == 2.
    assert row["between_houses_control"] == -1.
    assert row["line_to_second_control"] == -5.
    missing = {}
    fit.compare_other(missing, a, b, u, dict(v, frame=7), dx, limits)
    assert missing == {"other_columns":0}
    b["opposite"][8][1]["station"][2, 0] += .11
    wrong = {}
    fit.compare_other(wrong, a, b, u, v, dx, limits)
    assert wrong == {"other_columns":0}


def test_convergence_does_not_mix_arm_boundaries_from_another_exposure():
    from rinkspace.session import ptz_convergence as fit

    site = dict(j=np.array([1, 2, 1, 1]), obs=np.full((4, 2), 300.), group=np.zeros(4),
                side=np.array([0, 1, 0, 1]), paired=np.ones(4, bool), branch=np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="mixed boundary"):
        fit.arm_indices(site, 0)


def test_convergence_rail_inclination_uses_both_edges_but_no_ice_or_offset():
    from rinkspace.session import ptz_convergence as fit

    x = np.repeat(np.arange(7)*250., 2)
    x[1::2] += 15.
    s = dict(rail=dict(j=np.full(len(x), 5), uv=np.c_[x, x*0]))
    measured = np.where(np.arange(len(x)) % 2 == 0, 7.+.003*x, 12.-.002*x)
    values = dict(rail=measured[:, None])
    t = fit.rail_tilt(s, values)
    assert t[5]["top"] == pytest.approx(.003)
    assert t[5]["bottom"] == pytest.approx(-.002)
    s["rail"]["uv"][:, 0] *= .2
    assert fit.rail_tilt(s, values) == {}


def test_convergence_never_uses_the_second_rail_as_an_ice_reading():
    from rinkspace.session import ptz_convergence as fit

    c = SimpleNamespace(pts=np.array([100, 356]))
    ice = dict(j=np.ones(4), group=np.repeat([0, 1], 2), paired=np.ones(4, bool),
               obs=np.c_[[100., 120., 1100., 1120.], np.zeros(4)])
    data = dict(ice=np.ones((4, 1)))
    table = {1:dict(relative=np.array([2.]))}
    tilt = {1:dict(top=-.005, bottom=-.003)}
    rows = list(fit.inclination_table({}, c, dict(ice=ice), data, table, tilt))
    assert rows[0]["pts"] == 356
    assert rows[0]["observed"] == 2.
    assert rows[0]["predicted"] == pytest.approx(4.)
    assert rows[0]["remaining"] == pytest.approx(-2.)


def test_transverse_band_reads_two_flanks_and_rejects_nearby_duplicate_or_occlusion():
    from rinkspace.review import ptz_transverse as image

    x = np.arange(-28., 29.)
    dip = 22.*np.exp(-.5*((x-1.25)/3.)**2)
    raw = np.full((4, 3, len(x)), 128.)
    raw[:, 0] = 185.+.05*x-dip
    raw[1, 0] -= 18.*np.exp(-.5*((x+14.)/2.)**2)
    raw[2, 0] = 192.
    b = image.band_flanks(raw, np.array([True, True, True, False]))
    assert np.array_equal(b["valid"], [1, 0, 0, 0])
    assert b["shift"][0] == pytest.approx(1.25, abs=.05)
    assert b["left"][0] < 0 < b["right"][0]


def test_transverse_short_rail_uses_local_white_shoulder_before_blue_print():
    from rinkspace.review import ptz_transverse as image

    raw = np.full((4, 2, 3, 3, 61), 128, np.uint8)
    raw[:, :, :, 0] = 178
    raw[:, 0, :, 0, 18:29] = 63
    raw[:, 0, :, 1, 18:29] = 157
    raw[:, 0, :, 0, 40:] = 71
    raw[:, 0, :, 1, 40:] = 159
    raw[:, 1, :, 1, 18:29] = 105
    raw[1, 0, :, 1, 18:29] = 118
    raw[2, 0, 1, 1, 18:23] = 128
    safe = np.ones((4, 2), bool)
    safe[3] = False
    short = dict(raw=raw, usable=safe)
    top, bottom = [image.colour_edges(short, side) for side in range(2)]
    assert np.array_equal(top[:, 3], [1, 0, 0, 0])
    assert top[0, 0] == pytest.approx(1.5, abs=.08)
    assert bottom[0, 0] == pytest.approx(-1.5, abs=.08)
    assert top[0, 1] == pytest.approx(11., abs=.16)
    assert not bottom[-1, 3]


def test_transverse_upright_requires_isolated_outward_contrast():
    from rinkspace.review import ptz_transverse as image

    samples = np.full((4, 65), 65, np.uint8)
    samples[:, 36:] = 180
    samples[1] = samples[1, ::-1]
    samples[2, 15:22] = 180
    d, ok = image.vertical_step(samples, np.array([1, 1, 1, 0], bool))
    assert d[0] == pytest.approx(3.5)
    assert np.array_equal(ok, [1, 0, 0, 0])


def test_transverse_roll_preserves_physical_pivot_axis_and_lever():
    from rinkspace.review.ptz_inputs import Camera
    from rinkspace.session import ptz_transverse as trial

    rig = np.zeros(43)
    rig[:9] = np.eye(3).ravel()
    rig[9:15] = [0., 0., 1., 1., 0., 0.]
    rig[15:22] = [.1, .2, .01, .002, .003, .004, .005]
    c = Camera(np.arange(3), rig, np.zeros((7, 3)), np.arange(3)*.02, -.04, .02)
    a = trial.rotate(c, [5., 2., -4., 1.])
    R = a.rig[:9].reshape(3, 3)
    assert np.allclose(R.T@R, np.eye(3))
    assert np.allclose(R.T@a.rig[12:15], c.rig[12:15])
    assert np.allclose(R.T@a.rig[18:21], c.rig[18:21])
    assert np.allclose(a.rig[35:38], [-.004, .001, .002])
    assert c.rig[37] == 0. and a.ctrl is c.ctrl


def test_transverse_matched_slopes_use_the_same_screen_interval_for_each_material():
    from rinkspace.session import ptz_transverse as trial
    from collections import defaultdict

    x = np.arange(0., 1700., 100.)
    obs = np.c_[x, np.full(len(x), 890.)]
    wall = np.repeat(x[2:13:2]+5., 2)
    grid = np.arange(-28., 29.)
    raw = np.zeros((len(x), 3, len(grid)))
    raw[:, 0] = 180.-20.*np.exp(-.5*(grid/4.)**2)
    j = np.zeros(len(x), int)
    sites = dict(ice=dict(obs=obs, j=j, group=j+2), rail=dict(j=np.zeros(len(wall), int), uv=np.c_[wall, wall*0]))
    capture = dict(raw=raw, safe=np.ones(len(x), bool), stripe_j=j, obs=obs)
    values = dict(ice=(.002*x+100.*(x>1300.))[:, None], rail=(-.003*wall)[:, None])
    table = defaultdict(dict)
    notes, _ = trial.line_features(sites, values, capture, table, [])
    assert notes[0]["paired"] == 6 and notes[0]["max_dx"] == 5.
    assert table[0]["band_slope"][0] == pytest.approx(2.)
    assert table[0]["wall_slope"][0] == pytest.approx(-3.)
    assert table[0]["slope_difference"][0] == pytest.approx(5.)


def test_transverse_revisits_do_not_interpolate_across_occlusion_or_reuse_frames():
    from rinkspace.session import ptz_transverse as trial

    grid = np.arange(-28., 29.)
    s = np.arange(48)/48.
    x = np.concatenate([50+16.*s*48.+k for k in (0., 360., 800.)])
    j = np.repeat(np.arange(3), len(s))
    raw = np.zeros((len(j), 3, len(grid)))
    raw[:, 0] = 180.-30.*np.exp(-.5*(grid/4.)**2)
    data = dict(stripe_j=j, obs=np.c_[x, np.full(len(x), 930.)], raw=raw, safe=np.ones(len(j), bool))
    sites = dict(ice=dict(group=np.full(len(j), 2), station=np.tile(s, 3)))
    values = dict(ice=np.tile((j*2.)[:, None], (1, len(trial.MODES))))
    cam = SimpleNamespace(pts=np.array([1000, 1256, 1512]), time=np.arange(3)*.02,
                          pose=lambda core, time:{"fx":np.full(len(time), 10000.)})
    field = SimpleNamespace(core=object())
    rows = list(trial.revisits(cam, field, sites, data, values))
    assert len(rows) == 1
    assert rows[0]["start"] == 1000 and rows[0]["end"] == 1512
    assert rows[0]["control"] == pytest.approx(4.)
    data["safe"] = (j == 0) | (np.tile(np.arange(len(s)), 3) % 4 == 0)
    assert not list(trial.revisits(cam, field, sites, data, values))


def test_transverse_roll_proposal_separates_wall_and_line_and_respects_readout():
    from rinkspace.session import ptz_transverse as trial

    c = SimpleNamespace(rig=np.zeros(43), time=np.arange(12)*.02)
    c.rig[37] = .019
    table = {j:dict(band_slope=np.array([1., 0., 0., 0., 0., -1., 0., 0., 0.]),
                    wall_slope=np.array([-3., 0., 0., 0., 0., -1., 0., 0., 0.]),
                    gap=np.array([7., 0., 0., 0., 0., 0., -1., 0., 0.])) for j in range(10)}
    plan = dict(scale=[3]*8, limit=[6]*8, min_overlap=8)
    params = trial.propose(c, table, plan)
    assert params["band_roll"][4] == pytest.approx(1.)
    assert params["wall_roll"][4] == pytest.approx(-3.)
    assert params["joint"][5] == pytest.approx(1.)
    assert np.all(params["pose"][5:] == 0.)
    assert np.all(params["timed"][6:] == 0.)
    assert np.array_equal(params["control"], np.zeros(8))
