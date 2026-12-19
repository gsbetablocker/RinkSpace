import numpy as np
import pytest

from rinkspace.session import ptz_local_zoom as local, ptz_resection as nav, ptz_recovery as recovery
from rinkspace.review import ptz_protection as checks, ptz_verification as verify, ptz_comparison as comparison


def model():
    r = np.zeros(43)
    r[:9] = np.eye(3).ravel()
    r[24], r[26], r[27], r[38] = 4000.0, 959.5, 539.5, np.log(3800.0)
    r[31:37] = [-0.1, 0.05, 0.01, 0.04, 0.0003, 0.001]
    r[37] = 0.007
    r[39:43] = [0.08, -0.04, 0.0001, 0.0004]
    new = r.copy()
    new[31:37] += [0.04, -0.02, -0.02, 0.01, 0.0001, -0.0004]
    new[39:43] += [0.01, 0.001, 0.0005, 0.001]
    return r, new, nav.localized_rig(r, new, (1900.0, 2400.0))


def test_both_transition_ends_are_flat_to_second_order():
    w = nav.lens_weight(np.array([-1.0, 0.0, 0.5, 1.0, 2.0]), 0.0, 1.0)
    np.testing.assert_array_equal(w, [1.0, 1.0, 0.5, 0.0, 0.0])
    for t in [1.0e-3, 1.0e-4]:
        assert max(abs(nav.lens_weight(t, 0.0, 1.0) - 1.0), nav.lens_weight(1.0 - t, 0.0, 1.0)) < 11.0 * t**3


def test_support_comes_from_reference_and_other_visible_focal_ranges():
    r, s, m = model()
    a, b = nav.zoom_limits(r, [1810.0, 7900.0], [3100.0, 2230.0], 9000.0)
    assert a == 1810.0 and a < b < 2230.0
    assert nav.zoom_limits(r, [1990.0, 7500.0], [3500.0], 9000.0)[1] > b
    with pytest.raises(ValueError):
        nav.zoom_limits(r, [2300.0, 7900.0], [2100.0], 8000.0)
    with pytest.raises(ValueError):
        nav.localized_rig(r, s, [2200.0, 4500.0])


def test_exact_normal_focal_range_and_full_wide_replacement():
    r, s, m = model()
    np.testing.assert_array_equal(r, m[:43])
    np.testing.assert_array_equal(nav.lens_increment(m, np.log([2400.0, 2600.0, 3300.0, 8000.0])), 0.0)
    x = np.geomspace(1300.0, 1900.0, 64)
    np.testing.assert_allclose(nav.lens_domain(m, x)[0], nav.lens_domain(s, x)[0], atol=1.0e-12)
    z = np.geomspace(2400.0, 12150.0, 127)
    np.testing.assert_array_equal(nav.lens_domain(m, z)[0], nav.lens_domain(r, z)[0])


def test_interval_bound_catches_interior_failure():
    _, _, m = model()
    m[45:] = 0.0
    m[49] = -30.0
    x = np.geomspace(1900.0, 2400.0, 20001)
    margin = nav.lens_domain(m, x)[0]
    assert min(margin[[0, -1]]) > 0.35
    assert local.safety(m, x.min(), x.max()) <= margin.min() < 0.35


def test_tangential_and_radial_interval_bound():
    rng = np.random.default_rng(321)
    _, _, m = model()
    for _ in range(6):
        m[45:] = rng.normal(0, 0.05, 12)
        m[26:31] = [941.0, 560.0, -0.02, -13.0, 21.0]
        x = np.geomspace(1310.0, 7280.0, 27071)
        assert local.safety(m, 1310.0, 7280.0) <= nav.lens_domain(m, x)[0].min() + 1.0e-10


def test_bounded_projection_has_direction_and_rank():
    a = np.eye(3)
    y = np.array([1.0, 0.0, 0.0])
    assert recovery.bounded_response(a, y, a[0]) == pytest.approx(5.0)
    assert recovery.bounded_response(a, y, -a[0]) == pytest.approx(3.0)
    assert recovery.bounded_response(a[1:], y[1:], a[0]) is None


def test_conflicting_strokes_are_never_pooled():
    assert verify.complementary(1.2, None) == 1.2
    assert verify.complementary(None, -5.2) == -5.2
    assert verify.complementary(-5.0, 3.0) is None


def test_stroke_reread_uses_pixels_and_excludes_occlusion():
    outline = [np.array([[102.0, 50.0], [102.0, 210.0], [182.0, 210.0], [182.0, 50.0], [102.0, 50.0]])]
    image = np.full((1080, 1920), 200, np.uint8)
    image[50:210, 108:188] = 10
    v = verify.stroke_samples(outline, image, [], 0, 0)
    assert v and v[0] == pytest.approx(5.5, abs=0.25)
    assert verify.stroke_samples(outline, image, [[60, 30, 240, 260]], 0, 0) is None


def test_no_release_while_conflicts_remain():
    spec = dict(peak=1.5, margin=0.35, outside_windows=2, lost=3, wide_windows=4)
    h = dict(
        peak=1.5,
        sustained=0,
        margin=0.35,
        shared=True,
        complete=True,
        restored=3,
        new_lost=0,
        trusted_worse=0,
        additional=0,
        all_worse=0,
        outside=0,
        outside_checked=2,
        explained=4,
        wide=0,
        all_new_severe=0,
        navigation=[dict(passed=True)],
    )
    assert checks.adjudicate_gate(spec, h)["release"]
    assert not checks.adjudicate_gate(spec, dict(h, wide=1))["release"]
    result = checks.adjudicate_gate(spec, h)
    assert not comparison.release_with_lineage(result, dict(passed=False))["release"]
    assert not comparison.release_with_lineage(dict(result, release=False), dict(passed=True))["release"]
    assert comparison.release_with_lineage(result, dict(passed=True))["release"]
    for key, value in dict(
        shared=False,
        peak=1.501,
        restored=2,
        new_lost=1,
        margin=0.349,
        additional=1,
        outside=1,
        outside_checked=1,
        trusted_worse=1,
        explained=3,
    ).items():
        assert not checks.adjudicate_gate(spec, dict(h, **{key: value}))["passed"]


def test_local_cpu_camera_row_model_and_jacobian():
    from rinkspace.core.native import local_lens_core

    try:
        core = local_lens_core()
    except FileNotFoundError:
        pytest.skip("external compiled CPU projection")
    original, conditioned, model57 = model()
    for rig in [original, conditioned, model57]:
        rig[9:15] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        rig[25] = 2.0
    for focal, ref in [(1400.0, conditioned), (1900.0, conditioned), (2400.0, original), (3100.0, original)]:
        ctrl = np.tile([0.0, 0.0, np.log(focal)], (9, 1))

        def snapshot(r):
            value = core.evaluate_motion_camera(r, ctrl, -0.08, 0.02, [0.0])
            assert value["status"][0] == 0
            return value["values"]

        np.testing.assert_allclose(snapshot(model57), snapshot(ref), rtol=1.0e-13, atol=1.0e-13)
    ctrl[:, 2] = np.log(2150.0) + 0.016 * (np.arange(9) - 4)
    xy = np.array([[0.13, 0.06, 1.0], [-0.27, -0.04, 1.0]])

    def project(v):
        return core.project_motion(model57, ctrl, -0.08, 0.02, 1080, 0.0, v)["uv"]

    r = core.project_motion_xyz_jacobian(model57, ctrl, -0.08, 0.02, 1080, 0.0, xy)
    assert not r["status"].any()
    expected = np.stack([(project(xy + h) - project(xy - h)) * 5.0e5 for h in 1.0e-6 * np.eye(3)], axis=2)
    np.testing.assert_allclose(r["jacobian_xyz"], expected, atol=0.001, rtol=1.0e-5)


def test_lineage_blocks_return_to_an_older_blind_spot():
    a = ("ring_contour", "circle", 256)
    b = ("rail_offset", "bottom", 512)
    z = ("row_p95", "", 512)
    original = {a: (15.0, 8.0)}
    previous = {a: (10.0, 8.0), b: (-4.5, 4.0), z: (14.0, 8.0)}
    counts, changes = comparison.lineage_differences(original, previous, original, original, 256)
    assert counts["severe"] == counts["lost"] == counts["matched"] == 1
    assert [(r["change"], r["fixed_state"]) for r in changes] == [("severe", "above"), ("lost", "unread")]
    assert changes[1]["final"] is None
    assert not comparison.lineage_differences(original, previous, original, previous, 256)[1]


def test_lineage_keeps_address_span_and_detects_earlier_good_pixels():
    prior = {("ring_contour", "outer", i): (7.0, 8.0) for i in (100, 356, 612)}
    final = {a: (8.2, 8.0) for a in prior}
    counts, changes = comparison.lineage_differences(prior, prior, prior, final, 256)
    assert counts["severe"] == 1
    assert changes[0]["fixed_state"] == "below"
    assert (changes[0]["first_pts"], changes[0]["last_pts"]) == (100, 612)



def test_precandidate_guard_protects_exact_address_and_allows_recovery():
    from rinkspace.session import ptz_candidate as policy

    m = ("rail_offset", "bottom", 1701)
    t = ("reversal", "right.y", 1957)
    a = {m: (3.6, 4.), t: (-1.2, .9)}
    b = {m: (3.9, 4.), t: (-1.3, .9)}
    assert not policy.additional_harm(a, b, a)
    assert policy.additional_harm(a, b, {m: (4., 4.)}) == [(*m, "new"), (*t, "lost")]
    assert policy.additional_harm(a, b, {t: (-1.7, .9)}) == [(*t, "worse")]
    assert not policy.additional_harm(a, b, {m: (3.5, 4.), t: (-.88, .9)})


def test_grid_requires_agreement_on_both_axes_and_independent_arc():
    from rinkspace.session import ptz_candidate as policy

    a = (18., 1., 17.)
    assert policy.grid_consensus([]) == (None, "unread")
    assert policy.grid_consensus([a]) == (None, "single")
    assert policy.grid_consensus([a, (19., 1.25, 18.)]) == (18.5, "confirmed")
    for row in [(18., -2., 18.), (23., 1., 23.), (18., 1., np.nan)]:
        assert policy.grid_consensus([a, row]) == (None, "disagreement")
    assert policy.grid_consensus([a, (17., 2., 25.)]) == (None, "arc_disagreement")
    u = np.array([590., 755., 300., 25., -1.])
    assert policy.footprint_key(u) == policy.footprint_key(u.copy())
    assert len({policy.footprint_key(b) for _, _, b in policy.ring_phases(u, u, None)}) == 3


def test_local_units_need_same_component_neighbours_second_material_and_valid_detector():
    t = np.arange(4) * 256 + 17
    row = dict(first_pts=t[0], last_pts=t[-1], level="check", reason="rail_offset", material="bottom", peak_px=-6.)
    signal = {"r": {"pts": t}, "tables": ([], [], [row]),
              "secondary": {("rail_offset", "bottom", i): (-5., 4.) for i in t}}
    data = dict(name=np.repeat("bottom", 4), axis=np.ones(4, int), frame=np.arange(4),
                signal=np.full(4, -5.), mass=np.ones(4), paired=np.ones(4, bool))
    assert recovery.supported_windows(signal, data)[0].all()
    signal["directions"] = [dict(pts=t[1], material="bottom", axis=1, outcome="projection_conflict")]
    take, units = recovery.supported_windows(signal, data)
    assert take.tolist() == [False, False, True, True]
    assert units[0]["blocked_exposures"] == 1
    data["paired"][2] = False
    assert not recovery.supported_windows(signal, data)[0].any()
    data["paired"][2] = True
    signal["secondary"].pop(("rail_offset", "bottom", t[3]))
    assert not recovery.supported_windows(signal, data)[0].any()


def test_spline_merge_preserves_clock_outside_corrected_support():
    from dataclasses import dataclass, replace

    @dataclass
    class Camera:
        ctrl: np.ndarray
        pts: np.ndarray
        rig: np.ndarray
        first: float = -.04
        dt: float = .02

    c = Camera(np.ones((20, 3)), np.arange(16) * 256, np.arange(43))
    old = recovery.curve.bisect(c)
    x = np.zeros(16)
    x[7] = 1.
    state = dict(delta=np.full_like(c.ctrl, .02), hold=np.zeros(15, bool))
    update = recovery.combine_local(c, old, state, x)
    assert update.dt == old.dt and update.first == old.first
    assert np.array_equal(update.pts, old.pts)
    assert np.array_equal(update.ctrl[:15], old.ctrl[:15]) and np.array_equal(update.ctrl[22:], old.ctrl[22:])
    assert (update.ctrl[18] > old.ctrl[18]).all()
    with pytest.raises(ValueError):
        recovery.combine_local(c, replace(old, rig=old.rig+1), state, x)


def test_partial_print_reads_separate_visible_shapes_and_rejects_occlusion():
    import cv2

    image = np.zeros((1080, 1920), np.uint8)
    rng = np.random.default_rng(706)
    shapes = []
    for x in range(90, 360, 14):
        y = int(rng.integers(212, 242))
        shapes.append(np.array([[x, 190], [x+8, 192], [x+6, y], [x-2, y-3]]))
    cv2.fillPoly(image, [p.astype(np.int32) + (4, -3) for p in shapes], 255)
    image = cv2.GaussianBlur(image, (7, 7), 1.25)
    np.testing.assert_allclose(verify.partial_artwork(shapes, image, [], 0), [4., -3.], atol=.15)
    assert verify.partial_artwork(shapes, image, [(120, 145, 391, 289)], 0) is None
    assert verify.partial_artwork(shapes, image, [], 2) is None



def test_opposed_guard_tracks_actual_material_and_pts():
    from types import SimpleNamespace

    field = SimpleNamespace(paths={0: {"label": "line"}, 1: {"label": "arc:outer"}})
    packet = dict(frame=np.array([1, 1, 2, 1]), path=np.array([0, 1, 1, 1]), family=np.array([2, 2, 2, 3]))
    before = dict(r={"pts": np.array([101, 357, 613])},
                  directions=[dict(pts=357, opposed="arc"), dict(pts=101, opposed="board")])
    assert recovery.disputed_stations(field, packet, before).tolist() == [False, True, False, False]


def test_interstitial_print_never_replaces_original_or_joins_across_a_gap():
    records = {(0, "panel", 1, "dx"): (1.,), (0, "panel", 1, "retry_dx"): (10.,),
               (2, "panel", 1, "retry_dx"): (7.,)}
    reader = verify.direct_reads(records, [], [], np.array([100, 356, 612]), 2)
    assert reader(0, "panel", 1, "dx")[0] == 1.
    assert reader(1, "panel", 1, "dx")[0] is None
    assert reader(2, "panel", 1, "dx")[0] == 7.
    assert reader(2, "panel", 1, "change_dx") == (None,) * 3



def test_secondary_taper_no_trade_and_preserve_rows(tmp_path):
    from rinkspace.session import ptz_candidate as policy
    from rinkspace.review.ptz_inputs import digest
    from rinkspace.review.ptz_report import csv_file

    p = tmp_path / "supplement" / "s01.guarded.csv"
    p.parent.mkdir()
    readings = [dict(reason="rail_offset", material="bottom", pts=100+i*256,
                     initial=x, final=y, limit=4.) for i,(x,y) in enumerate([(3.95,-4.),(-4.,4.1),(4.3,3.2)])]
    csv_file(p, readings)
    item = dict(selected="guarded", final=dict(camera="hash"),
                supplement=dict(version="guarded", camera="hash", selected=digest(p)))
    keys = policy.secondary_targets(tmp_path, "s01", item)
    assert keys == [("rail_offset", "bottom", 100)]
    old = {keys[0]: (-4.1, 4.), "second": (3.9, 4.)}
    assert policy.nontrading(old, {keys[0]: (-3.9, 4.), "second": (3.9, 4.)})
    assert not policy.nontrading(old, {keys[0]: (-3.9, 4.)})
    assert not policy.nontrading(old, {keys[0]: (-3.9, 4.), "second": (4., 4.)})
    assert not policy.nontrading(old, {keys[0]: (-3.9, 4.), "second": (3.9, 5.)})
    assert not policy.nontrading(old, dict(old, blind=(4.7, 4.)))
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        policy.secondary_targets(tmp_path, "s01", item)



def test_supplemental_queue_retains_sign_and_joins_overlapping_visits(tmp_path):
    primary = [dict(programme="p", shot="s", level="check", reason="rail_offset", material="top",
                    first_pts=100, last_pts=356, peak_pts=100, severity=1.1, evidence="measured")]
    readings = [dict(programme="p", shot="s", reason="rail_offset", material="bottom", mount="fixed",
                     primary="", final=x, limit="4", pts=100+i*256) for i,x in enumerate([5, 6, -5, 1, -4.1])]
    stats = comparison.secondary_workload(tmp_path, primary, readings, 256)
    assert stats == dict(primary=1, supplemental_windows=3, expanded=2, expanded_pts=4)
    assert comparison.secondary_workload(tmp_path, primary, [], 256)["expanded"] == 1


def test_isolated_step_does_not_inherit_parent_veto_but_cannot_worsen_it():
    cold = np.array([.8, 1., 4., -1., 1.5, -2.4, -2.4, -5., 7.])
    parent = np.array([4., -5., 6., 2., 3.9, -2.2, -2.2, -5., 7.])
    new = np.array([4., -5.01, 6., 1.9, 4., -2.45, -2.451, -5.26, 3.])
    opposed = np.array([False, False, True, True, False, True, True, True, True])
    risk = recovery.window_guard(cold, parent, new, opposed)
    np.testing.assert_array_equal(risk, [False, True, False, False, True, False, True, True, False])
    new[-1] = np.nan
    with pytest.raises(ValueError):
        recovery.window_guard(cold, parent, new, opposed)


def test_window_guard_preserves_parent_on_an_unrelated_control_span():
    from rinkspace.session import ptz_local_fit as fit

    groups = [dict(ids=np.arange(a, a + 5), value=np.repeat(v, 5), limit=4.) for a, v in
              ((10, 5.), (16, 4.3), (100, 4.1))]
    domains = fit.components(groups, 25)
    assert [len(g) for g in domains] == [1, 2]
    mask = fit.local_domain(domains[0], 150)
    assert len(mask) == 154 and not mask[:80].any() and np.all(mask[102:107] == 1.)
    assert 0. < mask[99] < 1. and not mask[120:].any()


def test_disputed_station_cannot_reduce_an_independent_step_to_a_fraction():
    from scipy import sparse
    from rinkspace.session import ptz_local_fit as fit

    jac = sparse.eye(2, format="csr")
    step = fit.constraints_qp(jac, np.zeros(2), jac, np.array([-.25, -2.]), np.array([.25, 2.]),
                              jac, np.array([1., 1.]))
    np.testing.assert_allclose(step, [.25, 1.], atol=1.e-5)


def test_local_rail_requires_dense_coverage_and_repeated_other_material_support():
    from rinkspace.session import ptz_local_fit as fit

    pts = np.arange(4) * 256 + 512
    r = dict(level="check", reason="rail_offset", material="bottom", first_pts=pts[0],
             last_pts=pts[-1], peak_px=-4.3)
    before = dict(tables=[None, None, [r]], directions=[
        dict(pts=t, material="bottom", axis=1, signal=-4.1, support="ice.B1") for t in pts[:2]])
    primary = {("rail_offset", "bottom", t): (-4.2, 4.) for t in pts}
    dense = dict(primary)

    def result():
        return fit.rail_groups(before, primary, dense, pts)[0]["outcome"]

    assert result() == "supported"
    before["directions"][1]["pts"] = pts[-1]
    assert result() == "single_material"
    before["directions"][0]["outcome"] = "projection_conflict"
    assert result() == "projection_conflict"
    dense.pop(("rail_offset", "bottom", pts[2]))
    assert result() == "coverage"


def test_parent_gains_cannot_hide_new_or_missing_native_addresses():
    from rinkspace.session import ptz_local_fit as fit

    a, b, c = [("rail_offset", "bottom", i) for i in (512, 768, 1024)]
    old = {a: (5., 4.), b: (6., 4.), c: (3.9, 4.)}
    new = {**old, a: (3., 4.)}
    assert fit.compare_parent(old, new) == "accept"
    assert fit.compare_parent(old, {**new, c: (4., 4.)}) == "incumbent_regression"
    del new[b]
    assert fit.compare_parent(old, new) == "incumbent_regression"


def test_ring_and_print_repetitions_do_not_cross_identity_gaps_or_reversed_signs():
    from rinkspace.session import ptz_local_fit as fit, ptz_autofit as auto

    assert auto.ring_disagreement(8., 10., 8., 9., 8.) is None
    assert auto.ring_disagreement(-1., 19., 8., 9., 8.) == "direction"
    assert auto.ring_disagreement(8., 10., 8., 9., None) == "no_contour"
    sites = {("r", 1): (9.,), ("r", 3): (8.,), ("z", 2): (7.,), ("r", 2): (-8.,)}
    assert not fit.repeated(sites, "r", 1, 1., 4.)
    sites["r", 2] = (7.,)
    assert fit.repeated(sites, "r", 1, 1., 4.)
    assert not fit.repeated(sites, "r", 1, 1., 8.)




def test_secondary_lattice_keeps_complete_overlap_and_missing_primary_singletons():
    from rinkspace.review import ptz_dual_grid as grid

    def row(i, signal, primary):
        return dict(programme="p", shot="s", mount="m", reason="rail_offset", material="bottom",
                    pts=123+i*256, primary=primary, final=signal, limit=4.)

    rows = [row(i, -4., 3.5) for i in range(5)]
    rows += [row(i, 4.1, -6.) for i in range(5, 9)] + [row(10, 5., "")]
    old, complete = grid.union(rows, 256)
    assert [r["exposures"] for r in old] == [1]
    assert sorted(r["exposures"] for r in complete) == [1, 5]
    assert ("p", "s", 123) in grid.covered(complete, 256)
    assert ("p", "s", 123+5*256) not in grid.covered(complete, 256)
    with pytest.raises(ValueError):
        grid.union(rows + rows[:1], 256)


def test_dual_pass_requires_completeness_at_identical_addresses_and_strict_limit():
    from rinkspace.review import ptz_dual_grid as dual

    w = dict(programme="p", shot="s", first_pts=16, last_pts=528,
             reason="ice_offset", material="outer/near", status="resolved")
    keys = [("p","s","ice_offset","outer/near",i) for i in (16,272,528)]
    full = dict.fromkeys(keys, (3.99,4.))
    assert dual.score([w],full,256)[0]["dual"]
    assert not dual.score([dict(w,status="partial")],full,256)[0]["dual"]
    full[keys[1]] = (-4.,4.)
    assert not dual.score([w],full,256)[0]["dual"]
    del full[keys[1]]
    assert dual.score([w],full,256)[0]["grid_missing"]==1
    assert not dual.score([w],full,256)[0]["dual"]


def test_joint_median_derivative_retains_even_pair_and_does_not_mix_empty_ticks():
    from rinkspace.session import ptz_joint_repair as jr

    y=np.array([20., -1., 2., 6., 5., -2., -1.])
    M,med=jr.by_median(np.array([1,3,1,1,1,3,3]),y,4)
    np.testing.assert_allclose(med,[np.nan,5.5,np.nan,-1.])
    np.testing.assert_allclose(M@y,[0.,5.5,0.,-1.])
    np.testing.assert_allclose(M.toarray()[3],[0.,.5,0.,0.,0.,0.,.5])


def test_relaxed_capacity_proves_mixed_material_conflict_without_a_knot_prior():
    from scipy import sparse
    from rinkspace.session import ptz_joint_repair as jr

    # At this exposure a sum of two protected projections bounds the target.
    A=sparse.csr_matrix([[1.,1.,0.],[1.,-1.,0.],[0.,0.,1.]])
    goal=sparse.csr_matrix([[1.,0.,0.]])
    hi=np.array([.2,.4,5.])
    gap,active,prices=jr.capacity(A,-hi,hi,goal,np.array([1.2]))
    assert gap == pytest.approx(.9)
    assert {i for i,_,_ in active} == {0,1}
    assert prices == pytest.approx([1.])
    assert jr.capacity(A,-hi,hi,goal,np.array([.1]))[0] == pytest.approx(0.)


def test_local_quarantine_removes_complete_bad_window_and_preserves_other_component():
    from rinkspace.session import ptz_joint_repair as jr

    pts=100+np.arange(80)*256
    groups=[dict(ids=np.arange(10,18)),dict(ids=np.arange(38,45))]
    scale,keep=jr.scale_support(groups,pts,{pts[14]})
    assert len(keep)==1 and keep[0] is groups[1]
    assert not scale[7:21].any() and (scale[38:45]==1.).all() and 0.<scale[37]<1.


def test_independent_comb_does_not_overrule_conflicting_physical_strokes():
    evidence={(0,"a",0,h):(v,20,0,0) for h,v in
              (("dx",6.),("dense_dx",.3),("comb_dx",.4),("visible_dx",.2))}
    v=verify.direct_reads(evidence,[],[],[200],10,fragments=True)
    assert v(0,"a",0,"dx")[0] is None
    del evidence[0,"a",0,"dx"]
    del evidence[0,"a",0,"dense_dx"]
    assert v(0,"a",0,"dx")==(.4,None,.2)


def test_visible_ink_requires_unoccluded_native_pixels():
    import cv2
    loops=[np.array([[x,80],[x+20,80],[x+20,114],[x,114],[x,80]],float) for x in (43,78,130)]
    pixels=np.zeros((1080,1920),np.uint8)
    cv2.fillPoly(pixels,[p.astype(np.int32)+[3,2] for p in loops],220)
    pixels=cv2.GaussianBlur(pixels,(7,7),1.25)
    found=verify.register_fragments(loops,pixels,[],0)
    assert found["visible_dx"][0]==pytest.approx(3.,abs=.2)
    assert not verify.register_fragments(loops,pixels,[[0,0,190,160]],0)




def test_repeated_footprints_cannot_replace_missing_reads_or_hide_threshold_crossings():
    row = dict(programme="p", shot="s", reason="rail_offset", material="bottom",
               first_pts=1024, last_pts=1280, dual="True")
    a, b = [("rail_offset", "bottom", i) for i in (1024, 1280)]
    good = {a: (-3.95, 4.), b: (-3.0, 4.)}
    result, trace = comparison.repeat_window(row, good, good, good, 256)
    assert result["stable"] and len(trace) == 2
    edge = {**good, b: (-4., 4.)}
    result, trace = comparison.repeat_window(row, good, good, edge, 256)
    assert not result["stable"] and result["repeat_above"] == 1 and trace[-1]["fixed"] == -3.
    assert not comparison.repeat_window(row, good, edge, good, 256)[0]["stable"]
    result, _ = comparison.repeat_window(row, good, good, {b: good[b]}, 256)
    assert not result["stable"] and result["repeat_missing"] == 1
    with pytest.raises(ValueError):
        comparison.repeat_window(row, good, good, {a: (-3., 5.)}, 256)



def test_interleaved_lattice_uses_its_own_abscissa_before_identity_checks():
    from rinkspace.review import ptz_grazing as gr

    q = dict(flags=np.zeros(2, int), pid=np.arange(2), stripes=1, col=np.arange(2),
             frame=np.zeros(2, int), edges=np.array([[5., 9.], [11., 16.]]), station=np.ones((2, 2)))
    np.testing.assert_equal(gr.readings(q)["x"], gr.X[[0, 1, 1]])
    q["x"] = np.array([60., 120.])
    found = gr.readings(q)
    np.testing.assert_equal(found["x"], [60., 120., 120.])
    np.testing.assert_equal(found["y"], [7., 11., 16.])


def test_separate_membership_change_from_physical_edge_drift():
    from rinkspace.review import ptz_dual_grid as dual

    ref = dict(frame=np.zeros(6, int), side=np.ones(6, int), pid=np.zeros(6, int),
               station=np.arange(6), uv=np.zeros((6, 2)))
    trial = dict(ref, valid=np.ones(6, bool), competing=np.zeros(6, bool), uv=ref["uv"].copy())
    def change():
        return dual.station_changes(ref, trial)[0, 1]

    assert change()["identity"] == "same_stations"
    trial["valid"][0] = False
    trial["competing"][0] = True
    assert change()["removed"] == 1 and change()["identity"] == "membership_change"
    assert change()["competing"] == 1 and len(dual.valid_rails(trial)["uv"]) == 5
    trial["uv"][:, 1] += 2
    assert change()["identity"] == "edge_shift"
    trial["valid"][:4] = False
    assert change()["identity"] == "insufficient_overlap"


def test_new_station_must_pass_at_the_original_tick_and_on_the_original_material():
    from rinkspace.session import ptz_joint_repair as jr

    keys = [("rail_offset", "bottom", t) for t in (100, 356)]
    read = {k: (3.5, 4.) for k in keys}
    other = {keys[0]: (3.5, 4.), ("rail_offset", "top", 356): (.2, 4.)}
    assert list(map(len, jr.confirmation([keys], read, read, other))) == [1, 1, 0]
    detail = {k: dict(identity="same_stations") for k in keys}
    detail[keys[0]]["identity"] = "edge_shift"
    assert [r["state"] for r in jr.identities([keys], read, read, other, detail)] == [
        "uncertain_identity", "missing"]
    other[keys[1]] = (4., 4.)
    assert not jr.confirmation([keys], read, read, other)[2]


def test_veto_fade_keeps_target_controls_and_leaves_neighbouring_cubics_fixed():
    from rinkspace.session import ptz_joint_repair as jr

    pts = np.arange(33) * 256
    groups = [dict(ids=np.arange(12, 15))]
    assert jr.isolate_update(pts, groups, {pts[16]}) is None
    scale = jr.isolate_update(pts, groups, {pts[20]})
    assert len(scale) == len(pts) + 4 and np.all(scale[14:17] == 1.)
    assert not scale[20:25].any() and np.any((scale > 0) & (scale < 1))


def test_bundle_elimination_keeps_every_off_target_normal_equation():
    from rinkspace.session import ptz_rebundle as rb
    from scipy import sparse

    rng = np.random.default_rng(701)
    J = rng.normal(size=(51, 19))
    H = J.T @ J + np.eye(19)
    g = rng.normal(size=19)
    for keep in (np.array([7, 1, 5, 13]), np.arange(19)):
        h, norm, free, cond = rb.condense(sparse.csr_matrix(H), g, keep)
        step = np.empty(19)
        step[keep] = np.linalg.solve(h, -norm)
        step[free] = cond @ np.r_[1., step[keep]]
        np.testing.assert_allclose(step, np.linalg.solve(H, -g), atol=1e-10)


def test_rebundle_links_only_same_material_and_close_primary_intervals():
    from rinkspace.session import ptz_rebundle as rb

    a = dict(reason="rail_offset", material="top", source="primary", support=2, grid_count=2,
             first_pts=256, last_pts=512, route="conflict", capacity=dict(station_gap=.09))
    b = dict(a, route="joint", capacity={}, first_pts=1024, last_pts=1280)
    def find(t):
        return list(rb.requests(dict(joint=dict(units=[a, t])), 256, 512))
    assert len(find(b)) == 2
    assert not find(dict(b, material="bottom"))
    assert not find(dict(b, first_pts=1280))
    assert not find(dict(b, grid_count=1))


def test_edge_registration_needs_unmasked_strokes_and_pattern():
    import cv2
    loops = [np.array([[x,80],[x+20,80],[x+20,114],[x,114],[x,80]],float) for x in (43,78,130)]
    pixels = np.zeros((1080,1920),np.uint8)
    cv2.fillPoly(pixels,[p.astype(np.int32)+[3,2] for p in loops],220)
    pixels = cv2.GaussianBlur(pixels,(7,7),1.25)
    reads = verify.edge_pattern(loops, pixels, [], 0)
    for prefix in ("pattern_", "trace_"):
        assert reads[prefix+"dx"][0] == pytest.approx(3., abs=.2)
        assert reads[prefix+"dy"][0] == pytest.approx(2., abs=.2)
    assert not verify.edge_pattern(loops, pixels, [[0,0,190,160]], 0)


def test_blurred_panel_needs_chroma_and_both_luma_heights():
    x = np.clip((np.arange(-44,45)-6.)/18.+.5, 0., 1.)
    raw = np.full((51,3,89),128.)
    raw[:,0] = 100. + 70.*x
    raw[:,1] = 142. - 14.*x
    for sign in (-1,1):
        result = verify.panel_transition(raw[:,:,::sign], sign)
        np.testing.assert_allclose(result[:3], [6.*sign]*3)
    blocked = raw.copy()
    blocked[:16,0] = 80.
    assert verify.panel_transition(blocked,1) is None
    raw[:,1] = 128.
    assert verify.panel_transition(raw,1) is None


def test_panel_switch_cannot_clear_original_read():
    pts = np.arange(4)*256
    row = dict(material="logo/1/dx", reason="print", first_pts=256, last_pts=512)
    records = {(i, "logo", 1, "side_7_"+h): (.1, 21, 0, 0) for i in range(4)
               for h in ("local","edge","colour")}
    ids = {(i,"logo",1):7 for i in range(4)}
    assert verify.panel_verdict(row,pts,records,ids,[],4,dict(alarm_px=5.))["state"] == "false_alarm"
    ids[2,"logo",1] = 8
    assert verify.panel_verdict(row,pts,records,ids,[],4,dict(alarm_px=5.)) is None


def test_retest_cannot_reverse_a_direct_subinterval():
    first = dict(state="pending", expected=4, confirmed=1, opposed=0, quiet=0)
    assert not verify.consistent_extension(first,dict(expected=4,state="false_alarm"))
    assert verify.consistent_extension(first,dict(expected=4,state="confirmed_open"))
    assert not verify.consistent_extension(first,dict(expected=3,state="confirmed_open"))


def test_triplets_match_physical_stations_and_cannot_override_a_quiet_read():
    ids = np.arange(4)
    uv = np.c_[ids*24., ids*0.]
    sample = ids, uv, np.full(4, 5.5)
    assert verify.same_stations([sample]*3) == ([5.5]*3, 4)
    assert not verify.same_stations([sample, sample, (ids+2, uv, sample[2])])
    assert not verify.same_stations([sample, sample, (ids, uv, sample[2]+2.)])
    pts = np.arange(3)*256
    row = dict(reason="fit",material="ring/peak",first_pts=256,last_pts=256)
    records = {(1,"ring",-1,"track_"+h):(5.5,4,0,0) for h in ("previous","centre","next")}
    result = dict(expected=1,confirmed_spans="",state="pending")
    records[1,"ring",-1,"normal"] = (3.9,)
    assert verify.confirmed_tracks(row,pts,records,result)["state"] == "pending"
    records[1,"ring",-1,"normal"] = (5.5,)
    assert verify.confirmed_tracks(row,pts,records,result)["state"] == "confirmed_open"
    assert verify.temporal_support(records, 0, "ring", -1, "normal") is None


def test_interstitial_columns_are_not_the_primary_lattice():
    from rinkspace.review import ptz_dual_grid as dual, ptz_grazing as gr

    for step in (15, 30, 45):
        column = dual.sampling_columns(gr.X, step)
        assert np.array_equal(column, gr.STRIP_X[:-1, 1, 7] + step)
        assert np.all((gr.X[:-1] < column) & (column < gr.X[1:]))
    for bad in (0, 60, 2.5):
        with pytest.raises(ValueError):
            dual.sampling_columns(gr.X, bad)


def test_interstitial_ice_requires_all_columns_and_preserves_prior_verdict():
    r = dict(programme="a", shot="s", reason="ice_offset", material="rim/near",
             first_pts=145, last_pts=401, stable="True")
    x, y = [("ice_offset", "rim/near", t) for t in (145, 401)]
    good = {x: (3.99, 4.), y: (-3.5, 4.)}
    evidence = dict(ice_15=good.copy(), ice_45=good.copy())
    result, detail = comparison.assess_sampling(r, evidence, 256)
    assert result["robust"] and len(detail) == 4
    assert not comparison.assess_sampling(dict(r, stable="False"), evidence, 256)[0]["robust"]
    evidence["ice_45"][x] = (-4., 4.)
    del evidence["ice_15"][y]
    evidence["ice_15"]["ice_offset", "rim/far", 401] = (.1, 4.)
    score = comparison.assess_sampling(r, evidence, 256)[0]
    assert not score["robust"] and score["above"] == score["missing"] == 1
    evidence["ice_15"][y] = (.2, 8.)
    with pytest.raises(ValueError):
        comparison.assess_sampling(r, evidence, 256)


def test_missing_dense_rail_cannot_be_replaced_by_other_samples():
    r = dict(programme="a", shot="s", reason="rail_offset", material="bottom",
             first_pts=0, last_pts=0, stable=True)
    vals = {("rail_offset", "bottom", 0): (1., 4.)}
    assert not comparison.assess_sampling(r, dict(rail_53=vals), 256)[0]["robust"]
    assert comparison.assess_sampling(r, dict(rail_37=vals), 256)[0]["robust"]
