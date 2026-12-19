"""Automatic programme reconstruction on a fixed scene."""
from types import SimpleNamespace
import numpy as np
import pytest

from rinkspace.session import ptz_resection as nav, ptz_bundle as ba
from rinkspace.review import ptz_replay as qa, ptz_resolution as raw, ptz_geometry as geo
from rinkspace.review import ptz_observations as obs
from rinkspace.review import ptz_ice as ice


@pytest.mark.parametrize("names", [("short_uv",), ("target_uv",), ("target_uv","short_uv")])
def test_classification_pixel_formats_and_native_clock(tmp_path, names):
    path = tmp_path/"pixels.npz"
    data = dict(s01_used=np.array([True,False,True]), s01_reference_xyz=np.arange(9).reshape(3,3),
                s01_reference_uv=np.zeros((3,2)))
    target = np.arange(6).reshape(3,2)+100
    for name in names:
        data["s01_"+name] = target
    np.savez(path, **data)
    ref = dict(path=str(path),sha256=nav.digest(path))
    witness = dict(measured_pairs=2,target_pts=1007)
    scope = dict(shots=[dict(id="s01",classification_witness=witness)],camera_assignment_evidence=dict(pixels=ref))
    w = dict(scope=scope,shots={"s01":dict(pts=np.array([6,1007,2008]))})
    i, xyz, uv = nav.intake(w,"s01")
    assert i==1 and np.array_equal(uv,target[[0,2]]) and np.array_equal(xyz,data["s01_reference_xyz"][[0,2]])
    witness["target_pts"] += 1
    with pytest.raises(ValueError, match="clock"):
        nav.intake(w,"s01")


def test_ambiguous_or_missing_target_pixels_are_rejected(tmp_path):
    path = tmp_path/"pixels.npz"
    z = dict(s01_used=np.ones(3,bool), s01_reference_xyz=np.eye(3), s01_reference_uv=np.ones((3,2)))
    np.savez(path, **z)
    with pytest.raises(ValueError, match="missing classification target"):
        nav.classification_pairs(dict(path=str(path),sha256=nav.digest(path)), "s01",3)
    np.savez(path,**z,s01_short_uv=np.ones((3,2)),s01_target_uv=np.zeros((3,2)))
    with pytest.raises(ValueError, match="ambiguous"):
        nav.classification_pairs(dict(path=str(path),sha256=nav.digest(path)), "s01",3)


def test_classification_landmarks_require_target_and_reference_identity(tmp_path):
    import json
    path = tmp_path/"direct.json"
    data = dict(reference=["other","s03",0.], target_pts=400, reference_xyz=[[1,2,3]], target_uv=[[57,74]])
    path.write_text(json.dumps(data),encoding="utf-8")
    witness = dict(method="direct_board_landmark_read",target_pts=400,reference_programme="other",
                   reference_shot="s03",measured_pairs=1,data=dict(path=str(path),sha256=nav.digest(path)))
    w = dict(scope=dict(shots=[dict(id="s02",classification_witness=witness)]),
             shots=dict(s02=dict(pts=np.array([144,400]))))
    i, xyz, uv = nav.intake(w,"s02")
    assert i==1 and np.array_equal(uv,[[57,74]]) and np.array_equal(xyz,[[1,2,3]])
    witness["reference_shot"]="s04"
    with pytest.raises(ValueError,match="landmark source"):
        nav.intake(w,"s02")


def test_blurred_sweep_needs_real_rows_on_consecutive_exposures():
    from rinkspace.review.ptz_admission import broad_steps
    edges = np.zeros((5, 13))
    edges[:, 0] = [0, 1, 2, 4, 5]
    edges[:, 3] = 1
    edges[0, -1] = 1  # already measured by the sharp reader
    row, index = np.repeat(np.arange(5), 17), np.tile(np.arange(17), 5)
    uv = np.c_[np.full(len(row), 150.), 200.+index*8.]
    x = np.arange(-44, 45)
    shift = 2.+.3*(index-8.)
    y = 60.+110.*np.clip(.5+(x-shift[:, None])/32., 0., 1.)
    missing = np.zeros(6, bool)
    y[17] = 100.  # a fully hidden row is never interpolated
    def read():
        return broad_steps(edges, row, index, uv, y[:, None], missing)
    ids, pos = read()
    assert ids.tolist() == list(range(18, 51))
    np.testing.assert_allclose(pos, shift[ids], atol=1e-6)
    missing[1] = True
    assert not len(read()[0])
    missing[:] = False
    edges[:, 3] = 0
    assert not len(read()[0])
    y[:] = 230.-y
    assert np.array_equal(read()[0], ids)
    y[:, 38:45] -= 60.
    assert not len(read()[0])


def test_motion_retry_stays_inside_the_affected_unsupported_run():
    from rinkspace.session.ptz_curve_repair import motion_gaps
    count = np.array([0, 0, 40, 0, 0, 0, 24, 0, 0])
    before = np.ones(9)
    after = np.array([.9, 1., 2.8, 1.3, 1.6, 2.2, 2.1, 1., .8])
    assert motion_gaps(count, before, after).tolist() == [3, 4, 5]
    assert not len(motion_gaps(count, after, after))


def test_sweep_timing_needs_independent_motion_and_consistent_tilt():
    assert not ba.consistent_timing([(10., .0002)])
    assert not ba.consistent_timing([(10., .0002), (10., .000001)])
    assert not ba.consistent_timing([(10., .0002), (-10., .0002)])
    assert not ba.consistent_timing([(.3, .0002), (.5, .0003)])
    assert ba.consistent_timing([(10., .0002), (11., .0003), (-4., .000001)])


def test_flank_pair_precision_checks_width_independent_of_pan():
    a = np.zeros((5, 16))
    a[:, 0] = [0, 0, 1, 1, 2]
    a[:, 1] = [-1, 1, -1, 1, 1]
    a[:, 5] = 400.
    a[:, 11] = [41., 39., 41., 17., 8.]
    assert ice.flank_weights(a).tolist() == [12., 12., 12., 12., 4.]
    assert ice.flank_weights(a, verify_span=True).tolist() == [12., 12., 4., 4., 4.]


def test_competing_paint_is_bound_to_venue_line_and_crossing_parents(tmp_path, monkeypatch):
    import json
    spec = dict(schema="rinkspace.ptz-ice-patches/1", field_sha256="fixed", mounts=["high"],
                marking_depth_mm=20., patches=[dict(line="stripe", xy_min_m=[0., 1.], xy_max_m=[1., 2.])])
    (tmp_path/"ptz_ice_patches.json").write_text(json.dumps(spec))
    w = dict(job=tmp_path/"job", shots={"s":{"mount":"high"}}, field="fixed", metres=10.)
    f = SimpleNamespace(core=None, marking_plane=0., paths={1:dict(label="stripe"), 2:dict(label="other")})
    monkeypatch.setattr(geo, "field", lambda w:f)
    monkeypatch.setattr(ice, "on_ice", lambda core, cam, i, uv, plane:(uv.copy(), None))
    a = dict(frame=np.zeros(5, int), family=np.array([0, 0, 0, 7, 7]), path=np.array([0, 0, 1, 0, 0]),
             profile_index=np.array([1, 2, 3, -1, -2]), uv=np.array([[.05, .15], [.05, .08], [.05, .15]]))
    def marked():
        return ice.patch_lines(w, "s", None, a, np.array([0, 2, 1, 2]), np.arange(5))
    assert marked()[0].tolist() == [True, False, False, True, False]
    w["field"] = "changed"
    assert marked() is None


def test_tangential_chord_and_narrow_transverse_mark_are_different():
    t = np.linspace(-.75, .75, 5)
    xy = np.stack([np.c_[t, np.full(5, 1.57)], np.c_[t*.04, np.full(5, 1.57)]])
    # The same oblique scan along a true stripe has tiny transverse thickness.
    n, ratio, risk = ice.stripe_conflict(xy[[0, 1, 0]], np.array([[1,0],[1,0],[0,1]]),
                                         np.zeros(2), np.array([.2, .6, 1.2, 1.8]))
    assert n.tolist() == [5, 5, 5] and risk.tolist() == [True, False, False]
    assert np.allclose(ratio, [2.5, .1, 0.])


def test_old_ring_evidence_matches_same_exposure_and_path_only():
    a = dict(frame=np.array([1]), path=np.array([3]), uv=np.array([[100., 500.]]),
             ring_ambiguous=np.array([True]), family=np.array([0]))
    b = dict(frame=np.array([1,2,1,1]), uv=np.tile([101., 500.], (4,1)),
             fixed=np.array([False,False,False,True]))
    assert ice.coincident_lines(a, b, np.array([3,3,4,3])).tolist() == [True,False,False,False]


def test_low_contrast_ice_band_needs_two_shoulders_and_one_peak():
    x = np.arange(-17,18)
    base = 180.+x*.03
    y = base-4.*np.exp(-.5*((x-2.25)/1.8)**2)
    signal = np.stack([y,base,base+10.*(x > 1),y+y[::-1]-base-5.*np.exp(-.5*((x+8.)/2.)**2)])
    centre, width, _, ok = ice.dark_stripes(signal)
    assert abs(centre[0]-2.25)<.25 and 3.<width[0]<6.
    assert ok.tolist()==[True,False,False,False]


def test_grazing_consensus_cannot_pool_across_a_cut_or_between_paints():
    a = np.zeros((7,16))
    a[:,2] = np.arange(7)*40.
    a[:,15] = 1
    a[-1,0] = 1
    a[-2,7] = 2
    assert ice.agreed_stripes(a).tolist()==[True]*5+[False]*2
    a[0,8] = 4.
    assert not ice.agreed_stripes(a).any()
    a[0,8] = 0.
    a[:,2] *= .5
    assert not ice.agreed_stripes(a).any()


def test_extreme_ray_gain_is_bounded_and_does_not_change_other_installations():
    inv = np.array([np.diag([.01, v]) for v in [.03, .07, .105, .7]])
    count = np.array([1, 3, 4, 4])
    plain = ba.intersection_weights(count, inv, 1., False)
    boosted = ba.intersection_weights(count, inv, 1., True)
    assert np.allclose(plain, [9., 14/np.sqrt(3.), 7., 7.])
    assert np.allclose(boosted/plain, 1.7*np.array([1., 1., 1.5, 2.]))


def test_grazing_rows_cannot_outweigh_a_layer_by_repeating_one_stripe():
    frame = np.r_[np.zeros(40, int), np.ones(18, int)]
    path = np.r_[np.zeros(20, int), np.ones(20, int), np.zeros(18, int)]
    mass = ice.grazing_budget(frame, path, np.full(len(path), 5.), 2)
    assert (mass > 0).all()
    assert np.allclose(np.bincount(frame, mass), [12.8, 9.6])
    assert np.allclose(np.bincount(frame*2+path, mass), [6.4, 6.4, 9.6])


def test_ring_extrema_recede_above_and_below_and_must_have_contrast():
    y, x = np.indices((160, 560))
    curve = ((x-280.)/148.)**2+((y-80.)/24.)**2
    im = np.where(curve < 1., 164, 188).astype(np.uint8)
    for side in (-1, 1):
        u = 280+side*148
        pt = ice.flank_read([im], u-9, 80, side, 296, 48)
        assert pt is not None and abs(pt[0]-u) < 2. and abs(pt[1]-80.) < 2.
        assert ice.flank_read([im*0+178], u, 80, side, 296, 48) is None
        assert ice.flank_read([np.tile(im[80], (160,1))], u, 80, side, 296, 48) is None


def test_tip_inside_person_box_needs_clear_neighbours_and_opposite_edge():
    a = np.zeros((5, 16))
    a[:, 0] = [0, 1, 2, 1, 3]
    a[:, 1] = [1, 1, 1, -1, 1]
    a[:, 7] = [7, 7, 7, 7, 9]
    a[:, 10] = [2, 3, 2, 2, 2]
    a[:, 11] = [8., 10., 9., 8., 7.]
    seconds = np.arange(4)*.02
    assert ice.flank_support(a, seconds).tolist() == [True, True, True, False, False]
    a[3, 10] = 1
    assert not ice.flank_support(a, seconds)[1]
    a[2, 11] = 21.
    assert not ice.flank_support(a, seconds).any()
    a[2, 11] = 8.
    assert not ice.flank_support(a, seconds*20).any()


def test_ice_profile_namespaces_exclude_print_and_inferred_crossings():
    data = dict(profile_index=np.array([12, -2, -1_000_000_000, -1_100_000_000, -2_000_000_001]))
    assert ice.flank_mask(data).tolist() == [False, False, False, True, False]
    with pytest.raises(ValueError, match="missing flanks"):
        ice.extra_rows({"out":None}, "s01", data, "flanks")


def test_ring_centre_is_only_measured_by_a_same_frame_pair():
    rows = [dict(shot="s01", label=label, pts=t, side=side, dx_px=dx, x=500., used=used)
            for label, t, side, dx, used in [
                ("first", 1, "left", 10., 1), ("first", 1, "right", 4., 1),
                ("other", 1, "right", -5., 1), ("other", 1, "left", -1., 1),
                ("first", 2, "left", 4., 1), ("first", 2, "right", 8., 0),
                ("first", 3, "right", 5., 1)]]
    pairs = ice.paired_flanks(rows)
    assert len(pairs) == 2 and all(p["opposite"] and p["centre_span_px"] == 10. for p in pairs)
    assert pairs[0]["centre_dx_px"] == 7. and pairs[0]["width_delta_px"] == -6.
    with pytest.raises(ValueError, match="duplicate"):
        ice.paired_flanks(rows+rows[:1])


def test_zoom_clock_uses_pts_differences_and_no_float_frame_rate():
    pts = np.arange(3840, 6144, 256)
    values = np.random.default_rng(2).normal(size=(len(pts), 3))
    c = nav.spline(pts, [1, 12800], np.zeros(38), values)
    assert c.dt == .02 and c.first == -.04
    assert np.allclose(c.time, (pts-pts[0])/12800)
    actual = (c.ctrl[1:-3]+4*c.ctrl[2:-2]+c.ctrl[3:-1])/6
    assert np.allclose(actual, values)
    pts[3] += 1
    with pytest.raises(ValueError, match="spline clock"):
        nav.spline(pts, [1, 12800], np.zeros(38), values)


def test_temporal_votes_drop_only_a_reversing_jump():
    ids = np.arange(7)
    u = np.c_[.001*ids, np.zeros(7), np.full(7, np.log(3500))]
    u[4, 0] += .65
    x, kept, _ = nav.consensus(ids, ids, u, np.ones(len(u)))
    assert np.array_equal(kept, [0,1,2,3,5,6])
    assert np.allclose(x[:, 0], .001*ids)
    with pytest.raises(ValueError):
        nav.consensus(ids, ids, u, np.zeros(len(u)))


def test_wrong_landmark_runs_require_a_supported_return():
    ids = np.arange(12)*3
    values = np.c_[ids*.001, np.zeros(len(ids)), np.full(len(ids), np.log(4000))]
    votes = values.copy()
    votes[[2, 3, 6, 7, 8], 0] += 1.5
    travel = np.full(ids[-1], 5.)
    x, kept, _ = nav.consensus(ids, ids, votes, np.ones(len(ids)), travel)
    assert np.array_equal(kept, ids[[0, 1, 4, 5, 9, 10, 11]])
    assert np.allclose(x, values)
    assert nav.supported_runs(ids, votes, travel*200).all()
    assert nav.supported_runs(ids[:4], votes[:4], travel).all()
    travel[ids[2]] = np.nan
    assert nav.supported_runs(ids, votes, travel)[:6].all()


def test_travel_measures_live_background_only():
    pairs = np.zeros((2, 20, 7))
    pairs[:, :, 2:4] = [3., 4.]
    pairs[:, :16, 6] = 1
    pairs[:, 16:, 2] = 500
    pairs[0, 15, 6] = 0
    d = nav.background_travel(dict(flow=pairs.reshape(-1, 7), offsets=[0, 20, 40]))
    assert np.isnan(d[0]) and d[1] == 5.


def test_reference_selection_uses_distinct_wide_views():
    ranges = {"base": (3000, 9000), "wide/one": (1750, 6000), "wide/two": (1700, 11000)}
    assert nav.wide_reference("base", ranges, [1800, 1800, 3100]) == "base"
    assert nav.wide_reference("base", ranges, [2250, 2400, 2500, 6000]) == "base"
    assert nav.wide_reference("base", ranges, [1800, 1800, 1900, 6000]) == "wide/two"
    assert nav.wide_reference("base", ranges, [1400, 1500, 1600]) == "base"


def test_separate_print_editions_share_only_identical_rink():
    def scene(height, radius, lettering):
        p = dict(ice=dict(kind=1, parameters=[radius]), print=dict(kind=8, vertices=lettering))
        return SimpleNamespace(paths=p, ids=dict(ice=0, print=1), keys=list(p), tables={}, board=[height])
    f = scene(1., 2., [1.])
    alt, ix = ba.registered_field(f, scene(1., 2., [2.]))
    assert list(f.paths) == ["ice", "print"] and ix.tolist() == [0, 2]
    assert alt.paths[alt.keys[ix[1]]]["vertices"] == [2.]
    with pytest.raises(ValueError, match="board changed"):
        ba.registered_field(f, scene(1.1, 2., [1.]))
    with pytest.raises(ValueError, match="ice or board changed"):
        ba.registered_field(f, scene(1., 3., [1.]))


def test_diffuse_yellow_requires_a_unique_band_on_all_scans():
    x = np.arange(-64, 65, 2)
    sig = np.tile(np.where((x >= -34) & (x <= -12), 14., np.where(x > -12, 3., 1.)), (9, 1))
    sig[3:6, (x >= 18) & (x <= 32)] = 13.
    sig[-1] = 0.
    values, good = obs.yellow_exit(sig)
    assert good.tolist() == [True, False, False]
    assert abs(values[0, 0]+11.) < 1.


def test_archived_edges_are_checked_at_the_recorded_position():
    y = np.zeros((32, 64), np.uint8)
    y[:, 20:34] = 180
    xy = np.array([[19.5, 15], [33.5, 15], [26., 15], [33.5, 15]])
    state = raw.signed_edges(y, xy, np.tile([1., 0.], (4, 1)), np.array([1., 1., 1., -1.]))
    assert state.tolist() == [1, -1, 0, 1]


def test_ice_metric_limits_grazing_rays_and_is_scale_independent():
    inv = np.array([np.diag([1., 100.]), np.eye(2), [[2., 1.], [1., 2.]]])
    metric = ba.ground_metric(inv)
    assert np.allclose(metric[0], np.diag([1./3, 3.]))
    assert np.allclose(metric[1], np.eye(2))
    assert np.allclose(np.linalg.det(metric), 1.)
    assert np.allclose(metric, ba.ground_metric(inv*100.))
    with pytest.raises(ValueError, match="degenerate"):
        ba.ground_metric(np.zeros((1, 2, 2)))


def test_archive_counts_keep_reversals_and_empty_exposures():
    r = qa.registered_counts(np.array([2, 0, 2]), np.array([-7., 4., 1.]), np.array([-1, 1, 0]), 3)
    assert r["registered_count"].tolist() == [1, 0, 2]
    assert r["registered_reversed"].tolist() == [0, 0, 1]
    assert np.isnan(r["registered_p95"][1]) and r["registered_p95"][2] > 6.


def test_chord_detects_tangent_to_a_band_and_keeps_the_gap():
    xy = np.array([[[x, y] for y in np.linspace(-.4, .4, 5)] for x in [1.5, .85, .3, 2.1]])
    assert qa.ring_chord(xy, np.zeros(2), [.2, .6, 1.2, 1.8]).tolist() == [5, 0, 5, 0]


def test_zoomed_lines_need_visible_shoulders_and_matching_colour():
    y = np.full((180, 350), 175, np.uint8)
    y[95:113] = 145
    u = np.full((90, 175), 128, np.uint8)
    v = u.copy()
    v[47:57] += 6
    base = np.array([[45., 89.], [135., 89.], [220., 89.], [300., 89.]])
    flags = np.array([7, 7, 4, 0])
    stats = np.zeros((4, 6))
    inv = dict(family=np.full(4, obs.quality.LINE), color=np.array([1, -1, 0, 1]))
    used = obs.long_profiles((y, u, v), np.arange(4), base, np.tile([0., 1.], (4, 1)),
                             inv, [[200, 124, 240, 140]], flags, stats)
    assert used.tolist() == [True, False, False, False]
    assert flags.tolist() == [0, 7, 4, 0]
    assert abs(stats[0, 0]-14.5) < 1.


@pytest.mark.parametrize("support,abrupt", [(20, True), (14, False)])
def test_cadence_needs_coherent_motion(support, abrupt):
    f = np.zeros((11, support, 7))
    f[:, :, 2] = 33
    f[4, :, 2] = 99
    f[:, :, 6] = 1
    jumps = nav.cadence(dict(flow=f.reshape(-1, 7), offsets=np.arange(12)*support))
    assert jumps.sum() == abrupt and jumps[4] == abrupt


def test_information_mass_not_sample_count():
    n = 1000
    ids = np.zeros(n, int)
    fixed = np.zeros(n, bool)
    panel = np.zeros(n, bool)
    w = ba.support_weights(ids, ids, ids+5, panel, ids, fixed)
    assert np.all(w > 0.) and np.isclose(w@w, 20)
    fixed[-1] = True
    w = ba.support_weights(ids, ids, ids, panel, ids, fixed)
    assert np.isclose(w[-1]**2, 1.25)


def test_shared_mount_bounded_on_prior_chart():
    n = len(ba.CHART)
    p = [dict(H=np.eye(n), g=np.full(n, 30.)), dict(H=np.eye(n), g=np.full(n, -2.))]
    state = np.full(n, .6)
    step = ba.shared_step(p, state, 1.)
    assert np.allclose(state+step, -2)
    assert np.allclose(ba.shared_step(p, state, 100.), (-28.-60.)/102.)


def test_reversed_transition_and_two_bands():
    x = np.arange(-36,37)
    y = 100+60*np.clip((x-2.)/10., -.5, .5)
    centre, width, ok = raw.half_contrast(np.array([y, y[::-1]]))
    assert ok.tolist() == [True, False]
    assert centre[0] == 2 and np.isclose(width[0], 8)
    both = np.zeros((2, 145))
    both[:, 48:89] = 20
    both[1, 56:70] = 0
    assert raw.single_band(both).tolist() == [True, False]


def test_mixed_stripe_requires_same_path_and_weaker_colour():
    n = 9
    a = dict(profile_index=np.arange(n), family=np.zeros(n, int), path=np.zeros(n, int),
             frame=np.zeros(n, int), uv=np.c_[np.arange(n)*10, np.full(n, 800.)])
    stats = np.tile([0., 24., 14., 0., 0., .1], (n, 1))
    stats[3] = [-39., 5., 110., 0., 0., -1.]
    stats[7] = [-39., 24., 110., 0., 0., -1.]
    assert np.flatnonzero(ba.blended_stripes(a, stats)).tolist() == [3]
    a["path"][3] = 1
    assert not ba.blended_stripes(a, stats).any()


def test_parallel_edges_are_weak_despite_sample_count():
    a = dict(frame=np.zeros(101, int), uv=np.c_[np.arange(101)*8, np.full(101, 200.)],
             normal=np.tile([0., 1.], (101, 1)), weight=np.ones(101), fixed=np.zeros(101, bool))
    assert qa.information(a, [1, 2]).tolist() == [0., 0.]
    a["normal"][::2] = [1., 0.]
    assert qa.information(a, [1])[0] > .03


def test_signed_disagreement_requires_same_path_consecutive_frames():
    f = SimpleNamespace(keys=["edge", "other"], paths={"edge":{"label":"ink"}, "other":{"label":"ink"}})
    c = SimpleNamespace(pts=np.arange(8)*256)
    a = dict(frame=np.repeat(np.arange(8), 3), path=np.zeros(24, int))
    old, new = np.zeros(24), np.full(24, -6.)
    r = qa.spans("s", f, c, a, old, new)
    assert [x["flag"] for x in r] == ["persistent","regression"]
    a["path"][9:12] = 1
    assert qa.spans("s", f, c, a, old, new) == []


def test_guarded_print_and_exact_saved_station_replay():
    # At a sharp vertex, an unconstrained step changes the measured tangent.
    def point(_, t):
        left = t < .5
        xyz = np.c_[np.minimum(t, .5), np.maximum(t-.5, 0.), np.ones(len(t))]
        derivative = np.c_[left.astype(float), (~left).astype(float), np.zeros(len(t))]
        return xyz, derivative
    def project(_, frame, xyz, jac):
        return dict(uv=xyz[:, :2]*100, jacobian_xyz=np.tile(np.eye(2,3)*100, (len(xyz),1,1)),
                    status=np.zeros(len(frame)))
    f = SimpleNamespace(keys=["ink"], paths={"ink":{"kind":8}}, core=None, at=point)
    c = SimpleNamespace(project=project)
    a = dict(path=np.zeros(1, int), frame=np.zeros(1, int), row=np.arange(1), fixed=np.zeros(1,bool),
             station=np.array([.48]), normal=np.array([[0.,1.]]), radius=np.array([.1]),
             keep=np.ones(1,bool), uv=np.array([[51.,4.]]))
    r = geo.residuals(f, a, c, guard_print=True)
    assert r["s"][0] == .48 and r["err"][0] == 4.
    assert qa.reproject(f, a, c, dict(station=r["s"], **r))["err"][0] == 4.
    r["duv"][0, 0] += 1.
    with pytest.raises(ValueError):
        qa.reproject(f, a, c, dict(station=r["s"], **r))


def test_time_table_stops_at_cut_and_keeps_fractional_midpoint():
    r = dict(pts=np.array([101, 104]), layers=np.zeros((2,4),int), worst=np.full(2,-1), p95=[np.nan]*2,
             ratio=[0.,0.], ptz=np.zeros((2,4,3)), fx=[1800.,1800.], status=np.zeros((2,4),int),
             mid=[2.], flow_n=[0], flow_median=[np.nan], cadence=[False])
    frames, pairs = qa.table_rows("s", "mount", None, {}, r, [1, 500])
    assert len(frames) == 2 and frames[1]["weak"] == 1 and frames[0]["row"] == -1
    assert len(pairs) == 1 and pairs[0]["midpoint_pts_num"] == 205 and pairs[0]["midpoint_pts_den"] == 2
    assert np.isnan(pairs[0]["flow_median_px"])


def test_unlabelled_counter_and_island_flip_ink_parity():
    def square(lo, hi):
        return dict(kind=8, label="banner", knots=np.linspace(0.,1.,5),
                    vertices=[[lo,lo], [hi,lo], [hi,hi], [lo,hi], [lo,lo]])
    paths = dict(a=square(0.,1.), b=square(.1,.9), c=square(.3,.7), d=square(1.1,1.4))
    f = SimpleNamespace(keys=list(paths), paths=paths)
    signs = raw.winding(f, np.arange(4), np.full(4, .35))
    assert np.array_equal(signs, [1,-1,1,1])


def test_polarity_counts_distinct_exposures_and_needs_consensus():
    votes = np.array([[i,0,1] for i in range(7)] + [[i,1,-1] for i in range(8)] +
                     [[i,2,1 if i%2 else -1] for i in range(12)])
    assert raw.ink_reference(votes, 4).tolist() == [0,-1,0,0]
    assert raw.ink_reference(np.empty((0,3),int),3).tolist() == [0]*3


def test_registered_rows_preserve_station_and_free_restart(tmp_path):
    from rinkspace.review.ptz_audit import registered_rows
    def at(_, t):
        return np.c_[t, np.zeros(len(t)), np.ones(len(t))], np.tile([1.,0.,0.], (len(t),1))
    def project(_, frame, xyz, jac):
        return dict(uv=xyz[:, :2]*100, jacobian_xyz=np.tile(np.eye(2,3)*100, (len(xyz),1,1)),
                    status=np.zeros(len(frame)))
    f = SimpleNamespace(keys=["line"], paths={"line":{"kind":0}}, core=None, at=at)
    c = SimpleNamespace(project=project)
    packet = tmp_path/"rows.npz"
    np.savez(packet, solved_station=np.array([.52]), normal=np.array([[0.,1.]]))
    a = dict(frame=np.zeros(1,int), row=np.array([0]), path=np.array([0]), station=np.array([.5]),
             radius=np.full(1,np.inf), uv=np.array([[55.,2.]]), fixed=np.zeros(1,bool),
             current=np.ones(1,bool), keep=np.ones(1,bool))
    w = dict(has_solved_station=True, packet=packet)
    r = registered_rows(w, f, a, c)
    assert np.isclose(r["s"][0], .52) and np.isclose(r["restarted_s"][0], .55)
    assert r["err"][0] == 2. and np.allclose(r["duv"][0], [3.,2.])
    assert not r["reseeded"].any() and np.isinf(a["radius"][0])
    a["fixed"][:] = True
    with pytest.raises(ValueError, match="moved crossing"):
        registered_rows(w, f, a, c)


def test_unresolved_blue_trim_needs_colour_and_shifted_window():
    from scipy.special import ndtr
    from rinkspace.review.ptz_short_side import trim_fit, coherent, trim_selection
    x = np.arange(-29, 30)[None, :]+np.array([0., 3., 0.])[:, None]
    width = np.full(3, 3.4)
    y = 112.-38.*ndtr((x-4.)/1.4)+132.*ndtr((x-7.4)/1.4)
    colour = 32.*(ndtr((x-4.)/2.)-ndtr((x-7.4)/2.))
    colour[2] = 0.
    dy, white, _, _, valid = trim_fit(y, colour, width)
    assert valid.tolist() == [True, True, False]
    assert abs(dy[0]-4.) < .6 and abs(dy[0]-dy[1]-3.) < .01
    assert np.allclose(white-dy, width)
    ok = coherent(np.arange(4)*12., np.array([2., 2.2, 2.5, -3.]), np.ones(4, bool))
    assert ok.tolist() == [True, True, True, False]
    z = dict(height=np.array([60., 60., 160., 55.]), trim_status=np.array([0, 5, 0, 1]))
    tested, take = trim_selection(z, {"trim_fraction":.05})
    assert tested.tolist() == [True, True, False, False]
    assert take.tolist() == [True, False, False, False]


def test_complete_print_requires_unique_unoccluded_match_and_keeps_station():
    import cv2
    from rinkspace.review.ptz_short_side import locate, anchors
    image = np.full((145, 185), 197, np.uint8)
    uv = np.array([[60, 45], [92, 45], [92, 70], [60, 70],
                   [65, 49], [80, 49], [80, 58], [65, 58]], dtype=np.int32)
    cv2.fillPoly(image, np.split(uv+np.array([6,-4],np.int32), [4]), 52)
    image = cv2.GaussianBlur(image, (7, 7), 1.25)
    result = locate(image, uv, [4], [])
    assert result[-1] and np.allclose(result[:2], [6, -4], atol=.4)
    assert locate(image, uv, [4], [[64, 46, 86, 54]]) is None
    assert locate(image, np.array(uv), [4], [[98, 60, 105, 71]])[-1] == 0
    row = [71., 59., 32., 25., *result]
    z = dict(marks=np.array([[row, row]]), anchor_path=np.array([6, 9]), anchor_station=np.array([.2, .4]))
    z["marks"][0, 1, 3] = 99.
    t, path, station, point, which = anchors(z)
    assert t.tolist() == which.tolist() == [0] and path.tolist() == [6] and station.tolist() == [.2]
    assert np.allclose(point, [[77., 55.]], atol=.4)


def test_short_side_masses_capped_across_range_orientation_and_print():
    n = 400
    frame = np.zeros(n, int)
    group = np.arange(n)//100
    bins = np.arange(n)%3
    fixed = np.arange(n)%100 == 0
    panel = np.zeros(n, bool)
    normal = np.eye(2)[np.arange(n)%2]
    uv = np.c_[(np.arange(n)%4)*450, np.zeros(n)]
    w = ba.support_weights(frame, group, frame+5, panel, group, fixed, bins=bins, uv=uv, normal=normal)
    assert np.all(w > 0) and w@w <= 30.+1.e-8 and min(w[fixed]) > max(w[~fixed])
    assert np.bincount(group, w*w).max() < 20.
    mask = np.arange(2) == 1
    mass = ba.support_weights(frame[:2], group[:2], frame[:2]+3, panel[:2], group[:2], panel[:2],
                              bins=bins[:2], uv=uv[:2], normal=normal[:2], trim_inferred=mask)
    assert mass[1] < mass[0]


def test_shared_head_orthogonality_local_jacobian_and_small_chart():
    from scipy.spatial.transform import Rotation
    seed = np.zeros(43)
    seed[:9] = Rotation.from_rotvec([-.1, .07, .003]).as_matrix().ravel()
    seed[11:13] = 1.
    units = ba.head_scales(50.)
    x = np.linspace(-1., .8, len(units))
    rig = ba.mount(seed, units*x)
    p = rig[:9].reshape(3, 3)@rig[9:12]
    assert np.isclose(np.linalg.norm(p), 1.) and np.isclose(np.linalg.norm(rig[12:15]), 1.)
    assert abs(p@rig[12:15]) < 1.e-12
    assert np.allclose(ba.mount(seed, np.r_[x[:14]*units[:14], np.zeros(15)]),
                       ba.mount(seed, x[:14]*units[:14]))
    table = ba.camera_chart(seed, x, units, rig)
    d = np.random.default_rng(15).normal(size=len(x))
    alt = ba.mount(seed, units*(x+d*1.e-6))
    tangent = (alt-rig)*1.e6
    dp = ba.pan_basis(rig[9:12])@tangent[9:12]
    dr = np.cross(p, rig[12:15])@tangent[12:15]
    assert np.allclose((table@d)[3:6], np.r_[dp, dr], atol=1.e-7)
    assert np.allclose((table@d)[9:13], tangent[18:22])
    assert not ba.observable_head([])


def test_short_side_alarm_keeps_direction_and_missing_evidence_separate():
    from rinkspace.review.ptz_short_side import runs
    s = dict(alarm_px=2., alarm_frames=6, motifs=["m"])
    rows = [dict(shot="one", pts=401+3*i, top_dy=y, insufficient=int(y is None)) for i, y in
            enumerate([2.]*6+[3.]*5+[-3.]*6+[None]*6+[4.]*3+[None]+[4.]*4)]
    result = runs(rows, s)
    assert [(a["signal"], a["count"], a["median"]) for a in result] == [
        ("top_dy", 6, -3.), ("insufficient", 6, 1.)]
    assert result[0]["first_pts"] == 434 and result[0]["last_pts"] == 449


def test_short_side_alert_breaks_at_pair_change_and_cut():
    from rinkspace.review.ptz_short_side import runs
    s = dict(alarm_px=2., alarm_frames=6, motifs=["p", "q", "r"])
    rows = [dict(shot="one" if i < 7 else "two", pts=11*i, motif_slope=3., left_motif="p",
                 right_motif="q" if i < 3 else "r") for i in range(11)]
    assert runs(rows, s) == []
    assert runs([], s) == []


def test_local_print_offset_does_not_absorb_rail_slope():
    from rinkspace.review.ptz_short_side import frame_signals
    x = np.r_[np.arange(6)*8+130, np.arange(6)*8+550]
    z = dict(marks=np.zeros((2,2,10)), xy=np.c_[x, x*.01], frame=np.zeros(len(x),int),
             trim=np.zeros((len(x),6)), height=x*0+45.)
    z["marks"][0,:,0] = [570.,150.]
    z["marks"][0,:,5] = [3.,-1.]
    z["marks"][0,:,-1] = 1.
    z["trim"][:,-1] = 1.
    z["trim"][:,0] = np.where(x > 300., 2., 0.)
    s = dict(motifs=["a","b"])
    first = frame_signals(z, 0, s)
    assert first["left_motif"] == "b" and first["right_motif"] == "a"
    assert first["motif_slope"] == 4. and first["top_slope"] == 2.
    assert first["a_relative_dy"] == 1. and first["relative_slope"] == 2.
    empty = frame_signals(z, 1, s)
    assert empty["top_dy"] is None and empty["relative_slope"] is None


def test_range_weight_needs_two_depths_and_complete_prints():
    from rinkspace.review.ptz_short_side import range_weights
    weights = np.ones(20)
    frame = np.zeros(20, int)
    depth = np.repeat([0, 2], 10)
    family = np.repeat([4, 5], 10)
    anchors = np.zeros(20, bool)
    assert np.allclose(range_weights(weights, frame, depth, family, anchors), weights)
    anchors[-2:] = True
    assert np.allclose(range_weights(weights, frame, depth*0+2, family, anchors), weights)
    selected = range_weights(weights, frame, depth, family, anchors)
    assert np.allclose(selected[:10], 3.) and np.allclose(selected[10:], np.sqrt(3.))
    assert np.all(weights == 1.)


def test_ink_peak_switch_needs_current_pixels_and_same_sites_on_both_sides():
    ids = np.arange(12)
    frame = np.repeat(np.arange(3), 12)
    site = np.tile(ids, 3)
    base = np.column_stack([site*14., frame*0.])

    def check(case):
        strips = np.zeros((12, 3, 78))
        strips[:7, :, 19] = 80.
        if case != "weak":
            strips[:, :, 39:41] = [90., 30.]
        groups = [raw.InkGroup(ids, .5, np.zeros(12), ids >= 0),
                  raw.InkGroup(ids+12, -19.5, np.full(12, -19.5), ids < 7, strips),
                  raw.InkGroup(ids+24, .5, np.zeros(12), ids >= 0)]
        stamp = np.array([100, 101, 117 if case=="gap" else 102], np.int64)
        links = site.copy()
        if case == "different":
            links[-12:] += 300
        if case == "displaced":
            groups[2].peaks[:] = -12.
        audit, old = raw.recheck_ink(groups, frame, frame*0, links, site//3, base, stamp, [1, 50])
        return groups[1], audit, old
    group, audit, old = check("supported")
    assert group.valid.all() and np.all((group.peaks > .5) & (group.peaks < 1.))
    assert np.all(old[:, 2] == -19.5) and audit[0, -1] and audit[0, -2] == 12
    for condition in ("weak", "gap", "different", "displaced"):
        group, audit, _ = check(condition)
        assert group.shift == -19.5 and not audit[:, -1].any()


def test_slow_drift_signed_local_and_missing_support_breaks_accumulation():
    idx = np.repeat(np.arange(8), 36)
    pairs = np.zeros((len(idx), 7))
    pairs[:, 0] = np.tile(np.repeat([170., 910., 1650.], 12), 8)
    pairs[(idx == 0) & (pairs[:, 0] > 1000.), 0] = 910.
    pairs[:, 2] = pairs[:, 0]+1.
    pairs[idx == 7, 2] += 10.
    diff = np.zeros((len(idx), 2))
    diff[:, 0] = np.sign(pairs[:, 0]-910.)*.35
    change = np.arange(8) == 6
    result = qa.slow_drift(idx, pairs, diff, change, .02)
    assert np.isnan(result["slow_drift"][0, 2]).all()
    assert np.allclose(result["slow_drift"][1,:,0], [-1.75, 0., 1.75])
    assert np.isnan(result["slow_drift"][2:]).all()
    assert not result["slow_support"][6:].any()
    empty = qa.slow_drift(idx[:0], pairs[:0], diff[:0], change, .02)
    assert np.isnan(empty["slow_drift"]).all()


def test_motion_response_is_relative_and_uses_both_rolling_rows():
    rig = np.zeros(43)
    rig[37] = .012
    c = nav.spline(np.arange(5)*256, [1, 12800], rig, np.zeros((5, 3)))
    pairs = np.array([[400., 0., 400., 1079.], [400., 539.5, 401., 539.5]])
    jac = np.tile(np.eye(2,3), (2,1,1))
    op = ba.relative_motion(c, np.array([0, 3]), pairs, jac)
    assert np.allclose(op@np.tile([1.,2.,3.], len(c.ctrl)), 0.)
    linear = np.arange(len(c.ctrl))[:, None]*np.array([[1., -1., 0.]])
    assert np.allclose(op@linear.ravel(), [1.6, -1.6, 1., -1.])
    broken = SimpleNamespace(time=c.time, first=10., dt=c.dt, rig=rig, ctrl=c.ctrl)
    with pytest.raises(ValueError, match="spline support"):
        ba.relative_motion(broken, np.array([0, 3]), pairs, jac)


def test_intermittent_ice_support_keeps_slow_flow_and_breaks_on_a_cut():
    units = ba.lateral_scales(60.)
    full = ba.head_scales(60.)
    assert 0. < units[17] < full[17] and units[13] == full[13]
    speed = np.array([150., 1300., 700., np.nan, 5000.])
    idx = np.repeat(np.arange(len(speed)), 3)
    sector = np.arange(len(idx)) % 3
    count = np.zeros((len(speed), 3), int)
    count[0] = [10, 9, 1]
    cut = np.array([False, False, True, False, False])
    used, sigma = ba.moving_sectors(speed, sector, idx, count, cut)
    assert np.array_equal(used[0], count[0]) and sigma[0] == .06
    assert (used[1] == 1).all() and sigma[1] > sigma[0]
    assert not used[2:].any()
    assert not count[1:].any()


def test_subpixel_overlay_keeps_fractional_motion_and_original_uv():
    from rinkspace.review.draw import overlay
    image = np.zeros((200, 250, 3), np.uint8)

    def centroid(x):
        uv = np.array([[x, 80.], [x, 170.]])
        q = dict(uv=uv.copy(), status=np.zeros(2), root_equality_px=np.zeros(2))
        cut = dict(begin=0, end=2, layer="advertisement", label="very_long_label_no_text")
        out, _ = overlay(image, q, [cut], image, 15, .02, [], "shot", 0, 1)
        assert np.array_equal(q["uv"], uv)
        return np.average(np.arange(90,120), weights=out[100:150, 90:120, 1].sum(0))
    x = np.array([centroid(100.+d) for d in (0., .25, .5, .75, 1.)])
    assert np.allclose(np.diff(x), .25, atol=.10)
    assert not image.any()
