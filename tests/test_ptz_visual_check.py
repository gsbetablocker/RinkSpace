"""Synthetic native-clock cases for cold reconstruction and source QA."""
import json

import cv2
import numpy as np
import pytest

from rinkspace.review import ptz_ice as ice
from rinkspace.review import ptz_observations as obs
from rinkspace.review import ptz_ring_check as rings
from rinkspace.review import ptz_visual_check as visual
from rinkspace.review.ptz_inputs import digest, plan
from rinkspace.session.ptz_resection import condition_zoom, lens_domain


def test_small_spot_never_pulls_the_inner_contour():
    y,x = np.mgrid[:300,:780]
    big = np.array([375.,144.,220.,36.,0.])
    small = np.array([375.,144.,78.,12.,0.])
    image = 194.-48.*(np.hypot((x-385)/220,(y-144)/36)<=1)
    image = cv2.GaussianBlur(image,(0,0),sigmaX=5.,sigmaY=1.8).round().astype("u1")
    damaged = image.copy()
    damaged[np.hypot((x-352)/84,(y-145)/14)<1] = 228
    clean = rings.measure_band(image, [], False, small, big)
    bad = rings.measure_band(damaged, [], False, small+[30,1,14,2,0], big)
    np.testing.assert_array_equal(clean,bad)
    measured = dict(zip(rings.BAND_COLUMNS[2:],bad))
    assert measured["reason"] == 0 and measured["opening"] == 0
    assert measured["dx"] == pytest.approx(10., abs=.5)


def test_only_the_central_contour_of_complete_ice_houses_is_omitted():
    from types import SimpleNamespace
    from rinkspace.review.ptz_geometry import house_centers
    from rinkspace.session.ptz_bundle import geometry_batches
    paths = [dict(label=f"house:{layer}",layer="ice",kind=1)
             for layer in ("center","middle","outer","inner")]
    paths += [dict(label="incomplete:center",layer="ice",kind=1),
              dict(label="house:center",layer="advertisement",kind=1),
              dict(label="house:center",layer="ice",kind=0)]
    f = SimpleNamespace(paths=dict(enumerate(paths)),keys=list(range(len(paths))),marking_plane=0)
    omit = house_centers(f)
    assert np.flatnonzero(omit).tolist()==[0]
    pid = np.array([0,0,3,0,4,2,5,1,6,0])
    packet = dict(path=pid,row=np.arange(len(pid)),excluded_centers=omit[pid])
    for basis in (None, True):
        take = np.concatenate([ids for ids,_ in geometry_batches(f,packet,2,basis)])
        assert sorted(take.tolist())==[2,4,5,6,7,8]


def test_contours_recover_translation_independently_of_blur_width_and_mask():
    # Rasterise a hard band first, then blur the entire image in camera axes.
    y, x = np.mgrid[:300, :780]
    big = np.array([375., 144., 265., 24., -3.])
    small = np.array([376., 144., 170., 15.5, -2.])
    t = np.linspace(0, 2*np.pi, 64, endpoint=False)
    trace = np.c_[375.+265.*np.cos(t), 144.+24.*np.sin(t)-3.*np.cos(t)]
    np.testing.assert_allclose(rings.conic(trace), big, atol=1.e-7)
    assert rings.conic(np.zeros((64, 2))) is None

    def inside(p):
        cx, cy, rx, ry, k = p
        h = (x-cx-24.)/(rx*.97)
        return h*h+((y-cy+2.-k*h)/ry)**2 <= 1.

    original = 187.-33.*inside(big)+30.*inside(small)
    image = cv2.GaussianBlur(original, (0, 0), sigmaX=8, sigmaY=2).round().astype(np.uint8)
    image[:, 230:265] = 113
    data = rings.measure_band(image, [[230, 0, 265, 300]], True, small, big)
    measured = dict(zip(rings.BAND_COLUMNS[2:], data, strict=True))
    assert measured["reason"] == 0 and measured["sectors"] >= 15
    assert measured["dx"] == pytest.approx(24., abs=.5)
    assert measured["arc_dx"] == pytest.approx(24., abs=1.)
    assert measured["dy"] == pytest.approx(-2., abs=.25)
    assert measured["diameter_x"] == pytest.approx(-.06*big[2], abs=2.)
    lost = rings.measure_band(image, [[50, 0, 700, 299]], True, small, big)
    assert rings.BAND_REASONS[lost[0]] == "coverage" and np.isnan(lost[-1])
    flat = rings.measure_band(np.full_like(image, 182), [], True, small, big)
    assert rings.BAND_REASONS[flat[0]] == "contrast"


def test_contour_blur_jacobian_includes_changing_normals():
    rng = np.random.default_rng(10)
    xy = (rng.uniform(-240, 240, 340), rng.uniform(-25, 25, 340))
    ellipses = ([1., 1., 208., 18., 4.], [2., 3., 110., 9., 2.])
    p = np.array([5., .5, .01, .01, .25, .001, 10., 2., 180., 1., 1., 30., 17.])
    args = (xy, np.zeros(340), ellipses)
    expected = rings.band_residual(p, *args, jac=True)
    for j, step in enumerate(np.eye(len(p))*1.e-6):
        diff = (rings.band_residual(p+step, *args)-rings.band_residual(p-step, *args))/2.e-6
        np.testing.assert_allclose(expected[:, j], diff, atol=2.e-6, rtol=1.e-5)


def test_contour_ledger_separates_bands_and_breaks_at_rejected_exposures():
    records = np.zeros((8, len(rings.BAND_COLUMNS)))
    records[:, 0] = [0, 1, 2, 3, 4, 5, 2, 3]
    records[-2:, 1] = 1
    records[2, 2] = rings.BAND_REASONS.index("arc_disagreement")
    records[:, rings.BAND_COLUMNS.index("dx")] = [18.]*6+[-10., -9.]
    labels = ["house:inner", "house:outer"]
    values = rings.contour_signals(records, labels, 6)
    assert np.isnan(values[labels[0]][2]) and values[labels[1]][2] == -10.
    q = dict(bands=records, band_labels=labels, pts=np.arange(6)*256+340)
    rows = list(rings.contour_rows("s01", q))
    assert rows[2]["decision"] == "arc_disagreement" and rows[2]["dx_px"] is None
    assert rows[6]["pts"] == 852 and rows[6]["dx_px"] == -10.
    assert not list(rings.contour_rows("s02", {}))
    assert [i.tolist() for i in visual.runs(values[labels[0]], 8., 3)] == [[3, 4, 5]]
    with pytest.raises(ValueError, match="duplicate"):
        rings.contour_signals(np.vstack((records, records[2])), labels, 6)
    for col, bad in [(0, 1.5), (0, 6), (1, -1), (2, 12), (rings.BAND_COLUMNS.index("dx"), np.nan)]:
        damaged = records.copy()
        damaged[0, col] = bad
        with pytest.raises(ValueError, match="invalid ring"):
            rings.contour_signals(damaged, labels, 6)


def test_ring_signal_keeps_sign_separates_width_and_never_bridges_missing_sides():
    pts = np.arange(100, 107)*256
    data = [dict(label="house", pts=str(t), centre_dx_px="18", width_delta_px="-22")
            for t in pts[[0, 1, 3, 4, 5]]]
    shift, span = visual.flank_signals(pts, data)["house"]
    assert np.isnan(shift[2]) and np.isnan(span[2])
    assert [r.tolist() for r in visual.runs(shift, 8, 3)] == [[3, 4, 5]]
    assert [r.tolist() for r in visual.runs(span, 12, 3)] == [[3, 4, 5]]
    assert shift[4] == 18 and span[4] == -22
    with pytest.raises(ValueError, match="flank clock"):
        visual.flank_signals(pts, [dict(data[0], pts=100*256+1)])
    with pytest.raises(ValueError, match="duplicate"):
        visual.flank_signals(pts, data+data[:1])


def test_skip_target_before_opening_any_registration(tmp_path):
    path = tmp_path/"reference.json"
    path.write_text(json.dumps(dict(schema="rinkspace.ptz-audit/1", event_id="test",
                                    reference="also-absent.json",
                                    programmes=[dict(registration="programmes/target/missing.json")])))
    with pytest.raises(ValueError, match="empty/duplicate"):
        plan(path, navigation_target="target")


def test_folded_radial_extrapolation_keeps_head_and_valid_lens():
    r = np.zeros(43)
    r[24], r[26], r[27], r[38] = 4000., 959.5, 539.5, np.log(3500.)
    f = np.geomspace(1500., 9000., 100)
    assert condition_zoom(r, [2200., 8000.], f) is r
    r[40] = -4.
    assert lens_domain(r, f)[0].min() < 0
    new = condition_zoom(r, [2200., 8000.], f)
    assert lens_domain(new, f)[0].min() > .35
    other = np.setdiff1d(np.arange(43), [31,32,33,34,39,40])
    np.testing.assert_array_equal(new[other], r[other])
    assert condition_zoom(r, [2200., 8000.], f[:2]) is r


def test_mask_bridge_needs_two_consistent_detections():
    boxes = [[[150, 100, 300, 300]], *[[] for _ in range(10)], [[145, 105, 300, 310]]]
    missing = np.asarray([not seq for seq in boxes])
    envelope = obs.bracket_mask(boxes, missing, 5, 12)
    assert envelope[0] < 145 and envelope[3] > 310
    assert obs.bracket_mask(boxes, missing, 5, 10) is None
    assert obs.bracket_mask(boxes[:-1], missing[:-1], 5, 12) is None
    boxes[-1] = [[50, 100, 140, 310]]
    assert obs.bracket_mask(boxes, missing, 5, 12) is None
    boxes[-1] *= 2
    assert obs.bracket_mask(boxes, missing, 5, 12) is None


def test_recover_verifies_hash_and_context(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root/"k_seed.npz").write_bytes(b"seed")
    (root/"mask").write_bytes(b"mask")
    values = dict(clock=[10,20], source_sha256="s", field_sha256="g",
                  seed_sha256=digest(root/"k_seed.npz"), mask_sha256=digest(root/"mask"))
    np.savez(root/"original.npz", **values)
    w = dict(out=root, mask=root/"mask", source_sha256="s", field="g",
             shots={"k":dict(pts=np.arange(0,40,10), live=np.array([False,True,True,False]))})
    monkeypatch.setattr(obs, "seed_camera", lambda *_: None)
    calls = []
    def capture(*args, destination, legacy=False):
        calls.append(legacy)
        with destination.open("wb") as stream:
            np.savez(stream, **values, **({"legacy":True} if legacy else {}))
    monkeypatch.setattr(obs, "capture", capture)
    def final(sha):
        np.savez(root/"k_final_data.npz", profiles_sha256=sha, source_sha256="s", field_sha256="g")
    path = root/"k_source.npz"
    final("no match")
    with pytest.raises(ValueError, match="different regenerated"):
        obs.recover(w, "k")
    assert not path.exists()
    final(digest(root/"original.npz"))
    obs.recover(w, "k")
    obs.recover(w, "k")
    assert calls == [True,False,True,False]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed image"):
        obs.recover(w, "k")
    assert path.read_bytes() == b"changed"


def test_signed_runs_do_not_cross_gaps_or_reverse_sign():
    a = np.r_[np.full(5, -6.), np.full(4, 6.), np.nan, np.full(5, 4.), 3.]
    assert [g.tolist() for g in visual.runs(a, 4., 5)] == [list(range(5)), list(range(10,15))]


def columns(n=7):
    t = np.repeat(np.arange(n), 5)
    y = np.tile([300.,340.], (len(t),1))
    return dict(pts=50+2*np.arange(n), frame=t, flags=np.zeros(len(t), np.uint8),
                pid=t*0, stripes=0, labels=["ring"], col=np.tile(np.arange(5),n),
                edges=y+[6.,2.], y=y, slope=y*0, station=y*.001,
                eligible=np.ones(n,bool), masked=np.zeros(n,bool))


def test_missed_arc_and_no_false_pass_on_missing_rail():
    q = columns()
    n = len(q["pts"])
    rails = dict(top=np.zeros(n), bottom=np.zeros(n), top_count=np.full(n,5), bottom_count=np.full(n,5))
    rails["top"][0] = np.nan
    r = dict(pts=q["pts"], flow_median=np.zeros(n-1), flow_n=np.full(n-1, 10),
             mid=np.zeros(n), status=np.zeros((n,4)), layers=np.zeros((n,4)),
             p95=np.ones(n), ratio=np.ones(n))
    counts, frames, between, windows, data = visual.diagnose("s", "m", q, rails, {}, r)
    assert counts["missed"] == n and counts["paired"] == n-1 and counts["clear"] == 0
    assert "no_blue" in frames[0]["gaps"] and "ice_vs_blue" not in frames[0]["alarms"]
    assert [u["material"] for u in windows if u["reason"] == "ice_vs_blue"] == ["ring/far"]
    assert len(between) == n-1 and len(data) == n*2
    assert between[-1]["next_pts"] == q["pts"][-1]
    q["flags"][:] = 6
    c, f, _, _, _ = visual.diagnose("s", "m", q, rails, {}, r)
    assert c["reread"] == c["check"] == 0 and "unreadable" in f[0]["gaps"]


def test_ice_column_identity_overlap_and_budget():
    q = columns()
    direct = dict(family=np.array([0]), frame=np.array([0]), uv=np.array([[30.,306.]]))
    r, why = ice.select_columns(q,direct)
    assert why[0] == 2 and why[5] == 0
    assert len(np.unique(r["selected"])) == len(why)
    q["pid"][0] = 1
    q["col"][0] = q["col"][1]
    _, why = ice.select_columns(q,direct)
    assert why[0] == why[1] == 1
    frame = np.repeat([0,1],40)
    mass = ice.column_mass(frame, np.tile(np.arange(40)%2, 2), np.full(80, 5.), 2, np.array([0,3]))
    np.testing.assert_allclose(np.bincount(frame,mass), [1.,12.8])
    assert (mass > 0.).all()


def test_queue_compacts_only_overlapping_windows_within_a_shot():
    row = dict(shot="a", level="check", first_pts=10, last_pts=30, peak_px=6., exposures=11,
               reason="ice_vs_blue")
    other = dict(row, shot="b")
    later = dict(row, first_pts=32, last_pts=52)
    result = visual.prioritize([dict(row, reason="fit"), other, later, row, dict(row, level="weak")])
    assert result == [other, later, row]


def test_camera_comparison_retains_invalid_counts_and_only_pairs_like_rows():
    data = np.array([[2., -4.], [np.nan, 13.], [71., np.nan], [-2., 4.]])
    result = visual.paired_stats("s", "ice", data)
    assert result["paired"] == 2 and result["total"] == 4
    assert result["archive_invalid"] == result["new_invalid"] == 1
    assert result["archive_p95"] == 2. and result["new_p95"] == 4.


def test_flow_weakness_does_not_become_a_drift_alarm():
    r = dict(pts=np.arange(6), flow_median=np.array([.2, np.nan, 2., 4., .5]),
             flow_n=np.array([100, 0, 3, 100, 90]), mid=np.zeros(6), status=np.zeros((6,4)),
             slow_drift=np.full((5,3,2), np.nan))
    r["slow_drift"][0, 1] = [-1., 1.]
    missing, drift, alarms = visual.motion_flags(r)
    assert missing.tolist() == [False, True, True, False, False]
    assert alarms.tolist() == [True, False, False, True, False]
    assert drift[0] == pytest.approx(np.sqrt(2))
    r["status"][1,3] = 1
    with pytest.raises(ValueError, match="missing intermediate"):
        visual.motion_flags(r)


def test_wide_support_needs_independent_runs_and_a_total_budget():
    from rinkspace.session.ptz_bundle import wide_support
    assert wide_support([np.ones(11), np.ones(13)])
    assert not wide_support([np.ones(23), np.tile([1, 0], 15)])
    assert not wide_support([np.ones(11), np.ones(12)])
    assert not wide_support([np.ones(40)])


def test_reference_needs_independent_programmes_and_extrapolation():
    from rinkspace.session.ptz_resection import supported_reference
    rigs = {k:np.zeros(43) for k in ("base/a", "other/a", "other/b")}
    rigs["base/a"][19] = 1.5
    ranges = {"base/a":(2200, 7000), "other/a":(1800, 8500), "other/b":(1900, 5500)}
    focals = [1500, 1550, 1600, 6400, 7000, 7900]
    assert supported_reference("base/a", rigs, ranges, focals, 1.) == "base/a"
    rigs["third/a"], ranges["third/a"] = np.zeros(43), (2200, 10000)
    assert supported_reference("base/a", rigs, ranges, focals, 1.) == "other/a"
    assert supported_reference("base/a", rigs, ranges, [2500]*10, 1.) == "base/a"
    rigs["base/a"][19] = .02
    assert supported_reference("base/a", rigs, ranges, focals, 1.) == "base/a"


def test_depth_is_a_copy_of_ice_only():
    from rinkspace.review.ptz_geometry import raised_path
    p = dict(layer="ice", kind=0, parameters=[1.,2.,0.,4.,5.,0.])
    assert raised_path(p, -.02)["parameters"] == [1.,2.,-.02,4.,5.,-.02]
    assert raised_path(dict(p, kind=1), -.02)["parameters"][5] == p["parameters"][5] == 0.
    board = dict(p, layer="board")
    assert raised_path(board, -.02) is board and raised_path(p, 0.) is p


def test_stripe_pairs_reject_missing_frames_and_preserve_replay():
    n = 7
    q = columns(n)
    for key in ("frame", "flags", "col", "slope", "station"):
        q[key] = np.concatenate([q[key], q[key]])
    pid = np.repeat([0,1], n*5)
    y = np.repeat((800.-400.*pid)[:,None], 2, axis=1)
    q.update(pid=pid, stripes=2, labels=["line_a","line_b"], y=y,
             edges=y+[[-5.,5.]]+np.where(pid[:,None] == 0, -3., 3.))
    a = dict(family=np.array([0]), frame=np.array([0]), uv=np.array([[30.,797.]]))
    r, why = ice.select_columns(q, a)
    assert why[0] == 2 and len(ice.stripe_pairs(r, why, n)) == n*5
    why[15] = 1
    assert not len(ice.stripe_pairs(r, why, n))
    rails = dict(top=np.zeros(n), bottom=np.zeros(n), top_count=np.full(n,5), bottom_count=np.full(n,5))
    replay = dict(pts=q["pts"], flow_median=np.zeros(n-1), flow_n=np.full(n-1, 10),
                  mid=np.zeros(n), status=np.zeros((n,4)), layers=np.ones((n,4)),
                  p95=np.ones(n), ratio=np.ones(n))
    _, frames, _, windows, _ = visual.diagnose("s", "m", q, rails, {}, replay)
    assert [item["peak_px"] for item in windows if item["reason"] == "stripe_spacing"] == [-6.]
    assert all(f["p95_px"] == 1. for f in frames)


def test_consensus_motion_requires_space_and_consistent_clock():
    from types import SimpleNamespace
    from rinkspace.session.ptz_curve_repair import reconstruction_tracks, tracks
    c = SimpleNamespace(pts=np.arange(8), time=np.arange(8)*.02, ctrl=np.zeros((10,3)), first=-.02, dt=.02)
    x = np.tile(np.arange(24)*64., 7)
    ids = np.repeat(np.arange(7), 24)
    x[ids == 0] = 40.
    p = np.c_[x, x*0+100., x+12., x*0+98., np.ones((len(x),3))]
    rec = reconstruction_tracks(ids, p, c)
    assert not rec["visible"][0] and (tracks(rec)[0] > 0).all()
    np.testing.assert_allclose(rec["velocity"][1,:4], [12.,-2.,0.,0.], atol=1.e-9)
    with pytest.raises(ValueError, match="native motion"):
        reconstruction_tracks(ids[::-1], p, c)


def test_motion_decision_rejects_regressions_in_sparse_materials():
    from rinkspace.session.ptz_curve_repair import motion_decision
    a, b = np.array([1.,.3,.4]), np.array([.4,.2,.3])
    z = np.ones(100)
    group = np.r_[5, np.zeros(99)]
    assert motion_decision(a, b, z, z, group) == "apply"
    assert motion_decision(b, a, z, z, group) == "motion_tail"
    assert motion_decision(a, b, z, np.r_[2., z[1:]], group) == "material_tail"
    assert motion_decision(a, b*np.nan, z, z, group) == "support"
    before = np.r_[np.ones(100), 5., 1.]
    after = np.r_[np.full(100, .5), .5, 4.]
    assert motion_decision(before, after, z, z, group) == "motion_tail"


def test_reread_only_weak_pairs_with_exact_native_clock(monkeypatch):
    from types import SimpleNamespace
    from rinkspace.review import ptz_inputs, ptz_pixels, ptz_line_native
    from rinkspace.session.ptz_curve_repair import reread_motion, tracks
    pts = 100+np.arange(9)*2
    c = SimpleNamespace(pts=pts, time=np.arange(9)*.02, ctrl=np.zeros((11,3)), first=-.02, dt=.02)
    ids = np.array([1,2,5])
    seen = []
    def frames(_, span):
        seen.append(list(span))
        return ((i, [np.full((1,1), tick)], None) for i,tick in enumerate(span))
    def raw(a,b,box_a,box_b):
        assert b.item() == a.item()+2
        x = np.arange(24)*60.
        return None, np.c_[x, x*0+10, x+6, x*0+11, np.ones((24,5))]
    monkeypatch.setattr(ptz_inputs, "frames", frames)
    monkeypatch.setattr(ptz_pixels, "people", lambda w,t: ([[]]*len(t),t))
    monkeypatch.setattr(ptz_line_native, "raw_step", raw)
    rec, table = reread_motion({}, c, ids, np.arange(8), np.ones((8,7)))
    assert seen == [[102,104,106],[110,112]]
    assert table.shape == (72,10)
    assert np.array_equal(tracks(rec)[0], np.repeat(ids,24))
    monkeypatch.setattr(ptz_pixels, "people", lambda w,t: ([[]]*len(t),t+2))
    with pytest.raises(ValueError, match="mask clock"):
        reread_motion({}, c, ids, np.arange(8), np.ones((8,7)))


def test_word_change_requires_same_visible_part_and_timestamp(tmp_path):
    src = tmp_path/"print_groups.csv"
    src.write_text("shot,pts,label,word,part,status,selected,x,dx,dy\n"
                   "s,10,A,one,on,ok,True,30,5,1\ns,12,A,one,on,ok,True,30,2,0\n"
                   "s,14,A,one,ne,ok,True,30,8,1\ns,18,A,one,ne,ok,True,30,0,1\n")
    summary = dict(evidence={src.name:dict(sha256=digest(src))}, print_groups=dict(lookback_frames=10))
    words, _ = visual.print_support(tmp_path,summary,2)
    assert words["s",12,"A","change_dx"] == [(0,-3.)]
    assert not any(k[3].startswith("change") and k[1] != 12 for k in words)


def test_triage_does_not_hide_simultaneous_arcs_or_a_one_step_jump():
    base = dict(shot="s", first_pts=10, last_pts=18, level="check", reason="ice_vs_blue",
                peak_px=7., exposures=5, material="ring/far")
    items = [base, dict(base, reason="ice_offset"), dict(base, material="ring/near"),
             dict(base, reason="flow", last_pts=12, exposures=2, peak_px=3., material=""),
             dict(base, reason="print", material="Ad/1/dx"),
             dict(base, reason="print", material="Ad/1/change_dx")]
    keys = [("s", t, "Ad", "dx") for t in (10,12)]
    groups, checks = visual.triage(items, 2, ({k:[(1,.2)] for k in keys}, {k:[(1,8.)] for k in keys}))
    assert len(checks) == 6 and len(groups) == 3
    assert checks[0]["case"] == checks[1]["case"] != checks[2]["case"] and checks[3]["case"]
    assert checks[4]["basis"] == "word_disagrees" and checks[5]["basis"] == "stroke_only"
    assert not checks[4]["case"] and all("case" not in row for row in items)
