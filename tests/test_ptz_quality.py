"""Source-pixel invariants. Synthetic strips require no event data or native core."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from rinkspace.review.ptz_inputs import Camera, digest
from rinkspace.review.ptz_profiles import (BORDER, FOOTPRINT, GATE, HUD, PERSON, clock_visible,
                                             footprint, strips, valid)
from rinkspace.review.ptz_quality import (BLUE, FALL, GRID, LINE, MASKED, MATCH, MIXED, OFFSET,
    PRINT, RISE, SUSPECT, UNSUPPORTED, WEAK, YELLOW, apply_crossings, band_overlap, decide, measure)
from rinkspace.review.ptz_quality_report import (conflict_runs, continuity, path_events, peers, ring_checks,
                                               tip_provenance, width_checks)
from rinkspace.review.ptz_quality_replay import changes, trial


def scan(y, family, signed=0., flag=0, probe=False, colour=0., ny=1.):
    raw = np.full((1, 5, len(GRID)), 128, np.uint8)
    raw[0, :3] = y
    raw[0, 3] = 128+np.asarray(colour)
    kind = np.array([family])
    m, strong, clear = measure(raw, kind, np.array([ny]))
    return m[0], decide(m, strong, clear, np.array([flag]), kind, np.array([signed]), np.array([probe]))[0]


def test_line_uses_both_flanks_and_ignores_fit_when_rereading():
    y = np.where(abs(GRID-6) <= 4, 120, 190)
    a, x = scan(y, LINE, -6.)
    b, v = scan(y, LINE, 0.)
    assert x == v == SUSPECT
    assert a[0] == pytest.approx(6, abs=.2)
    np.testing.assert_array_equal(a, b)
    assert scan(np.where(GRID >= 0, 200, 140), LINE)[1] == WEAK
    assert scan(y, LINE, probe=True)[1] == OFFSET


def test_normal_direction_and_shift_add_to_signed_projection_error():
    y = np.where(GRID >= 2, 190, 140)
    for v, family, direction in [(y, RISE, 1), (y[::-1], FALL, -1)]:
        assert scan(v, family, 3.5*direction)[1] == OFFSET
        assert scan(v, family, -3.5*direction)[1] == MATCH
    assert scan(np.where(GRID >= 7, 190, 140), PRINT)[1] == MIXED
    assert scan(np.full(49, 190), LINE)[1] == WEAK


@pytest.mark.parametrize("flag", [PERSON, HUD, GATE, FOOTPRINT, BORDER])
def test_hidden_or_truncated_readings_never_move_points(flag):
    y = np.where(GRID >= 7, 190, 140)
    assert scan(y, RISE, flag=flag)[1] == (UNSUPPORTED if flag == BORDER else MASKED)


def test_band_rejects_stronger_opposite_edge_and_requires_real_colour():
    blue = ((GRID >= 0) & (GRID < 10)).astype(float)
    y = np.where(GRID < 0, 120, np.where(blue, 80, 230))
    m, state = scan(y, BLUE, colour=32*blue)
    assert abs(m[0]) < 2 and state == MATCH
    assert scan(y, BLUE)[1] == WEAK
    assert scan(y[::-1], BLUE, colour=32*blue[::-1], ny=-1.)[1] == MATCH
    assert scan(y[::-1], YELLOW, colour=-32*blue[::-1])[1] == MATCH
    broad = 1/(1+np.exp(-(GRID-3.5)/4.5))
    m, state = scan(170-105*broad, BLUE, colour=30*broad)
    assert 16 < m[2] < 24 and state == MATCH


def test_true_pixel_strips_and_clock_mask_are_not_predicted_coordinates():
    y = np.tile(np.arange(128, dtype=np.uint8), (80, 1))
    c = np.full((40, 64), 122, np.uint8)
    xy = np.array([[55, 35]], np.float32)
    n = np.array([[1, 0]], np.float32)
    profiles = strips((y, c, c), xy, n)
    np.testing.assert_array_equal(profiles[0, 0], 55+GRID)
    assert (profiles[0, 3:] == 122).all()
    box = [[65, 32, 69, 38]]
    assert not footprint(xy, 0, box)[0] and footprint(xy, abs(n)*24, box)[0]
    image = np.full((80, 90), 195, np.uint8)
    assert not clock_visible(image, [0, 0, 90, 80])
    image[18:62, 20:30] = 70
    assert clock_visible(image, [0, 0, 90, 80])


def test_crossing_requires_two_independent_readable_axes():
    normals = np.eye(2)
    def apply(pair, n=normals, shift=(0, 0)):
        return apply_crossings(np.asarray(pair), np.ones(2, bool), np.array([False, True]),
                               np.array([17, 17]), n, np.asarray(shift))[0]
    assert apply([MATCH, OFFSET]) == OFFSET
    assert apply([MATCH, WEAK]) == WEAK
    assert apply([MATCH, MASKED]) == MASKED
    assert apply([MATCH, MATCH], np.ones((2, 2))) == WEAK
    assert apply([MATCH, MATCH], shift=(2.4, 2.4)) == MIXED
    assert apply_crossings(np.array([MATCH]), np.array([True]), np.array([False]),
                           np.array([1]), normals[:1], np.zeros(1))[0] == UNSUPPORTED


def test_annulus_veto_requires_position_width_and_orientation():
    xy = np.array([[25., 0], [25., 0], [25., 0], [35., 0]])
    jac = np.tile(np.eye(2), (4, 1, 1))
    n = np.array([[1, 0], [1, 0], [0, 1], [1, 0]])
    hits, width = band_overlap(xy, jac, n, np.array([10, 3, 10, 10]), np.zeros(2), 20, 30)
    assert hits.tolist() == [True, False, False, False]
    assert width[0] == pytest.approx(10)


def test_interpolation_requires_distinct_flanks_and_same_branch():
    xy = np.array([[0, 0], [-80, 7], [80, 7]], float)
    n = np.tile([0., 1.], (3, 1))
    m = np.array([[7., 18., 4., 1., .5, .2]])
    def corroborated():
        return peers(xy, n, np.array([7., 0., 0.]), m, np.array([0]), np.array([1, 2]))[0, 2]
    assert corroborated() == 7
    n[2] *= -1
    assert np.isnan(corroborated())
    n[2] *= -1
    xy[2, 0] = -40
    assert np.isnan(corroborated())


def test_nearest_tip_rejects_wrong_exposure_path_probe_and_secondary_axis():
    z = dict(row=np.array([1, 2, 3, -1, 4]), path=np.array([0, 0, 1, 0, 0]), pts=np.arange(2),
             secondary=np.array([0,0,0,0,1], bool), frame=np.array([0,1,0,0,0]),
             state=np.array([WEAK, MATCH, MATCH, MATCH, MATCH]))
    tips = np.zeros((2, 13))
    tips[:, 3] = 1
    tips[1, 0] = 1
    xy = np.array([[30., 0], [10, 0], [5, 0], [0, 0], [0, 0]])
    counts, dist = tip_provenance(tips, z, xy)
    assert counts.tolist() == [1, 1] and dist[:, 0].tolist() == [30., 10.]
    assert np.isnan(dist[0, 1]) and dist[1, 1] == 10
    tables = dict(tips=[], pairs=[])
    ring_checks(dict(programme="p", shot="s", tb=[1, 50]), dict(rings=["A","B"]), z, xy,
                [["a","A","ice"], ["b","B","ice"]], tips, np.zeros(2, np.uint8), tables)
    assert not tables["pairs"]


def test_repeated_drift_is_signed_and_stops_at_a_gap():
    w = dict(programme="p", shot="s", tb=[1, 1000], step=20)
    frames = np.repeat([0, 1, 2, 4, 5], 3)
    xy = np.tile([[20., 0], [40., 0], [60., 0]], (5, 1))
    n = len(frames)
    z = dict(frame=frames, pts=np.arange(6)*20+100, path=np.zeros(n, int), state=np.full(n, OFFSET),
             measurements=np.zeros((n, 6)), signed=np.full(n, -6.), row=np.arange(n),
             secondary=np.zeros(n, bool), fixed=np.zeros(n, bool))
    tables = dict(drift=[], events=[], rereads=[])
    path_events(w, z, xy, np.ones_like(xy), [["x","X","ice"]], [], [], tables)
    assert [v["pts"] for v in tables["drift"]] == [100, 120, 140]
    assert tables["events"][0]["median_px"] == -6.
    pair = np.tile([0., 6.], (n, 1))
    r = list(changes(frames, z["path"], xy, pair, [["x","X","ice"]], z["pts"], w, "new"))
    assert len(r) == 1 and r[0]["exposures"] == 3
    assert not list(changes(frames, z["path"], xy, pair[:, ::-1], [["x","X","ice"]], z["pts"], w, "new"))
    tables["conflicts"] = [dict(**w, pts=k, label="X", competing="Z", pid=0) for k in z["pts"][frames]]
    conflict_runs([(w,)], tables)
    assert len(tables["identity"]) == 1 and tables["identity"][0]["points"] == 9


def test_cache_rechecks_bytes_and_candidate_native_clock(tmp_path):
    path = tmp_path/"test.npz"
    cam = Camera(np.array([128, 384]), np.zeros(43), np.ones((7,3)), np.arange(2)/50, -.06, .02)
    np.savez(path, **vars(cam))
    manifest = dict(key={"v":1}, sha256=digest(path))
    (tmp_path/"test.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert valid(tmp_path, "test", {"v":1}) and not valid(tmp_path, "test", {"v":2})
    np.testing.assert_array_equal(trial(cam, path).pts, cam.pts)
    with pytest.raises(ValueError, match="clock"):
        trial(replace(cam, pts=cam.pts+1), path)
    path.write_bytes(b"stale")
    assert not valid(tmp_path, "test", {"v":1})


def test_continuity_requires_both_native_neighbours_and_rejects_jumps():
    center = np.full(5, -7.)
    adj = np.array([[-6., -8.], [-6., -8.], [-14.5, .5], [3., 1.], [-7., np.nan]])
    visible = np.ones((5, 2), bool)
    visible[1, 0] = False
    assert continuity(center, adj, visible).tolist() == [True, False, False, False, False]


def test_width_check_never_pairs_across_exposures_or_reuses_a_partner():
    common = dict(programme="p", shot="s", pts=40, time="00:00.040", x=800.)
    outer = dict(**common, pid=1, label="ring:outer", y=220., proposed_y=214., shift=-6., row=1)
    middle = dict(**common, pid=2, label="ring:middle", y=190., proposed_y=196., shift=6., row=2)
    tables = {"continuous":[outer, middle, dict(outer, row=3, pts=80)]}
    s = {}
    width_checks(tables, s)
    assert s["locations"] == 2 and s["width_pairs"] == s["narrower"] == 1
    assert tables["widths"][0]["delta"] == -12.
    tables["continuous"].append(dict(middle, row=4))
    width_checks(tables, s)
    assert s["width_pairs"] == 0


def test_near_board_manifest_precedes_index_and_still_checks_hash(tmp_path):
    from rinkspace.vision_near_board_qualified import reread_qualified_near_board
    source = dict(source_sha256="recording", time_base="1/50", source_pts=0)
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(accepted_for_final_source_qualification=True,
        source=dict(sha256="recording", time_base="1/50"),
        index=dict(file=str(tmp_path/"absent.gz"), sha256="none"))), encoding="utf-8")
    ref = dict(path=str(path), sha256=digest(path))
    other = dict(source, source_sha256="other")
    assert reread_qualified_near_board(None, other, ref) is None
    with pytest.raises(FileNotFoundError):
        reread_qualified_near_board(None, source, ref)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed source-qualified"):
        reread_qualified_near_board(None, other, ref)


def test_padding_may_touch_window_only_with_a_complete_background():
    import cv2
    from rinkspace.vision_programme_ice_review import _actual_profile_candidates
    def marked(begin):
        v = np.full(45, 190., float)
        v[begin:begin+8] = 50
        smooth = cv2.GaussianBlur(v[None], (5,1), 1., borderType=cv2.BORDER_REPLICATE)[0]
        result = _actual_profile_candidates(np.zeros(2), np.array([0., 1.]), np.arange(45.),
            v, smooth, operator="paint_center", signal="dark", transition=None)
        assert len(result) == 1
        return result[0][2]
    assert not marked(12)
    assert marked(4)


def test_qualified_pixel_guard_rejects_one_changed_component_clock_or_channel():
    from rinkspace.vision_near_board_qualified import verify_qualified_pixels
    bgr = np.full((1080, 1920, 3), 100, np.uint8)
    bgr[:, :, 0] = 55
    binding = dict(source_pts=1000, time_base="1/90000", shot_id="s")
    row = dict(native_pts=1000, time_base="1/90000", shot_id="s",
               source_BGR_sha256=hashlib.sha256(bgr).hexdigest(),
               source_RGB_sha256=hashlib.sha256(bgr[..., ::-1].tobytes()).hexdigest())
    verify_qualified_pixels(bgr, binding, row)
    for bad in (dict(binding, source_pts=1001), dict(binding, time_base="1/50"), dict(binding, shot_id="t")):
        with pytest.raises(ValueError, match="different native source pixels"):
            verify_qualified_pixels(bgr, bad, row)
    with pytest.raises(ValueError, match="different native source pixels"):
        verify_qualified_pixels(bgr, binding, dict(row, source_RGB_sha256=row["source_BGR_sha256"]))
    bgr[20, 30, 1] += 1
    with pytest.raises(ValueError, match="different native source pixels"):
        verify_qualified_pixels(bgr, binding, row)
