"""Independent invariants for the offline audit. No event files or native DLL required."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rinkspace.review.ptz_audit import outputs, signature, valid_cache
from rinkspace.review.ptz_geometry import Field, match_rows, on_ice
from rinkspace.review.ptz_inputs import camera, checked, digest, packet_path
from rinkspace.review.ptz_pixels import board_columns, people, read_tip
from rinkspace.review.ptz_report import check_cases, consolidate
from rinkspace.review.ptz_signals import Series, flow_signals, grouped, intervals, ring_signals, source_time


def work():
    return dict(shot="s02", programme="example", epoch="a", mount="side", source_sha256="src",
                tb=[1, 12800], step=256, field="geom", geometry={"layout_revision": "layout"},
                scope=dict(native_frame_count=3, first_pts=256, last_pts=768), legacy=dict(first=-.06, dt=.02))


def test_camera_preserves_native_clock_and_support():
    w = work()
    one = dict(s02_pts=np.array([256, 512, 768]), s02_controls=np.zeros((12, 3)),
               s02_rig=np.zeros(43), s02_exposure_times=np.array([.2, .22, .26]))
    np.testing.assert_array_equal(camera(one, w).time, [.2, .22, .26])
    one.update(s02_times=np.array([-.2, -.18, -.16]), s02_first=-.34, s02_dt=.01)
    c = camera(one, w)
    assert c.first == -.34 and c.dt == .01 and c.time[0] == -.2
    assert source_time(256, [1, 12800]) == "00:00.020"
    for wrong in [dict(s02_pts=np.array([256, 512, 768.0])), dict(s02_pts=np.array([256, 510, 768])),
                  dict(source_sha256="wrong"), dict(s02_rig_id="other"), dict(geometry_sha256="stale")]:
        with pytest.raises(ValueError):
            camera(one | wrong, w)


def test_packed_clock_does_not_renumber_shot_or_average_rigs():
    z = dict(shot_ids=["s02"], source_offsets=[0, 3], control_offsets=[0, 8],
             source_pts=np.arange(256, 769, 256), controls=np.zeros((8, 3)), rig_by_source_pts=np.ones((3, 43)),
             control_dt=[.02], first_control_time=[-.14], local_exposure_seconds=np.array([-.06, -.04, -.02]))
    assert camera(z, work()).time[0] == -.06
    z["rig_by_source_pts"][1, 15] = 3
    with pytest.raises(ValueError, match="mixed mount"):
        camera(z, work())


def test_moved_packet_needs_hash_source_shot_and_programme(tmp_path):
    p = tmp_path / "relocated"
    p.write_bytes(b"pixels")
    sha = digest(p)
    new = dict(path=str(p), sha256=sha)
    old = dict(path=str(tmp_path / "lost"), sha256=sha)
    index = {("example", "s02", "src", sha): new}
    assert packet_path(old, index, "example", "s02", "src") == str(p)
    assert packet_path(old, index, "example", "s01", "src") is None
    assert packet_path(old, index, "example", "s02", "other") is None
    p.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA256"):
        checked(new)


def test_cache_detects_changed_trace(tmp_path):
    w = work()
    for fn in outputs("pixels"):
        (tmp_path / fn).write_bytes(b"ok")
    record = dict(signature=signature(w, "pixels"),
                  hashes={fn: digest(tmp_path / fn) for fn in outputs("pixels")})
    (tmp_path / "pixels.json").write_text(json.dumps(record), encoding="utf-8")
    assert valid_cache(w, tmp_path, "pixels")
    assert not valid_cache(w | dict(camera="new"), tmp_path, "pixels")
    (tmp_path / "pixels.npz").write_bytes(b"changed")
    assert not valid_cache(w, tmp_path, "pixels")


def test_join_is_multiset_and_prefers_same_identity():
    def rows(path, pts):
        n = len(path)
        return dict(pts=np.array(pts), row=np.arange(n), keep=np.ones(n, bool),
                    uv=np.ones((n, 2)), path=np.array(path))
    now = rows([1, 1, 2, 3], [1, 1, 1, 3])
    old = rows([2, 1, 5, 3], [1, 1, 1, 2])
    linked, removed = match_rows(now, old)
    assert linked.tolist() == [1, 2, 0, -1] and removed.tolist() == [3]


def test_duplicate_terminal_vertex_keeps_position():
    f = Field.__new__(Field)
    f.tables = {"glyph": (np.array([0., .5, 1.]), np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.]]),
                          np.array([[2., 0., 0.], [0., 0., 0.]]))}
    value, slope = f.at("glyph", np.array([.9]))
    np.testing.assert_allclose(value, [[1, 0, 0]])
    np.testing.assert_allclose(slope, [[2, 0, 0]])


def test_ice_inverse_and_pixel_directions():
    class Camera:
        rig = np.zeros(43)
        time = np.zeros(1)

        def pose(self, core, times):
            return dict(centre=np.array([[0., 0., 2.]]), rotation=np.diag([1., -1., -1.])[None],
                        cx=960, cy=540, fx=1000, fy=500, status=np.zeros(1), k1=0, k2=0, p1=0, p2=0)

        def project(self, core, index, w, jac):
            return dict(uv=w[:, :2]*[500, -250]+[960, 540], status=np.zeros(1),
                        jacobian_xyz=np.array([[[500, 0, 0], [0, -250, 0]]]))

    xy, inv = on_ice(None, Camera(), np.array([0]), np.array([[1010, 565]]))
    np.testing.assert_allclose(xy, [[.1, -.1]])
    np.testing.assert_allclose(inv[0], [[.002, 0], [0, -.004]])


def test_temporal_grouping_keeps_sign_and_cuts_separate():
    v = np.array([6., 6., np.nan, 7., -8., -8., -8.])
    assert [x.tolist() for x in intervals(v, (5, 3, 2))] == [[0, 1, 3], [4, 5, 6]]
    assert not list(intervals(v[:2], (5, 3, 2)))
    assert not list(intervals(v[2:4], (5, 3, 2)))
    med, n = grouped(np.array([0, 1, 1, 1]), np.array([np.nan, -2., -1., np.nan]), 3)
    assert np.isnan(med[0]) and med[1] == -1.5 and n.tolist() == [0, 2, 0]


def test_reversal_is_one_interval_and_paired_versions_are_independent():
    m = dict(pts=np.arange(4)*256, fx=np.full(4, 2000))
    s = Series(work(), m)
    s.add("reversal", "x", np.array([np.nan, 1., .1, np.nan]), np.array([np.nan, -1., 1.2, np.nan]),
          trigger={"current": np.zeros(4, bool), "previous": np.ones(4, bool)})
    assert [(e["state"], e["hits"], e["median"]) for e in s.events] == [("previous", 2, 1.1)]


def test_line_fallback_separates_normal_residual_and_tangential_slip(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rinkspace.review import ptz_geometry, ptz_inputs
    from rinkspace.review.ptz_signals import line_motion

    f = SimpleNamespace(paths={"line": {"kind": 0, "label": "line"}}, keys=["line"], core=None)
    xyz = np.array([[100., 100., 0], [450., 100., 0], [800., 100., 0]])
    class C:
        def project(self, core, ix, world):
            assert (ix == 1).all()
            return dict(uv=world[:, :2]+[10., 5.], status=np.zeros(3))
    monkeypatch.setattr(ptz_geometry, "field", lambda w: f)
    monkeypatch.setattr(ptz_inputs, "cameras", lambda w: (C(), None, None))
    pix = dict(pts=np.array([0, 256]), fx=np.ones(2), support=np.zeros(6, int))
    s = Series(work(), pix)
    a = dict(keep=np.ones(6, bool), current=np.ones(6, bool), fixed=np.zeros(6, bool),
             path=np.zeros(6, int), gate_row=np.zeros(6, bool), frame=np.repeat([0, 1], 3),
             uv=np.vstack([xyz[:, :2], xyz[:, :2]+[31., 6.]]), xyz=np.tile(xyz, (2, 1)),
             duv=np.repeat([[0., 0.], [0., 1.]], 3, axis=0), normal=np.tile([0., 1.], (6, 1)))
    frames = dict(motion_x=np.full(2, np.nan), motion_y=np.full(2, np.nan))
    line_motion(s, a, pix, frames, tmp_path)
    assert frames["normal_only_px"][0] == 1. and np.isnan(frames["normal_only_px"][-1])


def test_person_hint_never_crosses_cut(tmp_path):
    p = tmp_path / "boxes.npz"
    np.savez(p, pts=[0, 1024], offsets=[0, 1, 2], boxes=np.ones((2, 4)))
    boxes, pts = people(work() | dict(mask=p), np.array([256, 512, 768]))
    assert boxes == [[], [], []] and (pts == -1).all()


def test_gate_and_competing_stripes_are_not_clean_matches():
    points = np.array([[8., 50.], [8., 55.], [33., 45.]])
    params = (points, np.array([[0., 40.], [45., 40.]]), np.array([1, 1]), np.array([0., .002]), 1)
    data = board_columns(*params, [], dict(xy_bounds=[30, 44, 40, 46]))
    assert data[:, 4].tolist() == [2, 2, -1]


def test_two_ring_readers_recover_displacement_and_keep_blur():
    y, x = np.mgrid[:140, :300]
    image = (153+23/(1+np.exp(-(x-170+.015*(y-70)**2)/2))).astype(np.uint8)
    level, peak, width, _ = read_tip(image, 150, 70, 1)
    assert abs(level-20) < 2 and abs(peak-20) < 2 and width > 4
    assert np.isnan(read_tip(np.full_like(image, 150), 150, 70, 1)[0])


def test_ring_separation_respects_camera_direction():
    m = dict(pts=np.arange(6)*256, fx=np.full(6, 1000))
    m["tips"] = np.array([[i, pid, 0, 1, x, 500, dx, dx+1, 12, 0, np.nan, 1, 2]
                          for i in range(6) for pid, x, dx in [(0, 800, 10), (1, 500, -12)]])
    s = Series(work(), m)
    ring_signals(s, m, ["A", "B"])
    assert next(e for e in s.events if e["kind"] == "span")["median"] == 22


def test_one_straight_edge_cannot_vote_for_tangential_motion():
    n = 5
    f = np.zeros((4*4, 17))
    f[:, 0] = np.repeat(np.arange(4), 4)
    f[:, 2] = np.tile([50, 455, 940, 1400], 4)
    f[:, 4], f[:, 13] = 30, 1
    model = dict(pts=np.arange(n)*256, fx=np.full(n, 1500), flow=f, repeat=np.zeros(n-1),
                 times=np.arange(n)[:, None]*.02, invalid=np.zeros((n, 4)), midpoint_px=np.zeros(n))
    s, frames = Series(work(), model), {}
    flow_signals(s, model, frames)
    assert np.isnan(frames["motion_x"]).all() and not s.events


def test_cohorts_respect_installation_and_zoom():
    e = dict(state="current", kind="edge", label="a", mount="m", epoch="t", fx=2000,
             programme="p", shot="s", hits=8, median=9, score=1, peak=256)
    groups = consolidate([e, e | dict(programme="q"), e | dict(epoch="u"), e | dict(fx=4000)])
    assert len(groups) == 3 and groups[0]["programmes"] == 2


def test_case_cannot_hit_a_gap_or_different_entity(tmp_path):
    spec = dict(schema="rinkspace.ptz-review-cases/1", time_base=[1, 12800], cases=[
        dict(programme="example", shot="s02", title="test", kind="tip", labels=["A"], pts=[512])])
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(spec))
    np.savez(tmp_path / "pixels.npz", pts=[256, 512, 768])
    np.savez(tmp_path / "signals.npz", keys=[["tip", "A"], ["tip", "B"]], offsets=[0, 2, 3],
             data=[[0, 21, 22], [2, 21, 22], [1, 21, 22]])
    ev = dict(programme="example", shot="s02", state="current", kind="tip", label="A", start=256, end=768)
    assert check_cases(path, [(work(), tmp_path)], [ev])[0]["current_value"] is None
