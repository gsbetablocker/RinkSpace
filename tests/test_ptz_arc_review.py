"""Tests for native source attribution, complete-curve competition and camera controls."""
from fractions import Fraction
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_arc_policy as policy, ptz_arc_sources as sources
from rinkspace.review.ptz_arc_report import raw_errors, alarm_keys
from rinkspace.review.ptz_inputs import digest


def test_manual_edit_respects_video_and_integer_clock(tmp_path):
    folder = tmp_path/"edits"
    folder.mkdir()
    t = 2**54+7
    v = dict(provenance=dict(source=dict(video_sha256="native", time_base="1/12800", pts=t)))
    (folder/"edit.json").write_text(json.dumps(v))
    (tmp_path/"seed").write_text("")
    (tmp_path/"cases").write_text(json.dumps(dict(cases=[dict(packet_sha256="p", pts=t, end=t+100)])))
    spec = dict(edits="edits", seed_feedback="seed", cases="cases", protected=[dict(packet_sha256="q", pts=t, rows=[2])])
    _, seconds, marked = sources.checks(tmp_path, spec)
    assert ("native", Fraction(t, 12800)) in seconds
    assert ("native", Fraction(t+1, 12800)) not in seconds
    assert ("p", t, t+100, None) in marked and ("q", t, t, 2) in marked


def provenance(tmp_path):
    packet = tmp_path/"packet.npz"
    n = 5
    idx = np.arange(n)
    uv = np.c_[idx*12., idx*0.+55.]
    pts = idx*7+11
    hist = dict(programme_id="p", source=dict(sha256="source"), user_visual_acceptance=False)
    r = tmp_path/"registration"
    r.write_text(json.dumps(hist))
    np.savez(packet, source_row=idx, source_packet=np.ones(n, int), idx=idx, pts=pts, uv=uv,
             origin_row=np.array([-200, -201, -202, -1, -204]), path=np.full(n, "path"),
             material=np.full(n, "reader"), family=np.full(n, "ring"),
             station_fixed=np.array([0, 0, 0, 0, 1]), baseline_display=np.zeros(n, bool),
             admission_reason=np.full(n, "derived"))
    w = dict(programme="p", packet=packet, registration=r, tb=[1, 31], packet_sha256=digest(packet),
             source_sha256="source")
    d = dict(row=idx, original=uv, pts=pts, path=idx*0, frame=idx, gate=np.zeros(n, bool),
             radius=np.full(n, np.inf), fixed=np.zeros(n, bool))
    u = dict(locked=np.ones(n, bool), action=np.full(n, "keep"), scale=np.ones(n))
    spec = dict(families=dict(ring="label"), producer=dict(material="reader", admission="derived", origin_base=-200))
    protect = {("source", Fraction(int(pts[1]), 31))}
    marked = {(w["packet_sha256"], int(pts[2]), int(pts[2]), 2)}
    return w, [["path", "label", "ice"]], d, u, idx, spec, protect, marked, hist


def test_automatic_reader_needs_exact_origin_and_no_manual_record(tmp_path):
    args = provenance(tmp_path)
    z = sources.audit(*args)
    assert z["lineage"].tolist() == [True, True, True, False, True]
    assert z["auto"].tolist() == [True, False, False, False, False]
    args[-1]["user_visual_acceptance"] = True
    assert not sources.audit(*args)["auto"].any()


def test_pixel_mismatch_stops_replay(tmp_path):
    args = provenance(tmp_path)
    args[2]["original"][0, 1] += .125
    with pytest.raises(ValueError, match="native evidence"):
        sources.audit(*args)


def test_nearest_path_checks_the_other_limb():
    class Circle:
        keys = ["ring"]
        core = object()
        paths = {"ring":dict(kind=1)}
        def exact(self, key, s):
            phi = 2*np.pi*s
            return np.c_[250*np.cos(phi), 30*np.sin(phi), 0.*s]
        def at(self, key, s):
            phi = 2*np.pi*s
            return self.exact(key, s), 2*np.pi*np.c_[-250*np.sin(phi), 30*np.cos(phi), 0.*s]
    class Camera:
        def project(self, core, frame, xyz, **kw):
            return dict(uv=xyz[:, :2], status=np.zeros(len(frame), int),
                        jacobian_xyz=np.tile(np.eye(2, 3), (len(frame), 1, 1)))
    model = Circle()
    shot = SimpleNamespace(f=model, native=model.core)
    q = policy.nearest_path(shot, Camera(), np.array([4, 4]), np.array([[0., 29.], [0., -30.]]),
                            np.zeros(2, int))
    assert np.allclose(q["s"], [.25, .75]) and np.allclose(np.linalg.norm(q["duv"], axis=1), [1., 0.])


def test_bend_is_measured_on_actual_centres():
    t = np.linspace(.0, .46, 43)
    base = np.c_[250*np.cos(t*2*np.pi), 40*np.sin(t*2*np.pi)]
    a = dict(station=t, base=base, uv=base.copy(), live=np.ones(len(t), bool), score=np.zeros((len(t), 6)))
    def result():
        _, stats = policy.measured_arc(a, np.arange(len(t)), [])
        return policy.arc_supported(stats)
    assert result()
    a["uv"][:, 1] = 0.
    assert not result()
    assert not len(policy.measured_arc(a, np.arange(len(t)), np.arange(len(t)))[0]) == len(t)
    a["live"][:] = False
    assert not result()


def test_independent_arms_and_outside_patch():
    x = np.arange(-190., 191., 10.)
    points = np.c_[x, .035*x]
    points[abs(x) < 27, 1] = 20.
    err, count, span, both, length = policy.extended_line(points, np.zeros(2))
    assert err < 1.e-8 and count > 20 and span > 300 and both >= 3 and length > 100.
    assert policy.extended_line(points[x >= 0], np.zeros(2))[3] == 0.


def batch():
    n = 4
    ids = np.arange(n)
    d = dict(index=ids, original=np.c_[ids*24., np.full(n, 52.)], other=np.full(n, np.inf), family=np.full(n, "red"))
    u = dict(locked=np.ones(n, bool), temporal=np.ones(n, bool), row=ids,
             station=np.full(n, .3), target=np.full(n, 5), uv=d["original"].copy(),
             original=d["original"].copy(), reason=np.full(n, "stripe", "U28"), action=np.full(n, "keep", "U16"),
             scale=np.ones(n), duplicate_distance=np.full(n, np.inf), proposed=d["original"].copy())
    a = dict(circle=5, auto=np.ones(n, bool), lineage=np.ones(n, bool), manual=np.zeros(n, bool),
             bounded=np.zeros(n, bool), sampled=np.ones(13, bool), live=np.ones(13, bool))
    z = dict(ids=ids, frame=np.full(n, 6), alternative_gap=np.full((n, 2), 2.),
             original_gap=np.full((n, 2), 24.), circle_gap=np.full((n, 2), 24.),
             nearest_measured=np.full((n, 2), 30.), station=np.full(n, .45), proposal=d["original"]+.1,
             stats=np.tile([430., .4, 1.1, 5.], (n, 1)), remote=np.tile([.3, 17, 253., 5, 99.], (n, 1)),
             arc_clear=np.zeros(13, bool), stable=np.ones(n, bool), line=np.ones(n, bool), pid=np.full(n, 5),
             ordered=np.ones(n, bool), junction_distance=np.full(n, np.inf), rival=np.full(n, 2))
    return z, d, u, a


def test_circle_veto_both_cameras_and_direct_pixel():
    z, d, u, a = batch()
    z["circle_gap"][0, 0] = 1.5
    z["circle_gap"][1, 1] = 1.2
    z["nearest_measured"][2, 0] = 4.
    assert policy.qualify(z, d, u, a)["verdict"].tolist() == ["circle_overlap"]*3+["stripe"]


def test_resolution_cannot_come_from_absent_arc():
    z, d, u, a = batch()
    z["ordered"][:] = False
    z["stats"][:, 2] = 0.
    assert not (policy.qualify(z, d, u, a)["verdict"] == "stripe").any()
    z["arc_clear"][4:9] = True
    z["nearest_measured"][1, 1] = 12.
    assert (policy.qualify(z, d, u, a)["verdict"] == "stripe").tolist() == [False, True, False, False]


def test_bad_centre_or_incomplete_support_keeps_lock():
    z, d, u, a = batch()
    z["station"][0] = .02
    z["proposal"][1] += 4.
    z["stable"][2] = False
    z["junction_distance"][3] = 23.
    assert policy.qualify(z, d, u, a)["verdict"].tolist() == [
        "near_endpoint", "off_centre", "missing_trace", "near_junction"]


def test_only_verified_revisions_unlock_and_raw_uv_never_moves():
    z, d, u, a = batch()
    a["lineage"][2] = False
    a["manual"][3] = True
    a["auto"][2:] = False
    uv = np.vstack([d["original"], d["original"][0]+1.])
    e = dict(frame=np.full(5, 6), path=np.array([5, 5, 5, 5, 2]), uv=uv.copy())
    shot = SimpleNamespace(weight=np.ones(5), pixel=uv, n=5, c=SimpleNamespace(pts=np.arange(13)))
    v = policy.rebind(shot, e, d, u, a, z)
    assert v["locked"].tolist() == [False, False, True, True]
    assert v["historical_lock"].all() and u["locked"].all()
    assert v["scale"].tolist() == [.05, 1., 1., 1.]
    assert v["target"].tolist() == [2, 2, 5, 5]
    assert np.array_equal(v["uv"], d["original"]) and (u["action"] == "keep").all()


def test_raw_residual_uses_the_same_pixel_on_all_cameras():
    a = raw_errors(np.array([[12., 28.]]), np.array([[10., 29.]]), np.array([[0., -1.]]),
                   np.array([[-3., 1., 0.]]))
    assert a.tolist() == [[-2., 2., 1.]]


def test_alarm_does_not_migrate_to_a_different_path_or_clock():
    row = dict(programme="p", shot="s", pts=2**54+1, pid=5, rule="absolute", evidence="supported", candidate="trial")
    assert len(alarm_keys([row, dict(row, pts=2**54), dict(row, pid=3), dict(row, rule="run")], "trial")) == 3
