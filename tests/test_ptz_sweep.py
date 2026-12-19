"""Screen comparisons, photometric controls and full-transfer safeguards."""
from dataclasses import dataclass

import numpy as np
import pytest

from rinkspace.review import ptz_sweep as sw, ptz_sweep_controls as co
from rinkspace.review import ptz_sweep_panels as pa, ptz_sweep_width as wd
from rinkspace.review import ptz_sweep_report as sr, ptz_sweep_replay as srp
from rinkspace.review import ptz_sweep_transfer as tr


def samples():
    a = np.zeros((6, len(sw.COLUMNS)))
    a[:, sw.S] = [10, 11, 12, 20, 21, 22]
    a[:, sw.X] = [100, 110, 120, 1650, 1675, 1700]
    a[:, sw.NY] = 1.
    a[:, sw.FX] = [1000, 1010, 1020, 1010, 1020, 1040]
    return a


def test_matching_requires_all_six_not_only_centres():
    a = samples()
    pairs = list(sw.pairs(a))
    assert pairs[0][2] == "focal"
    assert pairs[1][2] == "paired"
    assert np.array_equal(pairs[1][3].ravel(), np.arange(6))
    a[5, sw.Y] = 81.
    assert all(v[2] == "pitch_or_row" for v in sw.pairs(a))


@pytest.mark.parametrize("col,new", [(sw.NY, -1), (sw.K, 33), (sw.M, 1), (sw.S, 28), (sw.X, 1439)])
def test_no_bridging_or_identity_confusion(col, new):
    a = samples()
    a[4, col] = new
    assert all(v[3] is None for v in sw.pairs(a))


def test_opposite_limb_and_no_residual_selection():
    a = samples()
    a[:, sw.PREV] = [-1., 4., 0., 80., 2., 1.]
    _, _, _, pair = next(sw.pairs(a, [.05]))
    assert sr.contrasts(a[pair])[sw.PREV] == 2.
    a[3:, sw.NY] *= -1.
    assert all(v[3] is None for v in sw.pairs(a))


def test_no_partial_contrast_or_extrapolated_local_rail():
    v = np.zeros((2, 3, 1))
    v[0, 0] = np.nan
    assert np.isnan(sr.contrasts(v)[0])
    r = sw.bracket(np.array([-1., 10., 99., 450.]), np.array([0., 20., 300.]), np.array([0., 10., 1.]))
    assert r[1] == 5 and np.isnan(r[[0, 2, 3]]).all()


@dataclass
class Cam:
    rig: np.ndarray


def test_hardware_isolation():
    rig = np.arange(43.)
    a, b = Cam(rig.copy()), Cam(-rig.copy())
    b.rig[[24, 38]] = a.rig[[24, 38]]
    z = co.substitute(a, b, "pivot_z")
    assert np.array_equal(np.flatnonzero(z.rig != rig), [17])
    assert np.array_equal(a.rig, rig)
    b.rig[38] += 1.
    with pytest.raises(ValueError):
        co.substitute(a, b, "radial")
    b.rig[24] += 1.
    with pytest.raises(ValueError):
        co.substitute(a, b, "lens")


def test_signed_step_with_interleaved_verification():
    raw = np.full((16, 3, 89), 40, np.uint8)
    raw[:, 0, pa.RADIUS+8:] = 160
    result = pa.measure(raw, 1, 100.)
    assert result[-1] and result[0] == pytest.approx(7.5)
    assert not pa.measure(raw, -1, 100.)[-1]
    assert not pa.measure(raw, 1, 20.)[-1]
    raw[::2] = np.roll(raw[::2], 6, axis=-1)
    assert not pa.measure(raw, 1, 100.)[-1]


def test_near_search_cannot_override_remote_step():
    raw = np.full((16, 3, 89), 40, np.uint8)
    raw[:, 0, pa.RADIUS+4:] = 72
    raw[:, 0, pa.RADIUS+30:] = 200
    assert not pa.measure(raw, 1, 90.)[-1]


def test_no_width_across_exposures_or_occlusion():
    v = np.array([[1, 8, 9, 0, 150], [2, 9, 8, 1, 1500], [1, 12, 13, 1, 1000]])
    assert wd.pairs(v).size == 0
    v[1, 0] = 1
    assert np.array_equal(wd.pairs(v), [[0, 1]])
    v[1, 2] = 6
    with pytest.raises(ValueError):
        wd.pairs(v)


def test_ice_cannot_drive_wall_only_ptz():
    z = np.zeros((5, 22))
    z[:, 1] = [0, 1, 2, 3, 4]
    z[:, 8:11] = [[0, 1, -.5], [0, 1, .5], [0, 1, 0], [1, 0, 0], [0, 1, 1]]
    z[:, 7] = z[:, 8:11]@[5., 1., 3.]
    z[-1, 7] = -100.
    assert np.allclose(co.held(z), [5., 1., 0.])
    assert np.allclose(srp.local(z, "hold")[1][:, 0], co.held(z))
    assert np.allclose(srp.local(z, "free")[1][:, 0], [5., 1., 3.])
    assert np.array_equal(srp.local(z, "fixed")[0][:, 0], z[:, 7])
    assert srp.local(z, "both")[1][1, 0] < 0.
    assert wd.augment(z, np.array([[0., 0., 1.]]), [0.])[2] == pytest.approx(1.5)


def test_width_veto_uses_growth_and_cannot_skip_missing_frames():
    assert sr.width_alert(-1., 5.)
    assert not sr.width_alert(-6., 4.)
    assert not sr.pieces([0, 1, 2, 3, 3, 5, 6])
    assert np.array_equal(sr.pieces([6, 7, 8, 9, 10, 11, 14])[0], np.arange(6, 12))


def test_static_full_pivot_uses_both_fixed_components_and_rank_one_directions():
    from rinkspace.review import ptz_sweep_mount as mount
    x = np.array([[[1., 0., 0.], [0., 1., 0.]], [[4., 0., 0.], [0., 0., 1.]]])
    v = np.array([[1., 2.], [55., -1.]])
    n = np.array([[1., 0.], [0., 1.]])
    fixed = np.array([True, False])
    lhs, rhs, mag = mount.normal_system(x, v, n, fixed, np.ones(2))
    assert np.allclose(mag, [np.sqrt(5.), 1.])
    value, _ = mount.step(lhs, rhs)
    assert np.allclose(value, [1., 2., -1.])
    with pytest.raises(ValueError):
        mount.normal_system(x, v, n, fixed, np.array([1., 0.]))


def test_bounded_mount_and_time_grid_include_half_intervals():
    from rinkspace.review import ptz_sweep_mount as mount
    value, _ = mount.step(np.eye(3), np.array([500., 6., -7.]))
    assert np.allclose(value, [200., 5., -5.])

    class Path:
        pts = np.array([1024, 1280, 1536])
        time = np.array([0., .02, .04])

        def pose(self, core, t):
            return dict(status=np.zeros(len(t), int), log_f=t, pan=t, tilt=t, centre=np.zeros((len(t), 3)),
                        rotation=np.tile(np.eye(3), (len(t), 1, 1)))

    z, dz = tr.clocks(None, Path(), Path(), np.log(2.), .02)
    assert np.allclose(z[:, 0], [.0, .01, .02, .03, .04])
    assert np.allclose(dz, [-.02, .0, .02])


def test_surface_offset_never_mutates_frozen_geometry():
    from types import SimpleNamespace
    xyz = np.zeros((2, 3))
    base = SimpleNamespace(paths={}, keys=[], period=1., core=None, at=lambda key, s:(xyz, xyz))
    field = tr.Surface(base, {"top":.05, "print":0.})
    assert np.allclose(field.at("top", None)[0][:, 2], .05)
    assert not field.at("print", None)[0].any() and not xyz.any()


def test_independent_tangent_jump_cannot_mimic_a_camera_displacement():
    from rinkspace.review import ptz_sweep_station as st
    uv = np.array([[10., 15.], [9., 3.]])
    a = np.array([uv+80., uv+[0., .3], uv+[40., -80.]])
    b = a+[0., .15]
    old, new, cap, ids = st.matched(a, b, uv)
    assert np.allclose(old, .3) and np.allclose(new, .45) and np.allclose(cap, .15)
    assert np.all(ids == 1)
    rev = st.matched(b, a, uv)
    assert np.array_equal(rev[0], new) and np.array_equal(rev[1], old)
    with pytest.raises(ValueError):
        st.matched(a[:2], b, uv)


def test_a_real_pixel_failure_survives_the_common_station_pool():
    from rinkspace.review import ptz_sweep_station as st
    uv = np.zeros((3, 2))
    a = np.stack([uv, uv+[3., 0.]])
    old, new, cap, _ = st.matched(a, a+[0., 5.], uv)
    assert not old.any() and np.all(new == 5.) and np.all(cap == 5.)


def test_full_runs_require_three_correspondences_and_separate_paths():
    from types import SimpleNamespace
    w = dict(programme="p", shot="s", mount="main", tb=[1, 12800])
    d = dict(pts=256*np.arange(20)+2048, frame=np.repeat(np.arange(20), 3),
             layer=np.zeros(60, int), path=np.zeros(60, int), uv=np.zeros((60, 2)))
    d["path"][15:18] = 1
    d["path"][36] = 1
    dest = []
    sr.path_runs(d, SimpleNamespace(keys=["arc", "stripe"]), w, "arm", np.zeros(60), np.full(60, 5.), dest)
    assert [(v["path"], v["first"], v["last"]) for v in dest] == [("arc", 6, 11), ("arc", 13, 19)]
    assert dest[0]["pts"] == 2048+9*256


def test_protected_pairs_keep_shot_and_trial_separate(tmp_path):
    from collections import defaultdict
    from rinkspace.review.ptz_report import csv_file
    rows = []
    for frame in range(3):
        for contour in (("a", "b") if frame != 1 else ("a",)):
            row = dict(programme="p", shot="s", mount="end", contour=contour, required=int(contour == "a"),
                       frame=frame, pts=256*frame, time=str(frame))
            for model in sr.MODELS:
                row[model] = (-1 if contour == "a" else 1)*(frame+1)
                row[model+"_abs"] = abs(row[model])
            rows.append(row)
    assert all(r["mount"] == "end" for r in rows)
    tables = defaultdict(list, materials=rows)
    csv_file(tmp_path/"runs.csv", [dict(programme="p", shot="s", mount="end", model="joint_zoom", contour="a",
             change="worse", first=0, last=2, n=3, first_pts=0, last_pts=512, start="0", stop="2")])
    sr.protected(tables, tmp_path)
    assert [r["frame"] for r in tables["shared_frames"]] == [0, 2]
    assert tables["shared"][0]["mount_fit"] == -2.
    assert tables["shared"][0]["peer_mount_fit"] == 2.
    assert tables["protected"][0]["mount_fit"] == 2.


def test_input_gate_reports_evidence_gaps_and_real_width_regressions():
    from collections import defaultdict
    rows = defaultdict(list)
    r = dict(programme="p", mount="end")
    rows["input_shots"] = [dict(r, shot=k) for k in ("a", "b", "c")]
    rows["controls"] = [dict(r, shot="a"), dict(r, shot="b")]
    for i in range(6):
        for shot in ("a", "b"):
            rows["widths"].append(dict(r, shot=shot, panel="panel", active=int(shot == "b"), frame=i,
                                       pts=100+i, time="t", registered=-.2, previous=5.))
    sr.input_checks(rows)
    assert [z["decision"] for z in rows["input_shots"]] == ["no_sustained_alarm", "regression", "no_shared_view"]
    assert len(rows["input_checks"]) == 1 and rows["input_checks"][0]["last_pts"] == 105


def test_reference_visits_each_native_and_subframe_time():
    from types import SimpleNamespace
    from rinkspace.review.ptz_sweep_reference import trace

    class Path:
        pts = np.array([1111, 1367, 1623])
        time = np.array([.12, .14, .16])

        def pose(self, core, t):
            return dict(centre=np.zeros((len(t), 3)), status=np.zeros(len(t), int), pan=t, tilt=t, fx=10.+t,
                        rotation=np.tile(np.eye(3), (len(t), 1, 1)))

    out = trace(SimpleNamespace(core=None), Path(), Path())
    assert np.allclose(out[:, 0], [.12, .13, .14, .15, .16])
    assert np.allclose(out[:, 8], out[:, 9]) and not out[:, 7].any()
    wrong = Path()
    wrong.pts = wrong.pts+1
    with pytest.raises(ValueError):
        trace(SimpleNamespace(core=None), Path(), wrong)


def test_parallel_to_the_edge_is_not_a_normal_regression():
    from types import SimpleNamespace
    w = dict(programme="p", shot="s", mount="main", tb=[1, 12800])
    d = dict(pts=np.arange(11)*256, frame=np.repeat(np.arange(11), 3),
             path=np.zeros(33, int), layer=np.zeros(33, int), uv=np.zeros((33, 2)))
    dest = []
    f = SimpleNamespace(keys=["print"])
    before, after = np.ones(33), np.full(33, 6.)
    normal = np.zeros(33)
    sr.path_runs(d, f, w, "candidate", before, after, dest, (before, normal))
    assert not dest
    normal[15:] = -4.5
    sr.path_runs(d, f, w, "candidate", before, after, dest, (before, normal))
    assert len(dest) == 1 and dest[0]["n"] == 6 and dest[0]["first"] == 5
    assert dest[0]["normal_after"] == 4.5


def test_only_same_exposures_can_promote_a_disagreement_to_a_regression():
    from collections import defaultdict
    rows = defaultdict(list)
    rows["input_shots"] = [dict(programme="p", shot="a"), dict(programme="p", shot="b")]
    for r in rows["input_shots"]:
        rows["input_runs"].append(dict(r, change="worse"))
        rows["input_normal"].append(dict(r, change="worse"))
    rows["input_agree"].append(dict(rows["input_shots"][0], change="worse"))
    sr.input_checks(rows)
    assert [r["decision"] for r in rows["input_shots"]] == ["regression", "metric_disagreement"]
