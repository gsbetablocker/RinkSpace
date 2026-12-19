"""Native clock, unmodified camera and trajectory sensitivity invariants."""

import json
import numpy as np
import pytest

from calibration.program_tracking.body_tracking import coupled_seed_inputs as seed
from calibration.program_tracking.body_tracking import programme_camera as camera
from calibration.program_tracking.body_tracking import programme_trajectory_impact as effect


def test_navigation_belongs_to_current_programme_and_exposure_clock(tmp_path):
    from calibration.program_tracking.body_tracking.coupled_span_review import _span_navigation

    record = dict(programme_id="target", source=dict(sha256="video"))
    pts = np.arange(256, 256 * 9, 256)
    clock = [1, 12800]
    src = tmp_path / "events.json"
    data = dict(programme_id="target", source_sha256="video", source_time_base=clock,
                flights=[dict(name="jump", takeoff_pts=[768, 1024], landing_pts=[1536, 1792])],
                rotations=[dict(name="spin", range=[0.02, 0.04])])
    src.write_text(json.dumps(data))
    assert _span_navigation(record, pts, clock, tmp_path, src) == [
        dict(label="spin", start_pts=256, end_pts=512),
        dict(label="jump", start_pts=768, end_pts=1792),
    ]
    for key, bad in [("programme_id", "other"), ("source_sha256", "old"), ("source_time_base", [1, 50])]:
        src.write_text(json.dumps({**data, key: bad}))
        with pytest.raises(ValueError, match="mismatch"):
            _span_navigation(record, pts, clock, tmp_path, src)
    src.write_text(json.dumps({**data, "rotations": [dict(name="off", range=[0.03, 0.04])]}))
    with pytest.raises(ValueError, match="native exposures"):
        _span_navigation(record, pts, clock, tmp_path, src)
    (tmp_path / "navigation.json").write_text(json.dumps(dict(
        time_base=clock, events=[dict(label="old", start_pts=256, end_pts=512)])))
    np.savez(tmp_path / "player_motion.npz", source_sha256="other")
    assert _span_navigation(record, pts, clock, tmp_path) == []


def test_leg_track_rejects_identity_flip_but_keeps_true_crossover_and_cut():
    from calibration.program_tracking.body_tracking.coupled_bundle_builder import temporal_leg_identity

    n = 50
    kps = np.zeros((n, 23, 3))
    kps[..., 2] = 5
    motion = np.r_[np.linspace(-100., 100., 36), np.full(14, -135.)]
    for left, right in ((13, 14), (15, 16), (19, 22)):
        kps[:, left, 0] = 702. + motion
        kps[:, right, 0] = 702. - motion
        kps[4:11, [left, right]] = kps[4:11, [right, left]]
    observed = temporal_leg_identity(kps, np.arange(n) >= 36,
                                     4096 + np.arange(n)*256, np.full(n, 325.), np.full(n, -1))
    np.testing.assert_array_equal(np.flatnonzero(observed), np.arange(4, 11))


def test_review_rejects_unchecked_failed_stale_or_incomplete_motion(tmp_path):
    path = tmp_path / "replay_motion.npz"
    reg = tmp_path / "reg.json"
    record = dict(
        schema="rinkspace.frozen_ptz_programme.v1", camera=dict(sha256="f"), source=dict(sha256="v")
    )
    reg.write_text(json.dumps(record), encoding="utf8")
    np.savez(path, pts=np.arange(3) * 256, source_sha256="v", camera_sha256="f")
    report = tmp_path / "impact" / "clearance.json"
    report.parent.mkdir()
    with pytest.raises(ValueError, match="Missing"):
        effect.require_trial_clearance(reg, path)
    clean = dict(
        frames=3,
        parameter_sha256=effect._sha256(path),
        subdivisions=4,
        native=dict(n=9, hits={}),
        passed=True,
    )
    for bad in [
        dict(passed=False),
        dict(native=dict(n=9, hits={"(7, 8)": [1.25]})),
        dict(native=dict(n=8, hits={})),
        dict(subdivisions=1, native=dict(n=3, hits={})),
        dict(parameter_sha256="previous"),
    ]:
        report.write_text(json.dumps({**clean, **bad}), encoding="utf8")
        with pytest.raises(ValueError):
            effect.require_trial_clearance(reg, path)
    report.write_text(json.dumps(clean), encoding="utf8")
    effect.require_trial_clearance(reg, path)
    reg.write_text(json.dumps(dict(record, camera=dict(sha256="other"))), encoding="utf8")
    with pytest.raises(ValueError, match="camera"):
        effect.require_trial_clearance(reg, path)
    reg.write_text(json.dumps(dict(record, schema="legacy")), encoding="utf8")
    effect.require_trial_clearance(reg, path)


def test_clearance_failure_preserves_evidence_and_stops_pipeline(tmp_path, monkeypatch):
    import sys
    from calibration.program_tracking.body_tracking import programme_clearance as checker

    report = dict(passed=False, native=dict(n=5, hits={"(7, 8)": [0.75]}))
    monkeypatch.setattr(checker, "verify_clearance", lambda *a, **kw: report)
    monkeypatch.setattr(
        sys,
        "argv",
        ["impact", "clearance", "--registration", str(tmp_path / "reg.json"), "--run", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as stop:
        effect.main()
    assert stop.value.code == 1
    assert json.loads((tmp_path / "impact/clearance.json").read_bytes()) == report


def test_native_camera_keeps_two_live_clocks(tmp_path):
    path = tmp_path / "camera.npz"
    names = ["s01", "s02"]
    record = dict(
        camera=dict(path=str(path)), source=dict(sha256="video"), geometry_binding=dict(value_sha256="layout")
    )
    scope = dict(
        required_shot_ids=names, source=record["source"], source_clock=dict(native_pts_step=256), shots=[]
    )
    raw = dict(shot_ids=names, source_sha256="video", geometry_sha256="layout", native_time_base=[1, 12800])
    starts = [-0.04, -0.06]
    spacings = [0.005, 0.02]
    for i, name in enumerate(names):
        p = 256 * (1 + 2 * i)
        scope["shots"].append(
            dict(
                id=name,
                rig_id="rig" + str(i),
                camera_index=i,
                processing=dict(first_pts=p, stop_pts_exclusive=p + 512),
            )
        )
        for key, value in dict(
            pts=[p, p + 256],
            context_pts=[p - 256, p, p + 256],
            live=[False, True, True],
            controls=np.zeros((16, 3)),
            rig_id="rig" + str(i),
            rig=[i, 1.0],
            times=[0.02, 0.04],
            first=starts[i],
            dt=spacings[i],
        ).items():
            raw[name + "_" + key] = value
    (tmp_path / "rebuild_scope.json").write_text(json.dumps(scope), encoding="utf8")

    def dispatch():
        np.savez(path, **raw)
        return camera.registered_camera_arrays(tmp_path / "registration.json", record)

    out = dispatch()
    np.testing.assert_array_equal(out["source_pts"], [256, 512, 768, 1024])
    np.testing.assert_array_equal(out["source_offsets"], [0, 2, 4])
    np.testing.assert_array_equal(out["first_control_time"], starts)
    np.testing.assert_array_equal(out["control_dt"], spacings)
    np.testing.assert_array_equal(out["local_exposure_seconds"], [0.02, 0.04, 0.02, 0.04])
    raw["s02_rig_id"] = "rig0"
    with pytest.raises(ValueError, match="rig"):
        dispatch()
    raw["s02_rig_id"] = "rig1"
    raw["s01_live"] = [True, False, True]
    with pytest.raises(AssertionError):
        dispatch()


def test_subject_shape_ignores_pose_and_validates_stature(tmp_path):
    path = tmp_path / "static.npz"
    np.savez(path, betas=np.arange(10) * 0.125, stature_barefoot_m=1.6, pelvis_m=np.nan)
    ref = dict(path=path.name, sha256=seed._sha256(path))

    def get(metres):
        return seed.subject_shape(tmp_path / "events.json", dict(shape_reference=ref, metres=metres), None)

    np.testing.assert_array_equal(get(1.6), np.arange(10) * 0.125)
    with pytest.raises(ValueError, match="stature"):
        get(1.7)
    ref["sha256"] = "other"
    with pytest.raises(ValueError, match="Changed"):
        get(1.6)


def test_background_rejects_sparse_or_collinear_evidence():
    centre = np.array([960.0, 540.0])
    xy = centre + np.indices((8, 8)).reshape(2, -1).T * 100.0 - 350.0
    uv = (xy - centre) * 0.007 + [4.0, -2.0]
    uv[0] = [90, 40]
    np.testing.assert_allclose(effect.local_displacement(xy, uv, centre)[0], [4, -2], atol=0.01)
    assert effect.local_displacement(xy[:11], uv[:11], centre) is None
    assert effect.local_displacement(np.zeros_like(xy), uv, centre) is None
    assert effect.local_displacement(xy, uv, np.array([1.0e6, 1.0e6])) is None


def test_offsets_cannot_cross_cuts_or_change_sources(tmp_path):
    v = np.zeros((9, 2))
    np.testing.assert_allclose(effect.drift(v, 5), 0)
    v[4, 0] = 3.0
    offset = effect.drift(v, 5)
    np.testing.assert_allclose(offset[[0, -1]], 0, atol=1e-10)
    assert offset[4, 0] < 0 < offset[5, 0]
    with pytest.raises(ValueError):
        effect.drift(v * np.nan, 5)
    record = dict(camera=dict(sha256="frozen"), source=dict(sha256="orig"))
    bundle = dict(
        source_sha256="orig",
        camera_sha256="frozen",
        pts=np.arange(10) * 256,
        time_base=[1, 12800],
        shot_ids=["s01"] * 10,
    )
    path = tmp_path / "offset.npz"

    def read(**update):
        np.savez(path, **{**bundle, "offset": offset, **update})
        return effect.read_offsets(path, bundle, record)

    np.testing.assert_allclose(read(), offset)
    for change in [
        dict(camera_sha256="other"),
        dict(source_sha256="other"),
        dict(pts=bundle["pts"] + 1),
        dict(time_base=[1, 50]),
        dict(shot_ids=["s02"] * 10),
        dict(offset=offset[:9]),
        dict(offset=offset * np.nan),
    ]:
        with pytest.raises(ValueError):
            read(**change)
    np.savez(path, diagnostic_only=True)
    with pytest.raises(ValueError, match="projection test"):
        effect.replay_packet(path, bundle, tmp_path / "base.npz")


def test_foot_tracking_cache_checks_subject_boxes_before_reuse(tmp_path):
    from hashlib import sha256
    from calibration.program_tracking.body_tracking import exposed_lower_mask as lower

    frames = [np.zeros((10, 10, 3), dtype=np.uint8)]
    subject = np.array([[1, 2, 7, 8]], dtype=np.float32)
    pose = np.ones((1, 133, 3), dtype=np.float32)
    np.savez(
        tmp_path / "rtmw133_associated.npz",
        kps=pose,
        n_frames=1,
        cache_version=lower.KP_CACHE_VERSION,
        subject_box_sha256=sha256(subject.tobytes()).hexdigest(),
    )
    np.testing.assert_array_equal(lower.detect_and_associate_legs(frames, tmp_path, tmp_path, subject), pose)
    with pytest.raises(ValueError, match="subject boxes"):
        lower.detect_and_associate_legs(frames, tmp_path, tmp_path, subject * 0)
    with pytest.raises(ValueError, match="subject boxes"):
        lower.detect_and_associate_legs(frames, tmp_path, tmp_path, subject * np.nan)


def test_fixed_height_uses_native_projection_units_and_skips_unperturbed_rows():
    class Fake:
        info = {"length_export_ratio": 60.0}

        def with_jacobian(self, world, rows):
            np.testing.assert_array_equal(rows, [1, 2])
            np.testing.assert_allclose(world, 0.5)
            j = np.broadcast_to(np.array([[1200.0, 0, 0], [0, 2400.0, 0]]), (2, 3, 2, 3)).copy()
            j[1, 2, 0] = 0
            return None, j

    offset = np.array([[0.0, 0], [2, -4], [8, 20]])
    movement = effect.fixed_height_displacement(Fake(), np.full((3, 3, 3), 30.0), offset)
    np.testing.assert_allclose(movement[0], 0.0)
    np.testing.assert_allclose(movement[1], np.tile([-0.1, 0.1], (3, 1)))
    assert np.isnan(movement[2, 2]).all()


def test_contact_counts_require_observed_feet_and_consecutive_samples():
    n = 8
    x = np.zeros((n * 4 - 3, 3))
    old = dict(
        sub=4,
        pelvis=x,
        velocity=x,
        com=x,
        foot=np.zeros((len(x), 2, 3)),
        clock=np.arange(n) / 50.0,
        height=np.zeros((len(x), 2)),
        probability=np.tile([0.0, 1.0, 0.0, 0.0], (n, 1)),
    )
    new = dict(old, height=old["height"].copy(), probability=old["probability"].copy())
    ii = np.array([0, 1, 3, 4, 5, 7])
    new["height"][4 * ii, 0] = 0.030
    new["probability"][ii] = [0, 0, 1, 0]
    visible = np.ones((n, 2), bool)

    def report():
        return effect.compare(old, new, np.ones(n, bool), visible, np.zeros((n, 2)))

    out = report()
    assert out["sustained_near_to_lift"] == out["sustained_switch_frames"] == 3
    assert out["near_to_lift_foot_frames"] == 6
    visible[4] = False
    assert report()["sustained_near_to_lift"] == report()["sustained_switch_frames"] == 0
    assert report()["pelvis_max_mm"] == 0
