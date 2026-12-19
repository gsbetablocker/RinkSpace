import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rinkspace.io import sha256
from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion
from calibration.program_tracking.body_tracking.registered_motion import RegisteredMotion


@pytest.fixture
def registration(tmp_path, monkeypatch):
    monkeypatch.setattr("calibration.program_tracking.body_tracking.registered_motion.PROJECT", tmp_path)
    monkeypatch.setenv("RINKSPACE_DATA_ROOT", str(tmp_path))
    ticks = np.array([120, 144, 171, 195])
    q = np.zeros((len(ticks), 55, 4))
    q[..., 3] = 1.
    q[:, 7] = Rotation.from_euler("x", np.array([.1, .2, .35, .5])[:, None]).as_quat()
    packet = dict(pts=ticks, time_base=[1, 120], source_sha256="film", camera_sha256="camera",
                  pelvis_world_m=np.array([[i, 0., i % 2] for i in range(len(ticks))]),
                  local_quaternion=q, parents=np.r_[-1, np.zeros(54, dtype=int)],
                  rest=np.arange(165).reshape(55, 3) / 100., mass_ids=[0, 7, 8],
                  mass_fraction=[.8, .1, .1], mass_offsets=np.zeros((3, 3)),
                  mount_local_m=np.arange(36).reshape(2, 6, 3) / 100.,
                  skate_edge_local_m=np.arange(60).reshape(2, 2, 5, 3) / 100.)
    parameter = tmp_path / "current.npz"
    np.savez(parameter, **packet)
    record = dict(programme_id="programme", parameters=parameter.name, sha256=sha256(parameter),
                  source=dict(sha256="film"), camera_sha256="camera", source_time_base=[1, 120],
                  source_pts=ticks[[0, -1]].tolist(), frames=len(ticks))
    path = tmp_path / "programme.json"
    path.write_text(json.dumps(record), encoding="utf8")
    index = tmp_path / "event.json"
    index.write_text(json.dumps(dict(programmes={"programme": dict(current=path.name, sha256=record["sha256"])})),
                     encoding="utf8")
    return index, path, parameter, packet


def test_public_index_uses_its_own_files_with_an_empty_data_root(registration, tmp_path, monkeypatch):
    from rinkspace.public_results import SCHEMA

    index, path, parameter, packet = registration
    monkeypatch.setenv("RINKSPACE_DATA_ROOT", str(tmp_path / "empty"))
    camera = tmp_path / "camera.npz"
    np.savez(camera, source_pts=packet["pts"])
    np.savez(parameter, **dict(packet, camera_sha256=sha256(camera)))
    record = json.loads(path.read_bytes())
    record.update(parameters="Z:/author/missing.npz", runtime_parameters="Z:/author/run.npz",
                  camera_sha256=sha256(camera), sha256=sha256(parameter),
                  designation=dict(parameter_sha256=sha256(parameter)))
    path.write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "camera.json").write_text(json.dumps(dict(programme_id="programme",
        source=record["source"], camera=dict(sha256=sha256(camera)))), encoding="utf-8")
    events = tmp_path / "events.json"
    events.write_text(json.dumps(dict(source_sha256="film")), encoding="utf-8")
    row = dict(current=path.name, parameter=parameter.name, sha256=sha256(parameter),
               camera_registration="camera.json", camera_parameter=camera.name,
               events=events.name, events_sha256=sha256(events))
    index.write_text(json.dumps(dict(schema=SCHEMA, programmes={"programme": row})), encoding="utf-8")

    result = RegisteredMotion.from_index(index, "programme")
    assert result.parameter == parameter
    ticks = np.array([120, 132, 195])
    np.testing.assert_array_equal(result.at_pts(ticks)["joints"], ProgrammeMotion(parameter)(ticks / 120.)["joints"])
    assert json.loads(path.read_bytes()) == record


def test_common_entry_preserves_native_interpolation_and_mounted_edges(registration):
    index, _, native, _ = registration
    motion = RegisteredMotion.from_index(index, "programme")
    ticks = np.arange(120, 196)
    expected = ProgrammeMotion(native)(ticks / 120.)
    state = motion.at_pts(ticks)
    for key, value in expected.items():
        np.testing.assert_array_equal(state[key], value)
    joints, rotations, edges = motion.pose_and_blade_edges(ticks / 120.)
    np.testing.assert_array_equal(joints, state["joints"][:, :22])
    np.testing.assert_array_equal(rotations, state["rotations"][:, :22])
    np.testing.assert_allclose(edges.mean(2), state["blade_centerline"], rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="within"):
        motion.at_pts([119])
    with pytest.raises(ValueError, match="integer"):
        motion.at_pts([140.5])


@pytest.mark.parametrize(("field", "replacement", "message"), [
    ("pts", [120, 145, 171, 195], "timestamps"),
    ("camera_sha256", "another-camera", "camera"),
    ("source_sha256", "another-film", "source"),
])
def test_candidate_must_share_the_registered_observations(registration, field, replacement, message):
    _, path, _, packet = registration
    candidate = path.with_name("candidate.npz")
    np.savez(candidate, **dict(packet, **{field: replacement}))
    with pytest.raises(ValueError, match=message):
        RegisteredMotion.from_registration(path, candidate=candidate)


def test_changed_index_and_changed_canonical_parameters_are_rejected(registration):
    index, path, parameter, packet = registration
    contents = json.loads(index.read_text(encoding="utf8"))
    contents["programmes"]["programme"]["sha256"] = "different"
    index.write_text(json.dumps(contents), encoding="utf8")
    with pytest.raises(ValueError, match="disagree"):
        RegisteredMotion.from_index(index, "programme")
    np.savez(parameter, **dict(packet, camera_sha256="another-camera"))
    with pytest.raises(ValueError, match="Changed registered"):
        RegisteredMotion.from_registration(path)


def test_playback_index_queries_activated_parameter_and_rechecks_its_identity(registration):
    index, record, reference, packet = registration
    root = index.parent
    working = root / "events" / root.name
    working.mkdir(parents=True)
    candidate = working / "working.npz"
    revised = dict(packet, pelvis_world_m=packet["pelvis_world_m"] + [1., 0., 0.])
    np.savez(candidate, **revised)
    reference_hash, candidate_hash = sha256(reference), sha256(candidate)
    receipt = dict(status="candidate_for_source_review", registered_reference_sha256=reference_hash,
                   parameter_sha256=candidate_hash)
    (working / "fit.json").write_text(json.dumps(receipt), encoding="utf8")
    row = dict(current=record.name, registered_sha256=reference_hash, sha256=candidate_hash,
               parameter=candidate.name, source_sha256="film", fit_report="fit.json")
    index.write_text(json.dumps(dict(schema="rinkspace.body-fit-continuation.v1",
                                     programmes={"programme": row})), encoding="utf8")
    motion = RegisteredMotion.from_index(index, "programme")
    assert motion.parameter == candidate and motion.parameter_sha256 == candidate_hash
    state = motion.at_pts(packet["pts"])
    np.testing.assert_allclose(state["joints"], ProgrammeMotion(candidate)(packet["pts"]/120.)["joints"])
    np.savez(candidate, **packet)
    with pytest.raises(ValueError, match="Working trajectory"):
        RegisteredMotion.from_index(index, "programme")
