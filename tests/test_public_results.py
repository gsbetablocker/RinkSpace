"""Exercise the published, checkout-relative data without external assets."""
import json
from pathlib import Path

import numpy as np
import pytest

from rinkspace.cli import main
from rinkspace.public_results import public_result, validate_inputs


INDEX = Path(__file__).resolve().parents[1] / "events/ankara_2026/public_results.json"
PROGRAMMES = json.loads(INDEX.read_bytes())["programmes"] if INDEX.exists() else {}


@pytest.mark.parametrize("programme", PROGRAMMES)
def test_published_inputs_and_cross_programme_rejection(programme, tmp_path, monkeypatch):
    monkeypatch.setenv("RINKSPACE_DATA_ROOT", str(tmp_path))
    result = public_result(INDEX, programme)
    assert result.record["programme_id"] == programme
    with np.load(result.motion, allow_pickle=False) as packet:
        for other, row in PROGRAMMES.items():
            if other == programme:
                continue
            wrong = json.loads((INDEX.parent / row["events"]).read_bytes())
            with pytest.raises(ValueError, match="source_sha256"):
                validate_inputs(packet, wrong)


def test_frozen_parameters_are_not_a_working_index(tmp_path):
    index = tmp_path / "index.json"
    index.write_text('{"schema":"rinkspace.body-fit-continuation.v1"}')
    with pytest.raises(ValueError, match="continuation"):
        public_result(index, "example")


@pytest.mark.parametrize("key,value,match", [
    ("source_sha256", "other", "source_sha256"),
    ("programme_id", "other", "programme"),
    ("programme", "other", "programme"),
    ("source_time_base", [1, 999], "time_base"),
    ("time_base", [1, 999], "time_base"),
    ("time_base", [1.0, 100.0], "time_base"),
    ("flights", [{"takeoff_pts": [9, 10]}], "outside"),
    ("flights", [{"landing": [0.1, 0.2], "landing_pts": [10, 21]}], "disagrees"),
    ("spin_holds", [{"range": [0.3, 0.2]}], "interval"),
    ("rotations", [{"range": [0.2, 0.36]}], "outside"),
    ("step_sequences", [{"pts_range": [10.0, 20.0]}], "interval"),
])
def test_annotation_identity_and_native_clock(key, value, match):
    packet = dict(pts=[10, 20, 35], time_base=[1, 100], source_sha256="film")
    events = {"source_sha256": "film", "time_base": [1, 100], "programme": "sample"}
    validate_inputs(packet, events, "sample")
    with pytest.raises(ValueError, match=match):
        validate_inputs(packet, {**events, key: value}, "sample")


@pytest.mark.parametrize("ticks", [[10, 10], [20, 19], [10., 20.], [[1], [2]]])
def test_invalid_ticks_rejected_before_conversion(ticks):
    with pytest.raises(ValueError, match="integer source PTS"):
        validate_inputs(dict(pts=ticks, time_base=[1, 100]), {})


def test_explicit_cli_rejects_wrong_source_before_output(tmp_path, capsys):
    motion = tmp_path / "motion.npz"
    np.savez(motion, source_sha256="original", pts=[1, 2], time_base=[1, 100])
    events = tmp_path / "events.json"
    out = tmp_path / "report"
    for annotation in ({"source_sha256": "another-film"}, {}):
        events.write_text(json.dumps(annotation))
        assert main(["programme-analytics", "--events", str(events), "--motion", str(motion),
                     "--output-dir", str(out)]) == 2
        assert "source_sha256" in capsys.readouterr().err
        assert not out.exists()


def test_public_manifest_pins_files_and_version(tmp_path):
    from hashlib import sha256

    def write(name, document):
        (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")

    def digest(name):
        return sha256((tmp_path / name).read_bytes()).hexdigest()

    (tmp_path / "camera.npz").write_bytes(b"camera")
    camera = digest("camera.npz")
    np.savez(tmp_path / "body.npz", pts=[10, 13], time_base=[1, 100],
             source_sha256="film", camera_sha256=camera)
    motion = digest("body.npz")
    source = {"sha256": "film"}
    write("camera.json", dict(source=source, programme_id="demo", camera=dict(sha256=camera)))
    write("events.json", dict(source_sha256="film", programme_id="demo"))
    record = dict(source=source, programme_id="demo", sha256=motion, camera_sha256=camera,
                  designation=dict(parameter_sha256=motion), frames=2, source_pts=[10, 13],
                  source_time_base=[1, 100], parameters="Z:/not-portable/body.npz")
    write("body.json", record)
    row = dict(current="body.json", parameter="body.npz", sha256=motion, events="events.json",
               events_sha256=digest("events.json"), camera_registration="camera.json",
               camera_parameter="camera.npz")
    manifest = dict(schema="rinkspace.public-results.v1", programmes={"demo": row})
    index = tmp_path / "index.json"
    write(index.name, manifest)
    assert public_result(index, "demo").motion == tmp_path / "body.npz"
    for change in (dict(withdrawn=True), dict(sha256="new"), dict(frames=3), dict(source_pts=[10, 14])):
        write("body.json", {**record, **change})
        with pytest.raises(ValueError):
            public_result(index, "demo")
    write("body.json", record)
    write("events.json", dict(source_sha256="film", programme_id="demo", flights=[]))
    with pytest.raises(ValueError, match="SHA-256"):
        public_result(index, "demo")
    row["events"] = "../other.json"
    write(index.name, manifest)
    with pytest.raises(ValueError, match="relative"):
        public_result(index, "demo")
