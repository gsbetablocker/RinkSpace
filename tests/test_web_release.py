"""Private release recipes use only small offline fixtures here."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rinkspace.experiments import digest, publish
from rinkspace.web_release import (
    CATALOGUE, DATA, Library, Release, asset_names, observation, public_bytes,
)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def sample(tmp_path):
    web = tmp_path.resolve() / "site"
    lib = Library(SimpleNamespace(data=tmp_path.resolve() / "data", website=web))
    slug, version = "example", "a" * 12
    folder = f"programs/{slug}/{version}/"
    directory = web / "dist" / folder
    directory.mkdir(parents=True)
    row = dict(id=slug, version=version, manifest="./" + folder + "manifest.json")
    publish(web / "dist/data/catalog.json", [row])
    manifest = dict(programme=slug, version=version, parameter_sha256="a" * 64,
                    camera_sha256="b" * 64, source_result_sha256="c" * 64, scene_sha256="d" * 64,
                    cover="cover.webp", cover_sha256=checksum(b"image"))
    (directory / "cover.webp").write_bytes(b"image")
    for name, ext in (("replay", "glb"), ("analysis", "bin"), ("rink", "glb"), ("report", "json")):
        data = b"{}" if name == "report" else name.encode()
        path = f"{name}.{checksum(data)[:12]}.{ext}"
        manifest[name] = dict(path=path, sha256=checksum(data), bytes=len(data))
        (directory / path).write_bytes(data)
    publish(directory / "manifest.json", manifest)

    def save():
        release = Release(lib.arc, slug, version)
        release.assets(directory)
        release.data.update(kind="linked", catalogue=row)
        return lib.save(release)

    def remote(url):
        if url == CATALOGUE:
            return json.dumps([row]).encode()
        assert url.startswith(DATA + folder)
        return (directory / url.removeprefix(DATA + folder)).read_bytes()

    return lib, directory, manifest, save, remote


def test_report_revision_survives_same_motion_version(sample):
    lib, path, manifest, save, remote = sample
    first = save()
    assert first == save()
    observed = observation(remote)
    old = manifest["report"]["path"]
    report = b'{"value":2}'
    new = "report." + checksum(report)[:12] + ".json"
    manifest["report"].update(path=new, sha256=checksum(report), bytes=len(report))
    (path / new).write_bytes(report)
    publish(path / "manifest.json", manifest)
    second = save()
    assert first != second
    assert lib.confirm(observed)[0]["matches"] == [first]
    assert lib.confirm(observed)[0]["matches"] == [first]
    assert [s["id"] for s in lib.summaries() if s["online_at"]] == [first]
    with pytest.raises(ValueError, match="Web asset changed"):
        lib.verify(first, current=True)
    for p in path.iterdir():
        p.unlink()
    a = Path(lib.restore(first[:12])["directory"])
    b = Path(lib.restore(second)["directory"])
    assert a != b
    assert next(a.rglob(old)).read_bytes() == b"{}"
    assert next(b.rglob(new)).read_bytes() == report
    assert next(a.rglob("replay.*.glb")).read_bytes() == b"replay"
    assert lib.verify(first)["valid"]


def test_stale_preview_does_not_confirm_entire_release(sample):
    lib, _, _, save, remote = sample
    key = save()
    result = lib.confirm(observation(lambda url: b"old" if url.endswith("cover.webp") else remote(url)))
    assert result[0]["candidates"] == [dict(id=key, different=["cover.webp"])]
    assert result[0]["matches"] == []
    assert result[0]["mismatches"] == ["cover.webp"]
    assert not lib.summaries()[0]["online_at"]


def test_wrong_registration_or_damaged_archive(sample):
    lib, path, manifest, save, _ = sample
    key = save()
    manifest["version"] = "1" * 12
    publish(path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="identity"):
        save()
    lib.arc.object(checksum(b"replay")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt object"):
        lib.restore(key)
    with pytest.raises(ValueError, match="hex"):
        lib.read("../somewhere")


def test_missing_old_report_is_not_replaced(sample):
    lib, path, manifest, _, _ = sample
    manifest.pop("report")
    publish(path / "manifest.json", manifest)
    release = Release(lib.arc, "example", "a" * 12)
    release.assets(path, historical=True)
    release.data.update(kind="historical", catalogue=None)
    key = lib.save(release)
    assert not lib.summaries()[0]["report"]
    assert not list(Path(lib.restore(key)["directory"]).rglob("report*.json"))
    with pytest.raises(ValueError, match="Incomplete"):
        Release(lib.arc, "example", "a" * 12).assets(path)


def test_only_selected_binary_assets_are_packed(sample):
    lib, path, _, _, _ = sample
    binary = next(path.glob("*.bin"))
    assert "reference" in lib.arc.freeze(binary)
    frozen = lib.arc.freeze(binary, release_asset=True)
    binary.write_bytes(b"changed")
    assert lib.arc.unpack(frozen) == b"analysis"
    assert "reference" not in frozen


@pytest.mark.parametrize("name", ["../motion.npz", "/tmp/report.json", "file:///report.json",
                                  "manifest.json", "a\\b.json", "private.py", "other:bad.json"])
def test_manifest_cannot_escape_programme(name):
    with pytest.raises(ValueError, match="Invalid"):
        asset_names({"poster": name})


def test_public_wording_preserves_results_and_clock():
    rules = dict(phase_method={"private": "public"}, replacements=[["Internal", "Public"]])
    raw = dict(phase_method="private", data=["Internal label", 0.123], pts=1024)
    public = public_bytes(raw, rules)
    assert public == b'{"phase_method":"public","data":["Public label",0.123],"pts":1024}' + b"\n"
    assert raw["phase_method"] == "private"
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})


def test_git_history_recovers_previous_report_without_borrowing_unverified_art(sample, monkeypatch):
    from rinkspace import web_release
    lib, path, manifest, save, _ = sample
    save()
    monkeypatch.setattr(lib.db, "writable", lambda: None, raising=False)
    manifest["poster"] = "poster.webp"
    old = b'{"value":1}'
    name = "report." + checksum(old)[:12] + ".json"
    manifest["report"].update(path=name, sha256=checksum(old), bytes=len(old))
    objects = {"01": json.dumps(manifest).encode(), "02": old}

    def git(_, command, *args, binary=False):
        if command == "log":
            return "1" * 40
        if command == "ls-tree":
            return ("100644 blob 01\tprograms-meta/example/manifest.json\n"
                    "100644 blob 02\tprograms-meta/example/" + name)
        assert command == "cat-file" and binary
        return objects[args[-1]]

    monkeypatch.setattr(web_release, "git", git)
    row, = lib.git_history()
    assert not lib.git_history()
    assert row["missing"] == ["poster.webp"]
    assert lib.verify(row["id"])["missing"] == ["poster.webp"]
    restored = Path(lib.restore(row["id"])["directory"])
    assert next(restored.rglob(name)).read_bytes() == old
    assert not list(restored.rglob("poster.webp"))
    assert json.loads((restored / "website_history.json").read_bytes())[0]["commits"] == ["1" * 40]
    assert (path / "manifest.json").is_file()


def test_generator_requires_unique_matching_clean_run(sample, monkeypatch):
    lib, _, _, _, _ = sample
    data = dict(programme="example", snapshots={}, report={"raw": "a" * 64}, generator_experiment=None)
    release = SimpleNamespace(data=data)
    run = dict(state="succeeded", programme="example", outputs={"out": {"sha256": "a" * 64}},
               source="b" * 64, id="one")
    rows = [run, dict(run, id="two")]
    monkeypatch.setattr(lib.arc, "records", lambda **kwargs: rows)
    monkeypatch.setattr(lib, "snapshot", lambda _, key: {"id": key})
    lib.generator(release, None)
    assert data["generator_experiment"] is None
    rows[1]["changed_inputs"] = ["events"]
    lib.generator(release, None)
    assert data["generator_experiment"] == "one"
    assert data["snapshots"]["generator"]["id"] == "b" * 64
    monkeypatch.setattr(lib.arc, "read", lambda _: dict(run, programme="someone-else"))
    with pytest.raises(ValueError, match="does not prove"):
        lib.generator(release, "other")


def test_recompute_uses_shot_scope_from_selected_commit(sample, monkeypatch):
    from zipfile import ZipFile
    from rinkspace import web_release
    lib, path, _, save, _ = sample
    doc = lib.read(save())[1]
    doc.update(event="event", programme="one", report={"raw": checksum(b"{}"), "public": checksum(b"{}\n")})
    for name in ("motion.npz", "observations.npz", "camera.json", "events.json", "analysis_report.json"):
        doc["files"]["research/" + name] = lib.arc.store_bytes(b"{}")
    doc["files"]["web/scripts/public_report_rules.json"] = lib.arc.store_bytes(b'{"replacements":[]}')
    key = lib.save(SimpleNamespace(data=doc))
    monkeypatch.setattr(lib.db, "writable", lambda: None, raising=False)
    monkeypatch.setattr(lib.db, "project", path, raising=False)
    ref = "f" * 40
    scope = "events/event/programmes/one/rebuild_scope.json"

    def git(_, command, *args):
        if command == "rev-parse":
            return ref
        if command == "ls-tree":
            return scope
        assert command == "archive" and scope in args
        with ZipFile(args[1].removeprefix("--output="), "w") as archive:
            archive.writestr(scope, b'{"shots":[]}')

    def compute(command, **kwargs):
        camera = Path(command[command.index("--camera-registration") + 1])
        assert camera.with_name("rebuild_scope.json").read_bytes() == b'{"shots":[]}'
        output = Path(command[-1])
        output.mkdir()
        (output / "analysis_report.json").write_bytes(b"{}\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(web_release, "git", git)
    monkeypatch.setattr(web_release, "subprocess", SimpleNamespace(run=compute))
    monkeypatch.setattr("rinkspace.experiment_runner.environment", lambda *_: {})
    with pytest.raises(ValueError, match="full SHA"):
        lib.recompute(key, "HEAD")
    proof = lib.recompute(key, ref)
    assert proof["equal"] and not proof["raw_bytes"] and proof["public_bytes"]
    assert lib.verify(key)["valid"]
    assert (Path(lib.restore(key, sources=True)["directory"]) / "verified" / (ref + ".zip")).is_file()


def test_missing_historical_motion_backfilled_only_by_full_hash(sample, monkeypatch):
    lib, path, _, save, _ = sample
    doc = lib.read(save())[1]
    packet = lib.db.data / "events" / "example" / "candidate.npz"
    packet.parent.mkdir(parents=True)
    packet.write_bytes(b"other")
    monkeypatch.setattr(lib.db, "writable", lambda: None, raising=False)
    monkeypatch.setattr(lib.db, "project", path, raising=False)
    expected = checksum(b"old packet")
    doc.update(kind="historical", catalogue=None, identity={"parameter_sha256": expected})
    key = lib.save(SimpleNamespace(data=doc))
    with pytest.raises(ValueError, match="No historical"):
        lib.link_motion(packet)
    assert not lib.verify(key)["motion"]
    packet.write_bytes(b"old packet")
    assert lib.link_motion(packet)["matched"] == [key]
    assert lib.verify(key)["motion"]
    assert "research/motion.npz" not in lib.read(key)[1]["files"]
    packet.unlink()
    restored = Path(lib.restore(key)["directory"])
    assert (restored / "research/motion.npz").read_bytes() == b"old packet"
