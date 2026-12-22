"""The research archive must work offline, without altering Git or executing recovery recipes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from rinkspace import experiments as store
from rinkspace.experiment_runner import Plan, execute, local_cli, redact


@pytest.fixture
def lab(tmp_path, monkeypatch):
    tree = tmp_path.resolve() / "tree"
    tree.mkdir()
    (tree / "solver.py").write_bytes(b"v1")
    (tree / "new.py").write_bytes(b"unsaved")
    (tree / ".env").write_bytes(b"no")
    (tree / "credentials.json").write_bytes(b"no")
    (tree / "frames.npy").write_bytes(b"no")
    names = ["solver.py", "removed.py", ".env", "credentials.json", "frames.npy"]
    calls = {("ls-files", "-z", "--cached"): "\0".join(names),
             ("rev-parse", "HEAD"): "a" * 40, ("branch", "--show-current"): "test"}
    monkeypatch.setattr(store, "git", lambda root, *args: calls[args])
    monkeypatch.setattr(store, "status", lambda _: {"removed.py": " D", "new.py": "??", "solver.py": " M"})
    return tree, store.Archive(tmp_path / "data")


def test_checkpoint_captures_deleted_dirty_untracked_and_deduplicates(lab):
    tree, arc = lab
    first = arc.checkpoint(tree, "8a")
    assert arc.checkpoint(tree, "8a") == first
    snapshot = arc.source(arc.read(first)["source"])
    assert set(snapshot["files"]) == {"solver.py", "new.py"}
    assert snapshot["changes"]["removed.py"] == " D"
    (tree / "solver.py").write_bytes(b"v2")
    second = arc.checkpoint(tree, "8a")
    assert arc.compare(first, second)["source"] == ["solver.py"]
    a, b = [Path(arc.restore(first)["cwd"]) for _ in range(2)]
    assert a != b and not (a / "removed.py").exists()
    assert (a / "solver.py").read_bytes() == b"v1"
    assert (tree / "solver.py").read_bytes() == b"v2"
    assert len(list((arc.root / "objects").glob("*/*"))) == 3


def test_corruption_and_unsafe_paths_stop_recovery(lab):
    tree, arc = lab
    record = arc.checkpoint(tree, "8a")
    with pytest.raises(ValueError):
        arc.restore("../other")
    for path in ("../file", r"C:\outside", "sub/../../bad", "x:stream", ".git/config"):
        with pytest.raises(ValueError):
            store.safe_path(tree, path)
    arc.object(store.sha(tree / "new.py")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Corrupt"):
        arc.restore(record)
    assert not (arc.root / "restored").exists()


def test_success_drift_recovery_and_manual_review(lab):
    tree, arc = lab
    data = tree.parent / "annotations.json"
    data.write_bytes(b"old events")
    out = tree.parent / "reports"
    out.mkdir()
    (out / "stale.json").write_bytes(b"unrelated")
    def job():
        data.write_bytes(b"new events")
        (tree / "solver.py").write_bytes(b"changed")
        (out / "report.json").write_bytes(b"first")
        return 0

    argv = ["python", "solver.py", "--read", str(data), "--output-dir=" + str(out)]
    assert execute(arc, tree, "7a", "card", argv, {"SECRET": "do-not-record"}, job,
                   inputs=[data], purpose="trial") == 0
    record, = arc.records(state="succeeded")
    key = record["id"]
    assert record["changed_inputs"] == [str(data)] and record["review"] == "pending"
    assert "do-not-record" not in json.dumps(record)
    assert arc.read(record["checkpoint"])["source"] == record["source_after"]
    assert arc.verify(key)["valid"] and not arc.verify(key, live=True)["valid"]
    (out / "report.json").write_bytes(b"second")
    restore = arc.restore(key)
    assert Path(restore["argv"][3]).read_bytes() == b"old events"
    assert Path(restore["argv"][4].split("=", 1)[1]) != out
    assert [p.read_bytes() for p in Path(restore["results"]).rglob("*.json")] == [b"first"]
    assert (Path(restore["cwd"]) / "solver.py").read_bytes() == b"v1"
    assert arc.review(key, "uncertain", "check frame")["review"] == "uncertain"
    assert len(arc.review(key, "accepted", "explicit decision")["reviews"]) == 2
    assert not list(arc.records(review="pending"))


def test_immutable_inputs_parallel_ids_and_no_stale_outputs(lab):
    tree, arc = lab
    out = tree.parent / "out"
    out.mkdir()
    (out / "report.html").write_bytes(b"before")
    argv = ["python", "-m", "rinkspace", "programme-analytics",
            "--public-index", "missing.json", "--programme-id", "sample", "--output-dir", str(out)]
    def failed(i):
        return execute(arc, tree, f"4{i}", "one", argv, {}, lambda: 2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(failed, range(3))) == [2, 2, 2]
    items = list(arc.records(state="failed"))
    assert len({r["id"] for r in items}) == 3
    assert len({r["source"] for r in items}) == 1
    assert all(not r["outputs"] and r["missing"] == [str(tree / "missing.json")] for r in items)
    with pytest.raises(ValueError):
        arc.review(items[0]["id"], "accepted", "ignore failure")


@pytest.mark.parametrize("error,state", [(KeyboardInterrupt, "interrupted"), (OSError, "failed")])
def test_interrupted_or_exception_leaves_a_record(lab, error, state):
    tree, arc = lab
    def crash():
        assert next(arc.records())["state"] == "running"
        raise error("private-message")
    with pytest.raises(error):
        execute(arc, tree, "8a", "card", ["python", "solver.py"], {}, crash)
    record, = arc.records()
    assert record["state"] == state and "private-message" not in str(record)


def test_ptz_registration_preexisting_stage_and_external_media(lab):
    tree, arc = lab
    for name in ("camera.npz", "original.mp4", "events.json", "prev/start.npz",
                 "obs/source/shot_pixels.npz", "obs/stature_seed_inputs.npz", "obs/source/skin.npy"):
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"data")
    (tree / "reg.json").write_text(json.dumps(dict(programme_id="demo",
        camera=dict(path="camera.npz"), source=dict(registered_path="original.mp4"))))
    args = ["python", "-m", "calibration.program_tracking.body_tracking.exposure_ptz_pipeline",
            "--camera-reg", "reg.json", "--events", "events.json", "--stage", "world",
            "--inputs-dir", "obs", "--out-dir", "prev", "--no-crop-broadcast-clock"]
    def solve():
        (tree / "prev/start.npz").write_bytes(b"new")
        (tree / "prev/qa_gate.json").write_bytes(b'{"passed":false}')
        return 0
    execute(arc, tree, "9a", "same", args, {}, solve)
    record, = arc.records()
    assert record["programme"] == "demo" and not record["qa_passed"]
    assert not record["parameters"]["crop-broadcast-clock"]
    assert record["parameters"]["clearance-workers"] == "4"
    assert {Path(p).name for p in record["inputs"]} == {
        "reg.json", "events.json", "camera.npz", "original.mp4", "shot_pixels.npz",
        "stature_seed_inputs.npz", "start.npz"}
    replay = arc.restore(record["id"])
    assert (Path(replay["argv"][-2]) / "start.npz").read_bytes() == b"data"
    assert replay["references"] == {"tree/original.mp4": str(tree / "original.mp4")}
    (tree / "original.mp4").write_bytes(b"different")
    with pytest.raises(ValueError, match="references"):
        arc.restore(record["id"])
    rescued = arc.restore(record["id"], source_only=True)
    assert (Path(rescued["cwd"]) / "solver.py").read_bytes() == b"v1"
    assert "argv" not in rescued


def test_public_index_and_previous_success_across_routes(lab):
    tree, arc = lab
    row = {k: k + ".json" for k in ("current", "parameter", "events", "camera_registration", "camera_parameter")}
    (tree / "index.json").write_text(json.dumps({"programmes": {"abc": row}}))
    for name in row.values():
        (tree / name).write_bytes(b"{}")
    argv = ["python", "-m", "rinkspace", "programme-analytics", "--public-index=index.json",
            "--programme-id=abc", "--output-dir", "report"]
    for route, code in [("8a", 0), ("8b", 2), ("8b", 0)]:
        execute(arc, tree, route, "card", argv, {}, lambda: code)
    second, first = arc.records(state="succeeded")
    assert second["baseline"] == first["id"] and len(first["inputs"]) == 6
    assert arc.compare(first["id"], second["id"])["inputs"] == []


def test_test_command_is_not_a_formal_report(lab):
    tree, _ = lab
    argv = ["python", "-m", "pytest", "tests/test_programme_analytics.py"]
    assert Plan(tree, argv, {}).workflow == "command"


def test_sensitive_arguments_and_nested_calls(lab, monkeypatch):
    tree, _ = lab
    args = ["python", "-c", "sensitive", "--api-key=sensitive",
            "--password", "sensitive", "https://example.invalid/?sensitive"]
    assert "sensitive" not in str(redact(args))
    with pytest.raises(ValueError):
        Plan(tree, [], {}, inputs=[".env"])
    monkeypatch.setenv("RINKSPACE_EXPERIMENT_ID", "already-wrapped")
    assert local_cli("rinkspace", [], lambda: 10) == 10
    monkeypatch.delenv("RINKSPACE_EXPERIMENT_ID")
    monkeypatch.setenv("RINKSPACE_EXPERIMENTS", "off")
    assert local_cli("rinkspace", [], lambda: 11) == 11


def test_coupled_batch_tracks_side_inputs_and_keeps_shared_runtime(lab):
    tree, arc = lab
    shared = tree.parent / "shared"
    env = {"RINKSPACE_INPUT_ROOT": str(shared), "RINKSPACE_DATA_ROOT": str(arc.root.parent)}
    (tree / "registration.json").write_text(json.dumps({"programme_id": "demo", "geometry_binding": {
        "structure": {"path": "rink.json"}}}))
    batch = dict(id="opening", observation_files=["obs.json"], enable_associated_face_shots=["A"])
    (tree / "spec.json").write_text(json.dumps(dict(batches=[batch, dict(id="other", observation_files=["unused.json"])])))
    (tree / "obs.json").write_text(json.dumps({"inherits": {"file": "earlier.json"}}))
    for name in ("rink.json", "rebuild_scope.json", "base.npz", "bundle.npz", "earlier.json",
                 "source/A_pixels.npz", "masks/shots/A/rtmw133_associated.npz", "masks/shots/B/rtmw133_associated.npz"):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_bytes(b"{}")
    args = ["python", "-m", "package.coupled_local_refiner", "--registration", "registration.json",
            "--bundle", "bundle.npz", "--base-motion", "base.npz", "--spec", "spec.json",
            "--batch", "opening", "--masks-dir", "masks", "--output-dir", "result"]
    assert execute(arc, tree, "2f", "card", args, env, lambda: 0) == 0
    run, = arc.records(workflow="coupled_local_refiner", programme="demo")
    assert not run["missing"]
    assert {Path(n).relative_to(tree).as_posix() for n in run["inputs"]} == {
        "base.npz", "bundle.npz", "spec.json", "registration.json", "rebuild_scope.json", "rink.json",
        "obs.json", "earlier.json", "source/A_pixels.npz", "masks/shots/A/rtmw133_associated.npz"}
    recipe = arc.restore(run["id"])
    assert recipe["env"]["RINKSPACE_INPUT_ROOT"] == str(shared)
    assert recipe["env"]["RINKSPACE_DATA_ROOT"] != env["RINKSPACE_DATA_ROOT"]
    assert (Path(recipe["argv"][-3]) / "shots/A/rtmw133_associated.npz").read_bytes() == b"{}"


def test_replay_retains_tracked_packed_indexes_even_under_events(lab, monkeypatch):
    tree, arc = lab
    index = "events/e/source_datasets/index.json"
    registry = "configs/packed_assets.json"
    for name, data in [(registry, {"indexes": [index]}), (index, {"assets": []})]:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(json.dumps(data), encoding="utf8")
    original = store.git
    monkeypatch.setattr(store, "git", lambda root, *args: original(root, *args) +
                        ("\0" + registry + "\0" + index if args[0] == "ls-files" else ""))
    snap = arc.checkpoint(tree, "8a")
    (tree / index).unlink()
    restored = Path(arc.restore(snap)["cwd"])
    assert json.loads((restored / index).read_bytes()) == {"assets": []}
