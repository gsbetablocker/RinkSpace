"""Regression tests for the local multi-worktree coordinator. No Git or network writes."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def ws(monkeypatch):
    tool = Path(__file__).resolve().parents[1] / "scripts/task_workspace.py"
    spec = importlib.util.spec_from_file_location("task_workspace", tool)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("key", ["", "../main", "4a/foo", ".git", "4 a", "4a:1"])
def test_reject_external_or_ambiguous_routes(ws, tmp_path, key):
    with pytest.raises(ValueError):
        ws.locations(tmp_path.resolve(), key)


def test_selected_is_a_literal_allowlist(ws, tmp_path):
    base = tmp_path.resolve()
    (base / "experiment.py").write_text("x = 1\n", encoding="utf8")
    (base / "other.py").write_text("x = 2\n", encoding="utf8")
    changes = {"experiment.py": "??", "other.py": " M"}
    got = ws.selected(base, ["experiment.py"], changes)
    assert got == {"experiment.py": ws.sha(base / "experiment.py")}
    for path, status in [("experiment.py", "M "), ("other.py", " D"),
                         ("unrelated.py", " D"), ("../escape.py", "??"),
                         (".env.r2", "??"), ("credentials.json", "??"),
                         ("token.txt", "??"), ("checkpoint.npz", "??")]:
        if not path.startswith("..") and path not in changes:
            (base / path).touch()
        with pytest.raises(ValueError):
            ws.selected(base, [path], {path: status})
    with pytest.raises(ValueError):
        ws.selected(base, ["other.py"], {})


def test_reserved_or_incomplete_route_cannot_be_reused(ws, tmp_path):
    data = tmp_path.resolve()
    tree, home = ws.locations(data, "12a")
    home.mkdir(parents=True)
    with pytest.raises(ValueError, match="reserved"):
        ws.create(data, "12a", ws.ROOT, "Abcd1234", [])
    with pytest.raises(FileNotFoundError):
        ws.binding(data, "12a")
    assert not tree.exists()


def test_legacy_source_and_outputs_stay_in_their_own_route(ws, tmp_path, monkeypatch):
    monkeypatch.delenv("RINKSPACE_DATA_ROOT", raising=False)
    data = tmp_path.resolve()
    origin = data / "original"
    (origin / "configs").mkdir(parents=True)
    ws.write_json(origin / "configs/storage.json",
                  dict(legacy_paths={"outputs": "runs"}, project_paths={"old": "new"}))
    for key in ["5a", "5b"]:
        tree, home = ws.locations(data, key)
        (tree / "configs").mkdir(parents=True)
        (tree / "test.py").touch()
        (origin / "test.py").touch()
        ws.write_json(tree / "configs/storage.json",
                      dict(ws.task_config(origin, home), legacy_paths={"outputs": "runs"}))
        store = ws.AssetStore(tree)
        assert store.resolve(origin / "test.py") == tree / "test.py"
        assert store.resolve(origin / "old") == tree / "new"
        assert store.resolve(origin / "outputs") == home / "data/runs"


def test_web_assets_are_independent_and_never_overwritten(ws, tmp_path, monkeypatch):
    data = tmp_path.resolve()
    original = data / "site"
    tree, home = ws.locations(data, "8w")
    monkeypatch.setattr(ws, "binding", lambda *_: (tree, home, {"origin": str(original)}))
    folder = Path("dist/programs/example/000000000001")
    (tree / "dist/data").mkdir(parents=True)
    (original / folder).mkdir(parents=True)
    catalog = tree / "dist/data/catalog.json"
    ws.write_json(catalog, [{"id": "example", "version": folder.name}])
    for name in ["manifest.json", "cover.webp", "credentials.json", ".env.r2"]:
        (original / folder / name).write_bytes(b"test")
    assert ws.web_assets(data, "8w")["verified_assets"] == 2
    assert not (tree / folder / "credentials.json").exists()
    assert not (tree / folder / ".env.r2").exists()
    target = tree / folder / "cover.webp"
    target.write_bytes(b"local")
    with pytest.raises(ValueError, match="replace"):
        ws.web_assets(data, "8w")
    assert (original / folder / "cover.webp").read_bytes() == b"test"
    assert target.read_bytes() == b"local"
    catalog.write_text('[{"id":"../site","version":"000000000001"}]', encoding="utf8")
    with pytest.raises(ValueError):
        ws.web_assets(data, "8w")


def test_check_tracks_seed_drift_and_new_files(ws, tmp_path, monkeypatch):
    data = tmp_path.resolve()
    root = data / "original"
    root.mkdir()
    tree, home = ws.locations(data, "3a")
    tree.mkdir(parents=True)
    for d in [root, tree]:
        (d / "a.py").write_bytes(b"seed")
    spec = dict(origin=str(root), base="base", branch="codex/task-3a", card="Abcd1234",
                inputs={"a.py": ws.sha(root / "a.py")})
    monkeypatch.setattr(ws, "binding", lambda *_: (tree, home, spec))
    monkeypatch.setattr(ws, "status", lambda q: {"a.py": " M", "b.py": "??"} if q == tree else {})
    monkeypatch.setattr(ws, "git", lambda q, *args: "base" if args[0] == "rev-parse" else "")
    assert not ws.inspect(data, "3a")["origin_changed"]
    (root / "a.py").write_bytes(b"new original")
    (tree / "a.py").write_bytes(b"new draft")
    got = ws.inspect(data, "3a")
    assert got["origin_changed"] == got["changed_since_import"] == ["a.py"]
    assert got["review_paths"] == ["a.py", "b.py"]


def test_runner_uses_shared_python_and_separate_data(ws, tmp_path, monkeypatch):
    data = tmp_path.resolve()
    tree, home = ws.locations(data, "2a")
    monkeypatch.setattr(ws, "binding", lambda *_: (tree, home, {}))
    monkeypatch.setenv("GIT_INDEX_FILE", "wrong-index")
    monkeypatch.setenv("RINKSPACE_DATA_ROOT", str(data))

    def fake_run(argv, *, cwd, env):
        assert argv[0] == sys.executable
        assert cwd == tree
        assert env["RINKSPACE_INPUT_ROOT"] == str(data)
        assert env["RINKSPACE_DATA_ROOT"] == str(home / "data")
        assert env["RINKSPACE_TASK_OUT"] == str(home / "out")
        assert env["TMP"] == env["TEMP"] == str(home / "tmp")
        assert "GIT_INDEX_FILE" not in env
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr(ws.subprocess, "run", fake_run)
    assert ws.run(data, "2a", ["python", "-V"]) == 7


def test_create_imports_uncommitted_source_without_altering_original(ws, tmp_path, monkeypatch):
    origin = tmp_path.resolve() / "src"
    origin.mkdir()
    data = tmp_path.resolve() / "data"
    tree, home = ws.locations(data, "3a")
    monkeypatch.setattr(ws, "ROOT", origin)
    target = origin / "draft.py"
    target.write_bytes(b"not yet committed")
    def fake_git(repo, *args):
        if args[0] == "worktree":
            assert "--no-checkout" in args
            (tree / "configs").mkdir(parents=True)
            return ""
        if args[0] in {"branch", "ls-tree", "read-tree"}:
            return ""
        if args[-1] == "--show-toplevel":
            return str(origin)
        if args[-1] == "--git-common-dir":
            return str(data / ".git")
        assert args[-1] == "HEAD"
        return "a" * 40

    monkeypatch.setattr(ws, "git", fake_git)
    monkeypatch.setattr(ws, "verify_tree", lambda *_: None)
    monkeypatch.setattr(ws, "status", lambda path: {"draft.py": "??"} if (path / "draft.py").is_file() else {})
    monkeypatch.setattr(ws, "inspect", lambda *_: {})
    ws.create(data, "3a", origin, "abcd1234", ["draft.py"])
    assert (tree / "draft.py").read_bytes() == target.read_bytes()
    assert not (tree / "draft.py").samefile(target)
    assert (home / "ready.json").is_file()


def test_create_accepts_repeated_and_grouped_paths(ws, tmp_path, monkeypatch):
    data = tmp_path.resolve() / "external"
    monkeypatch.setattr(ws, "AssetStore", lambda _: type("Store", (), dict(configured=True, data=data)))
    seen = []
    monkeypatch.setattr(ws, "create", lambda data, key, repo, card, paths, **kw: seen.extend(paths))
    monkeypatch.setattr(sys, "argv", ["task_workspace.py", "create", "9r", "--card", "Example1",
                                    "--include", "a.py", "b.py", "--include", "c.py"])
    assert ws.main() == 0
    assert seen == ["a.py", "b.py", "c.py"]


def test_light_checkout_keeps_tools_indexes_and_selected_data(ws, tmp_path, monkeypatch):
    origin = tmp_path.resolve()
    monkeypatch.setattr(ws, "ROOT", origin)
    registry = "configs/packed_assets.json"
    tracked = {registry, "events/a/index.json", "events/a/v1.npz", "events/a/v2.json",
               "events/ab/v1.npz", "events/tools/script.py", "models/model.pt", "src/main.py"}
    monkeypatch.setattr(ws, "git", lambda *args, **kw: b'{"indexes":["events/a/index.json"]}')
    keep = ws.checkout_plan(origin, "base", tracked, {}, [], False)
    assert keep == {registry, "events/a/index.json", "events/tools/script.py", "src/main.py"}
    picked = ws.checkout_plan(origin, "base", tracked, {"events/a/v2.json": "new"}, [], False)
    assert picked == keep | {"events/a/v2.json"}
    assert ws.checkout_plan(origin, "base", tracked, {}, ["events\\a"], False) == (
        keep | {"events/a/v1.npz", "events/a/v2.json"})
    assert ws.checkout_plan(origin, "base", tracked, {}, [], True) == tracked
    assert ws.checkout_plan(origin / "web", "base", tracked, {}, [], False) == tracked
    for key in ["../a", "events/*", "events/a/missing", "/", ""]:
        with pytest.raises(ValueError):
            ws.requested_files(tracked, [key])


def test_only_requested_paths_reach_git_and_lfs(ws, tmp_path, monkeypatch):
    tree = tmp_path.resolve()
    calls = []
    def capture(repo, *args, input_bytes=None):
        calls.append((args, input_bytes))
        if args[:2] == ("lfs", "ls-files"):
            return "0" * 64 + " - models/huge.pt\n"
        return ""

    monkeypatch.setattr(ws, "git", capture)
    (tree / ".gitattributes").write_bytes(b"models/*.pt filter=lfs\n")
    ws.checkout(tree, "base", {"a file.py", "models/huge.pt"}, {"a file.py"})
    assert calls[0][0] == ("read-tree", "base")
    assert calls[1] == (("update-index", "--skip-worktree", "-z", "--stdin"), b"models/huge.pt\0")
    assert calls[2] == (("checkout-index", "--index", "-z", "--stdin"), b"a file.py\0")
    assert not any(args[:2] == ("lfs", "checkout") for args, _ in calls)


def test_manual_edits_to_omitted_files_are_not_overwritten(ws, tmp_path, monkeypatch):
    tree = tmp_path.resolve()
    (tree / "events").mkdir()
    (tree / "events/a.json").write_bytes(b"draft")
    monkeypatch.setattr(ws, "binding", lambda *a: (tree, None, {"lean": True}))
    calls = []

    def capture(repo, *args, input_bytes=None):
        if args[0] == "ls-files":
            return ("S events/a.json\0S events/b.json\0" if "-t" in args
                    else "events/a.json\0events/b.json\0")
        calls.append((args, input_bytes))
        return ""

    monkeypatch.setattr(ws, "git", capture)
    assert ws.materialize(tree, "9a", ["events/a.json"])["added"] == 0
    assert calls == [(("update-index", "--no-skip-worktree", "-z", "--stdin"), b"events/a.json\0")]
    assert (tree / "events/a.json").read_bytes() == b"draft"


@pytest.mark.parametrize("args", [["python", "-B", "-m", "pytest"], ["pytest"]])
def test_failed_pytest_removes_only_its_own_scratch(ws, tmp_path, monkeypatch, args):
    data = tmp_path.resolve()
    tree, home = ws.locations(data, "9a")
    (home / "tmp").mkdir(parents=True)
    existing = home / "tmp/other"
    existing.write_bytes(b"keep")
    monkeypatch.setattr(ws, "binding", lambda *a: (tree, home, {"card": "abcd1234"}))
    monkeypatch.setattr(ws, "execute", lambda *a, **kw: a[6]())

    def fail(argv, *, cwd, env):
        scratch = Path(env["TMP"])
        assert scratch.parent == home / "tmp"
        assert scratch.as_posix() in env["PYTEST_ADDOPTS"]
        (scratch / "temporary").write_bytes(b"fixture")
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(ws.subprocess, "run", fail)
    assert ws.run(data, "9a", args.copy()) == 1
    assert list((home / "tmp").iterdir()) == [existing]


@pytest.mark.parametrize("outcome", [0, 7, KeyboardInterrupt, OSError])
def test_run_disk_guard_exit_hooks_and_record(ws, tmp_path, monkeypatch, capsys, outcome):
    from types import SimpleNamespace
    import os
    import time
    from rinkspace import experiment_runner as runner
    from rinkspace.data_storage import _active_tasks
    from rinkspace.viewer3d.cache_use import file_lock

    data = tmp_path.resolve()
    tree, home = ws.locations(data, "3a")
    tree.mkdir(parents=True)
    for name in ("data", "out", "tmp"):
        (home / name).mkdir(parents=True)
    monkeypatch.setattr(ws, "binding", lambda *_: (tree, home, {"card": "abcd1234"}))
    monkeypatch.setattr(ws.Archive, "snapshot", lambda *_: "fake-snapshot")
    monkeypatch.setattr(runner, "environment", lambda *args: {})
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda *_: SimpleNamespace(free=79 * runner.GIB))
    entered = []
    cache = home / "data/cache/decoded_frames"
    shared = data / "cache/decoded_frames"
    active = shared / "active"
    expired, held, fresh = (home / "tmp" / name for name in ("old.bin", "open.bin", "fresh.bin"))
    old_time = time.time() - 48 * 3600
    for path in (expired, held, fresh):
        path.write_bytes(b"tmp")
        if path != fresh:
            os.utime(path, (old_time, old_time))
    for folder in (active, shared / "abandoned", cache / "local"):
        folder.mkdir(parents=True)
        (folder / "frames.npy").write_bytes(b"cache")
        (folder / "metadata.json").write_text("{}")

    def job(args, **kwargs):
        assert _active_tasks(data)
        entered.append(args)
        (home / "data/new.bin").write_bytes(b"z" * 65536)
        if isinstance(outcome, type):
            raise outcome()
        return subprocess.CompletedProcess(args, outcome)

    monkeypatch.setattr(ws.subprocess, "run", job)
    with pytest.raises(ValueError, match="High-cache"):
        ws.run(data, "3a", ["python", "render.py"])
    blocked, = ws.Archive(data).records()
    assert blocked["disk"]["blocked"] and blocked["state"] == "failed" and not entered
    assert "Low disk space" in capsys.readouterr().err
    def run():
        return ws.run(data, "3a", ["python", "render.py"], allow_low_space=True, growth_gib=0)
    with file_lock(shared / ".active.lock"), file_lock(held):
        if isinstance(outcome, type):
            with pytest.raises(outcome):
                run()
        else:
            assert run() == outcome
    assert not _active_tasks(data)
    assert not expired.exists() and held.exists() and fresh.exists()
    assert len(entered) == 1 and active.exists()
    assert not (cache / "local").exists() and not (shared / "abandoned").exists()
    item = next(ws.Archive(data).records())
    disk = item["disk"]
    assert disk["net_bytes"] > 0 and disk["volume_net_bytes"] == 0
    assert disk["gc"]["decoded_frames"]["count"] == 2
    assert disk["gc"]["task_tmp"]["count"] == 1
    assert "Excessive task growth" in capsys.readouterr().err and len(disk["warnings"]) == 2
    assert item["state"] == ("interrupted" if outcome is KeyboardInterrupt else "failed" if outcome else "succeeded")


def test_disk_thresholds_and_low_cache_exception(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rinkspace import experiment_runner as runner

    free = SimpleNamespace(free=150 * runner.GIB)
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda *_: free)
    opts = {"RINKSPACE_RUN_GROWTH_GIB": "0.5"}
    assert not runner._disk_start(tmp_path, ["pipeline"], opts)["warnings"]
    free.free = 80 * runner.GIB
    status = runner._disk_start(tmp_path, ["pipeline"], opts, high_cache=True)
    assert not status["blocked"] and status["warnings"] and status["growth_limit_bytes"] == runner.GIB // 2
    free.free -= 1
    assert runner._disk_start(tmp_path, ["broadcast-survey"], opts)["blocked"]
    assert not runner._disk_start(tmp_path, ["python", "light.py"], opts)["blocked"]
    assert not runner._disk_start(tmp_path, ["render"], {"RINKSPACE_DISK_BLOCK_GIB": "1"})["blocked"]
