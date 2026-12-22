"""Exercise real ZIP/ledger/restore code with an in-memory rclone remote."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import zipfile

import pytest

from rinkspace import archive_vault as cloud, data_storage as storage
from rinkspace.cli import main
from rinkspace.experiments import sha
from rinkspace.viewer3d.cache_use import file_lock


def put(path, value=b"fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    return path


def backdate(root, hours=400):
    old = time.time() - hours * 3600
    for path in [*root.rglob("*"), root]:
        os.utime(path, (old, old))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    data, project = root / "data", root / "repo"
    project.mkdir()
    data.mkdir()
    remote, calls = {}, []
    lab = SimpleNamespace(data=data, project=project, remote=remote, calls=calls,
                          vault=cloud.Vault(data, limit=4608), fail=None, on_check=None)

    def fake(args, **options):
        exe, action, src, dst, *flags = args
        assert exe == "rclone" and "--tpslimit" in flags and "--retries" in flags
        calls.append(args)
        if action == lab.fail:
            return subprocess.CompletedProcess(args, 1, "", "offline")
        if action == "copy" and ":RinkSpace_Vault/" in src:
            put(Path(dst) / src.rsplit("/", 1)[-1], remote[src])
        elif action == "copy":
            assert "--checksum" in flags
            volumes = list(Path(src).iterdir())
            assert len(volumes) == 1
            volume = volumes[0]
            remote[dst + "/" + volume.name] = volume.read_bytes()
        else:
            assert action == "check" and "--one-way" in flags
            for p in Path(src).iterdir():
                assert remote[dst + "/" + p.name] == p.read_bytes()
            if lab.on_check:
                lab.on_check()
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(cloud.subprocess, "run", fake)
    monkeypatch.setattr(cloud.shutil, "which", lambda _: "rclone")
    monkeypatch.delenv("RINKSPACE_RCLONE_REMOTE", raising=False)
    monkeypatch.delenv("RINKSPACE_RCLONE", raising=False)
    return lab


def test_split_zip_and_verified_selective_restore(lab):
    folder = lab.data / "audit/foo"
    index = put(folder / "actions.csv")
    info = put(folder / "索引.json", {"a": 1})
    movie = put(folder / "iteration.mp4", b"abc" * 6000)
    other = put(folder / "later.zip", b"xyz" * 2000)
    raw = put(folder / "original.mp4")
    before = movie.stat()
    old = sha(movie)
    params = dict(relative="audit/foo")
    dry, = storage.archive_selection(lab.project, lab.vault, **params)
    assert dry["count"] == 4 and not lab.calls and not lab.vault.home.exists()
    report, = storage.archive_selection(lab.project, lab.vault, apply=True, **params)
    assert report["volumes"] > 3 and not movie.exists() and not other.exists()
    assert index.exists() and info.exists() and raw.exists()
    assert Path(report["receipt"]).is_file()
    record, = lab.vault.receipts()
    assert record["verified"] and record["id"] == report["id"]
    assert [cmd[1] for cmd in lab.calls] == ["copy", "check"] * len(lab.remote)
    for name, data in lab.remote.items():
        assert name.startswith("gdrive_vault:RinkSpace_Vault/02_cold_trials/")
        assert len(data) <= lab.vault.limit
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            manifest = json.loads(z.read(cloud.MANIFEST))
            for row in manifest["files"]:
                assert {"path", "mtime_ns", "size", "sha256"} <= row.keys()
                assert len(z.read(row["member"])) == row["length"]
    lab.calls.clear()
    assert lab.vault.fetch(archive_id=report["id"], dry_run=True)["existing"]
    assert not lab.calls
    result = lab.vault.fetch(relative="audit/foo/iteration.mp4")
    assert result["restored"] == ["audit/foo/iteration.mp4"] and not other.exists()
    assert len(lab.calls) < len(lab.remote)
    assert sha(movie) == old and movie.stat().st_mtime_ns == before.st_mtime_ns
    lab.vault.fetch(archive_id=report["id"])
    assert other.read_bytes() == b"xyz" * 2000
    movie.write_bytes(b"do not replace")
    with pytest.raises(FileExistsError):
        lab.vault.fetch(archive_id=report["id"])
    assert movie.read_bytes() == b"do not replace"


@pytest.mark.parametrize("failure", ["copy", "check", "journal"])
def test_resume_failure_cannot_delete_original(lab, failure, monkeypatch):
    src = put(lab.data / "audit/a/test.npz", b"payload" * 1500)
    lab.fail = failure
    with monkeypatch.context() as m:
        if failure == "journal":
            def fail(*args):
                raise OSError("journal failure")
            m.setattr(cloud, "publish", fail)
        with pytest.raises((OSError, RuntimeError)):
            storage.archive_selection(lab.project, lab.vault, relative="audit/a", apply=True)
    assert src.exists() and not list(lab.vault.receipts())
    assert not list(lab.vault.home.glob("pack-*"))
    uploaded = lab.remote.copy()
    lab.fail = None
    storage.archive_selection(lab.project, lab.vault, relative="audit/a", apply=True)
    assert not src.exists()
    assert all(lab.remote[key] == data for key, data in uploaded.items())


def test_corrupt_download_keeps_tree_clean(lab):
    path = put(lab.data / "audit/topic/movie.mp4")
    report, = storage.archive_selection(lab.project, lab.vault, relative="audit/topic", apply=True)
    name = next(iter(lab.remote))
    lab.remote[name] = b"X" + lab.remote[name][1:]
    with pytest.raises(ValueError, match="SHA-256"):
        lab.vault.fetch(archive_id=report["id"])
    assert not path.exists() and not list(lab.vault.home.glob("fetch-*"))


def test_change_during_upload_same_size_mtime_cannot_delete(lab):
    path = put(lab.data / "audit/a/changed.npz", b"old")
    old = path.stat().st_mtime_ns

    def mutate():
        path.write_bytes(b"new")
        os.utime(path, ns=(old, old))
    lab.on_check = mutate
    report, = storage.archive_selection(lab.project, lab.vault, relative="audit/a", apply=True)
    assert report["retained"] and path.read_bytes() == b"new"


@pytest.mark.parametrize("rel", ["../secret", "D:/external", ".git/refs", "events/../secrets",
                                 "audit/file:stream", "workbench/tasks", "w/other", "runtime_tools"])
def test_forbidden_sources_and_fetch_paths(lab, rel):
    with pytest.raises(ValueError):
        storage.archive_selection(lab.project, lab.vault, relative=rel, apply=True)
    with pytest.raises(ValueError):
        lab.vault.fetch(relative=rel)
    assert not lab.calls


def db(lab, roles, **fields):
    return put(lab.data / "workbench/programmes/status.json", {
        "schema": "rinkspace.programme-db.v1",
        "programmes": [{"event": "e", "programme": "p", "versions": roles, **fields}]})


def test_programme_roles_and_rolling_slots_and_cli(lab, capsys):
    base = "events/e/programmes/p"
    root = lab.data / base
    paths = [put(root / f"body/review/v{i}/movie.mp4", bytes([i])) for i in range(5)]
    for i, path in enumerate(paths):
        os.utime(path, (100 + i, 100 + i))
    registration = put(lab.project / base / "working.json", {"review": {"movie": str(paths[0])}})
    db(lab, {"working": {"origin": "repo/" + registration.relative_to(lab.project).as_posix(), "sha256": "abc"}})
    source = put(root / "original.mp4")
    scratch = put(root / "body/review/v1/segments/0001.mp4")
    review, = storage.run_gc(lab.project, lab.data, apply=True)["reviews"]
    assert len(review["kept"]) == 3
    assert set(review["candidates"]) == {p.relative_to(lab.data).as_posix() for p in paths[1:3]}
    assert all(p.exists() for p in paths)
    args = ["storage", "--data-root", str(lab.data), "--project-root", str(lab.project)]
    assert main(args + ["archive", "--programme", "p", "--event", "e", "--apply"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["batches"][0]["category"] == cloud.REVIEWS
    assert [p.exists() for p in paths] == [True, False, False, True, True]
    assert source.exists() and scratch.exists()
    assert main(args + ["fetch", "--programme", "e/p"]) == 0
    assert all(p.exists() for p in paths)


def test_config_and_env_priority(lab, monkeypatch):
    put(lab.project / "configs/storage.json", {"archive_vault": {"remote": "private:", "volume_gib": 3}})
    resolved = cloud.Vault.configured(lab.project, lab.data)
    assert resolved.remote == "private" and resolved.limit == 3 * cloud.GIB
    monkeypatch.setenv("RINKSPACE_RCLONE_REMOTE", "user_remote")
    assert cloud.Vault.configured(lab.project, lab.data).remote == "user_remote"
    assert cloud.Vault.configured(lab.project, lab.data, remote="override").remote == "override"
    for settings in ({"volume_gib": 0.5}, {"volume_gib": 4.5}, {"remote": "../bad"}, {"tps": 0}):
        with pytest.raises(ValueError):
            cloud.Vault.configured(lab.project, lab.data, **settings)


def test_maintain_quiet_period_locks_and_incremental_disaster(lab):
    data = lab.data
    root = data / "events/e/programmes/p"
    locked = put(root / "runs/trial_1/old.npz", b"locked")
    recent = put(root / "runs/trial_2/old.npz", b"recent")
    cold = put(root / "body/trajectory_v1/fit.npz", b"cold")
    active = put(root / "body/trajectory_v2/fit.npz", b"live")
    sibling = put(active.with_name("required.npz"), b"required")
    original = put(root / "source.mp4")
    missing = put(data / "events/e/programmes/unknown/runs/v1/output.npz")
    current = db(lab, {"working": {"origin": "data/" + active.relative_to(data).as_posix(), "sha256": sha(active)}})
    release = put(data / "workbench/releases/records/r.json", {"state": "pending"})
    ref = put(data / ".git/refs/heads/main", b"1" * 40)
    registration = put(lab.project / "events/e/programmes/p/body_v1.json", {})
    secret = put(data / ".git/config", b"never upload")
    scratch = put(data / "tmp/old/a.bin")
    marker = put(locked.parent / ".work.lock", b"")
    nested = put(data / "tmp/busy/.writing.lock", b"")
    busy_file = put(nested.parent / "working")
    backdate(data)
    backdate(lab.project)
    put(recent.with_name("log.txt"))
    with file_lock(marker), file_lock(nested):
        dry = storage.maintain(lab.project, lab.vault)
        assert not dry["errors"] and not lab.calls and not (data / "maintenance").exists()
        assert scratch.exists() and cold.exists()
        first = storage.maintain(lab.project, lab.vault, apply=True)
        assert not first["errors"] and first["skipped"]
        assert not cold.exists() and not scratch.exists()
        assert all(p.is_file() for p in (active, sibling, locked, recent, missing, original,
                                        current, release, ref, registration, secret, busy_file))
        assert Path(first["receipt"]).is_file()
        dr, = [r for r in lab.vault.receipts() if r["category"] == cloud.DISASTER]
        names = {r["path"] for r in dr["files"]}
        assert names == {"workbench/programmes/status.json", "workbench/releases/records/r.json",
                         "recovery/git/refs/heads/main", "recovery/repo/events/e/programmes/p/body_v1.json"}
        assert not storage.maintain(lab.project, lab.vault, apply=True)["backup"]
        put(release, {"state": "revised"})
        backdate(release.parent)
        second = storage.maintain(lab.project, lab.vault, apply=True)
        assert second["backup"][0]["count"] == 1


def test_role_selected_during_check_and_locked_directory_are_kept(lab):
    root = lab.data / "events/e/programmes/p"
    path = put(root / "runs/trial/iteration.npz")
    db(lab, {})
    lab.on_check = lambda: db(lab, {"frozen": {"origin": "data/" + path.relative_to(lab.data).as_posix()}})
    report, = storage.archive_selection(lab.project, lab.vault, programme="p", apply=True)
    assert report["retained"] and path.exists()
    with file_lock(lab.data / ".body-review-publication.lock"):
        assert storage.maintain(lab.project, lab.vault, apply=True)["skipped"]


def test_failed_maintenance_reports_and_preserves_inputs(lab):
    path = put(lab.data / "events/e/programmes/p/runs/trial/candidate.npz")
    db(lab, {})
    backdate(lab.data)
    lab.fail = "check"
    report = storage.maintain(lab.project, lab.vault, apply=True)
    assert report["errors"] and path.is_file()
    assert json.loads(Path(report["receipt"]).read_bytes())["errors"] == report["errors"]


def test_malformed_index_does_not_permit_cold_cleanup(lab):
    path = put(lab.data / "events/e/programmes/p/auto_01/trial.npz")
    put(lab.data / "workbench/programmes/status.json", b"{")
    backdate(lab.data)
    report = storage.maintain(lab.project, lab.vault, apply=True)
    assert report["errors"] and path.exists()


def test_windows_installer_preview_only():
    if os.name != "nt":
        pytest.skip("Windows Task Scheduler")
    script = Path(__file__).parents[1] / "scripts/storage_maintenance.ps1"
    for command in ("Register", "Query", "Unregister"):
        raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-File", str(script),
                                       "-Action", command, "-DryRun"])
        plan = json.loads(raw)
        assert plan["dry_run"] and plan["action"] == command
        assert "storage maintain --apply" in plan["arguments"] and plan["multiple_instances"] == "IgnoreNew"


def test_running_task_and_stale_transfer_scratch(lab):
    abandoned = put(lab.vault.home / "pack-abc_1234/part-000001.zip")
    unknown = put(lab.vault.home / "fetch-abc_1234/irreplaceable.txt")
    ready = put(lab.data / "workbench/tasks/7a/ready.json", {})
    frame = put(ready.parent / "data/cache/decoded_frames/lost/frames.npy")
    backdate(lab.data)
    (ready.parent / ".running").mkdir()
    with file_lock(ready.parent / ".running/sample.lock"):
        report = storage.maintain(lab.project, lab.vault, apply=True)
        assert report["skipped"] and abandoned.exists() and frame.exists()
    current = put(lab.vault.home / "pack-new_1234/part-000001.zip")
    report = storage.maintain(lab.project, lab.vault, apply=True)
    assert not report["errors"] and not abandoned.exists() and not frame.exists()
    assert current.exists() and unknown.exists()
    latest = lab.data / "maintenance/storage/latest.json"
    put(latest, {"free_after_bytes": report["free_after_bytes"] + 10 * cloud.GIB})
    assert any("Volume grew" in w for w in storage.maintain(lab.project, lab.vault)["warnings"])


def test_part_two_check_failure_and_retry(lab):
    source = put(lab.data / "video_production/test/file.bin", b"x" * 9000)
    lab.on_check = lambda: setattr(lab, "fail", "check")
    with pytest.raises(RuntimeError, match="check failed"):
        storage.archive_selection(lab.project, lab.vault, relative="video_production/test", apply=True)
    assert len(lab.remote) == 2 and source.exists() and not list(lab.vault.receipts())
    lab.fail = lab.on_check = None
    report, = storage.archive_selection(lab.project, lab.vault, relative="video_production/test", apply=True,
                                       upload_only=True)
    assert source.exists() and report["volumes"] == len(lab.remote)


def test_unchanged_size_corrupt_archive_and_untrusted_index(lab):
    src = put(lab.data / "audit/topic/example.mp4", b"sample")
    result, = storage.archive_selection(lab.project, lab.vault, relative="audit/topic", apply=True)
    name, = lab.remote
    damaged = bytearray(lab.remote[name])
    damaged[len(damaged) // 2] ^= 1
    lab.remote[name] = bytes(damaged)
    with pytest.raises(ValueError, match="SHA-256"):
        lab.vault.fetch(archive_id=result["id"])
    receipt = Path(result["receipt"])
    meta = json.loads(receipt.read_bytes())
    meta["files"][0]["path"] = "../outside.mp4"
    put(receipt, meta)
    with pytest.raises(ValueError):
        lab.vault.fetch(archive_id=result["id"])
    assert not src.exists() and not (lab.data.parent / "outside.mp4").exists()


def test_daily_retention_keeps_whole_recent_trials_and_fresh_review_directory(lab):
    root = lab.data / "events/e/programmes/p"
    db(lab, {})
    old = put(root / "review/v1/old.mp4")
    sibling = put(root / "review/v1/detail.mp4")
    recent = put(root / "review/v2/busy.mp4")
    newest = [put(root / f"review/v{i}/main.mp4") for i in (3, 4)]
    trial = put(root / "runs/testing/old.npz")
    trial_update = put(trial.with_name("notes.json"))
    backdate(lab.data, hours=200)
    for i, path in enumerate((old, sibling, recent, *newest)):
        ts = time.time() - (60 - i) * 3600
        os.utime(path, (ts, ts))
    put(recent.with_name("write-in-progress.txt"))
    backdate(trial_update, hours=160)
    report = storage.maintain(lab.project, lab.vault, apply=True)
    assert report["quiet_hours"] == 2 and report["review_hours"] == 48 and report["trial_hours"] == 168
    assert report["max_archive_gib"] == 20 and report["archive_budget"]["limit_bytes"] == 20 * cloud.GIB
    assert not report["errors"]
    assert not old.exists() and not sibling.exists()
    assert all(p.exists() for p in [recent, *newest, trial])


def test_cold_protection_covers_candidate_runs_history_file_and_camera_origin(lab):
    base = "events/e/programmes/p"
    root = lab.data / base
    candidate = put(root / "runs/v6/nested/motion.npz")
    trial = put(root / "runs/v6/other.npz")
    candidate_video = put(root / "runs/v6/review/performance.mp4")
    historical = put(root / "body/trajectory_v1/body_v1.npz")
    unused = put(historical.with_name("obsolete.npz"))
    camera = put(root / "auto_fit/motion_recovery/version/export/camera.npz")
    source = put(root / "auto_fit/other/fit.npz")
    current_movie = put(root / "review/grid_v1/main.mp4")
    normal = put(root / "review/grid_v0/old.mp4")
    for i in (8, 9):
        put(root / f"review/v{i}/new.mp4")
    status = db(lab, {}, candidates=[{"origin": "data/" + candidate.relative_to(lab.data).as_posix()}],
                history=[{"origin": "repo/" + base + "/body_v1.json",
                          "packet": "data/" + historical.relative_to(lab.data).as_posix()}],
                evidence={"相机登记": {"path": "repo/" + base + "/current.json"}})
    put(lab.project / base / "current.json",
        {"origin": {"path": str(camera), "output": "auto_fit"},
         "full_review": {"video": {"path": current_movie.relative_to(lab.data).as_posix()}}})
    backdate(lab.data)
    backdate(lab.project)
    for i in (8, 9):
        backdate(root / f"review/v{i}", 90 - i)
    expected = {p.relative_to(lab.data).as_posix() for p in (unused, normal)}
    daily = storage.maintain(lab.project, lab.vault)
    assert not daily["errors"] and {p for g in daily["cold"] for p in g["paths"]} == expected
    assert set(daily["gc"]["reviews"][0]["candidates"]) == {normal.relative_to(lab.data).as_posix()}
    manual = storage.archive_selection(lab.project, lab.vault, programme="p")
    assert {p for g in manual for p in g["paths"]} == expected
    for p in [candidate, historical, source, current_movie]:
        assert not storage.archive_selection(lab.project, lab.vault, relative=p.relative_to(lab.data).as_posix(),
                                             apply=True)
    assert not lab.calls
    applied = storage.maintain(lab.project, lab.vault, apply=True)
    assert not applied["errors"] and {p for g in applied["cold"] for p in g["removed"]} == expected
    assert all(p.exists() for p in [candidate, trial, candidate_video, historical, camera, source, current_movie, status])
    live = storage.live_references(storage.MeshStore(lab.project, lab.data))
    assert not live.protects(candidate) and not live.protects(historical)


@pytest.mark.parametrize("kind", ["candidate", "history", "camera"])
def test_new_db_protection_during_remote_check_prevents_removal(lab, kind):
    base = "events/e/programmes/p"
    root = lab.data / base
    path = put(root / "auto_12/params.npz")
    db(lab, {})

    def choose():
        if kind == "candidate":
            db(lab, {}, candidates=[{"origin": f"data/{base}/auto_12/nested/new.npz"}])
        elif kind == "history":
            db(lab, {}, history=[{"packet": f"data/{base}/auto_12/params.npz"}])
        else:
            put(lab.project / base / "camera.json", {"origin": {"output": "auto_12"}})
            db(lab, {}, evidence={"相机登记": {"path": f"repo/{base}/camera.json"}})

    lab.on_check = choose
    report, = storage.archive_selection(lab.project, lab.vault, programme="p", apply=True)
    assert report["retained"] and not report["removed"] and path.exists()


@pytest.mark.parametrize("stale", [False, True])
def test_missing_or_stale_camera_registration_blocks_the_programme(lab, stale):
    root = lab.data / "events/e/programmes/p"
    sample = put(root / "auto_01/data.npz")
    if stale:
        put(lab.project / "events/e/programmes/p/camera.json", {"origin": {"output": "replacement"}})
    db(lab, {}, evidence={"相机登记": {"path": "repo/events/e/programmes/p/camera.json", "sha256": "old"}})
    backdate(lab.data)
    report = storage.maintain(lab.project, lab.vault)
    assert not report["cold"] and report["skipped"]
    assert not storage.archive_selection(lab.project, lab.vault, programme="p", apply=True)
    assert sample.exists() and not lab.calls


def test_maintenance_quiet_age_and_explicit_overrides(lab):
    db(lab, {})
    root = lab.data / "events/e/programmes/p"
    trial = put(root / "runs/old/params.npz")
    movie = put(root / "review/v1/movie.mp4")
    notes = put(movie.parent / "notes.json")
    second = put(root / "review/v2/movie.mp4")
    cache = put(lab.data / "cache/decoded_frames/d/frames.npy")
    recent_cache = put(lab.data / "cache/decoded_frames/f/frames.npy")
    backdate(lab.data)
    backdate(trial.parent, hours=167)
    backdate(notes, hours=47)
    backdate(second, hours=47)
    backdate(cache.parent, hours=3)
    backdate(recent_cache.parent, hours=1)
    default = storage.maintain(lab.project, lab.vault, keep=0, apply=True)
    assert not default["cold"] and not cache.exists() and recent_cache.exists()
    assert trial.exists() and movie.exists() and second.exists()
    override = storage.maintain(lab.project, lab.vault, keep=0, review_days=1, trial_days=6)
    assert {p for b in override["cold"] for p in b["paths"]} == {
        p.relative_to(lab.data).as_posix() for p in [trial, movie, second]}
    backdate(notes, hours=1)
    assert movie.relative_to(lab.data).as_posix() not in {
        p for b in storage.maintain(lab.project, lab.vault, keep=0, review_days=0)["cold"] for p in b["paths"]}


@pytest.mark.parametrize("suffix", ["Links/rclone.exe",
                                    "Packages/Rclone.Rclone/bin/version/rclone.exe",
                                    "Packages/Rclone.Rclone_Microsoft.Winget.Source_abc/rclone-v1.76-windows-amd64/rclone.exe"])
def test_rclone_discovery_when_windows_path_is_stale(lab, monkeypatch, suffix):
    monkeypatch.setattr(cloud.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(lab.data))
    monkeypatch.setattr(cloud.shutil, "which", lambda cmd: None)
    assert cloud.rclone_executable({}) == "rclone"
    exe = put(lab.data / "Microsoft/WinGet" / suffix)
    assert cloud.Vault.configured(lab.project, lab.data).executable == str(exe)
    link = put(lab.data / "Microsoft/WinGet/Links/rclone.exe")
    assert cloud.rclone_executable({}) == str(link)
    monkeypatch.setattr(cloud.shutil, "which", lambda cmd: "on-path")
    assert cloud.rclone_executable({}) == "on-path"
    put(lab.project / "configs/storage.json", {"archive_vault": {"executable": "configured"}})
    assert cloud.Vault.configured(lab.project, lab.data).executable == "configured"
    monkeypatch.setenv("RINKSPACE_RCLONE", "environment")
    assert cloud.Vault.configured(lab.project, lab.data).executable == "environment"


def test_inspection_budget_is_global_with_partial_groups_and_next_pass(lab):
    base = lab.data / "events/e/programmes/p"
    db(lab, {})
    files = [put(base / f"runs/t{i}/trial.npz", bytes([i]) * 5300) for i in range(3)]
    movie = put(base / "review/v1/old.mp4", b"v" * 800)
    release = put(lab.data / "workbench/releases/one.json", b"x" * 500)
    backdate(lab.data)
    # The first trial spans multiple ZIPs. The review uses a separate batch.
    budget = 12000
    opts = dict(keep=0, max_archive_gib=budget / cloud.GIB)
    dry = storage.maintain(lab.project, lab.vault, **opts)
    planned = {name for batch in dry["cold"] for name in batch["paths"]}
    assert not lab.calls and not dry["errors"] and len(planned) == 2
    assert dry["archive_budget"]["deferred_count"] >= 2
    assert dry["archive_budget"]["zip_bytes"] == 0
    applied = storage.maintain(lab.project, lab.vault, apply=True, **opts)
    assert not applied["errors"] and release.exists()
    assert {name for batch in applied["cold"] for name in batch["removed"]} == planned
    assert not movie.exists() and sum(p.exists() for p in files) == 2
    summary = applied["archive_budget"]
    assert sum(map(len, lab.remote.values())) == summary["zip_bytes"] <= summary["reserved_bytes"] <= budget
    assert summary["reserved_bytes"] == dry["archive_budget"]["reserved_bytes"]
    next_day = storage.maintain(lab.project, lab.vault, apply=True, **opts)
    assert not next_day["errors"] and sum(p.exists() for p in files) == 1
    assert next_day["archive_budget"]["zip_bytes"] <= budget
    unlimited = storage.maintain(lab.project, lab.vault, apply=True, keep=0, max_archive_gib=0)
    assert not unlimited["errors"] and not any(p.exists() for p in files)
    assert unlimited["archive_budget"]["limit_bytes"] is None
    assert not unlimited["archive_budget"]["deferred_count"]


def test_oversized_file_and_unaffordable_backup_defer_without_partial_transfer(lab):
    db(lab, {})
    root = lab.data / "events/e/programmes/p/runs/v1"
    large = put(root / "a.npz", b"a" * 12000)
    small = put(root / "b.npz", b"b" * 200)
    backdate(lab.data)
    result = storage.maintain(lab.project, lab.vault, apply=True, max_archive_gib=2300 / cloud.GIB)
    assert not result["errors"] and result["warnings"]
    assert large.is_file() and not small.exists() and not result["backup"]
    assert result["archive_budget"]["deferred_count"] == 2
    assert result["archive_budget"]["oversized_count"] == 1
    assert sum(map(len, lab.remote.values())) <= 2300
    assert [c[1] for c in lab.calls] == ["copy", "check"]


def test_maintenance_cli_budget_and_validation(lab, capsys):
    db(lab, {})
    source = put(lab.data / "events/e/programmes/p/runs/first/x.npz")
    backdate(lab.data)
    args = ["storage", "--project-root", str(lab.project), "--data-root", str(lab.data), "maintain"]
    assert main(args + ["--max-archive-gib", "1e-7"]) == 0
    limited = json.loads(capsys.readouterr().out)
    assert limited["archive_budget"]["deferred_count"] == 2
    assert not limited["cold"] and not limited["backup"]
    assert main(args + ["--max-archive-gib", "0"]) == 0
    uncapped = json.loads(capsys.readouterr().out)
    assert uncapped["cold"] and uncapped["backup"] and not lab.calls and source.exists()
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            storage.maintain(lab.project, lab.vault, apply=True, max_archive_gib=value)
    assert not lab.calls and not lab.vault.home.exists()
