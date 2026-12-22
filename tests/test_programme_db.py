"""Synthetic, offline programme database. Never reads production evidence."""
import hashlib
import json
from pathlib import Path

import pytest

from rinkspace.experiments import sha
from rinkspace.programme_db import Database
from rinkspace.programme_publication import CATALOGUE, DATA, online


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    return path


def make(root, data, event="example", programme="single_sp"):
    folder = root / "events" / event
    tree = folder / "programmes" / programme
    runs = data / tree.relative_to(root) / "runs"
    packet = put(runs / "v5_route/coupled_motion.npz", b"motion " + event.encode())
    camera = put(tree / "camera.npz", b"camera")
    put(tree / "camera.json", dict(programme_id=programme, version_id="camera_2", shots=[1, 2],
                                    camera=dict(path="camera.npz", sha256=sha(camera))))
    spec = put(tree / "refinement.json", {})
    current = dict(status="provisional_final", programme_id=programme,
                   designation=dict(run_version="v5_route", designated_on="2026-12-10"),
                   camera_registration="camera.json", camera_sha256=sha(camera),
                   parameter=str(packet), sha256=sha(packet), accuracy_accepted=False,
                   local_refinement_spec="refinement.json", local_refinement_spec_sha256=sha(spec))
    put(tree / "current.json", current)
    put(tree / "body_events.json", {"source_sha256": event})
    rel = "programmes/" + programme + "/"
    entry = dict(parameter=rel + "runs/v5_route/coupled_motion.npz", sha256=sha(packet),
                 current=rel + "current.json", source_sha256=event)
    put(folder / "body_fit_continuation.json", {"programmes": {programme: entry}})
    candidate = put(runs / "v6_exposure/coupled_motion.npz", b"candidate " + event.encode())
    put(tree / "README.md", (f"### 仓库登记的轨迹 `{sha(packet)[:12]}`（`v5_route`）\n"
                             f"### 逐曝光主干复核 `{sha(candidate)[:12]}`（`v6_exposure`）\n"
                             "### 2026-11-15 原片复查版 `0123456789ab`\n").encode())
    return tree, packet, candidate


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.delenv("RINKSPACE_DATA_ROOT", raising=False)
    root, data = tmp_path.resolve() / "repo", tmp_path.resolve() / "data"
    tree, packet, candidate = make(root, data)
    return Database(root, data), tree, packet, candidate


def first(db):
    return db.scan()["programmes"][0]


def test_independent_research_does_not_promote_a_candidate(database):
    db, tree, current, candidate = database
    row = first(db)
    assert not row["conflicts"]
    assert row["versions"]["working"]["sha256"] == sha(current)
    assert row["stages"]["quality"] == "待验收"
    assert row["stages"]["shots"] == "2 镜"
    assert row["candidates"][0]["sha256"] == sha(candidate)
    assert "frozen" not in row["versions"] and "published" not in row["versions"]
    put(db.data / "experiments/runs/demo.json", dict(programme="single_sp", state="succeeded",
                                                      review="accepted", sha256=sha(candidate)))
    assert first(db) == row and not db.home.exists()
    assert db.refresh()["programmes"][0] == row
    assert (db.home / "status.json").exists()


@pytest.mark.parametrize("line", ["当前轨迹 `v6`", "### 仓库登记的轨迹 `123456789abc`（`v6_exposure`）",
                                 "当前工作版为 v6_exposure"])
def test_current_claim_is_distinct_from_review_or_old_version(database, line):
    db, tree, _, _ = database
    put(tree / "README.md", line.encode())
    assert any("README:1" in s for s in first(db)["conflicts"])


def test_detect_changed_and_missing_files_and_cross_programme_paths(database):
    db, tree, current, _ = database
    put(tree / "refinement.json", {"change": True})
    put(tree / "camera.npz", b"other")
    current.unlink()
    errors = " ".join(first(db)["conflicts"])
    assert "精修配置摘要不符" in errors and "相机参数摘要不符" in errors and "续算参数缺失" in errors
    path = tree.parent.parent / "body_fit_continuation.json"
    doc = json.loads(path.read_bytes())
    doc["programmes"]["single_sp"]["parameter"] = "../elsewhere"
    put(path, doc)
    assert "跨节目" in str(first(db)["conflicts"])


def test_duplicate_programme_names_do_not_cross_events(database):
    db, tree, packet, _ = database
    make(db.project, db.data, "second")
    doc = db.scan(live=online(site_fixture(packet)))
    a, b = doc["programmes"]
    assert a["versions"]["published"]["sha256"] == sha(packet)
    assert b["stages"]["website"] == "目录无"
    assert not doc["conflicts"] and "published" not in b["versions"]


def test_roles_and_release_are_independent_and_unpin_keeps_history(database):
    db, tree, current, candidate = database
    index = tree.parent.parent / "body_fit_continuation.json"
    before = sha(index)
    db.designate(first(db), "frozen", sha(current)[:12], "指定参数供研究")
    db.designate(first(db), "working", sha(candidate), "复核候选")
    db.designate(first(db), "comparison", sha(current), "只作对比")
    row = first(db)
    roles = row["versions"]
    assert roles["working"]["sha256"] == sha(candidate)
    assert roles["continuation"]["sha256"] == roles["frozen"]["sha256"] == sha(current)
    assert "published" not in roles and not row["conflicts"] and sha(index) == before
    db.designate(row, "working", None, "取消指定")
    assert first(db)["versions"]["working"]["sha256"] == sha(current)
    assert len(list(db.home.rglob("roles/*/*/*.json"))) == 4
    with pytest.raises(ValueError):
        db.designate(row, "published", sha(current), "blocked")
    with pytest.raises(ValueError):
        db.designate(row, "frozen", sha(current)[:5], "ambiguous")
    with pytest.raises(ValueError):
        db.role_dir("../example", "single_sp")


def test_historical_packet_must_exist_and_match_even_when_it_is_no_longer_current(database):
    db, tree, _, _ = database
    packet = put(tree / "old.npz", b"baseline")
    put(tree / "body_provisional_final_1000.json", dict(parameter=packet.name, sha256=sha(packet)))
    row = first(db)
    assert row["history"][0]["available"]
    db.designate(row, "comparison", sha(packet), "baseline")
    assert not first(db)["conflicts"]
    put(packet, b"edited")
    assert any("comparison" in s for s in first(db)["conflicts"])
    with pytest.raises(ValueError):
        db.designate(row, "frozen", row["history"][0]["sha256"], "bad file")


def test_unregistered_and_orphaned_entries_are_not_dropped(database):
    db, tree, _, _ = database
    put(tree.parent / "early_fs/rebuild_scope.json", {"shots": [0], "status": "camera_assignment_pending_user_review"})
    put(tree.parent.parent / "body_trial_b_index.json", {"programmes": {"missing": {"parameter": "outside"}}})
    rows = {r["programme"]: r for r in db.scan()["programmes"]}
    assert "待确认" in rows["early_fs"]["stages"]["shots"]
    assert rows["early_fs"]["stages"]["body"] == "未登记"
    assert rows["missing"]["conflicts"]


def site_fixture(packet, *, bad_report=False, bad_manifest=False):
    full, slug = sha(packet), "example-sp"
    version = full[:12]
    folder = f"programs/{slug}/{version}/"
    payload = json.dumps({"provenance": dict(programme_id="single_sp", source_sha256="example",
                                              camera_sha256=hashlib.sha256(b"camera").hexdigest(),
                                              parameter_sha256=full)}).encode()
    h = hashlib.sha256(payload).hexdigest()
    name = f"report.{h[:12]}.json"
    files = {
        CATALOGUE: json.dumps([dict(id=slug, version=version, manifest="./" + folder + "manifest.json")]).encode(),
        DATA + folder + "manifest.json": json.dumps(dict(programme=slug, version=version,
            parameter_sha256=full if not bad_manifest else "1" * 64,
            camera_sha256=hashlib.sha256(b"camera").hexdigest(), replay={"sha256": "2" * 64},
            report=dict(sha256=h, path=name))).encode(),
        DATA + folder + name: b"bad" if bad_report else payload}
    return files.__getitem__


def test_bad_live_response_does_not_replace_last_valid_observation(database, monkeypatch):
    db, _, packet, _ = database
    for problem in ("bad_report", "bad_manifest"):
        with pytest.raises(ValueError):
            online(site_fixture(packet, **{problem: True}))
    good = online(site_fixture(packet))
    put(db.home / "online.json", good)
    monkeypatch.setattr("rinkspace.programme_db.online", lambda: online(site_fixture(packet, bad_report=True)))
    with pytest.raises(ValueError):
        db.refresh(probe=True)
    assert db.scan()["online_checked_at"] == good["checked_at"]
    assert first(db)["versions"]["published"]["sha256"] == sha(packet)


def test_layered_candidate_and_frozen_camera_do_not_move_the_body_pointer(database):
    db, tree, current, _ = database
    camera = tree / "camera.json"
    put(tree / "lock.json", dict(registration=camera.name, registration_sha256=sha(camera),
                                 sha256=sha(tree / "camera.npz")))
    working = put(tree / "body_v5.json", {"programme": "single_sp", "status": "working"})
    put(tree / "programme.json", dict(version=5, body=working.name, body_sha256=sha(current),
                                      body_registration_sha256=sha(working), camera_lock="lock.json",
                                      camera=camera.name))
    candidate = put(current.parents[2] / "body/trajectory_v7/body_v7.npz", b"alternate")
    put(tree / "body_v7.json", dict(programme="single_sp", prior_registration=working.name,
                                     prior_registration_sha256=sha(working), artifacts=[dict(
                                         path=candidate.relative_to(db.data).as_posix(), sha256=sha(candidate))]))
    row = first(db)
    assert not row["conflicts"]
    assert row["versions"]["working"]["name"] == "v5"
    assert "frozen" not in row["versions"]
    assert any(c["name"] == "body_v7" for c in row["candidates"])
    put(working, {"status": "changed"})
    assert any("工作登记摘要不符" in x for x in first(db)["conflicts"])


def test_role_changes_never_publish_and_cannot_alter_shared_state_from_a_task(database):
    db, _, _, _ = database
    db.primary = db.project.parent / "real"
    with pytest.raises(ValueError):
        db.refresh()
    assert not db.home.exists()


def test_registry_refresh_does_not_delete_items_with_broken_json(database):
    db, tree, _, _ = database
    make(db.project, db.data, "second", "pair_fs")
    put(tree / "current.json", b"{")
    rows = db.refresh()["programmes"]
    assert len(rows) == 2 and rows[0]["conflicts"] and not rows[1]["conflicts"]


def test_changing_public_input_is_reported_even_if_continuation_is_valid(database):
    db, tree, packet, _ = database
    event = tree.parent.parent
    base = "programmes/single_sp/"
    events = tree / "body_events.json"
    put(event / "public_results.json", {"programmes": {"single_sp": dict(
        current=base + "current.json", parameter=base + "public.npz", sha256=sha(packet),
        events=base + events.name, events_sha256=sha(events),
        camera_registration=base + "camera.json", camera_parameter=base + "camera.npz")}})
    put(tree / "public.npz", packet.read_bytes())
    assert not first(db)["conflicts"]
    put(events, {"source_sha256": "example", "edits": True})
    assert any("公开标注摘要不符" in s for s in first(db)["conflicts"])
