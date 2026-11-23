import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from events.ankara_2026.programmes.okada_mei_sp.tools.identity_refit import review_storage as store
from rinkspace.review import body_storage
from rinkspace.viewer3d.cache_use import cache_use


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


@pytest.fixture
def locations(tmp_path, monkeypatch):
    relative = Path("events/e/programmes/p")
    programme = tmp_path / relative
    work = programme / "joint_motion_1121"
    work.mkdir(parents=True)
    (programme / "broadcast.mp4").write_bytes(b"original")
    public = tmp_path / "project" / relative / "fit_v11"
    public.mkdir(parents=True)
    monkeypatch.setattr(store, "PUBLIC", public)
    monkeypatch.setitem(sys.modules, "joint_evidence", SimpleNamespace(PROGRAM=programme, DATA=tmp_path, WORK=work))
    return programme, work, public


def candidate(work, name, shot="session"):
    folder = work / name
    folder.mkdir()
    for file in ("candidate.npz", "result.npz", "pixel_errors.npz", "source.json", store.NATIVE):
        (folder / file).write_bytes((name + file).encode())
    source = work.parent / "broadcast.mp4"
    variant = dict(id=name, result=str(folder / "result.npz"))
    save(folder / "viewer3d.json", dict(shot=shot, variants=[variant], source_run=str(work),
                                      source_video=str(source)))
    record = dict(path=str(folder / store.NATIVE), model_sha256=store.digest(folder / "candidate.npz"),
                  video_sha256=store.digest(folder / store.NATIVE), source_pts=[0, 768], frames=4)
    save(folder / "video.json", record)
    return folder, record


def mesh(data, folder, shot="session", identity_tag="render"):
    identity = dict(result=store.digest(folder / "result.npz"), build=identity_tag,
                    common=dict(files={str(folder / "source.json"): store.digest(folder / "source.json")}))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    entry = data / "cache/results3d" / shot / (folder.name + "_" + key)
    entry.mkdir(parents=True)
    for name in ("vertices.npy", "faces.npy", "state.npz"):
        (entry / name).write_bytes(b"saved mesh")
    save(entry / "metadata.json", dict(identity=identity, variant=dict(id=folder.name),
                                       source_result=str(folder / "result.npz"), no_new_pose_or_root_fit=True))
    return entry


def test_rotates_across_runs_preserving_live_comparisons_and_open_meshes(tmp_path, locations):
    programme, work, public = locations
    old, old_info = candidate(work, "old")
    active, _ = candidate(work, "default")
    baseline, _ = candidate(work, "previous")
    comparison, _ = candidate(work, "comparison")
    review, _ = candidate(work, "independent")
    new, new_info = candidate(work, "new")
    scene = store.read(active / "viewer3d.json")
    scene["variants"].extend(store.read(comparison / "viewer3d.json")["variants"])
    save(active / "viewer3d.json", scene)
    save(baseline / "registration.json", dict(runtime=str(baseline), sha256="baseline"))
    save(public / store.REGISTRATIONS[0], dict(runtime=str(active), previous_parameter_sha256="baseline",
                                              previous_registration=str(baseline / "registration.json")))
    save(public / store.REGISTRATIONS[1], dict(runtime=str(review)))
    evidence = old / "compare.mp4"
    evidence.write_bytes(b"retained comparison")
    crop = old / "overlap_47.mp4"
    crop.write_bytes(b"machine excerpt")
    save(old / "crossing_videos.json", dict(parent_video_sha256=old_info["video_sha256"], clips=[
        dict(path=str(f), sha256=store.digest(f)) for f in (crop, evidence)]))
    source = programme / "broadcast.mp4"
    source.write_bytes(b"original")
    old_cache = mesh(tmp_path, old)
    foreign_cache = mesh(tmp_path, old, "another-programme")
    live_caches = [mesh(tmp_path, p) for p in (new, active, baseline, comparison, review)]
    unowned_cache = mesh(tmp_path, old, identity_tag="extra")
    (unowned_cache / "evidence.txt").touch()
    with cache_use(old_cache.parent):
        store.after_movie(new, new_info)
        assert old_cache.is_dir()
    assert not (old / store.NATIVE).exists() and not crop.exists()
    store.after_movie(new, new_info)
    assert not old_cache.exists()
    assert foreign_cache.is_dir() and unowned_cache.is_dir()
    assert source.read_bytes() == b"original" and evidence.read_bytes() == b"retained comparison"
    for folder, cache in zip((new, active, baseline, comparison, review), live_caches):
        assert (folder / store.NATIVE).is_file() and (cache / "vertices.npy").is_file()
    for file in ("candidate.npz", "result.npz", "pixel_errors.npz", "video.json", "source.json"):
        assert (old / file).is_file()
    assert store.obsolete(programme, tmp_path, new_info, public=public) == []


def test_respects_original_clock_changed_bytes_and_incomplete_registration(tmp_path, locations):
    programme, work, public = locations
    new, info = candidate(work, "new")
    other, _ = candidate(work, "other_source")
    scene = store.read(other / "viewer3d.json")
    scene["source_video"] = str(programme / "another.mp4")
    save(other / "viewer3d.json", scene)
    short, short_info = candidate(work, "short")
    save(short / "video.json", dict(short_info, frames=2))
    changed, _ = candidate(work, "replaced")
    (changed / store.NATIVE).write_bytes(b"a different film")
    old, _ = candidate(work, "old")
    corrupt = dict(info, video_sha256="wrong")
    with pytest.raises(ValueError, match="changed"):
        store.after_movie(new, corrupt)
    assert (old / store.NATIVE).exists()
    assert not (programme / "latest_body_reviews.json").exists()
    save(public / store.REGISTRATIONS[0], dict(runtime=str(new), previous_registration=str(work / "missing")))
    with pytest.raises(FileNotFoundError):
        store.after_movie(new, info)
    assert all((f / store.NATIVE).exists() for f in (old, new, other, short, changed))
    (public / store.REGISTRATIONS[0]).unlink()
    store.after_movie(new, info)
    assert not (old / store.NATIVE).exists()
    assert all((f / store.NATIVE).exists() for f in (other, short, changed))


def test_reclaims_duplicate_mesh_only_with_verified_fit_and_available_replacement(tmp_path, locations, monkeypatch):
    programme, work, public = locations
    new, info = candidate(work, "new")
    older = mesh(tmp_path, new, identity_tag="old")
    current = mesh(tmp_path, new, identity_tag="current")
    monkeypatch.setattr(body_storage, "ResultCatalog", lambda *args: SimpleNamespace(cache_path=lambda _: (current, {})))
    save(new / "player_mesh_check.json", dict(cache=str(older)))
    assert store.obsolete(programme, tmp_path, info, public=public) == []
    save(new / "player_mesh_check.json", dict(cache=str(current)))
    assert store.obsolete(programme, tmp_path, info, public=public) == [older]
    (new / "source.json").unlink()
    assert store.obsolete(programme, tmp_path, info, public=public) == []
    assert older.is_dir() and current.is_dir()


def test_rotates_field_joint_and_blade_reviews_without_removing_other_comparisons(tmp_path, locations):
    programme, work, public = locations
    active, _ = candidate(work, "active")
    save(public / store.REGISTRATIONS[0], dict(runtime=str(active)))
    old, _ = candidate(work, "old")
    new, _ = candidate(work, "new")
    for family in (store.JOINT, store.FIELD):
        for folder in (old, new, active):
            if family == store.FIELD:
                folder = programme / ("body_" + folder.name)
                folder.mkdir()
                (folder / "candidate.npz").write_bytes(b"field fit")
            path = folder / family
            path.write_bytes(str(path).encode())
            rec = dict(path=str(path), sha256=store.digest(path), candidate=store.digest(folder / "candidate.npz"),
                       source_video=str(programme / "broadcast.mp4"))
            if family == store.JOINT:
                crop = folder / "3F_reprojection.mp4"
                crop.write_bytes(b"rendered crop")
                (folder / "three_histories.mp4").write_bytes(b"explicit comparison")
                rec.update(exposures=4, source_first_s=0., source_last_s=.06,
                           excerpt_sha256={crop.name: store.digest(crop)})
                file = work / f"whole_video_{folder.name}.json"
            else:
                rec.update(frames=4, source_pts=[0, 256, 512, 768])
                file = folder / "video.json"
            save(file, rec)
        latest_folder = new if family == store.JOINT else programme / "body_new"
        latest_file = work / "whole_video_new.json" if family == store.JOINT else latest_folder / "video.json"
        store.after_movie(latest_folder, store.read(latest_file))
        assert (latest_folder / family).is_file()
        assert not ((old if family == store.JOINT else programme / "body_old") / family).exists()
    assert (active / "3F_reprojection.mp4").is_file() and (new / "3F_reprojection.mp4").is_file()
    assert not (old / "3F_reprojection.mp4").exists() and (old / "three_histories.mp4").is_file()
    for folder in (active, old, new):
        pair = {}
        for side in ("left", "right"):
            path = folder / (side + "_blade.mp4")
            path.write_bytes(str(path).encode())
            pair[side] = dict(path=str(path), sha256=store.digest(path), candidate=store.digest(folder / "candidate.npz"),
                              frames=4, source_seconds=[0., .06])
        save(folder / "blade_movies.json", pair)
    store.after_blade_movies(new, pair)
    assert not list(old.glob("*_blade.mp4"))
    assert len(list(new.glob("*_blade.mp4"))) == len(list(active.glob("*_blade.mp4"))) == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required for the production concat/mux path")
def test_native_renderer_keeps_failed_chunks_then_commits_and_retires(tmp_path, locations, monkeypatch):
    programme, work, _ = locations
    before, _ = candidate(work, "before")
    folder, _ = candidate(work, "next")
    source = programme / "broadcast.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=1920x1080:rate=50",
                    "-f", "lavfi", "-i", "anullsrc", "-t", "0.12", "-c:v", "libx264", "-bf", "0", "-c:a", "aac",
                    str(source)], check=True)
    pts = np.arange(4) * 256
    np.savez(folder / "modes.npz", pts=pts)
    # Use the production merge, decode, audio, receipt and cleanup paths.
    # Stand in only for GPU/model dependencies and the expensive raster worker.
    for name, attrs in {
        "query_single_motion": dict(ProgrammeMotion=None),
        "runner_image_review": dict(ROOT=work, WORK=work, OBS=work, read_json=store.read, write=save,
                                    digest=lambda p: store.digest(Path(p))),
        "joint_review": dict(Model=None, SourceVideo=None, paint=None, check_video=store.check_video,
                             meta=dict(source=dict(path=str(source)))),
        "whole_camera_overlay": dict(row_project=None),
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "review_storage", store)
    spec = importlib.util.spec_from_file_location("test_native_render", Path(store.__file__).with_name("review_single_motion.py"))
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    count = 3

    class Workers:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, operation, spans):
            directory, = folder.glob("native_nodes_*_*")
            for a, b in spans:
                part = directory / f"{a:05}_{b:05}.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-an", "-c:v", "copy",
                                "-frames:v", str(count), str(part)], check=True)
                np.savez(part.with_suffix(".npz"), pts=pts[a:b], boot=np.zeros(b-a))
                yield str(part)

    monkeypatch.setattr(renderer, "ProcessPoolExecutor", Workers)
    with pytest.raises(ValueError, match="Incomplete"):
        renderer.render(folder, 1)
    assert (folder / store.NATIVE).read_bytes() == ("next" + store.NATIVE).encode()
    assert (before / store.NATIVE).is_file()
    assert list(folder.glob("native_nodes_*_*/*.mp4"))
    count = 4
    renderer.render(folder, 1)
    assert not list(folder.glob("native_nodes_*_*")) and not (before / store.NATIVE).exists()
    assert store.read(folder / "video.json")["video_sha256"] == store.digest(folder / store.NATIVE)
    with np.load(folder / "pixel_errors.npz") as merged:
        np.testing.assert_array_equal(merged["pts"], pts)
    store.check_video(folder / store.NATIVE, pts)
