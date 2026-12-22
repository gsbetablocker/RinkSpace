"""Unit tests for anti-bloat storage helpers, LRU eviction, frame/skin caches, survey packs, and GC."""
from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest

from rinkspace import broadcast_survey, data_storage, ptz_storage
from rinkspace.cli import main as cli_main
from rinkspace.frame_cache import HotFrameCache, extract_lossless_clip, iter_video_frames
from rinkspace.review.body_storage import MeshStore, Programme, evict_results3d_lru, live_references
from rinkspace.viewer3d.cache_use import cache_use


def _supports_hardlinks(directory: Path) -> bool:
    src = directory / ".hl_probe_src"
    dst = directory / ".hl_probe_dst"
    src.write_bytes(b"probe")
    try:
        os.link(src, dst)
        return True
    except OSError:
        return False
    finally:
        dst.unlink(missing_ok=True)
        src.unlink(missing_ok=True)


def _write_synthetic_video(path: Path, count: int = 8, *, width: int = 320, height: int = 180) -> list[int]:
    pts_list: list[int] = []
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(count):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 30) % 256
            img[:, :, 1] = 80 if i < count // 2 else 220
            img[:, :, 2] = 200 if i >= 2 else 20
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.time_base = Fraction(1, 10)
            frame.pts = i
            pts_list.append(i)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    with av.open(str(path)) as cap:
        stream = cap.streams.video[0]
        return [int(f.pts) for f in cap.decode(stream)]


def test_link_or_copy_replace_and_fallback(tmp_path, monkeypatch):
    can_link = _supports_hardlinks(tmp_path)
    src = tmp_path / "source.npz"
    src.write_bytes(b"payload-A" * 128)
    dst = tmp_path / "copy.npz"

    mode = ptz_storage.link_or_copy(src, dst)
    assert dst.read_bytes() == src.read_bytes()
    if can_link:
        assert mode == "hardlink"
        assert dst.samefile(src)
        # Re-calling on identical inode is idempotent even when replace=False.
        assert ptz_storage.link_or_copy(src, dst, replace=False) == "hardlink"
    else:
        assert mode == "copy"

    other = tmp_path / "other.npz"
    other.write_bytes(b"payload-B" * 128)
    with pytest.raises(FileExistsError):
        ptz_storage.link_or_copy(other, dst, replace=False)

    # Atomic replace must never mutate the original source bytes even when dst was hardlinked to src.
    ptz_storage.link_or_copy(other, dst, replace=True)
    assert dst.read_bytes() == other.read_bytes()
    assert src.read_bytes() == b"payload-A" * 128

    # Explicit fallback path when os.link fails with PermissionError.
    def _deny_link(*_args, **_kwargs):
        raise PermissionError("hardlink blocked")

    monkeypatch.setattr(os, "link", _deny_link)
    fallback_dst = tmp_path / "fallback.npz"
    assert ptz_storage.link_or_copy(src, fallback_dst, verify=True) == "copy"
    assert fallback_dst.read_bytes() == src.read_bytes()
    assert ptz_storage.link_or_copy(other, fallback_dst, replace=True, verify=True) == "copy"
    assert fallback_dst.read_bytes() == other.read_bytes()


def test_check_free_space_warns_only_below_threshold(tmp_path, capsys):
    ok = ptz_storage.check_free_space(tmp_path, min_gib=0.0, system_min_gib=0.0)
    assert ok["warnings"] == []
    assert capsys.readouterr().err == ""

    low = ptz_storage.check_free_space(tmp_path, min_gib=1e9, system_min_gib=0.0)
    assert len(low["warnings"]) == 1
    assert "Data volume free space is low" in capsys.readouterr().err


def test_body_storage_pins_continuation_and_evicts_results3d_lru(tmp_path):
    project = tmp_path / "project"
    data = tmp_path / "data"
    ev = "sample_event"
    prog = "sample_prog"
    (project / "events" / ev / "programmes" / prog).mkdir(parents=True)

    # Create two viewer configs referenced by body_fit_continuation.json WITHOUT source_reprojection.
    cfg_dir_a = data / "events" / ev / "programmes" / prog / "viewer_a"
    cfg_dir_b = data / "events" / ev / "programmes" / prog / "viewer_b"
    cfg_dir_a.mkdir(parents=True)
    cfg_dir_b.mkdir(parents=True)
    res_a = cfg_dir_a / "fit_a.npz"
    res_b = cfg_dir_b / "fit_b.npz"
    res_a.write_bytes(b"a")
    res_b.write_bytes(b"b")
    cfg_a = cfg_dir_a / "viewer3d_a.json"
    cfg_b = cfg_dir_b / "viewer3d_b.json"
    cfg_a.write_text(json.dumps({
        "source_run": str(cfg_dir_a),
        "shot": "shot_main",
        "variants": [{"id": "va", "result": "fit_a.npz"}],
    }), encoding="utf-8")
    cfg_b.write_text(json.dumps({
        "source_run": str(cfg_dir_b),
        "shot": "shot_motion",
        "variants": [{"id": "vb", "result": "fit_b.npz"}],
    }), encoding="utf-8")
    cont = project / "events" / ev / "body_fit_continuation.json"
    cont.write_text(json.dumps({
        "schema": "rinkspace.body-fit-continuation.v1",
        "programmes": {
            prog: {
                "replay_config": str(cfg_a.relative_to(data / "events" / ev).as_posix()),
                "motion_replay_config": str(cfg_b.relative_to(data / "events" / ev).as_posix()),
            }
        },
    }), encoding="utf-8")

    # A launcher for an in-progress programme not yet listed in body_fit_continuation.json must not raise KeyError.
    unreg_dir = project / "events" / ev / "programmes" / "pending_prog"
    unreg_dir.mkdir(parents=True)
    (unreg_dir / "START_LATEST_3D.cmd").write_text(
        'powershell.exe -File "START_3D_RESULTS.ps1" -Index "%~dp0..\\..\\body_fit_continuation.json" -Programme "pending_prog"\n',
        encoding="utf-8",
    )

    store = MeshStore(project, data)
    pins = live_references(store)
    assert ("shot_main", "va", res_a.resolve()) in pins.slots
    assert ("shot_motion", "vb", res_b.resolve()) in pins.slots

    def _make_mesh(shot: str, name: str, variant_id: str, source_result: Path, size_bytes: int, age_s: float) -> Path:
        entry = data / "cache" / "results3d" / shot / name
        entry.mkdir(parents=True)
        (entry / "vertices.npy").write_bytes(b"\x00" * size_bytes)
        (entry / "faces.npy").write_bytes(b"\x01" * 16)
        (entry / "state.npz").write_bytes(b"\x02" * 16)
        meta = {
            "no_new_pose_or_root_fit": True,
            "variant": {"id": variant_id},
            "source_result": str(source_result.resolve()),
        }
        meta_path = entry / "metadata.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        ts = time.time() - age_s
        os.utime(meta_path, (ts, ts))
        return entry

    # Pinned slot has an OLD duplicate bake and a NEW bake -> old duplicate is evictable, newest stays.
    dup_old = _make_mesh("shot_main", "va_" + "1" * 20, "va", res_a, 200_000, age_s=500)
    pinned_new = _make_mesh("shot_main", "va_" + "2" * 20, "va", res_a, 200_000, age_s=10)
    # Unpinned old entry -> evictable.
    unpinned_old = _make_mesh("shot_other", "vx_" + "3" * 20, "vx", data / "unpinned.npz", 200_000, age_s=400)
    # Unpinned entry currently held open by a live player -> protected!
    in_use = _make_mesh("shot_other", "vy_" + "4" * 20, "vy", data / "in_use.npz", 200_000, age_s=600)
    # Explicit active entry -> protected!
    active_entry = _make_mesh("shot_other", "vz_" + "5" * 20, "vz", data / "active.npz", 200_000, age_s=700)

    with cache_use(in_use.parent, entry=in_use.name):
        evicted = evict_results3d_lru(store, max_gib=0.0, active=(active_entry,), apply=True)

    evicted_paths = {p for p, _ in evicted}
    assert evicted_paths == {dup_old, unpinned_old}
    assert not dup_old.exists()
    assert not unpinned_old.exists()
    assert pinned_new.is_dir()
    assert in_use.is_dir()
    assert active_entry.is_dir()


def test_frame_cache_streaming_and_lru_eviction(tmp_path):
    video = tmp_path / "clip.mkv"
    native_pts = _write_synthetic_video(video, count=8)
    assert len(native_pts) == 8

    # Streaming Y-plane gray and subset pts_filter.
    subset = [native_pts[1], native_pts[5]]
    streamed = list(iter_video_frames(video, pts_filter=subset, pixel_format="gray"))
    assert [p for p, _ in streamed] == subset
    assert streamed[0][1].shape == (180, 320) and streamed[0][1].dtype == np.uint8

    # Bounded HotFrameCache with max_entries=1 evicts old entry on new ensure().
    cache = HotFrameCache(tmp_path / "decoded_frames", max_entries=1, max_gib=1.0)
    entry_gray = cache.ensure(video, pixel_format="gray", start_pts=native_pts[2], end_pts=native_pts[6])
    frames, pts, meta = cache.open_entry(entry_gray)
    assert meta["pixel_format"] == "gray"
    assert frames.shape == (5, 180, 320)
    np.testing.assert_array_equal(pts, native_pts[2:7])
    if getattr(frames, "_mmap", None) is not None:
        frames._mmap.close()
    del frames

    # Cache hit returns the same directory without rebuilding.
    assert cache.ensure(video, pixel_format="gray", start_pts=native_pts[2], end_pts=native_pts[6]) == entry_gray

    # Second format triggers eviction of entry_gray because max_entries=1.
    entry_yuv = cache.ensure(video, pixel_format="yuv420p", start_pts=native_pts[0], end_pts=native_pts[3])
    assert entry_yuv.is_dir()
    assert not entry_gray.exists()
    yuv_frames, yuv_pts, yuv_meta = cache.open_entry(entry_yuv)
    assert yuv_meta["pixel_format"] == "yuv420p"
    assert yuv_frames.shape == (4, 270, 320)
    np.testing.assert_array_equal(yuv_pts, native_pts[:4])
    if getattr(yuv_frames, "_mmap", None) is not None:
        yuv_frames._mmap.close()
    del yuv_frames

    # Expiry eviction removes backdated unlocked entries.
    old_ts = time.time() - 7200
    os.utime(entry_yuv / "metadata.json", (old_ts, old_ts))
    expired = cache.evict_expired(max_age_hours=1.0, apply=True)
    assert [p for p, _ in expired] == [entry_yuv]
    assert not entry_yuv.exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg unavailable")
def test_extract_lossless_clip_preserves_native_pts(tmp_path):
    video = tmp_path / "source.mkv"
    native_pts = _write_synthetic_video(video, count=10)
    out = tmp_path / "slice.mkv"
    clipped = extract_lossless_clip(video, out, start_s=0.3, duration_s=0.4)
    assert clipped == out.resolve()
    pts_sliced = [p for p, _ in iter_video_frames(clipped, pixel_format="gray")]
    assert len(pts_sliced) >= 2
    assert set(pts_sliced).issubset(set(native_pts))


def test_surface_hot_cache_reuses_and_rotates_slots(tmp_path, monkeypatch):
    from calibration.program_tracking.body_tracking import exposure_body_review as review

    calls = {"count": 0}

    def _fake_from_exposures(_track, _packet):
        return SimpleNamespace(times=np.array([0.0, 0.02, 0.04]))

    def _fake_batches(_motion, _packet, times, batch=64, *, device="cuda"):
        assert device == "cuda"
        calls["count"] += 1
        yield 0, np.full((len(times), 8, 3), float(calls["count"]), dtype=np.float32), {}

    monkeypatch.setattr(review.ProgrammeMotion, "from_exposures", staticmethod(_fake_from_exposures))
    monkeypatch.setattr(review, "surface_batches", _fake_batches)

    cache_root = tmp_path / ".skin_cache"
    p1 = tmp_path / "trial1.npz"
    p2 = tmp_path / "trial2.npz"
    p3 = tmp_path / "trial3.npz"
    p1.write_bytes(b"trial-1")
    p2.write_bytes(b"trial-2")
    p3.write_bytes(b"trial-3")

    s1 = review.surface_hot_cache(None, {}, p1, cache_root, max_slots=2)
    assert calls["count"] == 1
    assert s1.is_file()
    # Second call with identical parameter file must hit cache with zero recomputation.
    assert review.surface_hot_cache(None, {}, p1, cache_root, max_slots=2) == s1
    assert calls["count"] == 1

    # Ensure distinct mtimes for deterministic LRU ordering.
    old_t = time.time() - 60
    os.utime(s1, (old_t, old_t))
    s2 = review.surface_hot_cache(None, {}, p2, cache_root, max_slots=2)
    mid_t = time.time() - 30
    os.utime(s2, (mid_t, mid_t))
    s3 = review.surface_hot_cache(None, {}, p3, cache_root, max_slots=2)

    assert calls["count"] == 3
    remaining = sorted(cache_root.glob("skin_*.npy"))
    assert len(remaining) == 2
    assert s1 not in remaining
    assert s2 in remaining and s3 in remaining


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_broadcast_survey_jpeg_and_none_formats(tmp_path):
    video = tmp_path / "mini.mkv"
    _write_synthetic_video(video, count=6)

    out_npy = tmp_path / "survey_npy"
    out_jpg = tmp_path / "survey_jpg"
    out_none = tmp_path / "survey_none"

    assert cli_main(["broadcast-survey", str(video), "--out", str(out_npy)]) == 0
    assert cli_main(["broadcast-survey", str(video), "--out", str(out_jpg), "--thumbs-format", "jpeg", "--jpeg-quality", "90"]) == 0
    assert cli_main(["broadcast-survey", str(video), "--out", str(out_none), "--thumbs-format", "none"]) == 0

    assert (out_jpg / "thumbs.jpgpack").is_file()
    assert (out_jpg / "thumbs_index.npy").is_file()
    assert not (out_jpg / "thumbs.npy").exists()
    assert (out_jpg / "thumbs.jpgpack").stat().st_size < (out_npy / "thumbs.npy").stat().st_size / 5

    with broadcast_survey.ThumbnailStore(out_jpg) as store, broadcast_survey.ThumbnailStore(out_npy) as ref:
        assert store.format == "jpeg" and ref.format == "npy"
        assert len(store) == len(ref) == 6
        assert store[2].shape == (180, 320, 3) and store[2].dtype == np.uint8
        assert store[-1].shape == (180, 320, 3)
        assert store[1:4].shape == (3, 180, 320, 3)
        # Solid-color frames round-trip closely through JPEG quality 90.
        assert float(np.mean(np.abs(store[2].astype(float) - ref[2].astype(float)))) < 5.0

    assert not (out_none / "thumbs.npy").exists()
    assert not (out_none / "thumbs.jpgpack").exists()
    assert (out_none / "frames.csv").read_text(encoding="utf-8") == (out_npy / "frames.csv").read_text(encoding="utf-8")
    assert (out_none / "shots.csv").read_text(encoding="utf-8") == (out_npy / "shots.csv").read_text(encoding="utf-8")


def test_data_storage_report_dedup_and_gc_cli(tmp_path, capsys):
    project = tmp_path / "project"
    data = tmp_path / "data"
    ev_prog = data / "events" / "ev1" / "programmes" / "p1"
    ev_qa = data / "events" / "ev1" / "qa"
    (project / "events" / "ev1" / "programmes" / "p1").mkdir(parents=True)
    ev_prog.mkdir(parents=True)
    ev_qa.mkdir(parents=True)

    # Identical 1.2 MiB NPZ inside programme AND inside qa/ -> dedup must ONLY touch programmes/.
    blob = b"NPZ-CONTENT-" * (110 * 1024)
    old_ts = time.time() - 7200
    p_a = ev_prog / "run_a" / "packet.npz"
    p_b = ev_prog / "run_b" / "packet.npz"
    q_a = ev_qa / "copy_a.npz"
    q_b = ev_qa / "copy_b.npz"
    for p in (p_a, p_b, q_a, q_b):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        os.utime(p, (old_ts, old_ts))

    # Dry-run dedup detects 1 duplicate in programmes/ and ignores qa/.
    dry_dedup = data_storage.dedup_programmes(data, min_mib=0.5, min_age_hours=1.0, apply=False)
    assert dry_dedup["duplicate_groups"] == 1
    assert dry_dedup["duplicate_files"] == 1
    assert dry_dedup["linked_files"] == 0

    applied_dedup = data_storage.dedup_programmes(data, min_mib=0.5, min_age_hours=1.0, apply=True)
    if _supports_hardlinks(tmp_path):
        assert applied_dedup["linked_files"] == 1
        assert p_a.samefile(p_b)
    assert not q_a.samefile(q_b)

    # Set up GC targets: skins (2 trials + 1 milestone + 1 orphan without npz), crops, stale tmp, orphan .partial.
    t_old = ev_prog / "body" / "review" / "trial_old"
    t_new = ev_prog / "body" / "review" / "trial_new"
    t_mile = ev_prog / "body" / "review" / "body_v1_final"
    t_no_npz = ev_prog / "body" / "review" / "trial_orphan"
    for d, age in ((t_old, 10000), (t_new, 5000), (t_mile, 10000), (t_no_npz, 10000)):
        d.mkdir(parents=True, exist_ok=True)
        skin = d / "skin.npy"
        skin.write_bytes(b"\x00" * 65536)
        os.utime(skin, (time.time() - age, time.time() - age))
        if d != t_no_npz:
            (d / f"{d.name}.npz").write_bytes(b"x" * 2048)

    # Prior crops + newer camera_prior.npz.
    prior_dir = ev_prog / "body" / "prior"
    prior_dir.mkdir(parents=True, exist_ok=True)
    crops = prior_dir / "crops.npz"
    prior = prior_dir / "camera_prior.npz"
    crops.write_bytes(b"c" * 16384)
    prior.write_bytes(b"p" * 4096)
    os.utime(crops, (time.time() - 10000, time.time() - 10000))
    os.utime(prior, (time.time() - 100, time.time() - 100))

    # Stale tmp file + recent tmp file + stale .partial file.
    tmp_dir = data / "tmp"
    tmp_dir.mkdir(parents=True)
    stale_tmp = tmp_dir / "old.tmp"
    fresh_tmp = tmp_dir / "fresh.tmp"
    stale_tmp.write_bytes(b"old" * 1024)
    fresh_tmp.write_bytes(b"new" * 1024)
    os.utime(stale_tmp, (time.time() - 200000, time.time() - 200000))
    orphan_partial = ev_prog / "run_a" / "broken.partial"
    orphan_partial.write_bytes(b"part" * 1024)
    os.utime(orphan_partial, (time.time() - 200000, time.time() - 200000))

    # Dry-run GC via CLI modifies nothing.
    rc = cli_main([
        "storage", "--data-root", str(data), "--project-root", str(project),
        "gc", "--keep-skins", "1", "--min-age-hours", "1", "--tmp-hours", "24",
    ])
    assert rc == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["apply"] is False
    assert dry_payload["skins"]["count"] == 1
    assert dry_payload["crops"]["count"] == 0
    assert (t_old / "skin.npy").is_file()
    assert stale_tmp.is_file()

    # Apply GC with --prune-crops cleans eligible items and preserves protected ones + writes receipt.
    rc = cli_main([
        "storage", "--data-root", str(data), "--project-root", str(project),
        "gc", "--keep-skins", "1", "--min-age-hours", "1", "--tmp-hours", "24", "--prune-crops", "--apply",
    ])
    assert rc == 0
    apply_payload = json.loads(capsys.readouterr().out)
    assert apply_payload["apply"] is True
    assert apply_payload["receipt"] and Path(apply_payload["receipt"]).is_file()
    assert not (t_old / "skin.npy").exists()
    assert (t_new / "skin.npy").is_file()
    assert (t_mile / "skin.npy").is_file()
    assert (t_no_npz / "skin.npy").is_file()
    assert not crops.exists() and prior.is_file()
    assert not stale_tmp.exists() and fresh_tmp.is_file()
    assert not orphan_partial.exists()

    # Report CLI smoke test.
    rc = cli_main(["storage", "--data-root", str(data), "report"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["data_root"] == str(data.resolve())
    assert "events" in rep["top_dirs_gib"]
    assert "caches" in rep


def test_hot_frame_cache_resolves_project_data_root_from_external_cwd(tmp_path, monkeypatch):
    from rinkspace.path_policy import PROJECT_ROOT
    from rinkspace.storage import AssetStore

    outside = tmp_path / "external_tool_cwd"
    outside.mkdir()
    monkeypatch.chdir(outside)
    cache = HotFrameCache()
    project_store = AssetStore(PROJECT_ROOT)
    if project_store.configured:
        assert cache.root == (project_store.data / "cache" / "decoded_frames").resolve()
    else:
        assert cache.root == (outside / "cache" / "decoded_frames").resolve()


def test_runtime_input_only_shares_missing_runtime_dependencies(tmp_path, monkeypatch):
    from rinkspace.storage import AssetStore
    local, shared = tmp_path.resolve() / "outputs", tmp_path.resolve() / "inputs"
    store = AssetStore(tmp_path / "code", data_root=local)
    monkeypatch.setenv("RINKSPACE_INPUT_ROOT", str(shared))
    for name in ("runtime_tools/core/library.dll", "events/scene.npz"):
        (shared / name).parent.mkdir(parents=True, exist_ok=True)
        (shared / name).write_bytes(b"existing")
        assert store.resolve(local / name) == local / name
    assert store.runtime_input(local / "events/scene.npz") == local / "events/scene.npz"
    key = "runtime_tools/core/library.dll"
    assert store.runtime_input(local / key, must_exist=True) == shared / key
    (local / key).parent.mkdir(parents=True)
    (local / key).write_bytes(b"preferred")
    assert store.runtime_input(local / key, must_exist=True) == local / key


def test_last_lease_releases_mmap_even_on_failure(tmp_path):
    video = tmp_path / "input.mkv"
    ticks = _write_synthetic_video(video)
    cache = HotFrameCache(tmp_path / "decoded_frames")
    assert next(iter_video_frames(video))[1].ndim == 2
    with pytest.raises(RuntimeError, match="interrupted"):
        with cache.lease(video) as (f, pts, meta):
            assert isinstance(f, np.memmap) and f.shape == (len(ticks), 180, 320)
            assert meta["pixel_format"] == "gray"
            np.testing.assert_array_equal(pts, ticks)
            with cache.lease(video) as (other, _, _):
                assert f.filename == other.filename
                assert not cache.evict_expired(max_age_hours=0, apply=False)
                assert not cache.evict_to_budget(max_entries=0)
            assert not f._mmap.closed and Path(f.filename).exists()
            raise RuntimeError("interrupted")
    assert f._mmap.closed and not Path(f.filename).exists()
    with cache.lease(video, pixel_format="bgr24") as (color, _, _):
        assert color.shape[-1] == 3
    assert not cache._list_entries()


def test_role_pins_only_and_live_reader(tmp_path, monkeypatch):
    project, data = tmp_path / "repo", tmp_path / "data"
    root = data / "events/e/programmes/p"
    roles = {}
    meshes = {}

    def mesh(role):
        folder = root / "runs" / role
        folder.mkdir(parents=True)
        source = folder / "fit.npz"
        source.touch()
        (folder / "viewer3d.json").write_text(json.dumps(dict(
            source_run=str(folder), shot="shot", variants=[dict(id=role, result=source.name)])))
        entry = data / "cache/results3d/shot" / (role + "_" + "a"*20)
        entry.mkdir(parents=True)
        (entry / "metadata.json").write_text(json.dumps(dict(
            variant=dict(id=role), source_result=str(source), no_new_pose_or_root_fit=True)))
        for name in ("vertices.npy", "faces.npy", "state.npz"):
            (entry / name).write_bytes(b"mesh")
        meshes[role] = entry
        return {"origin": "data/" + source.relative_to(data).as_posix(), "sha256": role}

    for role in ("working", "comparison", "frozen", "published", "continuation", "candidate"):
        roles[role] = mesh(role)
    stale = mesh("historical")
    mesh("player")
    (root / "runs/historical/player_mesh_check.json").write_text(json.dumps({"cache": str(meshes["historical"])}))
    status = data / "workbench/programmes/status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"programmes": [{"event": "e", "programme": "p", "versions": roles,
                                                  "history": [stale]}]}))
    store = MeshStore(project, data)
    pins = live_references(store)
    assert {key[1] for key in pins.slots} == {"working", "comparison", "frozen", "published"}
    assert not pins.caches
    assert data_storage.run_gc(project, data)["results3d"]["limit_gib"] == 10
    monkeypatch.setenv("RINKSPACE_RESULTS3D_MAX_GIB", "0")
    player = meshes["player"]
    with cache_use(player.parent, entry=player.name):
        report = data_storage.run_gc(project, data, apply=True)["results3d"]
    assert report["over_limit"] and report["retired_count"] == 3
    assert player.exists()
    assert {p for p, _ in evict_results3d_lru(store)} == {player}
    assert {k for k, v in meshes.items() if v.exists()} == {"working", "comparison", "frozen", "published"}


def test_gc_requires_completed_multitrack_and_respects_locks(tmp_path):
    from rinkspace.viewer3d.cache_use import file_lock

    data = tmp_path / "data"
    folder = data / "events/e/programmes/p/body/review/v1"
    folder.mkdir(parents=True)
    render = folder / "render.mp4"

    def movie(path, count):
        with av.open(str(path), "w") as container:
            streams = [container.add_stream("libx264", rate=25) for _ in range(count)]
            for stream in streams:
                stream.width = stream.height = 32
            for stream in streams:
                for i in range(4):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i, np.uint8), format="rgb24")
                    container.mux(stream.encode(frame))
                container.mux(stream.encode())

    movie(render, 1)
    project = tmp_path / "project"
    assert not data_storage.run_gc(project, data, apply=True)["renders"]["count"]
    movie(folder / "complete.mp4", 2)
    with file_lock(folder / ".render.lock"):
        assert not data_storage.run_gc(project, data, apply=True)["renders"]["count"]
    assert data_storage.run_gc(project, data, apply=True)["renders"]["count"] == 1
    assert not render.exists() and (folder / "complete.mp4").exists()


@pytest.mark.parametrize("codec,key,value", [("h264_nvenc", "cq", "24"), ("libx264", "crf", "23")])
def test_default_review_quality(tmp_path, monkeypatch, codec, key, value):
    from contextlib import nullcontext
    from rinkspace.review.exposure_review import review_writer

    monkeypatch.delenv("RINKSPACE_REVIEW_CQ", raising=False)
    monkeypatch.delenv("RINKSPACE_REVIEW_CRF", raising=False)
    stream = SimpleNamespace(codec_context=SimpleNamespace())
    monkeypatch.setattr(av, "open", lambda *a, **kw: nullcontext(SimpleNamespace(add_stream=lambda *a, **kw: stream)))
    with pytest.raises(ValueError, match="Missing review frames"):
        with review_writer(tmp_path / "test.mp4", (32, 32), time_base=(1, 100), rate=25, codec=codec):
            assert stream.options[key] == value
