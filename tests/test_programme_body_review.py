"""Exercise normal body-review delivery with colliding programme and replay names."""
import hashlib
import json
import shutil

import av
import numpy as np
import pytest

from calibration.program_tracking.body_tracking.review_delivery import main, render_body_review
from rinkspace.review.body_storage import Programme, digest, read, source_clock


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def video(path, count):
    with av.open(str(path), "w") as dest:
        stream = dest.add_stream("libx264", rate=25)
        stream.width, stream.height = 32, 32
        stream.options = {"bf": "0"}
        for n in range(count):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), n, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                dest.mux(packet)
        for packet in stream.encode():
            dest.mux(packet)


def programme(tmp_path, event, name):
    binding = tmp_path / "p/events" / event / "programmes" / name
    binding.mkdir(parents=True)
    scope = Programme.from_binding(binding, data=tmp_path / "d")
    scope.runtime.mkdir(parents=True)
    return scope


def run(scope, name, source):
    folder = scope.runtime / name
    parts = folder / "segments"
    parts.mkdir(parents=True)
    parameter = folder / "fit.npz"
    parameter.write_bytes(str(folder).encode())
    result = folder / "result.npz"
    result.write_bytes(parameter.read_bytes())
    save(folder / "viewer3d.json", dict(event=scope.event, programme=scope.programme, shot="s01",
         source_run=str(folder), source_video=str(source), variants=[dict(id="mesh", result=str(result))]))
    for i in range(2):
        video(parts / f"{i:05}.mp4", 2)
    return dict(scope=scope, movie=folder / f"{name}.mp4", parts=sorted(parts.glob("*.mp4")),
                source_video=source, source_sha256=digest(source), pts=[1000, 1040, 1080, 1120], time_base=(1, 1000),
                raster=(32, 32), parameter=parameter, parameter_sha256=digest(parameter))


def cache(scope, folder):
    result = folder / "result.npz"
    identity = dict(common=dict(files={str(folder / "fit.npz"): digest(folder / "fit.npz")}), result=digest(result))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    path = scope.data / "cache/results3d/s01" / ("mesh_" + key)
    path.mkdir(parents=True)
    save(path / "metadata.json", dict(source_result=str(result), identity=identity,
         variant=dict(id="mesh"), no_new_pose_or_root_fit=True))
    for name in ("vertices.npy", "faces.npy", "state.npz"):
        (path / name).write_bytes(b"mesh")
    return path


def snapshot(root):
    return {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()}


def test_world_overlay_and_registration_keep_previous_movie_and_release_nested_mesh(tmp_path,monkeypatch):
    from calibration.program_tracking.body_tracking.programme_motion_overlay import _publish_source_overlay
    from calibration.program_tracking.body_tracking.programme_world_player import _publish_registration
    scope=programme(tmp_path,'event','skater')
    monkeypatch.setenv("RINKSPACE_DATA_ROOT",str(scope.data))
    source=tmp_path/'source.mp4'
    video(source,4)
    source_info=dict(path=str(source),sha256=digest(source))
    reg=scope.public/'geometry.json'
    target=scope.public/'registration.json'
    pts=[123,163,203,243]
    previous=None
    for version in ('first','second'):
        detail=scope.runtime/version
        player=detail/'player'
        player.mkdir(parents=True)
        fit=detail.with_suffix('.npz')
        fit.write_bytes(version.encode())
        shutil.copyfile(fit,player/'result.npz')
        shutil.copyfile(fit,player/'fit.npz')
        save(player/'viewer3d.json',dict(shot='s01',source_run=str(player),variants=[dict(id='mesh',result='result.npz')]))
        entry=cache(scope,player)
        movie=detail/'source_reprojection.mp4'
        pending=movie.with_suffix('.pending.mp4')
        audit=detail/'silhouette.npz'
        staged=audit.with_suffix('.pending.npz')
        video(pending,4)
        staged.write_bytes(version.encode())
        review=_publish_source_overlay(reg,fit,pending,movie,staged,audit,source_info,pts,(1,1000),digest(fit))
        assert movie.is_file() and audit.read_bytes()==fit.read_bytes() and not staged.exists()
        if previous:
            old_movie,old_entry,old_fit=previous
            assert old_movie.is_file() and old_entry.is_dir()
        record=dict(sha256=digest(fit),source_time_base=[1,1000],source=source_info,runtime=str(player),
                    review=dict(video=str(movie),sha256=review.sha256,three_d_cache=str(entry)))
        _publish_registration(scope,target,fit,record,pts)
        assert read(target)==record and entry.is_dir() and movie.is_file()
        if previous:
            assert old_movie.is_file() and not old_entry.exists() and old_fit.is_file()
        previous=movie,entry,fit


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="actual segmented delivery needs ffmpeg")
def test_public_renderer_rotates_only_own_assets_across_programmes_and_events(tmp_path):
    a = programme(tmp_path, "cup", "short")
    b = programme(tmp_path, "cup", "free")
    c = programme(tmp_path, "final", "short")
    source = tmp_path / "broadcast.mp4"
    video(source, 4)
    original = digest(source)
    # Every programme uses the same source, source clock, shot and variant id.
    old, other, namesake = [run(scope, "one", source) for scope in (a, b, c)]
    for entry in (old, other, namesake):
        render_body_review(**entry)
        assert not entry["parts"][0].parent.exists()
    old_mesh, other_mesh, namesake_mesh = [
        cache(entry["scope"], entry["movie"].parent) for entry in (old, other, namesake)]
    before = [snapshot(path) for path in (b.runtime, c.runtime, other_mesh, namesake_mesh)]

    # Even the first programme's own scene can legitimately compare B's result.
    view = old["movie"].parent / "viewer3d.json"
    scene = read(view)
    scene["variants"].append(dict(id="mesh", result=str(other["movie"].parent / "result.npz")))
    save(view, scene)
    new = run(a, "two", source)
    note = new["parts"][0].parent / "worker-failure.txt"
    note.write_bytes(b"keep diagnostic")
    render_body_review(**new)
    assert new["movie"].is_file() and old["movie"].is_file() and old_mesh.is_dir()
    assert not any(r["cold_candidate"] for r in read(a.runtime / "body_review_history.json"))
    assert old["parameter"].is_file() and (old["movie"].parent / "result.npz").is_file()
    assert note.is_file() and all(not part.exists() for part in new["parts"])
    assert [snapshot(path) for path in (b.runtime, c.runtime, other_mesh, namesake_mesh)] == before

    # B now explicitly uses A's second delivery as its comparison.
    held_mesh = cache(a, new["movie"].parent)
    foreign_view = other["movie"].parent / "viewer3d.json"
    scene = read(foreign_view)
    scene["variants"].append(dict(id="mesh", result=str(new["movie"].parent / "result.npz")))
    scene["comparison_movie"] = str(new["movie"])
    save(foreign_view, scene)
    third = run(a, "three", source)
    render_body_review(**third)
    assert held_mesh.is_dir() and new["movie"].is_file() and third["movie"].is_file()
    assert not old_mesh.exists() and old["movie"].is_file()
    # Loose foreign viewer configs never pin a third movie or an obsolete mesh.
    shared_cache = cache(a, third["movie"].parent)
    (other["movie"].parent / "result.npz").write_bytes((third["movie"].parent / "result.npz").read_bytes())
    fourth = run(a, "four", source)
    render_body_review(**fourth)
    assert shared_cache.is_dir() and third["movie"].is_file()
    assert new["movie"].is_file() and not held_mesh.exists()
    assert [r["cold_candidate"] for r in read(a.runtime / "body_review_history.json")] == [True, True, False, False]
    assert [snapshot(path) for path in (other_mesh, namesake_mesh)] == before[2:]
    assert digest(source) == original


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="actual segmented delivery needs ffmpeg")
def test_failed_or_foreign_delivery_keeps_last_review_and_shards(tmp_path, monkeypatch):
    a, b = programme(tmp_path, "e", "a"), programme(tmp_path, "e", "b")
    source = tmp_path / "original.mp4"
    video(source, 4)
    first, second, other = run(a, "v1", source), run(a, "v2", source), run(b, "v2", source)
    monkeypatch.setenv("RINKSPACE_DATA_ROOT", str(a.data))
    packet = a.runtime / "source-clock.npz"
    np.savez(packet, source_pts=first["pts"], source_time_base=first["time_base"])
    main(["--programme", str(a.public), "--movie", str(first["movie"]), "--parts", *map(str, first["parts"]),
          "--source", str(source), "--source-sha256", digest(source), "--clock", str(packet), "--parameter", str(first["parameter"]),
          "--parameter-sha256", first["parameter_sha256"], "--raster", "32", "32"])
    before = snapshot(b.runtime)
    with pytest.raises(ValueError, match="does not belong"):
        render_body_review(**dict(other, scope=a))
    with pytest.raises(ValueError, match="own run"):
        render_body_review(**dict(second, parts=other["parts"]))
    with pytest.raises(ValueError, match="source clock mismatch"):
        render_body_review(**dict(second, pts=[1000, 1030, 1090, 1120]))
    assert first["movie"].is_file() and not second["movie"].exists()
    assert all(p.is_file() for p in second["parts"]) and snapshot(b.runtime) == before
    evidence = second["movie"].with_name("manual-comparison.mp4")
    evidence.write_bytes(b"original comparison evidence")
    with pytest.raises(ValueError, match="no matching body-review receipt"):
        render_body_review(**dict(second, movie=evidence))
    assert evidence.read_bytes() == b"original comparison evidence" and first["movie"].is_file()
    assert source_clock([0, 2, 4], (1, 50)) != source_clock([0, 1, 4], (1, 50))
    render_body_review(**second)
    assert second["movie"].is_file() and first["movie"].is_file()
