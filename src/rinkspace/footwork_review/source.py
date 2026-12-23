"""Bind review to one fitted source. Nothing in this module opens a renderer."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import av
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def encode(doc):
    return json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(doc):
    return hashlib.sha256(encode(doc)).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(encode(doc))
    part.replace(path)


def kinematics(case):
    from rinkspace.analytics import build_programme_kinematics
    from .inputs import load_motion
    old, packet, events, kwargs = load_motion(case)
    return old["provenance"], build_programme_kinematics(packet, events, **kwargs)


def project(case, kin):
    """Use the mounted blade stations and FK joints on every registered layer."""
    xyz = np.concatenate([kin.joints[:, :22], kin.be.reshape(kin.n, -1, 3)], axis=1)
    camera = kin.exposure_camera
    if camera is None:
        from calibration.program_tracking.body_tracking.programme_world_fit import calibration
        _, ticks, _, cam = calibration(Path(case["paths"]["registration"]))
        rows = np.searchsorted(ticks, kin.pts)
        np.testing.assert_array_equal(ticks[rows], kin.pts)
        pixel = cam.project(xyz / cam.info["metres_per_scene_unit"], rows)
        return kin.pts, cam.shot_ids[rows], np.ones(kin.n), pixel
    from rinkspace.rink_optics import project_optical
    indices = camera.motion_axis().row_to_state
    pixel = np.stack([project_optical(c, xyz[k]) for c, k in zip(camera.c, indices)])
    return camera.pts, camera.shot, camera.weight, pixel


def geometry(case, kin, size):
    ticks, shots, weights, uv = project(case, kin)
    w, h = size
    groups = {}
    for i, p in enumerate(ticks):
        groups.setdefault(int(p), []).append(i)
    counts = Counter()

    def box(points, pad):
        return np.rint(np.r_[points.min(0) - pad, points.max(0) + pad]).astype(int).tolist()

    frames = []
    for pts, indices in sorted(groups.items()):
        best = max(indices, key=lambda j: weights[j])
        points = uv[best]
        shot = str(shots[best])
        counts[shot] += 1
        # Suppress ambiguous dissolves. Use all visible layers for clearance.
        valid = np.isfinite(uv[indices]).all()
        if valid:
            torso = points[[1, 2, 15, 16, 17]]
            centre = torso.mean(axis=0)
            scale = np.linalg.norm(points[15] - points[[1, 2]].mean(0))
            spread = np.ptp(points, axis=0)
            valid = (weights[best] >= .60 and .016*h < scale < 1.1*h
                     and 0 <= centre[0] < w and 0 <= centre[1] < h
                     and .05*h < max(spread) < 2*h)
        if not valid:
            frames.append([pts, shot, len(indices), None, None, None])
            continue
        body = box(points, max(10., .20 * scale))
        boots = box(uv[indices][:, [7, 8, 10, 11, *range(22, len(points))]].reshape(-1, 2),
                    max(9., .13 * scale))
        frames.append([pts, shot, len(indices), body, boots, int(round(centre[0]))])
    return frames


def seal(manifest, predictions, slug, directory):
    """Freeze only one programme. Blind output never contains these private records."""
    config = read(manifest)
    case = next(c for c in config["cases"] if c["slug"] == slug)
    for name in ("review", "decisions"):
        require(file_hash(config[name]) == config["inputs_sha256"][name], "Changed review input")
    review = read(config["review"])
    index = next(i for i, s in enumerate(review["summary"]) if s["slug"] == slug)
    old = next(row for row in read(config["decisions"]) if row["slug"] == slug)
    base = read(case["paths"]["baseline"])["provenance"]
    path = Path(base["footwork_review_source"])
    require(file_hash(path) == base["source_sha256"], "Original source digest mismatch")
    with av.open(str(path)) as video:
        video_stream = video.streams.video[0]
        size = [video_stream.width, video_stream.height]
        tb = video_stream.time_base
        require([tb.numerator, tb.denominator] == base["time_base"], "Wrong native clock")
    previous = [x for x in old["items"] if x["type"] == "步法与编排"]
    legacy = [dict(pts=r["p"], old=r.get("old"), new=r.get("new"), note=r.get("note"))
              for r in review["items"] if r["i"] == index]
    stream = read(predictions)[slug]
    require(stream["time_base"] == base["time_base"], "Prediction clock changed")
    frozen = dict(case=case, source=str(path), source_hash=base["source_sha256"],
                  source_stat=[path.stat().st_size, path.stat().st_mtime_ns],
                  time_base=base["time_base"], size=size, stream=stream, previous=previous,
                  legacy=legacy, predictions_sha256=file_hash(predictions))
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "sealed.json.gz"
    if target.exists():
        existing = load(directory)
        require(digest(frozen) == existing["seal"], "Existing review belongs to another version")
        return existing
    _, kin = kinematics(case)
    frames = geometry(case, kin, size)
    require([frames[0][0], frames[-1][0]] == base["source_pts_range"]
            and len(frames) == base["frames"], "Incomplete source clock")
    record = dict(seal=digest(frozen), geometry_hash=digest(frames), frames=frames, **frozen)
    tmp = directory / "sealed.part"
    tmp.write_bytes(gzip.compress(encode(record), compresslevel=4, mtime=0))
    tmp.replace(target)
    return record


def load(directory):
    doc = json.loads(gzip.decompress((directory / "sealed.json.gz").read_bytes()))
    frozen = {k: v for k, v in doc.items() if k not in ("seal", "geometry_hash", "frames")}
    require(digest(frozen) == doc["seal"] and digest(doc["frames"]) == doc["geometry_hash"],
            "Sealed predictions or exposure data changed")
    stat = Path(doc["source"]).stat()
    require([stat.st_size, stat.st_mtime_ns] == doc["source_stat"], "Original source changed")
    return doc


def audit_seal(doc, plan, out, predictions):
    """Verify a *pre-review* handoff without decoding video or issuing receipts."""
    require(file_hash(predictions) == doc["predictions_sha256"]
            and read(predictions)[doc["case"]["slug"]] == doc["stream"], "Wrong prediction revision")
    public = out / "blind_plan.json"
    require(list(out.iterdir()) == [public] and not public.is_symlink()
            and public.read_bytes() == encode(plan), "Unexpected public file or changed blind plan")
    # Fail closed even if a later plan writer accidentally adds a disclosure.
    require(set(plan) == {"time_base", "frame_count", "exposure_count", "layers", "cuts", "segments"}
            and all(set(s) == {"id", "start_pts", "end_pts", "pts", "timeline_pts"}
                    for s in plan["segments"]), "Unexpected blind metadata")

    def numeric(obj):
        if isinstance(obj, list):
            return all(map(numeric, obj))
        return type(obj) is int

    require(all(numeric(v) for k, v in plan.items() if k != "segments")
            and all(numeric(v) for s in plan["segments"] for v in s.values()),
            "Blind metadata must be numeric")
    ticks = [row[0] for row in doc["frames"]]
    require(sorted({p for s in plan["segments"] for p in s["pts"]}) == ticks,
            "Incomplete blind coverage")
    require(file_hash(doc["source"]) == doc["source_hash"], "Changed video digest")
    with av.open(doc["source"]) as video:
        stream = video.streams.video[0]
        tb = stream.time_base
        require([tb.numerator, tb.denominator] == doc["time_base"]
                and [stream.width, stream.height] == doc["size"], "Source clock or dimensions changed")
        # Demux in decode order. Compare the presentation timeline including
        # multiplicities, so duplicate packets cannot mask missing timestamps.
        pts = sorted(p.pts for p in video.demux(stream) if p.pts is not None
                     and ticks[0] <= p.pts <= ticks[-1])
    require(pts == ticks, "Native packet PTS missing, repeated or unexpected")
    return dict(source_sha256=doc["source_hash"], time_base=doc["time_base"],
                source_pts_range=[ticks[0], ticks[-1]], frames=len(ticks),
                exposures=plan["exposure_count"], segments=len(plan["segments"]),
                missing=0, unexpected_public_files=0)
