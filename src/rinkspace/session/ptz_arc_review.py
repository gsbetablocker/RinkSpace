"""Provenance-scoped historical arc review, whole-shot trials and replay."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_arc_sources as sources, ptz_identity_report as baseline, ptz_ice_segments
from ..review import ptz_profiles, ptz_quality, ptz_segment_report
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_identity as parent, ptz_segments as previous
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.segments, args.out))
    require(src.is_relative_to(root) and out.is_relative_to(root) and not out.is_relative_to(src)
            and not src.is_relative_to(out) and args.workers > 0, "separate roots required")
    spec = read(args.spec)
    event = args.spec.parent
    require(spec["schema"] == "rinkspace.ptz-arc-review/1", "review config")
    binding, manifest = read(src/"bindings.json"), read(src/"manifest.json")
    require(manifest["binding"] == digest(src/"bindings.json")
            and manifest["report_code"] == digest(Path(ptz_segment_report.__file__)), "segment run mismatch")
    for name in ("summary.json", "peaks.csv", "matched_alerts.csv", "original_alerts.csv", "shots.csv"):
        require(manifest["reports"][name] == digest(src/name), "mismatched baseline "+name)
    tasks, _ = previous.setup(SimpleNamespace(spec=event/spec["revision"], policy=event/spec["policy"],
                                identity=Path(binding["identity"]), out=src, resume=True, workers=args.workers))
    require(len(tasks) == len(manifest["shots"]), "missing segment results")
    files, edits, cases = sources.checks(event, spec)
    config = dict(segments=str(src), manifest=digest(src/"manifest.json"), spec=digest(args.spec), feedback=files)
    result = []
    for task in tasks:
        item, prev, token, _ = task
        job, path, key, *_ = item
        tag, w = key["tag"], job[0][0][0]
        meta = manifest["shots"][tag]
        require(meta["source"] == w["source_sha256"] and meta["keep_camera"] == w["camera_sha256"]
                and meta["field"] == w["field"] and meta["tb"] == w["tb"], "shot binding "+tag)
        for base in (path, job[1], job[0][1], *job[0][0][1:4]):
            folder = base.parents[1]
            require(not out.is_relative_to(folder) and not folder.is_relative_to(out), "overlap with source")
        require((out/tag).resolve().is_relative_to(out), "invalid shot folder")
        history = event/"programmes"/w["programme"]/spec["producer"]["programme_record"]
        details = dict(file=str(history), sha=digest(history) if history.is_file() else None)
        data = dict(tag=tag, input=token["files"], previous=meta, origin=details,
                    code=signature(sources, ptz_ice_segments, ptz_profiles, ptz_quality))
        result.append((task, out/tag, data, spec, edits, cases))
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "resume matching inputs or choose a fresh path")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return result, out


def control(task):
    item, folder, *_ = task[0]
    return item[1] if task[2]["previous"]["reused"] else folder


def worker(task, stage):
    prior, dest, key, spec, edits, cases = task
    cv2.setNumThreads(1)
    previous.verify(prior)
    item, folder, *_ = prior
    job, path, *_ = item
    meta = key["previous"]
    for name, sha in meta["hashes"].items():
        require(digest(folder/(name+".npz")) == sha, "changed segment output "+name)
    require(digest(Path(meta["limited"])) == meta["limited_sha256"], "wrong prior camera")
    if not meta["reused"]:
        require(valid(folder, "replay", baseline.replay_key(folder, ["free", "limited"])), "invalid prior replay")
    additional(task, stage)
    if not valid(dest, "profiles", key):
        d, u = load_file(path/"materials.npz"), load_file(control(task)/"change.npz")
        ids = sources.select(d, u, spec)
        if not len(ids):
            return None
        require(stage == "read", "missing exposure profiles")
        record = key["origin"]
        require(record["sha"] and record["sha"] == digest(Path(record["file"])), "missing historical registration")
        w, src = job[0][0][:2]
        source = sources.audit(w, read(src/"paths.json"), d, u, ids, spec, edits, cases, read(Path(record["file"])))
        data = sources.capture(item, spec, source)
        dest.mkdir(parents=True, exist_ok=True)
        parent.save(dest, "profiles", key, data, rows=len(ids))
        return len(ids), int(source["auto"].sum()), int(data["sampled"].sum())
    if stage == "read":
        return "cached"
    return process(task, stage)


def run(args):
    tasks, out = setup(args)
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        workers = min(2, args.workers) if stage == "fit" else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(worker, t, stage):t[2]["tag"] for t in tasks}
            for j in as_completed(jobs):
                status = j.result()
                if status is not None:
                    print(stage, jobs[j], status, flush=True)
        if stage == "report":
            from ..review.ptz_arc_report import report
            report(tasks, out)
    return 0


def process(task, stage):
    from ..review import ptz_arc_policy, ptz_segment_links, ptz_mounts, ptz_geometry, ptz_identity_policy
    from . import ptz_limits, ptz_direction, ptz_experiment
    prior, dest, *_ = task
    item = prior[0]
    token = dict(profiles=digest(dest/"profiles.json"),
                 code=signature(ptz_arc_policy, ptz_segment_links, ptz_mounts, ptz_identity_policy, ptz_geometry, parent))
    if not valid(dest, "links", token) or not valid(dest, "change", dict(links=digest(dest/"links.json"))):
        require(stage == "fit", "missing arc review")
        change, links = ptz_arc_policy.decide(task)
        parent.save(dest, "links", token, links)
        parent.save(dest, "change", dict(links=digest(dest/"links.json")), change)
    else:
        links, change = load_file(dest/"links.npz"), load_file(dest/"change.npz")
    total = int((links["action"] == "replace").sum())
    if not total:
        return "reuse"
    trial = (item[0], dest, *item[2:])
    names = ["free", "limited"]
    for name in names:
        key = dict(change=digest(dest/"change.json"), arm=name,
                   code=signature(parent, ptz_limits, ptz_direction, ptz_experiment))
        if not valid(dest, name, key):
            require(stage == "fit", "missing fit "+name)
            parent.solve(trial, name, change, key)
    if stage == "fit":
        return total, int(links["repeated"].sum())
    return baseline.evaluate(trial, change, names)


def additional(task, stage):
    """Follow explicit conflicts discovered later by the segment pass, as a separate experiment."""
    prior, dest, key, spec, edits, cases = task
    if not prior[3]:
        return
    item, folder = prior[:2]
    job, src = item[:2]
    data = load_file(folder/"links.npz")
    index = data["rows"][(data["decision"] == "stripe") & (data["reason"] == "protected")]
    if not len(index):
        return
    d, u = load_file(src/"materials.npz"), load_file(control(task)/"change.npz")
    ids = index[(d["material"][index] == spec["producer"]["material"]) & ~u["disputed"][index]]
    if not len(ids):
        return
    sub = dest/"additional"
    token = dict(key, subset="segment_only", ids=ids.tolist())
    if not valid(sub, "profiles", token):
        require(stage == "read", "missing additional exposure profiles")
        record = key["origin"]
        require(record["sha"] and record["sha"] == digest(Path(record["file"])), "missing history")
        w, directory = job[0][0][:2]
        source = sources.audit(w, read(directory/"paths.json"), d, u, ids, spec, edits, cases, read(Path(record["file"])))
        batch = sources.capture(item, spec, source)
        sub.mkdir(parents=True, exist_ok=True)
        parent.save(sub, "profiles", token, batch, rows=len(ids))
    if stage != "read":
        process((prior, sub, token, spec, edits, cases), stage)
