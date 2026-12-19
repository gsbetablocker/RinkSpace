"""Read-only depth and profile diagnostics downstream of synchronous offsets."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2

from rinkspace.storage import AssetStore
from ..review import ptz_depth_samples as samples, ptz_offset_report, ptz_offset_model, ptz_quality_replay
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from . import ptz_identity, ptz_offsets as parent
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.offsets, args.out))
    require(args.workers > 0 and src.is_relative_to(root) and out.is_relative_to(root)
            and not src.is_relative_to(out) and not out.is_relative_to(src), "separate data paths required")
    m, bind = read(src/"manifest.json"), read(src/"bindings.json")
    require(m["binding"] == digest(src/"bindings.json")
            and m["report_code"] == digest(Path(ptz_offset_report.__file__)), "offset binding")
    for name in ("examples.csv", "summary.json", "materials.csv", "targets.csv"):
        require(digest(src/name) == m["reports"][name], "changed source "+name)
    tasks, _ = parent.setup(SimpleNamespace(spec=args.spec, contours=Path(bind["contours"]),
                                            out=src, resume=True, workers=args.workers))
    config = dict(offsets=str(src), manifest=digest(src/"manifest.json"), focus=bind["focus"], labels=bind["labels"])
    jobs = []
    for task in tasks:
        t, _, _, _ = task
        (_, scope, *_), folder, key, _ = t[1]
        for base in (scope, folder, Path(key["previous"]["trial"]).parent):
            require(not out.is_relative_to(base.parents[1]) and not base.parents[1].is_relative_to(out),
                    "overlapping inputs")
        tag = key["tag"]
        require((out/tag).resolve().is_relative_to(out), "unsafe shot path")
        meta = m["shots"][tag]
        require(meta["baseline"] == key["previous"]["trial"] and meta["sha256"] == key["previous"]["trial_sha256"],
                "baseline mismatch")
        jobs.append((task, out/tag, meta))
    require(jobs and len(jobs) == len(m["shots"]), "incomplete source")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "resume with identical inputs or use a new output")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return jobs, out


def context(job):
    task, dest, meta = job
    item = task[0][1][0][0]
    return item[0][0][0][0], task[1], dest, Path(meta["baseline"])


def worker(job, stage):
    task, dest, meta = job
    parent.worker(task, "report")
    w, src, _, baseline = context(job)
    tag = w["programme"]+"/"+w["shot"]
    require(task[0][1][2]["tag"] == tag and all(read(src/(name+".json"))["sha256"] == meta["products"][name]
            for name in ("ice", "wall", "offsets")), "changed native readings")
    key = dict(tag=tag, inputs=digest(dest.parents[1]/"bindings.json"),
               code=signature(samples, ptz_offset_model, ptz_quality_replay))
    if not valid(dest, "depth", key):
        require(stage != "report", "stale depth samples")
        data = samples.measure(task[0][1][0][0], src, baseline)
        dest.mkdir(exist_ok=True, parents=True)
        ptz_identity.save(dest, "depth", key, data, pairs=len(data["rail"]), area=int(data["checked"].sum()))
    marker = read(dest/"depth.json")
    return marker["pairs"], marker["area"]


def run(args):
    jobs, out = setup(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runlist = {pool.submit(worker, j, args.stage):j[0][0][1][2]["tag"] for j in jobs}
        for k, future in enumerate(as_completed(runlist), 1):
            result = future.result()
            if k % 10 == 0 or k == len(jobs) or runlist[future] in jobs[0][0][0][2]["focus"]:
                print("depth", k, runlist[future], result, flush=True)
    if args.stage != "read":
        from ..review.ptz_depth_report import publish
        cv2.setNumThreads(1)
        publish(jobs, out)
    return 0
