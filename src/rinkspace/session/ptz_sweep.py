"""Read-only sweep comparisons and paired hardware interventions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from . import ptz_depth as parent, ptz_identity
from .ptz_segments import signature
from ..review import ptz_sweep, ptz_depth_report, ptz_depth_model, ptz_offset_model
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import camera, digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_quality_replay import trial
from ..review.ptz_revision_page import load_file


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.depth, args.out))
    require(args.workers > 0 and src.is_relative_to(root) and out.is_relative_to(root)
            and not src.is_relative_to(out) and not out.is_relative_to(src), "separate data paths required")
    m, bind = read(src/"manifest.json"), read(src/"bindings.json")
    require(m["binding"] == digest(src/"bindings.json")
            and m["report_code"] == digest(Path(ptz_depth_report.__file__))
            and m["dependencies"]["ptz_depth_model.py"] == digest(Path(ptz_depth_model.__file__)), "depth binding")
    for name in ("runs.csv", "run_pairs.csv", "summary.json", "shots.csv", "native.csv"):
        require(digest(src/name) == m["reports"][name], "changed source "+name)
    tasks, _ = parent.setup(SimpleNamespace(spec=args.spec, offsets=Path(bind["offsets"]),
                                            out=src, resume=True, workers=args.workers))
    config = dict(depth=str(src), manifest=digest(src/"manifest.json"), labels=bind["labels"])
    jobs = []
    for task in tasks:
        w, offsets, dest, path = parent.context(task)
        for base in (offsets.parents[1], path.parents[2]):
            require(not out.is_relative_to(base) and not base.is_relative_to(out), "overlapping inputs")
        tag = w["programme"]+"/"+w["shot"]
        require((out/tag).resolve().is_relative_to(out), "unsafe shot path")
        meta = m["shots"][tag]
        require(path == Path(meta["baseline"]) and task[2]["sha256"] == meta["sha256"], "baseline changed")
        jobs.append((task, out/tag, meta, config["labels"]))
    require(jobs and len(jobs) == len(m["shots"]), "incomplete source")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "resume with identical inputs or use a new output")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return jobs, out


def context(job):
    return parent.context(job[0])


def tag(job):
    w = context(job)[0]
    return w["programme"]+"/"+w["shot"]


def baseline(job):
    w, _, _, path = context(job)
    with np.load(w["camera"]) as z:
        return trial(camera(z, w), path)


def measurements(job):
    _, src, dest, _ = context(job)
    return (load_file(dest/"depth.npz"),
            *(ptz_offset_model.read_samples(src/(k+".npz")) for k in ("ice", "wall", "offsets")))


def worker(job, stage):
    task, out, meta, labels = job
    parent.worker(task, "report")
    w, _, dest, _ = context(job)
    require(read(dest/"depth.json")["sha256"] == meta["depth"], "changed depth samples")
    token = dict(binding=digest(out.parents[1]/"bindings.json"), shot=tag(job),
                 code=signature(ptz_sweep, ptz_depth_model, ptz_offset_model))
    if not valid(out, "sweep", token):
        require(stage in ("all", "read"), "stale sweep")
        d, ice, wall, old = measurements(job)
        b = baseline(job)
        require(all(np.array_equal(b.pts, a["pts"]) for a in (d, ice, wall, old)), "native clock")
        samples = ptz_sweep.screen(field(w), b, d, ice, wall, old, labels)
        out.mkdir(exist_ok=True, parents=True)
        ptz_identity.save(out, "sweep", token, samples, readings=len(samples["samples"]))
    return read(out/"sweep.json")["readings"]


def run(args):
    cv2.setNumThreads(1)
    jobs, out = setup(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = {pool.submit(worker, j, args.stage):tag(j) for j in jobs}
        for i, future in enumerate(as_completed(work), 1):
            n = future.result()
            if i % 10 == 0 or i == len(work):
                print("sweep", i, work[future], n, flush=True)
    if args.stage != "read":
        from ..review import ptz_sweep_report
        ptz_sweep_report.publish(jobs, out, args)
    return 0
