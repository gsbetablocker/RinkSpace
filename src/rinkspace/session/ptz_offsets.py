"""Compare material offsets without changing any registration, factor, or solver output."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_contours, ptz_contour_policy, ptz_contour_report, ptz_offset_sources as sources
from ..review.ptz_audit import save_json
from ..review.ptz_identity_page import read_rows
from ..review.ptz_inputs import read, digest, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_contours as parent, ptz_identity
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.contours, args.out))
    require(args.workers > 0 and src.is_relative_to(root) and out.is_relative_to(root)
            and not src.is_relative_to(out) and not out.is_relative_to(src), "separate data paths required")
    m, bind = read(src/"manifest.json"), read(src/"bindings.json")
    require(m["binding"] == digest(src/"bindings.json")
            and m["report_code"] == digest(Path(ptz_contour_report.__file__)), "contour binding")
    for name in ("targets.csv", "materials.csv", "edges.csv", "summary.json", "shots.csv"):
        require(digest(src/name) == m["reports"][name], "changed source "+name)
    tasks, _ = parent.setup(SimpleNamespace(spec=args.spec, lanes=Path(bind["lanes"]), focus=bind["focus"],
                                            out=src, resume=True, workers=args.workers))
    labels = sorted({v["contour"] for v in read_rows(src/"targets.csv")})
    config = dict(contours=str(src), manifest=digest(src/"manifest.json"), focus=bind["focus"], labels=labels,
                  reader=signature(sources, ptz_contours, ptz_contour_policy))
    require(len(tasks) == len(m["shots"]) and labels, "empty cohort")
    jobs = []
    for t in tasks:
        (item, scope, *_), _, key, _ = t[1]
        tag = key["tag"]
        for base in (scope, item[1], item[0][1], item[0][0][1], *item[0][0][0][1:4]):
            require(not out.is_relative_to(base.parents[1]) and not base.parents[1].is_relative_to(out),
                    "overlapping data roots")
        require((out/tag).resolve().is_relative_to(out), "shot path")
        meta = m["shots"][tag]
        require(all(meta[k] == key["previous"][k] for k in ("field", "packet", "source", "camera", "tb", "pts")),
                "material source mismatch")
        jobs.append((t, out/tag, labels, meta))
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "resume with identical inputs or use a new output")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return jobs, out


def worker(job, stage):
    cv2.setNumThreads(1)
    task, dest, labels, meta = job
    parent.verify(task)
    (item, *_), src, key, _ = task[1]
    for name, sha in meta["hashes"].items():
        require(digest(src/(name+".npz")) == sha, "changed upstream "+name)
    stamp = dict(binding=digest(dest.parents[1]/"bindings.json"), tag=key["tag"])
    if not valid(dest, "ice", stamp):
        require(stage == "read", "missing native reads")
        dest.mkdir(parents=True, exist_ok=True)
        d, scene = sources.capture(item, labels, task[3])
        if task[3]:
            old = load_file(src/"links.npz")
            with np.load(src/"profiles.npz") as a:
                require(np.array_equal(a["station"], old["station"]), "upstream stations")
                old["slot"] = a["slot"]
            sources.confirm(d, old)
        ptz_identity.save(dest, "ice", stamp, d, scene=scene, seen=int(d["sampled"].sum()),
                          groups=int(d["take"].sum()), direct=len(d.get("frame", [])))
    if stage == "read":
        r = read(dest/"ice.json")
        return r["seen"], r["groups"], r["direct"]
    return compare(job, stage)


def compare(job, stage):
    from ..review import ptz_offset_controls as wall, ptz_quality, ptz_profiles, ptz_conflicts
    task, dest, _, _ = job
    item = task[1][0][0]
    key = dict(ice=digest(dest/"ice.json"), code=signature(wall, ptz_quality, ptz_profiles, ptz_conflicts))
    if not valid(dest, "wall", key):
        require(stage == "compare", "missing board measurements")
        with np.load(dest/"ice.npz") as ice:
            want = ice["required"].any(1)
            if "frame" in ice:
                want[ice["frame"]] = True
            pts = ice["pts"]
        d = wall.capture(item[0], want)
        require(np.array_equal(pts, d["pts"]), "wall clock")
        ptz_identity.save(dest, "wall", key, d, counts=d["counts"].sum(0).tolist(), seen=int(want.sum()))
    from ..review import ptz_offset_model as model
    result = dict(wall=digest(dest/"wall.json"), code=signature(model, ptz_conflicts),
                  camera=task[1][2]["previous"]["trial_sha256"])
    if not valid(dest, "offsets", result):
        require(stage == "compare", "missing offsets")
        ice, board = (model.read_samples(dest/(name+".npz")) for name in ("ice", "wall"))
        data = model.evaluate(item[0][0][0][0], Path(task[1][2]["previous"]["trial"]), ice, board)
        ptz_identity.save(dest, "offsets", result, data, fitted=int(data["fit"][:, -1].sum()))
    return read(dest/"wall.json")["seen"], read(dest/"offsets.json")["fitted"]


def run(args):
    jobs, out = setup(args)
    for stage in (("read", "compare", "report") if args.stage == "all" else (args.stage,)):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            seq = {pool.submit(worker, j, stage):j[0][1][2]["tag"] for j in jobs}
            for i, future in enumerate(as_completed(seq), 1):
                result = future.result()
                if i % 10 == 0 or i == len(jobs) or seq[future] in jobs[0][0][2]["focus"]:
                    print(stage, i, seq[future], result, flush=True)
        if stage == "report":
            from ..review.ptz_offset_report import publish
            publish(jobs, out)
    return 0
