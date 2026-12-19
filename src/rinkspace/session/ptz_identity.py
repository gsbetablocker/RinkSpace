"""Separate observation overlays and matched PTZ trials on the boundary review population."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_guard_report, ptz_identity_sources
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_guard
from .ptz_experiment import save_arrays


def setup(args):
    base = AssetStore(Path.cwd()).data.resolve()
    guard, out = ((base/p).resolve() for p in (args.guard, args.out))
    require(guard.is_relative_to(base) and out.is_relative_to(base)
            and not (out.is_relative_to(guard) or guard.is_relative_to(out)), "guard and output paths")
    manifest = read(guard/"manifest.json")
    policy = read(args.policy)
    require(policy["schema"] == "rinkspace.ptz-identity/1" and manifest["binding"] == digest(guard/"bindings.json")
            and digest(guard/"visibility.csv") == manifest["reports"]["visibility.csv"], "guard binding")
    direction = Path(read(guard/"bindings.json")["direction"])
    jobs, _ = ptz_guard.setup(SimpleNamespace(spec=args.spec, direction=direction, out=guard,
                                              resume=True, workers=args.workers))
    require(len(jobs) == len(manifest["shots"]), "missing guard shots")
    back = defaultdict(list)
    with (guard/"visibility.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            require(all(float(row[k]) < -1.e-6 for k in ptz_guard_report.NAMES), "ambiguous visibility")
            back[row["programme"]+"/"+row["shot"]].append(row)
    binding = dict(guard=str(guard), manifest=digest(guard/"manifest.json"),
                   spec=digest(args.spec), policy=digest(args.policy))
    items = []
    for job in jobs:
        task = job[0][0]
        w = task[0]
        tag = job[1].relative_to(guard).as_posix()
        stamp = manifest["shots"][tag]
        require(stamp["tb"] == w["tb"] and stamp["camera"] == w["camera_sha256"]
                and stamp["source"] == w["source_sha256"] and stamp["field"] == w["field"]
                and stamp["parent"] == job[2] and w["field"] in policy["fields"], "shot mismatch "+tag)
        for root in [direction, *(p.parents[1] for p in task[1:4])]:
            require(not (root.is_relative_to(out) or out.is_relative_to(root)), "output overlaps inputs")
        require((out/tag).resolve().is_relative_to(out), "invalid output directory")
        key = dict(binding=binding, tag=tag, stamp=stamp, reader=digest(Path(ptz_identity_sources.__file__)))
        items.append((job, out/tag, key, policy, back.pop(tag, [])))
    require(not back, "unmatched visibility")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == binding,
                "resume matching work or choose fresh output")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", binding)
    return items, out


def verify(item):
    job, dest, key, *_ = item
    ptz_guard.verify(job)
    d = job[1]
    for name, sha in key["stamp"]["hashes"].items():
        if name == "replay":
            token = ptz_guard_report.replay_key(job)
        elif name == "border":
            token = ptz_guard.border_key(job)
        else:
            token = ptz_guard.fit_key(job)
        require(valid(d, name, token) and read(d/(name+".json"))["sha256"] == sha, "stale guard "+name)
    dest.mkdir(parents=True, exist_ok=True)


def save(dest, name, key, data, **meta):
    path = dest/(name+".npz")
    save_arrays(path, **data)
    save_json(path.with_suffix(".json"), dict(key=key, sha256=digest(path), **meta))


def worker(item, stage):
    job, dest, key, policy, back = item
    cv2.setNumThreads(1)
    verify(item)
    if not valid(dest, "materials", key):
        require(stage == "read", "missing material observations")
        d = ptz_identity_sources.read_materials(job, policy, back)
        save(dest, "materials", key, d)
        return len(d["row"]), int(d["seen"].all(1).sum())
    if stage == "read":
        return "cached"
    return process(item, stage)


def run(args):
    items, out = setup(args)
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        workers = min(args.workers, 2) if stage == "fit" else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, it, stage):it[1] for it in items}
            for i, future in enumerate(as_completed(futures), 1):
                print(stage, i, futures[future].relative_to(out), future.result(), flush=True)
        if stage == "report":
            from ..review.ptz_identity_report import publish
            publish(items, out)
    return 0


def overlay(shot, e, changes, sensitivity=False):
    """Apply at most one replacement per active row. Retain original guard checks on soft rows."""
    from ..review.ptz_geometry import residuals
    a = shot.a
    idx = changes["index"]
    require(np.array_equal(shot.idx, e["row"]) and np.array_equal(e["pts"], shot.c.pts)
            and np.array_equal(shot.idx[idx], changes["row"]) and len(np.unique(idx)) == len(idx)
            and np.array_equal(shot.c.pts[shot.frame[idx]], changes["pts"])
            and np.array_equal(shot.pid[idx], changes["path"])
            and np.array_equal(shot.pixel[idx], changes["original"])
            and np.array_equal(shot.weight[idx], changes["weight"]), "change input mismatch")
    replace = changes["action"] == "replace"
    scale = changes["scale"].copy()
    locked = changes["locked"]
    require(not (locked & ((scale != 1) | replace)).any() and (scale > 0).all() and (scale <= 1).all(),
            "locked correspondence or weight")
    if sensitivity:
        # Independent diagnostic only. Keep their original UV, path, and station.
        scale[locked & changes["disputed"]] = .05
    shot.weight[idx] *= scale
    ii = idx[replace]
    if len(ii):
        require(not a["fixed"][ii].any() and np.isinf(a["radius"][ii]).all(), "bounded revision")
        for dest, key in (("uv", "uv"), ("path", "target"), ("station", "station")):
            a[dest][ii] = changes[key][replace]
        values = {k:a[k][ii] for k in ("path", "frame", "fixed", "radius", "station", "uv")}
        result = residuals(shot.f, dict(values, row=shot.idx[ii], keep=np.ones(len(ii), bool)), shot.c)
        require(np.isfinite(result["err"]).all() and (abs(result["err"]) <= 6.01).all(), "invalid station")
        for k in ("s", "xyz", "normal", "duv"):
            a[k][ii] = result[k]
        shot.pixel[ii] = a["uv"][ii]
        shot.pid[ii] = a["path"][ii]
        shot.used, shot.code = np.unique(shot.pid, return_inverse=True)
        for k in ("uv", "normal", "path"):
            e[k][ii] = a[k][ii]
        e["kind"][ii] = np.where(changes["reason"][replace] == "stroke", 5, 1)
    require((shot.weight > 0).all() and np.array_equal(shot.pid[:shot.n], e["path"])
            and np.array_equal(shot.pixel[:shot.n], a["uv"]), "lost original rows")


def solve(item, name, change, key):
    from .ptz_direction import extend, read_shot
    from .ptz_experiment import local_step
    from . import ptz_limits
    job, dest, *_ = item
    parent, guard, _ = job
    shot, e = read_shot(parent)
    overlay(shot, e, change, name == "sensitivity")
    n, weight = shot.n, shot.weight.copy()
    extend(shot, load_file(parent[1]/"tracks.npz"))
    edges = shot.n-n
    extend(shot, load_file(guard/"border.npz"))
    extra = shot.n-edges-n
    require(np.array_equal(weight, np.r_[shot.weight[:n], shot.weight[shot.n:]]) and
            (shot.weight > 0).all(), "lost factors")
    if name == "free":
        delta = np.zeros(shot.ng+4)
        normals = dict(rig=shot.c.rig, seed=shot.c.ctrl,
                       conditional=np.zeros((shot.motion.shape[1], len(delta)+1)))
        local_step(shot, dest, name, delta, normals, key["change"])
        save_json(dest/"free.json", dict(key=key, sha256=digest(dest/"free.npz")))
        return
    result = ptz_limits.solve(shot, e)
    if name == "limited":
        with np.load(dest/"free.npz") as f:
            require(np.isclose(result["initial"], f["initial"], rtol=1.e-9), "different initial objectives")
    save(dest, name, key, result, rows=n, edges=edges, extra=extra, tips=len(shot.tips))


def process(item, stage):
    from ..review import ptz_identity_policy
    from . import ptz_limits, ptz_direction, ptz_experiment
    job, dest, *_ = item
    key = dict(materials=digest(dest/"materials.json"), decision=digest(Path(ptz_identity_policy.__file__)))
    if not valid(dest, "change", key):
        require(stage == "fit", "missing identity decisions")
        shot, e = ptz_direction.read_shot(job[0])
        change = ptz_identity_policy.decide(shot, e, load_file(dest/"materials.npz"))
        save(dest, "change", key, change)
        del shot, e
    else:
        change = load_file(dest/"change.npz")
    main = int((change["action"] != "keep").sum())
    shadow = int((change["locked"] & change["disputed"]).sum())
    key = dict(change=digest(dest/"change.json"), code={Path(m.__file__).name:digest(Path(m.__file__))
               for m in (ptz_limits, ptz_direction, ptz_experiment)}, session=digest(Path(__file__)))
    names = (["free", "limited"] if main else [])+(["sensitivity"] if shadow else [])
    for name in names:
        token = dict(key, arm=name)
        if not valid(dest, name, token):
            require(stage == "fit", "missing fit "+name)
            solve(item, name, change, token)
    if stage == "fit":
        return main, shadow
    from ..review.ptz_identity_report import evaluate
    return evaluate(item, change, names)
