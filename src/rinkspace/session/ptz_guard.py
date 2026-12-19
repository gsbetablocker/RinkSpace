"""Constrained PTZ experiment and whole-shot regression review. No camera promotion."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_border, ptz_direction_report
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_direction as parent
from .ptz_experiment import save_arrays


def setup(args):
    base = AssetStore(Path.cwd()).data.resolve()
    direction, out = ((base/p).resolve() for p in (args.direction, args.out))
    require(direction.is_relative_to(base) and out.is_relative_to(base)
            and (direction/"manifest.json").is_file() and (direction/"bindings.json").is_file()
            and args.workers > 0, "expected the complete direction replay")
    revision = Path(read(direction/"bindings.json")["source"]).resolve()
    require(revision.is_relative_to(base) and (revision/"manifest.json").is_file(), "revision directory")
    tasks, _ = parent.setup(SimpleNamespace(revision=revision, out=direction, spec=args.spec,
                                           scope="all", workers=args.workers, resume=True))
    manifest = read(direction/"manifest.json")
    require(len(manifest["shots"]) == len(tasks), "incomplete direction replay")
    binding = dict(direction=str(direction), parent=digest(direction/"manifest.json"),
                   spec=digest(args.spec), source=digest(direction/"bindings.json"))
    items = []
    for item in tasks:
        task, d, meta, _ = item
        w, src, qual, *_ = task
        key = d.relative_to(direction).as_posix()
        stamp = manifest["shots"][key]
        require(Path(stamp["directory"]) == d and stamp["source_time_base"] == w["tb"]
                and stamp["revision"] == meta, "shot binding "+key)
        require(not any(out.is_relative_to(p) or p.is_relative_to(out)
                        for p in (direction, revision, src.parents[1], qual.parents[1]))
                and (out/key).resolve().is_relative_to(out), "output overlaps source")
        items.append((item, out/key, stamp["hashes"]))
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == binding,
                "choose a new output or resume matching work")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", binding)
    return items, out


def verify(job):
    item, dest, hashes = job
    d = item[1]
    parent.verify(item)
    for name, key in (("tracks", parent.edge_key(item)), ("edges", parent.fit_key(item))):
        require(valid(d, name, key) and read(d/(name+".json"))["sha256"] == hashes[name], "stale "+name)
    info = read(d/"comparison.json")
    folder = Path(ptz_direction_report.__file__).parent
    require(info["sha256"] == hashes["comparison"] == digest(d/"comparison.npz")
            and info["key"]["arms"]["edges"] == digest(d/"edges.json")
            and all(digest(folder/name) == sha for name, sha in info["key"]["code"].items()), "comparison")
    dest.mkdir(exist_ok=True, parents=True)


def border_key(job):
    return dict(parent=job[2]["tracks"], context=digest(job[1].parents[1]/"bindings.json"),
                reader=digest(Path(ptz_border.__file__)))


def fit_key(job):
    from . import ptz_limits
    return dict(border=digest(job[1]/"border.json"), code=digest(Path(ptz_limits.__file__)),
                source=job[2]["edges"], session=digest(Path(__file__)))


def extract(job, key):
    item, dest, _ = job
    shot, e = parent.read_shot(item)
    a = load_file(item[1]/"tracks.npz")
    with np.load(item[0][2]/"profiles.npz") as z:
        b = ptz_border.sample(shot, a, e, z["timer_on"], item[0][5]["timer_xyxy"])
    save_arrays(dest/"border.npz", **b)
    save_json(dest/"border.json", dict(key=key, sha256=digest(dest/"border.npz")))
    return len(b["frame"]), int(b["accepted"].sum())


def worker(job, stage):
    cv2.setNumThreads(1)
    verify(job)
    dest = job[1]
    key = border_key(job)
    if not valid(dest, "border", key):
        require(stage == "read", "missing border readings")
        return extract(job, key)
    if stage == "read":
        return "cached"
    key = fit_key(job)
    if not valid(dest, "guarded", key):
        require(stage == "fit", "missing constrained fit")
        from .ptz_limits import fit
        return fit(job, key)
    if stage == "fit":
        return "cached"
    from ..review.ptz_guard_report import evaluate
    return evaluate(job)


def run(args):
    tasks, out = setup(args)
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        workers = min(args.workers, 2) if stage == "fit" else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, job, stage):job[1] for job in tasks}
            for i, future in enumerate(as_completed(futures), 1):
                print(stage, i, futures[future].relative_to(out), future.result(), flush=True)
        if stage == "report":
            from ..review.ptz_guard_report import publish
            publish(tasks, out)
    return 0
