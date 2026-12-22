"""Orchestrate immutable-input PTZ audit passes. All outputs live under AssetStore.data."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rinkspace import ptz_storage
from rinkspace.storage import AssetStore
from .ptz_geometry import field, ground, residuals, union
from .ptz_inputs import cameras, digest, plan, read, require


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2,
                              default=lambda x: x.item()), encoding="utf-8")
    tmp.replace(path)


def signature(work, stage):
    sources = ["ptz_inputs", "ptz_geometry", "ptz_audit"]
    if stage == "pixels":
        sources.append("ptz_pixels")
    key = [work, stage, [digest(Path(__file__).with_name(s + ".py")) for s in sources]]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def outputs(stage):
    if stage == "geometry":
        return ("paths.json", "source.json", "rows.npz", "ice.npz")
    return ("pixels.npz",)


def valid_cache(work, dest, stage):
    record = dest / (stage + ".json")
    if not record.is_file():
        return False
    meta = read(record)
    if meta.get("signature") != signature(work, stage):
        return False
    return all((dest / fn).is_file() and digest(dest / fn) == meta.get("hashes", {}).get(fn)
               for fn in outputs(stage))


def registered_rows(w, f, a, c):
    """Reproject the solved locations and retain a fresh search as a separate diagnostic."""
    if not w.get("has_solved_station"):
        return residuals(f, a, c)
    current = np.flatnonzero(a["current"])
    with np.load(w["packet"]) as z:
        station, axis = z["solved_station"], z["normal"]
    require(np.array_equal(a["row"][current], np.arange(len(station))) and
            np.isfinite(station).all() and axis.shape == (len(current), 2), "station packet")
    fixed = a["fixed"][current]
    require(np.array_equal(a["station"][current[fixed]], station[fixed]), "moved crossing")
    # Radius zero freezes the abscissa without changing the measurement rank.
    # The original search window remains available to independent comparisons.
    frozen = dict(a, station=a["station"].copy(), radius=a["radius"].copy())
    frozen["station"][current] = station
    frozen["radius"][current] = 0.
    result = residuals(f, frozen, c, init=frozen["station"])
    normals = np.zeros((len(a["row"]), 2))
    normals[current] = axis
    trial = residuals(f, dict(a, normal=normals), c, init=a["station"], guard_print=True)
    result.update(restarted_err=trial["err"], restarted_s=trial["s"])
    return result


def geometry_pass(w, dest):
    f = field(w)
    c, prev, alt = cameras(w)
    a, changes = union(w, f, c)
    result = registered_rows(w, f, a, c)
    ice = ground(f, c, prev, alt, a, result, w)
    if prev is not None:
        old = residuals(f, a, prev, result["s"])
        result.update(old_err=old["err"], old_duv=old["duv"], old_s=old["s"])
    np.savez(dest / "rows.npz", **a, **result)
    np.savez(dest / "ice.npz", **ice)
    save_json(dest / "paths.json", [[key, p["label"], p["layer"]] for key, p in f.paths.items()])
    use = a["keep"] & a["current"]
    return dict(changes=changes, replacements=f.replacements, frames=len(c.pts),
                gate_rows=int(np.sum(use & a["gate_row"])), unknown=int(np.sum(use & (a["path"] < 0))),
                reseeded=int(np.sum(use & result["reseeded"])),
                unresolved=int(np.sum(use & ~np.isfinite(result["err"]))),
                ice_rows=len(ice["index"]), accepted=int(use.sum()))


def execute(work, dest, stage):
    start = time.perf_counter()
    dest.mkdir(exist_ok=True, parents=True)
    record = dest / (stage + ".json")
    key = signature(work, stage)
    if valid_cache(work, dest, stage):
        return "cached"
    if stage == "geometry":
        save_json(dest / "source.json", work)
        data = geometry_pass(work, dest)
    else:
        from .ptz_pixels import inspect_shot
        check(work, dest, "geometry")
        data = inspect_shot(work, dest)
    elapsed = round(time.perf_counter() - start, 2)
    hashes = {fn: digest(dest / fn) for fn in outputs(stage)}
    save_json(record, dict(signature=key, hashes=hashes, elapsed_s=elapsed, **data))
    return f"{elapsed}s"


def check(work, dest, stage):
    path = dest / (stage + ".json")
    require(valid_cache(work, dest, stage),
            f"missing or stale {path}, rerun --resume")


def run(args):
    root = AssetStore(Path.cwd()).data.resolve()
    out = (root / args.out).resolve()
    require(out != root and out.is_relative_to(root), "use a dedicated directory under data_root")
    require(args.workers > 0, "workers")
    tasks = plan(args.job, args.programme, args.shot)
    manifest = out / "audit.json"
    if out.exists():
        require(args.resume and manifest.is_file() and read(manifest)["job"] == digest(args.job),
                f"{out} exists; use a new directory or --resume with the original job")
    else:
        require(args.stage in ("geometry", "all"), "geometry pass required first")
        out.mkdir(parents=True)
        ptz_storage.ensure_compressed_dir(out)
        save_json(manifest, dict(job=digest(args.job), source=str(args.job.resolve())))
    items = [(w, out / w["programme"] / w["shot"]) for w in tasks]
    require(all(d.resolve().is_relative_to(out) for _, d in items), "invalid output path")
    stages = ["geometry", "pixels", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        print(stage, len(items), out, flush=True)
        if stage == "report":
            from .ptz_report import report
            for w, dest in items:
                for name in ("geometry", "pixels"):
                    check(w, dest, name)
            target = out
            if args.programme or args.shot:
                target = out / "subsets" / (args.programme or "all") / (args.shot or "all")
                target.mkdir(exist_ok=True, parents=True)
            report(target, items, args.cases)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs = {pool.submit(execute, w, d, stage): d for w, d in items}
                for i, future in enumerate(as_completed(jobs), 1):
                    print(stage, i, jobs[future].relative_to(out), future.result(), flush=True)
    return 0
