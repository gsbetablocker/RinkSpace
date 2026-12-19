"""One-to-one observation revisions and matched PTZ-only nonlinear refits."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path

import numpy as np

from rinkspace.storage import AssetStore
from ..review.ptz_audit import check, save_json
from ..review.ptz_geometry import residuals, rows
from ..review.ptz_inputs import checked, digest, plan, read, require
from ..review.ptz_profiles import sample_key, valid
from ..review.ptz_quality import classify_key
from .ptz_experiment import local_step
from .ptz_factors import Shot


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    settings = read(args.spec)
    require(settings["schema"] == "rinkspace.ptz-revision/1" and args.workers > 0, "revision spec")
    base = args.spec.resolve().parent
    ep, qp = base/settings["experiment"], base/settings["quality_spec"]
    experiment, quality = read(ep), read(qp)
    job = ep.parent/experiment["job"]
    require(experiment["schema"] == "rinkspace.ptz-experiment/1" and
            digest(job) == digest(qp.parent/quality["job"]), "experiment binding")
    checked(experiment["native_library"])
    event = root/"events"/read(job)["event_id"]
    audit, source, out = (p.resolve() for p in (event/experiment["audit"], event/settings["quality"], root/args.out))
    require(out != root and all(p.is_relative_to(root) for p in (audit, source, out)) and
            all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (audit, source)), "revision paths")
    require(read(source/"quality.json") == dict(spec=digest(qp), job=digest(job), audit=str(audit)) and
            read(audit/"audit.json")["job"] == digest(job), "quality binding")
    manifest = read(source/"bindings.json")
    cases = defaultdict(list)
    with (source/"continuous.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            require(r["continuous"] == "1" and r["flanked"] == "1", "unconfirmed proposal")
            if r["label"].endswith((":outer", ":middle")):
                cases[r["programme"], r["shot"]].append(r)
    here = Path(__file__).resolve()
    code = [here, here.with_name("ptz_factors.py"), here.with_name("ptz_experiment.py"),
            here.parents[1]/"core"/"gpu.py", here.parents[1]/"core"/"native.py"]
    lock = dict(settings=digest(args.spec), experiment=digest(ep), quality=digest(qp), job=digest(job),
                proposals=digest(source/"continuous.csv"), snapshots=digest(source/"bindings.json"),
                solver={p.name:digest(p) for p in code}, source=str(source), audit=str(audit))
    tasks = []
    for w in plan(job, args.programme, args.shot):
        key = w["programme"], w["shot"]
        require(all(Path(k).name == k and k not in ("", ".", "..") for k in key), "shot key")
        rel = Path(*key)
        src, qual, dest = (p/rel for p in (audit, source, out))
        require(dest.resolve().is_relative_to(out) and read(src/"source.json") == w, "source mismatch")
        info = manifest["shots"][rel.as_posix()]
        require(info["scores"] == digest(qual/"scores.json") and info["packet"] == w["packet_sha256"]
                and info["camera"] == w["camera_sha256"] and info["tb"] == w["tb"], "stale quality")
        tasks.append((w, src, qual, dest, experiment, quality, cases[key]))
    marker = out/"revision.json"
    if out.exists():
        require(args.resume and marker.exists() and read(marker) == lock, "select new output or exact --resume")
    else:
        out.mkdir(parents=True)
        save_json(marker, lock)
    return tasks, out


def verify(task, full=False):
    w, src, qual, dest, spec, quality, _ = task
    for k in ("geometry", "pixels"):
        check(w, src, k)
    require(valid(qual, "scores", classify_key(qual, quality)), "stale classification")
    if full:
        require(valid(qual, "profiles", sample_key(src, quality)), "stale profiles")


def patch_shot(shot, dest):
    """Rebuild affected curve locations. Retain the original per-row weights."""
    with np.load(dest/"changes.npz") as change:
        selected = change["row"][change["accepted"]]
    if not len(selected):
        return
    a = rows(str(dest/"packet.npz"), shot.w, shot.w["roles"], shot.f, shot.c.pts)
    require(np.array_equal(np.flatnonzero(a["keep"]), shot.idx), "active set changed")
    selected = np.sort(selected)
    j = np.searchsorted(shot.idx, selected)
    require(np.array_equal(shot.idx[j], selected) and not a["fixed"][selected].any(), "invalid edit")
    # Re-evaluate a closest station for the full rolling shutter camera.
    subset = {k: a[k][selected] for k in ("keep","row","path","frame","uv","station","fixed","radius")}
    result = residuals(shot.f, subset, shot.c)
    require(np.isfinite(result["err"]).all(), "unprojectable revision")
    for k in ("uv", "path", "station"):
        shot.a[k][j] = subset[k]
    for k in ("s", "xyz", "duv", "normal"):
        shot.a[k][j] = result[k]
    shot.pixel[j] = subset["uv"]
    shot.pid[j] = subset["path"]
    shot.used, shot.code = np.unique(shot.pid, return_inverse=True)
    require((shot.pid >= 0).all() and np.array_equal(shot.pixel[:shot.n], a["uv"][shot.idx]) and
            np.array_equal(shot.pid[:shot.n], a["path"][shot.idx]), "incomplete revision")


def fit_key(task, variant):
    w, src, qual, dest, *_ = task
    return dict(job=digest(dest.parents[1]/"revision.json"), packet=w["packet_sha256"],
                version=variant, patch=digest(dest/"repair.json") if variant == "revised" else None)


def solve(task, variant):
    w, src, qual, dest, spec, *_ = task
    key = fit_key(task, variant)
    if variant == "revised":
        from ..review.ptz_reread import check_repair
        check_repair(task)
    if valid(dest, variant, key):
        return "cached"
    shot = Shot(w, src, spec)
    if variant == "revised":
        patch_shot(shot, dest)
    # Both arms start at exactly the registered controls, without different
    # data-derived initial steps. No changes to lens, mount, readout or field.
    delta = np.zeros(shot.ng+4)
    normal = dict(rig=shot.c.rig, seed=shot.c.ctrl,
                  conditional=np.zeros((shot.motion.shape[1], len(delta)+1)))
    local_step(shot, dest, variant, delta, normal, key["patch"] or key["packet"])
    with np.load(dest/(variant+".npz")) as z:
        require(np.array_equal(z["rig"], shot.c.rig) and np.array_equal(z["pts"], shot.c.pts)
                and not z["shift"].any(), "fit changed fixed parameters")
        info = {k:z[k].item() for k in ("reason","initial","final","steps","accepted")}
    save_json(dest/(variant+".json"), dict(key=key, sha256=digest(dest/(variant+".npz")),
              rows=shot.n, tips=len(shot.tips), flow=len(shot.flow), **info))
    return [shot.n, info["reason"], info["steps"]]


def worker(task, stage):
    verify(task, stage == "repair")
    task[3].mkdir(parents=True, exist_ok=True)
    if stage == "repair":
        from ..review.ptz_reread import repair
        return repair(task)
    if stage == "report":
        from ..review.ptz_revision_report import evaluate
        return evaluate(task)
    return solve(task, "reference" if stage == "reference" else "revised")


def run(args):
    tasks, out = setup(args)
    stages = ["reference", "repair", "fit", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        print(stage, len(tasks), out, flush=True)
        workers = min(args.workers, 2) if stage in ("reference", "fit") else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            active = {pool.submit(worker, t, stage):t[3] for t in tasks}
            for i, future in enumerate(as_completed(active), 1):
                if future.exception() is not None:
                    for pending in active:
                        pending.cancel()
                print(stage, i, active[future].relative_to(out), future.result(), flush=True)
        if stage == "report":
            from ..review.ptz_revision_report import publish
            if args.programme or args.shot:
                out = out/"subsets"/(args.programme or "all")/(args.shot or "all")
            out.mkdir(exist_ok=True, parents=True)
            publish(tasks, out)
    return 0
