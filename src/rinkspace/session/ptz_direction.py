"""Direction coverage experiments around the matched PTZ replay. No registration writes."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rinkspace.storage import AssetStore
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import sample_key, valid
from ..review.ptz_revision_page import load_file
from ..review.ptz_reread import check_repair
from ..review import ptz_vertical
from . import ptz_revision
from .ptz_experiment import local_step, save_arrays
from .ptz_factors import Shot


def setup(args):
    base = AssetStore(Path.cwd()).data.resolve()
    source = (base/args.revision).resolve()
    out = (base/args.out).resolve()
    require(source.is_relative_to(base) and out.is_relative_to(base) and
            not out.is_relative_to(source) and not source.is_relative_to(out) and args.workers > 0,
            "direction roots")
    jobs, _ = ptz_revision.setup(SimpleNamespace(spec=args.spec, out=args.revision, programme=None,
                                                shot=None, resume=True, workers=args.workers))
    manifest = read(source/"manifest.json")
    require(digest(source/"spikes.csv") == manifest["tables"]["spikes"], "spike table")
    cases = defaultdict(list)
    with (source/"spikes.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["candidate"] == "revised":
                cases[r["programme"]+"/"+r["shot"]].append(r)
    tasks = []
    for task in jobs:
        w, src, qual, d, *_ = task
        key = w["programme"]+"/"+w["shot"]
        if args.scope == "spikes" and key not in cases:
            continue
        require(not any(out.is_relative_to(p.parents[1]) or p.parents[1].is_relative_to(out)
                        for p in (src, qual)), "output overlaps evidence")
        dest = out/w["programme"]/w["shot"]
        require(dest.resolve().is_relative_to(out), "direction path")
        tasks.append((task, dest, manifest["shots"][key], cases[key]))
    require(tasks, "no shots for selected scope")
    marker = out/"bindings.json"
    binding = dict(source=str(source), revision=digest(source/"revision.json"),
                   summary=digest(source/"manifest.json"), scope=args.scope)
    if out.exists():
        require(args.resume and marker.exists() and read(marker) == binding, "select fresh output or exact --resume")
    else:
        out.mkdir(parents=True)
        save_json(marker, binding)
    return tasks, out


def verify(item):
    task, dest, meta, _ = item
    w, src, qual, d, *_ = task
    ptz_revision.verify(task)
    require(valid(qual, "profiles", sample_key(src, task[5])), "profile mismatch")
    require(check_repair(task)["packet"] == meta["packet"], "revision mismatch")
    for name in ("evaluation", "revised", "reference"):
        require(digest(d/(name+".npz")) == meta[name], "stale baseline "+name)
    require(w["packet_sha256"] == meta["original_sha256"] and w["tb"] == meta["tb"], "source identity")
    dest.mkdir(parents=True, exist_ok=True)


def read_shot(item):
    task, _, _, _ = item
    w, src, qual, d, spec, *_ = task
    shot = Shot(w, src, spec)
    ptz_revision.patch_shot(shot, d)
    return shot, load_file(d/"evaluation.npz")


def edge_key(item):
    return dict(source=item[2]["evaluation"], shot=item[2]["packet"],
                reader=digest(Path(ptz_vertical.__file__)), job=digest(item[1].parents[1]/"bindings.json"))


def extract(item):
    task, dest, *_ = item
    key = edge_key(item)
    if valid(dest, "tracks", key):
        return "cached"
    shot, e = read_shot(item)
    with np.load(task[2]/"profiles.npz") as p:
        a = ptz_vertical.sample(shot, e, p["timer_on"], task[5]["timer_xyxy"])
    save_arrays(dest/"tracks.npz", **a)
    save_json(dest/"tracks.json", dict(key=key, sha256=digest(dest/"tracks.npz")))
    return int(a["accepted"].sum()), int((a["next_id"] >= 0).sum())


def worker(item, stage):
    verify(item)
    if stage == "read":
        return extract(item)
    require(valid(item[1], "tracks", edge_key(item)), "missing tracks")
    if stage == "fit":
        return fit(item)
    from ..review.ptz_direction_report import evaluate
    return evaluate(item)


def run(args):
    tasks, out = setup(args)
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        workers = min(args.workers, 2) if stage == "fit" else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            order = {pool.submit(worker, item, stage):item[1] for item in tasks}
            for j, result in enumerate(as_completed(order), 1):
                print(stage, j, order[result].relative_to(out), result.result(), flush=True)
        if stage == "report":
            from ..review.ptz_direction_report import publish
            publish(tasks, out)
    return 0


ARMS = ("edges", "soft_tips", "combined")


def adjust_tips(shot):
    """Sensitivity experiment for broad horizontal extremum transitions, never remove a row."""
    width = shot.tips[:, 8]
    ok = (shot.axis == 0) & np.isfinite(width) & (width > 6.)
    shot.weight[shot.n:][ok] *= 6./width[ok]


def extend(shot, a):
    """Insert one new rank-one measurement per accepted station, ahead of auxiliary tips."""
    ids = np.flatnonzero(a["accepted"])
    if not len(ids):
        return
    start = shot.n
    i, p = a["frame"][ids], a["path"][ids]
    require(np.array_equal(a["pts"], shot.c.pts) and (a["duplicate_distance"][ids] >= 10.).all(),
            "bad track link")
    group = p*len(shot.c.pts)+i
    _, inv, count = np.unique(group, return_inverse=True, return_counts=True)
    # Cap correlated samples to four unit-weight points on any one visible edge.
    weight = np.sqrt(np.minimum(1., 4./count[inv]))
    def join(x, y):
        return np.concatenate((x[:start], y, x[start:]))
    shot.frame = join(shot.frame, i)
    shot.pid = join(shot.pid, p)
    shot.pixel = join(shot.pixel, a["uv"][ids])
    shot.ranks = join(shot.ranks, np.ones(len(ids), np.int32))
    shot.weight = join(shot.weight, weight)
    shot.offsets = np.r_[0, np.cumsum(2*shot.ranks)].astype(np.int32)
    shot.used, shot.code = np.unique(shot.pid, return_inverse=True)
    values = dict(frame=i, path=p, uv=a["uv"][ids], s=a["station"][ids], station=a["station"][ids],
                  normal=a["normal"][ids], xyz=a["xyz"][ids], gate_row=np.zeros(len(i), bool),
                  radius=np.zeros(len(i)), fixed=np.zeros(len(i), bool), duv=a["uv"][ids]-a["base"][ids])
    for k, value in values.items():
        shot.a[k] = np.concatenate((shot.a[k], value))
    shot.n += len(ids)
    require(len(shot.weight) == len(shot.pixel) == shot.n+len(shot.tips), "extra row accounting")


def loss(value, delta):
    mag = np.abs(value)
    return np.where((delta > 0) & (mag > delta), delta*(mag-.5*delta), .5*mag**2)


def prior_cost(priors, ctrl):
    u = np.sum(ctrl.ravel()[priors["indices"]]*priors["coeffs"], axis=1)-priors["targets"]
    return loss(u*priors["weights"], priors["huber_deltas"]).sum()


def measure(gpu, shot, rows, normal):
    """Exact raw CUDA residual, then the original rank-normalized Huber objective."""
    q = gpu.evaluate_rows(rows)
    require(not q["status"].any(), "failed GPU trace")
    diff = q["values"][:, 9:11]
    rank = shot.ranks[rows]
    value = np.where(rank == 1, np.sum(diff*normal[rows], 1), np.linalg.norm(diff, axis=1))
    r = value*shot.weight[rows]
    threshold = 3.*np.sqrt(rank)
    return value, loss(r, threshold), np.minimum(1., threshold/np.maximum(abs(r), 1.e-12))


def trace(item, shot, e):
    """Replay the immutable baseline and inspect every native LM decision at the six-type alarms."""
    from .ptz_factors import temporal_priors
    task, dest, _, cases = item
    c = shot.c
    centers = np.searchsorted(c.pts, [int(r["pts"]) for r in cases])
    ids = np.flatnonzero((abs(shot.frame[:, None]-centers) <= 10).any(1))
    normals = np.vstack((shot.a["normal"], np.eye(2)[shot.axis]))
    priors = temporal_priors(c, shot.native, shot.flow)
    kind = np.r_[e["kind"], np.full(len(shot.tips), 5)]
    frame, pid = shot.frame[ids], shot.pid[ids]
    steps, states, totals = [], [], []
    shift = np.zeros(shot.ng)
    with shot.resident(c, shot.field_at(shift), shift, c, shot.a["s"], shot.a["normal"], False) as gpu:
        gpu.configure_solver(lower=np.empty(0), upper=np.empty(0), damping_metric="jacobi",
            device_budget_bytes=int(gpu.creation["free_after_alloc_bytes"]*.75), host_budget_bytes=4*1024**3)
        def snapshot(accepted):
            full = np.arange(len(shot.frame))
            z = measure(gpu, shot, full, normals)
            controls = gpu.export_state()["controls"]
            data, prior = z[1].sum(), prior_cost(priors, controls)
            states.append(np.stack([r[ids] for r in z], axis=1))
            totals.append([accepted, data, prior, data+prior])
        snapshot(True)
        def progress(record):
            r = record["summary"]
            steps.append([r["accepted"], r["old_cost"], r["trial_cost"]])
            snapshot(r["accepted"])
        info = gpu.solve(gradient_tolerance=2e-3, step_tolerance=1e-4, relative_cost_tolerance=1e-6,
                         progress=progress)
        controls = gpu.export_state()["controls"]
    with np.load(task[3]/"revised.npz") as z:
        deviation = np.max(abs(z["ctrl"]-controls))
        require(deviation < 1.e-8 and np.isclose(z["final"], info["final_cost"], rtol=1.e-8),
                "instrumented run differs from reference")
    actual = np.array(totals)[:, 3]
    expected = [r[1] for r in steps]+[info["final_cost"]]
    require(np.allclose(actual, expected, rtol=1.e-9, atol=1.e-5), "cost ledger mismatch")
    return dict(pts=c.pts, frame=frame, path=pid, kind=kind[ids], normal=normals[ids], index=ids,
                row=np.r_[shot.idx, np.full(len(shot.tips), -1)][ids], weight=shot.weight[ids],
                totals=totals, steps=steps, states=states, width=np.r_[np.full(shot.n, np.nan), shot.tips[:, 8]][ids],
                max_ctrl_error=deviation, max_cost_error=np.max(abs(actual-expected)))


def fit_key(item):
    return dict(code=digest(Path(__file__)), tracks=digest(item[1]/"tracks.json"),
                original=item[2]["revised"], source=digest(item[0][3].parents[1]/"revision.json"))


def fit(item):
    import copy
    task, dest, _, cases = item
    key = fit_key(item)
    need = [k for k in ARMS if not valid(dest, k, key)]
    replay = bool(cases) and not valid(dest, "trace", key)
    if not need and not replay:
        return "cached"
    original, e = read_shot(item)
    a = load_file(dest/"tracks.npz")
    if replay:
        save_arrays(dest/"trace.npz", **trace(item, original, e))
        save_json(dest/"trace.json", dict(key=key, sha256=digest(dest/"trace.npz")))
    results = {}
    for name in need:
        shot = copy.copy(original)
        shot.a = original.a.copy()
        shot.weight = original.weight.copy()
        if name in ("combined", "soft_tips"):
            adjust_tips(shot)
        if name in ("combined", "edges"):
            extend(shot, a)
        require(np.array_equal(original.pixel[:original.n], shot.pixel[:original.n]) and
                np.array_equal(original.weight[:original.n], shot.weight[:original.n]) and
                (shot.weight > 0).all(), "original data changed")
        delta = np.zeros(shot.ng+4)
        normal = dict(rig=shot.c.rig, seed=shot.c.ctrl,
                      conditional=np.zeros((shot.motion.shape[1], len(delta)+1)))
        local_step(shot, dest, name, delta, normal, key["tracks"])
        with np.load(dest/(name+".npz")) as z:
            require(not z["shift"].any() and np.array_equal(z["rig"], shot.c.rig), "changed rig")
            result = {k:z[k].item() for k in ("reason", "accepted", "steps", "initial", "final")}
            results[name] = result["steps"]
        save_json(dest/(name+".json"), dict(key=key, sha256=digest(dest/(name+".npz")),
                  original=original.n, added=shot.n-original.n, tips=len(shot.tips), **result))
    return results
