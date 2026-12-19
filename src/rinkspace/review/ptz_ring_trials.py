"""Screen shared paint and optical hypotheses on a frozen, zero-holdout run."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import LinearConstraint, lsq_linear, minimize

from ..session import ptz_bundle as bundle
from ..session.ptz_reconstruct import prepare
from .ptz_audit import save_json
from .ptz_geometry import field, batches
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_ring_audit import selected, audit_root, record_shot
from .ptz_ring_model import float_rows, subset
from .ptz_visual_check import house_policy


LENS = ("cx", "cx_zoom", "k1", "k1_zoom")
MODELS = ("centre", "radius", "lens", "local_arcs", "joint")


def optics(c, metres, coeff):
    """One physical increment per installation, with no per-clip PTZ correction."""
    names = bundle.PARAMS + bundle.HEAD_PARAMS
    units = bundle.head_scales(metres)
    delta = np.zeros_like(units)
    for k, v in zip(LENS, coeff):
        i = names.index(k)
        delta[i] = units[i]*v
    require(len(c.rig) in (43, 57), "unsupported head for lens trial")
    # Preserve the stored low-zoom correction and its original transition range.
    return replace(c, rig=np.r_[bundle.mount(c.rig[:43], delta), c.rig[43:]])


def projected(c, f, ids, xyz, *, jac=False):
    q = c.project(f.core, ids, xyz, jac=jac)
    require(not q["status"].any() and np.isfinite(q["uv"]).all(), "projection outside camera")
    return q


def extrema(c, f, key, frames, delta):
    """Re-find both extrema after moving the paint or lens, including scan time."""
    xyz = f.exact(key, np.arange(64)/64.)
    centre = np.array(f.paths[key]["parameters"][:2])
    def changed(p):
        r = p[:, :2]-centre
        u = r/np.linalg.norm(r, axis=1)[:, None]
        p[:, :2] += delta[:2]+delta[2]*u
        return p, u
    samples, _ = changed(xyz.copy())
    x = projected(c, f, np.repeat(frames, 64), np.tile(samples, (len(frames), 1)))["uv"][:, 0].reshape(-1, 64)
    i = np.repeat(np.arange(len(x)), 2)
    j = np.stack([x.argmin(1), x.argmax(1)], 1).ravel()
    lo, mid, hi = [x[i, (j+d) % 64] for d in (-1, 0, 1)]
    s = (j+.5*(hi-lo)/(2*mid-lo-hi)) % 64 / 64.
    return changed(f.exact(key, s).copy())


def responses(task):
    path, tag, name, dest, run = task
    w = prepare(path, tag, name)
    f = field(w)
    f.core.motion_projection_threads = 1
    folder = dest/run["programme"]
    rows = [r for r in float_rows(folder/"readings.csv") if "pair_dx" in r]
    groups = subset(rows, "shot", "path")
    houses = set(house_policy(w)[0])
    normal = defaultdict(lambda: np.zeros((5, 5)))
    guards = defaultdict(list)
    counts = Counter()
    for k, mount, c, *_ in selected(w):
        # Invert the experiment. Estimate the same two centre and two radius
        # parameters from original local normals alone and predict both ends.
        a, orig, station = packet(w, f, k, c)
        for ii in batches(a):
            key = f.keys[a["path"][ii[0]]]
            house, _, part = f.paths[key]["label"].partition(":")
            if house not in houses or part not in ("inner", "outer", "middle"):
                continue
            require(not a["fixed"][ii].any() and f.paths[key]["kind"]==1, "expected local arc normals")
            xyz, tangent = f.at(key, station[ii])
            q = projected(c, f, a["frame"][ii], xyz, jac=True)
            derivative = np.einsum("nij,nj->ni", q["jacobian_xyz"], tangent)
            n = np.c_[-derivative[:,1], derivative[:,0]]/np.linalg.norm(derivative, axis=1)[:,None]
            J = np.einsum("ni,nij->nj", n, q["jacobian_xyz"][:, :, :2])/(1000*w["metres"])
            radial = xyz[:, :2]-f.paths[key]["parameters"][:2]
            radial /= np.linalg.norm(radial, axis=1)[:, None]
            R = (J*radial).sum(1)
            M = np.column_stack([J, R*(part=="inner"), R*(part=="outer"), orig[ii]])
            normal[house] += M.T @ (M/np.hypot(1., orig[ii]/2.)[:, None])
            guards[house].append(M[abs(orig[ii]) < 2.])
            counts[house] += len(ii)
        for (shot, pid), records in groups.items():
            if shot != k:
                continue
            idx = np.array([r["frame"] for r in records])
            ids = np.repeat(idx, 2)
            xyz, radial = extrema(c, f, f.keys[pid], idx, np.zeros(3))
            q = projected(c, f, ids, xyz, jac=True)
            J = q["jacobian_xyz"][:, 0, :2]/(1000*w["metres"])
            R = np.sum(J*radial, axis=1)
            optical = []
            for unit in np.eye(len(LENS)):
                def x(u):
                    return projected(optics(c, w["metres"], u), f, ids, xyz)["uv"][:, 0]
                optical.append((x(unit*.01)-x(-unit*.01))/.02)
            table = np.column_stack([J, R, *optical]).reshape(len(idx), 2, -1)
            for r, values in zip(records, table):
                r["J"] = values
    require(all("J" in r for r in rows), "incomplete response")
    return rows, dict(normal), counts, {h:np.vstack(v) for h,v in guards.items()}


def design_matrix(rows, model):
    """Each programme, mount and material has bounded mass. Use both ends separately."""
    design, target, weights = [], [], []
    counts = Counter((r["programme"], r["mount"], r["material"]) for r in rows)
    for r in rows:
        label = r["material"].split(":")[-1]
        J = r["J"]
        if model == "lens":
            A = J[:, 3:]
        elif model == "centre":
            A = J[:, :2]
        else:
            A = np.column_stack([J[:, :2], J[:, 2]*(label == "inner"), J[:, 2]*(label == "outer")])
        design.extend(A)
        target.extend(r["pair_dx"]+np.array([-.5, .5])*r["pair_width"])
        weights.extend([1./max(8, counts[r["programme"], r["mount"], r["material"]])]*2)
    return np.array(design), np.array(target), np.array(weights)


def solve(rows, model):
    X, y, weight = design_matrix(rows, model)
    scales = np.ones(4) if model == "lens" else np.array([100., 100., 65., 65.])[:X.shape[1]]
    X = X*scales
    value = np.zeros(len(scales))
    for _ in range(8):
        w = np.sqrt(weight/np.hypot(1., (X@value-y)/4.))
        value = lsq_linear(np.vstack([w[:, None]*X, np.eye(len(value))]),
                           np.r_[w*y, np.zeros(len(value))], bounds=(-1., 1.)).x
    return dict(parameters=(value*scales).tolist(), pairs=len(rows),
                rank=int(np.linalg.matrix_rank(X)), limited=bool(np.max(abs(value)) > .999),
                programmes=len({r["programme"] for r in rows}), mounts=len({r["mount"] for r in rows}))


def models(rows):
    for r in rows:
        r["house"] = r["material"].split(":")[0]
    return {m: {key[0]:solve(g, m) for key,g in subset(rows, "mount" if m=="lens" else "house").items()}
            for m in ("centre","radius","lens")}


def local_solution(parts):
    normal, total, seen = defaultdict(lambda: np.zeros((5, 5))), Counter(), Counter()
    for _, matrices, counts, _ in parts:
        for key, matrix in matrices.items():
            normal[key] += matrix
            seen[key] += 1
        total.update(counts)
    result = {}
    for key, M in normal.items():
        scale = np.array([100., 100., 65., 65., 1.])
        H = M*scale[:,None]*scale[None,:]
        q = np.linalg.cholesky(H+np.eye(5)).T
        fit = lsq_linear(q[:, :4], q[:, 4], bounds=(-1., 1.))
        require(fit.success, "local arc fit")
        result[key] = dict(parameters=(fit.x*scale[:4]).tolist(), observations=total[key],
                           programmes=seen[key], rank=int(np.linalg.matrix_rank(H[:4,:4])),
                           limited=bool(np.max(abs(fit.x)) > .999))
    return result


def bounded_fit(M, guards):
    """Four shared parameters. Add violated linear constraints until all stations pass."""
    scale = np.array([100., 100., 65., 65.])
    H = M[:4, :4]*scale[:,None]*scale[None,:]+1.e-6*np.eye(4)
    g = scale*M[:4,4]
    # Leave a small allowance for second-order motion. The actual acceptance
    # check below uses the exact nonlinear camera and the original 4 px.
    X, y = guards[:, :4]*scale, guards[:, 4]
    active = []
    value = np.zeros(4)
    while True:
        constraints = []
        if active:
            constraints = [LinearConstraint(X[active], y[active]-3.8, y[active]+3.8)]
        fit = minimize(lambda v: (.5*v@H@v-g@v, H@v-g), value, jac=True, method="SLSQP",
                       bounds=[(-1.,1.)]*4, constraints=constraints, options={"ftol":1.e-10})
        require(fit.success, "joint trial failed: "+fit.message)
        value = fit.x
        errors = abs(X@value-y)
        if not len(errors) or errors.max() <= 3.800001:
            return value*scale, len(active)
        i = int(np.argmax(errors))
        require(i not in active, "inconsistent active set")
        active.append(i)


def joint_solution(parts, rows):
    result = {}
    for (name,), samples in subset(rows, "house").items():
        local = [p[1][name] for p in parts if name in p[1]]
        if not local:
            continue
        G = np.vstack([p[3][name] for p in parts if name in p[3]])
        X, y, w = design_matrix(samples, "radius")
        T = np.column_stack([X,y])
        B = T.T @ (T*(w/np.hypot(1., y/4.))[:,None])
        A = np.sum(local, axis=0)
        # Compare fractional reductions in the two original error budgets.
        M = A/max(A[4,4], 1.e-9)+B/max(B[4,4], 1.e-9)
        delta, cuts = bounded_fit(M, G)
        result[name] = dict(parameters=delta.tolist(), pairs=len(samples), protected=len(G),
                            constraints=cuts, programmes=len(local))
    return result


def displacement(model, fits, name, metres):
    house, _, label = name.partition(":")
    if model == "lens" or house not in fits[model]:
        return np.zeros(3)
    values = fits[model][house]["parameters"]
    radius = values[2 if label=="inner" else 3] if model!="centre" and label in ("inner", "outer") else 0.
    return np.array([*values[:2], radius])/(1000*metres)


def screen(f, c, mount, metres, fits, group):
    """Exact nonlinear movement of each end, on the original camera clock."""
    for (pid,), rows in subset(group, "path").items():
        key = f.keys[pid]
        idx = np.array([r["frame"] for r in rows])
        ids = np.repeat(idx, 2)
        def ends(cam, delta):
            xyz, _ = extrema(cam, f, key, idx, delta)
            return projected(cam, f, ids, xyz)["uv"][:, 0].reshape(-1, 2)
        base = ends(c, np.zeros(3))
        for model in MODELS:
            cam = optics(c, metres, fits["lens"][mount]["parameters"]) if model=="lens" and mount in fits["lens"] else c
            delta = displacement(model, fits, rows[0]["material"], metres)
            shift = ends(cam, delta)-base
            for r, (left, right) in zip(rows, shift):
                r[model+"_dx"] = .5*(left+right)
                r[model+"_width"] = right-left


def measure_error(cam, f, a, ii, xyz, tangent):
    q = projected(cam, f, a["frame"][ii], xyz, jac=True)
    d = np.einsum("nij,nj->ni", q["jacobian_xyz"], tangent)
    n = np.c_[-d[:, 1], d[:, 0]]/np.linalg.norm(d, axis=1)[:, None]
    diff = a["uv"][ii]-q["uv"]
    return np.where(a["fixed"][ii], np.linalg.norm(diff, axis=1), (diff*n).sum(1))


def packet(w, f, k, c):
    folder = w["out"]/"automatic"
    sel = read(folder/(k+".json"))["selected"]
    packet = w["out"]/(k+"_final_data.npz")
    with np.load(folder/sel/(k+".npz")) as z:
        require(digest(packet) == str(z["data_sha256"]), "stale source packet")
        orig, station = z["err"], z["station"]
    with np.load(packet) as z:
        require(np.array_equal(c.pts[z["frame"]], z["pts"]) and (z["weight"]>0.).all()
                and z["keep"].all() and str(z["source_sha256"]) == w["source_sha256"]
                and str(z["field_sha256"]) == w["field"], "missing observation")
        a = {key:z[key] for key in ("frame","keep","path","uv","fixed")}
    return a, orig, station


def replay(w, f, k, mount, c, fits):
    """Score every original station. Compare measured normals, not sliding along the paint."""
    a, orig, station = packet(w, f, k, c)
    lens = optics(c, w["metres"], fits["lens"][mount]["parameters"]) if mount in fits["lens"] else c
    effect = {m:orig.copy() for m in MODELS}
    scope = np.full(len(orig), "other", dtype="U64")
    seen = np.zeros(len(orig), bool)
    for ii in batches(a):
        key = f.keys[a["path"][ii[0]]]
        name = f.paths[key]["label"]
        xyz, tangent = f.at(key, station[ii])
        base = measure_error(c, f, a, ii, xyz, tangent)
        require(np.max(abs(base-orig[ii])) < 1.e-4, "baseline replay mismatch "+k)
        seen[ii] = True
        effect["lens"][ii] = measure_error(lens, f, a, ii, xyz, tangent)
        if name.split(":")[0] not in fits["local_arcs"] and name.split(":")[0] not in fits["centre"]:
            continue
        scope[ii] = name
        require(f.paths[key]["kind"]==1, "expected circular paint")
        radial = xyz[:, :2]-f.paths[key]["parameters"][:2]
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        for model in ("centre", "radius", "local_arcs", "joint"):
            delta = displacement(model, fits, name, w["metres"])
            trial = xyz.copy()
            trial[:, :2] += delta[:2]+delta[2]*radial
            effect[model][ii] = measure_error(c, f, a, ii, trial, tangent)
    require(seen.all(), "omitted stations")
    out = []
    for material in np.unique(scope):
        use = scope==material
        before = abs(orig[use])
        for model, values in effect.items():
            after = abs(values[use])
            require(np.isfinite(after).all(), "unscored projection")
            bad = (before<2.) & (after>=4.)
            worst = np.argmax(after-before)
            idx = np.flatnonzero(use)[worst]
            out.append(dict(programme=w["scope"]["programme_id"], shot=k, mount=mount,
                            material=material, model=model, observations=len(after),
                            before_sum=before.sum(), after_sum=after.sum(), degraded=int(bad.sum()),
                            severe=int(((before<2.) & (after>=8.)).sum()),
                            gained=int(((before>=4.) & (after<4.)).sum()),
                            lost=int(((before<4.) & (after>=4.)).sum()), worst_index=idx,
                            worst_pts=int(c.pts[a["frame"][idx]]), before=before[worst], after=after[worst]))
    return out


def verify(task):
    (path, tag, name, dest, run), fits = task
    w = prepare(path, tag, name)
    f = field(w)
    f.core.motion_projection_threads = 1
    folder = dest/run["programme"]
    rows = [r for r in float_rows(folder/"readings.csv") if
            any(k in r for k in ("pair_dx","original_dx","chord_dx","tip_dx"))]
    groups = subset(rows, "shot")
    stations = []
    for k, mount, c, *_ in selected(w):
        screen(f, c, mount, w["metres"], fits, groups.get((k,), []))
        stations.extend(replay(w, f, k, mount, c, fits))
    csv_file(folder/"hypotheses.csv", rows)
    csv_file(folder/"stations.csv", stations)
    print(run["programme"], "original stations", sum(r["observations"] for r in stations if r["model"]=="lens"),
          flush=True)


def compare(tasks, pool, dest):
    parts = list(pool.map(responses, tasks))
    data = [r for rows,_,_,_ in parts for r in rows]
    require(data, "no independent bilateral measurements")
    fits = models(data)
    fits["local_arcs"] = local_solution(parts)
    fits["joint"] = joint_solution(parts, data)
    save_json(dest/"parameters.json", fits)
    print("trial parameters", dest/"parameters.json", flush=True)
    list(pool.map(verify, [(task, fits) for task in tasks]))


def trial_field(base, fits, houses, metres):
    """Copy only displaced paths. The cached field and its interpolation tables stay frozen."""
    trial = copy(base)
    trial.paths, trial.tables = base.paths.copy(), {}
    covered = defaultdict(set)
    for key, path in base.paths.items():
        house, _, part = path["label"].partition(":")
        if house not in houses:
            continue
        require(path["kind"] == 1 and part in ("center","inner","middle","outer"), "unsupported paint")
        p = np.array(path["parameters"], float)
        p[[0,1,3]] += displacement("joint", fits, path["label"], metres)
        trial.paths[key] = dict(path, parameters=p.tolist())
        covered[house].add(part)
    require(all(len(covered[h]) == 4 for h in houses), "incomplete ring")
    return trial


def trial_programme(task):
    from .ptz_visual_check import policy, source_scan, save_scan
    path, tag, name, dest, houses, fits, binding = task
    cv2.setNumThreads(1)
    w = prepare(path, tag, name)
    require(digest(w["out"]/"automatic/summary.json") == binding["summary"], "changed trial camera")
    cfg = policy(w)
    trial = trial_field(field(w), fits, houses, w["metres"])
    trial.core.motion_projection_threads = 1
    folder = dest/binding["programme"]
    folder.mkdir(parents=True, exist_ok=True)
    records, files = [], {}
    for k, mount, c, *_ in selected(w):
        q, rails = source_scan(w, k, trial, c, cfg, houses=houses)
        dst = folder/(k+".pixels.npz")
        save_scan(dst, q, rails, source_sha256=w["source_sha256"], tb_clock=w["tb"],
                  baseline_sha256=w["field"], trial_sha256=digest(dest/"trial.json"))
        files[k] = digest(dst)
        records.extend(record_shot(w, trial, k, mount, c, q["bands"], q["band_labels"], q["tip_pairs"], folder))
    csv_file(folder/"readings.csv", records)
    print(binding["programme"], len(records), "candidate attempts", flush=True)
    return dict(programme=binding["programme"], ledgers=files, readings=digest(folder/"readings.csv"))


def run_trial(args):
    path = args.job.resolve()
    dest, names = audit_root(path, args.output)
    inputs = read(dest/"inputs.json")
    fits = read(dest/"parameters.json")
    houses = sorted(set(args.ring_houses or []))
    require(houses and set(houses) <= set(fits["joint"]) and args.workers > 0
            and not any((args.shot, args.mount, args.programme, args.from_navigation, args.use_registered,
                         args.marking_depth_mm, args.calibrate_head, args.source_ice)), "full isolated replay")
    require(inputs["job"] == digest(path) and len(names) == len(inputs["runs"]), "foreign trial")
    out = dest/"trial"
    out.mkdir(exist_ok=True)
    spec = dict(houses=houses, parameters={h:fits["joint"][h] for h in houses},
                inputs=digest(dest/"inputs.json"))
    if (out/"trial.json").exists():
        require(read(out/"trial.json") == spec, "different trial already exists")
    else:
        save_json(out/"trial.json", spec)
    if not (out/"sources.json").exists():
        tasks = [(path, args.output, name, out, houses, fits, binding)
                 for name,binding in zip(names, inputs["runs"])]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            files = list(pool.map(trial_programme, tasks))
        save_json(out/"sources.json", dict(runs=files))
    from .ptz_ring_replay import trial_report
    print(trial_report(dest, inputs, args.output), flush=True)
    return 0
