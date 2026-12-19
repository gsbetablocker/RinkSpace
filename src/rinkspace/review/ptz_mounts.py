"""Same-exposure screening for a single physical seed per installation and camera."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rinkspace.session.ptz_experiment import save_arrays
from rinkspace.session.ptz_factors import Shot, bind_mount
from .ptz_audit import save_json
from .ptz_compare import lines_intersect, median, profile
from .ptz_geometry import field, on_ice
from .ptz_inputs import cameras, digest, read, require
from .ptz_report import csv_file
from .ptz_signals import finite, source_time


def line_fit(uv):
    """Fit locally to measured line centres only. Keep both sides of the crossing."""
    live = np.arange(len(uv))
    for _ in range(3):
        if len(live) < 4:
            return None
        centre = uv[live].mean(axis=0)
        d = uv[live]-centre
        v = np.linalg.eigh(d.T@d)[1]
        n, axis = v.T
        err = abs(d@n)
        keep = err <= max(1.5, 2.5*np.median(err))
        if keep.all():
            break
        live = live[keep]
    else:
        return None
    if np.ptp(d@axis) < 25 or np.sqrt(np.mean(err**2)) > 1.5:
        return None
    return centre, n, axis, live


def line_pair(a, b):
    fits = [line_fit(a), line_fit(b)]
    if any(x is None for x in fits):
        return None
    matrix = np.array([x[1] for x in fits])
    if abs(np.linalg.det(matrix)) < .3:
        return None
    uv = np.linalg.solve(matrix, [x[1]@x[0] for x in fits])
    for pixels, (_, normal, axis, live) in zip((a, b), fits):
        s = (pixels[live]-uv)@axis
        if np.min(s) > -4 or np.max(s) < 4:
            return None
    return uv, fits[0][3], fits[1][3]


def intersections(f, c, a, support):
    """Derived UV from two independent sets of already measured line centres."""
    paths = {i:p["parameters"] for i, p in enumerate(f.paths.values())
             if p["layer"] == "ice" and p["kind"] == 0}
    valid = (a["keep"] & a["current"] & ~a["fixed"] & ~a["gate_row"] & (support == 0)
             & np.isin(a["path"], list(paths)))
    ordered = np.flatnonzero(valid)
    n = len(c.pts)
    codes = a["path"][ordered]*n+a["frame"][ordered]
    perm = np.argsort(codes)
    scans = defaultdict(dict)
    for sub in np.split(perm, np.flatnonzero(np.diff(codes[perm]))+1):
        if len(sub) >= 4:
            p, i = divmod(int(codes[sub[0]]), n)
            scans[p][i] = ordered[sub]
    attempts, counts = [], defaultdict(int)
    for p, q in combinations(sorted(scans), 2):
        station = lines_intersect(paths[p], paths[q])
        if station is None:
            continue
        xyz = f.exact(f.keys[p], np.array([station]))[0]
        idx = np.array(sorted(scans[p].keys() & scans[q].keys()), int)
        if not len(idx):
            continue
        ref = c.project(f.core, idx, np.tile(xyz, (len(idx), 1)))
        for i, loc, status in zip(idx, ref["uv"], ref["status"]):
            if status or not np.all((loc >= -80) & (loc < [2000, 1160])):
                continue
            counts["possible"] += 1
            left, right = scans[p][i], scans[q][i]
            left, right = [v[np.linalg.norm(a["uv"][v]-loc, axis=1) <= 115] for v in (left, right)]
            fit = line_pair(a["uv"][left], a["uv"][right])
            if fit is None:
                counts["insufficient"] += 1
                continue
            uv, l, r = fit
            attempts.append((i, p, q, uv, xyz, left[l], right[r]))
    return attempts, dict(counts)


def anchors(w, src, dest):
    c = cameras(w)[0]
    f = field(w)
    with np.load(src/"rows.npz") as z:
        a = {k:z[k] for k in ("frame", "path", "uv", "xyz", "current", "keep", "fixed",
                               "gate_row", "station", "radius", "s")}
    with np.load(src/"pixels.npz") as z:
        support = z["support"]
        centre = z["centre"][:, 0, :2]
    derived, counts = intersections(f, c, a, support)
    with np.load(src/"ice.npz") as z:
        fixed = z["index"][a["fixed"][z["index"]]]
        cross = z["crossing"][a["fixed"][z["index"]]]
    points = [(a["frame"][i], a["path"][i], j, a["uv"][i], a["xyz"][i], [i], [])
              for i, j in zip(fixed, cross)]+derived
    idx = np.array([r[0] for r in points], int)
    measured = np.arange(len(points)) < len(fixed)
    uv = np.array([r[3] for r in points]).reshape(-1, 2)
    xyz = np.array([r[4] for r in points]).reshape(-1, 3)
    sources = [part for r in points for part in r[5:]]
    save_arrays(dest/"points.npz", idx=idx, measured=measured, uv=uv, xyz=xyz, pts=c.pts[idx],
                paths=np.array([r[1:3] for r in points], int).reshape(-1, 2),
                offsets=np.r_[0, np.cumsum(list(map(len, sources)), dtype=int)],
                rows=np.array([int(i) for group in sources for i in group], int))
    boards = [p["layer"] == "board" for p in f.paths.values()]
    ix = np.flatnonzero(a["keep"] & a["current"] & np.array(boards)[a["path"]])
    data = {k:v[ix] for k, v in a.items()}
    near = np.sum(centre[data["frame"]]*data["xyz"][:, :2], axis=1) > 0
    path_rows = [(f.keys[pid], np.flatnonzero(data["path"] == pid)) for pid in np.unique(data["path"])]
    obj = SimpleNamespace(a=data, n=len(ix), native=f.core, kind=np.array([p["kind"] for p in f.paths.values()]))
    save_arrays(dest/"boards.npz", rows=ix, near=near, frame=data["frame"], flags=support[ix],
                gate=data["gate_row"], path=data["path"])
    return c, f, (obj, path_rows, near), (idx, measured, uv, xyz), counts


def score_camera(f, c, boards, points, cm):
    n = len(c.pts)
    obj, path_rows, near = boards
    arr = {}
    blank = np.empty(0, int)
    signed = profile(obj, c, f, path_rows, blank, blank)[0] if obj.n else np.empty(0)
    for label, use in (("near", near), ("far", ~near)):
        arr[label] = median(obj.a["frame"][use], abs(signed[use]), n)
    i, measured, uv, xyz = points
    xy = np.empty((0, 2))
    pixel = ground = np.empty(0)
    if len(i):
        xy = on_ice(f.core, c, i, uv)[0]
        ground = np.linalg.norm(xy-xyz[:, :2], axis=1)*cm
        p = c.project(f.core, i, xyz)
        pixel = np.linalg.norm(p["uv"]-uv, axis=1)
        pixel[p["status"] != 0] = np.nan
    for key, use in (("fixed", measured), ("inferred", ~measured)):
        arr[key] = median(i[use], pixel[use], n)
        arr[key+"_cm"] = median(i[use], ground[use], n)
    return arr, pixel, ground, signed


def identity(w):
    return w["epoch"], w["mount"]


def candidates(items, seeds):
    rigs = defaultdict(dict)
    for w, *_ in items:
        k = identity(w)
        rigs[k].setdefault("transport", seeds[k])
        c = cameras(w)[0]
        if not any(np.array_equal(x, c.rig) for x in rigs[k].values()):
            rigs[k][w["programme"]+"/"+w["shot"]] = c.rig
    return dict(rigs)


def evaluate_seeds(item, rigs):
    w, src, trial, dest = item
    bank = rigs[identity(w)]
    names = ["baseline", "pooled", *bank]
    c, f, boards, points, counts = anchors(w, src, dest)
    controls, physical = [], []
    with np.load(trial/"pooled.npz") as z:
        pooled = replace(c, ctrl=z["seed"], rig=z["rig"])
    metrics, failures = defaultdict(list), {}
    for name in names:
        cam = None
        try:
            if name in ("baseline", "pooled"):
                cam = c if name == "baseline" else pooled
            else:
                rig = bank[name]
                cam = c if np.array_equal(c.rig, rig) else bind_mount(c, None, rig, f.core)
            values, _, _, _ = score_camera(f, cam, boards, points, w["metres"]*100)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if name == "baseline":
                raise
            failures[name] = str(exc)
            values = {k:np.full(len(c.pts), np.nan) for k in metrics}
        for key, x in values.items():
            metrics[key].append(x)
        controls.append(cam.ctrl if cam is not None else np.full_like(c.ctrl, np.nan))
        physical.append(cam.rig if cam is not None else bank[name])
    save_arrays(dest/"seeds.npz", names=names, ctrl=controls, rig=physical, pts=c.pts, **metrics)
    save_json(dest/"screen.json", dict(counts=counts, failures=failures, source=w["source_sha256"],
              camera=w["camera_sha256"], hashes={k:digest(dest/k) for k in ("seeds.npz","points.npz","boards.npz")}))
    return len(names), len(points[0]), len(failures)



def screen(items, seeds, out, workers):
    from .ptz_evidence import parallel
    rigs = candidates(items, seeds)
    parallel(items, evaluate_seeds, workers, rigs)
    rank_seeds(items, out)


SCALES = {"near": 1., "far": 1., "fixed": 1., "fixed_cm": 2., "inferred": 1., "inferred_cm": 2.}


def measure_change(x, base, scale):
    good = np.isfinite(x) & np.isfinite(base)
    lost = int(np.sum(np.isfinite(base) & ~np.isfinite(x)))
    if not good.any():
        return dict(n=0, lost=lost, sustained=0, risk=None)
    d = np.where(good, x-base, -np.inf)
    peak = int(np.argmax(d))
    six = np.lib.stride_tricks.sliding_window_view(d, 6).min(axis=1).max() if len(x) >= 6 else -np.inf
    sustained = max(0., float(six))
    q = np.percentile(x[good], [50, 95])
    tail = np.percentile(d[good], 95)
    risk = max(float(tail), sustained, float(d[peak])/10, 0.)/scale
    return dict(n=int(good.sum()), lost=lost, p50=finite(q[0]), p95=finite(q[1]),
                peak_index=peak, peak=finite(d[peak]), tail=finite(tail),
                sustained=finite(sustained), risk=finite(risk))


def rank_seeds(items, out):
    groups = defaultdict(lambda: defaultdict(list))
    rows, ranked, selected = [], [], []
    for w, _, _, dest in items:
        meta = read(dest/"screen.json")
        with np.load(dest/"seeds.npz") as z:
            pts = z["pts"]
            for key, scale in SCALES.items():
                scores = z[key]
                for k, name in enumerate(z["names"].tolist()):
                    row = measure_change(scores[k], scores[0], scale)
                    i = row.get("peak_index")
                    if i is not None:
                        row.update(pts=int(pts[i]), time=source_time(pts[i], w["tb"]))
                    row.update(epoch=w["epoch"], mount=w["mount"], candidate=name, metric=key,
                               programme=w["programme"], shot=w["shot"], failure=meta["failures"].get(name, ""))
                    groups[identity(w)][name].append(row)
                    rows.append(row)
    for (epoch, mount), options in sorted(groups.items()):
        choices = []
        for name, stats in options.items():
            loss = sum(r["lost"] for r in stats)
            errors = any(r["failure"] for r in stats)
            entry = dict(epoch=epoch, mount=mount, candidate=name, lost=loss, failure=errors)
            risks = []
            for metric in SCALES:
                x = [r for r in stats if r["metric"] == metric and r["n"]]
                entry[metric+"_n"] = sum(r["n"] for r in x)
                entry[metric+"_worst"] = max((r["risk"] for r in x), default=None)
                if x:
                    risks.extend(r["risk"] for r in x)
            require(risks or errors or loss, "no seed evidence")
            entry.update(worst=max(risks, default=None), typical=finite(np.median(risks)) if risks else None,
                         fails=sum(r > 1 for r in risks))
            ranked.append(entry)
            if name != "baseline" and not errors and not loss:
                choices.append(entry)
        require(bool(choices), f"no valid shared seed for {epoch} / {mount}")
        winner = min(choices, key=lambda r:(r["worst"], r["fails"], r["typical"], r["candidate"]))
        selected.append(winner)
    csv_file(out/"screen.csv", rows)
    csv_file(out/"seeds.csv", ranked)
    save_json(out/"selection.json", dict(groups=selected, scales=SCALES))
    return selected



def refit_shot(item, spec, choices):
    from rinkspace.session.ptz_experiment import equations, local_step
    from .ptz_compare import evaluate, masks
    w, src, trial, dest = item
    name = choices[identity(w)]
    meta = read(dest/"screen.json")
    for k, sha in meta["hashes"].items():
        require(digest(dest/k) == sha, "seed inputs changed")
    key = dict(screen=digest(dest/"screen.json"), selection=name, camera=w["camera_sha256"],
               code=digest(Path(__file__)), factors=digest(Path(__file__).parents[1]/"session"/"ptz_factors.py"))
    done = dest/"recovered.json"
    if done.exists():
        old = read(done)
        if (key == old["key"] and all((dest/k).exists() and digest(dest/k) == v for k, v in old["hashes"].items())):
            return "cached"
    shot = Shot(w, src, spec)
    with np.load(dest/"seeds.npz") as z:
        j = z["names"].tolist().index(name)
        require(np.array_equal(shot.c.pts, z["pts"]), "wrong candidate pts")
        seed = replace(shot.c, ctrl=z["ctrl"][j], rig=z["rig"][j])
    # Same full-data PTZ step, prior construction and solver settings as the experiment.
    normals = equations(shot, seed)
    local_step(shot, dest, "recovered", np.zeros(shot.ng+4), normals, key["screen"])
    with np.load(dest/"recovered.npz") as z:
        require(np.array_equal(z["rig"], seed.rig) and np.array_equal(z["pts"], shot.c.pts)
                and np.array_equal(z["time"], shot.c.time), "physical seed or clock changed")
        fit = replace(seed, ctrl=z["ctrl"])
        info = dict(stop=str(z["reason"]), steps=int(z["steps"]), accepted=int(z["accepted"]),
                    initial=float(z["initial"]), final=float(z["final"]))
    pid = shot.a["path"]
    idx = np.argsort(pid, kind="stable")
    by_path = [(shot.f.keys[pid[q[0]]], q) for q in np.split(idx, np.where(np.diff(pid[idx]))[0]+1)]
    with np.load(src/"ice.npz") as g:
        ice = np.searchsorted(shot.idx, g["index"])
        require(np.array_equal(shot.idx[ice], g["index"]), "unmatched ice rows")
        base_xy, crossing = g["xy"], g["crossing"]
    with np.load(trial/"scores.npz") as z:
        proxy = z["activity"]
    data, metrics = evaluate(shot, fit, np.zeros(shot.ng), masks(shot), by_path, ice, base_xy, crossing, proxy)
    with np.load(dest/"points.npz") as z:
        pt = tuple(z[k] for k in ("idx", "measured", "uv", "xyz"))
    no_board = (SimpleNamespace(n=0, a=dict(frame=np.empty(0, int))), [], np.empty(0, bool))
    check, px, cm, _ = score_camera(shot.f, fit, no_board, pt, shot.cm)
    metrics["inferred"], metrics["inferred_cm"] = check["inferred"], check["inferred_cm"]
    metrics["direct_px"] = check["fixed"]
    save_arrays(dest/"recovered_replay.npz", pts=fit.pts, point_px=px, point_cm=cm, **data, **metrics)
    hashes = {k:digest(dest/k) for k in ("recovered.npz", "recovered_replay.npz")}
    save_json(done, dict(key=key, hashes=hashes, invalid=data["invalid"], lost_ice=data["lost_ice"],
                         rows=shot.n, frames=len(fit.pts), **info))
    return info["steps"]


def refit(items, spec, out, workers):
    from .ptz_evidence import parallel
    decisions = rank_seeds(items, out)
    choices = {identity(row):row["candidate"] for row in decisions}
    parallel(items, refit_shot, min(2, workers), spec, choices)
