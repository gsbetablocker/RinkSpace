"""Nonlinear same-pixel replay and regression decisions for PTZ experiments."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from rinkspace.session.ptz_factors import Shot, tips_xy
from rinkspace.session.ptz_experiment import conditional_fit, save_arrays
from rinkspace.ptz_storage import pool_budget
from .ptz_inputs import digest, require, read
from .ptz_audit import save_json
from .ptz_geometry import on_ice
from .ptz_pixels import model_samples
from .ptz_signals import grouped


FITTED = ("ptz", "shared", "rings", "local_rings", "joint", "minus", "plus")
NAMES = ("baseline", *FITTED, "radius", "centres")
TITLES = ("登记状态", "仅 PTZ", "共享机位与 PTZ", "仅两圈", "两圈与独立 PTZ", "联合调整",
          "负向扰动", "正向扰动", "仅内圈半径", "仅圆心")


def isolated_changes(spec, h, g):
    """Same complete frozen-camera normal equations. Refit the free subset for each question."""
    sd = spec["field_sigma_cm"]*len(spec["targets"])
    radius = np.arange(len(g)) % 3 == 2
    return {name: conditional_fit(h, g, sd, {k: 0. for k in np.flatnonzero(mask)}).tolist()
            for name, mask in (("radius", ~radius), ("centres", radius))}


def lines_intersect(a, b):
    p, q = np.reshape(a, (2, 3))[:, :2]
    r, s = np.reshape(b, (2, 3))[:, :2]
    matrix = np.stack((q-p, r-s), axis=1)
    if abs(np.linalg.det(matrix)) < 1e-12:
        return None
    u, v = np.linalg.solve(matrix, r-p)
    return float(u) if 0 <= u <= 1 and 0 <= v <= 1 else None


def junction_stations(shot, f, stations, ice_rows, crossing):
    # Fixed observations at generated intersections follow the actual new intersection.
    sel = crossing >= 0
    ix = ice_rows[sel]
    updated = stations.copy()
    for a, b in np.unique(np.c_[shot.a["path"][ix], crossing[sel]], axis=0):
        first = f.paths[f.keys[a]]
        second = f.paths[f.keys[b]]
        if first["kind"] == second["kind"] == 0:
            u = lines_intersect(first["parameters"], second["parameters"])
            if u is not None:
                updated[ix[(shot.a["path"][ix] == a) & (crossing[sel] == b)]] = u
    return updated


def profile(shot, cam, f, data, ice_rows, crossing):
    """Reprofile the same observed pixel on its own bounded material, never reassociate."""
    a = shot.a
    pid = a["path"]
    st = junction_stations(shot, f, a["s"], ice_rows, crossing)
    base = np.where(np.isfinite(a["station"]), a["station"], st)
    lower = base-a["radius"]
    upper = base+a["radius"]
    kinds = shot.kind[pid]
    wrap = (kinds == 1) | (kinds == 7)
    limit = np.where(kinds == 7, f.period, 1.)
    best = np.full(shot.n, np.inf)
    result = np.full(shot.n, np.nan)
    world = np.zeros((shot.n, 3))
    for iteration in range(3):
        x = np.empty_like(world)
        d = np.empty_like(world)
        for key, ix in data:
            x[ix], d[ix] = f.at(key, st[ix])
        q = cam.project(shot.native, a["frame"], x, jac=True)
        diff = a["uv"]-q["uv"]
        tangent = np.einsum("nij,nj->ni", q["jacobian_xyz"], d)
        norm = np.einsum("ij,ij->i", tangent, tangent)
        dist = np.linalg.norm(diff, axis=1)
        good = (q["status"] == 0) & (norm > 1e-12) & (dist < best)
        best[good] = dist[good]
        world[good] = x[good]
        normal = np.c_[-tangent[:, 1], tangent[:, 0]]/np.sqrt(np.maximum(norm[:, None], 1e-12))
        signed = np.einsum("ij,ij->i", diff, normal)
        result[good] = np.where(a["fixed"], dist, signed)[good]
        if iteration == 2:
            break
        step = np.einsum("ij,ij->i", diff, tangent)/np.maximum(norm, 1e-12)
        # Clip within the original local arc even when the periodic seam is crossed.
        offset = np.where(wrap, (st-base+.5*limit) % limit-.5*limit, st-base)
        raw = np.clip(base+offset+np.clip(step, -.05, .05), lower, upper)
        new = np.where(wrap, raw % limit, np.clip(raw, 0, limit))
        st = np.where(good & ~a["fixed"], new, st)
    require(np.isfinite(result).all(), "a candidate lost a measured row")
    return result, world


def median(i, v, n):
    return grouped(i, v, n)[0]


def motion(shot, c):
    f = shot.flow
    n = len(c.pts)
    if not len(f):
        return np.full(n, np.nan), np.full(n, np.nan)
    i = f[:, 0].astype(int)
    world = f[:, 14:17].astype(float)
    q = c.project(shot.native, np.r_[i, i+1], np.tile(world, (2, 1)))
    require(not q["status"].any(), "lost flow anchor")
    expected = q["uv"][len(i):]-q["uv"][:len(i)]
    e = f[:, 4:6]-expected
    normal = f[:, 12:14]
    texture = f[:, 11] > 0
    scalar = np.sum(e*normal, axis=1)
    err = np.where(texture, np.linalg.norm(e, axis=1), abs(scalar))
    bins = (f[:, 2]//320 + (f[:, 3]//270)*6).astype(int)
    region = i*24+bins
    by_region = median(region, err, n*24)
    speed, counts = grouped(np.arange(n*24)//24, by_region, n)
    speed[counts < 3] = np.nan
    acc = np.full(n, np.nan)
    for k in range(2):
        use = texture | (abs(normal[:, k]) > .97)
        v = np.where(texture, e[:, k], scalar*normal[:, k])
        cell = median(region[use], v[use], n*24)
        signal, support = grouped(np.arange(n*24)//24, cell, n)
        signal[support < 3] = np.nan
        acc[1:] = np.fmax(acc[1:], np.abs(np.diff(signal)))
    return speed, acc


def endpoints(shot, cam, f):
    n = len(cam.pts)
    _, predicted = tips_xy(f, cam, shot.tips)
    err = shot.measured-predicted
    ii, pid, ax, side = shot.tips[:, :4].astype(int).T
    labels = shot.names[pid]
    keys = [r+":inner" for r in shot.spec["targets"]]
    target = np.isin(labels, keys)
    metrics = {"tip": median(ii[target], abs(err[target]), n)}
    for label in keys:
        ok = labels == label
        metrics[label+".tip"] = median(ii[ok], abs(err[ok]), n)
    # Same paired raw points at every replay, including cases that have since improved.
    def grid(label):
        ix = np.flatnonzero(labels == label)
        a = np.full((n, 4, 2), np.nan)
        a[ii[ix], ax[ix]*2+(side[ix] > 0), :] = np.c_[shot.measured[ix], predicted[ix]]
        return a
    left, right = map(grid, keys)
    separation = abs(left-right)
    delta = separation[:, :, 0]-separation[:, :, 1]
    metrics["span"] = median(np.repeat(np.arange(n), 4), abs(delta).ravel(), n)
    metrics["right_signed"] = delta[:, 1]
    return metrics, err, delta


def backproject(shot, cam, ice_rows, base_xy, world, saved, base_proxy):
    a = shot.a
    n = len(cam.pts)
    ii = a["frame"][ice_rows]
    xy = np.empty((len(ii), 2))
    for start in range(0, len(ii), 24000):
        sl = slice(start, start+24000)
        xy[sl] = on_ice(shot.native, cam, ii[sl], a["uv"][ice_rows[sl]])[0]
    current = np.isfinite(xy).all(axis=1)
    valid = np.isfinite(base_xy).all(axis=1)
    ground = np.linalg.norm(xy-base_xy, axis=1)*shot.cm
    fixed = a["fixed"][ice_rows]
    fixed_error = np.linalg.norm(xy[fixed]-world[ice_rows[fixed], :2], axis=1)*shot.cm
    proxy_xy = np.empty((0, 2))
    active = np.full(n, np.nan)
    if len(base_proxy):
        idx = base_proxy[:, 0].astype(int)
        proxy_xy = on_ice(shot.native, cam, idx, base_proxy[:, 1:3])[0]
        active[idx] = np.linalg.norm(proxy_xy-base_proxy[:, 3:5], axis=1)*shot.cm
    saved["fixed_error_cm"] = fixed_error
    saved["proxy_xy"] = proxy_xy
    saved["lost_ice"] = int(np.sum(valid & ~current))
    return dict(ice_shift_cm=median(ii, ground, n), activity_cm=active,
                fixed_cm=median(ii[fixed], fixed_error, n))


def masks(shot):
    pid = shot.a["path"]
    labels = shot.names[pid]
    layer = shot.layers[pid]
    target = np.array([s.split(":")[0] for s in shot.names])
    interest = np.isin(target, shot.spec["targets"])[pid]
    control = np.isin(target, shot.spec["controls"])[pid]
    # Positive side of the rink's mid-plane facing the registered camera centre.
    pose = shot.c.pose(shot.native, shot.c.time)
    centre = pose["centre"][shot.a["frame"], :2]
    near = np.sum(shot.a["xyz"][:, :2]*centre, axis=1) > 0
    board, ad = layer == "board", layer == "advertisement"
    return dict(target=interest, control=control, lane=np.char.startswith(shot.names, "ice.lane")[pid],
                board_near=board & near, board_far=board & ~near, board_top=labels == "board.top",
                board_bottom=labels == "board.bottom", ad_near=ad & near, ad_far=ad & ~near,
                fixed=shot.a["fixed"], other_ice=(layer == "ice") & ~interest & ~control)


def evaluate(shot, cam, shift, groups, by_path, ice_rows, base_xy, crossing, proxy):
    f = shot.field_at(shift) if np.any(shift) else shot.f
    signed, world = profile(shot, cam, f, by_path, ice_rows, crossing)
    metrics, err, delta = endpoints(shot, cam, f)
    n = len(cam.pts)
    ix = shot.a["frame"]
    for key, mask in groups.items():
        metrics[key] = median(ix[mask], abs(signed[mask]), n)
    # Aggregate each physical edge independently before counting it in the exposure.
    code = shot.a["path"]*n+ix
    present, inv = np.unique(code, return_inverse=True)
    med = median(inv, abs(signed), len(present))
    metrics["edge"] = median(present%n, med, n)
    metrics["speed"], metrics["accel"] = motion(shot, cam)
    pose = model_samples(cam, f)
    metrics["midpoint"] = pose["midpoint_px"]
    data = dict(tip_du=err, span_du=delta, invalid=int(pose["invalid"].sum()),
                centre=pose["centre"], pose_ptz=pose["ptz"], row_times=pose["times"],
                pose_status=pose["pose_status"], signed=signed.astype(np.float32))
    metrics.update(backproject(shot, cam, ice_rows, base_xy, world, data, proxy))
    return data, metrics


def score_shot(w, src, dest, spec, isolated):
    code = digest(Path(__file__))
    stamp = dict(code=code, params=digest(dest/"parameters.npz"), isolated=isolated,
                 candidates={name:digest(dest/(name+".npz")) for name in FITTED})
    marker = dest/"comparison.json"
    outputs = ["scores.npz", *(name+"_replay.npz" for name in NAMES)]
    if marker.exists():
        cache = read(marker)
        if (cache.get("stamp") == stamp and
                all((dest/p).is_file() and digest(dest/p) == cache.get("hashes", {}).get(p) for p in outputs)):
            return "cached"
    shot = Shot(w, src, spec)
    groups = masks(shot)
    c = shot.c
    a = shot.a
    idx = np.argsort(a["path"], kind="stable")
    by_path = [(shot.f.keys[a["path"][q[0]]], q)
               for q in np.split(idx, np.where(np.diff(a["path"][idx]))[0]+1)]
    proxy = shot.proxy
    proxy = proxy[(abs(proxy[:, 3]) <= .5) & (abs(proxy[:, 4]) <= .26)]
    with np.load(src/"ice.npz") as g:
        ix = g["index"]
        ice_rows = np.searchsorted(shot.idx, ix)
        require(np.array_equal(shot.idx[ice_rows], ix), "ice row mapping")
        base_xy, crossing = g["xy"], g["crossing"]
    combined = defaultdict(list)
    stats = {}
    for name in NAMES:
        cam, shift = c, np.zeros(shot.ng)
        meta = {}
        if name in isolated:
            shift = np.array(isolated[name])
            meta = dict(stop="fixed_camera", accepted=0, steps=0)
        elif name != "baseline":
            with np.load(dest/(name+".npz")) as z:
                require(np.array_equal(c.pts, z["pts"]) and np.array_equal(c.time, z["time"]), "candidate clock")
                cam = replace(c, ctrl=z["ctrl"], rig=z["rig"])
                shift = z["shift"]
                meta = dict(stop=str(z["reason"]), accepted=int(z["accepted"]), steps=int(z["steps"]))
        data, metrics = evaluate(shot, cam, shift, groups, by_path, ice_rows, base_xy, crossing, proxy)
        for key, arr in metrics.items():
            combined[key].append(arr)
        stats[name] = dict(**meta, invalid=data["invalid"], lost_ice=data["lost_ice"])
        save_arrays(dest/(name+"_replay.npz"), shift=shift, **data)
    save_arrays(dest/"scores.npz", pts=c.pts, names=NAMES, rows=shot.idx, tip_rows=shot.tips,
                ice_fixed_rows=shot.idx[ice_rows[a["fixed"][ice_rows]]], activity=proxy,
                **{key: np.array(matrix) for key, matrix in combined.items()})
    save_json(marker, dict(stamp=stamp, hashes={p:digest(dest/p) for p in outputs},
                           source=w["source_sha256"], camera=w["camera_sha256"], field=w["field"],
                           tb=w["tb"], packet=w["packet_sha256"], n=shot.n, tips=len(shot.tips),
                           motion=len(shot.flow), frames=len(c.pts), models=stats))
    return stats["joint"]["invalid"]


def compare(spec, items, out, workers, ready=False):
    completed = [(w, src, dest) for w, src, dest in items
                 if all((dest/(name+".npz")).is_file() for name in FITTED)]
    require(ready or len(completed) == len(items), "finish candidate fits first")
    with np.load(out/"reduced.npz") as z:
        isolated = isolated_changes(spec, z["frozen_H"], z["frozen_g"])
    with ProcessPoolExecutor(max_workers=workers, **pool_budget()) as pool:
        active = {pool.submit(score_shot, w, src, dest, spec, isolated): dest for w, src, dest in completed}
        for i, future in enumerate(as_completed(active), 1):
            if future.exception() is not None:
                for pending in active:
                    pending.cancel()
            print("replay", i, active[future].relative_to(out), future.result(), flush=True)
    if not ready:
        from .ptz_experiment_report import summarize
        summarize(spec, items, out, workers)
