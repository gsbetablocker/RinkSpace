"""Separate displacement of printed rings and bands from wall-anchored camera scale."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import ptz_edge_motion as motion, ptz_grazing_fit as grazing, ptz_house_fit as house
from . import ptz_house_local as local, ptz_zoom_fit as zoom
from ..review import ptz_arc_scale as arc, ptz_house_corners as corners, ptz_house_depth as depth
from ..review import ptz_material_audit as material, ptz_edge_motion as edge
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..storage import AssetStore


def competitors(g, c, paths, site, fit):
    """Check neighbouring ice marks separately. The other side of the same ink is already fitted."""
    rings, _, crossing = paths
    gap = np.full(len(site), np.inf)
    for ids in rings:
        ii = np.flatnonzero((site[:, 1] == ids[0]) & (fit[:, 14] > 0.))
        if not len(ii):
            continue
        other = copy(g)
        omit = {*ids, crossing}
        other.paths = {key:(dict(p, layer="ignore") if k in omit else p)
                       for k, (key, p) in enumerate(g.paths.items())}
        xy = np.c_[np.repeat(site[ii, 3], 2), (site[ii, 6:8]+fit[ii, 4:6]).ravel()]
        val, _ = depth.alternatives(other, c, ids[0], np.repeat(site[ii, 0].astype(int), 2), xy)
        gap[ii] = val.reshape(-1, 2).min(1)
    return gap


def qualify(site, fit, gap, band, check):
    """Separate estimator agreement, crossing risk and spatial support from residual size."""
    agree = (fit[:, 20] >= .45) & (abs(fit[:, 19]-fit[:, 4]) <= 2.25)
    crossing = np.min(abs(site[:, 9:11, None]-site[:, None, 6:8]-fit[:, None, 4:6]), axis=(1, 2))
    crossing = np.where(np.isfinite(crossing), crossing, np.inf)
    inside = (fit[:, 14] > 0.) & (gap >= 4.) & agree
    clean = inside & (crossing >= 6.)
    # A close crossing must also be resolved in the two-component fit.
    inside &= (crossing >= 3.) | ((fit[:, 11] >= 2.) & (fit[:, 8]+.1 < fit[:, 17]) & (fit[:, 13] == 0.))
    a = check[:, 0].astype(int)
    require(np.array_equal(a, np.flatnonzero(band[:, 9] > 0.)), "stripe row mismatch")
    delta = check[:, 3]-band[a, 4]
    use = (check[:, 8] > 0.) & (check[:, 1] >= 6.) & (abs(delta) <= 20.)
    return inside, clean, use, delta


def coherent(x, dy, n, span):
    """One vote per column, with no residual clipping toward the current projection."""
    if len(x) < n:
        return np.empty(0, int)
    m = np.flatnonzero(np.max(abs(dy-np.median(dy, axis=0)), axis=1) <= 3.)
    if len(m) < max(n, .6*len(x)) or np.ptp(x[m]) < span:
        return np.empty(0, int)
    return m


def match_columns(site, fit, valid, clean, band, check, use, delta, rings):
    """Hold x fixed between opposing arc measurements. Do not average different parts of the ellipse."""
    hits = []
    j, k, side = site[:, :3].astype(int).T
    for group in zoom.groups(j*2+(k == rings[1, 0])):
        ix = group[valid[group]]
        if len(ix) < 4:
            continue
        branches = []
        for h in (0, 1):
            m = ix[side[ix] == h]
            keep = coherent(site[m, 3], fit[m, 4:6], 4, 64.)
            branches.append(m[keep])
        top, bottom = branches
        x, a, b = np.intersect1d(site[top, 3], site[bottom, 3], return_indices=True)
        paired = len(x) >= 4 and np.ptp(x) >= 64.
        if paired:
            m = np.r_[top[a], bottom[b]]
            common = clean[top[a]] & clean[bottom[b]]
            clear = np.tile(common, 2)
        else:
            m = np.r_[top, bottom]
            clear = clean[m]
        if len(m):
            code = int(k[group[0]] == rings[1, 0])
            hits.append(np.c_[j[m], np.full(len(m), code), side[m], site[m, 3], m, np.full(len(m), int(paired)),
                              clear, fit[m, 4:6], site[m, 4:6]])
    b = band[check[:, 0].astype(int)]
    for group in zoom.groups(b[:, 0]):
        ix = group[use[group]]
        m = ix[coherent(b[ix, 3], delta[ix, None], 6, 160.)]
        if len(m):
            hits.append(np.c_[b[m, 0], np.full(len(m), 2), -np.ones(len(m)), b[m, 3], m, np.ones(len(m)),
                              np.ones(len(m)), delta[m], b[m, 5]-b[m, 4], b[m, 2], b[m, 2]])
    return np.vstack(hits) if hits else np.empty((0, 11))


def response(g, c, j, xyz, n, metres):
    """Tilt, pan and zoom remain free at the wall. Project the height, aspect and pupil perturbations too."""
    uv, time, h = grazing.derivatives(g, c, j, xyz, n, np.ones(len(j), bool), metres)
    rig = c.rig.copy()
    rig[28] += .001
    change = replace(c, rig=rig).project(g.core, j, xyz)
    require(not change["status"].any(), "invalid aspect trial")
    eta = np.sum((change["uv"]-uv)*n, axis=1)
    return h[:, :3]/[10000., 10000., 1000.], np.c_[h[:, 5], eta, 10.*h[:, 6]], -h[:, 3:6], time


def wall_model(g, c, metres, j, xyz, n, error, weight, print0):
    """Profile the same three camera increments out of every sensitivity on the same wall inliers."""
    size = len(c.pts)
    result = np.full((size, 3, 4), np.nan)
    if not len(j):
        return result
    J, lens, _, _ = response(g, c, j, xyz, n, metres)
    ptz = depth.walls(j, J, error, weight, n[:, 0], size)
    rem = error-np.sum(J*ptz[j], axis=1)
    for ii in zoom.groups(j):
        t = j[ii[0]]
        if not np.isfinite(ptz[t]).all() or np.median(abs(rem[ii])) > 3. or print0[ii].sum() < 6:
            continue
        w = weight[ii]**2/np.hypot(1., weight[ii]*rem[ii]/2.)
        jt = J[ii].T*w
        result[t, :, 0] = ptz[t]
        result[t, :, 1:] = np.linalg.solve(jt@J[ii], jt@lens[ii])
    return result


def anchor(v, g, c, source, idx):
    a, st = zoom.current(v, g, c, source)
    paths = list(g.paths.values())
    ids = [i for i, p in enumerate(paths) if p["layer"] != "ice"]
    ix = np.flatnonzero(depth.eligible(a, ids) & np.isin(a["frame"], idx))
    if not len(ix):
        return np.full((len(c.pts), 3, 4), np.nan)
    j, pid = a["frame"][ix], a["path"][ix]
    uv, n, _, xyz, status = material.geometry(g, c, pid, st[ix], j)
    require(not status.any(), "unprojectable wall")
    residual = np.sum(n*(a["uv"][ix]-uv), axis=1)
    ad = np.array([p["layer"] != "board" for p in paths])[pid]
    return wall_model(g, c, v.w["metres"], j, xyz, n, residual, a["weight"][ix], ad)


def replay_wall(g, c, metres, path, idx):
    d = arrays(path)
    if "print_rows" in d:
        rows = d["print_rows"]
        j, xyz, n, error, qual = rows[:, 0].astype(int), rows[:, 2:5], rows[:, 5:7], rows[:, 9], rows[:, 10]
    else:
        j, xyz, n, error, qual = (d[k] for k in ("frame", "world", "normal", "distance", "quality"))
    use = np.isin(j, idx)
    return wall_model(g, c, metres, j[use], xyz[use], n[use], error[use], np.minimum(1., qual[use]/20.),
                      np.ones(int(use.sum()), bool))


def physical(g, c, metres, geometry, obs, wall):
    """Signed vertical response at fixed x. Displacements and radii are measured in centimetres."""
    rings, band, _ = geometry
    if not len(obs):
        return np.empty((0, 2, 17))
    j = np.repeat(obs[:, 0].astype(int), 2)
    group = np.repeat(obs[:, 1].astype(int), 2)
    pid = np.vstack((rings[:, :2], [band, band]))[obs[:, 1].astype(int)].ravel()
    uv, n, _, xyz, status = material.geometry(g, c, pid, obs[:, 9:11].ravel(), j)
    require(not status.any(), "invalid material station")
    J, lens, world, t = response(g, c, j, xyz, n, metres)
    pose = c.pose(g.core, t)
    z = np.sum((xyz-pose["centre"])*pose["rotation"][:, 2], axis=1)*metres
    geometry0 = np.zeros((len(j), 10))
    for i, ids in enumerate(rings):
        center = np.array(g.paths[g.keys[ids[0]]]["parameters"][:2])
        for h in (0, 1):
            m = pid == ids[h]
            radial = xyz[m, :2]-center
            radial /= np.linalg.norm(radial, axis=1)[:, None]
            geometry0[m, i*4:i*4+2] = world[m, :2]
            geometry0[m, i*4+2+h] = np.sum(world[m, :2]*radial, axis=1)
    m = group == 2
    v = np.array(g.paths[g.keys[band]]["parameters"][:6]).reshape(2, 3)
    delta = np.diff(v[:, :2], axis=0)[0]
    normal = np.array([delta[1], -delta[0]])/np.linalg.norm(delta)
    normal *= np.sign(normal[np.argmax(abs(normal))])
    geometry0[m, 8] = world[m, :2]@normal
    geometry0[m, 9] = geometry0[m, 8]*(1.-2.*obs[:, 9:11].ravel()[m])
    anchored = np.einsum("ni,nij->nj", J, wall[j])
    ny = n[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        design = np.c_[anchored[:, 0], geometry0, lens-anchored[:, 1:]]/ny[:, None]
    return np.c_[uv[:, 1], z, ny, design].reshape(-1, 2, 17)


def assemble(g, c, spec, metres, source, out, anchor_fn, reference):
    name = source.name
    dest = out/"rays"/name
    plate, stripe = (out/d/name for d in ("fit", "stripe"))
    key = dict(raw=digest(source), fit=digest(plate), stripe=digest(stripe), reference=reference,
               code=local.source_key(competitors, depth.alternatives, qualify, coherent, match_columns, response,
                                     grazing.derivatives, wall_model, depth.walls, anchor, replay_wall, physical,
                                     material.geometry, zoom.current, assemble))
    if not dest.exists():
        z = arrays(source)
        fit, check = (arrays(p)["measurements"] for p in (plate, stripe))
        site, band = z["site"], z["band"]
        geometry = arc.paths(g, spec)
        gap = competitors(g, c, geometry, site, fit)
        inside, clean, use, dy = qualify(site, fit, gap, band, check)
        obs = match_columns(site, fit, inside, clean, band, check, use, dy, geometry[0])
        wall = anchor_fn(z["idx"])
        directions = physical(g, c, metres, geometry, obs, wall)
        rates, fx = zoom.motion(c, g.core)
        ix = z["idx"]
        require(np.array_equal(c.pts[ix], z["pts"]), "different arc timing")
        house.save(dest, **key, obs=obs.astype("f"), rays=directions.astype("f"), gap=gap.astype("f"),
                   arc_ok=inside, clean=clean, band_ok=use, idx=ix, pts=c.pts[ix], wall=wall[ix].astype("f"),
                   rates=rates[ix], fx=fx[ix])
    a = arrays(dest)
    require(all(np.array_equal(a[k], val) for k, val in key.items()), "changed ray comparison")
    return a


def registered(v, out, spec, identity, reference):
    src = out/"native"/(v.name+".npz")
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    arc.plate(src, out/"fit"/src.name)
    arc.stripes(g, c, src, out/"stripe"/src.name, lambda:local.native(v, c, arrays(src)["idx"]))
    return assemble(g, c, spec, v.w["metres"], src, out, lambda idx:anchor(v, g, c, identity, idx), reference)


def replay(g, metres, camera_path, source, settings, spec, window, valid, out):
    path = out/"broadcast"/camera_path.name
    c = arc.broadcast(g, spec, camera_path, path, source, settings, window, valid)
    arc.plate(path, out/"fit"/path.name)

    def stream():
        images = corners.decode(source, c.pts, settings["tb"], settings["duration"])
        return ((j, images[j], window["exclude"]+settings["hud"]) for j in np.flatnonzero(valid))

    arc.stripes(g, c, path, out/"stripe"/path.name, stream)
    return assemble(g, c, spec, metres, path, out,
                    lambda idx:replay_wall(g, c, metres, camera_path, idx), digest(camera_path))


def accepted(bundle):
    """Return indices with reliable fixed-x responses, preserving identical columns of a chord."""
    a, d = bundle["obs"], bundle["rays"]
    usable = (abs(d[:, :, 2]) >= .8).all(1)
    keep = np.zeros(len(a), bool)
    for group in zoom.groups(a[:, 0]*3+a[:, 1]):
        i = group[0]
        if a[i, 1] == 2:
            m = group[usable[group]]
            if len(m) >= 6 and np.ptp(a[m, 3]) >= 160.:
                keep[m] = True
        elif a[i, 5]:
            top, bottom = [group[(a[group, 2] == k) & usable[group]] for k in (0, 1)]
            x, u, v = np.intersect1d(a[top, 3], a[bottom, 3], return_indices=True)
            if len(x) >= 4 and np.ptp(x) >= 64.:
                keep[np.r_[top[u], bottom[v]]] = True
        else:
            for k in (0, 1):
                m = group[(a[group, 2] == k) & usable[group]]
                if len(m) >= 4 and np.ptp(a[m, 3]) >= 64.:
                    keep[m] = True
    return keep


def column_scale(obs, rays):
    """Infer a relative vertical scale from stripe minus midpoint. Test it on the opposite-arc separation."""
    band = np.flatnonzero(obs[:, 1] == 2)
    arcs = np.flatnonzero(obs[:, 1] == 0)
    top, bottom = [arcs[obs[arcs, 2] == h] for h in (0, 1)]
    x, a, b = np.intersect1d(obs[top, 3], obs[bottom, 3], return_indices=True)
    x, p, q = np.intersect1d(x, obs[band, 3], return_indices=True)
    if len(x) < 4 or np.ptp(x) < 64.:
        return {}
    u, v, line = top[a[p]], bottom[b[p]], band[q]
    midpoint = .5*(obs[u, 7:9]+obs[v, 7:9]).mean(1)
    gap = rays[line, 0, 0]-.5*(rays[u, :, 0]+rays[v, :, 0]).mean(1)
    space = rays[line, 0, 1]-.5*(rays[u, :, 1]+rays[v, :, 1]).mean(1)
    if np.any(abs(gap) < 20.) or np.any(np.sign(gap) != np.sign(gap[0])):
        return {}
    delta = obs[line, 7]-midpoint
    response = rays[line, 0, 3]-.5*(rays[u, :, 3]+rays[v, :, 3]).mean(1)
    scale = delta/gap
    change = obs[v, 7:9]-obs[u, 7:9]
    projected = rays[v, :, 0]-rays[u, :, 0]
    return dict(columns=len(x), span=np.ptp(x), x=np.median(x), gap=np.median(gap), depth=np.median(space),
                delta=np.median(delta), scale=np.median(scale), wall_delta=np.median(delta-response),
                size=np.median(change.mean(1)), scaled=np.median((change-scale[:, None]*projected).mean(1)))


def column_table(records):
    results = []
    subset = [r for r in records if "same_columns" in r]
    for key in ("mount", "name"):
        for tag in sorted({(r["pg"] == "broadcast", r[key]) for r in subset}):
            rows = [r for r in subset if (r["pg"] == "broadcast", r[key]) == tag]
            item = dict(scope=key, source="broadcast" if tag[0] else "programme", label=tag[1],
                        pg=rows[0]["pg"] if key == "name" else "", exposures=len(rows),
                        shots=len({r["name"] for r in rows}), anchored=sum(r["wall"] for r in rows))
            for k in ("delta", "wall_delta", "scale", "depth", "gap", "x", "size", "scaled"):
                values = [r["same_"+k] for r in rows if np.isfinite(r["same_"+k])]
                item.update(scores(values, k+"_"))
            results.append(item)
    return results


def describe(info, a, fit):
    """One reported chord midpoint and diameter per exposure. Compare both edges without mixing branches."""
    keep = accepted(a)
    obs, rays = a["obs"][keep], a["rays"][keep]
    output, selected = [], []
    groups = {int(obs[ii[0], 0]):ii for ii in zoom.groups(obs[:, 0])}
    for t, j in enumerate(a["idx"]):
        anchored = np.isfinite(a["wall"][t]).all()
        base = dict(**info, frame=int(j), pts=int(a["pts"][t]), fx=a["fx"][t], zoom=a["rates"][t, 2],
                    wall=int(anchored), first=0, second=0, stripe=0, paired=0, triple=0)
        if j not in groups:
            output.append(base)
            continue
        ix = groups[j]
        parts = []
        for k, tag in enumerate(("first", "second", "stripe")):
            m = ix[obs[ix, 1] == k]
            if not len(m):
                continue
            for h, suffix in ((0, "_top"), (1, "_bottom")):
                u = m[obs[m, 2] == h]
                if len(u):
                    base[tag+suffix] = np.median(obs[u, 7:9].mean(1))
            if not obs[m[0], 5]:
                continue
            base[tag] = 1
            parts.append(m)
            base[tag+"_x"] = np.median(obs[m, 3])
            if k == 2:
                base["line"] = np.median(obs[m, 7])
                base["line_control"] = np.median(obs[m, 8])
                base["line_n"] = len(m)
                continue
            top, bottom = (m[obs[m, 2] == h] for h in (0, 1))
            top = top[obs[top, 3].argsort()]
            bottom = bottom[obs[bottom, 3].argsort()]
            require(np.array_equal(obs[top, 3], obs[bottom, 3]), "non-overlapping arc columns")
            u, v = obs[top, 7:9], obs[bottom, 7:9]
            index = obs[m, 4].astype(int)
            clean = obs[top, 6] == 1
            midpoint = .5*(v+u)
            diameter = v-u
            base.update({tag+"_"+name:value for name, value in (
                ("n", len(top)), ("span", np.ptp(obs[top, 3])), ("clean", int(clean.sum())),
                ("middle", np.median(midpoint.mean(1))), ("outer_mid", np.median(midpoint[:, 0])),
                ("mate_mid", np.median(midpoint[:, 1])), ("outer_size", np.median(diameter[:, 0])),
                ("mate_size", np.median(diameter[:, 1])), ("size", np.median(diameter.mean(1))),
                ("ink_width", np.median((u[:, 1]-u[:, 0]+v[:, 0]-v[:, 1])*.5)),
                ("blur", np.median(fit[index, 7])),
                ("simple_mid", np.median(.5*(fit[obs[top, 4].astype(int), 19]+fit[obs[bottom, 4].astype(int), 19]))),
                ("clean_mid", np.median(midpoint[clean].mean(1)) if clean.sum() >= 4 else np.nan),
                ("no_cross_mid", np.median(.5*(fit[obs[top, 4].astype(int), 15:17]+
                                               fit[obs[bottom, 4].astype(int), 15:17]).mean(1))))})
        base["paired"] = int(base["first"] and base["stripe"])
        base["triple"] = int(base["paired"] and base["second"])
        if base["paired"]:
            base["line_minus_first"] = base["line"]-base["first_middle"]
            base.update({"same_"+k:value for k, value in column_scale(obs[ix], rays[ix]).items()})
        if base["first"] and base["second"]:
            base["first_minus_second"] = base["first_middle"]-base["second_middle"]
        if base["first"] and anchored:
            selected.append(np.concatenate(parts))
        output.append(base)
    ii = np.concatenate(selected) if selected else np.empty(0, int)
    # The second estimator on the stripe is a check, not another observation.
    return output, obs[ii], rays[ii]


FIELDS = ("x", "y", "outer", "mate", "x2", "y2", "outer2", "mate2", "stripe", "slope")


def matrix(datasets):
    """Every ray has its own metric Jacobian. Give each shot, then exposure, then material equal weight."""
    mounts = sorted({info["mount"] for info, _, _ in datasets})
    blocks, keys, weights = [], [], []
    for shot, (info, obs, rays) in enumerate(datasets):
        if not len(obs):
            continue
        flat = (obs[:, 1] != 2)[:, None] | (np.arange(2) == 0)
        take, side = np.where(flat)
        j, group, branch = obs[take, :3].astype(int).T
        X = rays[take, side].astype(float)
        D = np.zeros((len(X), 4*len(mounts)))
        ix = 4*mounts.index(info["mount"])
        first = np.searchsorted(info["idx"], j)
        logf = np.log(info["fx"][first]/8000.)
        D[:, ix:ix+4] = np.c_[X[:, 14:17], X[:, 14]*logf]
        blocks.append(np.c_[obs[take, 7+side], X[:, 3:14], D])
        keys.append(np.c_[np.full(len(j), shot), j, group, branch, side, obs[take, 3:7]])
        pair, inv, n = np.unique(j*3+group, return_inverse=True, return_counts=True)
        _, f_idx, per = np.unique(pair//3, return_inverse=True, return_counts=True)
        weights.append(1./(n[inv]*per[f_idx[inv]]*len(per)))
    labels = [*FIELDS, *(mount+"_"+mode for mount in mounts for mode in ("height", "aspect", "pupil", "zoom"))]
    data = np.vstack(blocks)
    require(np.isfinite(data).all(), "invalid wall-conditioned design")
    return data, np.vstack(keys).astype(int), np.concatenate(weights), labels


def solve(A, y, w, indices):
    """Huber-like IRLS. Columns are scaled in cm, 0.001 log aspect, and 10 cm of pupil travel."""
    X = A[:, indices]
    beta = np.zeros(A.shape[1])
    for _ in range(15):
        delta = y-X@beta[indices]
        wt = w/np.hypot(1., delta/1.5)
        h = X.T@(X*wt[:, None])
        rhs = X.T@(y*wt)
        update = np.linalg.lstsq(h, rhs, rcond=1.e-10)[0]
        change = np.linalg.norm(update-beta[indices])
        beta[indices] = update
        if change < 1.e-6:
            break
    return beta, np.sqrt(np.linalg.cond(h))


def paired_indices(keys):
    """Match shot, native exposure, column and boundary without assuming any maximum frame or width."""
    group = keys[:, 2] == 0
    pairs = []
    for branch in (0, 1):
        ii = np.flatnonzero(group & (keys[:, 3] == branch))
        pairs.append(ii[np.lexsort(keys[ii][:, [4, 5, 1, 0]].T)])
    a, b = pairs
    require(len(a) and np.array_equal(keys[a][:, [0, 1, 5, 4]], keys[b][:, [0, 1, 5, 4]]),
            "unmatched opposing chords")
    return a, b


def scores(y, prefix=""):
    y = np.asarray(y)
    if not len(y):
        return {prefix+"n":0}
    require(np.isfinite(y).all(), "invalid residual")
    return {prefix+"n":len(y), prefix+"median":np.median(abs(y)), prefix+"p95":np.percentile(abs(y), 95),
            prefix+"signed":np.median(y)}


def compare(datasets):
    data, keys, w, labels = matrix(datasets)
    A, raw, shift = data[:, 2:], data[:, 0], data[:, 1]
    pg, mount = (np.asarray([d[0][k] for d in datasets])[keys[:, 0]] for k in ("pg", "mount"))
    native = pg != "broadcast"
    group = keys[:, 2]
    modes = dict(position=[0, 1], radii=[2, 3], ring=list(range(4)), stripe=[8, 9], marks=list(range(10)),
                 height=list(range(10, len(labels), 4)), camera=list(range(10, len(labels))),
                 joint=list(range(len(labels))))
    table, splits = [], []
    a, b = paired_indices(keys)
    D = A[b]-A[a]
    # Radius estimates use chords alone. Each shot and each supported exposure within it has equal mass.
    pair_w = np.empty(len(a))
    for ix in zoom.groups(keys[a, 0]):
        _, inv, n = np.unique(keys[a[ix], 1], return_inverse=True, return_counts=True)
        pair_w[ix] = 1./(n[inv]*len(n))
    sel = native[a]
    for control, y in (("working", raw), ("wall", raw-shift)):
        for mode, idx in modes.items():
            beta, condition = solve(A[native], y[native], w[native], idx)
            for target, mask in (("all", native), ("first", native & (group == 0)), ("second", native & (group == 1)),
                                 ("stripe", native & (group == 2)), ("broadcast", ~native)):
                table.append(dict(control=control, trial=mode, target=target, condition=condition,
                                  **dict(zip(labels, beta)), **scores(y[mask], "before_"),
                                  **scores((y-A@beta)[mask], "after_")))
        dy = y[b]-y[a]
        for tag, subset in [("all", sel), ("clear", sel & (keys[a, 8] == 1)),
                            *((str(k), sel & (mount[a] == k)) for k in sorted(set(mount))),
                            *((str(k), pg[a] == k) for k in sorted(set(pg)))]:
            if not subset.any():
                continue
            local_beta, condition = solve(D[subset], dy[subset], pair_w[subset], [2, 3])
            if tag == "all" and control == "working":
                trial = local_beta
            splits.append(dict(control=control, scope=tag, shots=len(np.unique(keys[a[subset], 0])),
                               outer=local_beta[2], mate=local_beta[3], condition=condition,
                               **scores(dy[subset], "before_"), **scores((dy-D@trial)[subset], "after_"),
                               **scores((dy-D@local_beta)[subset], "local_")))
    return trial[2:4], table, splits


def resized(g, paths, metres, delta):
    trial = copy(g)
    trial.paths, trial.tables = g.paths.copy(), {}
    for k, step in zip(paths, delta, strict=True):
        key = g.keys[k]
        p = g.paths[key]
        parameters = list(p["parameters"])
        parameters[3] += .01*step/metres
        require(parameters[3] > 0., "invalid trial radius")
        trial.paths[key] = dict(p, parameters=parameters)
    return trial


def project_chords(g, c, paths, frame, x):
    """Reproject the actual closed curves with rolling shutter. Evaluate at the measured columns."""
    station = np.arange(512)/512.
    xyz = np.vstack([g.exact(g.keys[k], station) for k in paths])
    result = c.project(g.core, np.full(len(xyz), frame), xyz)
    require(not result["status"].any(), "invalid projected chord")
    traces = result["uv"].reshape(len(paths), len(station), 2)
    return np.stack([arc.edges.intersections(trace, x)[:, :, 0] for trace in traces], axis=-1)


def by_chord(g, c, metres, spec, a, raw, fit, records, delta, cameras=()):
    """Exact, fixed-camera trials on all accepted chords, including shots with weak independent wall support."""
    rings = arc.paths(g, spec)[0][:, :2]
    trial = resized(g, rings[0], metres, delta)
    obs = a["obs"]
    mask = accepted(a) & (obs[:, 5] == 1) & (obs[:, 1] < 2)
    obs = obs[mask]
    seen = {r["frame"]:r for r in records}
    result = []
    for ii in zoom.groups(obs[:, 0]*2+obs[:, 1]):
        m = obs[ii]
        j, group = m[0, :2].astype(int)
        r = seen[j]
        if not r["first"]:
            continue
        require(c.pts[j] == r["pts"], "changed chord PTS")
        parts = []
        for branch in (0, 1):
            u = m[m[:, 2] == branch]
            parts.append(u[u[:, 3].argsort()])
        u, v = parts
        require(np.array_equal(u[:, 3], v[:, 3]), "unpaired columns")
        idx = np.stack((u[:, 4], v[:, 4])).astype(int)
        work = raw["site"][idx, 6:8].astype(float)
        error = np.stack((u[:, 7:9], v[:, 7:9]))
        gap = work[1]-work[0]
        require((gap > 0.).all(), "invalid projected separation")
        change = error[1]-error[0]
        tag = ("first", "second")[group]
        for k, boundary in enumerate(("outer", "mate")):
            r[tag+"_"+boundary+"_fraction"] = np.median(change[:, k]/gap[:, k])
            r[tag+"_"+boundary+"_gap"] = np.median(gap[:, k])
        if group:
            continue
        original = project_chords(g, c, rings[0], j, u[:, 3])
        require(np.allclose(work, original, atol=.0001, rtol=0.), "different working projection")
        new = project_chords(trial, c, rings[0], j, u[:, 3])
        traces = [project_chords(model, cam, rings[0], j, u[:, 3]) for model, cam in cameras]
        keep = np.isfinite([new, *traces]).all((0, 1, 3))
        r["lost"] = int((~keep).sum())
        r["trial_n"] = int(keep.sum())
        if not keep.any():
            continue
        base = error[:, keep]
        candidate = base+original[:, keep]-new[:, keep]
        pure = (fit[idx[:, keep], 10] == 0.).all(0)
        r["isolated"] = int(pure.sum())
        modes = {"before":base, "after":candidate}
        if traces:
            for mode, prediction in zip(("control", "refit"), traces, strict=True):
                modes[mode] = base+original[:, keep]-prediction[:, keep]
        for mode, value in modes.items():
            size = value[1]-value[0]
            r[mode+"_size"] = np.median(size.mean(1))
            r[mode+"_mid"] = np.median(value.mean((0, 2)))
            r[mode+"_edge"] = np.median(abs(value))
            r[mode+"_far"] = np.median(value[0])
            r[mode+"_near"] = np.median(value[1])
            if pure.sum() >= 4:
                r[mode+"_isolated_size"] = np.median(size[pure].mean(1))
                r[mode+"_isolated_mid"] = np.median(value[:, pure].mean((0, 2)))
            if r["paired"] and mode in ("before", "after"):
                r[mode+"_stripe_delta"] = r["line"]-r[mode+"_mid"]
        result.append((r, modes, pure))
    for r, _, _ in result:
        if r["second"]:
            # Give the entire fractional gap error of the second ring to a shared y scale as a control.
            for k in ("outer", "mate"):
                r[k+"_excess"] = (r["first_"+k+"_fraction"]-r["second_"+k+"_fraction"])*r["first_"+k+"_gap"]
            if r["paired"]:
                r["line_minus_second"] = r["line"]-r["second_middle"]
    return result


def extra_views(views, identity, out, spec, settings, windows, source):
    """Each broadcast inherits the original resection's own reference view and optical plane."""
    lookup = {v.name:v for v in views}
    ref = identity.parent/"corners"/"result"
    rows = corners.read_rows(ref/"frames.csv")
    extra = identity.parent/"edge_motion"/"broadcast"
    for original, window in [(True, w) for w in settings["windows"]]+[
            (False, w) for w in windows if w["print"] == "reference"]:
        name = str(window["anchor"])
        path = (ref if original else extra)/(name+".npz")
        v = lookup[settings["mounts"][window["mount"]][0]]
        g = field(v.w)
        g.core.motion_projection_threads = 1
        data = arrays(path)
        require(v.mount == window["mount"] and np.array_equal(data["rig"], v.camera().rig),
                "changed broadcast camera reference")
        if original:
            selected = [r for r in rows if r["name"] == name]
            require(np.array_equal([int(r["pts"]) for r in selected], data["pts"]), "broken broadcast clock")
            valid = np.array([r["supported"] == "1" for r in selected])
        else:
            valid = data["checks"][:, -1] > 0.
        metres = v.w["metres"]
        a = replay(g, metres, path, source, settings, spec, window, valid, out)
        dest = out/"broadcast"/path.name
        c = arc.broadcast(g, spec, path, dest, source, settings, window, valid)
        a["rates"] = motion.replay_rates(c, g.core, valid)[0][a["idx"]]
        info = dict(name=name, pg="broadcast", mount=v.mount, depth_mm=v.w.get("marking_depth_mm", 0.))
        yield info, g, c, metres, a


def decisions(v, identity, risk):
    """Reconstruct the sealed material corrections, including the later annulus audit."""
    d = material.load_decisions(v, identity)
    if not risk:
        return d
    pool = material.unpack(arrays(identity/"pool"/(v.name+".npz")))
    for batch, indices in risk.items():
        src = pool[batch]
        reason = np.full(len(src["index"]), "keep", dtype="U20")
        if batch in d:
            reason[material.selected(src)] = d[batch]["reason"]
        take = np.isin(src["index"], indices)
        require(take.sum() == len(indices) and not src["locked"][take].any(), "changed annulus review")
        reason[take] = "mixed"
        d[batch] = dict(src, reason=reason)
    return d


def fresh_packet(g, spec, a, raw):
    """One total unit of squared precision per material and exposure. Do not count the second stripe check twice."""
    rings, band, _ = arc.paths(g, spec)
    obs = a["obs"][accepted(a)]
    take, side = np.where((obs[:, 1] != 2)[:, None] | (np.arange(2) == 0))
    j, group, _, col, index = obs[take, :5].astype(int).T
    pid = np.vstack((rings[:, :2], [band, band]))[group, side]
    y = obs[take, 7+side].astype(float)
    h = group != 2
    y[h] += raw["site"][index[h], 6+side[h]]
    y[~h] += raw["band"][raw["band"][:, 9] > 0][index[~h], 4]
    _, inv, counts = np.unique(j*3+group, return_inverse=True, return_counts=True)
    packet = dict(frame=j, path=pid, uv=np.c_[col, y], weight=1./np.sqrt(counts[inv]),
                  fixed=np.zeros(len(j), bool), keep=np.ones(len(j), bool))
    return packet, obs[take, 9+side]


def paired_cameras(v, spec, identity, risk, delta, fresh):
    """Replay all historical normal equations with the latest decisions. Change only the two trial paths."""
    c, g = v.camera(), field(v.w)
    g.core.motion_projection_threads = 1
    metres = v.w["metres"]
    K, b, _ = material.control_system(v)
    B = house.basis(c, v.settings["step_seconds"])
    history = decisions(v, identity, risk)
    affected, total = [], 0

    def update(system, sign, model, pkt, station):
        if not len(station):
            return system
        rows = house.normal_rows(c, model, pkt, station, B, v.settings, metres)
        return material.alter(*system, sign, rows)

    for batch, edition, a, st in material.packets(v, g, c):
        total += len(st)
        if batch == "current":
            idx, xyz, times, _ = material.trial.clock_probe(g, c, a, st)
        eligible = np.ones(len(st), bool)
        if batch in history:
            ii, revised, s, _ = material.revised(a, st, c, history[batch])
            eligible[ii] = False
            K, b = update((K, b), -1., edition, depth.subset(a, ii), st[ii])
            K, b = update((K, b), 1., edition, revised, s)
            # Rebinding is confined to straight lines. A ring may be removed by an earlier decision.
            require(not np.isin(revised["path"], arc.paths(edition, spec)[0][0, :2]).any(), "new curved binding")
        ids = arc.paths(edition, spec)[0][0, :2]
        rows = np.flatnonzero(eligible & np.isin(a["path"], ids))
        if len(rows):
            affected.append((edition, resized(edition, ids, metres, delta), depth.subset(a, rows), st[rows], batch))

    reference = identity.parent/"zoom"/"controls"/(v.name+".npz")
    if reference.exists():
        sealed = arrays(reference)
        base = material.adjusted(c, B, K, b)
        require(np.array_equal(c.pts, sealed["pts"]) and str(sealed["camera"]) == v.camera_sha and
                np.allclose(base.ctrl, sealed["revised"], atol=1.e-9, rtol=0.), "material replay drift")
    current, trial = (K, b), (K, b)
    for old, new, pkt, st, batch in affected:
        trial = update(trial, -1., old, pkt, st)
        trial = update(trial, 1., new, pkt, st)
    ids = arc.paths(g, spec)[0][0, :2]
    changed = resized(g, ids, metres, delta)
    if fresh is not None:
        current = update(current, 1., g, *fresh)
        trial = update(trial, 1., changed, *fresh)
    ctrl, cand = (material.adjusted(c, B, *system) for system in (current, trial))
    u, z = [cam.project(g.core, idx, xyz, times=times) for cam in (ctrl, cand)]
    require(not (u["status"].any() or z["status"].any()), "lost exposure or midpoint")
    displacement = np.linalg.norm(u["uv"]-z["uv"], axis=1)
    clock = dict(name=v.name, pg=v.pg, mount=v.mount, frames=len(c.pts), middle=len(c.pts)-1, original=total,
                 changed=sum(len(t[3]) for t in affected), measured=0 if fresh is None else len(fresh[1]),
                 exposure_max=displacement[::2].max(), midpoint_max=displacement[1::2].max(initial=0.))
    # Compare the same original normal directions, including the horizontal tangencies missed by y chords.
    original, sides = [], {}
    for old, new, pkt, st, batch in affected:
        j, pid = pkt["frame"], pkt["path"]
        uv, n, _, _, status = material.geometry(old, ctrl, pid, st, j)
        uv2, _, _, _, status2 = material.geometry(new, cand, pid, st, j)
        require(not (status.any() or status2.any()), "lost historical edges")
        original.append(np.c_[abs(n[:, 0]), np.sum(n*(pkt["uv"]-uv), axis=1), np.sum(n*(pkt["uv"]-uv2), axis=1)])
        for i in np.flatnonzero(abs(n[:, 0]) >= .8):
            # Project a small outward displacement with the camera fixed to orient the brightness step.
            curve = old.paths[old.keys[pid[i]]]
            xyz0 = old.exact(old.keys[pid[i]], st[i:i+1])
            radial = xyz0.copy()
            radial[:, :2] += .01*(xyz0[:, :2]-np.asarray(curve["parameters"][:2]))
            p = ctrl.project(old.core, np.repeat(j[i], 2), np.vstack((xyz0, radial)))
            require(not p["status"].any(), "cannot orient old edge")
            bright = n[i]*np.sign((p["uv"][1]-p["uv"][0])@n[i])
            if curve["label"].endswith(":middle"):
                bright *= -1.
            sides.setdefault(j[i], []).append(dict(name=v.name, pg=v.pg, mount=v.mount, batch=batch,
                row=pkt["row"][i], frame=j[i], pts=c.pts[j[i]], label=curve["label"], station=st[i],
                x=pkt["uv"][i, 0], y=pkt["uv"][i, 1], nx=bright[0], ny=bright[1],
                control=original[-1][i, 1], refit=original[-1][i, 2]))
    side_rows = []
    if sides:
        for j, image, boxes in local.native(v, c, np.array(sorted(sides))):
            for r in sides[j]:
                row = arc.side_contrast(image, boxes, np.array([r["x"], r["y"]]), np.array([r["nx"], r["ny"]]))
                side_rows.append(dict(r, **row))
        require(len(side_rows) == sum(map(len, sides.values())), "missing side examination")
    historical = np.vstack(original) if original else np.empty((0, 3))
    return clock, (g, ctrl), (changed, cand), historical, side_rows


def fresh_errors(spec, packet, cameras):
    if packet is None or not len(packet[1]):
        return {}
    a, s = packet
    paths = a["path"]
    rings, band, _ = arc.paths(cameras[0][0], spec)
    results = []
    for model, cam in cameras:
        uv, n, _, _, status = material.geometry(model, cam, paths, s, a["frame"])
        require(not status.any(), "failed paired projection")
        if not results:
            reference = n
        results.append(np.sum(reference*(a["uv"]-uv), axis=1))
    value = np.column_stack(results)
    return {label:value[np.isin(paths, ids)] for label, ids in zip(("first", "second", "stripe"), (*rings, [band]))}


def check_trial(v, identity, risk, out, spec, delta, records):
    src = out/"native"/(v.name+".npz")
    g = field(v.w)
    fresh = None
    if records:
        raw, a = arrays(src), arrays(out/"rays"/src.name)
        fit = arrays(out/"fit"/src.name)["measurements"]
        fresh = fresh_packet(g, spec, a, raw)
    clock, ctrl, cand, old, sides = paired_cameras(v, spec, identity, risk, delta, fresh)
    checks = fresh_errors(spec, fresh, (ctrl, cand))
    checks["historical"] = old[:, 1:]
    checks["historical_horizontal_normal"] = old[old[:, 0] >= .8, 1:]
    checks["historical_vertical_normal"] = old[old[:, 0] <= .6, 1:]
    checks["side_supported"] = np.array([[r["control"], r["refit"]] for r in sides
                                         if r["state"] == "supported"]).reshape(-1, 2)
    paired = []
    if records:
        paired = by_chord(g, v.camera(), v.w["metres"], spec, a, raw, fit, records, delta, (ctrl, cand))
    return clock, checks, paired, sides


def report(groups, checks, paired, records):
    """Exact projection results. All comparisons use the intersection of available columns for both trials."""
    support, errors, readings = [], [], []
    for label, select in groups:
        part = [r for r in records if select(r)]
        chords = [(r, values, m) for r, values, m in paired if select(r)]
        tests = [r for r in part if r["first"]]
        item = dict(scope=label, exposures=len(part), shots=len({r["name"] for r in tests}),
                    first=len(tests), anchored=sum(r["wall"] for r in tests),
                    double=sum(r["second"] for r in tests), stripe=sum(r["paired"] for r in tests),
                    triple=sum(r["triple"] for r in tests), rapid_out=sum(r["zoom"] <= -.6 for r in tests),
                    isolated=sum(r.get("isolated", 0) >= 4 for r in tests),
                    columns=sum(r["first_n"] for r in tests), lost=sum(r["lost"] for r in tests),
                    below_four=sum(r["trial_n"] < 4 for r in tests))
        for k in ("first_middle", "first_size", "first_blur", "first_ink_width", "first_outer_size",
                  "first_mate_size", "before_isolated_mid", "before_isolated_size", "after_isolated_mid",
                  "after_isolated_size", "first_minus_second", "line_minus_first", "after_stripe_delta",
                  "outer_excess", "mate_excess", "control_mid", "refit_mid", "line_minus_second"):
            values = [r[k] for r in tests if k in r]
            if values:
                item[k] = np.median(values)
        for k in ("line_minus_first", "line_minus_second", "first_minus_second", "line", "first_middle", "second_middle"):
            values = [r[k] for r in tests if r["triple"]]
            if values:
                item["triple_"+k] = np.median(values)
        for tag, k1, k2 in (("stripe_check", "line", "line_control"), ("crossing", "first_middle", "first_no_cross_mid"),
                            ("peak", "first_outer_mid", "first_simple_mid")):
            values = [r[k1]-r[k2] for r in tests if k1 in r]
            item.update(scores(values, tag+"_"))
        support.append(item)
        for mode in ("before", "after", "control", "refit"):
            values = [(data[mode], mask) for _, data, mask in chords if mode in data]
            if not values:
                continue
            full = np.concatenate([q for q, _ in values], axis=1)
            clear = np.concatenate([m for _, m in values])
            errors.append(dict(scope=label, mode=mode, exposures=len(values), **scores(full.ravel(), "edge_"),
                               **scores((full[1]-full[0]).ravel(), "size_"), **scores(full[:, clear].ravel(), "clear_"),
                               **scores(full[0].ravel(), "far_"), **scores(full[1].ravel(), "near_")))
        if label in ("rapid_out", "rapid_in", "broadcast"):
            continue
        batch = [a for clock, a, _, _ in checks if select(clock)]
        for tag in sorted({k for q in batch for k in q}):
            values = np.vstack([a[tag] for a in batch if tag in a])
            if len(values):
                readings.append(dict(scope=label, material=tag, **scores(values[:, 0], "control_"),
                                     **scores(values[:, 1], "refit_")))
    return support, errors, readings


def run_trials(views, identity, out, spec, extra, plan, workers):
    samples, datasets = {}, []
    def add(info, a):
        name = info["name"]
        require(name not in samples, "repeated sample")
        fit = arrays(out/"fit"/(name+".npz"))["measurements"]
        records, obs, rays = describe(info, a, fit)
        samples[name] = records
        datasets.append((dict(info, idx=a["idx"], fx=a["fx"]), obs, rays))

    for info, g, c, metres, a in extra:
        add(info, a)
    for v, row in zip(views, plan, strict=True):
        if row["window"]:
            add(dict(name=v.name, mount=v.mount, pg=v.pg, depth_mm=v.w.get("marking_depth_mm", 0.)),
                arrays(out/"rays"/(v.name+".npz")))
    datasets.sort(key=lambda d:d[0]["name"])
    delta, models, splits = compare(datasets)
    print("radius contrast (cm)", delta, flush=True)
    risk = {}
    for r in corners.read_rows(identity.parent/"zoom"/"annular.csv"):
        risk.setdefault(r["name"], {}).setdefault(r["batch"], []).append(int(r["index"]))

    def task(v):
        return check_trial(v, identity, risk.get(v.name, {}), out, spec, delta, samples.get(v.name))

    with ThreadPoolExecutor(workers) as pool:
        checks = list(pool.map(task, views))
    clocks = [r[0] for r in checks]
    totals = {k:sum(q[k] for q in clocks) for k in ("original", "frames", "middle", "changed", "measured")}
    expected = read(identity.parent/"zoom"/"materials.json")["totals"]
    require((totals["original"], totals["frames"], totals["middle"]) ==
            (expected["rows"], expected["frames"], expected["midpoints"]), "incomplete PTZ support")
    paired = [item for _, _, by_shot, _ in checks for item in by_shot]
    sides = [item for _, _, _, series in checks for item in series]
    for info, g, c, metres, a in extra:
        name = info["name"]
        raw = arrays(out/"broadcast"/(name+".npz"))
        fit = arrays(out/"fit"/(name+".npz"))["measurements"]
        paired.extend(by_chord(g, c, metres, spec, a, raw, fit, samples[name], delta))
    records = [r for series in samples.values() for r in series]
    programmes = sorted({v.pg for v in views})
    mounts = sorted({v.mount for v in views})
    groups = [("all", lambda r:r["pg"] != "broadcast")]
    groups += [(k, lambda r, k=k:r["pg"] == k) for k in programmes+["broadcast"]]
    groups += [(k, lambda r, k=k:r["pg"] != "broadcast" and r["mount"] == k) for k in mounts]
    groups += [("rapid_out", lambda r:r["pg"] != "broadcast" and r["zoom"] <= -.6),
               ("rapid_in", lambda r:r["pg"] != "broadcast" and r["zoom"] >= .6)]
    support, errors, readings = report(groups, checks, paired, records)
    require(sum(r["first"] for r in records) == len(paired), "lost entire chord exposure")
    tables = dict(coverage=plan, exposures=records, support=support, trials=models, chords=splits, clock=clocks,
                  exact=errors, normals=readings, sides=sides, columns=column_table(records))
    for name, rows in tables.items():
        csv_file(out/(name+".csv"), rows)
    files = [out/(name+".csv") for name in tables]
    for name, series in samples.items():
        folder = "broadcast" if series[0]["pg"] == "broadcast" else "native"
        files += [out/d/(name+".npz") for d in (folder, "fit", "stripe", "rays")]
        if folder == "native":
            files.append(out/folder/(name+".json"))
    return dict(totals=totals, shots=len(views), programmes=programmes, comparison=support[0],
                radius_cm=delta.tolist(), hashes={p.relative_to(out).as_posix():digest(p) for p in files})


def inputs_for(views, identity, root, spec_file):
    previous, ref, parent = (identity.parent/s for s in ("edge_motion", "corners/result", "zoom"))
    corner_file = root/"ptz_ice_corners.json"
    replay_file = root/"ptz_edge_motion.json"
    settings = read(corner_file)
    excluded = corners.ranges(root, {v.pg for v in views}, settings)
    corner_key = dict(code=digest(Path(corners.__file__)), config=digest(corner_file),
                      depth=digest(identity.parent/"depth"/"summary.json"), excluded=list(excluded),
                      projection=digest(Path(corners.resection.__file__)))
    excluded.extend([w["first"], w["last"]+settings["step"]] for w in settings["windows"])
    edge_key = dict(zoom=digest(parent/"summary.json"), review=digest(Path(edge.__file__)),
                    fit=digest(Path(motion.__file__)), broadcast=motion.broadcast_key(corner_file, replay_file),
                    excluded=excluded)
    base = read(parent/"summary.json")
    require(base["key"] == dict(code=digest(Path(zoom.__file__)), controls=digest(parent/"materials.json"),
                                 physical=digest(Path(grazing.__file__))), "changed motion control")
    for path, key in ((ref/"observations.json", corner_key), (previous/"summary.json", edge_key)):
        meta = read(path)
        require(meta["key"] == key and all(digest(path.parent/k) == val for k, val in meta["hashes"].items()),
                "changed resection or source measurements")
    key = dict(previous=digest(previous/"summary.json"), corners=digest(ref/"observations.json"),
               identity=digest(identity/"summary.json"), fit=digest(Path(__file__)), spec=digest(spec_file),
               planes={v.name:v.w.get("marking_depth_mm", 0.) for v in views},
               review=digest(Path(arc.__file__)), scan=arc.scan_key())
    return key, settings, read(replay_file)["windows"]


def run(args):
    views, identity, cfg, inputs, _ = material.context(args)
    material.confirmed(identity, inputs)
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    spec_file = root/"ptz_arc_scale.json"
    spec = read(spec_file)
    require(spec["schema"] == "rinkspace.ptz-arc-scale/1" and len(set(spec["outer"])) == 2
            and spec["band"] != spec["crossing"], "invalid paired-arc model")
    out = (identity.parent/"arc_scale").resolve()
    require(out.parent == identity.parent and out.name == "arc_scale", "bad arc-scale output")
    for part in ("native", "broadcast", "fit", "stripe", "rays"):
        (out/part).mkdir(exist_ok=True, parents=True)
    key, settings, windows = inputs_for(views, identity, root, spec_file)
    media = (AssetStore(Path.cwd()).data/"events"/root.name/"media"/"originals").resolve()
    source = (media/settings["source"]).resolve()
    require(source.parent == media and digest(source) == settings["sha256"], "wrong broadcast")
    receipt = out/"summary.json"
    if receipt.exists():
        meta = read(receipt)
        require(meta["key"] == key and all(digest(out/k) == val for k, val in meta["hashes"].items()),
                "changed arc-scale result")
        print("verified paired arcs", meta["totals"], flush=True)
        return 0
    zoom.restore(views, identity, identity.parent/"zoom", cfg, args.workers)

    def acquire(v):
        row = arc.scan(v, spec, out)
        if row["window"]:
            registered(v, out, spec, identity, key["identity"])
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        plan = list(pool.map(acquire, views))
    extra = list(extra_views(views, identity, out, spec, settings, windows, source))
    result = run_trials(views, identity, out, spec, extra, plan, args.workers)
    save_json(receipt, dict(key=key, **result))
    print("paired arcs", result["totals"], flush=True)
    return 0
