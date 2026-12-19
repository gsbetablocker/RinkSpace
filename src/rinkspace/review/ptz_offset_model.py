"""Diagnose a local common PTZ response on measured material cells. No camera is saved."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linprog

from .ptz_conflicts import minimax
from .ptz_geometry import field
from .ptz_inputs import camera, require
from .ptz_offset_controls import INK
from .ptz_quality_replay import trial

# One vector per wall cell. Ice cells start at 4, with separate outward signs.
CELL = ("frame", "family", "column", "size", "x", "y", "registered", "previous", "pan", "tilt", "zoom")
WALL = ("top", "foot", "ink_y", "ink_x")
MINIMUM = ("frame", "material", "wall", "joint", "all_ice", "nonlinear", "size", "other",
           "local", "wall_local", "wall_nonlinear", "rail_only", "rail_joint")
FIT = ("pan", "tilt", "zoom", "ratio", "rms", "p90", "nonlinear", "valid")


def read_samples(path):
    with np.load(path) as data:
        return {k:data[k] for k in data.files if k not in ("raw", "state", "shape")}


def responses(f, c, a, fx, ice=False):
    frame, xyz, n = a["frame"], a["xyz"], a["normal"]
    q = c.project(f.core, frame, xyz, jac=ice)
    require(not q["status"].any(), "projection failed")
    offset = np.sum((a["uv"]-q["uv"])*n, axis=1)
    jac = []
    for step in np.eye(3)*1.e-6:
        plus, minus = (replace(c, ctrl=c.ctrl+sign*step).project(f.core, frame, xyz) for sign in (1., -1.))
        require(not (plus["status"] | minus["status"]).any(), "invalid PTZ response")
        jac.append(np.sum((plus["uv"]-minus["uv"])*n, axis=1)/2.e-6)
    scale = np.c_[fx[frame], fx[frame], np.full(len(frame), 960.)]
    result = np.stack(jac, axis=1)/scale
    require(np.isfinite(result).all() and np.isfinite(offset).all(), "invalid local coordinates")
    if not ice:
        return offset, result, q["uv"]
    # In-plane outward unit vector, including the rotated ellipse.
    unit = np.empty_like(xyz)
    for p in np.unique(a["path"]):
        k = a["path"] == p
        key = f.keys[p]
        tangent = f.at(key, a["station"][k])[1]
        outward = tangent[:, [1, 0, 2]]*[1., -1., 0.]
        centre = f.paths[key]["parameters"][:3]
        outward *= np.sign(np.sum((xyz[k]-centre)*outward, axis=1))[:, None]
        unit[k] = outward/np.linalg.norm(outward, axis=1)[:, None]
    gain = np.sum(n*np.einsum("ijk,ik->ij", q["jacobian_xyz"], unit), axis=1)
    require(np.isfinite(gain).all(), "nonfinite paint response")
    return offset, result, q["uv"], gain


def families(a, ice):
    n = a["normal"]
    if ice:
        return np.where(abs(n[:, 1]) >= .85, 4+2*a["material"]+(n[:, 1] > 0), -1)
    ink = np.where(abs(n[:, 1]) >= .85, 2, np.where(abs(n[:, 0]) >= .85, 3, -1))
    return np.where(a["kind"] == INK, ink, a["kind"])


def cells(a, previous, jac, ice=False):
    """Cluster by exposure, independent material, direction and 320-pixel strip."""
    fam = families(a, ice)
    u = a["uv"]
    j = np.arange(len(u))
    axis = (fam != 3).astype(int)
    # A positive pixel points down, or right on the vertical ink edges.
    factor = 1./np.where(fam >= 0, a["normal"][j, axis], 1.)
    registered = ((u-a["base"])*a["normal"]).sum(1)*factor
    raw = np.c_[u, registered, previous*factor, jac*factor[:, None]]
    key = a["frame"]*10000+fam*10+(u[:, 0]//320).astype(int)
    ids = j[fam >= 0]
    order = ids[np.argsort(key[ids], kind="stable")]
    out, groups = [], []
    for ii in np.split(order, np.flatnonzero(np.diff(key[order]))+1):
        if len(ii) < 2:
            continue
        first = ii[0]
        kind = fam[first]
        limit = 2 if kind < 2 else 3
        if len(ii) < limit:
            continue
        # Reject competing glyph strokes without pulling the centre towards zero.
        value = raw[ii, 2]
        sel = ii[abs(value-np.median(value)) <= 2.5]
        if len(sel) < max(limit, .6*len(ii)) or np.ptp(u[sel], axis=0).max() < 12.:
            continue
        out.append([a["frame"][first], kind, u[first, 0]//320, len(sel), *raw[sel].mean(0)])
        groups.append(sel)
    return np.array(out).reshape(-1, len(CELL)), groups, factor


def by_frame(frame):
    order = np.argsort(frame, kind="stable")
    return {int(frame[g[0]]):g for g in np.split(order, np.flatnonzero(np.diff(frame[order]))+1) if len(g)}


def fit_wall(wall):
    """Solve with equal cell weight. Require observed rail depth and lateral leverage."""
    family = wall[:, 1]
    if (len(wall) < 6 or np.ptp(wall[:, 4]) < 480. or (family == 0).sum() < 2
            or (family == 1).sum() < 2 or not (family == 3).any()):
        return None
    design, error = wall[:, 8:], wall[:, 7]
    d, _, rank, s = np.linalg.lstsq(design, error, rcond=None)
    if rank < 3 or s[-1]/s[0] < 1./30. or abs(d).max() > 20.:
        return None
    rem = error-design@d
    rms = np.sqrt(np.mean(rem**2))
    tail = np.percentile(abs(rem), 90)
    return d, s[-1]/s[0], rms, tail, np.linalg.pinv(design)


def exact(f, cam, a, base, ids, d, scale):
    trial_cam = replace(cam, ctrl=cam.ctrl+d/scale)
    q = trial_cam.project(f.core, a["frame"][ids], a["xyz"][ids])
    require(not q["status"].any(), "invalid diagnostic perturbation")
    return np.sum((q["uv"]-base[ids])*a["normal"][ids], axis=1)


def verify_minimum(f, c, scale, cells, groups, a, base, factor, d):
    """Evaluate the winning common shift through the actual nonlinear rolling projection."""
    ids = np.concatenate(groups)
    step = exact(f, c, a, base, ids, d, scale)*factor[ids]
    counts = np.array(list(map(len, groups)))
    correction = np.add.reduceat(step, np.r_[0, np.cumsum(counts)[:-1]])/counts
    return float(np.max(abs(cells[:, 7]-correction)))


def bounded(rows):
    """Limit all three normalized diagnostic control changes, including underdetermined directions."""
    jac, err = rows[:, 8:], rows[:, 7]
    both = np.vstack([jac, -jac])
    r = linprog([0., 0., 0., 1.], np.c_[both, -np.ones(len(both))], np.r_[err, -err],
                bounds=[(-20., 20.)]*3+[(0., None)], method="highs")
    require(r.success, "bounded PTZ test")
    return r.x[:3], r.x[3]


def conflicts(f, c, scale, i, mat, a, base, factor, z, groups, frame):
    """Best possible common response on the wall, then adding one ice contour and all ice."""
    sub = z[frame]
    kind = sub[:, 1].astype(int)
    wall = kind < 4
    source = ((kind-4)//2 == mat) & ~wall
    if not source.any() or (kind == 0).sum() < 2 or (kind == 1).sum() < 2 or not (kind == 3).any():
        return None
    if np.linalg.matrix_rank(sub[wall, 8:]) != 3:
        return None
    def solve(rows):
        return minimax(rows[:, 8:], -rows[:, 7])
    joint = wall | source
    _, mm = solve(sub[joint])
    d, local = bounded(sub[joint])
    dw, local_wall = bounded(sub[wall])
    actual = verify_minimum(f, c, scale, sub[joint], [groups[k] for k in frame[joint]], a, base, factor, d)
    wall_actual = verify_minimum(f, c, scale, sub[wall], [groups[k] for k in frame[wall]], a, base, factor, dw)
    rail = kind < 2
    return [i, mat, solve(sub[wall])[1], mm, solve(sub)[1], actual, abs(d).max(), int((~joint).sum()),
            local, local_wall, wall_actual, solve(sub[rail])[1], solve(sub[rail | source])[1]]


def plane_crossings(xy, slots, centreline, tangent, outward):
    """Intersect adjacent measured ground segments with the same frozen normals in every view."""
    k = np.flatnonzero(np.diff(slots) == 1)
    if not len(k):
        return np.empty((0, 4))
    v = xy[k+1]-xy[k]
    span = np.linalg.norm(v, axis=1)
    direction = v@tangent.T
    t = (np.sum(centreline*tangent, axis=1)-xy[k]@tangent.T)/np.maximum(direction, 1.e-9)
    ok = ((t >= 0.) & (t < 1.) & (span[:, None] <= .15) & (span[:, None] >= .005)
          & (direction >= .6*span[:, None]) & (outward[slots[k]]@outward.T >= .85))
    i, j = np.nonzero(ok & (ok.sum(0) == 1))
    delta = xy[k[i]]+t[i, j, None]*v[i]-centreline[j]
    return np.c_[j, 1000.*np.sum(delta*outward[j], axis=1), slots[k[i]], t[i, j]]


def normal_grid(f, pid, metres):
    key = f.keys[pid]
    p = f.paths[key]
    size = 128 if p["kind"] == 6 else 256
    curve, slope = f.at(key, (np.arange(size)+.5)/size)
    tangent = slope[:, :2]/np.linalg.norm(slope[:, :2], axis=1)[:, None]
    normal = tangent[:, ::-1]*[1., -1.]
    normal *= np.sign(np.sum(normal*(curve[:, :2]-p["parameters"][:2]), axis=1))[:, None]
    return curve[:, :2]*metres, tangent, normal


def ground(f, c, a, n, frames, metres):
    from .ptz_geometry import on_ice
    grid = [normal_grid(f, p, metres) for p in a["paths"]]
    rows = []
    verified = (n["gain"] >= 5.) & (n["sensitivity"] <= 4.)
    for i in np.flatnonzero(n["fit"][:, -1]):
        k = frames[i][verified[frames[i]]]
        if len(k) < 2:
            continue
        scale = [n["fx"][i], n["fx"][i], 960.]
        cam = replace(c, ctrl=c.ctrl+n["fit"][i, :3]/scale)
        xy, _ = on_ice(f.core, cam, a["frame"][k], a["uv"][k])
        valid = np.isfinite(xy).all(1)
        for m in np.unique(a["material"][k]):
            use = valid & (a["material"][k] == m)
            sample = plane_crossings(xy[use]*metres, a["slot"][k[use]], *grid[m])
            if len(sample):
                rows.append(np.c_[np.tile([i, m], (len(sample), 1)), sample])
    return np.vstack(rows) if rows else np.empty((0, 6))


def evaluate(w, previous, ice, wall):
    require(np.array_equal(ice["pts"], wall["pts"]), "exposure mismatch")
    with np.load(w["camera"]) as p:
        registered = camera(p, w)
    c, f = trial(registered, previous), field(w)
    require(np.array_equal(c.rig, registered.rig) and np.array_equal(c.pts, ice["pts"]), "changed rig")
    fx = c.pose(f.core, c.time)["fx"]
    fit = np.full((len(fx), len(FIT)), np.nan)
    fit[:, -1] = 0.
    empty = np.empty((0, len(CELL)))
    initial = dict(pts=c.pts, fx=fx, fit=fit, cells=empty, minimum=np.empty((0, len(MINIMUM))),
                   ground=np.empty((0, 6)))
    if not len(ice.get("frame", [])):
        return initial
    err, jac, uv0, gain = responses(f, c, ice, fx, True)
    prior = np.sum((ice["uv"]-ice["base"])*ice["normal"], axis=1)
    z, groups, factor = cells(ice, err, jac, True)
    initial.update(cells=z, registered=prior, previous=err, gain=gain/w["metres"], jac=jac,
                   response=np.full(len(err), np.nan), sensitivity=np.full(len(err), np.nan))
    if not len(wall.get("frame", [])):
        return initial
    we, wj, uv1 = responses(f, c, wall, fx)
    wc, wg, wf = cells(wall, we, wj)
    used = np.zeros(len(we), bool)
    if wg:
        used[np.concatenate(wg)] = True
    z = np.vstack([z, wc])
    initial.update(cells=z, wall_used=used, wall_previous=we)
    merged = {k:np.concatenate((ice[k], wall[k])) for k in ("frame", "normal", "xyz")}
    base = np.vstack([uv0, uv1])
    both = np.r_[factor, wf]
    groups.extend([v+len(err) for v in wg])
    frames = by_frame(ice["frame"])
    tests = []
    for i, frame in by_frame(z[:, 0]).items():
        scale = np.array([fx[i], fx[i], 960.])
        for mat in np.flatnonzero(ice["required"][i]):
            check = conflicts(f, c, scale, i, mat, merged, base, both, z, groups, frame)
            if check is not None:
                tests.append(check)
        if i not in frames:
            continue
        ids = frame[z[frame, 1] < 4]
        result = fit_wall(z[ids])
        if result is None:
            continue
        d, ratio, rms, tail, pinv = result
        idx = frames[i]
        actual = exact(f, c, ice, uv0, idx, d, scale)
        diff = abs(actual-jac[idx]@d).max()
        good = rms <= 1.6 and tail <= 2.5 and diff <= .1
        fit[i] = [*d, ratio, rms, tail, diff, float(good)]
        if good:
            initial["response"][idx] = actual
            initial["sensitivity"][idx] = np.sum(abs(jac[idx]@pinv), axis=1)
    initial["minimum"] = np.array(tests).reshape(-1, len(MINIMUM))
    initial["ground"] = ground(f, c, ice, initial, frames, w["metres"])
    return initial
