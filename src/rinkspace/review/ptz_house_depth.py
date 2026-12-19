"""Same-exposure tests of apparent marking height with the working and guarded PTZ."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_anchors as anchors, ptz_house_edges as edges
from .ptz_audit import save_json
from .ptz_geometry import field, residuals
from .ptz_inputs import digest, frames, read, require
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_house_fit as house, ptz_house_local as local, ptz_house_support as support

STATIONS = np.arange(1, 40)/40.


def peak(a):
    index = a.argmax(1)
    k = index.clip(1, a.shape[1]-2)
    left, mid, right = a[np.arange(len(a))[:, None], k[:, None]+[-1, 0, 1]].T
    step = .5*(right-left)/np.maximum(2*mid-right-left, 1.e-8)
    return index+np.where(index == k, step.clip(-.5, .5), 0.)


def locate(profiles):
    """Find a dark stripe anywhere in the search interval, with no penalty for distance from zero."""
    p = gaussian_filter1d(profiles.astype(float), 1.15, axis=2)
    raw = np.median(p, axis=1)
    def score(x, span):
        return .5*(x[..., 14-span:55-span]+x[..., 14+span:55+span])-x[..., 14:55]
    response = score(raw, 8)
    pos = peak(response)
    alt = peak(score(raw, 12))
    k = np.arange(len(pos))
    m = np.rint(pos).astype(int)
    grad = np.gradient(raw, axis=1)
    off = np.arange(1, 11)
    left, right = [-s*grad[k[:, None], m[:, None]+14-s*off] for s in (1, -1)]
    a, b = left.argmax(1), right.argmax(1)
    width = a+b+2
    shift = pos-20.
    dip = response[k, m]
    contrast = np.minimum(raw[k, m+6], raw[k, m+22])-raw[k, m+14]
    shoulder = .5*(b-a)+m
    strips = peak(score(p, 8).reshape(-1, 41)).reshape(len(pos), 3)
    agreement = (abs(strips-pos[:, None]) <= 2.).sum(1)
    rival = np.max(np.where(abs(np.arange(41)-pos[:, None]) > 6., response, -np.inf), axis=1)
    good = ((abs(shift) < 19.) & (abs(pos-alt) <= 1.5) & (abs(shoulder-pos) <= 1.5)
            & (contrast >= 2.5) & (dip >= 3.5) & (dip-rival >= 1.25) & (agreement >= 2)
            & (np.minimum(left[k, a], right[k, b]) >= .5) & (width >= 3) & (width <= 16))
    return np.c_[shift, shoulder-20., alt-20., width, dip, good]


def grid(v, g, c, ids):
    """Independent station lattice, including exposures without earlier readings."""
    groups = defaultdict(list)
    for label, pid in enumerate(ids):
        xyz, tangent = g.at(g.keys[pid], STATIONS)
        for start in range(0, len(c.pts), 256):
            fr = np.arange(start, min(len(c.pts), start+256))
            j = np.repeat(fr, len(xyz))
            p = c.project(g.core, j, np.tile(xyz, (len(fr), 1)), jac=True)
            keep = (p["status"] == 0) & (p["uv"] > 36.).all(1) & (p["uv"] < [1883., 1043.]).all(1)
            ii = np.flatnonzero(keep)
            st = ii % len(xyz)
            u = np.einsum("nij,nj->ni", p["jacobian_xyz"][ii], tangent[st])
            n = anchors.normalize(u)
            # Do not count many nearly coincident samples of a short projected strip.
            ready = np.linalg.norm(u, axis=1) >= 320.
            for frame in np.unique(j[ii[ready]]):
                take = ready & (j[ii] == frame)
                if take.sum() >= 5:
                    groups[int(frame)].append(np.c_[np.full(take.sum(), label), st[take],
                                                      p["uv"][ii[take]], n[take]])
    return groups


def rescan(planes, boxes, values):
    """Measure separate ridge and flank centres in three strips, with mask and exposure checks."""
    p = np.vstack(values)
    xy, n = p[:, 2:4], p[:, 4:6]
    t = n[:, ::-1]*[-1., 1.]
    width = 35.*abs(n)+4.*abs(t)
    valid = ~edges.footprint(xy, width, boxes) if boxes is not None else np.zeros(len(n), bool)
    out = np.zeros((len(n), 7))
    if valid.any():
        offsets = np.array([-3., 0., 3.])[None, :, None, None]*t[valid, None, None]
        loc = xy[valid, None, None]+offsets+np.arange(-34, 35)[None, None, :, None]*n[valid, None, None]
        strip = cv2.remap(planes[0], loc.reshape(-1, 69, 2).astype("f"), None, cv2.INTER_LINEAR)
        out[valid, :6] = locate(strip.reshape(-1, 3, 69))
        out[valid, 6] = 1.
    good = out[:, 5] > 0.
    counts = np.zeros(len(p), int)
    for label in np.unique(p[:, 0]):
        jj = np.flatnonzero(good & (p[:, 0] == label))
        if not len(jj):
            continue
        # Neighbouring parts must support the same stripe, allowing a small slope.
        d = abs(out[jj, 0, None]-out[jj, 0])
        gap = abs(p[jj, 1, None]-p[jj, 1])
        counts[jj] = (d <= 1.75+.12*gap).sum(1)
    return np.c_[p[:, :2], out, counts]


def paths(g, cfg):
    lookup = {p["label"]:i for i, p in enumerate(g.paths.values())}
    rings = [m+":"+tag for m in cfg["circles"] for tag in ("middle", "outer")]
    names = rings+cfg["transverse"]+cfg["lines"]
    require(len(names) == len(set(names)) and all(label in lookup for label in names), "ice depth paths")
    ids = np.array([lookup[name] for name in names])
    for k, pid in enumerate(ids):
        p = g.paths[g.keys[pid]]
        require(p["layer"] == "ice" and p["kind"] == int(k < len(rings)), "wrong material type")
    return ids


def eligible(a, ids):
    active = np.isin(a["path"], ids) & ~a["fixed"] & a["keep"]
    for key in ("trim_inferred", "ring_ambiguous", "patch_ambiguous"):
        if key in a:
            active &= ~a[key]
    if "crossing" in a:
        active &= a["crossing"] < 0
    return active


def subset(a, take):
    return {k:a[k][take] for k in ("frame", "path", "row", "uv", "keep", "weight", "fixed")}


def measure(v, cfg):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    ids = paths(g, cfg)
    ring_count = 2*len(cfg["circles"])
    scans = grid(v, g, c, ids[ring_count:ring_count+len(cfg["transverse"])])
    _, _, a, st = next(house.packets(v, g, c))
    direct = eligible(a, ids)
    targets = direct & np.isin(a["path"], ids[:ring_count+1])
    shots = np.unique(np.r_[a["frame"][targets], np.asarray(list(scans), int)])
    take = np.flatnonzero(direct & np.isin(a["frame"], shots))
    take = take[np.argsort(a["frame"][take], kind="stable")]
    d = subset(a, take)
    signal = np.zeros((len(take), 3))
    if len(take):
        xyz, t, _ = house.support(g, d, st[take], cfg["circles"][0])
        p = c.project(g.core, d["frame"], xyz, jac=True)
        require(not p["status"].any(), "unprojectable depth support")
        n = anchors.normalize(np.einsum("nij,nj->ni", p["jacobian_xyz"], t))
        sign = np.zeros(len(take))
        for k, pid in enumerate(ids[:ring_count]):
            ix = np.flatnonzero(d["path"] == pid)
            if not len(ix):
                continue
            # Use the actual optical plane, including any per-programme depth.
            center = g.exact(g.keys[pid], np.array([0., .5])).mean(0)
            z = c.project(g.core, d["frame"][ix], np.tile(center, (len(ix), 1)))
            require(not z["status"].any(), "cannot orient arc")
            direction = np.sign(np.sum((z["uv"]-p["uv"][ix])*n[ix], axis=1))
            sign[ix] = direction*(1. if k % 2 == 0 else -1.)
            require((direction != 0.).all(), "ambiguous inward direction")
    seen, strips = [], []
    if len(shots):
        masks = edges.mask_data(v)
        for first, last in edges.intervals(np.isin(np.arange(len(c.pts)), shots)):
            for i, planes, gate in frames(v.w, c.pts[first:last]):
                j = i+first
                start, end = np.searchsorted(d["frame"], [j, j+1])
                if end == start and j not in scans:
                    continue
                boxes = edges.occlusions(v, c, masks, j, gate)
                if end > start:
                    sl = slice(start, end)
                    signal[sl] = support.verify(planes[0], boxes, d["uv"][sl], n[sl], sign[sl])[:, :3]
                if j in scans:
                    probe = rescan(planes, boxes, scans[j])
                    strips.append(np.c_[np.full(len(probe), j), probe])
                seen.append(j)
    require(np.array_equal(seen, shots), "missing native exposure")
    data = np.vstack(strips) if strips else np.empty((0, 11))
    return dict(pts=c.pts[shots], idx=shots.astype(np.int32), take=take.astype(np.int32),
                row=d["row"].astype(np.int32), state=signal[:, :2].sum(1).astype(np.uint8),
                offset=np.rint(signal[:, 2]*100.).astype(np.int16), grid=data[:, :3].astype(np.int32),
                profile=np.rint(data[:, 3:8]*100.).astype(np.int16), flags=data[:, 8:].astype(np.uint8))


def cached(v, cfg, out):
    dest = out/(v.name+".npz")
    key = dict(camera=v.camera_sha, field=v.w["field"], source=v.w["source_sha256"], mask=v.w["mask_sha256"],
               policy=v.settings["policy"], depth=v.w.get("marking_depth_mm", 0.), normal=digest(house.normal_file(v)),
               config=cfg["digest"], code=local.source_key(measure, paths, eligible, subset, rescan, grid, locate,
                                                       peak, support.verify, support.peaks, edges.occlusions,
                                                       edges.footprint, frames, anchors.normalize, house.packets),
               stations=STATIONS)
    if not dest.exists():
        house.save(dest, **key, **measure(v, cfg))
    z = arrays(dest)
    require(all(np.array_equal(z[k], val) for k, val in key.items()) and
            np.array_equal(z["pts"], v.camera().pts[z["idx"]]), "changed native depth evidence")
    print(v.name, len(z["idx"]), len(z["row"]), len(z["grid"]), flush=True)
    return z


def alternatives(g, c, pid, frame, xy):
    """Distance from a newly found stripe to other modelled ice paths in this exposure."""
    points, starts, labels = [], [], []
    offset = 0
    for k, p in enumerate(g.paths.values()):
        if k == pid or p["layer"] != "ice":
            continue
        tr = g.exact(g.keys[k], np.linspace(0., 1., 25 if p["kind"] == 0 else 97))
        points.append(tr)
        starts.extend(range(offset, offset+len(tr)-1))
        offset += len(tr)
        labels.extend([k]*(len(tr)-1))
    xyz = np.concatenate(points)
    first = np.array(starts)
    labels = np.asarray(labels)
    dist, who = np.full(len(xy), np.inf), np.full(len(xy), -1)
    for j in np.unique(frame):
        ix = np.flatnonzero(frame == j)
        uv = c.project(g.core, np.full(len(xyz), j), xyz)
        a, b = uv["uv"][first], uv["uv"][first+1]
        keep = ((uv["status"][first] == 0) & (uv["status"][first+1] == 0) &
                (np.minimum(a, b) < xy[ix].max(0)+35.).all(1) &
                (np.maximum(a, b) > xy[ix].min(0)-35.).all(1))
        if not keep.any():
            continue
        start = a[keep]
        diff = b[keep]-start
        u = xy[ix, None]-start
        s = np.clip(np.sum(u*diff, axis=2)/np.maximum(1.e-10, np.sum(diff**2, axis=1)), 0., 1.)
        d = np.linalg.norm(u-s[:, :, None]*diff, axis=2)
        dist[ix], who[ix] = d.min(1), labels[keep][d.argmin(1)]
    return dist, who


def walls(frame, J, y, w, nx, size):
    """Camera diagnostic using only directly observed off-ice normals, with rank checks."""
    def sums(values):
        return np.bincount(frame, weights=values, minlength=size)
    enough = (sums(abs(nx) > .6) >= 3) & (sums(abs(nx) < .4) >= 6)
    shift = np.zeros((size, 3))
    for _ in range(5):
        e = y-np.sum(J*shift[frame], axis=1)
        robust = w**2/np.hypot(1., e*w/2.)
        H = np.array([[sums(robust*a*b) for b in J.T] for a in J.T]).transpose(2, 0, 1)
        rhs = np.array([sums(robust*a*y) for a in J.T]).T
        value = np.linalg.eigvalsh(H)
        good = enough & (value[:, 0] > .02) & (value[:, 0]*1.e4 > value[:, -1])
        shift[good] = np.linalg.solve(H[good], rhs[good, :, None])[:, :, 0]
    valid = good & (np.linalg.norm(shift, axis=1) <= 12.)
    shift[~valid] = np.nan
    return shift


def wall_estimate(v, g, c, a, st, idx):
    ids = [i for i, p in enumerate(g.paths.values()) if p["layer"] != "ice"]
    take = np.flatnonzero(eligible(a, ids) & np.isin(a["frame"], idx))
    if not len(take):
        return np.full((len(c.pts), 3), np.nan)
    d = subset(a, take)
    xyz, t, mark = house.support(g, d, st[take], v.settings["house"])
    uv, _, ctrl, _, jac = house.response(c, g, d["frame"], xyz, mark, v.w["metres"])
    n = anchors.normalize(np.einsum("nij,nj->ni", jac, t))
    J = np.einsum("ni,nij->nj", n, ctrl)/np.array([10000., 10000., 1000.])
    y = np.sum((d["uv"]-uv)*n, axis=1)
    return walls(d["frame"], J, y, d["weight"], n[:, 0], len(c.pts))


def design(g, pids, pid, s, xyz, normal_jac):
    """One mm of in-plane shift, ring radius or endpoint spread, and apparent height.

    The optical plane may already have a nonzero height. Radius derivatives
    belong to the XY plane, even when the observed ring has a vertical offset.
    """
    A = np.zeros((len(pid), 5))
    A[:, -1] = normal_jac[:, 2]
    for k in np.unique(pid):
        p = g.paths[g.keys[k]]
        take = pid == k
        v = np.asarray(p["parameters"])
        if p["kind"] == 1:
            A[take, :2] = normal_jac[take, :2]
            radial = (xyz[take, :2]-v[:2])/v[3]
            column = 2+int(np.flatnonzero(pids == k)[0] % 2)
            A[take, column] = np.sum(normal_jac[take, :2]*radial, axis=1)
        else:
            d = v[3:5]-v[:2]
            axis = np.array([d[1], -d[0]])/np.linalg.norm(d)
            axis *= np.sign(axis[np.argmax(abs(axis))])
            A[take, 0] = normal_jac[take, :2]@axis
            A[take, 1] = A[take, 0]*(s[take]-.5)
    return A


def samples(v, cfg, z, guarded, shot):
    g, c = field(v.w), v.camera()
    _, tested = local.trial(v, guarded/"joint")
    g.core.motion_projection_threads = 1
    ids = paths(g, cfg)
    m = len(cfg["circles"])
    _, _, a, st = next(house.packets(v, g, c))
    require(np.array_equal(a["row"][z["take"]], z["row"]), "changed source addresses")
    wall = wall_estimate(v, g, c, a, st, z["idx"])
    good = z["state"] == 2
    ii = z["take"][good]
    use = (z["flags"][:, 2] >= 5) & (z["flags"][:, 0] == 1)
    fr, which, address = z["grid"][use].T
    frame = np.r_[a["frame"][ii], fr]
    if not len(frame):
        return None, []
    pid = np.r_[a["path"][ii], ids[2*m+which]]
    s = np.r_[st[ii], STATIONS[address]]
    xyz, tangent = np.empty((len(s), 3)), np.empty((len(s), 3))
    for k in np.unique(pid):
        take = pid == k
        xyz[take], tangent[take] = g.at(g.keys[k], s[take])
    uv, _, ctrl, _, jac = house.response(c, g, frame, xyz, np.zeros(len(s)), v.w["metres"])
    normal = anchors.normalize(np.einsum("nij,nj->ni", jac, tangent))
    J = np.einsum("ni,nij->nj", normal, jac)*(.001/v.w["metres"])
    A = design(g, ids, pid, s, xyz, J)
    new = tested.project(g.core, frame, xyz)
    require(not new["status"].any(), "invalid comparison camera")
    cam = np.sum(normal*(new["uv"]-uv), axis=1)
    camera = np.einsum("ni,nij->nj", normal, ctrl)/np.array([10000., 10000., 1000.])
    anchored = np.sum(camera*wall[frame], axis=1)
    index = np.empty(len(s), np.int16)
    for k, code in enumerate(ids):
        index[pid == code] = k
    original = np.sum((a["uv"][ii]-uv[:len(ii)])*normal[:len(ii)], axis=1)
    profile = z["profile"][use]*.01
    y = np.r_[original+z["offset"][good]*.01, profile[:, 0]]
    fresh = np.arange(len(frame)) >= len(ii)
    primary = fresh & (index == 2*m)
    d = np.full(len(y), np.inf)
    other = np.full(len(y), -1, int)
    for code in np.unique(pid[fresh]):
        select = fresh & (pid == code)
        d[select], other[select] = alternatives(g, c, code, frame[select],
                                               uv[select]+y[select, None]*normal[select])
    # Keep the competing identity visible in the audit. Do not snap to it.
    conflict = (d < np.maximum(3., np.r_[np.zeros(len(ii)), .5*profile[:, 3]])) & (d < abs(y))
    good_grid = fresh & ~conflict
    serial = frame.astype(np.int64)*len(ids)+index
    if fresh.any():
        count = np.bincount(serial[good_grid], minlength=len(c.pts)*len(ids))
        good_grid &= count[serial] >= 5
    rec = []
    for j in np.unique(frame[primary]):
        sel = primary & (frame == j)
        raw = int(sel.sum())
        candidates = other[sel & conflict]
        label = list(g.paths.values())[np.bincount(candidates).argmax()]["label"] if len(candidates) else ""
        rec.append(dict(name=v.name, mount=v.mount, frame=j, pts=c.pts[j], n=raw,
                        shift=np.median(y[sel]), conflicting=len(candidates), material=label,
                        clean=int(good_grid[sel].sum()), gap=np.min(d[sel])))
    weight = np.r_[a["weight"][ii], np.ones(len(fr))]
    support = (index < 2*m) | (index >= 2*m+len(cfg["transverse"]))
    # Independent grids replace matching line strips for this diagnostic only.
    core = (~fresh & support) | good_grid
    observed = uv+y[:, None]*normal
    observed[:len(ii)] = a["uv"][ii]+z["offset"][good, None]*.01*normal[:len(ii)]
    return dict(frame=frame.astype(np.int32), pts=c.pts[frame], shot=np.full(len(y), shot, np.int16),
                uv=observed.astype("f"), radius=np.r_[a["radius"][ii], np.full(len(fr), .05)].astype("f"),
                code=index, s=s.astype("f"), xy=(xyz[:, :2]*v.w["metres"]).astype("f"),
                y=y.astype("f"), camera=cam.astype("f"), wall=anchored.astype("f"), A=A.astype("f"),
                weight=weight.astype("f"), fresh=fresh, valid=core, ny=normal[:, 1].astype("f"),
                alternate=np.r_[original, profile[:, 1]].astype("f"),
                wide=np.r_[original, profile[:, 2]].astype("f"),
                width=np.r_[np.zeros(len(ii)), profile[:, 3]].astype("f"),
                dip=np.r_[np.zeros(len(ii)), profile[:, 4]].astype("f")), rec


def regression(X, y, weight, fixed=None):
    """Robust planar nuisance fit, with optional fixed or profiled last (height) coordinate."""
    weight = np.asarray(weight, float)
    X, y = np.asarray(X, float), np.asarray(y, float)
    free = X.shape[1]-int(fixed is not None)
    model = np.zeros(X.shape[1])
    if fixed is not None:
        model[-1] = fixed
    for _ in range(30):
        residual = y-X@model
        wt = weight/np.hypot(1., residual/2.)
        H = X.T@(X*wt[:, None])
        rhs = X.T@(residual*wt)
        step = np.linalg.lstsq(H[:free, :free], rhs[:free], rcond=1.e-10)[0]
        model[:free] += step
        if np.max(abs(step)) < .001:
            break
    cross = H[:-1, -1]
    info = H[-1, -1]-cross@np.linalg.lstsq(H[:-1, :-1], cross, rcond=1.e-10)[0]
    return model, max(float(info), 0.), float(H[-1, -1])


def shared(blocks):
    """Joint height with separate in-plane shape parameters for each material."""
    normal = [regression(*data) for data in blocks.values()]
    require(sum(info for _, info, _ in normal) > 1.e-8, "unobservable common height")
    height = np.average([m[-1] for m, _, _ in normal], weights=[i for _, i, _ in normal])
    for _ in range(20):
        gradient = curvature = 0.
        for X, y, w in blocks.values():
            model, info, _ = regression(X, y, w, height)
            residual = y-X@model
            gradient += np.sum(X[:, -1]*w*residual/np.hypot(1., residual/2.))
            curvature += info
        change = gradient/curvature
        height += change
        if abs(change) < .002:
            break
    return float(height)


def prepare(views, cfg, d):
    shot = d["shot"]
    names = cfg["circles"]+cfg["transverse"]+cfg["lines"]
    m = len(cfg["circles"])
    d["part"] = np.where(d["code"] < 2*m, d["code"]//2, d["code"]-m)
    offset = np.cumsum([0]+[len(v.camera().pts) for v in views])
    d["clock"] = offset[shot]+d["frame"]
    d["zero"] = -np.array([v.w.get("marking_depth_mm", 0.) for v in views])[shot]
    g = field(views[0].w)
    ids = paths(g, cfg)
    flags = []
    for k in range(m):
        xy = np.array(g.paths[g.keys[ids[2*k]]]["parameters"][:2])*views[0].w["metres"]
        rho = np.linalg.norm(d["xy"]-xy, axis=1)
        on = (d["part"] == k) & d["valid"]
        count = np.bincount(d["clock"][on], minlength=offset[-1])
        # Avoid using markings inside the paint itself to corroborate the ring.
        flags.append((count[d["clock"]] >= 3) & (rho >= 2.2) & (rho <= cfg["near_m"]))
    d["near"] = np.stack(flags)
    return names


def parts(d, names, m):
    by_group = {}
    for k, name in enumerate(names):
        pick = d["valid"] & (d["part"] == k)
        if k > m:
            pick &= d["near"].any(0)
        ii = np.flatnonzero(pick)
        if len(ii) < 25:
            continue
        columns = [0, 1, 2, 3, 4] if k < m else [0, 1, 4]
        by_group[name] = ii, d["A"][ii][:, columns].astype(float)
    return by_group


def observations(d, ii, X, test="working", exponent=.5):
    y = d["y"][ii].astype(float)
    if test in ("wall", "camera"):
        y -= d[test][ii]
    if test == "absolute":
        y += X[:, -1]*d["zero"][ii]
    if test == "original":
        y = d["alternate"][ii].astype(float)
    shot = d["shot"][ii]
    w = d["weight"][ii].astype(float)**2/np.bincount(shot)[shot]**exponent
    return X, y, w


def stats(values, prefix=""):
    x = np.abs(values)
    return {prefix+"median":np.median(x), prefix+"p95":np.percentile(x, 95),
            prefix+"ge8":int(np.sum(x >= 8.))}


def coefficients(model):
    return {key:number for key, number in zip(
        ("x_mm", "y_mm", "middle_mm", "outer_mm", "z_mm") if len(model) == 5
        else ("shift_mm", "spread_mm", "z_mm"), model, strict=True)}


def models(views, d, names, blocks, m, out):
    """Nested tests with identical planar freedom. Z is measured relative to each working camera's paint."""
    mounts = np.array([v.mount for v in views])
    programmes = np.array([v.pg for v in views])
    settings = [("working", .5), ("camera", .5), ("absolute", .5), ("wall", .5),
                ("working", 1.), ("working", 0.)]
    solved, report, comparison = {}, [], []
    for test, exponent in settings:
        for label, (ii, X) in blocks.items():
            choose = np.isfinite(d["wall"][ii]) if test == "wall" else np.ones(len(ii), bool)
            jj = ii[choose]
            if len(jj) < 12:
                continue
            data = observations(d, jj, X[choose], test, exponent)
            model, info, total = regression(*data)
            record = dict(path=label, camera=test, exponent=exponent, rows=len(jj),
                          programmes=len(np.unique(programmes[d["shot"][jj]])),
                          shots=len(np.unique(d["shot"][jj])), info=info/max(total, 1.e-12))
            report.append(dict(**record, **coefficients(model)))
            if test == "working" and exponent == .5:
                solved[label] = model
    csv_file(out/"estimates.csv", report)
    rings = {label:observations(d, *blocks[label]) for label in names[:m]}
    shared_z = shared(rings)
    # Each ring and each directly nearby line is fitted on its own support.
    # The restricted plane pools only portions near a simultaneously visible ring.
    nearby = dict(rings)
    for label, (ii, X) in blocks.items():
        if label in rings:
            continue
        use = d["near"][:, ii].any(0)
        if use.sum() >= 25:
            nearby[label] = observations(d, ii[use], X[use])
    near_z = shared(nearby)
    print("shared rings / with lines mm", shared_z, near_z, flush=True)
    params = []
    for label, (ii, X) in blocks.items():
        data = observations(d, ii, X)
        y = data[1]
        variants = {"planar":0., "two_rings":shared_z, "with_lines":near_z, "separate":None}
        selection = d["shot"][ii]
        sets = {"all":np.ones(len(ii), bool)}
        for values in (mounts, programmes):
            for k in np.unique(values[selection]):
                sets[k] = values[selection] == k
        for si in np.unique(selection):
            sets[views[si].name] = selection == si
        for mode, height in variants.items():
            model = solved[label] if height is None else regression(*data, fixed=height)[0]
            params.append(dict(path=label, mode=mode, **coefficients(model)))
            residual = y-X@model
            for k, use in sets.items():
                comparison.append(dict(path=label, mode=mode, group=k, rows=int(use.sum()),
                                       **stats(y[use], "base_"), **stats(residual)))
    csv_file(out/"parameters.csv", params)
    csv_file(out/"comparison.csv", comparison)
    return solved, shared_z, near_z, params


def frame_offsets(frame, y, az, size):
    """Per-exposure equivalent height, requiring a visible vertical response on several positions."""
    def sums(x):
        return np.bincount(frame, weights=x, minlength=size)
    present = (abs(az) >= .03) & np.isfinite(y)
    safe = np.where(present, y, 0.)
    n = sums(present)
    x = np.zeros(size)
    for _ in range(5):
        w = present/np.hypot(1., (safe-az*x[frame])/2.)
        x = sums(safe*w*az)/np.maximum(sums(w*az*az), 1.e-10)
    x[n < 3] = np.nan
    return x


def paired(views, d, names, blocks, m, models, out):
    """Compare the ring and its own local controls at the very same shot and PTS."""
    clocks = np.concatenate([v.camera().pts for v in views])
    size = len(clocks)
    shot = np.repeat(np.arange(len(views)), [len(v.camera().pts) for v in views])
    rows, same = [], []
    for mode in ("untouched", "planar", "separate"):
        residual = {}
        for label, (ii, X) in blocks.items():
            model = np.zeros(X.shape[1])
            if mode == "planar":
                model = regression(*observations(d, ii, X), fixed=0.)[0]
            elif mode == "separate":
                model = models[label]
            # Subtract only in-plane terms. Keep the observed vertical displacement.
            y = d["y"][ii]-X[:, :-1]@model[:-1]
            residual[label] = y
        for k, target in enumerate(names[:m]):
            ii, X = blocks[target]
            base = frame_offsets(d["clock"][ii], residual[target], X[:, -1], size)
            lines = []
            for label, (jj, J) in blocks.items():
                if label == target:
                    continue
                ring = label in names[:m]
                if ring and names.index(label) < k:
                    continue
                keep = np.ones(len(jj), bool) if ring else d["near"][k, jj]
                if not keep.any():
                    continue
                ref = frame_offsets(d["clock"][jj][keep], residual[label][keep], J[keep, -1], size)
                if not ring:
                    lines.append(ref)
                valid = np.flatnonzero(np.isfinite(base+ref))
                for mount in ("all", "main", "secondary", "end"):
                    pick = valid if mount == "all" else valid[np.array([v.mount for v in views])[shot[valid]] == mount]
                    if len(pick):
                        delta = base[pick]-ref[pick]
                        rows.append(dict(mode=mode, target=target, reference=label, mount=mount, n=len(pick),
                                         target_mm=np.median(base[pick]), reference_mm=np.median(ref[pick]),
                                         difference_mm=np.median(delta), abs_mm=np.median(abs(delta))))
                if ring:
                    for j in valid:
                        same.append(dict(mode=mode, target=target, reference=label, name=views[shot[j]].name,
                                         pts=clocks[j], first=base[j], second=ref[j], lines=0))
            if lines:
                stack = np.array(lines)
                eligible = np.isfinite(base) & (np.isfinite(stack).sum(0) >= 2)
                for j, value in zip(np.flatnonzero(eligible), np.nanmedian(stack[:, eligible], axis=0), strict=True):
                    same.append(dict(mode=mode, target=target, reference="nearby", name=views[shot[j]].name,
                                     pts=clocks[j], first=base[j], second=value, lines=int(np.isfinite(stack[:, j]).sum())))
    csv_file(out/"paired.csv", rows)
    csv_file(out/"same.csv", same)


def lanes(views, d, names, m, out):
    """Same physical strip, independently sampled. Report support and signed normal conventions."""
    pick = (d["part"] == m) & d["valid"] & d["fresh"]
    ii = np.flatnonzero(pick)
    axis = d["A"][ii, 0]
    require((abs(axis) > 1.e-6).all(), "undefined stripe direction")
    shot, clock = d["shot"][ii], d["clock"][ii]
    mt = np.array([v.mount for v in views])[shot]
    band = (d["s"][ii]*10).astype(int)
    rows, matches = [], []
    for scope, array in (("shot", shot), ("mount", mt)):
        for label in np.unique(array):
            use = array == label
            indices = ii[use]
            Y = d["y"][indices]
            X = axis[use]
            wall = d["wall"][indices]
            valid = np.isfinite(wall)
            row = dict(scope=scope, name=views[label].name if scope == "shot" else label,
                       mount=mt[use][0], n=len(indices), exposures=len(np.unique(clock[use])),
                       wide=np.median(d["wide"][indices]/X), flanks=np.median(d["alternate"][indices]/X),
                       center=np.median(Y/X), image_y=np.median(Y/d["ny"][indices]),
                       width=np.median(d["width"][indices]), contrast=np.median(d["dip"][indices]),
                       ratio=np.median(d["A"][indices, -1]/X), wall_n=int(valid.sum()),
                       camera=np.median((Y-d["camera"][indices])/X))
            if valid.any():
                row.update(wall=np.median((Y[valid]-wall[valid])/X[valid]), same=np.median(Y[valid]/X[valid]))
            rows.append(row)
    for b in np.unique(band):
        record = dict(decile=b)
        for mount in np.unique(mt):
            use = (mt == mount) & (band == b)
            if not use.any():
                continue
            values = [np.median(d["y"][ii[use & (shot == z)]]/axis[use & (shot == z)])
                      for z in np.unique(shot[use])]
            record.update({mount+"_mm":np.median(values), mount+"_shots":len(values)})
        matches.append(record)
    csv_file(out/"stripe.csv", rows)
    csv_file(out/"stations.csv", matches)
    keys = np.unique(clock)
    controls = []
    for code, label in enumerate(names):
        if code == m:
            continue
        use = np.flatnonzero(d["valid"] & (d["part"] == code) & np.isin(d["clock"], keys)
                             & (abs(d["ny"]) > .75))
        if not len(use):
            continue
        for k in np.unique(d["shot"][use]):
            js = use[d["shot"][use] == k]
            for t in np.unique(d["clock"][js]):
                p = ii[clock == t]
                q = js[d["clock"][js] == t]
                if len(q) < 3:
                    continue
                rec = dict(name=views[k].name, mount=views[k].mount, pts=d["pts"][q[0]], control=label)
                for key, j in (("stripe", p), ("other", q)):
                    rec[key+"_y"] = np.median(d["y"][j]/d["ny"][j])
                    rec[key+"_k"] = np.median(d["A"][j, -1]/d["ny"][j])
                    rec[key+"_x"] = np.median(d["xy"][j, 0])
                    rec[key+"_n"] = len(j)
                controls.append(rec)
    csv_file(out/"stripe_controls.csv", controls)


def stripe_pairs(views, d, block, out):
    """Compare camera pairs at matched stations. No camera, registration or mask is changed."""
    ii, X = block
    mounts = np.array([v.mount for v in views])[d["shot"][ii]]
    labels = np.unique(mounts)
    rows = []
    for test in ("working", "wall", "camera", "absolute"):
        ok = np.isfinite(d["wall"][ii]) if test == "wall" else np.ones(len(ii), bool)
        data = observations(d, ii[ok], X[ok], test, exponent=1.)
        for a, first in enumerate(labels):
            for second in labels[a+1:]:
                select = np.isin(mounts[ok], [first, second])
                if not all((mounts[ok] == k).sum() >= 12 for k in (first, second)):
                    continue
                params, info, total = regression(*(v[select] for v in data))
                for mount in labels:
                    use = mounts[ok] == mount
                    if not use.any():
                        continue
                    U, y = data[0][use], data[1][use]
                    tuned = U@params
                    rows.append(dict(test=test, first=first, second=second, check=mount, n=len(y),
                                     **coefficients(params), info=info/max(total, 1.e-12),
                                     actual_mm=np.median(y/U[:, 0]), predicted_mm=np.median(tuned/U[:, 0]),
                                     bias_px=np.median((y-tuned)/d["ny"][ii[ok][use]]), **stats(y-tuned)))
    csv_file(out/"mount_pairs.csv", rows)


def paired_vertical(views, d, blocks, names, m, out):
    """Transfer signed vertical displacements, either in pixels or as an equivalent height.

    A pixel offset and a shared physical height generally predict different *relative*
    movements in one exposure. Use exactly the same, mostly horizontal, supports.
    """
    size = sum(len(v.camera().pts) for v in views)
    shot = np.repeat(np.arange(len(views)), [len(v.camera().pts) for v in views])
    clocks = np.concatenate([v.camera().pts for v in views])
    rows = []
    for mode in ("untouched", "planar"):
        signals = {}
        for name in names[:m+1]:
            ii, X = blocks[name]
            mask = (abs(d["ny"][ii]) >= .75) & (abs(X[:, -1]) >= .03)
            y = d["y"][ii].astype(float)
            if mode == "planar":
                y -= X@regression(*observations(d, ii, X), fixed=0.)[0]
            f = d["clock"][ii[mask]]
            normal = d["ny"][ii[mask]]
            slope = X[mask, -1]
            dy = frame_offsets(f, y[mask], normal, size)
            scale = frame_offsets(f, slope, normal, size)
            dz = frame_offsets(f, y[mask], slope, size)
            signals[name] = dy, scale, dz
        for a, key in enumerate(signals):
            y1, k1, z1 = signals[key]
            for other in list(signals)[a+1:]:
                y2, k2, z2 = signals[other]
                for j in np.flatnonzero(np.isfinite(z1+z2+y1+y2+k1+k2)):
                    rows.append(dict(mode=mode, target=key, reference=other, name=views[shot[j]].name,
                                     mount=views[shot[j]].mount, pts=clocks[j], y1=y1[j], y2=y2[j],
                                     k1=k1[j], k2=k2[j], z1=z1[j], z2=z2[j], px_gap=abs(y1[j]-y2[j]),
                                     height_gap=.5*(abs(y1[j]-k1[j]*z2[j])+abs(y2[j]-k2[j]*z1[j]))))
    csv_file(out/"vertical.csv", rows)


def shifted(g, ids, names, m, parameters, scale):
    """An isolated path overlay to test finite displacements without changing the cached field."""
    trial = copy(g)
    trial.paths, trial.tables = g.paths.copy(), {}
    for code, index in enumerate(ids):
        name = names[code//2 if code < 2*m else code-m]
        if name not in parameters:
            continue
        item = parameters[name]
        key = g.keys[index]
        p = g.paths[key]
        q = np.asarray(p["parameters"], dtype=float).copy()
        unit = .001/scale
        if code < 2*m:
            q[:3] += unit*np.array([item["x_mm"], item["y_mm"], item["z_mm"]])
            q[3] += unit*item["outer_mm" if code % 2 else "middle_mm"]
            require(q[3] > 0., "non-positive test radius")
        else:
            d = q[3:5]-q[:2]
            axis = np.array([d[1], -d[0]])/np.linalg.norm(d)
            axis *= np.sign(axis[np.argmax(abs(axis))])
            for start, t in ((0, -.5), (3, .5)):
                q[start:start+2] += unit*(item["shift_mm"]+item["spread_mm"]*t)*axis
                q[start+2] += unit*item["z_mm"]
        trial.paths[key] = dict(p, parameters=q.tolist())
    return trial


def reproject(views, cfg, d, names, m, blocks, params, pool, out):
    """Reproject the very same measured pixels, refining station on the original branch."""
    modes = {row["mode"] for row in params}
    tests = {mode:{r["path"]:r for r in params if r["mode"] == mode} for mode in sorted(modes)}
    # Limit the nonlinear test to the rings and independently reacquired transverse stripes.
    labels = names[:m+len(cfg["transverse"])]
    ii = np.concatenate([blocks[name][0] for name in labels if name in blocks])
    shots = d["shot"][ii]

    def one(k):
        take = ii[shots == k]
        v = views[k]
        c, g = v.camera(), field(v.w)
        ids = paths(g, cfg)
        n = len(take)
        a = dict(frame=d["frame"][take], path=ids[d["code"][take]], row=take, uv=d["uv"][take],
                 keep=np.ones(n, bool), fixed=np.zeros(n, bool), radius=d["radius"][take],
                 station=d["s"][take].astype(float))
        require(np.array_equal(c.pts[a["frame"]], d["pts"][take]), "displaced exposure clock")
        def error(f):
            result = residuals(f, a, c, init=a["station"], guard_ring=True)
            require(np.isfinite(result["err"]).all() and not result["reseeded"].any(), "invalid replay")
            return result["err"]
        columns = [error(g)]
        for pars in tests.values():
            columns.append(error(shifted(g, ids, names, m, pars, v.w["metres"])))
        return take, np.stack(columns, axis=1)

    replay = list(pool.map(one, np.unique(shots)))
    order = np.concatenate([j for j, _ in replay])
    require(np.array_equal(np.sort(order), np.sort(ii)), "changed replay cohort")
    errors = np.vstack([values for _, values in replay])
    rows = []
    for k, label in enumerate(labels):
        pick = np.flatnonzero(d["part"][order] == k)
        if not len(pick):
            continue
        which = d["shot"][order[pick]]
        for groups in (["all"]*len(views), [v.mount for v in views], [v.pg for v in views],
                       [v.name for v in views]):
            selected = np.asarray(groups)[which]
            for key in np.unique(selected):
                take = pick[selected == key]
                before = stats(errors[take, 0], "base_")
                for col, mode in enumerate(tests, 1):
                    rows.append(dict(group=key, path=label, mode=mode, rows=len(take), **before,
                                     **stats(errors[take, col])))
    csv_file(out/"reprojection.csv", rows)
    return len(order)


def stripe_cases(c, metres):
    """One-factor changes. Rotate the image axes and the tilt axis together to preserve the head."""
    from scipy.spatial.transform import Rotation

    def change(sl, value):
        rig = c.rig.copy()
        rig[sl] = value
        return replace(c, rig=rig)
    rotation = Rotation.from_rotvec([0., 0., .001]).as_matrix()
    rig = c.rig.copy()
    rig[:9] = (rotation@rig[:9].reshape(3, 3)).ravel()
    for sl in (slice(12, 15), slice(18, 21)):
        rig[sl] = rotation@rig[sl]
    return dict(readout=change(37, 0.), pupil=change(slice(22, 24), 0.),
                brown=change(np.r_[31:37, 39:len(rig)], 0.), roll=replace(c, rig=rig),
                height=change(17, c.rig[17]+.01/metres), aspect=change(28, c.rig[28]+.01))


def stripe_scale(rows, key):
    """Use paired wall-supported exposures only, with equal total precision per shot."""
    u = np.asarray([r["base"] for r in rows])
    x = u-np.asarray([r[key] for r in rows])
    finite = np.isfinite(x+u)
    _, inv, count = np.unique(np.array([r["name"] for r in rows])[finite],
                              return_counts=True, return_inverse=True)
    if not len(inv) or np.linalg.norm(x[finite]) <= 1.e-6:
        return None
    return regression(x[finite, None], u[finite], 1./count[inv])[0][0]


def stripe_transfer(views, d, names, cfg, out, pool):
    """Anchor to the off-ice rows again for each intervention, then test its other material costs."""
    m = len(cfg["circles"])
    target = (d["part"] == m) & d["valid"] & d["fresh"]
    stations = np.flatnonzero(d["valid"] & (abs(d["ny"]) > .75) &
                              np.isin(d["clock"], np.unique(d["clock"][target])))
    jobs = [(views[k], stations[d["shot"][stations] == k]) for k in np.unique(d["shot"][target])]

    def one(job, factors=None):
        v, ids = job
        c, g = v.camera(), field(v.w)
        g.core.motion_projection_threads = 1
        fr, kind = d["frame"][ids], d["part"][ids]
        path = paths(g, cfg)[d["code"][ids]]
        xyz, t = np.empty((len(fr), 3)), np.empty((len(fr), 3))
        for k in np.unique(path):
            take = path == k
            xyz[take], t[take] = g.at(g.keys[k], d["s"][ids[take]].astype(float))
        _, _, a, st = next(house.packets(v, g, c))
        off = [i for i, p in enumerate(g.paths.values()) if p["layer"] != "ice"]
        ix = np.flatnonzero(eligible(a, off) & np.isin(a["frame"], fr))
        packet = subset(a, ix)
        wall, tangent, _ = house.support(g, packet, st[ix], v.settings["house"])
        full = np.vstack([xyz, wall])
        frame = np.r_[fr, packet["frame"]]
        n = len(fr)
        uv, _, ctrl, _, jac = house.response(c, g, frame, full, np.zeros(len(frame)), v.w["metres"])
        normal = anchors.normalize(np.einsum("nij,nj->ni", jac, np.vstack([t, tangent])))
        J = np.einsum("ni,nij->nj", normal, ctrl)/[10000., 10000., 1000.]
        y = np.r_[d["y"][ids], np.sum((packet["uv"]-uv[n:])*normal[n:], axis=1)]
        ny = normal[:n, 1]
        base = dict(observed=y[:n]/ny)
        if factors is None:
            cases = stripe_cases(c, v.w["metres"])
            # Use neighbouring native exposures. At the last exposure use the preceding interval.
            j = np.minimum(fr, max(0, len(c.pts)-2))
            flow = []
            for index in (j, np.minimum(j+1, len(c.pts)-1)):
                p = c.project(g.core, index, xyz)
                flow.append(np.where(p["status"][:, None] == 0, p["uv"], np.nan))
            delta = flow[1]-flow[0]
            base.update(x=uv[:n, 0], ys=uv[:n, 1], dx=delta[:, 0], dy=delta[:, 1],
                        focal=c.pose(g.core, c.time[fr])["fx"])
        else:
            cases = {}
            for tag, slot, unit in (("height", 17, .01/v.w["metres"]), ("aspect", 28, .01)):
                if factors[v.mount][tag] is None:
                    base[tag] = np.full(n, np.nan)
                    continue
                rig = c.rig.copy()
                rig[slot] += unit*factors[v.mount][tag]
                cases[tag] = replace(c, rig=rig)
        controls = dict(observed=abs(y[n:]))
        for tag, variant in dict(base=c, **cases).items():
            p = variant.project(g.core, frame, full)
            require(not p["status"].any(), "invalid camera sensitivity case")
            left = y-np.sum((p["uv"]-uv)*normal, axis=1)
            shift = walls(frame[n:], J[n:], left[n:], packet["weight"], normal[n:, 0], len(c.pts))
            residual = left-np.sum(J*shift[frame], axis=1)
            base[tag], controls[tag] = residual[:n]/ny, abs(residual[n:])
        rows = []
        for j in np.unique(fr[kind == m]):
            frame_info = dict(name=v.name, mount=v.mount, pts=c.pts[j])
            current = fr == j
            for label in ([m] if factors is None else np.unique(kind[current])):
                sl = current & (kind == label)
                if sl.sum() >= 3:
                    rows.append(dict(**frame_info, material=names[label], n=sl.sum(),
                                     **{k:np.median(u[sl]) for k, u in base.items()}))
            select = frame[n:] == j
            if factors is not None and select.any():
                rows.append(dict(**frame_info, material="wall", n=select.sum(),
                                 **{k:np.median(u[select]) for k, u in controls.items()}))
        return rows

    optics = [r for batch in pool.map(one, jobs) for r in batch]
    csv_file(out/"optics.csv", optics)
    factors = {}
    for mount in sorted({r["mount"] for r in optics}):
        source = [r for r in optics if r["mount"] == mount]
        factors[mount] = {k:stripe_scale(source, k) for k in ("height", "aspect")}
    rows = [r for batch in pool.map(lambda j:one(j, factors), jobs) for r in batch]
    csv_file(out/"transfer.csv", rows)
    return factors


def run(args):
    views, ref = local.view_pool(args)
    spec = args.spec.resolve().parent/"ptz_ice_depth.json"
    cfg = dict(read(spec), digest=digest(spec))
    require(cfg["schema"] == "rinkspace.ptz-ice-depth/1" and len(cfg["circles"]) == 2
            and cfg["transverse"] and cfg["near_m"] > 2.2, "invalid depth specification")
    base = ref/"opening_joint"/"separation"
    source = base/"guarded"
    meta = read(source/"summary.json")
    joint = source/"joint"
    trial = read(joint/"fit.json")
    require(meta["inputs"] == trial["inputs"] == digest(source/"inputs.json")
            and meta["held_out"] == 0 and meta["shots"] == len(views)
            and meta["exposures"] == sum(len(v.camera().pts) for v in views)
            and meta["delta_cm"] == trial["delta_cm"]
            and digest(joint/"summary.json") == meta["hashes"]["joint/summary.json"]
            and digest(joint/"fit.json") == read(joint/"summary.json")["hashes"]["fit.json"]
            and all(digest(joint/"parameters"/(v.name+".npz")) == trial["shots"][v.name]["sha256"]
                    for v in views), "guarded camera inputs changed")
    out = (base/"depth").resolve()
    native = (out/"native").resolve()
    require(out.parent == base and out.name == "depth" and native.parent == out and native.name == "native",
            "invalid depth output")
    native.mkdir(parents=True, exist_ok=True)
    key = dict(code=digest(Path(__file__)), parent=digest(source/"summary.json"),
               spec=cfg["digest"], experiment=digest(ref/"inputs.json"),
               geometry=digest(Path(__file__).with_name("ptz_geometry.py")),
               support=digest(Path(support.__file__)), local=digest(Path(local.__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        summary = read(receipt)
        require(summary["inputs"] == key and
                all(digest(out/k) == sha for k, sha in summary["hashes"].items()), "depth inputs or results changed")
        print("verified depth test", summary["shots"], summary["reprojected"], flush=True)
        return 0

    def collect(k):
        v = views[k]
        z = cached(v, cfg, native)
        info = dict(name=v.name, programme=v.pg, mount=v.mount, exposures=len(v.camera().pts),
                    checked=len(z["idx"]), source=len(z["row"]), confirmed=int((z["state"] == 2).sum()),
                    grid=len(z["grid"]), optical_mm=-v.w.get("marking_depth_mm", 0.))
        return info, samples(v, cfg, z, source, k) if len(z["idx"]) else (None, [])

    with ThreadPoolExecutor(args.workers) as pool:
        batch = list(pool.map(collect, range(len(views))))
        inventory = [info for info, _ in batch]
        csv_file(out/"inventory.csv", inventory)
        csv_file(out/"grid_probe.csv", [r for _, (_, rows) in batch for r in rows])
        data = [d for _, (d, _) in batch if d is not None]
        require(len(data) > 0, "no direct support")
        d = {k:np.concatenate([item[k] for item in data]) for k in data[0]}
        del batch, data
        names, m = prepare(views, cfg, d), len(cfg["circles"])
        blocks = parts(d, names, m)
        require(all(name in blocks for name in names[:m+1]), "missing ring or transverse evidence")
        lanes(views, d, names, m, out)
        stripe_pairs(views, d, blocks[names[m]], out)
        paired_vertical(views, d, blocks, names, m, out)
        solved, ring_z, near_z, params = models(views, d, names, blocks, m, out)
        paired(views, d, names, blocks, m, solved, out)
        replayed = reproject(views, cfg, d, names, m, blocks, params, pool, out)
        sensitivity = stripe_transfer(views, d, names, cfg, out, pool)
    files = ["native/"+v.name+".npz" for v in views]
    files.extend(k+".csv" for k in ("inventory", "grid_probe", "stripe", "stations", "stripe_controls",
                                   "mount_pairs", "vertical", "estimates", "parameters", "comparison",
                                   "paired", "same", "reprojection", "optics", "transfer"))
    save_json(receipt, dict(inputs=key, hashes={k:digest(out/k) for k in files},
                            programmes=len({v.pg for v in views}), shots=len(views),
                            totals={k:sum(item[k] for item in inventory)
                                    for k in ("exposures", "checked", "source", "confirmed", "grid")},
                            support={name:len(idx) for name, (idx, _) in blocks.items()},
                            rings_mm=ring_z, nearby_mm=near_z, reprojected=replayed,
                            sensitivity_cm_and_log_ratio_x100=sensitivity))
    print("verified native reprojected rows", replayed, flush=True)
    return 0
