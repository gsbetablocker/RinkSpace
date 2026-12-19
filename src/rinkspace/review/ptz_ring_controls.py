"""Original-image controls at line/circle junctions and the horizontal extremes of a ring."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_ring_scale as ring, ptz_transverse as tr, ptz_ice as ice
from .ptz_inputs import frames, require
from .ptz_replay import arrays
from ..session import ptz_house_local as local, ptz_house_fit as house


OFF = np.arange(-224., 225., 16.)
Y = np.arange(-22., 23.)
FAN = np.arange(-8., 9., 2.)


def intersection_seeds(line, circle):
    """Analytic seeds only. All distances and identities are checked in source pixels."""
    p, q = np.array(line), np.array(circle)
    d, b = p[3:5]-p[:2], p[:2]-q[:2]
    require(d@d > 0 and q[3] > 0, "degenerate junction")
    t = -(b@d)/(d@d)
    r2 = (q[3]**2-np.sum((b+t*d)**2))/(d@d)
    require(r2 > 0, "a transverse crossing is required")
    s = t+np.array([-1., 1.])*np.sqrt(r2)
    require((s >= 0.).all() and (s <= 1.).all(), "junction outside painted segment")
    x, y = (b+s[:, None]*d).T
    return np.c_[s, (np.arctan2(y, x)%(2.*np.pi))/(2.*np.pi)]


def junctions(g, c, paths):
    line, arc = (g.paths[g.keys[i]] for i in paths)
    require(line["kind"] == 0 and arc["kind"] == 1, "expected straight and circular marks")
    s = intersection_seeds(line["parameters"], arc["parameters"])
    xyz = g.exact(g.keys[paths[0]], s[:, 0])
    require(np.allclose(xyz, g.exact(g.keys[paths[1]], s[:, 1]), atol=1.e-8), "non-coincident marks")
    j = np.arange(len(c.pts)).repeat(len(s))
    p = c.project(g.core, j, np.tile(xyz, (len(c.pts), 1)))
    x, y = p["uv"].T
    keep = (p["status"] == 0) & (x > -30.) & (x < 1950.) & (y >= 35.) & (y < 1045.)
    idx = np.flatnonzero(keep)%len(s)
    return j[keep], idx, p["uv"][keep], s[idx]


def locate(g, c, metres, paths, j, xy, initial, x):
    """Find each arm on its own branch. Keep the second arc and every other mark as rivals."""
    shape = (len(j), 2, x.shape[1])
    seed = np.full(shape, np.nan)
    rival = np.full(shape, np.inf)
    for f, p, d, ids, s, ds, _ in ring.projected_paths(g, c, np.unique(j)):
        for h in range(*j.searchsorted([f, f+1])):
            u = x[h, :, None]-p[:, 0]
            k, seg = np.where((u >= 0.) != (u >= d[:, 0]))
            if not len(seg):
                continue
            w = u[k, seg]/d[seg, 0]
            y = p[seg, 1]+w*d[seg, 1]
            pos = s[seg]+w*ds[seg]
            slope = d[seg, 1]/d[seg, 0]
            other = np.ones(len(k), bool)
            found = []
            for a, pid in enumerate(paths):
                sel = np.flatnonzero((ids[seg] == pid) & (abs(slope) < .4))
                dist = abs(pos[sel]-initial[h, a])
                if a == 1:
                    dist = np.minimum(dist, 1.-dist)
                perm = sel[np.argsort(dist)]
                _, ix = np.unique(k[perm], return_index=True)
                b = perm[ix]
                b = b[abs(y[b]-xy[h, 1]) <= .4*abs(x[h, k[b]]-xy[h, 0])+6.]
                seed[h, a, k[b]] = pos[b]
                other[b] = False
                found.append(b)
            for a, b in enumerate(found):
                if len(b) and other.any():
                    gap = abs(y[b, None]-y[other])/np.hypot(1., slope[other])
                    gap[k[b, None] != k[other]] = np.inf
                    rival[h, a, k[b]] = gap.min(1)
    js = np.broadcast_to(j[:, None, None], shape)
    cols = np.broadcast_to(x[:, None], shape)
    path = np.broadcast_to(np.array(paths)[None, :, None], shape)
    y, slope, station = ring.fixed(g, c, js.ravel(), cols.ravel(), path.ravel(), seed.ravel(), metres)
    return [v.reshape(shape) for v in (y, slope, station, rival)]


def sample_cross(v, g, c, paths, previous):
    j, branch, xy, initial = junctions(g, c, paths)
    # Revisit exact prior addresses, even when the previous near reading had been vetoed.
    x = xy[:, :1]+OFF
    extra = [[] for _ in j]
    for row in previous:
        f = c.pts.searchsorted(int(row["pts"]))
        if f >= len(c.pts) or c.pts[f] != int(row["pts"]):
            raise ValueError("wrong junction time")
        rows = np.flatnonzero(j == f)
        if len(rows):
            point = np.array([float(row["x"]), float(row["predicted_y"])])
            h = rows[np.argmin(np.linalg.norm(xy[rows]-point, axis=1))]
            if abs(xy[h, 0]-point[0]) <= 224.:
                extra[h].append((point[0], int(row["column"])))
    n = max(map(len, extra), default=0)
    src = np.full((len(j), n), -1, "i")
    xx = np.full(src.shape, np.nan)
    for i, entries in enumerate(extra):
        for k, (col, key) in enumerate(entries):
            src[i, k], xx[i, k] = key, col
    x = np.c_[x, xx]
    y, slope, station, rival = locate(g, c, v.w["metres"], paths, j, xy, initial, x)
    safe = np.zeros_like(y, bool)
    raw = np.zeros((*y.shape, len(Y)), np.uint16)
    masks = tr.edges.mask_data(v)
    use = np.isin(np.arange(len(c.pts)), j)
    seen = []
    for first, last in tr.edges.intervals(use):
        for dt, planes, gate in frames(v.w, c.pts[first:last]):
            f = first+dt
            if not use[f]:
                continue
            seen.append(f)
            box = tr.edges.occlusions(v, c, masks, f, gate)
            if box is None:
                continue
            start, stop = j.searchsorted([f, f+1])
            h, a, k = np.where(np.isfinite(y[start:stop]))
            h += start
            uv = np.c_[x[h, k], y[h, a, k]]
            extent = np.c_[np.full(len(h), 10.), 24.+9.*abs(slope[h, a, k])]
            clear = ((uv >= extent).all(1) & (uv+extent < [1919., 1079.]).all(1)
                     & ~tr.edges.footprint(uv, extent, box))
            h, a, k = [i[clear] for i in (h, a, k)]
            if not len(h):
                continue
            grid = np.stack(np.broadcast_arrays(x[h, k, None, None]+FAN[:, None],
                y[h, a, k, None, None]+slope[h, a, k, None, None]*FAN[:, None]+Y), -1)
            r = cv2.remap(planes[0], grid.reshape(-1, len(Y), 2).astype("f"), None, cv2.INTER_LINEAR)
            raw[h, a, k] = r.reshape(len(h), len(FAN), -1).sum(1)
            safe[h, a, k] = True
    require(np.array_equal(seen, np.flatnonzero(use)), "unread exposure at junction")
    return dict(frame=j.astype("i"), pts=c.pts[j], branch=branch.astype("i"), centre=xy, x=x.astype("f"),
                source=src, y=y.astype("f"), slope=slope.astype("f"), station=station.astype("f"),
                rival=rival.astype("f"), safe=safe, raw=raw, paths=np.array(paths))


def cache(v, c, directory, signature, parent, acquire):
    path = directory/(v.name+".npz")
    require(path == path.resolve(), "indirect image evidence")
    key = (parent, signature, v.w["source_sha256"], v.w["mask_sha256"], v.camera_sha, v.w["tb"], v.w["field"])
    stamp = hashlib.sha256(str(key).encode())
    for a in (c.ctrl, c.pts, c.time, c.rig):
        stamp.update(np.ascontiguousarray(a).tobytes())
    if path.exists():
        data = arrays(path)
        if str(data["stamp"]) == stamp.hexdigest():
            return data
    g = ring.field(v.w)
    g.core.motion_projection_threads = 1
    data = acquire(g)
    house.save(path, stamp=stamp.hexdigest(), **data)
    return data


def cross_scan(v, c, directory, parent, cfg, previous):
    code = local.source_key(intersection_seeds, junctions, locate, sample_cross)
    names = (cfg["near"], cfg["arc"])
    def acquire(g):
        labels = [p["label"] for p in g.paths.values()]
        return sample_cross(v, g, c, [labels.index(k) for k in names], previous)
    return cache(v, c, directory, (code, names, OFF.tolist(), Y.tolist(), FAN.tolist(), previous),
                 parent, acquire)


# The left patch is reversed in x. Both patches run from inside the print out to plain ice.
U = np.arange(-56., 33.)
V = np.arange(-40., 41.)


def windows(g, c, key):
    ends = ice.extremities(g, c, key)
    j, side, _, x, y, width, height, valid = ends.T
    step = np.clip(.14*width/48., 1.25, 4.)
    dy = np.clip(height/85., .60, 2.8)
    # A point may be visible while the opposite end is out of shot. Never pair across frames.
    use = ((valid == 1) & (width >= 220.) & (height >= 16.)
           & (x > 1.) & (x < 1918.) & (y > 1.) & (y < 1078.))
    return np.c_[ends[use, :7], step[use], dy[use]]


def read_tip(y_plane, boxes, endpoint, target):
    _, side, _, x, y, width, height, step, pitch = endpoint
    col = x+side*step*U
    row = y+pitch*V
    uv = np.stack(np.broadcast_arrays(col, row[:, None]), -1)
    flat = uv.reshape(-1, 2)
    live = ((flat >= [3., 2.]).all(1) & (flat < [1916., 1077.]).all(1)
            & ~tr.edges.footprint(flat, np.array([3., 2.]), boxes))
    if live.sum() < .25*len(flat):
        return 1
    grid = uv.astype("f")
    light = [cv2.remap(y_plane, grid+np.array([offset, 0.], "f"), None, cv2.INTER_LINEAR)
             for offset in (-1.5, 0., 1.5)]
    target[:] = np.rint(np.mean(light, axis=0)).astype("uint8")
    target.ravel()[~live] = 0
    return 2


class TipScan:
    """Share one native decode for all eligible rings. Retain no pixel stacks."""

    def __init__(self, g, c, houses):
        from collections import defaultdict
        self.grid = defaultdict(list)
        self.packets = []
        targets = {h+":"+part for h in houses for part in ("inner", "outer")}
        for pid, p in enumerate(g.paths.values()):
            if p["label"] not in targets:
                continue
            ends = windows(g, c, g.keys[pid])
            if not len(ends):
                continue
            ids = ends[:, 0].astype(int)
            z = dict(ends=ends, pid=pid, pts=c.pts[ids], status=np.zeros(len(ids), np.int8),
                     raw=np.zeros((len(ids), len(V), len(U)), np.uint8))
            self.packets.append(z)
            for k, frame in enumerate(ids):
                self.grid[frame].append((z, k))

    def collect(self, j, y, hide):
        for z, k in self.grid.get(j, ()):
            z["status"][k] = read_tip(y, hide, z["ends"][k], z["raw"][k])

    def finish(self, g, c):
        from ..session.ptz_ring_controls import certify, ends
        samples, reasons, pairs = [], [], []
        for z in self.packets:
            r = certify(g, c, z, ends(z))
            a = z["ends"]
            samples.append(np.c_[a, np.full(len(a), z["pid"]), r.dx, r.dy, r.chord, r.votes, r.rival, r.other])
            reasons.extend(r.reason)
            for i, j in r.pairs:
                pairs.append([a[i, 0], z["pid"], r.dx[i], r.dx[j], r.chord[i], r.chord[j]])
        return dict(tips=np.vstack(samples) if samples else np.empty((0, 16)),
                    tip_columns="frame side station x y width height step pitch path dx dy chord votes rival other".split(),
                    tip_reason=np.asarray(reasons, dtype="U20"), tip_pairs=np.asarray(pairs, float).reshape(-1, 6))


def sample_ends(v, g, c, label):
    labels = [p["label"] for p in g.paths.values()]
    pid = labels.index(label)
    a = windows(g, c, g.keys[pid])
    frame = a[:, 0].astype(int)
    use = np.isin(np.arange(len(c.pts)), frame)
    masks = tr.edges.mask_data(v)
    raw = np.zeros((len(a), len(V), len(U)), np.uint8)
    code = np.zeros(len(a), np.int8)
    seen = []
    for first, last in tr.edges.intervals(use):
        for dt, planes, gate in frames(v.w, c.pts[first:last]):
            j = first+dt
            if not use[j]:
                continue
            seen.append(j)
            boxes = tr.edges.occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            for k in range(*frame.searchsorted([j, j+1])):
                code[k] = read_tip(planes[0], boxes, a[k], raw[k])
    require(np.array_equal(seen, np.flatnonzero(use)), "missing tip exposure")
    return dict(ends=a, pts=c.pts[frame], status=code, raw=raw, pid=pid)


def end_scan(v, c, directory, parent, cfg):
    code = local.source_key(windows, sample_ends, read_tip, ice.extremities)
    name = cfg["ring"]+":outer"
    return cache(v, c, directory, (code, name, U.tolist(), V.tolist()), parent,
                 lambda g:sample_ends(v, g, c, name))


def crop(frame, x, y, w, h):
    a = int(np.clip(round(x)-w//2, 0, frame.shape[1]-w))
    b = int(np.clip(round(y)-h//2, 0, frame.shape[0]-h))
    native = frame[b:b+h, a:a+w].copy()
    gray = cv2.cvtColor(native, cv2.COLOR_BGR2GRAY).astype("f")
    near = gray[max(0, round(y)-b-20):round(y)-b+21]
    boosted = np.clip(145.+6.*(gray-np.median(near)), 0, 255).astype("uint8")
    return native, cv2.cvtColor(boosted, cv2.COLOR_GRAY2BGR), np.array([a, b])


def label(text, width):
    im = np.full((34, width, 3), (42, 35, 28), "uint8")
    cv2.putText(im, text, (12, 23), 0, .55, (231, 241, 246), 1, cv2.LINE_AA)
    return im


def cross_example(v, w, trace):
    hit = trace.direct[:, :, :len(OFF)]
    valid = np.flatnonzero(trace.live.all(1))
    require(len(valid), "no dual-arm example in "+v.name)
    i = valid[np.argmax(hit[valid].sum((1, 2)))]
    pts = int(w["pts"][i])
    _, frame, _ = next(frames(v.w, [pts], bgr=True))
    native, patch, origin = crop(frame, *w["centre"][i], 608, 192)
    for k, color in enumerate(((50, 235, 255), (255, 215, 18))):
        for u, x in enumerate(w["x"][i, :len(OFF)]):
            if not (trace.direct[i,k,u] or trace.inferred[i,k,u]):
                continue
            actual = trace.direct[i,k,u]
            shift = (trace.dy if actual else trace.delta)[i,k,u]
            xy = np.rint([x, w["y"][i,k,u]+shift]-origin).astype(int)
            cv2.circle(patch, xy, 2 if actual else 3, color, -1 if actual else 1, cv2.LINE_AA)
    title = "%s   PTS %d    /    native    |    contrast    yellow line   cyan arc    filled measured   open interpolated"%(v.name, pts)
    return np.vstack([label(title, 1216), np.hstack([native, patch])])


def end_example(v, a):
    r = a.tips
    if len(r.pairs):
        val = r.dx[r.pairs].mean(1)
        indices = r.pairs[np.argmin(abs(val-np.median(val)))]
    else:
        indices = []
        for side in (-1, 1):
            use = np.flatnonzero(r.ok & (a.ends[:, 1] == side))
            if len(use):
                indices.append(use[np.argmin(abs(r.dx[use]-np.median(r.dx[use])))])
    require(len(indices), "no tip example in "+v.name)
    panels = []
    for i in indices:
        pts = int(a.pts[i])
        _, frame, _ = next(frames(v.w, [pts], bgr=True))
        _, side, _, x, y = a.ends[i, :5]
        native, patch, origin = crop(frame, x, y, 304, 168)
        cy = round(y+r.dy[i]-origin[1])
        for offset, color, top, bottom in [(0., (45, 60, 255), -48, 48),
                                           (r.chord[i], (245, 220, 15), 7, 47),
                                           (r.dx[i], (40, 240, 100), -47, -6)]:
            cx = round(x+offset-origin[0])
            cv2.line(patch, (cx, cy+top), (cx, cy+bottom), color, 1, cv2.LINE_AA)
        tag = "L" if side < 0 else "R"
        text = "%s    PTS %d    X %+.1f    chord %+.1f px"%(tag, pts, r.dx[i], r.chord[i])
        panels.append(np.vstack([label(text, 608), np.hstack([native, patch])]))
    if len(panels) == 1:
        panels.append(np.zeros_like(panels[0]))
    mode = "same exposure" if len(r.pairs) else "unpaired"
    title = v.name+"    "+mode+"    /    native  |  contrast    red prior    green horizontal    cyan chord"
    return np.vstack([label(title, 1216), np.hstack(panels)])


def segment_example(v, w, trace):
    i, h = np.unravel_index(np.argmax(trace.segment), trace.segment.shape)
    pts = int(w["pts"][i])
    _, frame, _ = next(frames(v.w, [pts], bgr=True))
    native, patch, origin = crop(frame, *w["centre"][i], 608, 192)
    for k, color in enumerate(((50, 235, 255), (255, 215, 18))):
        for u in np.flatnonzero(trace.seed[i,k,:len(OFF)]):
            xy = [w["x"][i,u], w["y"][i,k,u]+trace.dy[i,k,u]]
            cv2.circle(patch, np.rint(xy-origin).astype(int), 2, color, -1, cv2.LINE_AA)
    u = h+len(OFF)
    xy = [w["x"][i,u], w["y"][i,0,u]+trace.dy[i,0,u]]
    cv2.circle(patch, np.rint(xy-origin).astype(int), 8, (40, 55, 255), 1, cv2.LINE_AA)
    title = "%s   PTS %d    /    native    |    seeds in yellow and cyan    red verified local line    %d other exposures"%(
        v.name, pts, trace.segment[i,h])
    return np.vstack([label(title, 1216), np.hstack([native, patch])])
