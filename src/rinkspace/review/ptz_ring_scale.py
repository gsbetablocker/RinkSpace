"""Independent same-column controls and two-sided native profiles of a painted ring."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from . import ptz_transverse as tr, ptz_panel_height as height, ptz_quality as quality, ptz_oblique as oblique
from .ptz_depth_fit import projected_paths
from .ptz_geometry import field
from .ptz_inputs import digest, frames, require
from .ptz_replay import arrays
from ..session import ptz_house_fit as house


HALF = 44
SIDE = np.array([-12., 0., 12.])


def addresses(g, c, path, fractions):
    """Preselect by visibility alone, including exposures with no old arc or wall reading."""
    ring = g.exact(path, np.arange(96)/96.)
    result = []
    for start in range(0, len(c.pts), 256):
        j = np.arange(start, min(len(c.pts), start+256))
        p = c.project(g.core, np.repeat(j, len(ring)), np.tile(ring, (len(j), 1)))
        uv = p["uv"].reshape(len(j), -1, 2)
        xmin, ymin = uv.min(1).T
        xmax, ymax = uv.max(1).T
        x = .5*((xmin+xmax)[:, None]+(xmax-xmin)[:, None]*fractions)
        ok = ((p["status"].reshape(len(j), -1) == 0).all(1) & (ymax > 20.) &
              (ymin < 1060.) & (ymax-ymin >= 16.) & (xmax-xmin > 70.))
        i, k = np.where(ok[:, None] & (x > 19.) & (x < 1900.))
        result.append(np.c_[j[i], fractions[k], x[i, k]])
    a = np.vstack(result)
    return a[:, 0].astype(int), a[:, 1], a[:, 2]


def crossings(g, c, frame, x, rings, lines):
    """Polyline intersections initialise row-time projection. Distances to other ice are vetoes."""
    starts = np.full((len(x), 4), np.nan)
    inner = np.full((len(x), 2), np.nan)
    rivals = np.full_like(starts, np.inf)
    items = []
    for j, p, delta, pid, t, dt, _ in projected_paths(g, c, np.unique(frame)):
        left, right = frame.searchsorted([j, j+1])
        # Half-open intervals avoid assigning a vertex to both adjacent segments.
        u = x[left:right, None]-p[:, 0]
        b, k = np.where((u >= 0.) != (u >= delta[:, 0]))
        if not len(k):
            continue
        w = u[b, k]/delta[k, 0]
        y = p[k, 1]+w*delta[k, 1]
        s = t[k]+w*dt[k]
        ids = pid[k]
        slope = delta[k, 1]/delta[k, 0]
        same = b[:, None] == b
        dist = abs(y[:, None]-y)/np.hypot(1., slope)
        other = ~np.isin(ids, rings)
        clash = np.min(np.where(same & other, dist, np.inf), axis=1)
        for h, code in enumerate(rings):
            m = np.flatnonzero(ids == code)
            if not len(m):
                continue
            order = m[np.lexsort((y[m], b[m]))]
            i = order[:-1][np.diff(b[order]) == 0]
            r = order[1:][np.diff(b[order]) == 0]
            row = left+b[i]
            if h == 2:
                inner[row] = np.c_[y[i], y[r]]
                continue
            starts[row, h], starts[row, 3-h] = s[i], s[r]
            rivals[row, h], rivals[row, 3-h] = clash[i], clash[r]
        m = np.flatnonzero(np.isin(ids, lines) & (abs(slope) < .4) & (y >= 25.) & (y < 1055.))
        if len(m):
            near = np.min(np.where(same[m] & (ids[m, None] != ids), dist[m], np.inf), axis=1)
            items.append(np.c_[left+b[m], ids[m], s[m], near])
    return starts, inner, rivals, np.vstack(items) if items else np.empty((0, 4))


def fixed(g, c, frame, x, ids, s, metres):
    y = np.full(len(s), np.nan)
    slope = np.zeros(len(s))
    station = np.full_like(y, np.nan)
    for pid in np.unique(ids):
        k = np.flatnonzero((ids == pid) & np.isfinite(s))
        if not len(k):
            continue
        r = height.curve(g, c, g.keys[pid], s[k], frame[k], x[k], metres)
        ok = r.valid & (r.s >= 0.) & (r.s <= 1.)
        y[k[ok]], slope[k[ok]], station[k[ok]] = r.y[ok], r.slope[ok], r.s[ok]
    return y, slope, station


def rails(g, c, frame, x, limit, metres):
    """Follow the visible perimeter above the ice. Never infer a reading from a projected toe."""
    top, bottom = tr.rails.rails(g)
    s = np.linspace(0., g.period, 513)
    path = g.at(g.keys[bottom], s)[0]
    seed = np.full(len(x), np.nan)
    for first in range(0, len(frame), 128):
        rows = np.arange(first, min(len(x), first+128))
        j, idx = np.unique(frame[rows], return_inverse=True)
        p = c.project(g.core, np.repeat(j, len(s)), np.tile(path, (len(j), 1)))
        a = p["uv"].reshape(len(j), -1, 2)[idx]
        status = p["status"].reshape(len(j), -1)[idx]
        u = a[:, :, 0]-x[rows, None]
        i, k = np.where(((u[:, :-1] < 0.) != (u[:, 1:] < 0.)) &
                        (status[:, :-1] == 0) & (status[:, 1:] == 0))
        w = u[i, k]/(u[i, k]-u[i, k+1])
        y = a[i, k, 1]*(1.-w)+a[i, k+1, 1]*w
        good = (y > 0.) & (y < limit[rows[i]])
        k, w = k[good], w[good]
        seed[rows[i[good]]] = s[k]+w*(s[k+1]-s[k])
    ix = np.flatnonzero(np.isfinite(seed))
    loc = np.full((len(x), 8), np.nan)
    if len(ix):
        a, b = [height.curve(g, c, g.keys[pid], seed[ix], frame[ix], x[ix], metres)
                for pid in (top, bottom)]
        valid = a.valid & b.valid
        loc[ix[valid]] = np.c_[frame[ix], seed[ix], x[ix], a.y, a.slope, x[ix], b.y, b.slope][valid]
    return loc


def profiles(image, boxes, x, y, slope, half):
    """Three disjoint strips with five columns each. Fit pixels vertically at their native pitch."""
    row = np.rint(y)
    span = np.c_[np.full(len(x), 16.), half+1+16.*abs(slope)]
    uv = np.c_[x, row]
    safe = (uv >= span).all(1) & (uv+span < [1919., 1079.]).all(1)
    if boxes is None:
        safe[:] = False
    else:
        safe &= ~tr.edges.footprint(uv, span, boxes)
    raw = np.zeros((len(x), 3, 2*half+1), "uint8")
    if safe.any():
        off = SIDE[:, None]+np.arange(-2., 3.)
        xx = x[safe, None, None]+off
        yy = row[safe, None, None]+slope[safe, None, None]*off
        grid = np.stack(np.broadcast_arrays(xx[..., None], yy[..., None]+np.arange(-half, half+1)), -1)
        r = cv2.remap(image, grid.reshape(-1, 2*half+1, 2).astype("f"), None, cv2.INTER_LINEAR)
        raw[safe] = np.median(r.reshape(-1, 3, 5, 2*half+1), axis=2)
    return safe, raw


def crease(g, c, labels, pid, line, frame, x, y, metres):
    """Only the near boundary of the blue fill. Do not use the implicit closing chord."""
    target = np.flatnonzero((oblique.goal_kind(np.asarray(labels)[pid]) == 1) & np.isfinite(y))
    edge = np.full(len(x), np.nan)
    slope = np.zeros(len(x))
    if len(target):
        i = line[target]
        uv = np.c_[x[i], y[target]]
        code, s, _ = oblique.crease_candidates(g, c, frame[i], uv,
            np.tile([0., 1.], (len(i), 1)), pid[target], np.asarray(labels))
        q, r, _ = fixed(g, c, frame[i], x[i], code, s[:, 0], metres)
        live = np.isfinite(q) & (q-y[target] >= 4.)
        edge[i[live]], slope[i[live]] = q[live], r[live]
    return edge, slope


def colour(planes, boxes, x, y, slope):
    result = np.full((len(x), 4), np.nan, "f")
    if boxes is None:
        return result
    mid = np.rint(y)
    uv = np.c_[x, mid]
    span = np.c_[np.full(len(x), 14.), 45.+14.*abs(slope)]
    valid = (uv >= span).all(1) & (uv+span < [1919., 1079.]).all(1)
    valid &= ~tr.edges.footprint(uv, span, boxes)
    if valid.any():
        xx = x[valid, None]+SIDE
        yy = mid[valid, None]+slope[valid, None]*SIDE
        grid = np.stack(np.broadcast_arrays(xx[..., None], yy[..., None]+np.arange(-44, 45)), -1)
        raw = tr.strip(planes, grid).transpose(0, 1, 3, 2)
        q = oblique.paint_edges(raw)[:, 0]
        q[:, 0] += mid[valid]-y[valid]
        result[valid] = q
    return result


def capture(v, g, c, cfg):
    labels = [p["label"] for p in g.paths.values()]
    rings = [labels.index(cfg["ring"]+":"+k) for k in ("outer", "middle", "inner")]
    lines = [labels.index(k) for k in cfg["lines"]]
    require(all(g.paths[g.keys[i]]["kind"] == 0 for i in lines), "straight controls required")
    frame, fraction, x = addresses(g, c, g.keys[rings[0]], np.array(cfg["fractions"]))
    if not len(x):
        return None
    m = v.w["metres"]
    s, inner, rivals, items = crossings(g, c, frame, x, rings, lines)
    ids = np.tile(np.array(rings)[[0, 1, 1, 0]], len(x))
    edges, slope, station = [a.reshape(-1, 4) for a in fixed(
        g, c, frame.repeat(4), x.repeat(4), ids, s.ravel(), m)]
    loc = rails(g, c, frame, x, edges[:, 0], m)
    line, pid = items[:, :2].T.astype(int)
    y, dy, _ = fixed(g, c, frame[line], x[line], pid, items[:, 2], m)
    blue, blue_slope = crease(g, c, labels, pid, line, frame, x, y, m)
    paint = np.full((len(x), 4), np.nan, "f")
    line_ok = np.zeros(len(line), bool)
    score = np.full((len(line), 6), np.nan, "f")
    start = np.zeros((len(x), 2), bool)
    raw = np.zeros((len(x), 2, 3, 2*HALF+1), "uint8")
    toe = np.full(len(x), np.nan)
    code = np.full(len(x), 3, "int8")
    band = np.mean(edges.reshape(-1, 2, 2), axis=2)
    rise = np.mean(slope.reshape(-1, 2, 2), axis=2)
    masks = tr.edges.mask_data(v)
    use = np.isin(np.arange(len(c.pts)), frame)
    seen = []
    jf = frame[line]
    for begin, stop in tr.edges.intervals(use):
        for dt, planes, gate in frames(v.w, c.pts[begin:stop]):
            j = begin+dt
            if not use[j]:
                continue
            seen.append(j)
            boxes = tr.edges.occlusions(v, c, masks, j, gate)
            a, b = frame.searchsorted([j, j+1])
            i = np.arange(a, b)
            if np.isfinite(blue[i]).any():
                paint[i] = colour(planes, boxes, x[i], blue[i], blue_slope[i])
            take = i[np.isfinite(loc[i, 0])]
            if len(take):
                h = tr.co_rails(planes, boxes, loc[take])[:, 1]
                code[take] = h[:, 0]
                ok = h[:, 0] == 0
                toe[take[ok]] = -h[ok, 1]
            safe, profile = profiles(planes[0], boxes, x[i].repeat(2), band[i].ravel(),
                                     rise[i].ravel(), HALF)
            start[i] = safe.reshape(-1, 2)
            raw[i] = profile.reshape(len(i), 2, 3, -1)
            ii = np.arange(*jf.searchsorted([j, j+1]))
            if not len(ii):
                continue
            safe, light = profiles(planes[0], boxes, x[line[ii]], y[ii], dy[ii], 24)
            if safe.any():
                k = ii[safe]
                result, _, clear = quality.line_readings(quality.blur(light[safe].astype("f")))
                result[:, 0] += np.rint(y[k])-y[k]
                score[k] = result
                line_ok[k] = clear
    require(np.array_equal(seen, np.flatnonzero(use)), "missing native ring exposure")
    return dict(frame=frame.astype("i"), pts=c.pts[frame], fraction=fraction.astype("f"), x=x.astype("f"),
                edge=edges.astype("f"), station=station.astype("f"), inner=inner.astype("f"),
                rival=rivals.astype("f"), raw=raw, safe=start, toe_code=code, toe=toe.astype("f"),
                rail=loc[:, 6].astype("f"), line=line.astype("i"), pid=np.array([lines.index(i) for i in pid], "i"),
                line_y=y.astype("f"), line_dy=dy.astype("f"), line_rival=items[:, 3].astype("f"),
                line_ok=line_ok, score=score, blue=blue.astype("f"), paint=paint)


def survey(v, cam, cfg, out, parent):
    path = out/(v.name+".npz")
    key = (parent, cfg["ring"], cfg["lines"], cfg["fractions"], digest(Path(__file__)),
           v.w["source_sha256"], v.w["mask_sha256"], v.w["tb"], v.w["field"], v.camera_sha)
    stamp = hashlib.sha256(str(key).encode())
    for a in (cam.ctrl, cam.pts, cam.time, cam.rig):
        stamp.update(np.ascontiguousarray(a).tobytes())
    key = stamp.hexdigest()
    if path.exists():
        require(path.resolve() == path, "indirect ring trial path")
        z = arrays(path)
        if str(z["stamp"]) == key:
            return z
    g = field(v.w)
    g.core.motion_projection_threads = 1
    z = capture(v, g, cam, cfg)
    if z is not None:
        house.save(path, stamp=key, **z)
    return z
