"""Native far-side goal line and visible board/ice transitions, at fixed pixel columns."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from . import ptz_ring_scale as ring, ptz_transverse as tr
from .ptz_inputs import frames, digest, require
from .ptz_replay import arrays

# Each of the two sides has four independent 24 px strips, sampled every other pixel.
CENTRES = np.arange(-84., 85., 24.)
TAPS = np.arange(-11., 12., 2.)
OFF = np.arange(-32., 33.)
WIDE = np.arange(112., 1870., 188.)


def rival_distance(uv, origin, delta):
    """Distance to a finite projected segment, including endpoints of the trapezoid."""
    if not len(delta):
        return np.full(len(uv), np.inf)
    a = uv[:, None] - origin
    t = (a*delta).sum(2)/np.maximum(1.e-12, (delta*delta).sum(1))
    d = a - np.clip(t, 0., 1.)[:, :, None]*delta
    return np.sqrt(np.min((d*d).sum(2), axis=1))


def goal_grid(v, g, c, z, cfg):
    labels = [p["label"] for p in g.paths.values()]
    pid, paint = (labels.index(cfg[k]) for k in ("goal", "paint"))
    key = g.keys[pid]
    require(g.paths[key]["kind"] == 0, "expected straight far line")
    j, x = z["frame"], z["x"].astype(float)
    col = np.arange(len(x))
    if v.mount in cfg["wide_mounts"]:
        # Include wide exposures in the same shot even when the ring goes off screen.
        j = np.r_[j, np.repeat(np.arange(len(c.pts)), len(WIDE))]
        x = np.r_[x, np.tile(WIDE, len(c.pts))]
        col = np.r_[col, np.full(len(x)-len(col), -1)]
    order = np.argsort(j, kind="stable")
    j, x, col = j[order], x[order], col[order]
    station = np.full(len(j), np.nan)
    for h, a, d, ids, s, ds, _ in ring.projected_paths(g, c, np.unique(j)):
        l, r = j.searchsorted([h, h+1])
        k = np.flatnonzero(ids == pid)
        if len(k):
            u = x[l:r, None]-a[k, 0]
            i, b = np.where((u >= 0.) != (u >= d[k, 0]))
            station[l+i] = s[k[b]]+u[i, b]/d[k[b], 0]*ds[k[b]]
    y, slope, station = ring.fixed(g, c, j, x, np.full(len(j), pid), station, v.w["metres"])
    ok = (y >= 36.) & (y < 1044.)
    j, x, col, y, slope, station = [t[ok] for t in (j, x, col, y, slope, station)]
    raw = np.zeros((len(j), len(CENTRES), len(OFF)), "uint16")
    rival = np.zeros(raw.shape[:2], "f")
    live = np.zeros_like(rival, bool)
    if len(x):
        # Exclude the complete filled footprint, including its implicit closing chord.
        arc = g.exact(g.keys[paint], np.linspace(0., 1., 129))
        v0 = g.at(key, station)[0]
        axis = np.argmax(np.ptp(g.exact(key, np.array([0., 1.])), axis=0))
        p = c.project(g.core, j, v0, jac=True)
        tangent = g.at(key, station)[1]
        dx = (p["jacobian_xyz"][:, 0]*tangent).sum(1)
        # A sector crossing the crease is ineligible even if its centre is outside.
        extent = (abs(CENTRES)+14.)*abs(tangent[:, axis]/dx)[:, None]
        pad = .10/v.w["metres"]
        live = ((v0[:, axis, None]+extent < arc[:, axis].min()-pad) |
                (v0[:, axis, None]-extent > arc[:, axis].max()+pad))
        for h, a, d, ids, _, _, _ in ring.projected_paths(g, c, np.unique(j)):
            k = np.arange(*j.searchsorted([h, h+1]))
            u = x[k, None]+CENTRES
            w = y[k, None]+slope[k, None]*CENTRES
            m = (ids != pid) & (np.minimum(a[:, 1], a[:, 1]+d[:, 1]) < np.max(w)+58.) & (
                np.maximum(a[:, 1], a[:, 1]+d[:, 1]) > np.min(w)-58.)
            r = rival_distance(np.c_[u.ravel(), w.ravel()], a[m], d[m])
            rival[k] = r.reshape(len(k), -1)
    return dict(frame=j.astype("i"), pts=c.pts[j], column=col.astype("i"), x=x.astype("f"),
                y=y.astype("f"), slope=slope.astype("f"), station=station, outer=live,
                rival=rival, sums=raw, safe=np.zeros_like(live))


def capture(v, g, c, z, cfg):
    data = goal_grid(v, g, c, z, cfg)
    loc = ring.rails(g, c, z["frame"], z["x"], z["edge"][:, 0], v.w["metres"])
    take = np.flatnonzero(np.isfinite(z["toe"]) & np.isfinite(loc[:, 0]))
    f, jf = z["frame"][take], data["frame"]
    rail = np.full((len(take), 2, 15), np.nan, "f")
    strip = np.zeros((len(take), 3, 49), "uint16")
    masks = tr.edges.mask_data(v)
    use = np.isin(np.arange(len(c.pts)), np.r_[f, jf])
    seen = []
    for begin, stop in tr.edges.intervals(use):
        for dt, planes, gate in frames(v.w, c.pts[begin:stop]):
            j = begin+dt
            if not use[j]:
                continue
            seen.append(j)
            boxes = tr.edges.occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            i = np.arange(*f.searchsorted([j, j+1]))
            if len(i):
                ii = take[i]
                rail[i] = tr.co_rails(planes, boxes, loc[ii])
                u = np.arange(-8., 9., 2.)[:, None]
                grid = np.stack(np.broadcast_arrays(loc[ii, 5, None, None]+u,
                    loc[ii, 6, None, None]+loc[ii, 7, None, None]*u+z["toe"][ii, None, None]+np.arange(-24., 25.)), -1)
                strip[i] = tr.strip(planes, grid).sum(1)
            k = np.arange(*jf.searchsorted([j, j+1]))
            if not len(k):
                continue
            a, b = np.where(data["outer"][k] & (data["rival"][k] > 14.))
            k = k[a]
            u = data["x"][k]+CENTRES[b]
            slope = data["slope"][k]
            w = data["y"][k]+slope*CENTRES[b]
            uv = np.c_[u, w]
            box = np.c_[np.full(len(u), 12.), 34.+12.*abs(slope)]
            ok = ((uv >= box).all(1) & (uv+box < [1919., 1079.]).all(1)
                  & ~tr.edges.footprint(uv, box, boxes))
            if not ok.any():
                continue
            xy = np.stack(np.broadcast_arrays(u[ok, None, None]+TAPS[:, None],
                w[ok, None, None]+slope[ok, None, None]*TAPS[:, None]+OFF), -1)
            raw = cv2.remap(planes[0], xy.reshape(-1, len(OFF), 2).astype("f"), None, cv2.INTER_LINEAR)
            data["sums"][k[ok], b[ok]] = raw.reshape(-1, len(TAPS), len(OFF)).sum(1)
            data["safe"][k[ok], b[ok]] = True
    require(np.array_equal(seen, np.flatnonzero(use)), "missing native control exposure")
    return dict(**data, toe_col=take.astype("i"), toe_loc=loc[take], toe_raw=strip, rails=rail)


def survey(v, c, z, out, cfg, parent):
    path = out/(v.name+".npz")
    key = (digest(Path(__file__)), parent, cfg["goal"], cfg["paint"], cfg["wide_mounts"],
           str(z["stamp"]), v.w["source_sha256"], v.w["mask_sha256"])
    stamp = hashlib.sha256(str(key).encode()).hexdigest()
    require(path.resolve() == path, "indirect ice contact output")
    if path.exists():
        cache = arrays(path)
        if str(cache["stamp"]) == stamp:
            return cache
    g = ring.field(v.w)
    g.core.motion_projection_threads = 1
    data = capture(v, g, c, z, cfg)
    ring.house.save(path, **data, stamp=stamp)
    return data
