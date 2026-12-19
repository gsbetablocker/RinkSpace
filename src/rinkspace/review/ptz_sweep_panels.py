"""Read complete printed panel spans, independently of rail colours and glyph strokes."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from . import ptz_inputs, ptz_profiles, ptz_pixels, ptz_conflicts
from .ptz_geometry import field
from .ptz_ice_segments import intervals
from .ptz_inputs import digest, read, require
from .ptz_revision_page import load_file
from ..session import ptz_sweep as ss
from ..session.ptz_identity import save
from ..session.ptz_segments import signature

HEIGHTS = np.linspace(.12, .88, 17)
RADIUS = 44
EDGE = ("frame", "path", "mate", "side", "count", "span", "shift", "contrast", "scatter", "split",
        "rival", "near", "pass")


def inventory(f):
    """Pair only declared opposite sides of one printed instance. Keep their real orientation."""
    groups = defaultdict(dict)
    top = next(k for k, v in f.paths.items() if v["kind"] == 7 and v["label"] == "board.top")
    for key, p in f.paths.items():
        if p["kind"] != 8:
            continue
        for side, token in enumerate(("left_vertical", "right_vertical")):
            if token in key:
                g = groups[p["label"]]
                require(side not in g, "ambiguous panel sides")
                g[side] = f.ids[key]
    paths = np.array([[g[0], g[1]] for g in groups.values() if len(g) == 2], int).reshape(-1)
    xyz, loc = [], []
    for pid in paths:
        k = f.keys[pid]
        x = f.exact(k, HEIGHTS)
        xyz.append(x if x[0, 2] < x[-1, 2] else x[::-1])
        loc.append(np.mean(np.asarray(f.paths[k]["vertices"])[:, 0]) % f.period)
    if not len(paths):
        return None
    point, tangent = f.at(top, np.array(loc))
    return paths, np.array(xyz), point[:, :2], ptz_conflicts.inward(point[:, :2], tangent[:, :2])


def peak(data, radius):
    """Signed step with subpixel peak interpolation. Do not prefer peaks near the origin."""
    d = np.asarray(data, float)
    j = np.arange(RADIUS-radius, RADIUS+radius+1)
    g = d[..., j+2]+d[..., j+1]-d[..., j-1]-d[..., j-2]
    index = np.argmax(g, axis=-1)
    p = np.clip(index, 1, len(j)-2)
    a, b, c = (np.take_along_axis(g, (p+h)[..., None], axis=-1)[..., 0] for h in (-1, 0, 1))
    t = np.where((index == p), np.clip(.5*(c-a)/np.maximum(2*b-a-c, 1.e-8), -.5, .5), 0.)
    x = j[index]-RADIUS+t
    rival = np.max(np.where(abs(j-j[index][..., None]) >= 6, g, 0.), axis=-1)/np.maximum(b, 1.)
    return x, rival


def measure(raw, sign, height):
    """Require a clean step over the height and independently in both interleaved halves."""
    y = raw[:, 0].astype(float)*sign
    centre = np.median(y, axis=0)
    x, rival = peak(centre, 36)
    near = peak(centre, 20)[0]
    ix = RADIUS+int(round(float(x)))
    contrast = np.median(centre[ix+4:ix+9])-np.median(centre[ix-8:ix-3])
    individual = peak(y, 36)[0]
    scatter = np.percentile(np.abs(individual-x), 75)
    a, b = (peak(np.median(y[k::2], axis=0), 36)[0] for k in (0, 1))
    ok = (len(y) >= 9 and height >= 32. and contrast >= 20. and rival < .65
          and scatter <= 1.5 and abs(a-b) <= 1. and abs(x) < 18. and abs(x-near) <= .5)
    return [x, contrast, scatter, abs(a-b), rival, near, int(ok)]


def capture(w, reg, inv, wanted, timer, rect):
    f = field(w)
    boxes, mask_pts = ptz_pixels.people(w, reg.pts)
    rows, pixels, coords, indices, edge = [], [], [], [], []
    seen = np.zeros(len(wanted), bool)
    if inv is not None and wanted.any():
        paths, xyz, point, normal = inv
        steps = np.arange(-RADIUS, RADIUS+1, dtype=np.float32)
        for lo, hi in intervals(wanted):
            for j, planes, gate in ptz_inputs.frames(w, reg.pts[lo:hi]):
                i = lo+j
                if not wanted[i]:
                    continue
                require(not seen[i], "repeated panel frame")
                seen[i] = True
                hide = w["hud"]+list(boxes[i])
                if timer[i]:
                    hide.append(rect)
                if gate:
                    hide.append(gate["xy_bounds"])
                frame = np.full(len(paths), i)
                mid = reg.project(f.core, frame, xyz[:, len(HEIGHTS)//2])
                inside = ((mid["status"] == 0) & (mid["uv"] >= [-50., -100.]).all(1)
                          & (mid["uv"] <= [1970., 1180.]).all(1))
                k = np.flatnonzero(inside)
                if not len(k):
                    continue
                face = ptz_conflicts.incidence(f, reg, frame[k], mid["uv"][k], point[k], normal[k])
                k = k[face > .001]
                if not len(k):
                    continue
                q = reg.project(f.core, np.repeat(frame[k], len(HEIGHTS)), xyz[k].reshape(-1, 3))
                v = q["uv"]
                margin = np.array([RADIUS+3., 3.])
                use = ((q["status"] == 0) & (v >= margin).all(1) & (v+margin < [1920, 1080]).all(1)
                       & ~ptz_profiles.footprint(v, margin, hide))
                for h, pid in enumerate(k):
                    ids = np.flatnonzero(use.reshape(len(k), -1)[h])
                    u = v.reshape(len(k), -1, 2)[h, ids]
                    if len(ids) < 2:
                        continue
                    height = np.ptp(u[:, 1])
                    if height < 1. or np.ptp(u[:, 0]) > .25*height:
                        continue
                    grid = u.astype("f")[:, None, :]+np.stack((steps, np.zeros_like(steps)), axis=1)
                    raw = np.stack([cv2.remap(p, grid if t == 0 else (grid-.5)*.5, None, cv2.INTER_LINEAR)
                                    for t, p in enumerate(planes)], axis=1)
                    side = int(pid % 2)
                    fit = measure(raw, 2*side-1, height)
                    edge.extend([len(rows)]*len(u))
                    indices.extend(ids)
                    pixels.extend(raw)
                    coords.extend(u)
                    rows.append([i, paths[pid], paths[pid^1], side, len(u), height, *fit])
        require(np.array_equal(seen, wanted), "unread panel exposure")
    return dict(pts=reg.pts, wanted=wanted, seen=seen, mask_pts=mask_pts,
                edges=np.array(rows, float).reshape(-1, len(EDGE)), row=np.array(edge, int),
                uv=np.array(coords, float).reshape(-1, 2), index=np.array(indices, int),
                raw=np.array(pixels, np.uint8).reshape(-1, 3, 2*RADIUS+1))


def worker(job, stage):
    from . import ptz_sweep_panels as this
    dest = job[1]
    item = job[0][0][0][1][0][0]
    w, _, qual, _, _, cfg, *_ = item[0][0][0]
    require(w["camera"] == ss.context(job)[0]["camera"], "panel input")
    key = dict(upstream=digest(dest/"controls.json"), timer=digest(qual/"profiles.json"),
               code=signature(this, ptz_inputs, ptz_profiles, ptz_pixels, ptz_conflicts))
    if not ptz_profiles.valid(dest, "panels", key):
        require(stage != "report", "stale panel measurements")
        cv2.setNumThreads(1)
        with np.load(w["camera"]) as a:
            reg = ptz_inputs.camera(a, w)
        with np.load(qual/"profiles.npz") as a:
            timer = a["timer_on"]
        control = load_file(dest/"controls.npz")
        wanted = np.zeros(len(reg.pts), bool)
        wanted[control["stats"][:, 0].astype(int)] = True
        require(np.array_equal(reg.pts, control["pts"]), "panel clock")
        data = capture(w, reg, inventory(field(w)), wanted, timer, cfg["timer_xyxy"])
        save(dest, "panels", key, data, seen=int(data["seen"].sum()), edges=int(data["edges"][:, -1].sum()))
    return read(dest/"panels.json")["seen"]
