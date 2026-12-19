"""Same ice stations on different programmes, decoded in each shot's native coordinates."""
from __future__ import annotations

import numpy as np

from . import ptz_ice_segments as ice, ptz_stripe_tracks as reader
from .ptz_compare import lines_intersect
from .ptz_geometry import field
from .ptz_inputs import cameras, frames, require
from .ptz_pixels import people
from .ptz_signals import source_time
from .ptz_stripe_tracks import HALO as H, CENTRE as C

# Positive distance follows the parameter of the physical line, not screen x.
DISTANCE = np.arange(-24, 25)*.03
FAR = len(reader.OFFSETS)


def material(f, pair):
    paths = [f.paths[f.keys[p]] for p in pair]
    require(all(p["kind"] == 0 and p["layer"] == "ice" for p in paths), "expected straight ice lines")
    ab = np.array([p["parameters"] for p in paths]).reshape(2, 2, 3)
    s = np.array([lines_intersect(*ab), lines_intersect(*ab[::-1])], float)
    require(np.isfinite(s).all(), "crossing outside field")
    vec = ab[:, 1]-ab[:, 0]
    xy = ab[:, 0]+s[:, None]*vec
    require(np.linalg.norm(xy[1]-xy[0]) < 1.e-8, "lines on different planes")
    return ab, s, xy[0]


def catalogue(w, sites):
    f = field(w)
    data = []
    for p, q in sites:
        ab, station, centre = material(f, (p, q))
        data.append(dict(p=int(p), q=int(q), labels=[f.paths[f.keys[k]]["label"] for k in (p, q)],
                         endpoints=ab.tolist(), station=station.tolist(), centre=centre.tolist()))
    return dict(event=w["event"], metres=w["metres"], sites=data)


def rank(job, sites):
    """Rank on visibility and scale only. Do not search residuals for evidence."""
    w, _, qual, _, _, cfg, *_ = job[0][0]
    c, f = cameras(w)[0], field(w)
    spec = catalogue(w, sites)
    boxes, _ = people(w, c.pts)
    with np.load(qual/"profiles.npz") as data:
        timer = data["timer_on"]
    gates = {g["pts"]:g["xy_bounds"] for g in w["gates"]}
    masks = [w["hud"]+list(boxes[i])+([cfg["timer_xyxy"]] if timer[i] else [])
             +([gates[t]] if t in gates else []) for i,t in enumerate(c.pts)]
    n, m = len(c.pts), len(sites)
    origins = np.array([v["centre"] for v in spec["sites"]])
    vectors = np.diff(np.array([v["endpoints"] for v in spec["sites"]]), axis=2)[:, :, 0]
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)*w["metres"]
    ix = np.arange(n)
    query = c.project(f.core, np.repeat(ix, m), np.tile(origins, (n, 1)), jac=True)
    uv = query["uv"].reshape(n, m, 2)
    jac = query["jacobian_xyz"].reshape(n, m, 2, 3)
    vec = np.einsum("nmij,mkj->nmki", jac, vectors)
    scale = np.linalg.norm(vec, axis=-1)
    axes = vec/np.maximum(scale[..., None], 1.e-8)
    sin = abs(axes[:, :, 0, 0]*axes[:, :, 1, 1]-axes[:, :, 0, 1]*axes[:, :, 1, 0])
    ok = ((query["status"].reshape(n, m) == 0) & (sin >= .09) & (scale.min(2) >= 16.)
          & (uv > [260, 165]).all(2) & (uv < [1660, 915]).all(2))
    for i in np.flatnonzero(ok.any(1)):
        for x, y, u, v in masks[i]:
            ok[i] &= ~((x-150 < uv[i, :, 0]) & (uv[i, :, 0] < u+150)
                        & (y-75 < uv[i, :, 1]) & (uv[i, :, 1] < v+75))
    # Centre and both arms need enough room over the entire exposure window.
    whole = np.zeros_like(ok)
    if n >= 2*H+1:
        whole[H:n-H] = np.lib.stride_tricks.sliding_window_view(ok, 2*H+1, axis=0).all(-1)
    score = sin*np.sqrt(scale.prod(2))
    rows = []
    for k, (p, q) in enumerate(sites):
        if not whole[:, k].any():
            continue
        i = np.argmax(np.where(whole[:, k], score[:, k], -1.))
        rows.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], pts=int(c.pts[i]),
            time=source_time(c.pts[i], w["tb"]), p=p, q=q, score=float(score[i, k]),
            angle=float(np.degrees(np.arcsin(min(1., sin[i, k])))), p_scale=float(scale[i,k,0]),
            q_scale=float(scale[i,k,1]), u=float(uv[i,k,0]), v=float(uv[i,k,1])))
    return spec, rows


def choose(rows):
    """Select one clear window per mount and programme. Repeated views carry one vote."""
    taken = set()
    for v in sorted(rows, key=lambda x:(-x["score"], x["shot"], x["pts"])):
        k = v["programme"], v["mount"], v["p"], v["q"]
        v["chosen"] = int(k not in taken)
        taken.add(k)
    return [v for v in rows if v["chosen"]]


def stations(f, c, cases, unit):
    paths = cases[:, 1:].ravel()
    frame = np.repeat(np.searchsorted(c.pts, cases[:, 0]), 2)
    require(np.array_equal(c.pts[frame], np.repeat(cases[:, 0], 2)), "nonnative time")
    station = np.concatenate([material(f, pair)[1] for pair in cases[:, 1:]])
    far, _, direction = reader.sites(f, c, frame, paths, station)
    near = station[:, None]+DISTANCE/(np.linalg.norm(direction, axis=1)[:, None]*unit)
    s = np.column_stack([far, near])
    start = np.array([f.paths[f.keys[i]]["parameters"][:3] for i in paths])
    xyz = start[:, None]+np.clip(s, 0., 1.)[..., None]*direction[:, None]
    return paths, frame, s, xyz, direction


def capture(job, cases, offsets=(0., -18., 18.)):
    """Single sequential pass per shot, including displaced controls in the same decode."""
    w, _, qual, _, _, cfg, *_ = job[0][0]
    c, f = cameras(w)[0], field(w)
    path, frame, s, world, direction = stations(f, c, cases, w["metres"])
    times = reader.window(frame, len(c.pts))
    wanted = np.zeros(len(c.pts), bool)
    wanted[times[times >= 0]] = True
    boxes, _ = people(w, c.pts)
    with np.load(qual/"profiles.npz") as z:
        timer = z["timer_on"]
    data = [dict() for _ in offsets]
    seen = np.zeros_like(wanted)
    count = s.shape[1]
    for lo, hi in ice.intervals(wanted):
        for j, planes, gate in frames(w, c.pts[lo:hi]):
            i = lo+j
            if not wanted[i]:
                continue
            require(not seen[i], "duplicate native exposure")
            seen[i] = True
            rows, h = np.nonzero(times == i)
            xyz = world[rows].reshape(-1, 3)
            result = c.project(f.core, np.full(len(xyz), i), xyz, jac=True)
            valid = ((result["status"] == 0) & (s[rows].ravel() >= 0.) & (s[rows].ravel() <= 1.))
            along = np.einsum("ijk,ik->ij", result["jacobian_xyz"], np.repeat(direction[rows], count, 0))
            normal = along[:, ::-1]*[-1., 1.]/np.maximum(1.e-9, np.linalg.norm(along, axis=1)[:, None])
            uv = result["uv"].copy()
            uv[~valid], normal[~valid] = -1., 0.
            exclude = w["hud"]+list(boxes[i])
            if timer[i]:
                exclude.append(cfg["timer_xyxy"])
            if gate:
                exclude.append(gate["xy_bounds"])
            for pack, off in zip(data, offsets):
                base = uv+off*normal
                obs = ice.measure(planes, np.c_[np.zeros_like(base), base, normal], exclude)
                obs.update(base=base, normal=normal, projected=valid)
                for k, a in obs.items():
                    shape = (count,)+a.shape[1:]
                    if k not in pack:
                        pack[k] = np.zeros(times.shape+shape, a.dtype)
                    pack[k][rows, h] = a.reshape((len(rows),)+shape)
    require(np.array_equal(wanted, seen), "incomplete read")
    for pack, off in zip(data, offsets):
        pack.update(path=path, times=times, pts=c.pts, cases=cases, s=s, sampled=seen, offset=off)
    return data
