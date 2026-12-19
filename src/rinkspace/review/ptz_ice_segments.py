"""Native YUV profiles over visible ice paths and finite patches, on the registered clock."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ptz_geometry import field
from .ptz_inputs import cameras, frames, require
from .ptz_pixels import people
from .ptz_profiles import footprint, strips
from .ptz_quality import blur, line_readings
from .ptz_revision_page import load_file

HALO = 6


@dataclass
class Window:
    start: int
    end: int
    peak: int
    path: int
    rows: tuple
    stable: int


def windows(pts, records):
    """Use inclusive shot-local indices. Never infer a PTS from a display rate."""
    output, wanted = [], np.zeros(len(pts), bool)
    require(pts.dtype.kind in "iu" and (np.diff(pts) > 0).all(), "native clock required")
    for v in records:
        stamps = [int(v[k]) for k in ("start", "pts", "end")]
        i, j, k = np.searchsorted(pts, stamps)
        require(0 <= i <= j <= k < len(pts) and np.array_equal(pts[[i, j, k]], stamps),
                "episode not on native clock")
        rows = tuple(map(int, v["source_rows"].split()))
        require(len(set(rows)) == len(rows) == int(v["severe"]) and int(v["stable"]) >= 3, "peak rows")
        output.append(Window(int(i), int(k), int(j), int(v["pid"]), rows, int(v["stable"])))
        wanted[max(i-HALO, 0):k+1+HALO] = True
    return output, wanted


def intervals(wanted):
    """Decoding a few extra intervening frames avoids repeated GOP seeks."""
    ids = np.flatnonzero(wanted)
    for seq in np.split(ids, np.flatnonzero(np.diff(ids) > 60)+1):
        if len(seq):
            yield int(seq[0]), int(seq[-1]+1)


def grid(f, unit, spec, rivals):
    """Dense stations are search origins only. No coordinates from a fitted alternative."""
    names = [p["label"] for p in f.paths.values()]
    query = set(spec["stripes"]) | set(spec["priority"]) | set(spec["filled"])
    path, station, world = [], [], []
    for p, key in enumerate(f.keys):
        a = f.paths[key]
        if a["layer"] != "ice" or (a["kind"] != 0 and names[p] not in query and p not in rivals):
            continue
        t = np.linspace(0., 1., 1537 if a["kind"] == 0 else 1025)
        path.append(np.full(len(t), p, np.int32))
        station.append(t)
        world.append(f.exact(key, t))
    require(query.issubset(names) and len(world) > 0, "missing ice paths")
    points = [np.array(f.paths[f.keys[names.index(k)]]["parameters"][:2])*unit
              for k in spec["spot_centres"]]+spec["spot_search_xy_m"]
    centres = {p:np.r_[np.array(points[-2-p])/unit, 0.] for p in rivals if p < -1}
    return np.concatenate(path), np.concatenate(station), np.vstack(world), centres


def stations(f, c, i, geometry, unit):
    pid, st, xyz, spots = geometry
    q = c.project(f.core, np.full(len(pid), i), xyz)
    uv = q["uv"]
    ok = (q["status"] == 0) & (uv >= 0.).all(1) & (uv < [1920, 1080]).all(1)
    ix = np.flatnonzero(ok)
    chunks = []
    split = (np.diff(ix) > 1) | (np.diff(pid[ix]) != 0)
    for seq in np.split(ix, np.flatnonzero(split)+1):
        if len(seq) < 3:
            continue
        xy = uv[seq]
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if length[-1] < 18. or length[-1] > 8000.:
            continue
        step = 9. if length[-1] < 400. else 12.
        take = np.unique(np.searchsorted(length, np.arange(step/2, length[-1], step)))
        v = xy[np.minimum(take+1, len(seq)-1)]-xy[np.maximum(take-1, 0)]
        normal = v[:, ::-1]*[-1., 1.]/np.maximum(np.linalg.norm(v, axis=1)[:, None], 1.e-9)
        chunks.append(np.c_[pid[seq[take]], st[seq[take]], xy[take], normal])
    # A small disk is highly foreshortened. Probe both ends along the
    # principal image axis. Its search coordinates are never model vertices.
    if spots:
        q = c.project(f.core, np.full(len(spots), i), np.stack(list(spots.values())), jac=True)
        for j, p in enumerate(spots):
            pos = q["uv"][j]
            if q["status"][j] or (pos < -600).any() or (pos > [2520, 1680]).any():
                continue
            mat, mag, _ = np.linalg.svd(q["jacobian_xyz"][j, :, :2]/unit)
            axis = mat[:, 0]*np.sign(mat[0, 0] or 1.)
            if not 15. <= mag[0] <= 2000.:
                continue
            t = np.linspace(-.95, .95, 57)
            normal = np.tile(axis[::-1]*[-1., 1.], (len(t), 1))
            chunks.append(np.c_[np.full(len(t), p), t, pos+t[:, None]*mag[0]*axis, normal])
    return np.vstack(chunks) if chunks else np.empty((0, 6))


def measure(planes, sites, boxes):
    pos, normal = sites[:, 2:4], sites[:, 4:]
    extent = abs(normal)*24+abs(normal[:, ::-1])*6+1
    inside = ((pos-extent >= 0) & (pos+extent < [1920, 1080])).all(1)
    safe = inside & ~footprint(pos, extent, boxes) & (np.linalg.norm(normal, axis=1) > .99)
    profile = np.zeros((len(pos), 5, 49), np.uint8)
    if safe.any():
        profile[safe] = strips(planes, pos[safe].astype(np.float32), normal[safe].astype(np.float32))
    score, strong, clear = line_readings(blur(profile[:, :3].astype(np.float32)))
    offset, amp, width = score[:, :3].T
    live = (safe & clear & (amp >= 4.) & (width >= 2.5) & (width <= 23.) & (abs(offset) <= 11.5))
    loc = pos+offset[:, None]*normal
    channels = profile[:, 3:].astype(float)
    x = np.arange(49)[None, :]-24-offset[:, None]
    centre = abs(x) <= np.minimum(3., width[:, None]*.33+1.)
    outer = (abs(x) >= 14) & (abs(x) <= 21)
    def mean(mask):
        return (channels*mask[:, None]).sum(2)/np.maximum(mask.sum(1)[:, None], 1)
    return dict(raw=profile, inside=inside, safe=safe, uv=loc, live=live,
                strong=strong & live, score=score, color=mean(centre)-mean(outer))


def capture(item, records):
    job, source, _, policy, _ = item
    task = job[0][0]
    w, _, qual = task[:3]
    d = load_file(source/"materials.npz")
    f, c = field(w), cameras(w)[0]
    events, wanted = windows(c.pts, records)
    use = np.zeros(len(d["row"]), bool)
    for win in events:
        use |= ((d["frame"] >= win.start) & (d["frame"] <= win.end) & (d["path"] == win.path))
    geometry = grid(f, w["metres"], policy, set(d["rival"][use]))
    people_boxes, _ = people(w, c.pts)
    with np.load(qual/"profiles.npz") as z:
        timer_on = z["timer_on"]
    decoded = np.zeros(len(c.pts), bool)
    output = []
    for start, end in intervals(wanted):
        for j, planes, gate in frames(w, c.pts[start:end]):
            i = start+j
            if not wanted[i]:
                continue
            decoded[i] = True
            boxes = w["hud"]+list(people_boxes[i])
            if timer_on[i]:
                boxes.append(task[5]["timer_xyxy"])
            if gate:
                boxes.append(gate["xy_bounds"])
            sites = stations(f, c, i, geometry, w["metres"])
            if not len(sites):
                continue
            part = measure(planes, sites, boxes)
            output.append(dict(**part, frame=np.full(len(sites), i, np.int32),
                        path=sites[:, 0].astype(np.int32), station=sites[:, 1],
                        base=sites[:, 2:4], normal=sites[:, 4:6]))
    require(np.array_equal(decoded, wanted), "missed native exposure")
    data = {k:np.concatenate([part[k] for part in output]) for k in output[0]} if output else {}
    return dict(pts=c.pts, sampled=decoded, **data)
