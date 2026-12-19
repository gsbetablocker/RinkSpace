"""Replay vertical print edges and test the influence of observed same-panel widths."""
from __future__ import annotations

import numpy as np

from . import ptz_sweep as sw, ptz_sweep_controls as co, ptz_sweep_panels as pa
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_revision_page import load_file
from ..session import ptz_sweep as ss
from ..session.ptz_identity import save
from ..session.ptz_segments import signature

ARMS = ("previous", "hold", "free", "span")
EDGES = ("frame", "path", "mate", "side", "x", "y", "measured", *ARMS)
WIDTH = ("frame", "left", "right", "x0", "x1", "measured", *ARMS, "active", "zoom", "step")


def pairs(v):
    """The endpoints must be simultaneously observed on the very same print."""
    idx = {(int(r[0]), int(r[1])):j for j, r in enumerate(v)}
    require(len(idx) == len(v), "duplicate print edge")
    result = []
    for j, r in enumerate(v):
        h = idx.get((int(r[0]), int(r[2])))
        if r[3] == 0 and h is not None:
            require(v[h, 3] == 1 and v[h, 2] == r[1], "inconsistent print pairing")
            if v[h, 4] > r[4]:
                result.append((j, h))
    return np.array(result, int).reshape(-1, 2)


def augment(z, jac, err):
    """An endpoint-difference variance is twice a single cell's variance."""
    wall = z[:, 1] < 4
    design = np.vstack((z[wall, 8:11], jac/np.sqrt(2.)))
    source = np.r_[z[wall, 7], err/np.sqrt(2.)]
    step, _, rank, _ = np.linalg.lstsq(design, source, rcond=None)
    require(rank == 3, "lost scale rank")
    return step


def projection(f, c, i, xyz, y):
    """Read x at the actual sample row, allowing sliding along a near-vertical panel side."""
    frame = np.full(len(y), i)
    x = xyz[:, :3].copy()
    for _ in range(4):
        p = c.project(f.core, frame, x, jac=True)
        require(not p["status"].any(), "invalid panel projection")
        error = y-p["uv"][:, 1]
        if max(abs(error)) < .0001:
            return p["uv"][:, 0]
        v = np.einsum("ijk,ik->ij", p["jacobian_xyz"], xyz[:, 3:])
        require((abs(v[:, 1]) > 1.).all(), "invalid panel derivative")
        x += xyz[:, 3:]*(error/v[:, 1])[:, None]
    raise ValueError("panel row not reached")


def replay(job):
    dest = job[1]
    w, _, src, _ = ss.context(job)
    a = load_file(dest/"panels.npz")
    result = dict(pts=a["pts"], sides=np.empty((0, len(EDGES))), widths=np.empty((0, len(WIDTH))),
                  ids=np.empty(0, int), residual=np.empty(0), move=np.empty((0, 4)))
    ok = np.flatnonzero(a["edges"][:, -1] == 1)
    if not len(ok):
        return result
    f, c = field(w), ss.baseline(job)
    ctrl = load_file(dest/"controls.npz")
    d = load_file(src/"depth.npz")
    require(all(np.array_equal(c.pts, t["pts"]) for t in (ctrl, d, a)), "incompatible panel times")
    lookup = {int(v[0]):v for v in ctrl["stats"]}
    z = d["cells"]
    cells = sw.by_frame(z[:, 0])
    paths, xyz, _, _ = pa.inventory(f)
    loc = {int(p):j for j, p in enumerate(paths)}
    groups = sw.by_frame(a["row"])
    anchors = []
    sides = np.full((len(ok), len(EDGES)), np.nan)
    for j, k in enumerate(ok):
        r = a["edges"][k]
        ids = groups[k]
        h = ids[len(ids)//2]
        s = a["index"][h]
        q = xyz[loc[int(r[1])]]
        left, right = max(s-1, 0), min(s+1, len(q)-1)
        anchors.append(np.r_[q[s], (q[right]-q[left])/(pa.HEIGHTS[right]-pa.HEIGHTS[left])])
        u, v = a["uv"][h]
        sides[j, :7] = [*r[:4], u+r[6], v, r[6]]
    anchors = np.array(anchors)
    widths, moves, indices, values = [], [], [], []
    runner = None
    for i, k in sw.by_frame(sides[:, 0]).items():
        v = sides[k]
        info = lookup[i]
        fx = d["pose"][i, 4]

        def residual(step):
            return v[:, 4]-projection(f, co.movement(c, fx, step), i, anchors[k], v[:, 5])

        for h, step in enumerate((np.zeros(3), np.r_[info[4:6], 0.], info[6:9])):
            sides[k, 7+h] = residual(step)
        pair = pairs(v)
        if not len(pair):
            continue
        l, r = pair.T
        span = v[r, 4]-v[l, 4]
        seen = span >= 480.
        step = np.full(3, np.nan)
        if seen.any():
            ids = cells[i]
            zz = z[ids]
            jac = np.stack([(residual(-u)-residual(u))/.02 for u in .01*np.eye(3)], axis=1)
            e = sides[k, 7]
            step = augment(zz, (jac[r]-jac[l])[seen], (e[r]-e[l])[seen])
            sides[k, 10] = residual(step)
            if runner is None:
                _, ice, wall, old = ss.measurements(job)
                runner = co.pack(f, c, w, d, ice, wall, old)
            use = np.isfinite(ctrl["cells"][ids, 0])
            require(use.any(), "no paired simultaneous ice")
            values_i, _, _ = runner.evaluate(i, ids[use], zz[use], np.zeros(9), np.c_[step, np.zeros((3, 9))], fx)
            indices.extend(ids[use])
            values.extend(values_i)
            moves.append([i, *step])
        for j, (left, right) in enumerate(pair):
            diff = sides[k[right]]-sides[k[left]]
            widths.append([i, v[left, 1], v[right, 1], v[left, 4], v[right, 4], diff[6], *diff[7:],
                           int(seen[j]), step[2], max(abs(step))])
    return dict(pts=c.pts, sides=sides, widths=np.array(widths).reshape(-1, len(WIDTH)),
                ids=np.array(indices, int), residual=np.array(values), move=np.array(moves).reshape(-1, 4))


def worker(job, stage):
    from . import ptz_sweep_width as this
    dest = job[1]
    key = dict(panels=digest(dest/"panels.json"), code=signature(this, pa, co))
    if not valid(dest, "width", key):
        require(stage != "report", "stale width replay")
        data = replay(job)
        save(dest, "width", key, data, spans=len(data["widths"]), exposures=len(data["move"]))
    return read(dest/"width.json")["spans"]
