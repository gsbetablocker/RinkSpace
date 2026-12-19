"""Reproduce the wall-only reference and vary only the nuisance PTZ fit on the same cells."""
from __future__ import annotations

import numpy as np

from . import ptz_depth_report as dr, ptz_depth_model as model, ptz_sweep as sw
from . import ptz_sweep_width as width, ptz_sweep_panels as panels
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_revision_page import load_file
from ..session import ptz_sweep as ss
from ..session.ptz_identity import save
from ..session.ptz_segments import signature

TRIALS = {"free_joint":("free", "joint_zoom"), "hold_joint":("hold", "joint_zoom"),
          "fixed_joint":("fixed", "joint_zoom"), "both_joint":("both", "joint_zoom"),
          "both_grounded":("both", "grounded")}
NAMES = ("previous", "hold", "free", *TRIALS)


def local(z, mode):
    wall = z[:, 1] < 4
    source = np.c_[z[:, 7], z[:, 13:]]
    ptz = np.zeros((3, source.shape[1]))
    if mode != "fixed":
        require(mode in ("hold", "free", "both"), "unknown control")
        select = wall if mode != "both" else np.ones(len(z), bool)
        n = 3 if mode == "free" else 2
        design = z[select, 8:8+n]
        u, _, rank, _ = np.linalg.lstsq(design, source[select], rcond=None)
        require(rank == n, "missing orientation control")
        ptz[:n] = u
    return source-z[:, 8:11]@ptz, ptz


def active(d, ctrl):
    z = d["cells"]
    for i, k in sw.by_frame(z[:, 0]).items():
        k = k[np.isfinite(ctrl["cells"][k, 0])]
        if len(k):
            require((z[k, 1] >= 4).any() and (z[k, 1] < 4).any(), "missing ice or board")
            yield i, k, z[k]


def solve(jobs, count):
    rows = []
    for ix, job in enumerate(jobs):
        w, _, src, _ = ss.context(job)
        d = load_file(src/"depth.npz")
        c = load_file(job[1]/"controls.npz")
        for i, k, z in active(d, c):
            rows.append((ix, i, dr.installation(w), ss.tag(job), d["pose"][i, 5], z, k))
    require(len(rows) == count, "lost paired exposures")
    if not rows:
        return {}, []
    fits, parameters = {}, []
    for mode in dict.fromkeys(k for k, _ in TRIALS.values()):
        samples = [(*r[:-1], local(r[5], mode)[0], r[-1]) for r in rows]
        data = dr.stack(samples)
        for name, (kind, spec) in TRIALS.items():
            if kind != mode:
                continue
            offset, centre, metrics, _ = model.fit_common(data, model.VARIANTS[spec])
            fits[name] = offset, centre
            for key in centre:
                parameters.append(dict(model=name, installation=key, **metrics, **dr.coefficients(offset, centre, key)))
    return fits, parameters


def anchors(f, dest, sides):
    if not len(sides):
        return None
    p = load_file(dest/"panels.npz")
    e = p["edges"]
    ids = np.flatnonzero(e[:, -1])
    require(np.array_equal(e[ids, :4], sides[:, :4]), "missing endpoint")
    paths, xyz, *_ = panels.inventory(f)
    loc = {int(q):j for j, q in enumerate(paths)}
    members = sw.by_frame(p["row"])
    result = []
    for j in ids:
        k = members[j]
        h = p["index"][k[len(k)//2]]
        q = xyz[loc[int(e[j, 1])]]
        left, right = max(h-1, 0), min(h+1, len(q)-1)
        result.append(np.r_[q[h], (q[right]-q[left])/(panels.HEIGHTS[right]-panels.HEIGHTS[left])])
    return np.stack(result)


def native(job, fits):
    w, _, src, _ = ss.context(job)
    epoch = dr.installation(w)
    dest = job[1]
    ctrl = load_file(dest/"controls.npz")
    d = load_file(src/"depth.npz")
    values = np.full((len(d["cells"]), len(NAMES)), np.nan)
    values[:, :3] = ctrl["cells"]
    scale = load_file(dest/"width.npz")
    edges = scale["sides"]
    side = np.full((len(edges), len(NAMES)), np.nan)
    side[:, :3] = edges[:, 7:10]
    at = sw.by_frame(edges[:, 0])
    points = anchors(field(w), dest, edges)
    stats = []
    runner = dr.replay(job[0]) if len(ctrl["stats"]) else None
    for i, k, z in active(d, ctrl):
        fx = d["pose"][i, 4]
        logf = d["pose"][i, 5]
        local_fits = {m:local(z, m) for m in ("free", "hold", "fixed", "both")}
        require(np.allclose(d["fit"][i, :3], local_fits["free"][1][:, 0]), "unmatched cells")
        for j, (name, (mode, _)) in enumerate(TRIALS.items(), 3):
            delta = model.physical(*fits[name], epoch, logf)
            eff, ptz = local_fits[mode]
            actual, move, _ = runner.evaluate(i, k, z, delta, ptz, fx)
            values[k, j] = actual
            discrepancy = max(abs(actual-eff[:, 0]+eff[:, 1:]@delta))
            stats.append([i, j, *move, delta[model.HEIGHT], discrepancy])
            if i in at:
                ids = at[i]
                cam, _ = model.transforms(runner.c, points[ids, :3], np.full(len(ids), 3), delta, move, fx, runner.unit)
                require(delta[model.PARAMS.index("ink")] == 0., "moving print")
                side[ids, j] = edges[ids, 4]-width.projection(runner.f, cam, i, points[ids], edges[ids, 5])
    require(np.array_equal(np.isfinite(values), np.broadcast_to(np.isfinite(values[:, :1]), values.shape))
            and np.isfinite(side).all(), "native coverage mismatch")
    return dict(pts=d["pts"], cells=values, sides=side, details=np.array(stats).reshape(-1, 7))


def worker(job, fits, token, stage):
    from . import ptz_sweep_replay as this
    dest = job[1]
    key = dict(source=digest(dest/"width.json"), fit=token, code=signature(this, dr, model, width))
    if not valid(dest, "replay", key):
        require(stage != "report", "changed physical comparison")
        data = native(job, fits)
        save(dest, "replay", key, data, n=len(data["details"]))
    return read(dest/"replay.json")["n"]
