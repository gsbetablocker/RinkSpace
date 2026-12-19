"""Compare the input cameras with the latest constrained trajectories on one observation inventory."""
from __future__ import annotations

import numpy as np

from . import ptz_sweep_station as station, ptz_sweep_transfer as tr, ptz_sweep_mount as mount
from . import ptz_geometry, ptz_compare
from .ptz_inputs import camera, digest, read, require
from .ptz_profiles import valid
from ..session import ptz_sweep as ss, ptz_identity
from ..session.ptz_segments import signature


def trace(f, a, b):
    require(np.array_equal(a.pts, b.pts) and np.array_equal(a.time, b.time), "input vs trial time base")
    t = np.empty(2*len(a.pts)-1)
    t[::2], t[1::2] = a.time, .5*(a.time[1:]+a.time[:-1])
    p, q = a.pose(f.core, t), b.pose(f.core, t)
    cosine = (np.einsum("ijk,ijk->i", p["rotation"], q["rotation"])-1.)/2.
    z = np.c_[t, p["centre"], q["centre"], np.arccos(cosine.clip(-1., 1.))*1000.,
              p["fx"], q["fx"], q["pan"]-p["pan"], q["tilt"]-p["tilt"]]
    require(not (p["status"] | q["status"]).any() and np.isfinite(z).all(), "input comparison clock")
    return z


def run(job):
    shot = mount.assemble(job)
    f = shot.f
    w = ss.context(job)[0]
    with np.load(w["camera"]) as data:
        reg = camera(data, w)
    constrained = ss.baseline(job)
    with np.load(job[1]/"transfer.npz") as data:
        score = data["before"]
        require(np.array_equal(shot.idx, data["row"]) and np.array_equal(shot.pixel, data["uv"])
                and np.array_equal(shot.weight, data["weight"]) and np.array_equal(shot.pid, data["path"]),
                "changed comparison inventory")
        motion = data["flow"][:, :2]
    args = dict(shot.a, row=np.arange(shot.n), keep=np.ones(shot.n, bool))
    xyz = station.seed(f, args)
    z = ptz_geometry.residuals(f, args, reg, init=args["s"])
    from ..session.ptz_factors import tips_xy
    first = np.r_[z["err"], shot.measured-tips_xy(f, reg, shot.tips)[1]]
    base = station.project(f, reg, args["frame"], xyz)
    result = station.compare(shot, reg, f, constrained, args, z, xyz, base, first, score)
    pose = trace(f, reg, constrained)
    flow = np.column_stack((*ptz_compare.motion(shot, reg), motion))
    cost = [mount.objective(e, shot.weight, shot.ranks == 2).sum() for e in (first, score)]
    return dict(result, pts=reg.pts, input=first, pose=pose, flow=flow, objective=np.asarray(cost))


def worker(job, stage):
    from . import ptz_sweep_reference as this
    dest = job[1]
    token = dict(input=ss.context(job)[0]["camera_sha256"], baseline=job[2]["sha256"],
                 source=digest(dest/"transfer.json"), code=signature(this, tr, station, mount, ptz_compare, ptz_geometry))
    if not valid(dest, "reference", token):
        require(stage != "report", "stale registered comparison")
        data = run(job)
        ptz_identity.save(dest, "reference", token, data, rows=read(dest/"transfer.json")["rows"])
    return read(dest/"reference.json")["rows"]
