"""Symmetric same-material station check for jumps due to independent tangent iterations."""
from __future__ import annotations

import numpy as np

from . import ptz_geometry, ptz_sweep_transfer as tr, ptz_sweep_mount as mount
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from ..session import ptz_sweep as ss, ptz_identity
from ..session.ptz_segments import signature


def matched(a, b, uv):
    """Both evaluations must see exactly the same finite list of admissible 3D stations."""
    require(a.shape == b.shape and a.ndim == 3 and a.shape[1:] == uv.shape, "unpaired station pool")
    error = np.stack([np.linalg.norm(u-uv, axis=2) for u in (a, b)])
    sel = error.argmin(axis=1)
    d = error.min(axis=1)
    bound = np.max(np.linalg.norm(a-b, axis=2), axis=0)
    require(np.all(np.abs(d[0]-d[1]) <= bound+1.e-7), "impossible same-station change")
    return d[0], d[1], bound, sel


def project(f, c, frame, xyz):
    p = c.project(f.core, frame, xyz)
    require(not p["status"].any(), "invalid paired projection")
    return p["uv"]


def seed(f, a):
    xyz = np.empty((len(a["s"]), 3))
    for k in ptz_geometry.batches(a):
        key = f.keys[a["path"][k[0]]]
        kind = f.paths[key]["kind"]
        t = a["s"][k].copy()
        if kind in (1, 7):
            t %= f.period if kind == 7 else 1.
        else:
            t = t.clip(0., 1.)
        xyz[k] = f.at(key, t)[0]
    return xyz


def compare(shot, c, g, b, a, ref, seed_world, base_seed, prior, alt):
    """Compute both Euclidean minima, preserving fixed points, finite windows, and path identity."""
    n = shot.n
    trial = ptz_geometry.residuals(g, a, b, init=a["s"])
    require(np.allclose(trial["err"], alt[:n], atol=1.e-7, rtol=0.), "different independent rows")
    frame, uv = a["frame"], a["uv"]
    z = np.zeros((n, 1))
    if g is not shot.f:
        z[:, 0] = np.asarray([g.changes[k] for k in shot.f.keys])[a["path"]]
    offset = z*np.array([0., 0., 1.])
    left = np.stack([base_seed, uv-ref["duv"], project(shot.f, c, frame, trial["xyz"]-offset)])
    right = np.stack([project(g, b, frame, seed_world+offset), project(g, b, frame, ref["xyz"]+offset),
                      uv-trial["duv"]])
    before, after, bound, sel = matched(left, right, uv)
    fixed = a["fixed"]
    require(np.allclose(before[fixed], abs(prior[:n][fixed]), atol=1.e-6)
            and np.allclose(after[fixed], abs(alt[:n][fixed]), atol=1.e-6), "moved fixed point")
    severe = ((abs(prior[:n]) <= 2.) & (abs(alt[:n]) >= 4.)) | ((abs(alt[:n]) <= 2.) & (abs(prior[:n]) >= 4.))
    ids = np.flatnonzero(severe)
    # Keep the original two independently searched projections for every threshold crossing.
    detail = np.c_[ref["s"][ids], trial["s"][ids], left[1, ids], right[2, ids],
                   right[1, ids], sel[:, ids].T, np.linalg.norm(left[1, ids]-right[2, ids], axis=1)]
    return dict(before=np.r_[before, abs(prior[n:])], after=np.r_[after, abs(alt[n:])],
                bound=np.r_[bound, abs(alt[n:]-prior[n:])], ids=ids, detail=detail)


def run(job, fit):
    shot = mount.assemble(job)
    c = ss.baseline(job)
    f = shot.f
    dest = job[1]
    args = dict(shot.a, row=np.arange(shot.n), keep=np.ones(shot.n, bool))
    world = seed(f, args)
    base = project(f, c, args["frame"], world)
    ref = ptz_geometry.residuals(f, args, c, init=args["s"])
    with np.load(dest/"transfer.npz") as a:
        prior, previous = a["before"], a["after"]
        require(np.array_equal(a["row"], shot.idx) and np.array_equal(a["frame"], shot.frame)
                and np.allclose(ref["err"], prior[:shot.n], atol=1.e-7, rtol=0.), "unmatched raw rows")
    g, b, _, _ = tr.transform(shot, c, fit)
    first = compare(shot, c, g, b, args, ref, world, base, prior, previous)
    key = read(dest/"mount.json")["key"]["model"]
    trial = mount.mount(c, [key[k] for k in mount.PARAMS], shot.w["metres"])
    with np.load(dest/"mount.npz") as m:
        second = compare(shot, c, f, trial, args, ref, world, base, prior, m["after"])
    return dict(pts=c.pts, **{label+"_"+k:v for label, data in ((tr.NAME, first), ("mount", second))
                              for k, v in data.items()})


def worker(job, fit, stage):
    from . import ptz_sweep_station as this
    dest = job[1]
    token = dict(transfer=digest(dest/"transfer.json"), mount=digest(dest/"mount.json"),
                 code=signature(this, tr, mount, ptz_geometry))
    if not valid(dest, "stations", token):
        require(stage != "report", "stale common station check")
        data = run(job, fit)
        ptz_identity.save(dest, "stations", token, data, rows=read(dest/"transfer.json")["rows"])
    return read(dest/"stations.json")["rows"]
