"""One shared, rigid installation step, estimated with every active programme row at positive weight."""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from . import ptz_compare, ptz_depth_model as model, ptz_depth_report as depth, ptz_geometry
from . import ptz_sweep_transfer as tr
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_revision_page import load_file
from ..session import ptz_sweep as ss, ptz_direction, ptz_factors, ptz_contours, ptz_identity
from ..session.ptz_segments import signature

PARAMS = ("height", "rx", "ry")
LIMITS = np.array([model.LIMIT[k] for k in PARAMS])


def mount(c, step, metres):
    vec = np.zeros(len(model.PARAMS))
    vec[[model.PARAMS.index(k) for k in PARAMS]] = step
    return model.transforms(c, np.empty((0, 3)), np.empty(0), vec, np.zeros(3), 1., metres)[0]


def normal_system(design, diff, normal, fixed, weight):
    """Use both pixel residuals for fixed observations and one projected residual elsewhere."""
    require((weight > 0).all() and np.isfinite(weight).all(), "invalid source weight")
    rows = np.concatenate([np.einsum("ijk,ij->ik", design, normal)[~fixed],
                           design[fixed].reshape(-1, 3)])
    y = np.r_[(diff*normal).sum(1)[~fixed], diff[fixed].ravel()]
    value = np.where(fixed, np.linalg.norm(diff, axis=1), abs((diff*normal).sum(1)))
    huber = 3.*np.sqrt(1.+fixed)
    w2 = weight**2*np.minimum(1., huber/np.maximum(value*weight, 1.e-12))
    scaled = np.r_[w2[~fixed], np.repeat(w2[fixed], 2)]
    require(len(y) == len(weight)+fixed.sum() and np.isfinite(rows).all() and (scaled > 0).all(), "missing rows")
    return (rows.T*scaled)@rows, rows.T@(scaled*y), value


def assemble(job):
    item, scope = tr.source(job)
    return ptz_contours.assemble(item, load_file(scope/"change.npz"))[0]


def equations(job):
    shot = assemble(job)
    c, f = ss.baseline(job), shot.f
    a = dict(shot.a, row=np.arange(shot.n), keep=np.ones(shot.n, bool))
    z = ptz_geometry.residuals(f, a, c, init=a["s"])
    s, _ = ptz_factors.tips_xy(f, c, shot.tips)
    xyz = np.empty((len(shot.frame), 3))
    xyz[:shot.n] = z["xyz"]
    for pid in np.unique(shot.pid[shot.n:]):
        ids = np.flatnonzero(shot.pid[shot.n:] == pid)
        xyz[shot.n+ids] = f.at(f.keys[pid], s[ids])[0]
    def projection(step):
        b = mount(c, step, shot.w["metres"])
        p = b.project(f.core, shot.frame, xyz)
        require(not p["status"].any(), "invalid full-source derivative")
        return p["uv"]
    diff = shot.pixel-projection(np.zeros(3))
    jac = np.stack([(projection(d)-projection(-d))/(2.*v) for d, v in
                    zip(np.diag([.1, .001, .001]), [.1, .001, .001])], axis=2)
    normal = np.vstack([z["normal"], np.eye(2)[shot.axis]])
    lhs, rhs, value = normal_system(jac, diff, normal, shot.ranks == 2, shot.weight)
    with np.load(job[1]/"transfer.npz") as data:
        require(np.array_equal(c.pts, data["pts"]) and np.array_equal(shot.weight, data["weight"])
                and np.allclose(value, abs(data["before"]), atol=1.e-7, rtol=0.), "different original factors")
    return dict(pts=c.pts, lhs=lhs, rhs=rhs, n=np.array(len(value)), original=np.array(len(shot.idx)))


def step(lhs, rhs):
    """Bounded Huber Gauss-Newton step in mm and mrad, one per physical installation."""
    q = np.linalg.cholesky(lhs).T
    target = np.linalg.solve(q.T, rhs)
    fit = lsq_linear(q*LIMITS, target, bounds=(-1., 1.), method="bvls")
    require(fit.success and np.isfinite(fit.x).all(), "failed mount step")
    return fit.x*LIMITS, np.linalg.cond(q*LIMITS)


def solve(jobs):
    blocks = {}
    for job in jobs:
        epoch = depth.installation(ss.context(job)[0])
        a = load_file(job[1]/"equations.npz")
        blocks.setdefault(epoch, []).append(a)
    result = {}
    for epoch, parts in blocks.items():
        v, cond = step(sum(x["lhs"] for x in parts), sum(x["rhs"] for x in parts))
        result[epoch] = dict(installation=epoch, **dict(zip(PARAMS, v)), condition=cond,
                factors=sum(int(x["n"]) for x in parts), rows=sum(int(x["original"]) for x in parts))
    return result


def objective(e, weight, fixed):
    return ptz_direction.loss(e*weight, 3.*np.sqrt(1.+fixed))


def evaluate(job, delta):
    shot = assemble(job)
    c, f = ss.baseline(job), shot.f
    b = mount(c, delta, shot.w["metres"])
    pose, _ = tr.clocks(f.core, c, b, 0., 0.)
    score = tr.errors(shot, f, b)
    flow = np.stack(ptz_compare.motion(shot, b), axis=1)
    with np.load(job[1]/"transfer.npz") as a:
        require(np.array_equal(a["row"], shot.idx) and np.array_equal(a["frame"], shot.frame)
                and np.array_equal(a["weight"], shot.weight) and np.array_equal(a["uv"], shot.pixel)
                and np.array_equal(a["path"], shot.pid), "unpaired mount transfer")
        cost = np.array([objective(e, shot.weight, a["fixed"]).sum() for e in (a["before"], score)])
    return dict(pts=c.pts, pose=pose, flow=flow, after=score, cost=cost)


def worker(job, fit, stage):
    from . import ptz_sweep_mount as this
    dest = job[1]
    name = "equations" if fit is None else "mount"
    token = dict(source=digest(dest/"transfer.json"), code=signature(this, model, tr, ptz_factors, ptz_geometry))
    if fit is not None:
        token.update(system=digest(dest/"equations.json"), model=fit)
    if not valid(dest, name, token):
        require(stage != "report", "stale mount comparison")
        a = equations(job) if fit is None else evaluate(job, [fit[k] for k in PARAMS])
        ptz_identity.save(dest, name, token, a, rows=read(dest/"transfer.json")["rows"])
    return read(dest/(name+".json"))["rows"]
