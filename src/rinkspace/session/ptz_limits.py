"""PTZ-only constrained relinearization with native robust normal equations."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse

from .ptz_direction import extend, read_shot
from .ptz_experiment import local_step, save_arrays
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file

# All limits are on increments relative to registration, not on PTZ velocity.
DELTA_PX = 3.
LINEAR_PX = 2.5
STEP_PX = .4


def velocity_bounds(shot):
    c = shot.c
    fx = c.pose(shot.native, c.time)["fx"]
    tc = c.first+(np.arange(len(c.ctrl)-1)+.5)*c.dt
    mag = np.interp(tc, c.time, fx)
    scale = np.c_[mag, mag, np.full(len(mag), 960.)].ravel()
    change = sparse.diags(scale) @ (shot.motion[3:]-shot.motion[:-3])
    return change.tocsr(), np.full(len(scale), STEP_PX)


def qp(h, g, mat, bound):
    """h contains the upper triangle. Solve in total spline increments."""
    import clarabel
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    problem = clarabel.DefaultSolver(h.tocsc(), g, mat.tocsc(), bound,
                                     [clarabel.NonnegativeConeT(len(bound))], settings)
    solution = problem.solve()
    require(str(solution.status) in ("Solved", "AlmostSolved"), str(solution.status))
    x = np.asarray(solution.x)
    require(np.isfinite(x).all() and np.max(mat@x-bound) < 1.e-5, "invalid constrained step")
    return x


def equations(gpu):
    result = gpu.linearize()["summary"]
    blocks = gpu.export_sparse_blocks()
    g = blocks["shared_g"]
    upper = sparse.csr_matrix((blocks["shared_values"], blocks["csr_columns"], blocks["csr_offsets"]),
                              shape=(len(g), len(g)))
    require(not result["failed_rows"] and np.isfinite(result["huber_cost"])
            and np.isfinite(g).all() and np.isfinite(upper.data).all(), "native linearization")
    return result["huber_cost"], upper, g


def camera(shot, x):
    c = shot.c
    return replace(c, ctrl=c.ctrl+(shot.motion@x).reshape(-1, 3))


def resident(shot, cam):
    return shot.resident(cam, shot.f, np.zeros(shot.ng), shot.c, shot.a["s"], shot.a["normal"], False)


class Limits:
    """Separation oracle. Only violating rows need explicit high-dimensional Jacobians."""
    def __init__(self, shot, e):
        self.shot = shot
        self.ids = np.r_[np.flatnonzero(e["kind"] > 0), np.arange(len(e["row"]), shot.n)]
        self.fixed = shot.a["fixed"][self.ids]
        self.normals = shot.a["normal"][self.ids]
        self.pixel = np.vstack([e["uv"], shot.a["uv"][len(e["row"]):]])[self.ids]
        self.origin = self.residual(shot.c)
        self.ref = self.magnitude(self.origin)
        self.cut = np.zeros(len(self.ref), bool)
        change, bound = velocity_bounds(shot)
        self.mat = sparse.vstack([change, -change], format="csr")
        self.bound = np.tile(bound, 2)

    def residual(self, cam):
        a = self.shot.a
        q = cam.project(self.shot.native, a["frame"][self.ids], a["xyz"][self.ids])
        require(not q["status"].any() and np.isfinite(q["uv"]).all(), "unprojectable anchor")
        return q["uv"]-self.pixel

    def magnitude(self, residual):
        return np.where(self.fixed, np.linalg.norm(residual, axis=1),
                        abs(np.sum(residual*self.normals, axis=1)))

    def excess(self, cam):
        return self.magnitude(self.residual(cam))-self.ref

    def separate(self, gpu, loss):
        ids = np.flatnonzero((loss > DELTA_PX) & ~self.cut)
        if not len(ids):
            return False
        # Keep the strongest cut per exposure. Check every remaining row
        # again after resolving, including rows on the same path.
        view = ids[np.argsort(-loss[ids], kind="stable")]
        _, index = np.unique(self.shot.frame[self.ids[view]], return_index=True)
        chosen = view[index]
        self.cut[chosen] = True
        for start in range(0, len(chosen), 256):
            take = chosen[start:start+256]
            j = gpu.probe_rows(self.ids[take])[:, :, :-1]
            fixed = self.fixed[take]
            normals = self.normals[take][~fixed]
            slope = np.einsum("ijk,ij->ik", j[~fixed], normals)
            value = np.sum(self.origin[take][~fixed]*normals, axis=1)
            limit = abs(value)+LINEAR_PX
            # Limit the vector displacement of an identified 2-D landmark.
            if fixed.any():
                size = 2*fixed.sum()
                slope = np.vstack([slope, j[fixed].reshape(size, -1)])
                value = np.r_[value, np.zeros(size)]
                limit = np.r_[limit, np.full(size, LINEAR_PX/np.sqrt(2))]
            d = sparse.csr_matrix(slope)
            self.mat = sparse.vstack([self.mat, d, -d], format="csr")
            self.bound = np.r_[self.bound, limit-value, limit+value]
        return True


def solve(shot, e):
    limits = Limits(shot, e)
    x = np.zeros(shot.motion.shape[1])
    trace = []
    with resident(shot, shot.c) as ref:
        cost, upper, g = equations(ref)
        initial = cost
        while True:
            h = upper+sparse.triu(upper, k=1).T
            damping = sparse.diags(1.e-6*np.maximum(upper.diagonal(), 1.))
            while True:
                y = qp(upper+damping, g-(h+damping)@x, limits.mat, limits.bound)
                loss = limits.excess(camera(shot, y))
                if not limits.separate(ref, loss):
                    break
            # Test the nonlinear camera, including row times, before accepting.
            alpha = 1.
            while True:
                trial = x+alpha*(y-x)
                candidate = camera(shot, trial)
                if alpha < 1.:
                    loss = limits.excess(candidate)
                worst = np.max(loss, initial=0.)
                new = None
                if worst <= DELTA_PX:
                    with resident(shot, candidate) as gpu:
                        new, h1, g1 = equations(gpu)
                accepted = new is not None and new < cost
                trace.append([cost, np.nan if new is None else new, alpha, worst,
                              limits.cut.sum(), int(accepted)])
                if accepted:
                    change = (cost-new)/max(1., cost)
                    cost, upper, g, x = new, h1, g1, trial
                    break
                alpha *= .5
                if np.max(abs(alpha*(y-x)), initial=0.) < 1.e-5:
                    reason = "no_decreasing_step"
                    break
            if not accepted:
                break
            if change < 1.e-6:
                reason = "relative_cost"
                break
    cam = camera(shot, x)
    matrix, _ = velocity_bounds(shot)
    require(np.max(limits.excess(cam), initial=0.) <= DELTA_PX
            and np.max(abs(matrix@x), initial=0.) <= STEP_PX+1.e-5, "nonlinear guard violation")
    return dict(ctrl=cam.ctrl, rig=cam.rig, pts=cam.pts, time=cam.time, first=cam.first, dt=cam.dt,
                delta=x, trace=np.asarray(trace), initial=initial, final=cost, steps=len(trace),
                accepted=int(np.sum(np.asarray(trace)[:, -1])), reason=reason,
                protected=len(limits.ids), cuts=limits.ids[limits.cut])


def fit(job, key):
    item, dest, _ = job
    shot, e = read_shot(item)
    require(np.array_equal(shot.idx, e["row"]) and np.array_equal(shot.c.pts, e["pts"]), "observation alignment")
    n, weights = shot.n, shot.weight.copy()
    a, b = load_file(item[1]/"tracks.npz"), load_file(dest/"border.npz")
    extend(shot, a)
    edges = shot.n-n
    extend(shot, b)
    extra = shot.n-n-edges
    require(np.array_equal(weights, np.r_[shot.weight[:n], shot.weight[shot.n:]])
            and (shot.weight > 0).all() and extra == int(b["accepted"].sum()), "weights changed")
    # Matched control for separating new measurements from the trajectory limits.
    if extra and not valid(dest, "expanded", key):
        delta = np.zeros(shot.ng+4)
        normals = dict(rig=shot.c.rig, seed=shot.c.ctrl,
                       conditional=np.zeros((shot.motion.shape[1], len(delta)+1)))
        local_step(shot, dest, "expanded", delta, normals, key["border"])
        save_json(dest/"expanded.json", dict(key=key, sha256=digest(dest/"expanded.npz")))
    control = dest/"expanded.npz" if extra else item[1]/"edges.npz"
    result = solve(shot, e)
    with np.load(control) as z:
        require(np.isclose(z["initial"], result["initial"], rtol=1.e-9), "different starting objective")
        reason = str(z["reason"])
    save_arrays(dest/"guarded.npz", **result)
    save_json(dest/"guarded.json", dict(key=key, sha256=digest(dest/"guarded.npz"), rows=n,
              edges=edges, extra=extra, tips=len(shot.tips), cuts=len(result["cuts"]),
              control=str(control), control_sha256=digest(control), control_stop=reason,
              **{k:result[k] for k in ("protected", "initial", "final", "steps", "accepted", "reason")}))
    return result["reason"], result["accepted"], len(result["cuts"])
