"""Shared physical head / lens calibration on fixed native PTZ trajectories."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import ptz_bundle as bundle
from .ptz_experiment import save_arrays
from ..review import ptz_rail_profiles as rail, ptz_replay as replay
from ..review.ptz_comparison import replace_camera
from ..review.ptz_geometry import batches
from ..review.ptz_inputs import digest, require

NAMES = bundle.PARAMS + bundle.HEAD_PARAMS
# Static installation, moving entrance pupil and Brown zoom law are disjoint.
HEAD = ("roll", "pivot_x", "pivot_y", "height", "pan_e1", "pan_e2", "tilt_axis",
        "arm_x", "arm_y", "arm_z", "spacing")
LENS = tuple(h for h in NAMES if h not in HEAD and h != "readout")
ARMS = {"installation": HEAD, "lens": LENS, "joint": HEAD + LENS}


def change(rig, x, metres):
    require(len(rig) == 43 and len(x) == len(NAMES) and np.isfinite(x).all(), "unsupported camera chart")
    require(x[NAMES.index("readout")] == 0., "readout is fixed")
    new = bundle.mount(rig, bundle.head_scales(metres)*x)
    # Avoid any normalization noise on an unmodified installation.
    if not any(x[NAMES.index(h)] for h in HEAD):
        new[:22] = rig[:22]
    return new


def stations(f, ids, s):
    xyz = np.empty((len(s), 3))
    tangent = np.empty_like(xyz)
    for ix in batches(dict(path=ids, keep=np.ones(len(ids),bool))):
        xyz[ix], tangent[ix] = f.at(f.keys[ids[ix[0]]], s[ix])
    return xyz, tangent


def observations(f, cam, a, z):
    """Retain the original station, including both components of every fixed landmark."""
    xyz, tangent = stations(f, a["path"], z["station"])
    fixed = a["fixed"]
    def residual(c):
        p = c.project(f.core, a["frame"], xyz, jac=True)
        require(not p["status"].any(), "unsupported moving projection")
        t = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
        norm = np.linalg.norm(t, axis=1)
        uv = a["uv"]-p["uv"]
        e = (t[:,0]*uv[:,1]-t[:,1]*uv[:,0])/norm
        e[fixed] = uv[fixed,0]
        return np.concatenate((e, uv[fixed,1]))
    return residual


def distances(e, fixed):
    n = len(fixed)
    out = abs(e[:n])
    out[fixed] = np.hypot(out[fixed], e[n:])
    return out


def relative(f, z, a):
    """Implicit derivative of the ice and vertical-edge intercepts at common x.

    Use every valid re-read for fitting. The comparison separately returns to the
    original accepted columns and requires both physical references there.
    """
    empty = np.empty(0)
    if not len(z["frame"]):
        return empty, empty, lambda c: empty
    use = z["agree"] & ~z["conflict"] & z["top_valid"]
    if not use.any():
        return empty, empty, lambda c: empty
    valid = np.flatnonzero(use)
    ad = np.flatnonzero(z["print_valid"][valid] & (z["panel"][valid] >= 0))
    ix = valid[ad]
    frame = z["frame"][valid]
    u = z["coords"][valid]
    n = len(valid)
    pid = np.r_[z["path"][valid], np.full(n,rail.rails(f)[0]), z["panel"][ix]]
    s = np.r_[u[:,2], z["top_station"][valid], z["ad_station"][ix]]
    slope = np.r_[u[:,9], z["tilt"][valid], z["angle"][ix]]
    tick = np.r_[frame, frame, frame[ad]]
    xyz = stations(f, pid, s)[0]
    # One vote per exposure for the paired material, equal in total to that
    # exposure's raw least-squares mass. Two vertical witnesses share the vote.
    source = np.bincount(a["frame"], a["weight"]**2, minlength=len(z["pts"]))
    repeated = np.r_[frame, frame[ad]]
    mass = np.maximum(1.,source[repeated])/np.bincount(repeated)[repeated]
    error = np.r_[u[:,10]-z["blue"][valid], u[ad,10]-z["print_delta"][ix]]
    def response(c):
        p = c.project(f.core, tick, xyz)
        require(not p["status"].any(), "unsupported paired projection")
        v = p["uv"][:,1] - slope*p["uv"][:,0]
        return np.r_[v[n:2*n]-v[:n], v[2*n:]-v[ad]]
    return error, mass, response


def make_block(w, f, k, item, cache, dest):
    """One reusable physical Jacobian for all three nested models."""
    path = w["out"]/"automatic"/item["selected"]/(k+".npz")
    raw = w["out"]/(k+"_final_data.npz")
    require(digest(path) == item["final"]["camera"] and digest(raw) == item["data"], "changed data " + k)
    cam = replace_camera(path)
    z = replay.arrays(path)
    a = replay.arrays(raw)
    require(a["keep"].all() and np.all(a["weight"] > 0.)
            and np.array_equal(cam.pts[a["frame"]], a["pts"])
            and str(a["field_sha256"]) == w["field"] and str(z["data_sha256"]) == item["data"],
            "changed measurement scope " + k)
    fixed = a["fixed"]
    fun = observations(f, cam, a, z)
    e = fun(cam)
    require(np.max(abs(distances(e,fixed)-abs(z["err"]))) < 1.e-6, "base projection " + k)
    columns = replay.arrays(cache/(k+".columns.npz"))
    require(np.array_equal(columns["pts"], cam.pts) and str(columns["camera"]) == item["final"]["camera"]
            and str(columns["field"]) == w["field"] and np.array_equal(columns["tb"], w["tb"])
            and str(columns["source"]) == w["source_sha256"], "column binding " + k)
    gap, mass, extra = relative(f, columns, a)
    jac = np.zeros((len(e)+len(gap),len(NAMES)), order="F")
    unit = 1.e-4
    for name in ARMS["joint"]:
        j = NAMES.index(name)
        def evaluate(sign):
            inc = np.zeros(len(NAMES))
            inc[j] = sign*unit
            c = replace(cam, rig=change(cam.rig, inc, w["metres"]))
            return np.r_[fun(c), extra(c)]
        jac[:,j] = (evaluate(1.)-evaluate(-1.))/(2.*unit)
    require(np.isfinite(jac).all() and np.isfinite(gap).all(), "camera derivatives " + k)
    save_arrays(dest, rig=cam.rig, jac=jac, fixed=fixed, residual=np.r_[e,gap],
                weight=np.r_[a["weight"]**2,a["weight"][fixed]**2,mass],
                camera=item["final"]["camera"], shot=k, mount=item["mount"])
    print("linearized", k, len(fixed), "measurements", len(gap), "paired", flush=True)

def normal(blocks):
    """Robust shared normal equations. All original samples retain positive mass."""
    H = np.eye(len(NAMES))*240.
    g = np.zeros(len(NAMES))
    for b in blocks:
        J, e = b["jac"], b["residual"]
        for start in range(0, len(e), 65536):
            sl = slice(start,start+65536)
            w = b["weight"][sl]/np.maximum(1., abs(e[sl])/2.)
            H += J[sl].T @ (w[:,None]*J[sl])
            g += J[sl].T @ (w*e[sl])
    return H, g


def violation(b, x):
    """Separate violated half-spaces, using the Euclidean ball for two-axis points."""
    mask = b["fixed"]
    n = len(mask)
    e = b["residual"][:n + mask.sum()]
    rows = b["jac"][:len(e)]
    old = distances(e,mask)
    y = e + rows@x
    new = distances(y,mask)
    # The safety buffer shrinks to zero at the original limit. Zero change stays feasible.
    limit = 4. - np.minimum(.001,.03*(4.-old))
    bad = np.flatnonzero((old < 4.) & (new > limit+1.e-7))
    if not len(bad):
        return None
    if len(bad) > 64:
        bad = bad[np.argpartition((new-limit)[bad], -64)[-64:]]
    direction = (y[bad]/new[bad])[:, None]*rows[bad]
    pos = np.flatnonzero(mask[bad])
    if len(pos):
        second = n + np.searchsorted(np.flatnonzero(mask), bad[pos])
        direction[pos] += (y[second]/new[bad[pos]])[:,None]*rows[second]
    return direction, limit[bad]-new[bad]+direction@x


def fit(blocks, equations, arm):
    """Constrain every sibling shot simultaneously. Keep the pre-guard proposal for audit."""
    import clarabel
    from scipy import sparse

    H, g = equations
    active = np.array([NAMES.index(h) for h in ARMS[arm]])
    n = len(active)
    scale = max(1.,float(np.linalg.norm(g[active],np.inf)))
    cost = sparse.csc_matrix(np.triu(H[np.ix_(active,active)])/scale)
    linear = g[active]/scale
    A = np.vstack([np.eye(n),-np.eye(n)])
    bound = np.full(2*n,2.)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = 1.e-10
    proposal = None
    rounds = 0
    while True:
        sol = clarabel.DefaultSolver(cost,linear,sparse.csc_matrix(A),bound,
                    [clarabel.NonnegativeConeT(len(bound))],settings).solve()
        require(str(sol.status) in ("Solved","AlmostSolved"), "calibration QP " + str(sol.status))
        x = np.zeros(len(NAMES))
        x[active] = sol.x
        require(np.isfinite(x).all(), "invalid shared step")
        if proposal is None:
            proposal = x.copy()
        cuts = [part for b in blocks if (part := violation(b,x)) is not None]
        if not cuts:
            return proposal, x, dict(rounds=rounds, faces=len(bound)-2*n)
        for J, rhs in cuts:
            A = np.vstack([A, J[:,active]])
            bound = np.r_[bound,np.maximum(0.,rhs)]
        rounds += 1
        require(rounds <= 100, "calibration constraint generation did not converge")


def screen(blocks, data, metres, x):
    """Nonlinear native replay on the actual measured stations and full live optical domain."""
    from .ptz_resection import trajectory_domain
    from .ptz_local_zoom import station_replay

    rig = change(blocks[0]["rig"], x, metres)
    stats = {}
    for b in blocks:
        k = str(b["shot"])
        f, cam, a, z = data[k]
        current = replace(cam,rig=rig)
        _, margin = trajectory_domain(current, f)
        cur = station_replay(f, a, current, z["station"])
        old, new = abs(z["err"]), abs(cur["err"])
        bad = (old<4.) & (new>=4.)
        shift = np.linalg.norm(z["duv"]-cur["duv"],axis=1)
        stats[k] = dict(crossed=int(bad.sum()), severe=int(np.sum(bad & (old<2.))),
                        returned=int(np.sum((old>=4.) & (new<4.))),
                        margin=float(margin.min()), rows=len(new),
                        displacement_px=np.percentile(shift,[50,95,100]).tolist(),
                        rms_px=float(np.sqrt(np.mean(new**2))))
    return stats


def solve_mount(w, f, cache, keys):
    """Fit a single vector per installation, with an independent trust region per arm."""
    blocks, data = [], {}
    for k in keys:
        b = replay.arrays(cache/(k+".npz"))
        path = w["out"]/w["solution"]/(k+".npz")
        require(str(b["shot"]) == k and digest(path) == str(b["camera"]), "stale chart " + k)
        cam = replace_camera(path)
        require(np.array_equal(cam.rig,b["rig"]) and
                (not blocks or (np.array_equal(cam.rig,blocks[0]["rig"]) and
                                str(b["mount"]) == str(blocks[0]["mount"]))), "split installation")
        blocks.append(b)
        data[k] = f, cam, replay.arrays(w["out"]/(k+"_final_data.npz")), replay.arrays(path)
    require(len(blocks) > 1, "shared calibration needs at least two shots")
    H, g = normal(blocks)
    base = blocks[0]["rig"]
    result = dict(shots=keys, original=base.tolist(), measurements=sum(len(b["fixed"]) for b in blocks),
                  pairs=sum(len(b["residual"])-len(b["fixed"])-int(b["fixed"].sum()) for b in blocks), arms={})
    for arm in ARMS:
        raw, step, report = fit(blocks,(H,g),arm)
        proposed = screen(blocks, data, w["metres"], raw)
        fraction = 1.
        while True:
            final = screen(blocks, data, w["metres"], fraction*step)
            if all(r["crossed"] == 0 and r["margin"] >= .35 for r in final.values()):
                break
            fraction *= .5
            require(fraction > np.finfo(float).eps, "no admissible nonlinear step")
        x = fraction*step
        result["arms"][arm] = dict(**report, fraction=fraction, proposal=raw.tolist(),
            before_guard=proposed, after_guard=final, step=x.tolist(), delta=(x*bundle.head_scales(w["metres"])).tolist(),
            rig=change(base,x,w["metres"]).tolist())
        print(str(blocks[0]["mount"]), arm, report, "before guard", sum(r["crossed"] for r in proposed.values()),
              "accepted scale", fraction, "max displacement", max(r["displacement_px"][-1] for r in final.values()),
              flush=True)
    return result
