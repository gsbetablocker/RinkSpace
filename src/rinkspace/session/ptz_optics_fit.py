"""Profile zoom optics after eliminating PTZ, then re-fit every trajectory nonlinearly."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from rinkspace.review.ptz_audit import save_json
from rinkspace.review.ptz_inputs import digest, read, require
from rinkspace.review.ptz_mounts import identity
from .ptz_experiment import local_step
from .ptz_optics import COLUMNS, MODES, VARIANTS, OpticalShot, verified, weighted

PUPIL_CM = 8.
LENS_PX = 8.


def responses(rig, logf):
    """Change in lever depth (cm) and ideal-grid ray landing position (px)."""
    z = logf-np.log(rig[24])
    pupil = np.stack([z, z*z], axis=1)
    u, v = np.meshgrid(np.linspace(0., 1919., 5), np.linspace(0., 1079., 5))
    fx, fy = (np.exp(logf+s*rig[28]/2)[:, None] for s in (1, -1))
    x = (u.ravel()-(rig[26]+rig[29]*z)[:, None])/fx
    y = (v.ravel()-(rig[27]+rig[30]*z)[:, None])/fy
    r2 = x*x+y*y
    k = np.stack([fx*x*r2, fy*y*r2], axis=2)
    second = k*r2[:, :, None]
    p = np.stack([2*fx*x*y, fy*(r2+2*y*y)], axis=2)
    q = np.stack([fx*(r2+2*x*x), 2*fy*x*y], axis=2)
    hinge = np.maximum(rig[38]-logf, 0.)[:, None, None]**2
    slope = z[:, None, None]
    lens = np.stack((k, k*slope, second, second*slope, p, q, k*hinge, second*hinge,
                     p*hinge, q*hinge), axis=3)
    return pupil, lens.reshape(-1, 2, 10)


def profile(h, g, n, pupil, lens, use_pupil, use_lens):
    """Small convex step within a physical trust region on sampled rays and focal lengths."""
    sensitivity = np.r_[abs(pupil).max(axis=0)/PUPIL_CM,
                        np.linalg.norm(lens, axis=1).max(axis=0)/LENS_PX]
    active = np.r_[np.repeat(use_pupil, 2), np.repeat(use_lens, 10)] & (sensitivity > 1e-9)
    delta = np.zeros(len(g))
    if not active.any():
        return delta
    basis = np.eye(len(g))[:, active]/sensitivity[active]
    A = pupil@basis[:2]/PUPIL_CM
    B = lens@basis[2:]/LENS_PX
    # Give nearly cancelling columns a finite penalty per exposure.
    Q = basis.T@h@basis+.01*n*np.eye(active.sum())
    b = g@basis
    scale = max(abs(Q).max(), abs(b).max(), 1.)
    Q, b = Q/scale, b/scale

    def limits(x):
        return np.r_[1.-(A@x)**2, 1.-np.sum((B@x)**2, axis=1)]

    def derivative(x):
        return -2*np.vstack([(A@x)[:, None]*A, np.einsum("ij,ijk->ik", B@x, B)])

    x = np.linalg.solve(Q, -b)
    if limits(x).min() < 0 or abs(x).max() > 4:
        result = minimize(lambda v: (.5*v@Q@v+b@v, Q@v+b), np.zeros_like(x), jac=True,
                          method="SLSQP", bounds=[(-4., 4.)]*len(x),
                          constraints=[dict(type="ineq", fun=limits, jac=derivative)],
                          options={"ftol":1e-12, "maxiter":500})
        require(result.success, "optics profile: "+result.message)
        x = result.x
    require(np.isfinite(x).all() and limits(x).min() >= -1e-7, "outside sampled optical envelope")
    return basis@x


def information(h, raw):
    """Normalized rank and fraction of pupil information left after profiling the other blocks."""
    d = np.sqrt(np.maximum(1e-30, np.diag(h)))
    a = h/np.outer(d, d)
    v = np.linalg.eigvalsh(a)
    cross = a[:2, 2:]
    remain = a[:2, :2]-cross@np.linalg.pinv(a[2:, 2:], rcond=1e-8, hermitian=True)@cross.T
    ratio = np.diag(h)[:2]/np.maximum(1e-30, np.diag(raw)[:2])
    return dict(rank=int((v > max(v[-1]*1e-6, 1e-10)).sum()), spectrum=v.tolist(),
                retained_ptz=ratio.tolist(), retained_ptz_lens=(ratio*np.diag(remain)).tolist())


def profiles(items, out):
    groups = defaultdict(list)
    for item in items:
        groups[identity(item[0])].append(item)
    rows, params = [], {}
    for group, members in sorted(groups.items()):
        z, rig = [], None
        for *_, evidence, dest in members:
            require(verified(dest, read(dest/"normals.json")["hashes"]), "changed Schur block")
            with np.load(evidence/"recovered_replay.npz") as replay, np.load(dest/"standard.npz") as s:
                z.append(replay["pose_ptz"][:, 0, 2])
                if rig is None:
                    rig = s["rig"]
                require(np.array_equal(rig, s["rig"]), "inconsistent physical group")
        z = np.concatenate(z)
        pupil, lens = responses(rig, np.linspace(z.min(), z.max(), 65))
        params[group] = {}
        for j, mode in enumerate(MODES):
            h = np.zeros((len(COLUMNS),)*2)
            raw, g = np.zeros_like(h), np.zeros(len(COLUMNS))
            for *_, dest in members:
                with np.load(dest/(mode+".npz")) as s:
                    require(np.array_equal(rig, s["rig"]), "changed rig for balance")
                    h += s["H"]
                    g += s["g"]
                    raw += s["raw_H"]
            for k, name in enumerate(VARIANTS[j*4:j*4+4]):
                x = profile(h, g, len(z), pupil, lens, bool(k & 1), bool(k & 2))
                params[group][name] = x
                p = pupil@x[:2]
                distortion = np.linalg.norm(lens@x[2:], axis=1)
                rows.append(dict(epoch=group[0], mount=group[1], variant=name, mode=mode,
                                 frames=len(z), shots=len(members), focal_px=np.exp(np.quantile(z, [0,.5,1])).tolist(),
                                 delta=x.tolist(), predicted_gain=float(-g@x-.5*x@h@x),
                                 pupil_range_cm=[float(p.min()), float(p.max())],
                                 lens_peak_px=float(distortion.max()), **information(h, raw)))
    save_json(out/"profiles.json", dict(solver=digest(Path(__file__)), columns=list(COLUMNS), rows=rows))
    return params


def fit_key(dest):
    return dict(profiles=digest(dest.parents[1]/"profiles.json"), blocks=digest(dest/"normals.json"),
                solver=digest(Path(__file__)))


def fit(item, spec, params):
    w, src, _, _, dest = item
    key = fit_key(dest)
    done = dest/"fit.json"
    if done.is_file():
        old = read(done)
        if old["key"] == key and verified(dest, old["hashes"]):
            return "cached"
    shot = OpticalShot(w, src, spec)
    weights = (shot.weight, weighted(shot)[0])
    for j, mode in enumerate(MODES):
        shot.weight = weights[j]
        with np.load(dest/(mode+".npz")) as z:
            normals = dict(z)
        # local_step expects the frozen scene block before the physical camera columns.
        c = normals["conditional"]
        normals["conditional"] = np.c_[c[:, 0], np.zeros((len(c), shot.ng)), c[:, 1:]]
        for name in VARIANTS[j*4:j*4+4]:
            if name == "recovered":
                continue
            delta = np.r_[np.zeros(shot.ng), params[identity(w)][name]]
            local_step(shot, dest, name, delta, normals, key["profiles"])
    save_json(done, dict(key=key, hashes={k+".npz":digest(dest/(k+".npz")) for k in VARIANTS[1:]}))
    return shot.n
