"""Decompose wall-derived PTZ and substitute hardware blocks within one installation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from . import ptz_depth_model as model, ptz_sweep as sw
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_revision_page import load_file
from ..session.ptz_depth import context
from ..session.ptz_identity import save
from ..session.ptz_segments import signature

# Indices use the physical camera storage order. Zoom-origin changes are not interchangeable.
BLOCKS = dict(base=(), pivot_z=(17,), pivot_xy=(15, 16), pivot=(15, 16, 17), axes=tuple(range(15)),
              mount=tuple(range(24)), radial=(31, 32, 33, 34, 38, 39, 40), tangential=(35, 36, 38, 41, 42),
              brown=(*range(31, 37), *range(38, 43)), sensor=tuple(range(26, 31)),
              lens=(*range(25, 37), *range(38, 43)), time=(37,), all=tuple(range(43)))
CONTROL = ("frame", "wall_prior", "wall_hold", "wall_free", "pan_hold", "tilt_hold", "pan_free",
           "tilt_free", "zoom_free", "support_x", "zoom_lever", "gap", "hold_error", "free_error")


def substitute(c, other, key):
    require(c.rig.shape == other.rig.shape == (43,) and c.rig[24] == other.rig[24],
            "incompatible rig layout or focal reference")
    new = c.rig.copy()
    ix = list(BLOCKS[key])
    if key in ("radial", "tangential"):
        require(c.rig[38] == other.rig[38], "different wide-angle split")
    new[ix] = other.rig[ix]
    return replace(c, rig=new)


def summarize(a):
    return float(np.sqrt(np.mean(a*a)))


def held(z):
    """Fit two angles only. Leave the entire log-f spline at its existing values."""
    wall = z[:, 1] < 4
    a = z[wall, 8:10]
    y = z[wall, 7]
    d, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    require(rank == 2, "missing pan/tilt information")
    return np.r_[d, 0.]


def movement(c, fx, step):
    return replace(c, ctrl=c.ctrl+step/[fx, fx, 960.])


def pack(f, b, w, d, ice, wall, old):
    return model.Replay(f, b, w["metres"], ice, wall, old)


def controls(runner, data, ice, s):
    """Reproduce the same cells in all arms. No hold-out, no ice measurements in the PTZ perturbation."""
    a = s["samples"]
    frames = sw.by_frame(a[:, 0])
    sites = np.full(len(a), np.nan)
    cells = np.full((len(data["cells"]), 3), np.nan)
    stats = []
    for i, ids, z, eff, q, lever in model.valid_frames(data):
        wall = z[:, 1] < 4
        pick = wall | (lever <= 4.)
        fixed = held(z)
        fx = data["pose"][i, 4]
        if i in frames:
            k = frames[i]
            j = s["rows"][k]
            c = movement(runner.c, fx, fixed)
            x = c.project(runner.f.core, ice["frame"][j], ice["xyz"][j])
            require(not x["status"].any(), "invalid hold-zoom projection")
            sites[k] = ((ice["uv"][j]-x["uv"])*ice["normal"][j]).sum(1)/a[k, sw.NY]
        if not (pick & ~wall).any():
            continue
        out = []
        for move in (fixed, q[:, 0]):
            view = q.copy()
            view[:, 0] = move
            actual, _, _ = runner.evaluate(i, ids[pick], z[pick], np.zeros(9), view, fx)
            out.append(actual)
        mask = wall[pick]
        cells[ids[pick]] = np.c_[z[pick, 7], *out]
        inc = z[pick, 8:11]@fixed
        x = z[z[:, 1] == 3, 4]
        delta = z[z[:, 1] == 1, 7]
        top = z[z[:, 1] == 0, 7]
        stats.append([i, summarize(z[wall, 7]), summarize(out[0][mask]), summarize(out[1][mask]),
                      *fixed[:2], *q[:, 0], np.ptp(x) if len(x) else 0.,
                      np.linalg.norm(np.linalg.pinv(z[wall, 8:11])[2]), np.median(delta)-np.median(top),
                      max(abs(out[0]-(z[pick, 7]-inc))), max(abs(out[1]-eff[pick, 0]))])
    require(np.isfinite(sites).all(), "missing focal control")
    return dict(pts=data["pts"], hold=sites, cells=cells, stats=np.array(stats).reshape(-1, len(CONTROL)))

def at_column(f, c, index, ice, ids):
    """Intersect the measured column with the same local projected limb, including row timing."""
    u = ice["uv"][ids]
    ref = ice["station"][ids]
    step = np.zeros(len(u))
    group = sw.by_frame(ice["path"][ids])
    x = np.empty((len(ids), 3))
    t = np.empty_like(x)
    live = np.ones(len(ids), bool)
    for n in range(6):
        for pid, k in group.items():
            key = f.keys[pid]
            s = ref[k]+step[k]
            if f.paths[key]["kind"] == 1:
                s %= 1.
            else:
                live[k] &= (s >= 0.) & (s <= 1.)
                s = np.clip(s, 0., 1.)
            x[k], t[k] = f.at(key, s)
        p = c.project(f.core, index, x, jac=True)
        tangent = np.einsum("ijk,ik->ij", p["jacobian_xyz"], t)
        error = u-p["uv"]
        if n == 0:
            initial = np.sign(tangent[:, 0])
            original_x = error[:, 0].copy()
        live &= ((p["status"] == 0) & (tangent[:, 0]*initial > 1.)
                 & (abs(tangent[:, 0]) >= .75*np.linalg.norm(tangent, axis=1)))
        if not (live & (abs(error[:, 0]) > 1.e-4)).any():
            break
        if n < 5:
            step[live] += error[live, 0]/tangent[live, 0]
            live &= abs(step) <= .04
    live &= abs(error[:, 0]) <= .001
    return np.where(live, error[:, 1], np.nan), original_x


def anchor(f, c, i, fx, xyz, uv, unit, count, design):
    """Apply a common pan/tilt/zoom change. Solve only on the same observed board/ink cells."""
    frames = np.full(len(xyz), i)
    starts = np.r_[0, np.cumsum(count)[:-1]]
    def residual(step):
        view = movement(c, fx, step)
        p = view.project(f.core, frames, xyz)
        require(not p["status"].any(), "invalid swapped projection")
        d = uv-p["uv"]
        e = np.add.reduceat((d*unit).sum(1), starts)/count
        return e, d
    move = np.zeros(3)
    for n in range(7):
        e, diff = residual(move)
        if n == 1 or n == 4:
            design = np.column_stack([(e-residual(move+delta)[0])/.001 for delta in .001*np.eye(3)])
        delta, _, rank, _ = np.linalg.lstsq(design, e, rcond=None)
        require(rank == 3, "swapped camera lost wall rank")
        if n and abs(delta).max() < .0001:
            break
        move += delta
    else:
        e, diff = residual(move)
    return movement(c, fx, move), e, diff, move, max(abs(delta))


CROSS = ("frame", "wall_rms", "wall_max", "ink_rms", "ink_p90", "pan", "tilt", "zoom",
         "step_error", "projected", "covered", "x_p90", "bad")


def crossed(runner, other, d, ice, sweep, chosen):
    """Exact local crossover on the actual exposures of opposite outcomes."""
    a = sweep["samples"]
    frames = sw.by_frame(a[:, sw.S])
    all_ids = np.flatnonzero(np.isin(a[:, sw.S], chosen))
    where = np.full(len(a), -1, int)
    where[all_ids] = np.arange(len(all_ids))
    curves = np.full((len(all_ids), len(BLOCKS)), np.nan)
    metrics = np.full((len(chosen), len(BLOCKS), len(CROSS)), np.nan)
    metrics[:, :, -1] = 1.
    metrics[:, :, 0] = np.asarray(chosen)[:, None]
    for i, ids, z, _, _, _ in model.valid_frames(d):
        if i not in chosen or i not in frames:
            continue
        k = chosen.index(i)
        take = z[:, 1] < 4
        index = np.concatenate([runner.groups[j] for j in ids[take]])
        count = z[take, 3].astype(int)
        ink = np.repeat(z[take, 1] >= 2, count)
        y = runner.uv[index]
        fx = d["pose"][i, 4]
        src = sweep["rows"][frames[i]]
        results = {}
        for j, name in enumerate(BLOCKS):
            c = substitute(runner.c, other, name)
            key = c.rig.tobytes()
            if key not in results:
                view, e, diff, move, precision = anchor(runner.f, c, i, fx, runner.xyz[index], y,
                                                       runner.normal[index], count, z[take, 8:11])
                shifts = np.linalg.norm(diff[ink], axis=1)
                offsets, dx = at_column(runner.f, view, ice["frame"][src], ice, src)
                results[key] = offsets, [i, summarize(e), max(abs(e)), summarize(shifts),
                    np.percentile(shifts, 90), *move, precision, len(offsets), np.isfinite(offsets).sum(),
                    np.percentile(abs(dx), 90), float(precision > .01)]
            offsets, info = results[key]
            curves[where[frames[i]], j] = offsets
            metrics[k, j] = info
    return dict(pts=d["pts"], selected=all_ids, errors=curves, metrics=metrics)


def worker(job, swaps, stage):
    from . import ptz_sweep_controls as this
    from ..session.ptz_sweep import baseline, measurements, tag
    w, _, _, _ = context(job[0])
    dest = job[1]
    key = dict(source=digest(dest/"sweep.json"), code=signature(this, sw, model))
    d, ice, wall, old = measurements(job)
    from .ptz_geometry import field
    s = load_file(dest/"sweep.npz")
    f, b = field(w), baseline(job)
    runner = pack(f, b, w, d, ice, wall, old) if len(s["samples"]) else None
    if not valid(dest, "controls", key):
        require(stage != "report", "changed control inputs")
        data = controls(runner, d, ice, s) if runner else dict(pts=d["pts"], hold=np.empty(0),
                 cells=np.full((len(d["cells"]), 3), np.nan), stats=np.empty((0, len(CONTROL))))
        save(dest, "controls", key, data, frames=len(data["stats"]))
    for other, chosen, name in swaps:
        reference = context(other[0])[0]
        require((w["epoch"], w["mount"], w["metres"]) ==
                (reference["epoch"], reference["mount"], reference["metres"]), "different physical installations")
        token = dict(key, source_shot=tag(other), camera=other[2]["sha256"], frames=chosen)
        if not valid(dest, name, token):
            require(stage != "report", "changed camera crossover")
            z = crossed(runner, baseline(other), d, ice, s, chosen)
            save(dest, name, token, z, failed=int(z["metrics"][:, :, -1].sum()))
    return read(dest/"controls.json")["frames"]
