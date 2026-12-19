"""Separate support for camera and surface displacements from per-exposure PTZ."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linprog, lsq_linear
from scipy.spatial.transform import Rotation

from .ptz_depth_samples import PARAMS
from .ptz_inputs import require
from .ptz_offset_model import by_frame, cells

# Exploratory scales in mm, mrad. Horizontal translations are a sensitivity control.
LIMIT = dict(cam_x=200., cam_y=200., height=200., top=40., foot=40., ink=40., ice=40.,
             rx=5., ry=5., octave=100.)
HEIGHT = PARAMS.index("height")
ATTITUDE = ("rx", "ry")
MOUNT = ("height", *ATTITUDE)
SURFACE = ("top", "foot", "ice")
VARIANTS = dict(height=("height",), height_zoom=("height", "octave"), attitude=ATTITUDE,
                grounded=(*MOUNT, "top"), rigid=("cam_x", "cam_y", *MOUNT, "top"),
                rigid_zoom=("cam_x", "cam_y", *MOUNT, "top", "octave"),
                mount=MOUNT, mount_zoom=(*MOUNT, "octave"), cap=("top",), contact=("foot",),
                paint=("ice",), layers=SURFACE, joint=(*MOUNT, *SURFACE),
                joint_zoom=(*MOUNT, *SURFACE, "octave"))


def project_out(z):
    """Solve PTZ on non-ice cells only. Apply the same change to every simultaneous cell."""
    wall = z[:, 1] < 4
    j = z[:, 8:11]
    inv = np.linalg.pinv(j[wall])
    require(np.allclose(inv@j[wall], np.eye(3), atol=1.e-8), "underdetermined PTZ")
    source = np.c_[z[:, 7], z[:, 13:]]
    require(np.max(abs(source[:, 3:8].sum(1))) < 1.e-8, "raw vertical translation gauge")
    ptz = inv@source[wall]
    result = source-j@ptz
    require(np.max(abs(result[:, 3:8].sum(1))) < 1.e-8, "vertical translation gauge")
    return result, ptz, abs(j@inv).sum(1)


def valid_frames(data):
    z = data["cells"]
    for i, ids in by_frame(z[:, 0]).items():
        if data["fit"][i, -1] == 1.:
            v = z[ids]
            eff, ptz, lever = project_out(v)
            require(np.allclose(ptz[:, 0], data["fit"][i, :3], atol=1.e-7), "wall solution mismatch")
            yield i, ids, v, eff, ptz, lever


def solve_height(eff):
    h = eff[:, 1+HEIGHT]
    if not len(h) or np.mean(h*h) < .02**2:
        return None
    return float(h@eff[:, 0]/(h@h))


def worst(z, names=()):
    """Optimistic local test. PTZ is free and physical offsets may even change every frame."""
    ids = [PARAMS.index(k) for k in names]
    j = np.c_[z[:, 8:11], z[:, np.array(ids, int)+13]]
    both = np.vstack([j, -j])
    r = linprog([0.]*j.shape[1]+[1.], np.c_[both, -np.ones(len(both))], np.r_[z[:, 7], -z[:, 7]],
                bounds=[(None, None)]*3+[(-LIMIT[k], LIMIT[k]) for k in names]+[(0., None)], method="highs")
    require(r.success, "depth minimax failure")
    return float(r.fun)


def transforms(c, world, family, delta, move, fx, unit):
    """Re-evaluate the installation about its physical pivot, with ink at native chart Z."""
    dx, dy, h, top, foot, ink, ice, rx, ry = delta
    rot = Rotation.from_rotvec(np.array([rx, ry, 0.])/1000.).as_matrix()
    rig = c.rig.copy()
    rig[:9] = (rig[:9].reshape(3, 3)@rot.T).ravel()
    rig[9:12] = rot@rig[9:12]
    rig[15:18] += np.array([dx, dy, h])/(1000.*unit)
    points = world.copy()
    layers = np.where(family >= 4, 3, np.minimum(family, 2)).astype(int)
    points[:, 2] += np.array([top, foot, ink, ice])[layers]/(1000.*unit)
    return replace(c, rig=rig, ctrl=c.ctrl+move/[fx, fx, 960.]), points


class Replay:
    """Recover the actual source rows behind each cell for nonlinear checks."""
    def __init__(self, f, c, unit, ice, wall, old):
        self.f, self.c, self.unit = f, c, unit
        self.groups, scales = [], []
        start = 0
        for a, name in ((ice, "previous"), (wall, "wall_previous")):
            err = old[name]
            z, ids, factor = cells(a, err, np.zeros((len(err), 3)), a is ice)
            require(np.array_equal(z[:, :8], old["cells"][start:start+len(z), :8]), "changed replay cells")
            self.groups.extend([j+len(ice["frame"]) if a is wall else j for j in ids])
            scales.append(factor)
            start += len(z)
        require(start == len(old["cells"]), "incomplete replay")
        self.xyz, self.uv, normal = (np.vstack([ice[k], wall[k]]) for k in ("xyz", "uv", "normal"))
        self.normal = normal*np.concatenate(scales)[:, None]

    def evaluate(self, i, rows, z, delta, ptz, fx, details=False):
        ids = np.concatenate([self.groups[j] for j in rows])
        count = z[:, 3].astype(int)
        family = np.repeat(z[:, 1], count)
        move = ptz[:, 0]-ptz[:, 1:]@delta
        cam, xyz = transforms(self.c, self.xyz[ids], family, delta, move, fx, self.unit)
        q = cam.project(self.f.core, np.full(len(ids), i), xyz)
        require(not q["status"].any(), "failed nonlinear projection")
        errors = np.sum((self.uv[ids]-q["uv"])*self.normal[ids], axis=1)
        rem = np.add.reduceat(errors, np.r_[0, np.cumsum(count)[:-1]])/count
        if details:
            return self.uv[ids], q["uv"], family
        pose = cam.pose(self.f.core, cam.time[i:i+1])
        pitch = np.degrees(np.arcsin(-pose["rotation"][0, 2, 2]))
        return rem, move, pitch


def zoom_pairs(d, q, labels):
    """Same shot, same material, same station. Separate the focal extremes by at least 20%."""
    a = d["track"]
    for ids in by_frame(a[:, 1]*256+a[:, 2]).values():
        if len(ids) < 15:
            continue
        i = a[ids, 0].astype(int)
        slope = a[ids, 4]-(a[ids, 5:]*q[i]).sum(1)
        keep = slope >= .02
        if keep.sum() < 15:
            continue
        ids, slope, i = ids[keep], slope[keep], i[keep]
        p = d["pose"][i]
        order = np.argsort(p[:, 5], kind="stable")
        n = len(order)//3
        lo, hi = order[:n], order[-n:]
        fx = np.exp(p[:, 5])
        f0, f1 = np.median(fx[lo]), np.median(fx[hi])
        if f1 < 1.2*f0:
            continue
        e = a[ids, 3]
        h = e/slope
        diff = np.median(h[hi])-np.median(h[lo])
        yield dict(contour=labels[int(a[ids[0], 1])], slot=int(a[ids[0], 2]), n=n,
                   low=f0, high=f1, low_pts=int(d["pts"][i[lo[n//2]]]), high_pts=int(d["pts"][i[hi[n//2]]]),
                   low_px=np.median(e[lo]), high_px=np.median(e[hi]), low_mm=np.median(h[lo]),
                   high_mm=np.median(h[hi]), diff_mm=diff, mm_octave=diff/np.log2(f1/f0),
                   actual_dz_mm=1000.*(np.median(p[hi, 2])-np.median(p[lo, 2])))

def design(eff, octave, epoch, names, stations):
    """Shared surface shifts, separate installation corrections for each mount and epoch."""
    result = {}
    for k in names:
        base = eff[:, 1+PARAMS.index("height" if k == "octave" else k)]
        if k in SURFACE:
            result[k] = base
        else:
            for n in stations:
                result[(n, k)] = base*(epoch == n)*(octave if k == "octave" else 1.)
    return result


def fit_common(data, names):
    """Equal weight per programme/installation, exposure and then cell."""
    frames, prog, epoch, lf, family, eff = data
    stations = np.unique(epoch)
    _, p = np.unique(prog, return_inverse=True)
    _, i, size = np.unique(frames, return_inverse=True, return_counts=True)
    counts = np.bincount(p, weights=1./size[i])
    w = 1./np.sqrt(size[i]*counts[p])
    centre = {k:np.median(lf[epoch == k]) for k in stations}
    octave = lf.copy()
    for key, value in centre.items():
        octave[epoch == key] -= value
    cols = design(eff, octave/np.log(2.), epoch, names, stations)
    scale = np.array([LIMIT[k if isinstance(k, str) else k[1]] for k in cols])
    y = eff[:, 0]
    x = np.column_stack(list(cols.values()))*scale
    a, b = x*w[:, None], y*w
    q, r = np.linalg.qr(a, mode="reduced")
    fit = lsq_linear(r, q.T@b, bounds=(-1., 1.), method="bvls", tol=1.e-11)
    require(fit.success, "bounded profile failure")
    s = np.linalg.svd(r, compute_uv=False)
    rank = np.linalg.matrix_rank(r)
    result = dict(zip(cols, fit.x*scale))
    metrics = dict(rank=rank, variables=len(cols), ratio=s[-1]/s[0] if rank == len(cols) else 0.,
                   boundary=int(np.sum(abs(fit.x) >= .99999)))
    adjusted = y-x@fit.x
    for label, mask in (("all", np.ones(len(y), bool)), ("wall", family < 4), ("ice", family >= 4)):
        for name, arr in (("prior", y), ("after", adjusted)):
            metrics[name+"_"+label] = np.sqrt(np.average(arr[mask]**2, weights=w[mask]**2))
    return result, centre, metrics, adjusted

def shared_worst(cases, names):
    """Same physical shift for the entire group, separate unconstrained PTZ for every exposure."""
    from scipy import sparse
    z = np.vstack([a[1] for a in cases])
    epoch = np.concatenate([np.full(len(a[1]), a[0]) for a in cases])
    j = sparse.block_diag([v[:, 8:11] for _, v, _ in cases], format="csr")
    lf = np.concatenate([np.full(len(v), f) for _, v, f in cases])
    centres = {k:np.median(lf[epoch == k]) for k in np.unique(epoch)}
    for k in centres:
        lf[epoch == k] -= centres[k]
    columns = design(np.c_[z[:, 7], z[:, 13:]], lf/np.log(2.), epoch, names, centres)
    scale = [LIMIT[k if isinstance(k, str) else k[1]] for k in columns]
    a = sparse.hstack([j, np.column_stack(list(columns.values()))*scale], format="csr")
    b = sparse.hstack([sparse.vstack([a, -a]), -np.ones((2*len(z), 1))], format="csr")
    r = linprog([0.]*a.shape[1]+[1.], b, np.r_[z[:, 7], -z[:, 7]], method="highs",
                bounds=[(None, None)]*j.shape[1]+[(-1., 1.)]*len(scale)+[(0., None)])
    require(r.success, "shared minimax failure")
    return r.fun, r.x[:j.shape[1]].reshape(-1, 3), dict(zip(columns, r.x[j.shape[1]:-1]*scale)), centres


def physical(offsets, centre, epoch, log_f):
    delta = np.array([offsets.get(k if k in SURFACE else (epoch, k), 0.) for k in PARAMS])
    delta[HEIGHT] += offsets.get((epoch, "octave"), 0.)*(log_f-centre[epoch])/np.log(2.)
    return delta
