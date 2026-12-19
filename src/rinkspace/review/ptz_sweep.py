"""Same-shot sweeps of measured ice against simultaneous board controls."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import ptz_depth_model as model
from .ptz_inputs import require
from .ptz_offset_model import by_frame

# All vertical residuals use observed minus projected, downward positive.
COLUMNS = ("frame", "material", "slot", "x", "y", "ny", "fx", "pitch", "height", "previous",
           "wall_ptz", "roll_pred", "foot_local", "top_local", "roll_mrad", "roll_lever")
S, M, K, X, Y, NY, FX, PITCH, Z, PREV, REST, ROLL, FOOT, TOP, RHO, LEVER = range(len(COLUMNS))
WALL = ("frame", "cells", "slope_top", "slope_foot", "roll_mrad", "condition", "prior_rms", "roll_rms",
        "angle_ok", "nonlinear")


def align(ice, track, labels):
    def identity(i, m, s):
        return (i.astype(np.int64)*len(labels)+m.astype(np.int64))*256+s.astype(np.int64)
    raw = identity(ice["frame"], ice["material"], ice["slot"])
    target = identity(*track[:, :3].T)
    order = np.argsort(raw)
    loc = np.searchsorted(raw[order], target)
    require((loc < len(raw)).all() and len(np.unique(raw)) == len(raw)
            and len(np.unique(target)) == len(target), "duplicate or missing ice station")
    ids = order[loc]
    require(np.array_equal(raw[ids], target), "station identity")
    return ids


def rotate(c, mrad):
    """Fixed optical roll. Rotate the camera-frame axle and lever to keep the centre stationary."""
    rot = Rotation.from_rotvec([0., 0., mrad/1000.]).as_matrix()
    rig = c.rig.copy()
    rig[:9] = (rot@rig[:9].reshape(3, 3)).ravel()
    rig[12:15] = rot@rig[12:15]
    rig[18:21] = rot@rig[18:21]
    return replace(c, rig=rig)


def bracket(x, uv, delta):
    """Interpolate only across short intervals supported by actual observations on both sides."""
    result = np.full(len(x), np.nan)
    if len(uv) < 2:
        return result
    order = np.argsort(uv)
    u = uv[order]
    j = np.searchsorted(u, x)
    k = np.flatnonzero((j > 0) & (j < len(u)))
    span = u[j[k]]-u[j[k]-1]
    good = k[(span >= 1.) & (span <= 240.)]
    result[good] = np.interp(x[good], u, delta[order])
    return result


def slope(x, e):
    if len(x) < 3 or np.ptp(x) < 640.:
        return np.nan
    a = (x-x.mean())/1000.
    return float(a@e/(a@a))


def screen(f, b, d, ice, wall, old, labels):
    """A roll learned entirely from the rails and ink, evaluated on the unchanged ice pixels."""
    a = d["track"]
    samples = np.full((len(a), len(COLUMNS)), np.nan)
    empty = dict(pts=d["pts"], samples=samples, rows=np.empty(0, int), wall=np.empty((0, len(WALL))))
    if not len(a):
        return empty
    j = align(ice, a, labels)
    i = a[:, 0].astype(int)
    ny = ice["normal"][j, 1]
    samples[:, :11] = np.c_[a[:, :3], ice["uv"][j], ny, d["pose"][i, 4], d["pose"][i, 3],
                             d["pose"][i, 2]*1000., old["previous"][j]/ny, a[:, 3]]
    require(np.allclose(samples[:, REST], (old["previous"][j]-old["response"][j])/ny,
                        rtol=0., atol=1.e-8), "wrong exposure or signed response")
    rows = by_frame(i)
    wall_ids = by_frame(wall["frame"])
    wc, groups, factor = model.cells(wall, old["wall_previous"], np.zeros((len(wall["frame"]), 3)))
    require(np.array_equal(wc[:, :8], d["cells"][d["cells"][:, 1] < 4, :8]), "control changes")
    control = by_frame(wc[:, 0])
    n = wall["normal"]*factor[:, None]
    centre = b.pose(f.core, b.time)
    shifted = rotate(b, 1.).pose(f.core, b.time)
    require(np.allclose(centre["centre"], shifted["centre"], atol=1.e-10, rtol=0.), "roll moved centre")
    # Finite difference the native rolling-shutter projection on every actual control member.
    def roll_response(data, normal, ids):
        frame, xyz = data["frame"][ids], data["xyz"][ids]
        u, v = (rotate(b, change).project(f.core, frame, xyz) for change in (.01, -.01))
        require(not (u["status"] | v["status"]).any(), "invalid roll derivative")
        return np.sum((u["uv"]-v["uv"])*normal, axis=1)/.02
    all_ids = np.concatenate(groups)
    g = roll_response(wall, n[all_ids], all_ids)
    size = wc[:, 3].astype(int)
    wall_roll = np.add.reduceat(g, np.r_[0, np.cumsum(size)[:-1]])/size
    ice_roll = roll_response(ice, ice["normal"][j]/ny[:, None], j)
    stats = []
    for frame, ids, z, eff, q, _ in model.valid_frames(d):
        if frame not in rows:
            continue
        k, rail, cells = rows[frame], wall_ids[frame], control[frame]
        fx = d["pose"][frame, 4]
        scale = np.array([fx, fx, 960.])
        view = replace(b, ctrl=b.ctrl+q[:, 0]/scale)
        raw = view.project(f.core, wall["frame"][rail], wall["xyz"][rail])
        require(not raw["status"].any(), "rail baseline projection")
        errors = ((wall["uv"][rail]-raw["uv"])*n[rail]).sum(1)
        slopes = []
        for kind, col in enumerate((TOP, FOOT)):
            use = (wall["kind"][rail] == kind) & old["wall_used"][rail]
            x = wall["uv"][rail[use], 0]
            slopes.append(slope(x, errors[use]))
            samples[k, col] = bracket(samples[k, X], x, errors[use])
        z = z[z[:, 1] < 4]
        design = np.c_[z[:, 8:11], wall_roll[cells]]
        move, _, rank, s = np.linalg.lstsq(design, z[:, 7], rcond=None)
        ratio = s[-1]/s[0]
        prior = d["fit"][frame, 4]
        error = z[:, 7]-design@move
        rms = np.sqrt(np.mean(error**2))
        ok = rank == 4 and ratio >= 1./30. and max(abs(move[:3])) <= 20. and abs(move[3]) <= 6.
        diff = np.nan
        if ok:
            inv = np.linalg.pinv(design)
            response = np.c_[a[k, 5:8], ice_roll[k]]
            lever = abs(response@inv).sum(1)
            candidate = replace(rotate(b, move[3]), ctrl=b.ctrl+move[:3]/scale)
            ix = j[k]
            actual = candidate.project(f.core, ice["frame"][ix], ice["xyz"][ix])
            require(not actual["status"].any(), "roll projection failed")
            rem = ((ice["uv"][ix]-actual["uv"])*ice["normal"][ix]).sum(1)/ny[k]
            diff = max(abs(rem-(samples[k, PREV]-response@move)))
            ok = diff <= .15
            if ok:
                samples[k, RHO], samples[k, LEVER] = move[3], lever
                samples[k[lever <= 4.], ROLL] = rem[lever <= 4.]
        stats.append([frame, len(cells), *slopes, move[3], ratio, prior, rms, int(ok), diff])
    return dict(pts=d["pts"], samples=samples, rows=j, wall=np.array(stats).reshape(-1, len(WALL)))

def triples(v, width=480):
    """Three consecutive exposures at a single slot on one limb. Break even a one-frame hole."""
    j = np.arange(1, len(v)-1)
    for shift in (-1, 1):
        j = j[(v[j+shift, S]-v[j, S] == shift) & (v[j, NY]*v[j+shift, NY] > 0)]
    k = j[:, None]+np.arange(-1, 2)
    x = v[k, X]
    return k[x.max(1) < width], k[x.min(1) >= 1920-width]


def candidates(v, left, right):
    """All six samples obey each geometric bound. No residual enters the matching score."""
    a, b = v[left], v[right]
    ok = a[:, 1, NY, None]*b[None, :, 1, NY] > 0
    score = np.zeros_like(ok, float)
    for key, limit in ((Y, 80.), (PITCH, .5), (FX, np.log1p(.05))):
        u, t = a[:, :, key], b[:, :, key]
        if key == FX:
            u, t = np.log(u), np.log(t)
        span = np.maximum(u.max(1)[:, None], t.max(1))-np.minimum(u.min(1)[:, None], t.min(1))
        if key == FX:
            return ok, score, np.expm1(span)
        ok &= span <= limit
        score += span/limit


def pairs(samples, limits=(.02, .05, .10)):
    """One pair per shot, material, slot and threshold. Return failures as well as successes."""
    a = samples
    for ids in by_frame(a[:, M]*256+a[:, K]).values():
        ids = ids[np.argsort(a[ids, S])]
        v = a[ids]
        left, right = triples(v)
        if not len(left) or not len(right):
            for limit in limits:
                yield ids[0], limit, "missing_side", None
            continue
        ok, score, df = candidates(v, left, right)
        for limit in limits:
            passed = ok & (df <= limit)
            if passed.any():
                cost = np.where(passed, score+df/.05, np.inf)
                l, r = np.unravel_index(cost.argmin(), cost.shape)
                yield ids[0], limit, "paired", ids[np.vstack([left[l], right[r]])]
            else:
                yield ids[0], limit, "focal" if ok.any() else "pitch_or_row", None
