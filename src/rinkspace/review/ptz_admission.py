"""Verify material identity after the first physical camera pass.

Decisions are made from direct profile evidence, occlusion and competing
surfaces. A residual threshold against the assigned curve is never an exclusion.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..session.ptz_experiment import save_arrays
from .ptz_inputs import digest, require
from .ptz_geometry import on_ice
from .ptz_quality import band_overlap, LINE, PRINT
from .ptz_sweep_panels import HEIGHTS, peak


def load_camera(w, k, c, folder):
    file = w["out"]/folder/(k+".npz")
    with np.load(file) as z:
        require(np.array_equal(c.pts, z["pts"]) and np.array_equal(c.time, z["time"]) and
                digest(w["out"]/(k+"_seed.npz")) == str(z["seed_sha256"]), "incompatible camera")
        return replace(c, ctrl=z["ctrl"], rig=z["rig"], first=float(z["first"]), dt=float(z["dt"]))


def neighbours(f, xy, jac, normal, width, pid, family):
    """Test actual inverse rays against finite rival stripes and annular bands."""
    flags = np.zeros(len(xy), np.uint8)
    match = np.full(len(xy), -1, np.int32)
    labels = {p["label"]:p for p in f.paths.values() if p["layer"] == "ice"}
    line = family == LINE
    for j, p in enumerate(f.paths.values()):
        if p["layer"] != "ice":
            continue
        if p["kind"] == 1 and p["label"].endswith(":outer"):
            other = labels.get(p["label"].removesuffix(":outer")+":middle")
            if other is None:
                continue
            center = np.array(p["parameters"][:2])
            ok, _ = band_overlap(xy, jac, normal, width, center, other["parameters"][3], p["parameters"][3])
            hit = line & ok
            flags[hit], match[hit] = 2, j
        if p["kind"] != 0:
            continue
        a, b = np.reshape(p["parameters"], (2, 3))[:, :2]
        v = b-a
        length = np.linalg.norm(v)
        v = v/length
        n = v[::-1]*[-1, 1]
        scale = np.einsum("i,nij->nj", n, jac)
        mag = np.linalg.norm(scale, axis=1)
        direction = np.sum(scale*normal, axis=1)
        along = (xy-a)@v
        distance = abs((xy-a)@n)
        # The other finite line traverses the same measured stripe with
        # indistinguishable orientation. Keep unresolved cases out of both.
        hit = (line & (pid != j) & (along >= 0) & (along <= length) & (abs(direction) > .96*mag)
               & (distance < mag*np.minimum(3., width*.42)) & (flags == 0))
        flags[hit], match[hit] = 3, j
    return flags, match


def ice_identity(f, cam, data, stats):
    """An ice stripe must have observable ice above its upper shoulder."""
    n = len(data["frame"])
    reason = np.zeros(n, np.uint8)
    rival = np.full(n, -1, np.int32)
    ice = np.flatnonzero(np.isin(data["family"], [0, 1, 2, 6]))
    board = np.array(f.board)
    for l in range(0, len(ice), 50000):
        ii = ice[l:l+50000]
        uv = data["uv"][ii]
        xy, jac = on_ice(f.core, cam, data["frame"][ii], uv)
        width = stats[ii, 2]
        normal = data["normal"][ii]
        family = data["family"][ii]
        flags, other = neighbours(f, xy, jac, normal, width, data["path"][ii], family)
        # Coplanar points in the coloured kick plate can mimic red paint.
        # Test the upper shoulder against the actual rounded ice perimeter.
        support = 3.+np.where(family == LINE, .5*width*abs(normal[:, 1]), 2.)
        top = abs(xy-jac[:, :, 1]*support[:, None])
        radii = board[2:4]
        corner = np.maximum(0., (top-board[:2]+radii)/radii)
        inside = (np.sum(corner**board[4], axis=1) < 1.) & np.isfinite(xy).all(1)
        flags[~inside] = 1
        reason[ii], rival[ii] = flags, other
    return reason, rival


def broad_steps(edges, row, index, uv, raw, missing):
    """Recover broad signed transitions missed by the narrow gradient peak test.

    A fitted tilt only checks coherence. Keep the measured half contrast
    at each height, including its actual row and any rolling shutter tilt.
    """
    from .ptz_resolution import half_contrast

    frame, path = edges[:, :2].astype(int).T
    signal = raw[:, 0].astype(float) * (2*edges[row, 3:4]-1)
    shift, width, good = half_contrast(signal)
    good &= (abs(shift) < 28.) & (width >= 5.) & ~missing[frame[row]]
    accept = np.zeros(len(edges), bool)
    centre = np.zeros(len(edges))
    order = np.flatnonzero(good)
    order = order[np.argsort(row[order], kind="stable")]
    count = np.bincount(row[order], minlength=len(edges))
    end = count.cumsum()
    for j in np.flatnonzero(count >= 8):
        ids = order[end[j]-count[j]:end[j]]
        x = uv[ids, 1].astype(float)
        x -= x.mean()
        y = shift[ids]
        live = np.ones(len(ids), bool)
        for _ in range(3):
            if live.sum() < 8 or np.ptp(x[live]) < 35.:
                break
            h = x[live]-x[live].mean()
            slope = h @ y[live] / (h @ h)
            centre[j] = np.median(y[live]-slope*x[live])
            error = abs(y-slope*x-centre[j])
            live = error <= 2.5
        else:
            if (live.sum() >= max(8, .72*len(live)) and abs(slope) <= .09
                    and np.ptp(x[live]) >= 35. and np.ptp(index[ids[live]]) >= 9
                    and np.median(error[live]) <= 1.25):
                accept[j] = True
                good[ids[~live]] = False
    # Neighbours can confirm a measurement, never supply an absent one.
    ix = np.flatnonzero(accept)
    ix = ix[np.lexsort((frame[ix], path[ix]))]
    cuts = np.flatnonzero((np.diff(frame[ix]) != 1) | (np.diff(path[ix]) != 0)
                          | (abs(np.diff(centre[ix])) > 4.)) + 1
    for run in np.split(ix, cuts):
        if len(run) < 3:
            accept[run] = False
    ids = np.flatnonzero(good & accept[row] & (edges[row, -1] == 0))
    return ids, shift[ids]


def panel_points(w, f, k, c, *, broad=False):
    """Collect actual vertical-edge peaks, retaining the height-consensus witness."""
    file = w["out"]/(k+"_panels.npz")
    with np.load(file) as z, np.load(w["out"]/(k+"_source.npz")) as raw:
        require(str(z["source_sha256"]) == w["source_sha256"] and np.array_equal(z["pts"], c.pts)
                and str(z["seed_sha256"]) == digest(w["out"]/(k+"_seed.npz")), "panel clock")
        rows = z["row"]
        edges = z["edges"][rows]
        t, path = edges[:, :2].astype(int).T
        if broad:
            require(np.array_equal(z["mask_pts"], c.pts), "panel mask clock")
            ids, pos = broad_steps(z["edges"], rows, z["index"], z["uv"], z["raw"], raw["mask_missing"])
        else:
            valid = (edges[:, -1] == 1) & ~raw["mask_missing"][t]
            ids = np.flatnonzero(valid)
            y = z["raw"][ids, 0].astype(float)*(edges[ids, 3:4]*2-1)
            pos, rival = peak(y, 36)
            valid = (abs(pos-edges[ids, 6]) <= 2.5) & (rival < .8)
            ids, pos = ids[valid], pos[valid]
        frame, pid = t[ids], path[ids]
        station = HEIGHTS[z["index"][ids]]
        for p in np.unique(pid):
            a, b = f.exact(f.keys[p], np.array([0., 1.]))
            if a[2] > b[2]:
                station[pid == p] = 1.-station[pid == p]
        uv = z["uv"][ids]+np.c_[pos, np.zeros(len(ids))]
    return dict(uv=uv, station=station, path=pid, frame=frame, normal=np.tile([1., 0.], (len(ids), 1)),
                family=np.full(len(ids), PRINT), profile_index=-1_000_000-ids,
                radius=np.full(len(ids), .15), panel=np.ones(len(ids), bool))


def add_broad_panels(w, k, f, c, data):
    """Reuse archived source scans and share the existing print mass budget."""
    more = panel_points(w, f, k, c, broad=True)
    frame, pid = more["frame"], more["path"]
    n, m = len(data["frame"]), len(frame)
    if not m:
        return
    index = frame*len(f.keys)+pid
    require(not np.intersect1d(data["profile_index"], more["profile_index"]).size, "duplicate panel")
    zero = np.zeros(m, bool)
    more.update(keep=~zero, fixed=zero, ring_ambiguous=zero, pts=c.pts[frame],
                crossing=np.full(m, -1), parent=np.full(m, -1), row=np.arange(n, n+m),
                group=np.unique([p["label"] for p in f.paths.values()], return_inverse=True)[1][pid],
                weight=np.sqrt(10./np.bincount(index)[index]))
    del more["panel"]
    for key, values in more.items():
        data[key] = np.concatenate([data[key], values])
    data["broad_panel"] = np.arange(n+m) >= n
    data["panels_sha256"] = digest(w["out"]/(k+"_panels.npz"))
    # Repeated heights do not constitute independent installations.
    ii = np.flatnonzero(data["family"] == PRINT)
    fr, group = data["frame"][ii], data["group"][ii]
    mass = data["weight"][ii]**2
    for bucket, cap in ((fr*(group.max()+1)+group, 20.), (fr, 30.)):
        mass *= np.minimum(1., cap/np.maximum(1., np.bincount(bucket, mass)[bucket]))
    data["weight"][ii] = np.sqrt(mass)


def verify(w, k, f, seed, data, stats):
    c = load_camera(w, k, seed, "bundle")
    reasons, rival = ice_identity(f, c, data, stats)
    extra = panel_points(w, f, k, seed)
    live = reasons == 0
    save_arrays(w["out"]/(k+"_identity.npz"), profile_index=data["profile_index"], reason=reasons,
                rival=rival, additional=extra["profile_index"], camera_sha256=digest(w["out"]/"bundle"/(k+".npz")),
                panel_sha256=digest(w["out"]/(k+"_panels.npz")), profiles_sha256=digest(w["out"]/(k+"_source.npz")))
    return {key:np.concatenate([x[live], extra[key]]) for key, x in data.items()}
