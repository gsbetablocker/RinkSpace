"""Track strongly contrasted vertical panel edges and oblique blue board rims in native YUV."""
from __future__ import annotations

import re

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .ptz_inputs import frames, require
from .ptz_pixels import people
from .ptz_profiles import footprint

DISTANCE = np.arange(-38, 39, dtype=np.float32)
TANGENT = np.array([-5, 0, 5], np.float32)
REASONS = ("added", "masked", "weak_profile", "wrong_colour", "short_span", "inconsistent",
           "no_seed", "no_neighbour", "duplicate")


def transitions(y):
    """Local half height in three parallel strips. No target camera or residual supplied."""
    a = gaussian_filter1d(y.astype(np.float32), 1.35, axis=-1)
    left, right = np.median(a[:, :, :9], 2), np.median(a[:, :, -9:], 2)
    contrast = right-left
    sign = np.sign(np.median(contrast, axis=1))
    z = (a-.5*(left+right)[:, :, None])*sign[:, None, None]
    cross = (z[:, :, :-1] <= 0) & (z[:, :, 1:] > 0)
    i = cross.argmax(axis=2)
    rows, tracks = np.indices(i.shape)
    u, v = z[rows, tracks, i], z[rows, tracks, i+1]
    x = DISTANCE[i]-u/np.maximum(v-u, .01)
    peak = np.median(x, axis=1)
    # Reject two stripes, sloping plateaus and unrelated letters in the same scan.
    swing = np.max(np.maximum.accumulate(z, axis=2)-z, axis=(1, 2))
    width = (abs(z) < .4*abs(contrast[:, :, None])).sum(axis=2)
    good = ((contrast*sign[:, None] >= 30).all(1) & (cross.sum(2) == 1).all(1)
            & (np.ptp(x, axis=1) < 3.0) & (abs(peak) <= 22.) & (width.max(1) <= 32)
            & (swing <= np.maximum(9., .17*abs(contrast).min(1)))
            & (np.ptp(a[:, :, :9], axis=2).max(1) < 13.) & (np.ptp(a[:, :, -9:], axis=2).max(1) < 13.))
    return peak, np.median(contrast, 1), np.median(width, 1), good


def candidates(shot, e):
    """Use only registered, image-supported path identities to initiate searches."""
    c, f = shot.c, shot.f
    seeds = (e["kind"] == 1) & (abs(e["normal"][:, 0]) >= .80) & ~shot.a["gate_row"]
    require(np.array_equal(e["row"], shot.idx) and np.array_equal(e["pts"], c.pts), "vertical clock")
    path, station = [], []
    for pid in np.unique(e["path"][seeds]):
        key = f.keys[pid]
        if shot.kind[pid] == 8 and re.search(r"[._]vertical(?:/|$)", key):
            positions = np.linspace(.105, .895, 9)
        elif shot.kind[pid] == 7 and shot.names[pid].endswith(".top"):
            use = seeds & (e["path"] == pid)
            centers = np.rint(shot.a["s"][use]*1000).astype(int)
            positions = np.unique(centers[:, None]+np.arange(-2, 3))*.001
            positions = positions[(positions >= 0) & (positions < f.period)]
        else:
            continue
        path.extend([pid]*len(positions))
        station.extend(positions)
    path, station = np.asarray(path, int), np.asarray(station)
    world, direction = np.empty((len(path), 3)), np.empty((len(path), 3))
    for pid in np.unique(path):
        ids = path == pid
        world[ids], direction[ids] = f.at(f.keys[pid], station[ids])
    samples = []
    for start in range(0, len(c.pts), 128):
        times = np.arange(start, min(len(c.pts), start+128))
        if not len(path):
            break
        frame, track = np.repeat(times, len(path)), np.tile(np.arange(len(path)), len(times))
        projection = c.project(shot.native, frame, world[track], jac=True)
        uv = projection["uv"]
        with np.errstate(invalid="ignore", divide="ignore"):
            tangent = np.einsum("ijk,ik->ij", projection["jacobian_xyz"], direction[track])
            normal = tangent[:, ::-1]*[1., -1.]
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            normal *= np.sign(normal[:, :1])
            span = 38*abs(normal)+5*abs(normal[:, ::-1])+2
            ok = ((projection["status"] == 0) & (normal[:, 0] >= .80) &
                  (uv-span >= 0).all(1) & (uv+span < [1920, 1080]).all(1))
        samples.append(np.c_[frame[ok], track[ok], uv[ok], normal[ok]])
    values = np.vstack(samples) if samples else np.empty((0, 6))
    frame, track = values[:, :2].astype(np.int32).T
    return dict(pts=c.pts, frame=frame, track=track, station=station[track], path=path[track],
                xyz=world[track], base=values[:, 2:4], normal=values[:, 4:]), seeds


def sample(shot, e, timer, timer_xyxy):
    cv2.setNumThreads(1)
    a, seeds = candidates(shot, e)
    pts, frame = a["pts"], a["frame"]
    raw = np.zeros((len(frame), len(TANGENT), len(DISTANCE)), np.uint8)
    blue = np.zeros((len(frame), 2), float)
    hidden = np.ones(len(frame), bool)
    if len(frame):
        people_boxes, _ = people(shot.w, pts)
        edges = np.searchsorted(frame, np.arange(len(pts)+1))
        for k, planes, gate in frames(shot.w, pts):
            ii = np.arange(edges[k], edges[k+1])
            if not len(ii):
                continue
            boxes = people_boxes[k]+shot.w["hud"]+([timer_xyxy] if timer[k] else [])
            if gate:
                boxes.append(gate["xy_bounds"])
            n = a["normal"][ii].astype(np.float32)
            t = n[:, ::-1]*[-1., 1.]
            uv = a["base"][ii]
            hidden[ii] = footprint(uv, 38*abs(n)+5*abs(t)+2, boxes)
            grid = (uv[:, None, None]+TANGENT[None, :, None, None]*t[:, None, None]+
                    DISTANCE[None, None, :, None]*n[:, None, None]).astype(np.float32)
            coords = grid.reshape(-1, len(DISTANCE), 2)
            raw[ii] = cv2.remap(planes[0], coords, None, cv2.INTER_LINEAR).reshape(grid.shape[:-1])
            cb = cv2.remap(planes[1], (coords-.5)*.5, None, cv2.INTER_LINEAR).reshape(grid.shape[:-1])
            blue[ii] = np.stack([np.median(cb[:, :, ss], axis=(1, 2)) for ss in
                                  (slice(None, 8), slice(-8, None))], axis=1)
    a.update(raw=raw, blue=blue, hidden=hidden)
    return classify(a, e, seeds, shot.kind)


def row_neighbours(a, e, use):
    """Nearest original row on this exposure and this exact material."""
    if not use.any():
        return np.full(len(a["frame"]), np.inf), np.full(len(a["frame"]), -1)
    tree = cKDTree(np.c_[e["frame"][use]*1.e4, e["path"][use]*1.e4, e["uv"][use]])
    distance, idx = tree.query(np.c_[a["frame"]*1.e4, a["path"]*1.e4, a["uv"]])
    return distance, np.flatnonzero(use)[idx]


def runs(a, ok):
    """Link same-sign edges only through adjacent, consistent, independently read exposures."""
    ids = np.flatnonzero(ok)
    if not len(ids):
        return
    order = ids[np.lexsort((a["track"][ids], a["frame"][ids], a["path"][ids]))]
    frame, pid, shifts = (a[k][order] for k in ("frame", "path", "offset"))
    split = (np.diff(frame) != 0) | (np.diff(pid) != 0)
    previous, group = None, []
    for ss in np.split(np.arange(len(order)), np.flatnonzero(split)+1):
        sel = order[ss]
        middle = np.median(shifts[ss])
        current = (pid[ss[0]], frame[ss[0]], middle, np.sign(np.median(a["contrast"][sel])))
        if previous is not None and (current[0] != previous[0] or current[1] != previous[1]+1 or
                                     abs(current[2]-previous[2]) > 4 or current[3] != previous[3]):
            yield group
            group = []
        previous = current
        group.append(sel)
    yield group


def classify(a, e, seeds, kinds):
    n = len(a["frame"])
    reason = np.zeros(n, np.int8)
    def veto(mask, key):
        reason[(reason == 0) & mask] = REASONS.index(key)
    off, contrast, width, good = transitions(a["raw"])
    a.update(uv=a["base"]+a["normal"]*off[:, None], offset=off, contrast=contrast, width=width)
    veto(a["hidden"], "masked")
    veto(~good, "weak_profile")
    b = a["blue"]
    veto((kinds[a["path"]] == 7) & ((b[:, 0]-b[:, 1])*np.sign(contrast) < 5.), "wrong_colour")
    for group in runs(a, reason == 0):
        for ii in group:
            keep = ((abs(off[ii]-np.median(off[ii])) <= 2.5) & (contrast[ii]*np.median(contrast[ii]) > 0))
            reason[ii[~keep]] = REASONS.index("inconsistent")
            ii = ii[keep]
            if len(ii) < 3 or np.ptp(a["uv"][ii, 1]) < 26:
                reason[ii] = REASONS.index("short_span")
    distance, nearest = row_neighbours(a, e, seeds)
    anchor = distance <= 38.
    if anchor.any():
        delta = a["uv"][anchor]-e["uv"][nearest[anchor]]
        anchor[anchor] = abs(np.sum(delta*a["normal"][anchor], axis=1)) < 5.
    seed_row = np.full(n, -1, np.int64)
    seed_row[anchor] = e["row"][nearest[anchor]]
    run_id = np.full(n, -1, np.int32)
    next_id = np.full(n, -1, np.int64)
    for j, group in enumerate(runs(a, reason == 0)):
        ii = np.concatenate(group)
        run_id[ii] = j
        if len(group) < 3:
            reason[ii] = REASONS.index("no_neighbour")
            continue
        if not anchor[ii].any():
            reason[ii] = REASONS.index("no_seed")
            continue
        for left, right in zip(group, group[1:]):
            _, x, y = np.intersect1d(a["track"][left], a["track"][right], return_indices=True)
            next_id[left[x]] = right[y]
    # Each pass is a direct measurement. An old reading may seed a run,
    # but it must not acquire a second copy of its own constraint.
    distance, _ = row_neighbours(a, e, np.ones(len(e["row"]), bool))
    veto(distance < 10., "duplicate")
    for group in runs(a, reason == 0):
        for ii in group:
            prev = None
            for j in ii[np.argsort(a["uv"][ii, 1])]:
                if prev is not None and np.linalg.norm(a["uv"][j]-a["uv"][prev]) < 10.:
                    reason[j] = REASONS.index("duplicate")
                else:
                    prev = j
    a.update(reason=reason, reasons=REASONS, seed_row=seed_row, run=run_id,
             next_id=next_id, accepted=reason == 0, duplicate_distance=distance)
    return a
