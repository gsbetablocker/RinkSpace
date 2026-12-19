"""Capture original-pixel strips independently of the model's distance to the UV.

Origins are rows.npz indices. A probe uses -(coverage_index+1); a fixed crossing
has a separate, second strip at the same UV, identified by the other path.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .ptz_audit import check, save_json
from .ptz_geometry import field
from .ptz_inputs import cameras, digest, frames, read, require
from .ptz_pixels import people
from ..session.ptz_experiment import save_arrays

RADIUS = 24
NEAR = 24.
BORDER, PERSON, HUD, GATE, FOOTPRINT, INVALID = 1, 2, 4, 8, 16, 32
STEPS = np.arange(-RADIUS, RADIUS+1, dtype=np.float32)[None, :, None]


def clock_visible(luma, rect):
    """The timer has a bright backing and dark digits, and can fade into bright ice."""
    if not rect:
        return False
    x, y, r, b = rect
    patch = luma[y:b, x:r]
    high = np.median(patch)
    ink = (patch < high-32).mean()
    return bool(high >= 158 and .025 < ink < .33 and
                (patch[:4] < high-30).mean() < .12 and (patch[:, :6] < high-30).mean() < .12)


def footprint(uv, extent, boxes):
    hit = np.zeros(len(uv), bool)
    lo, hi = uv-extent, uv+extent
    for x, y, r, b in boxes:
        hit |= (hi[:, 0] >= x) & (lo[:, 0] < r) & (hi[:, 1] >= y) & (lo[:, 1] < b)
    return hit


def strips(planes, uv, normal):
    """Central luma, two tangent neighbours, centred native 4:2:0 U and V."""
    grid = uv[:, None]+normal[:, None]*STEPS
    tangent = normal[:, None, ::-1]*np.array([-6., 6.], np.float32)
    chroma = (grid-.5)*.5
    def sample(k, loc):
        return cv2.remap(planes[k], loc, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([sample(0, grid), sample(0, grid-tangent), sample(0, grid+tangent),
                     sample(1, chroma), sample(2, chroma)], axis=1)


def crossings(w, src, a):
    with np.load(src/"ice.npz") as g:
        ok = g["crossing"] >= 0
        index, paths = g["index"][ok], g["crossing"][ok]
    normal = np.empty((len(paths), 2))
    if len(index):
        f = field(w)
        tangent = np.array([np.diff(np.reshape(f.paths[f.keys[k]]["parameters"], (2, 3)), axis=0)[0]
                            for k in paths])
        out = cameras(w)[0].project(f.core, a["frame"][index], a["xyz"][index], jac=True)
        uv = np.einsum("nij,nj->ni", out["jacobian_xyz"], tangent)
        normal[:] = np.c_[-uv[:, 1], uv[:, 0]] / np.maximum(np.linalg.norm(uv, axis=1)[:, None], 1e-12)
        normal[out["status"] != 0] = np.nan
    return index, paths, normal


def sample_key(src, spec):
    return dict(code=digest(Path(__file__)), pixels=digest(src/"pixels.json"),
                geometry=digest(src/"geometry.json"), timer=spec.get("timer_xyxy"))


def valid(dest, name, key):
    record, target = dest/(name+".json"), dest/(name+".npz")
    if record.is_file() and target.is_file():
        r = read(record)
        return r["key"] == key and r["sha256"] == digest(target)
    return False


def sample(item):
    w, src, dest, spec = item
    cv2.setNumThreads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for stage in ("geometry", "pixels"):
        check(w, src, stage)
    key = sample_key(src, spec)
    if valid(dest, "profiles", key):
        return "cached"
    with np.load(src/"rows.npz") as z:
        a = {k: z[k] for k in ("uv", "normal", "frame", "xyz", "pts", "gate_row", "path")}
        rows = np.flatnonzero(z["current"] & z["keep"])
    with np.load(src/"pixels.npz") as z:
        pts, cov, tips = z["pts"], z["coverage"], z["tips"]
        probe = cov[:, 1].astype(int)
        # A sparse glyph probe alone cannot identify a particular letter.
        unseen = np.flatnonzero((cov[:, 5] > NEAR) & (z["part"][probe] != 3))
        pids = z["probe_path"][probe[unseen]]
    require(np.array_equal(a["pts"][rows], pts[a["frame"][rows]]), "packet clock mismatch")
    require(len(pts) == w["scope"]["native_frame_count"], "incomplete shot")
    cross, other, normals = crossings(w, src, a)
    origin = np.r_[rows, cross, -1-unseen].astype(np.int32)
    secondary = np.zeros(len(origin), bool)
    secondary[len(rows):len(rows)+len(cross)] = True
    path = np.r_[a["path"][rows], other, pids].astype(np.int32)
    frame = np.r_[a["frame"][rows], a["frame"][cross], cov[unseen, 0]].astype(np.int32)
    uv = np.vstack((a["uv"][rows], a["uv"][cross], cov[unseen, 2:4])).astype(np.float32)
    normal = np.vstack((a["normal"][rows], normals, cov[unseen, 10:12])).astype(np.float32)
    order = np.argsort(frame, kind="stable")
    origin, secondary, path, frame, uv, normal = [v[order] for v in (origin, secondary, path, frame, uv, normal)]
    ix = np.searchsorted(frame, np.arange(len(pts)+1))
    require(ix[0] == 0 and ix[-1] == len(frame), "invalid exposure index")
    people_boxes, mask_pts = people(w, pts)
    timer = spec.get("timer_xyxy")
    timer_on = np.zeros(len(pts), bool)
    flags = np.zeros(len(frame), np.uint8)
    bad = ~np.isfinite(normal).all(axis=1) | (np.abs(np.linalg.norm(normal, axis=1)-1) > .01)
    flags[bad] = INVALID
    normal[bad] = 0.
    obs = origin >= 0
    flags[obs] |= GATE*a["gate_row"][origin[obs]].astype(np.uint8)
    # Recompute the masks separately below. Coverage only has a combined bit.
    del cov, a, probe, order
    raw = np.empty((len(frame), 5, 2*RADIUS+1), np.uint8)
    tip_flags = np.zeros(len(tips), np.uint8)
    tip_ix = np.searchsorted(tips[:, 0], np.arange(len(pts)+1))
    require((np.diff(tips[:, 0]) >= 0).all(), "unordered tip times")
    for i, planes, gate in frames(w, pts):
        timer_on[i] = clock_visible(planes[0], timer)
        hud = w["hud"] + ([timer] if timer_on[i] else [])
        bx = people_boxes[i]
        sl = slice(ix[i], ix[i+1])
        xy, n = uv[sl], normal[sl]
        if len(xy):
            span = abs(n)*RADIUS + abs(n[:, ::-1])*6 + 1
            flag = flags[sl]
            flag[((xy-span < 0) | (xy+span >= [1920, 1080])).any(axis=1)] |= BORDER
            flag[footprint(xy, 0, bx)] |= PERSON
            flag[footprint(xy, 0, hud)] |= HUD
            if gate:
                flag[footprint(xy, 0, [gate["xy_bounds"]])] |= GATE
            flag[footprint(xy, span, hud+bx)] |= FOOTPRINT
            raw[sl] = strips(planes, xy, n)
        ts = slice(tip_ix[i], tip_ix[i+1])
        hit = tips[ts]
        if len(hit):
            centre = np.rint(hit[:, 4:6])
            span = np.where(hit[:, 2:3] == 0, [65, 21], [21, 65])
            flag = tip_flags[ts]
            flag[footprint(centre, 0, bx)] |= PERSON
            flag[footprint(centre, 0, hud)] |= HUD
            flag[footprint(centre, span, hud)] |= FOOTPRINT
            flag[footprint(centre, span, bx)] |= 64
            flag[footprint(centre, span+np.where(hit[:, 2:3] == 0, [23, 0], [0, 23]), hud)] |= 128
    save_arrays(dest/"profiles.npz", pts=pts, frame=frame, path=path, origin=origin,
                secondary=secondary, uv=uv, normal=normal, flags=flags, mask_pts=mask_pts,
                timer_on=timer_on, tip_flags=tip_flags, raw=raw)
    save_json(dest/"profiles.json", dict(key=key, sha256=digest(dest/"profiles.npz"),
              source=w["source_sha256"], packet=w["packet_sha256"], tb=w["tb"],
              frames=len(pts), rows=len(rows), probes=len(unseen), crossings=len(cross)))
    return len(pts), len(rows), len(unseen)
