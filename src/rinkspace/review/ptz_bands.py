"""Read dark annulus bands at fixed image coordinates over three exact source exposures."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, frames, read, require
from .ptz_pixels import people
from .ptz_profiles import footprint, valid
from .ptz_quality import CONFLICT, SUSPECT
from ..session.ptz_experiment import save_arrays

SPAN = 110
STEPS = np.arange(-SPAN, SPAN+1, dtype=np.float32)
TRACKS = np.array([-15, -6, 0, 6, 15], np.float32)


def physical_gap(a, ring, unit):
    """Signed minimum distance of a finite segment to the outside of the disk."""
    start, end = np.asarray(a, float).reshape(2, 3)[:, :2]
    delta = np.asarray(ring[:2])-start
    v = end-start
    d = np.linalg.norm(delta-v*np.clip(delta@v/(v@v), 0., 1.))
    return (d-ring[3])*unit


def candidates(task):
    w, src, qual, _, _, _, proposals = task
    paths = read(src/"paths.json")
    f = field(w)
    with np.load(qual/"scores.npz") as z, np.load(qual/"profiles.npz") as p:
        primary = (z["origin"] >= 0) & ~z["secondary"]
        rows, pts = z["row"], z["pts"]
        indices = np.flatnonzero(primary)
        order = indices[np.argsort(rows[indices])]
        q = np.array([int(v["row"]) for v in proposals], int)
        ii = order[np.searchsorted(rows[order], q)]
        state = z["state"]
        require(len(np.unique(q)) == len(q) and np.array_equal(rows[ii], q) and
                (state[ii] == SUSPECT).all(), "reread pointers")
        ids = np.r_[ii, np.flatnonzero(primary & (state == CONFLICT))]
        frame, pid, origin, measure, other = (z[k][ids] for k in
            ("frame", "path", "origin", "measurements", "competing"))
        require(not z["fixed"][ids].any() and not z["flags"][ids].any(), "protected row")
        uv, normal = p["uv"][ids], p["normal"][ids]
        timer = p["timer_on"]
        require(np.allclose(uv[:len(q)], np.array([[float(v["x"]), float(v["y"])] for v in proposals])
                            .reshape(-1, 2), rtol=0, atol=.001), "source UV mismatch")
        for j, v in enumerate(proposals):
            require(int(v["pts"]) == pts[frame[j]] and int(v["pid"]) == pid[j] and
                    v["label"] == paths[pid[j]][1] and abs(float(v["shift"])-measure[j, 0]) < .001 and
                    int(v["prev_pts"]) == pts[frame[j]-1] and int(v["next_pts"]) == pts[frame[j]+1],
                    "unbound proposal")
    with np.load(src/"rows.npz") as z:
        require(np.array_equal(rows[ids], z["row"][origin]) and np.array_equal(pid, z["path"][origin]),
                "material mismatch")
        require((~np.isfinite(z["radius"][origin])).all() or not len(ids) or
                (z["radius"][origin] >= 0).all(), "station interval")
        limited = np.isfinite(z["radius"][origin])
        gates = z["gate_row"][origin]
    conflict = other >= 0
    target = np.where(conflict, other, pid)
    sides = np.array([int(paths[k][1].endswith(":outer")) for k in target], np.int8)
    gap = np.full(len(ids), np.nan)
    unit = w["metres"]*100.
    # Orient the scans inside -> outside. Model geometry never supplies a new UV.
    with np.load(src/"ice.npz") as g:
        key = g["index"]
        j = np.searchsorted(key, origin)
        require(np.array_equal(key[j], origin), "ground identity")
        xy, jac = g["xy"][j], g["cm_per_px"][j]/unit
    dn = np.einsum("nij,nj->ni", jac, normal)
    labels = {name:i for i, (_, name, layer) in enumerate(paths) if layer == "ice"}
    rin, rout, radial = np.full((3, len(ids)), np.nan)
    for k in np.unique(target):
        take = np.flatnonzero(target == k)
        name = paths[k][1].rsplit(":", 1)[0]
        inner, outer = [f.paths[paths[labels[name+suffix]][0]] for suffix in (":middle", ":outer")]
        require(inner["kind"] == outer["kind"] == 1, "non-ring path")
        b = outer["parameters"]
        r = xy[take]-b[:2]
        radial[take] = np.linalg.norm(r, axis=1)
        rin[take], rout[take] = inner["parameters"][3], b[3]
        flip = take[conflict[take] & (np.sum(r*dn[take], axis=1) < 0)]
        normal[flip] *= -1.
        dn[flip] *= -1.
        for lane in np.unique(pid[take][conflict[take]]):
            a = f.paths[paths[lane][0]]
            if a["kind"] == 0:
                gap[take[pid[take] == lane]] = physical_gap(a["parameters"], b, unit)
    radial_slope = np.sum(dn*np.array([xy[k]-f.paths[paths[pid_][0]]["parameters"][:2]
                                      for k, pid_ in enumerate(target)]).reshape(-1, 2), axis=1)
    radial_slope /= np.maximum(radial, 1e-10)
    anchor = np.where(conflict, 0., measure[:, 0])
    return dict(pts=pts, row=rows[ids], frame=frame, origin=origin, path=pid, target=target, uv=uv,
                normal=normal, conflict=conflict, gap_cm=gap, outer=sides, anchor=anchor, limited=limited,
                radius_fraction=(radial-rin)/(rout-rin), per_pixel=radial_slope/(rout-rin),
                old_width=measure[:, 2], gate=gates), timer


def sample_key(task):
    w, src, qual, dest, *_ = task
    return dict(source=w["source_sha256"], profiles=digest(qual/"profiles.json"),
                scores=digest(qual/"scores.json"), code=digest(Path(__file__)),
                inputs=digest(dest.parents[1]/"revision.json"))


def capture(task):
    w, src, qual, dest, _, spec, _ = task
    key = sample_key(task)
    if valid(dest, "strips", key):
        return
    cv2.setNumThreads(1)
    a, timer = candidates(task)
    pts, f = a["pts"], a["frame"]
    raw = np.zeros((len(f), 3, len(TRACKS), len(STEPS)), np.uint8)
    hidden = np.ones((len(f), 3, len(STEPS)), bool)
    requests = defaultdict(list)
    for i, k in enumerate(f):
        for dt in (-1, 0, 1):
            if 0 <= k+dt < len(pts):
                requests[k+dt].append((i, dt+1))
    boxes, _ = people(w, pts)
    if requests:
        for k, planes, gate in frames(w, pts):
            if k not in requests:
                continue
            ids, side = np.asarray(requests[k]).T
            n = a["normal"][ids]
            tangent = n[:, ::-1]*np.array([-1, 1], np.float32)
            line = a["uv"][ids, None]+n[:, None]*(a["anchor"][ids, None]+STEPS)[:, :, None]
            coords = line[:, None]+tangent[:, None, None]*TRACKS[None, :, None, None]
            raw[ids, side] = cv2.remap(planes[0], coords.reshape(-1, len(STEPS), 2),
                None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(coords.shape[:3])
            footprint_boxes = boxes[k]+w["hud"]+([spec["timer_xyxy"]] if timer[k] else [])
            if gate:
                footprint_boxes += [gate["xy_bounds"]]
            span = np.broadcast_to(6*abs(tangent[:, None])+1, line.shape)
            outside = ((line-span < 0) | (line+span >= [1920,1080])).any(2)
            blocked = footprint(line.reshape(-1, 2), span.reshape(-1, 2), footprint_boxes)
            hidden[ids, side] = outside | blocked.reshape(outside.shape)
    save_arrays(dest/"strips.npz", **a, tracks=TRACKS, positions=STEPS, raw=raw, hidden=hidden)
    save_json(dest/"strips.json", dict(key=key, sha256=digest(dest/"strips.npz"), count=len(f)))
