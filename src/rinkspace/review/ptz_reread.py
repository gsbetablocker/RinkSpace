"""Conservative one-for-one corrections of measured annulus boundaries."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .ptz_audit import save_json
from .ptz_bands import SPAN, STEPS, capture, sample_key
from .ptz_geometry import field, residuals
from .ptz_inputs import cameras, digest, read, require
from .ptz_profiles import valid
from .. import ptz_storage
from ..session.ptz_experiment import save_arrays

REASONS = ("accepted", "protected", "crossing", "not_two_flanks", "obscured", "unstable",
           "not_annulus", "short_arc", "duplicate", "disagrees", "unprojectable")


def edge(y, grad, hint, sign, radius):
    """Read a signed transition with a local half-height and three tangent tracks."""
    rows = np.arange(len(hint))
    k = (np.rint(hint).astype(int)[:, None]+SPAN+np.arange(-radius, radius+1)).clip(8, 2*SPAN-8)
    peaks = grad[rows[:, None], k]*sign
    j = k[rows, peaks.argmax(1)]
    profile = y[rows[:, None], :, j[:, None]+np.arange(-7, 8)].transpose(0, 2, 1)*sign
    left, right = profile[:, :, :3].mean(2), profile[:, :, -3:].mean(2)
    threshold = .5*(left+right)
    crossings = ((profile[:, :, :-1] < threshold[:, :, None]) &
                 (profile[:, :, 1:] >= threshold[:, :, None]))
    i = crossings.argmax(2)
    sample = np.indices(i.shape)
    v = profile[sample[0], sample[1], i]
    delta = profile[sample[0], sample[1], i+1]-v
    x = i-7+np.clip((threshold-v)/np.maximum(delta, .01), 0., 1.)
    amp = np.median(right-left, axis=1)
    center = np.median(x, axis=1)
    clear = ((crossings.sum(2) == 1).all(1) & (np.ptp(x, axis=1) <= 3.) &
             (amp >= 7.) & ((right-left).min(1) >= 4.) & (abs(center) <= 2.2) &
             (peaks.max(1) >= 4.))
    return j-SPAN+center, amp, clear


def pair_read(raw, conflict, outer, width):
    """Acquire both interfaces in original pixels. No camera/scene argument."""
    n = len(raw)
    y = raw[:, :, 1:4].astype(np.float32)
    y = cv2.GaussianBlur(y.reshape(-1, len(STEPS)), (7, 1), 1.15).reshape(y.shape)
    v = np.median(y, axis=2)
    g = np.zeros_like(v)
    g[:, :, 3:-3] = v[:, :, 6:]-v[:, :, :-6]
    # For a previously labelled rim follow the nearest opposite transition
    # across the ink. A line centre instead proposes two measured shoulders.
    sign = np.where(outer, 1, -1)
    oriented = g[np.arange(n)[:, None], 1, SPAN-sign[:, None]*np.arange(101)]*sign[:, None]
    first = np.maximum(5., .32*np.maximum(0., oriented[:, 0]))
    reverse = ((-oriented[:, 7:-1] >= first[:, None]) &
               (oriented[:, 7:-1] < oriented[:, 6:-2]) & (oriented[:, 7:-1] <= oriented[:, 8:]))
    opposite = reverse.argmax(1)+7
    hints = np.c_[np.where(outer, -opposite, 0.), np.where(outer, 0., opposite)]
    hints[conflict] = width[conflict, None]*np.array([-.5, .5])
    edges = np.empty((n, 3, 2))
    strength = np.empty_like(edges)
    ok = np.full((n, 3), True)
    ok[:, 1] &= conflict | reverse.any(1)
    for k in (1, 0, 2):
        for i, polarity in enumerate((-1, 1)):
            hint = hints[:, i] if k == 1 else edges[:, 1, i]
            pos, amp, good = edge(y[:, k], g[:, k], hint, polarity, 4 if k == 1 else 7)
            edges[:, k, i], strength[:, k, i] = pos, amp
            ok[:, k] &= good
        left, right = edges[:, k].T
        # A broad search can jump across two separate stripes. Require
        # continuous dark pigment between the two measured transitions.
        inner = (STEPS >= left[:, None]+3.) & (STEPS <= right[:, None]-3.)
        depth = (np.max(np.where(inner, v[:, k], -np.inf), axis=1) -
                 np.min(np.where(inner, v[:, k], np.inf), axis=1))
        ok[:, k] &= ((right-left >= 7.) & (right-left <= 99.) &
                     (depth <= np.maximum(6., .65*strength[:, k].min(1))))
    return edges, strength, ok


def screen(a):
    n = len(a["row"])
    edges = np.empty((n, 3, 2))
    strength = np.empty_like(edges)
    ok = np.empty((n, 3), bool)
    for i in range(0, n, 512):
        j = slice(i, i+512)
        edges[j], strength[j], ok[j] = pair_read(a["raw"][j], a["conflict"][j], a["outer"][j], a["old_width"][j])
    # Search, mask and time checks are symmetric and independent of the fit.
    reasons = np.zeros(n, np.int8)
    def veto(mask, reason):
        reasons[(reasons == 0) & mask] = REASONS.index(reason)
    line = a["conflict"]
    veto((a["limited"] & line) | a["gate"], "protected")
    veto(line & ~(a["gap_cm"] >= 10.), "crossing")
    veto(~ok[:, 1], "not_two_flanks")
    window = ((STEPS >= edges[:, :, 0:1]-7) & (STEPS <= edges[:, :, 1:2]+7))
    veto((a["hidden"] & window).any(axis=(1, 2)), "obscured")
    change = edges[:, [0, 2]]-edges[:, 1:2]
    widths = edges[:, :, 1]-edges[:, :, 0]
    motion = (np.all(ok, 1) & (abs(change).max((1, 2)) <= 7.) &
              (abs(change.mean(1)).max(1) <= 2.25) & (np.ptp(widths, axis=1) <= 5.))
    veto(~motion, "unstable")
    offset = edges[np.arange(n), 1, a["outer"]]
    veto(~line & ((abs(offset) > 1.75) | (abs(a["anchor"]+offset) < 4.)), "disagrees")
    # The geometry only vetoes a competing identity. It never pulls a
    # measured position towards a projected curve.
    frac = a["radius_fraction"][:, None]+a["per_pixel"][:, None]*edges[:, 1]
    veto(line & ~(abs(frac-[0., 1.]) <= .36).all(1), "not_annulus")
    groups = defaultdict(list)
    for i in np.flatnonzero(line & (reasons == 0)):
        groups[a["frame"][i], a["path"][i], a["target"][i]].append(i)
    for ids in groups.values():
        if len(ids) < 4 or np.ptp(a["uv"][ids], axis=0).max() < 120.:
            reasons[ids] = REASONS.index("short_arc")
    return dict(edges=edges, strength=strength, reason=reasons, shift=a["anchor"]+offset)

def select(task, a):
    w, src, _, dest, *_ = task
    f = field(w)
    info = screen(a)
    reason, shift = info["reason"], info["shift"]
    row, frame, path, target = (a[k] for k in ("row", "frame", "path", "target"))
    with np.load(w["packet"]) as packet, np.load(src/"rows.npz") as base:
        uv = packet["uv"][row]
        material = packet["material"][row]
        station = packet["station"][row]
        active = np.flatnonzero(base["current"] & base["keep"])
        require(np.array_equal(uv.astype(np.float32), a["uv"]) and len(np.unique(row)) == len(row)
                and np.array_equal(packet["pts"][row], a["pts"][frame]), "original row mismatch")
        protected = np.array([any(token in name.lower() for token in
            ("manual", "user", "confirm", "frozen", "review", "accepted")) for name in material], bool)
        reason[protected] = REASONS.index("protected")
        current_path, current_frame = base["path"][active], base["frame"][active]
        current_uv, current_rows = base["uv"][active], base["row"][active]
        same = np.flatnonzero((reason == 0) & ~a["conflict"])
        # Include the new location of the originally labelled contours
        # when testing for collisions with proposed material corrections.
        loc = np.searchsorted(current_rows, row[same])
        require(np.array_equal(current_rows[loc], row[same]), "current row order")
        current_uv[loc] = uv[same]+shift[same, None]*a["normal"][same]
    proposed = uv+shift[:, None]*a["normal"]
    bind = np.flatnonzero((reason == 0) & a["conflict"])
    for pid in np.unique(target[bind]):
        ids = bind[target[bind] == pid]
        use = current_path == pid
        points = np.c_[frame[ids]*10000., proposed[ids]]
        existing = cKDTree(np.c_[current_frame[use]*10000., current_uv[use]])
        occupied = existing.query(points, distance_upper_bound=6.)[0] < 6.
        crowded = cKDTree(points).query(points, k=2)[0][:, 1] < 6.
        reason[ids[occupied | crowded]] = REASONS.index("duplicate")
    # A new path has a different parameter domain. Recompute its closest
    # station, never copy a station from a straight line to a circle.
    ids = np.flatnonzero((reason == 0) & a["conflict"])
    updated = station.copy()
    if len(ids):
        packet = dict(row=row[ids], keep=np.ones(len(ids), bool), path=target[ids], frame=frame[ids],
                      uv=proposed[ids], station=np.full(len(ids), np.nan), radius=np.full(len(ids), np.inf),
                      fixed=np.zeros(len(ids), bool))
        solution = residuals(f, packet, cameras(w)[0])
        valid_point = (np.isfinite(solution["err"]) & np.isfinite(solution["s"]) &
                       (np.sum(solution["normal"]*a["normal"][ids], axis=1) >= .85))
        reason[ids[~valid_point]] = REASONS.index("unprojectable")
        updated[ids[valid_point]] = solution["s"][valid_point]
    accepted = reason == 0
    return dict(**info, row=row, pts=a["pts"][frame], frame=frame, accepted=accepted,
                old_uv=uv, proposed=proposed, uv=np.where(accepted[:, None], proposed, uv),
                old_station=station, station=updated, path=path, target=target, material=material,
                conflict=a["conflict"], normal=a["normal"], reasons=REASONS)


def write_packet(w, dest, change):
    """Preserve original row order and provenance, including inactive and rejected observations."""
    chosen = change["accepted"]
    rr = change["row"][chosen]
    target = dest/"packet.npz"
    partial = dest/"packet.partial"
    if not len(rr):
        ptz_storage.link_or_copy(w["packet"], partial, replace=True)
    else:
        with np.load(w["packet"]) as packet:
            data = {k:packet[k] for k in packet.files}
        data["uv"][rr] = change["uv"][chosen]
        data["station"][rr] = change["station"][chosen]
        bind = np.flatnonzero(chosen & change["conflict"])
        if len(bind):
            f = field(w)
            keys = [f.keys[p] for p in change["target"][bind]]
            labels = [f.paths[k]["label"].split(":")[0].split(".")[-1] for k in keys]
            indices = change["row"][bind]
            for name, values in (("path", keys), ("family", labels)):
                if name in data:
                    data[name] = data[name].astype(np.promote_types(data[name].dtype, np.asarray(values).dtype))
                    data[name][indices] = values
        data["material"] = data["material"].astype(np.promote_types(data["material"].dtype, np.dtype("U26")))
        data["material"][rr] = np.where(change["conflict"][chosen], "reread_outer_from_band",
                                        "reread_annulus_boundary")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **data)
    partial.replace(target)


def repair_key(task):
    return dict(sample=sample_key(task), code=digest(Path(__file__)))


def check_repair(task):
    dest = task[3]
    meta = read(dest/"repair.json")
    require(meta["key"] == repair_key(task) and all(digest(dest/(k+".npz")) == meta[k]
            for k in ("changes", "packet", "strips")), "stale revised packet")
    return meta


def repair(task):
    dest = task[3]
    key = repair_key(task)
    if (dest/"repair.json").exists() and read(dest/"repair.json")["key"] == key:
        check_repair(task)
        return "cached"
    capture(task)
    with np.load(dest/"strips.npz") as z:
        a = {k:z[k] for k in z.files}
    changed = select(task, a)
    save_arrays(dest/"changes.npz", **changed)
    write_packet(task[0], dest, changed)
    ok, conflict = changed["accepted"], changed["conflict"]
    result = dict(key=key, parent=task[0]["packet_sha256"], packet=digest(dest/"packet.npz"),
                  strips=digest(dest/"strips.npz"), changes=digest(dest/"changes.npz"),
                  candidates=len(ok), rim=int((ok & ~conflict).sum()), rebound=int((ok & conflict).sum()),
                  refused=int((~ok).sum()))
    save_json(dest/"repair.json", result)
    return [result[k] for k in ("rim","rebound","refused")]
