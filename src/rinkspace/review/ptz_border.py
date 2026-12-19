"""Follow a directly observed edge to the picture border. No padding of missing pixels."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ptz_inputs import frames, require
from .ptz_pixels import people
from .ptz_profiles import footprint
from .ptz_vertical import DISTANCE, TANGENT, row_neighbours

REASONS = ("added", "outside", "masked", "profile", "colour", "sign", "motion",
           "inconsistent", "short_span", "duplicate", "broken", "already_tracked")


def half_height(y, start):
    """Three actual parallel scans, possibly asymmetric. Require both flat sides."""
    a = gaussian_filter1d(y.astype(float), 1.35, axis=1)
    left, right = a[:, :8], a[:, -8:]
    lo, hi = np.median(left, 1), np.median(right, 1)
    sign = np.sign(np.median(hi-lo))
    contrast = sign*(hi-lo)
    v = (a-.5*(hi+lo)[:, None])*sign
    cross = (v[:, 1:] > 0) & (v[:, :-1] <= 0)
    i = cross.argmax(1)
    rows = np.arange(len(i))
    x = i-v[rows, i]/np.maximum(.01, v[rows, i+1]-v[rows, i])
    width = (abs(v) < .4*contrast[:, None]).sum(1)
    swing = (np.maximum.accumulate(v, axis=1)-v).max()
    peak = np.median(x)+start
    ok = (contrast.min() >= 30 and np.all(cross.sum(1) == 1) and np.ptp(x) < 3
          and abs(peak) <= 22 and width.max() <= 32 and swing <= max(9., .17*contrast.min())
          and max(np.ptp(left, axis=1).max(), np.ptp(right, axis=1).max()) < 13
          and (x >= 7+width*.5).all() and (len(y[0])-1-x >= 7+width*.5).all())
    return peak, np.median(hi-lo), np.median(width), ok


def seeds(a, kinds):
    """Endpoint of an identified multi-frame run, never bridge an interior gap."""
    good = a["accepted"] | (a["reason"] == list(a["reasons"]).index("duplicate"))
    groups = defaultdict(list)
    for k in np.flatnonzero(good):
        groups[int(a["path"][k]), int(a["frame"][k])].append(k)
    for (p, i), rows in sorted(groups.items()):
        for step in (-1, 1):
            if (p, i+step) in groups or (p, i-step) not in groups:
                continue
            rows = np.asarray(rows)
            if len(rows) < 3 or len(np.unique(a["run"][rows])) != 1:
                continue
            xy = a["base"][rows, 0]
            if min(xy.max(), 1919-xy.min()) > 160:
                continue
            # Half spacing on a sloped rim preserves multiple visible sites
            # as the last portion disappears through the corner.
            rows = rows[np.argsort(a["station"][rows])]
            st = a["station"][rows]
            if kinds[p] == 7:
                mask = np.diff(st) <= .00101
                st = np.sort(np.r_[st, .5*(st[1:]+st[:-1])[mask]])
            yield p, i, step, rows, st, groups


def envelope(shot, a):
    plans = []
    for p, i, step, rows, st, groups in seeds(a, shot.kind):
        xyz, direction = shot.f.at(shot.f.keys[p], st)
        prev = np.interp(st, a["station"][rows], a["offset"][rows])
        sign = np.sign(np.median(a["contrast"][rows]))
        start = a["base"][rows, 0].mean()
        side = 1 if start < 960 else -1
        for k in range(i+step, len(shot.c.pts) if step == 1 else -1, step):
            if (p, k) in groups:
                break
            q = shot.c.project(shot.native, np.full(len(st), k), xyz, jac=True)
            if q["status"].any() or (q["uv"][:, 0].mean()-start)*side >= 0:
                break
            start = q["uv"][:, 0].mean()
            if (q["uv"][:, 0] < 0).all() or (q["uv"][:, 0] >= 1920).all():
                break
            tangent = np.einsum("ijk,ik->ij", q["jacobian_xyz"], direction)
            n = tangent[:, ::-1]*[1., -1.]
            n *= np.sign(n[:, :1])/np.maximum(1.e-12, np.linalg.norm(n, axis=1)[:, None])
            if (n[:, 0] < .8).any():
                break
            for u, pos, world, normal, guess in zip(st, q["uv"], xyz, n, prev):
                plans.append((k, p, u, pos, world, normal, guess, sign, i, int(a["run"][rows[0]])))
    fields = ("frame", "path", "station", "base", "xyz", "normal", "seed_offset", "sign", "seed_frame", "run")
    data = {name:np.asarray([v[j] for v in plans], np.int32 if j in (0, 1, 8, 9) else float)
            for j, name in enumerate(fields)}
    for name, size in (("base", 2), ("xyz", 3), ("normal", 2)):
        data[name] = data[name].reshape(-1, size)
    return data


def scan(planes, xy, n, boxes):
    t = n[::-1]*[-1., 1.]
    grid = (xy+TANGENT[:, None, None]*t+DISTANCE[:, None]*n).astype(np.float32)
    inside = ((grid >= 1.) & (grid <= [1918., 1078.])).all(axis=(0, 2))
    where = np.flatnonzero(inside)
    if len(where) < 32 or 0. not in DISTANCE[where]:
        return "outside", None
    grid = grid[:, where].copy()
    lo, hi = grid.min((0, 1)), grid.max((0, 1))
    if footprint(((lo+hi)/2)[None], ((hi-lo)/2+2)[None], boxes)[0]:
        return "masked", None
    raw = cv2.remap(planes[0], grid, None, cv2.INTER_LINEAR)
    cb = cv2.remap(planes[1], (grid-.5)*.5, None, cv2.INTER_LINEAR)
    offset, contrast, width, ok = half_height(raw, DISTANCE[where[0]])
    blue = np.median(cb[:, :8])-np.median(cb[:, -8:])
    return ("ok" if ok else "profile"), (where, raw, offset, contrast, width, blue)


def qualify(b, e):
    reason = b["reason"]
    groups = defaultdict(list)
    for j, v in enumerate(zip(b["path"], b["seed_frame"], b["frame"])):
        groups[v].append(j)
    last = {}
    # A short search is eligible only when the previous exposure was
    # also read directly, including its photometric shape and polarity.
    stages = sorted(groups, key=lambda r:abs(r[2]-r[1]))
    used = set()
    for p, origin, frame in stages:
        ii = np.array(groups[p, origin, frame])
        step = np.sign(frame-origin)
        ok = ii[reason[ii] == 0]
        if (p, frame) in used:
            reason[ok] = REASONS.index("already_tracked")
            continue
        if frame-step != origin:
            key = (p, origin, frame-step)
            if key not in last:
                reason[ok] = REASONS.index("broken")
                continue
            jj = last[key]
            prev = np.interp(b["station"][ok], b["station"][jj], b["offset"][jj],
                             left=np.nan, right=np.nan)
        else:
            prev = b["seed_offset"][ok]
        motion = abs(b["offset"][ok]-prev) <= 4.
        reason[ok[~motion]] = REASONS.index("motion")
        ok = ok[motion]
        if len(ok):
            matched = abs(b["offset"][ok]-np.median(b["offset"][ok])) <= 2.5
            reason[ok[~matched]] = REASONS.index("inconsistent")
            ok = ok[matched]
        if len(ok) < 3 or np.ptp(b["uv"][ok, 1]) < 26:
            reason[ok] = REASONS.index("short_span")
            continue
        last[p, origin, frame] = ok
        used.add((p, frame))
    distance, _ = row_neighbours(b, e, np.ones(len(e["row"]), bool))
    reason[(reason == 0) & (distance < 10.)] = REASONS.index("duplicate")
    for group in groups.values():
        keep = []
        for j in group:
            if reason[j] == 0:
                if any(np.linalg.norm(b["uv"][j]-b["uv"][k]) < 10. for k in keep):
                    reason[j] = REASONS.index("duplicate")
                else:
                    keep.append(j)
    b.update(accepted=reason == 0, reasons=REASONS, duplicate_distance=distance)
    return b


def sample(shot, a, e, timer, timer_xyxy):
    require(np.array_equal(shot.c.pts, a["pts"]) and np.array_equal(e["pts"], a["pts"]), "source clock")
    b = envelope(shot, a)
    count = len(b["frame"])
    b.update(pts=a["pts"], reason=np.zeros(count, np.int8),
             raw=np.full((count, 3, len(DISTANCE)), -1, np.int16),
             **{k:np.zeros(count) for k in ("offset", "contrast", "width", "blue")})
    if count:
        boxes, _ = people(shot.w, a["pts"])
        which = defaultdict(list)
        for j, k in enumerate(b["frame"]):
            which[k].append(j)
        start, end = min(which), max(which)+1
        for idx, planes, gate in frames(shot.w, a["pts"][start:end]):
            k = start+idx
            if k not in which:
                continue
            blocked = boxes[k]+shot.w["hud"]+([timer_xyxy] if timer[k] else [])
            if gate:
                blocked.append(gate["xy_bounds"])
            for j in which[k]:
                status, values = scan(planes, b["base"][j], b["normal"][j], blocked)
                if values is not None:
                    where, raw, off, contrast, width, blue = values
                    b["raw"][j][:, where] = raw
                    b["offset"][j], b["contrast"][j], b["width"][j], b["blue"][j] = off, contrast, width, blue
                    if status == "ok":
                        if contrast*b["sign"][j] <= 0:
                            status = "sign"
                        elif shot.kind[b["path"][j]] == 7 and np.sign(contrast)*blue < 5.:
                            status = "colour"
                if status != "ok":
                    b["reason"][j] = REASONS.index(status)
    b["uv"] = b["base"]+b["offset"][:, None]*b["normal"]
    return qualify(b, e)
