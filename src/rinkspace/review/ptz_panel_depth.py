"""Native outside edges and finite surface support for a row-timed camera fit."""
from __future__ import annotations

import numpy as np

from . import ptz_house_edges as edges, ptz_transverse as tr
from .ptz_inputs import frames, require


def midpoint(y, white, edge):
    """Locate both shoulders of a blurred print-to-wall transition before taking its half-height."""
    for span in range(5, min(edge-5, 37)):
        left = y[edge-span-5:edge-span+1]
        if np.ptp(left) > 5. or abs(left[0]-left[-1]) > 3.:
            continue
        black = np.median(left)
        if white-black < 23.:
            continue
        start = edge-span
        # A separate interior graphic must never provide the dark shoulder.
        strip = y[start:edge+13]
        if (np.maximum.accumulate(strip)-strip).max() > 7.:
            return
        def cross(fraction):
            level = black+fraction*(white-black)
            ii = np.flatnonzero((strip[:-1] <= level) & (strip[1:] > level))
            if len(ii) == 1:
                j = ii[0]
                return start+j+(level-strip[j])/(strip[j+1]-strip[j])
        lo, mid, hi = [cross(f) for f in (.15, .5, .85)]
        if lo is None or mid is None or hi is None:
            return
        if abs(lo+hi-2.*mid) > max(2.5, .25*(hi-lo)) or abs(mid-edge) > 15.:
            return
        return mid, hi-lo, white-black


def terminal(y, chroma, blue):
    """Search from the print towards a long, blank wall. A bright interior stroke is insufficient."""
    require(y.shape == chroma.shape and y.ndim == 1, "invalid wall scan")
    x = np.arange(11, len(y)-34)
    if not len(x):
        return
    # Use a local background, so other matches further along the wall remain competitors.
    plain = np.lib.stride_tricks.sliding_window_view(y, 27)[x+7]
    white = np.median(plain, axis=1)
    rise = y[x+6]-y[x-6]
    drop = chroma[x-6]-np.median(chroma[x[:, None]+np.arange(9, 20)], axis=1)
    valid = ((np.max(abs(plain-white[:, None]), axis=1) <= 9.) & (white > 115.)
             & (white-y[x-6] >= 23.) & (rise >= 23.))
    if blue:
        valid &= drop >= 4.
    if not valid.any():
        return
    response = np.where(valid, y[x+4]-y[x-4], -np.inf)
    k = int(response.argmax())
    edge = x[k]
    if response[k] < 15. or np.any((abs(x-edge) > 10) & (response > .65*response[k])):
        return
    level = .5*(np.median(y[edge-9:edge-5])+white[k])
    r = np.arange(edge-4, edge+4)
    crossings = r[(y[r] <= level) & (y[r+1] > level)]
    short = None
    if len(crossings) == 1:
        j = crossings[0]
        short = j+(level-y[j])/(y[j+1]-y[j])
    full = white[k]-np.min(y[max(edge-18, 0):edge])
    if rise[k] >= .85*full and white[k]-y[edge+6] <= 6.:
        if short is not None:
            return short, float(rise[k]), float(drop[k]), short, None
        return
    measured = midpoint(y, white[k], edge)
    if measured is not None:
        centre, width, contrast = measured
        return centre, float(contrast), float(drop[k]), short, width


def vertical(g, code):
    label, side = code.split(".")
    keys = [p for p in g.keys if p.split("::")[0].split("/")[-1] == label
            and p.partition("::")[2].split("/")[0].endswith("."+side+"_vertical")]
    require(len(keys) == 1 and side in ("left", "right"), ("ambiguous upright", code))
    key = keys[0]
    points = g.exact(key, np.array([0., 1.]))
    return g.ids[key], points, 1 if side == "right" else -1


def project_line(g, c, points):
    j = np.repeat(np.arange(len(c.pts)), 2)
    out = c.project(g.core, j, np.tile(points, (len(c.pts), 1)))
    uv = out["uv"].reshape(-1, 2, 2)
    good = (out["status"].reshape(-1, 2) == 0).all(1)
    good &= (abs(uv[:, 1, 1]-uv[:, 0, 1]) > 18.) & np.isfinite(uv).all((1, 2))
    good &= (uv[:, :, 1].min(1) >= 4.) & (uv[:, :, 1].max(1) <= 1075.)
    return uv, good


def scan(planes, boxes, x, y, sign, blue):
    start, end = max(0, int(x)-75), min(1920, int(x)+76)
    if end-start < 55 or not 4 <= y <= 1075 or boxes is None:
        return
    # Test the actual footprint including the search range, avoiding even partial HUD overlap.
    if edges.footprint(np.array([[.5*(start+end-1), y]]), np.array([[.5*(end-start), 4.]]), boxes)[0]:
        return
    xx = np.arange(start, end)[::sign]
    grid = np.stack(np.broadcast_arrays(xx, y+np.arange(-3, 4)[:, None]), axis=-1)
    Y, u, v = np.median(tr.strip(planes, grid), axis=0)
    hit = terminal(Y, u-v, blue)
    if hit is not None:
        position = xx[0]+sign*hit[0]
        if abs(position-x) <= 42.:
            short = None if hit[3] is None else xx[0]+sign*hit[3]
            return position, hit[1], hit[2], short, hit[4]


def trace(rows):
    """At least two heights and agreement with another exposure, without filling gaps."""
    groups = {}
    for r in rows:
        r["valid"] = False
        if "x" in r:
            groups.setdefault((r["feature"], r["frame"]), []).append(r)
    reliable = {}
    for key, values in groups.items():
        offsets = np.array([r["x"]-r["predicted"] for r in values])
        centre = np.median(offsets)
        use = [r for d, r in zip(offsets, values) if abs(d-centre) <= 2.]
        if len(use) >= 2 and np.ptp([r["y"] for r in use]) >= 5.:
            reliable[key] = centre, use
    for (code, j), (offset, values) in reliable.items():
        if any(abs(offset-reliable[code, k][0]) <= 3. for k in (j-1, j+1) if (code, k) in reliable):
            for r in values:
                r["valid"] = True
    return rows


def collect(v, g, c, cfg, packet):
    name = v.name
    mask = edges.mask_data(v)
    table = {}
    for code in cfg["outlines"][name]:
        pid, xyz, side = vertical(g, code)
        uv, good = project_line(g, c, xyz)
        mid = uv.mean(1)
        good &= (mid[:, 0] > -15.) & (mid[:, 0] < 1935.)
        original = {}
        if cfg["repair"].get(name) == code:
            for i in np.flatnonzero(packet["path"] == pid):
                original.setdefault(int(packet["frame"][i]), []).append(i)
        for j in np.flatnonzero(good):
            a, b = uv[j]
            # Add actual (not rounded) original scan heights to the fixed schedule.
            requests = [(-1, float(y)) for y in a[1]+np.linspace(.18, .82, 5)*(b[1]-a[1])]
            requests += [(int(i), float(packet["uv"][i, 1])) for i in original.get(j, [])]
            for i, y in requests:
                pred = a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
                row = dict(name=name, feature=code, frame=int(j), pts=int(c.pts[j]), pid=int(pid),
                           y=y, predicted=pred, index=i, sign=side)
                if i >= 0:
                    row.update(source=int(packet["row"][i]), original=packet["uv"][i, 0])
                table.setdefault(int(j), []).append(row)
    live = np.isin(np.arange(len(c.pts)), list(table))
    result = []
    for first, last in edges.intervals(live):
        for i, planes, gate in frames(v.w, c.pts[first:last]):
            j = first+i
            if j not in table:
                continue
            boxes = edges.occlusions(v, c, mask, j, gate)
            for r in table[j]:
                hit = scan(planes, boxes, r["predicted"], r["y"], r["sign"], r["feature"].split(".")[0] in cfg["blue"])
                if hit is not None:
                    r.update(x=hit[0], contrast=hit[1], blue=hit[2], short_x=hit[3], width_15_85=hit[4])
                result.append(r)
    require(len(result) == sum(map(len, table.values())), "missing original frame")
    return trace(result)


def correct(v, g, c, a, st, scans, cfg):
    """Patch only independently identified automatic gradient failures in a copy of the packet."""
    from . import ptz_material_audit as material
    code = cfg["repair"].get(v.name)
    if not code:
        return a, st, []
    pid, _, _ = vertical(g, code)
    index = np.flatnonzero(a["path"] == pid)
    names, ids, _ = material.provenance(v, "current", a)
    table = {r["index"]:r for r in scans if r["feature"] == code and r["index"] >= 0}
    require(set(index) == set(table), "source exposures changed")
    # RegisteredShot sets radius=0 on all print rows to lock the station. Keep that station.
    # A finite search radius never overrides provenance, a human tag, a fixed point or the gate mask.
    revised = dict(a, uv=a["uv"].copy())
    changes = []
    for i in index:
        r = table[i]
        require(r["source"] == a["row"][i] and r["pts"] == c.pts[a["frame"][i]]
                and np.array_equal([r["original"], r["y"]], a["uv"][i]), "source pixel changed")
        tag = str(names[ids[i]])
        locked = (tag not in cfg["automatic"] or a["fixed"][i] or a.get("protected", a["fixed"])[i]
                  or a.get("gate_row", a["fixed"])[i])
        r.update(material=tag, locked=int(locked), action="unresolved")
        if not r["valid"]:
            continue
        r["action"] = "confirmed" if abs(r["x"]-r["original"]) <= 2. else "conflict"
        if locked or r["sign"]*(r["x"]-r["original"]) < 35. or r["blue"] < 5.:
            continue
        # The interior mark and the exterior must recur as separate transitions at two heights.
        mates = [s for s in table.values() if s["valid"] and s["frame"] == r["frame"]
                 and abs(s["y"]-r["y"]) >= 5. and abs((s["x"]-s["original"])-(r["x"]-r["original"])) < 3.]
        if mates:
            revised["uv"][i, 0] = r["x"]
            r["action"] = "reread"
            changes.append(i)
    return revised, st, changes


def extra_sites(g, c, scans, packet, st, cfg):
    """Only fill the missing precision for one multi-height check per exposure and side."""
    candidates = {}
    for r in scans:
        if r["valid"] and r["index"] == -1:
            candidates.setdefault((r["pid"], r["frame"]), []).append(r)
    extra = []
    if not candidates:
        return extra
    pid = packet["path"]
    by_pid = {}
    for p, j in candidates:
        if p not in by_pid:
            by_pid[p] = np.flatnonzero(pid == p)
        ii = by_pid[p]
        existing = ii[packet["frame"][ii] == j]
        group = candidates[p, j]
        # Only supplement missing precision from the independent, multi-height check.
        precision = cfg["exterior_sigma_px"]**-2-np.sum(packet["weight"][existing]**2)
        if precision <= 1.e-8:
            continue
        q = min(group, key=lambda r:abs(r["y"]-np.median([s["y"] for s in group])))
        key = g.keys[p]
        endpoints = g.exact(key, np.array([0., 1.]))
        projected = c.project(g.core, np.array([j, j]), endpoints)
        require(not projected["status"].any(), "missing edge")
        y = projected["uv"][:, 1]
        station = (q["y"]-y[0])/(y[1]-y[0])
        require(0. <= station <= 1., "outside finite panel")
        q["added"] = 1
        extra.append((j, p, q["x"], q["y"], station, np.sqrt(precision)))
    return extra


def stripe_support(z):
    """At least four two-flank readings, 96 px apart overall, on the same finite stripe."""
    accepted = np.zeros(len(z), bool)
    for j, pid in np.unique(z[:, :2], axis=0):
        ii = np.flatnonzero((z[:, 0] == j) & (z[:, 1] == pid) & (z[:, 9] > 0.)
                            & (abs(z[:, 5]-z[:, 4]) <= 8.))
        if len(ii) < 4:
            continue
        dy = z[ii, 5]-z[ii, 4]
        same = ii[abs(dy-np.median(dy)) < 2.5]
        if len(same) >= 4 and np.ptp(z[same, 3]) >= 96.:
            accepted[same] = True
    return accepted


def stripes(v, g, c, a, labels):
    """Independent native transects. Never retarget a previously reviewed stripe."""
    from . import ptz_material_audit as material
    by_name = {p["label"]:i for i,p in enumerate(g.paths.values())}
    pids = [by_name[k] for k in labels]
    shots = np.unique(a["frame"][a["path"] == pids[0]])
    z = material.broad(v, g, c, {int(j):set(pids) for j in shots})
    good = stripe_support(z)
    # The historical rows keep their source identity and precision. Mark explicit conflicts
    # with independently measured paint for reporting only.
    conflicts = []
    extra = []
    for j, pid in np.unique(z[good, :2].astype(int), axis=0):
        ii = np.flatnonzero(good & (z[:, 0] == j) & (z[:, 1] == pid))
        current = np.flatnonzero((a["frame"] == j) & (a["path"] == pids[0]))
        same = np.flatnonzero((a["frame"] == j) & (a["path"] == pid))
        xy = z[ii][:, [3, 5]]
        if pid != pids[0]:
            dx, dy = np.abs(a["uv"][current, None]-xy).transpose(2, 0, 1)
            for k in np.flatnonzero(((dx <= 20.) & (dy <= 4.)).any(1)):
                i = current[k]
                hits = ii[(dx[k] <= 20.) & (dy[k] <= 4.)]
                h = hits[np.argmin(abs(z[hits, 3]-a["uv"][i, 0]))]
                conflicts.append(dict(name=v.name, pts=int(c.pts[j]), frame=j, source=a["row"][i],
                                      original=labels[0], x=a["uv"][i, 0], y=a["uv"][i, 1],
                                      protected=int(a["protected"][i]), competitor=labels[pids.index(pid)],
                                      column=z[h, 3], observed=z[h, 5], action="retain"))
        dup = (np.linalg.norm(xy[:, None]-a["uv"][same], axis=2) < 8.).any(1)
        add = ii[~dup]
        for h in add:
            # Four independent columns worth of precision at most per exposure and material.
            extra.append((j, pid, z[h, 3], z[h, 5], z[h, 2], min(1., 2./np.sqrt(len(add)))))
    return extra, conflicts, z, good
