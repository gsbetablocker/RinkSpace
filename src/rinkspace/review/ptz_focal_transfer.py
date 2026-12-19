"""Recheck reviewed paint identities against native pixels, competing finite markings and the boards."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import ptz_material_audit as material
from .ptz_inputs import require


def profile_sites(g, c, pid, s, j, xy):
    """Track the same material station and its observed offset. Never manufacture a missing reading."""
    origin, _, speed, _, _ = material.geometry(g, c, pid, s, j)
    dj = np.array([0, -1, 1, 0, 0, 0, 0])
    along = np.array([0., 0., 0., -16., 16., -40., 40.])
    t = (s[:, None]+along/np.maximum(speed[:, None], 1.)).ravel()
    frame = (j[:, None]+dj).ravel()
    valid = (t >= 0.) & (t <= 1.) & (frame >= 0) & (frame < len(c.pts))
    frame = frame.clip(0, len(c.pts)-1)
    uv, n, _, _, bad = material.geometry(g, c, np.repeat(pid, len(dj)), t.clip(0., 1.), frame)
    valid &= (bad == 0) & (np.linalg.norm(n, axis=1) > .99)
    return frame, uv+np.repeat(xy-origin, len(dj), axis=0), n, valid


def flanks(v, g, c, j, xy, locations):
    """Use the original and neighbouring exposures with the same HUD and person exclusion rules."""
    blocks = [profile_sites(g, c, pid, s, j, xy) for pid,s in locations]
    frame, point, normal, valid = [np.concatenate(x) for x in zip(*blocks)]
    result = np.zeros((len(frame), 4))
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(frame[idx], kind="stable")]
    schedule = np.unique(frame[idx])
    seen = []
    for k, y, boxes in material.local.native(v, c, schedule):
        a, b = np.searchsorted(frame[idx], [k, k+1])
        for first in range(a, b, 2000):
            part = idx[first:min(first+2000, b)]
            result[part] = material.support.verify(y, boxes, point[part], normal[part], np.zeros(len(part)))
        seen.append(k)
    require(np.array_equal(seen, schedule), "missing source exposures")
    return result.reshape(len(blocks), len(j), 7, 4)


def neighbours(d, c, g, index):
    """Find a different finite path and refine the foot of its projected perpendicular."""
    xy, pid, j = d["uv"][index], d["path"][index], d["frame"][index]
    rival, start, _, second = material.closest(g, c, pid, j, xy).T
    ok = rival >= 0
    alt = np.where(ok, rival, pid).astype(int)
    start = np.where(ok, start, 0.)
    station = start.copy()
    for _ in range(4):
        uv, n, speed, xyz, bad = material.geometry(g, c, alt, station, j)
        step = np.sum((xy-uv)*n[:, ::-1]*[-1., 1.], axis=1)/np.maximum(speed, 1.)
        ok &= (bad == 0) & np.isfinite(step) & (speed > 1.)
        station = (station+np.where(ok, step, 0.)).clip(np.maximum(start-.025, 0.), np.minimum(start+.025, 1.))
    uv, _, _, xyz, status = material.geometry(g, c, alt, station, j)
    distance = np.linalg.norm(xy-uv, axis=1)
    distance[~ok | (status != 0)] = np.inf
    return alt, station, xyz, distance, second


def reference_floor(a, j, xy, foot):
    """Estimate the boundary only between nearby original kickplate measurements."""
    y = np.full(len(j), np.nan)
    for k in np.unique(j):
        jj = np.flatnonzero(j == k)
        uv = a["uv"][(a["frame"] == k) & (a["path"] == foot)]
        if len(uv) < 2:
            continue
        x0, y0 = uv[uv[:, 0].argsort()].T
        x = xy[jj, 0]
        b = np.searchsorted(x0, x)
        inside = (b > 0) & (b < len(x0))
        b = b.clip(1, len(x0)-1)
        ok = inside & (x0[b]-x0[b-1] < 130.) & (abs(y0[b]-y0[b-1]) < 10.)
        y[jj[ok]] = np.interp(x[ok], x0, y0)
    return y-xy[:, 1]


def measurements(v, g, c, other, a, st, cfg, upstream):
    labels = np.array([p["label"] for p in g.paths.values()])
    lookup = {name:i for i,name in enumerate(labels)}
    names, codes, locked = material.provenance(v, "current", a)
    known = np.isin(labels[a["path"]], [*cfg["paint"], cfg["circle"], cfg["crease"]])
    ice = np.array([p["layer"] == "ice" for p in g.paths.values()])[a["path"]]
    protected = a["protected"] & ice
    require(np.all(known[protected]) and np.isin(names[codes[protected]], cfg["tags"]).all(),
            "unreviewed protection type")
    index = np.flatnonzero(protected | (a["path"] == lookup[cfg["paint"][1]]))
    j = a["frame"][index]
    s, pid, xy = st[index], a["path"][index], a["uv"][index]
    uv, n, _, xyz, bad = material.geometry(g, c, pid, s, j)
    q = other.project(g.core, j, xyz)
    require(not bad.any() and not q["status"].any(), "lost reviewed reading")
    alt, new_s, rival_xyz, gap, second = neighbours(a, c, g, index)
    r = other.project(g.core, j, rival_xyz)
    gap2 = np.linalg.norm(r["uv"]-xy, axis=1)
    gap2[(r["status"] != 0) | ~np.isfinite(gap)] = np.inf
    old, rival = flanks(v, g, c, j, xy, [(pid, s), (alt, new_s)])
    board = material.trial.board_hits(g, c, j, xy) & material.trial.board_hits(g, other, j, xy)
    deep = np.zeros(len(j), bool)
    if board.any():
        sample = xy[board, None]+[[0., -4.], [0., 4.]]
        deep[board] = material.trial.board_hits(g, c, np.repeat(j[board], 2), sample.reshape(-1, 2)).reshape(-1, 2).all(1)
    floor = reference_floor(a, j, xy, lookup[cfg["rail"]])
    duplicate = np.full(len(j), np.inf)
    for path in np.unique(alt[np.isfinite(gap)]):
        ii = np.flatnonzero(a["path"] == path)
        if not len(ii):
            continue
        tree = cKDTree(np.c_[a["frame"][ii]*4096., a["uv"][ii]])
        sub = alt == path
        duplicate[sub] = tree.query(np.c_[j[sub]*4096., xy[sub]])[0]
    previous = np.full(len(st), "untouched", dtype="U24")
    previous[upstream["index"]] = upstream["reason"]
    with np.load(v.w["packet"]) as raw:
        require(np.array_equal(c.pts[j], raw["pts"][a["row"][index]]), "review clock")
    return dict(index=index, source=a["row"][index], frame=j, pts=c.pts[j], xy=xy, path=pid, s=s,
                old=old, rival=rival, target=alt, station=new_s, gap=gap, other=gap2, second=second,
                names=names, tag=codes[index], previous=previous[index], protected=protected[index],
                fixed=locked[index],
                labels=labels, board=board, deep=deep, floor=floor, duplicate=duplicate,
                signed=np.sum(n*(xy-uv), axis=1), control=np.sum(n*(xy-q["uv"]), axis=1))


def closest_point(g, c, pid, guess, j, xy):
    """A sliding station can change when the camera changes. Re-solve it on the finite path."""
    s = guess.copy()
    valid = np.ones(len(j), bool)
    for _ in range(6):
        uv, n, speed, _, bad = material.geometry(g, c, pid, s, j)
        valid &= (bad == 0) & (speed > 1.)
        step = np.sum((xy-uv)*n[:, ::-1]*[-1., 1.], axis=1)/np.maximum(speed, 1.)
        s = (s+np.where(valid, step, 0.).clip(-.15, .15)).clip(0., 1.)
    uv, n, _, _, bad = material.geometry(g, c, pid, s, j)
    diff = xy-uv
    return s, np.where(valid & (bad == 0), np.linalg.norm(diff, axis=1), np.inf), np.sum(n*diff, axis=1)


def investigate(v, g, c, other, a, data, bands, cfg):
    """Consider the continuous long stripes explicitly, even if another curve crosses at the sample."""
    pid, s, j, xy = [data[k] for k in ("path", "s", "frame", "xy")]
    labels = data["labels"]
    lookup = {name:i for i,name in enumerate(labels)}
    data["base_gap"] = closest_point(g, other, pid, s, j, xy)[1]
    z = bands["scans"][bands["valid"]]
    candidates = []
    for name in cfg["paint"]:
        path = lookup[name]
        paths = np.full_like(pid, path)
        target, gap, normal = closest_point(g, c, paths, np.full(len(s), .5), j, xy)
        hit = (gap < 9.) & (pid != path)
        if not hit.any():
            continue
        ctrl = closest_point(g, other, paths, target, j, xy)[1]
        support = np.zeros((len(j), 7, 4))
        support[hit] = flanks(v, g, c, j[hit], xy[hit], [(paths[hit], target[hit])])[0]
        knots = np.zeros(len(j), bool)
        for frame in np.unique(j[hit]):
            stations = z[(z[:, 0] == frame) & (z[:, 1] == path)]
            if not len(stations):
                continue
            ii = np.flatnonzero(hit & (j == frame))
            dx, dy = abs(xy[ii, None]-stations[None, :, [3, 5]]).transpose(2, 0, 1)
            knots[ii] = ((dx <= 20.) & (dy <= 4.)).any(1)
        old = a["path"] == path
        tree = cKDTree(np.c_[a["frame"][old]*4096., a["uv"][old]])
        duplicate = tree.query(np.c_[j*4096., xy])[0]
        candidates.append((paths, target, gap, ctrl, normal, support, knots, duplicate))
    require(len(candidates) > 0, "missing alternative paint")
    path, station, gap, control, signed, evidence, knot, duplicate = map(np.array, zip(*candidates))
    gap[path == pid[None]] = np.inf
    which = gap.argmin(axis=0), np.arange(len(pid))
    data.update({key:value[which] for key,value in dict(candidate=path, candidate_s=station, near=gap,
                check=control, alternative_signed=signed, signal=evidence, broad=knot, repeated=duplicate).items()})
    data["competing"] = np.where(data["target"] == data["candidate"], data["second"], data["gap"])
    return data


def classify(data, cfg):
    """Freeze the evidence before comparing camera trials. A residual alone cannot change an identity."""
    d = data
    idx = np.arange(len(d["path"]))
    protected = d["protected"]
    gate = protected & ~d["fixed"] & np.isin(d["names"][d["tag"]], cfg["tags"])
    old = d["old"][:, :, 1] > 0.
    new = d["signal"][:, :, 1] > 0.
    flank = new[:, 3:].sum(1)
    adjacent = new[:, 1:3].any(1)
    aligned = new[:, 0] & adjacent & (flank >= 2)
    competing = d["competing"] >= d["near"]+3.
    near = (d["near"] <= 6.) & (d["check"] <= 7.)
    different = gate & (abs(d["signed"]) >= 8.) & (d["base_gap"] >= 8.)
    # Two views of the board envelope and direct lower rail readings. At unsupported
    # endpoints an entire measured row group may be used only for rejection.
    behind = d["deep"] | (d["floor"] >= 3.)
    crease = d["labels"][d["path"]] == cfg["crease"]
    for k in np.unique(d["frame"][crease]):
        t = idx[crease & (d["frame"] == k)]
        if len(t) >= 12 and behind[t].mean() >= .95 and np.ptp(d["xy"][t, 0]) > 60.:
            behind[t] = True
    proof = (d["broad"] | (competing & (d["near"] <= 3.) & new[:, 5:].any(1)))
    eligible = different & ~behind & near & aligned & proof
    same = old[:, 0] & old[:, 1:3].any(1) & (old[:, 3:].sum(1) >= 2)
    reason = np.where(protected, "retain", "control").astype("U24")
    reason[gate & same & ~different] = "corroborated"
    # Block a failed rebind from persisting merely because it was in an earlier packet.
    reason[gate & np.isin(d["previous"], ["rebind", "mixed", "off_ice"])] = "prior_conflict"
    reason[different & ~same] = "no_continuation"
    reason[different & (d["old"][:, 0, 0] == 0.)] = "masked_or_clipped"
    reason[different & (near | (d["gap"] <= 5.))] = "ambiguous_crossing"
    reason[different & near & d["broad"] & ~aligned] = "incomplete_profile"
    reason[eligible] = "rebind"
    reason[eligible & (d["repeated"] <= 4.)] = "duplicate"
    reason[different & behind] = "board"
    return reason


def ledger(data, reason):
    for i, code in enumerate(reason):
        d = {k:v[i] for k,v in data.items() if k not in ("names", "labels")}
        yield dict(pts=int(d["pts"]), frame=d["frame"], source=d["source"], original=data["labels"][d["path"]],
                   material=data["names"][d["tag"]], protected=int(d["protected"]), fixed=int(d["fixed"]),
                   x=d["xy"][0], y=d["xy"][1], old_station=d["s"], signed=d["signed"], checked=d["base_gap"],
                   previous=d["previous"], verdict=code, tested=data["labels"][d["candidate"]],
                   new_station=d["candidate_s"] if code == "rebind" else "", gap=d["near"], second_view=d["check"],
                   board=int(d["deep"]), floor=d["floor"] if np.isfinite(d["floor"]) else "",
                   original_flanks=int(d["old"][0, 1]), new_flanks=int(d["signal"][0, 1]),
                   adjacent=int(d["signal"][1:3, 1].sum()), lateral=int(d["signal"][3:, 1].sum()),
                   broad=int(d["broad"]), nearest_original=d["repeated"])


def active_packet(a, st, d, reason, upstream):
    """Create an in-memory alternate ledger without changing an original UV, PTS or protection bit."""
    i = d["index"]
    require(np.array_equal(a["uv"][i], d["xy"]) and np.array_equal(st[i], d["s"]) and
            np.array_equal(a["path"][i], d["path"]) and np.array_equal(a["row"][i], d["source"]) and
            np.array_equal(a["frame"][i], d["frame"]) and np.array_equal(a["protected"][i], d["protected"]),
            "stale source address")
    protected = d["protected"] & ~d["fixed"]
    changed = np.isin(upstream["reason"], material.CHANGES)
    prior = changed & ~np.isin(upstream["index"], i[protected])
    require(np.isin(upstream["reason"][prior], ["off_ice", "mixed"]).all() and
            not upstream["locked"][changed].any(), "unrelated active rebind")
    move = reason == "rebind"
    drop = ~np.isin(reason, ["control", "retain", "corroborated", "rebind"])
    require(np.all(protected[move | drop]), "attempt to change a fixed or control measurement")
    keep = np.ones(len(st), bool)
    keep[upstream["index"][prior]] = False
    keep[i[drop]] = False
    updated = dict(a, path=a["path"].copy(), weight=a["weight"].copy())
    station = st.copy()
    indices = i[move]
    updated["path"][indices] = d["candidate"][move]
    station[indices] = d["candidate_s"][move]
    if len(indices):
        # Cap the precision of densely sampled pixels on a single trace.
        near = np.c_[a["frame"][indices]*4096., updated["path"][indices]*4096., a["uv"][indices]]
        density = cKDTree(near).query_ball_point(near, 4., return_length=True)
        _, group, count = np.unique(near[:, :2], axis=0, return_inverse=True, return_counts=True)
        updated["weight"][indices] /= np.sqrt(density*np.maximum(1., count[group.ravel()]/12.))
    return material.depth.subset(updated, keep), station[keep], keep


def edge_support(v, g, c, d, kind):
    """Signed radial gradient or signed blue chroma transition on a small footprint in the original YUV."""
    import cv2

    from .ptz_inputs import frames
    edges = material.edges
    masks = edges.mask_data(v)
    signal = np.zeros((len(d.j), 4))
    circle = kind == "outer"
    if circle:
        paths = list(g.paths.values())
        center = np.array([paths[i]["parameters"][:3] for i in d.pid])
        projection = c.project(g.core, d.j, center)
        require(not projection["status"].any(), "missing circle centre")
        direction = -np.sign(np.sum(d.n*(projection["uv"]-d.start), axis=1))
    else:
        # U increases at both the upper edge of blue and lower edge of yellow.
        direction = np.sign(d.n[:, 1])
    index = d.j.argsort(kind="stable")
    order = d.j[index]
    idx = np.unique(order)
    seen = []
    for first, last in edges.intervals(np.isin(np.arange(len(c.pts)), idx)):
        for i, planes, gate in frames(v.w, c.pts[first:last]):
            j = first+i
            a, b = np.searchsorted(order, [j, j+1])
            ii = index[a:b]
            if not len(ii):
                continue
            seen.append(j)
            boxes = edges.occlusions(v, c, masks, j, gate)
            plane = planes[0] if circle else cv2.resize(planes[1], (1920, 1080))
            signal[ii] = material.support.verify(plane, boxes, d.uv[ii], d.n[ii], direction[ii])
            if not circle:
                # A foreground deck edge has no blue-cap polarity. Accept only a consistent luma flank.
                side = ii[abs(d.n[ii, 0]) > .5]
                if len(side):
                    pos, neg = [material.support.verify(planes[0], boxes, d.uv[side], d.n[side],
                                                        np.full(len(side), sign)) for sign in (1., -1.)]
                    signal[side] = np.where((pos[:, 3] > neg[:, 3])[:, None], pos, neg)
                    signal[side[(pos[:, 1] > 0.) & (neg[:, 1] > 0.)], 1] = 0.
    require(np.array_equal(idx, seen), "incomplete edge replay")
    return signal


def facet(labels, normals):
    code = np.zeros(len(labels), np.int8)
    code[labels == "board.top"] = 1
    code[(labels == "board.top") & (abs(normals[:, 0]) > .5)] = 2
    code[labels == "board.bottom"] = 3
    return code


def emphasis(error, verified, facet_id, rise):
    """Increase precision gradually around the raw tail of each verified material, once per pixel."""
    factor = np.ones(len(error))
    for code in np.unique(facet_id):
        take = (facet_id == code) & verified
        if take.sum() >= 20:
            z = abs(error[take])
            scale = max(1.5, np.percentile(z, 95))
            factor[take] = np.sqrt(1.+rise[code]*np.minimum((z/scale)**2, 1.)/(1.+(z/(2.*scale))**4))
    return factor


def stripe_signal(v, c, row):
    """Verify a previously bound stripe using the actual station normal at that exposure."""
    signal = np.zeros((len(row.j), 4))
    pos = row.j.argsort(kind="stable")
    order = row.j[pos]
    idx = np.unique(order)
    seen = []
    for j, y, boxes in material.local.native(v, c, idx):
        a, b = np.searchsorted(order, [j, j+1])
        ii = pos[a:b]
        signal[ii] = material.support.verify(y, boxes, row.uv[ii], row.n[ii], np.zeros(len(ii)))
        seen.append(j)
    require(np.array_equal(seen, idx), "missing stripe exposure")
    return signal
