"""Check material identity against the original source and nearby exposures before solving PTZ."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import ptz_house_corners as corners, ptz_house_depth as depth, ptz_house_edges as edges
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, frames, read, require
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_corner_fit as trial, ptz_house_fit as house, ptz_house_local as local
from ..session import ptz_house_support as support


def packets(v, g, c):
    """Match the rows used to build the saved normal equations, including earlier ring corrections."""
    for batch, edition, a, st in house.packets(v, g, c):
        edition.core.motion_projection_threads = 1
        if batch == "current":
            pack = arrays(edges.edge_file(v))
            if "pid" in pack:
                a, st = edges.apply(pack, a, st)
        yield batch, edition, a, st


def provenance(v, batch, a):
    if batch == "archive":
        names, mat = a["material"], a["mat"]
    elif not v.automatic:
        with np.load(v.w["packet"]) as z:
            names, mat = np.unique(z["material"][a["row"]], return_inverse=True)
    else:
        names, mat = np.array(["native"]), np.zeros(len(a["row"]), int)
    locked = np.array([any(tag in name.lower() for tag in
                           ("user", "manual", "human", "confirm", "frozen", "protected", "accepted"))
                       for name in names])[mat]
    return names, mat, locked | a["fixed"] | a.get("gate_row", False) | np.isfinite(a["radius"])


def control_system(v):
    block = house.equations(v)
    P = block["P"]
    n = P.shape[0]
    anchor, ring, contour = [q[:n, :n] for q in block["H"]]
    K = 2.*anchor+ring+contour+P+sparse.eye(n)*.01
    return K.tocsr(), block["g"][:, :n].sum(axis=0), int(block["count"].sum())


def adjusted(c, B, K, b):
    x = sparse.linalg.spsolve(K.tocsc(), -b)
    require(np.isfinite(x).all(), "invalid camera update")
    return replace(c, ctrl=c.ctrl+(B@x).reshape(-1, 3))


def line_ids(g):
    return [i for i, path in enumerate(g.paths.values()) if path["layer"] == "ice" and path["kind"] in (0, 1)]


def closest(g, c, path, frame, xy):
    """Nominate a different path on the finite projected curves. Keep the runner-up distance."""
    segments = []
    for pid in line_ids(g):
        s = np.linspace(0., 1., 21 if g.paths[g.keys[pid]]["kind"] == 0 else 97)
        segments.append(np.c_[g.exact(g.keys[pid], s), s, np.full(len(s), pid)])
    table = np.vstack(segments)
    start = np.flatnonzero(np.diff(table[:, 4]) == 0)
    xyz, param, owner = table[:, :3].copy(), table[:, 3], table[:, 4].astype(int)
    result = np.full((len(xy), 4), np.inf)
    result[:, :2] = [-1., 0.]
    frames0, inverse = np.unique(frame, return_inverse=True)
    for first in range(0, len(frames0), 32):
        js = frames0[first:first+32]
        pr = c.project(g.core, np.repeat(js, len(xyz)), np.tile(xyz, (len(js), 1)))
        uv, ok = pr["uv"].reshape(len(js), -1, 2), pr["status"].reshape(len(js), -1) == 0
        for i, j in enumerate(js):
            ix = np.flatnonzero(inverse == first+i)
            low, high = xy[ix].min(0)-14., xy[ix].max(0)+14.
            a, b = uv[i, start], uv[i, start+1]
            live = start[ok[i, start] & ok[i, start+1] & (np.minimum(a, b) < high).all(1)
                         & (np.maximum(a, b) > low).all(1)]
            if not len(live):
                continue
            start_uv = uv[i, live]
            direction = uv[i, live+1]-start_uv
            d = xy[ix, None]-start_uv
            t = np.clip(np.sum(d*direction, axis=2)/np.maximum(1.e-10, np.sum(direction**2, axis=1)), 0., 1.)
            distance = np.linalg.norm(d-t[:, :, None]*direction, axis=2)
            distance[owner[live] == path[ix, None]] = np.inf
            k = distance.argmin(1)
            p = live[k]
            d0 = distance[np.arange(len(k)), k]
            u = param[p]+(param[p+1]-param[p])*t[np.arange(len(k)), k]
            distance[owner[live] == owner[p, None]] = np.inf
            sel = d0 < 12.
            result[ix[sel]] = np.c_[owner[p], u, d0, distance.min(1)][sel]
    return result


def geometry(g, c, pid, s, frame):
    xyz, t = np.empty((len(s), 3)), np.empty((len(s), 3))
    for k in np.unique(pid):
        take = pid == k
        xyz[take], t[take] = g.at(g.keys[k], s[take])
    p = c.project(g.core, frame, xyz, jac=True)
    direction = np.einsum("nij,nj->ni", p["jacobian_xyz"], t)
    return p["uv"], depth.anchors.normalize(direction), np.linalg.norm(direction, axis=1), xyz, p["status"]


def candidates(v, batch, g, c, ctrl, a, st, watch):
    ids = line_ids(g)
    ix = np.flatnonzero(depth.eligible(a, ids))
    if not len(ix):
        return None
    names, mat, locked = provenance(v, batch, a)
    path, frame, xy, s = a["path"][ix], a["frame"][ix], a["uv"][ix], st[ix]
    uv, n, speed, xyz, status = geometry(g, c, path, s, frame)
    require(not status.any(), "invalid original material projection")
    err = np.sum((xy-uv)*n, axis=1)
    requested = np.isin(a["row"][ix], watch) if batch == "current" else np.zeros(len(ix), bool)
    review = np.flatnonzero((abs(err) >= 9.) | requested)
    if not len(review):
        return None
    origin = ix[review]
    path, frame, xy, s, uv, n, speed, err = (x[review] for x in (path, frame, xy, s, uv, n, speed, err))
    rival, guess, _, other = closest(g, c, path, frame, xy).T
    rival = rival.astype(int)
    # Recompute the closest station using the actual row-dependent lens, including the same arc branch.
    j = np.flatnonzero(rival >= 0)
    alt_s = guess.copy()
    for _ in range(4):
        if not len(j):
            break
        q, nn, norm, _, state = geometry(g, c, rival[j], alt_s[j], frame[j])
        direction = nn[:, ::-1]*[-1., 1.]
        step = np.sum((xy[j]-q)*direction, axis=1)/np.maximum(norm, 1.e-9)
        ok = (state == 0) & (norm > 1.) & np.isfinite(step)
        rival[j[~ok]] = -1
        j = j[ok]
        alt_s[j] = np.clip(alt_s[j]+step[ok], np.maximum(0., guess[j]-.025), np.minimum(1., guess[j]+.025))
    alternate = np.where(rival >= 0, rival, path)
    alt_s = np.where(rival >= 0, alt_s, s)
    aq, an, av, ax, ast = geometry(g, c, alternate, alt_s, frame)
    pred = ctrl.project(g.core, frame, ax)
    base = ctrl.project(g.core, frame, xyz[review])
    near = np.linalg.norm(aq-xy, axis=1)
    near2 = np.linalg.norm(pred["uv"]-xy, axis=1)
    invalid = (rival < 0) | (ast != 0) | (pred["status"] != 0)
    near[invalid] = near2[invalid] = np.inf
    control_err = np.sum((xy-base["uv"])*n, axis=1)
    types = np.array([p["kind"] for p in g.paths.values()])
    # Filled rings have a different measurement definition from a stripe.
    board = trial.board_hits(g, c, frame, xy)
    confirm = np.zeros(len(board), bool)
    if board.any():
        confirm[board] = trial.board_hits(g, ctrl, frame[board], xy[board])
    near_duplicate = np.full(len(origin), np.inf)
    for k in np.unique(rival[rival >= 0]):
        dst = np.flatnonzero(rival == k)
        ix0 = np.flatnonzero(a["path"] == k)
        if not len(ix0):
            continue
        tree = cKDTree(np.c_[a["frame"][ix0]*1.e4, a["uv"][ix0]])
        near_duplicate[dst] = tree.query(np.c_[frame[dst]*1.e4, xy[dst]])[0]
    return dict(index=origin, row=a["row"][origin], frame=frame, pts=c.pts[frame], path=path, station=s,
                xy=xy, weight=a["weight"][origin], names=names, mat=mat[origin], locked=locked[origin],
                n=n, speed=speed, signed=err, signed_control=control_err, board=board, board_both=confirm,
                candidate=rival, target=alternate, target_s=alt_s, target_n=an, target_speed=av,
                gap=near, control_gap=near2, next=other, duplicate=near_duplicate,
                original_line=types[path] == 0, candidate_line=types[alternate] == 0, watch=requested[review])


def pool(v, out, watch):
    dest = out/(v.name+".npz")
    c = v.camera()
    key = dict(camera=v.camera_sha, field=v.w["field"], source=v.w["source_sha256"], mask=v.w["mask_sha256"],
               policy=v.settings["policy"], normal=digest(house.normal_file(v)), pts=c.pts, watch=np.asarray(watch, int),
               code=local.source_key(packets, provenance, control_system, adjusted, line_ids, closest, geometry,
                                     candidates, trial.board_hits, depth.eligible, depth.anchors.normalize))
    if not dest.exists():
        g = field(v.w)
        g.core.motion_projection_threads = 1
        K, b, count = control_system(v)
        B = house.basis(c, v.settings["step_seconds"])
        ctrl = adjusted(c, B, K, b)
        data = dict(count=count)
        for batch, edition, a, st in packets(v, g, c):
            result = candidates(v, batch, edition, c, ctrl, a, st, watch)
            if result is not None:
                data.update({batch+"_"+k:val for k, val in result.items()})
        house.save(dest, **key, **data)
    z = arrays(dest)
    require(all(np.array_equal(z[k], val) for k, val in key.items()), "changed material inputs")
    return unpack(z)


def unpack(z):
    return {b:{k[len(b)+1:]:t for k, t in z.items() if k.startswith(b+"_")}
            for b in ("current", "archive") if b+"_index" in z}


def selected(d):
    # Scan both archive editions and current machine readings. The gap only nominates a competitor.
    return np.flatnonzero(d["watch"] | d["board"] | ((d["gap"] <= 5.) & (d["control_gap"] <= 6.)))


def semantics(g, pid):
    labels = np.array([p["label"] for p in g.paths.values()])[pid]
    stripe = np.array([p["kind"] == 0 or p["label"].endswith(":centreline") for p in g.paths.values()])[pid]
    return labels, stripe


def traces(g, c, d, ii, alternative):
    """Follow both candidate curves from each measured pixel, also test a distinct stripe at the old projection."""
    pid, s, speed = [d[k][ii] for k in (("target", "target_s", "target_speed") if alternative
                                       else ("path", "station", "speed"))]
    j = d["frame"][ii]
    uv, _, _, _, _ = geometry(g, c, pid, s, j)
    labels, stripe = semantics(g, pid)
    # Zero is the exact acquisition. Neighbours test the same station, never a shifted curve or a different cut.
    shifts = np.array([0, 0, 0, 0, 0, 0, 0, -1, 1])
    offsets = np.array([0., -24., 24., -60., 60., -120., 120., 0., 0.])
    frame = (j[:, None]+shifts).ravel()
    loc = (s[:, None]+offsets/np.maximum(1., speed[:, None])).ravel()
    own = np.repeat(pid, len(shifts))
    valid = (frame >= 0) & (frame < len(c.pts)) & (loc >= 0.) & (loc <= 1.)
    frame = frame.clip(0, len(c.pts)-1)
    p, n, _, _, status = geometry(g, c, own, loc.clip(0., 1.), frame)
    valid &= (status == 0) & (np.linalg.norm(n, axis=1) > .99)
    orientation = np.zeros(len(frame))
    ring = ~np.repeat(stripe, len(shifts))
    if ring.any():
        center = np.array([a["parameters"][:3] for a in g.paths.values() if a["layer"] == "ice"
                           and a["kind"] == 1])
        circles = [i for i, a in enumerate(g.paths.values()) if a["layer"] == "ice" and a["kind"] == 1]
        cc = c.project(g.core, frame[ring], center[np.searchsorted(circles, own[ring])])
        sign = np.sign(np.sum((cc["uv"]-p[ring])*n[ring], axis=1))
        outer = np.char.endswith(np.repeat(labels, len(shifts))[ring], ":outer")
        middle = np.char.endswith(np.repeat(labels, len(shifts))[ring], ":middle")
        valid[ring] &= (cc["status"] == 0) & (outer | middle) & (sign != 0.)
        orientation[ring] = sign*np.where(outer, -1., 1.)
    pos = p+np.repeat(d["xy"][ii]-uv, len(shifts), axis=0)
    # The extra three sites sample the original path independently of the measured offset.
    if not alternative:
        ix = np.arange(len(ii))[:, None]*len(shifts)+[0, 3, 4]
        ix = ix.ravel()
        return (np.r_[frame, frame[ix]], np.vstack((pos, p[ix])), np.vstack((n, n[ix])),
                np.r_[orientation, orientation[ix]], np.r_[valid, valid[ix]])
    return frame, pos, n, orientation, valid


def observe(v, g, c, pool_data):
    blocks, out, start = [], {}, 0
    for batch, d in pool_data.items():
        ii = selected(d)
        if not len(ii):
            continue
        edition = g if batch == "current" else field(v.prior)
        edition.core.motion_projection_threads = 1
        old = traces(edition, c, d, ii, False)
        alt = traces(edition, c, d, ii, True)
        blocks.extend([old, alt])
        deep = np.zeros(len(ii), bool)
        ix = np.flatnonzero(d["board_both"][ii])
        if len(ix):
            m = ii[ix]
            test = (d["xy"][m, None]+np.array([[0., -5.], [0., 5.]])).reshape(-1, 2)
            deep[ix] = trial.board_hits(edition, c, np.repeat(d["frame"][m], 2), test).reshape(-1, 2).all(1)
        out[batch] = (ii, start, deep)
        start += len(ii)*21
    if not blocks:
        return {}
    frame, pos, n, sign, valid = [np.concatenate(x) for x in zip(*blocks)]
    require(len(frame) == start, "profile address mismatch")
    order = np.flatnonzero(valid)
    order = order[np.argsort(frame[order], kind="stable")]
    f = frame[order]
    idx = np.unique(f)
    signals = np.zeros((start, 4))
    seen = []
    for j, im, boxes in local.native(v, c, idx):
        lo, hi = np.searchsorted(f, [j, j+1])
        for first in range(lo, hi, 4000):
            ix = order[first:min(first+4000, hi)]
            signals[ix] = support.verify(im, boxes, pos[ix], n[ix], sign[ix])
        seen.append(j)
    require(np.array_equal(seen, idx), "incomplete source replay")
    evidence = {}
    for batch, (ii, start, deep) in out.items():
        end = start+len(ii)*9
        mid = end+len(ii)*3
        src = np.concatenate((signals[start:end].reshape(-1, 9, 4), signals[end:mid].reshape(-1, 3, 4),
                              signals[mid:mid+len(ii)*9].reshape(-1, 9, 4)), axis=1)
        for key, val in dict(index=ii, deep=deep, state=src[:, :, :2].sum(2).astype(np.uint8),
                             offset=np.rint(src[:, :, 2]*100.).astype(np.int16),
                             amp=np.rint(src[:, :, 3]*100.).astype(np.int16)).items():
            evidence[batch+"_"+key] = val
    return evidence


def evidence(v, out, watch):
    data = pool(v, out/"pool", watch)
    key = dict(parent=digest(out/"pool"/(v.name+".npz")),
               code=local.source_key(observe, traces, semantics, selected, support.verify, support.peaks,
                                     local.native, frames, edges.occlusions, edges.footprint))
    dest = out/"profiles"/(v.name+".npz")
    if not dest.exists():
        house.save(dest, **key, **observe(v, field(v.w), v.camera(), data))
    z = arrays(dest)
    require(all(np.array_equal(z[k], val) for k, val in key.items()), "changed material profiles")
    return data, unpack(z)


def stripe_columns(image, boxes, columns, predicted):
    """A two-flank dark band, including at the lower edge where a predicted centred strip would clip."""
    from scipy.ndimage import gaussian_filter1d
    if boxes is None or not len(columns):
        return np.empty((0, 7))
    # Fixed sensor coordinates, not a peak penalty tied to the projection.
    base = np.rint(predicted).astype(int)
    y = base[:, None]+np.arange(-67, 68)
    samples = image[y[:, :, None].clip(0, len(image)-1), columns[:, None, None]+np.arange(-9, 10)]
    profile = gaussian_filter1d(np.median(samples, axis=2), 1.7, axis=1)
    sites = np.arange(22, 113)
    rows = y[:, sites]
    inside = (rows >= 20) & (rows < len(image)-20)
    scans = []
    ix = np.arange(len(columns))
    for span in (12, 16, 19):
        l = profile[:, sites-span]-profile[:, sites]
        r = profile[:, sites+span]-profile[:, sites]
        score = np.where(inside, (l+r)*.5, -1.e3)
        peak = depth.peak(score)
        p = np.rint(peak).astype(int)
        next_peak = np.where(abs(np.arange(len(sites))-p[:, None]) > 10, score, -1.e3).max(1)
        scans.append([base+peak-45., np.minimum(l, r)[ix, p], score[ix, p], score[ix, p]-next_peak])
    pos, flank, dip, rival = np.transpose(scans, (1, 0, 2))
    real = np.median(pos, axis=0)
    clear = ~edges.footprint(np.c_[columns, real], np.array([10., 20.]), boxes)
    good = (clear & (np.ptp(pos, axis=0) < 2.5) & (flank.min(0) > 3.) & (dip.min(0) > 5.)
            & (rival.min(0) > 1.5) & (abs(real-base) < 44.) & (real > 21.) & (real < len(image)-22.)
            & (profile[ix, np.rint(real-base+67).astype(int)] > 118.))
    return np.c_[columns, predicted, real, flank.min(0), dip.min(0), np.ptp(pos, axis=0), good]


def broad(v, g, c, pairs):
    """Measure nearly horizontal midlines on the native image independently of archived picks."""
    station = np.linspace(0., 1., 1001)
    points, result = {}, []
    if not pairs:
        return np.empty((0, 10))
    seen = []
    for j, im, boxes in local.native(v, c, sorted(pairs)):
        seen.append(j)
        for pid in sorted(pairs[j]):
            if pid not in points:
                points[pid] = g.exact(g.keys[pid], station)
            p = c.project(g.core, np.full(len(station), j), points[pid])
            valid = (p["status"] == 0) & (p["uv"][:, 0] > -120.) & (p["uv"][:, 0] < im.shape[1]+120.)
            if valid.sum() < 3:
                continue
            u, y = p["uv"][valid].T
            sort = u.argsort()
            x = np.arange(25, im.shape[1]-20, 32)
            x = x[(x > u.min()+12.) & (x < u.max()-12.)]
            pred = np.interp(x, u[sort], y[sort])
            slope = np.interp(x+9, u[sort], y[sort])-np.interp(x-9, u[sort], y[sort])
            use = (pred > 0.) & (pred < im.shape[0]+20.) & (abs(slope) <= 6.)
            a = stripe_columns(im, boxes, x[use], pred[use])
            if len(a):
                s = np.interp(a[:, 0], u[sort], station[valid][sort])
                result.append(np.c_[np.full(len(a), j), np.full(len(a), pid), s, a])
    require(seen == sorted(pairs), "incomplete stripe replay")
    return np.vstack(result) if result else np.empty((0, 10))


def separate(v, out, data, labels):
    dest = out/"stripes"/(v.name+".npz")
    key = dict(parent=digest(out/"pool"/dest.name), labels=labels,
               code=local.source_key(stripe_columns, broad, separate, local.native, frames, edges.occlusions,
                                     edges.footprint, depth.peak))
    if not dest.exists():
        pairs = {}
        g, c = field(v.w), v.camera()
        g.core.motion_projection_threads = 1
        d = data.get("current")
        if d is not None:
            use = (d["watch"] | d["board"] | (d["gap"] <= 5.)) & ~d["locked"]
            use &= np.isin(semantics(g, d["path"])[0], labels)
            for j, k in zip(d["frame"][use], d["path"][use]):
                for i in range(max(0, j-1), min(j+2, len(c.pts))):
                    pairs.setdefault(i, set()).add(k)
        house.save(dest, **key, stripes=broad(v, g, c, pairs))
    z = arrays(dest)
    require(all(np.array_equal(z[k], val) for k, val in key.items()), "changed stripe evidence")
    return z["stripes"]


def companions(d, verified):
    """Evidence that a measured series cannot follow the original straight line even after a translation."""
    spread = np.zeros(len(verified), bool)
    coherent = np.zeros(len(verified), bool)
    ix = np.flatnonzero(verified & d["original_line"] & (d["gap"] <= 5.) & ~d["board"])
    if not len(ix):
        return spread, coherent
    key = np.c_[d["frame"][ix], d["path"][ix]]
    _, inv, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = inv.argsort()
    for pos in np.split(order, count.cumsum()[:-1]):
        if len(pos) < 3:
            continue
        i = ix[pos]
        # Over a short baseline a common pan/tilt error should not split a stripe into diverging branches.
        delta = d["xy"][i, None]-d["xy"][i]
        dist = np.linalg.norm(delta, axis=2)
        low, high = np.minimum(240., dist), np.abs(d["signed"][i, None]-d["signed"][i])
        other = (dist >= 32.) & (dist <= 420.) & (high > 4.+.015*low)
        spread[i] = other.any(1)
        same = d["candidate"][i, None] == d["candidate"][i]
        coherent[i] = (other & same).any(1) & ((same & (dist > 16.) & (dist < 420.)).sum(1) >= 2)
    return spread, coherent


def protect_broad(d, stripes):
    """A reliable broad centre across distant columns vetoes a change near that centre."""
    matched = np.zeros(len(d["row"]), bool)
    a = stripes[stripes[:, 9] == 1.]
    for j, pid in np.unique(a[:, :2], axis=0):
        i = np.flatnonzero((d["frame"] == j) & (d["path"] == pid) & (abs(d["n"][:, 1]) > .9))
        if not len(i):
            continue
        r = a[(a[:, 0] == j) & (a[:, 1] == pid)]
        dy = r[:, 5]-r[:, 4]
        same = abs(dy-np.median(dy)) < 3.
        if same.sum() >= 6 and np.ptp(r[same, 3]) >= 384. and same.mean() >= .65:
            matched[i] = abs(d["signed"][i]/d["n"][i, 1]-np.median(dy[same])) < 4.
    return matched


def classify(d, t, stripes):
    """Rebind centres only. A proven conflict with unresolved target is inactive in the derived system."""
    ok = t["state"] == 2
    old_side = ok[:, 1:7].sum(1)
    side = ok[:, 13:19].sum(1)
    adjacent = ok[:, 19:].sum(1)
    old_present = ok[:, 9] & ok[:, 10:12].any(1)
    verified = ok[:, 12] & (adjacent > 0)
    spread, coherent = companions(d, verified)
    broad = protect_broad(d, stripes)
    separated = ((d["gap"] <= 4.) & (d["control_gap"] <= 5.) & (abs(d["signed_control"]) >= 7.)
                 & (abs(d["signed"]) >= 8.) & ~d["board"])
    # A nearby predicted path alone never disposes of a reading. Require direct, off-centre evidence.
    continues = (side >= 3) & (side >= old_side+2) & ok[:, 15:19].any(1)
    split = spread & ((side >= 1) | (old_side <= 1))
    conflict = separated & verified & d["original_line"] & (split | continues | (old_present & (side >= 2)))
    unique = (d["next"] > d["gap"]+3.) & (d["next"] > 4.)
    # Even a bright verified ring edge cannot be used as the centre of a stripe.
    certain = (d["candidate_line"] & unique & (d["gap"] <= 3.) & (abs(t["offset"][:, 12]) <= 220)
               & (continues | (coherent & (side >= 2))) & (d["duplicate"] > 4.))
    names = d["names"][d["mat"]]
    review = np.char.find(np.char.lower(names), "review") >= 0
    paired = np.isin(names, ["review_verified_stripe", "review_stripe_pair"])
    writable = ~d["locked"] & (names != "native") & (~review | paired)
    board = d["board_both"] & t["deep"] & (abs(d["signed_control"]) >= 7.)
    reason = np.full(len(ok), "keep", dtype="U20")
    reason[separated] = "unresolved"
    reason[conflict] = "mixed"
    reason[conflict & certain] = "rebind"
    reason[broad] = "real_displacement"
    reason[board] = "off_ice"
    reason[~writable] = "protected"
    return dict(reason=reason, side=side, old_side=old_side, adjacent=adjacent, spread=spread,
                original=ok[:, 0], alternative=ok[:, 12], other_band=old_present, broad=broad)


def decisions(data, profiles, stripes):
    result = {}
    for batch, t in profiles.items():
        src = data[batch]
        ii = t["index"]
        require(np.array_equal(ii, selected(src)), "changed candidate list")
        d = {k:(a if k == "names" else a[ii]) for k, a in src.items()}
        decision = classify(d, t, stripes if batch == "current" else np.empty((0, 10)))
        result[batch] = dict(d, **decision)
    return result


CHANGES = ("mixed", "off_ice", "rebind")


def revised(a, st, c, d):
    """Return only the rows whose contribution to the saved equations has to change."""
    m = np.flatnonzero(np.isin(d["reason"], CHANGES))
    ii = d["index"][m]
    require(len(np.unique(ii)) == len(ii) and not d["locked"][m].any()
            and np.array_equal(c.pts[a["frame"][ii]], d["pts"][m])
            and all(np.array_equal(a[k][ii], d[key][m]) for k, key in
                    (("row", "row"), ("frame", "frame"), ("path", "path"), ("uv", "xy"), ("weight", "weight")))
            and np.array_equal(st[ii], d["station"][m]), "stale material decision")
    r = m[d["reason"][m] == "rebind"]
    take = d["index"][r]
    updated = depth.subset(a, take)
    updated["path"] = d["target"][r]
    if len(r):
        require((d["original_line"][r] & d["candidate_line"][r] & (d["duplicate"][r] > 4.)).all(),
                "incompatible or duplicate material")
        key = np.c_[updated["frame"]*100., updated["path"]*100., updated["uv"]]
        near = cKDTree(key).query_ball_point(key, 4., return_length=True)
        # Cap the total incoming precision, never amplify a sparse row.
        _, inv, count = np.unique(key[:, :2], axis=0, return_inverse=True, return_counts=True)
        updated["weight"] /= np.sqrt(near*np.maximum(1., count[inv]/12.))
    return ii, updated, d["target_s"][r], r


def alter(K, b, sign, rows):
    for A, y, w, target in rows:
        require(len(y) == len(target), "non-scalar material update")
        A = A[:, :len(b)]
        # The fixed-field control doubles the anchor Hessian for trust, not its data gradient.
        K = K+sign*(A.T.multiply(w*np.where(target, 1., 2.))@A)
        b = b-sign*(A.T@(w*y))
    return K.tocsr(), b


def replay(v, out, decisions0, cfg):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    K, b, _ = control_system(v)
    B = house.basis(c, v.settings["step_seconds"])
    control = adjusted(c, B, K, b)
    ledger = []
    total = 0
    for batch, edition, a, st in packets(v, g, c):
        total += len(st)
        if batch == "current":
            idx, probe, times, _ = trial.clock_probe(g, c, a, st)
        if batch not in decisions0:
            continue
        d = decisions0[batch]
        ii, update, s, r = revised(a, st, c, d)
        if len(ii):
            for sign, raw, loc in ((-1., depth.subset(a, ii), st[ii]), (1., update, s)):
                if len(loc):
                    rows = house.normal_rows(c, edition, raw, loc, B, v.settings, v.w["metres"])
                    K, b = alter(K, b, sign, rows)
        weights = d["weight"].copy()
        weights[np.isin(d["reason"], CHANGES)] = 0.
        weights[r] = update["weight"]
        labels = np.array([p["label"] for p in edition.paths.values()])
        for i in np.flatnonzero(d["watch"] | np.isin(d["reason"], CHANGES)):
            pid = d["candidate"][i]
            ledger.append(dict(name=v.name, batch=batch, pts=int(d["pts"][i]), row=int(d["row"][i]),
                               x=d["xy"][i, 0], y=d["xy"][i, 1], source=d["names"][d["mat"][i]],
                               old=labels[d["path"][i]], rival=labels[pid] if pid >= 0 else "",
                               station=d["target_s"][i] if d["reason"][i] == "rebind" else "",
                               reason=d["reason"][i], weight=d["weight"][i], revised=weights[i],
                               original_px=d["signed"][i], rival_px=d["gap"][i] if pid >= 0 else "",
                               **{k:int(d[k][i]) for k in ("watch", "spread", "old_side", "side", "adjacent",
                                                          "original", "alternative", "broad")}))
    clean = adjusted(c, B, K, b)
    before = control.project(g.core, idx, probe, times=times)
    after = clean.project(g.core, idx, probe, times=times)
    require(not (before["status"].any() or after["status"].any()), "broken camera replay")
    movement = np.linalg.norm(after["uv"]-before["uv"], axis=1)
    record = dict(name=v.name, programme=v.pg, mount=v.mount, rows=total, frames=len(c.pts),
                  midpoints=len(c.pts)-1, frame_max=movement[::2].max(), mid_max=movement[1::2].max(initial=0.),
                  **{k:sum(int((d["reason"] == k).sum()) for d in decisions0.values())
                     for k in (*CHANGES, "unresolved", "protected")})
    if ledger and any(r["reason"] in CHANGES for r in ledger):
        house.save(out/"controls"/(v.name+".npz"), pts=c.pts, camera=v.camera_sha, control=control.ctrl,
                   revised=clean.ctrl)
    # Use the same immutable native cohort even where the corresponding fitting row was removed.
    _, _, a, st = next(house.packets(v, g, c))
    z = arrays(out.parent/"depth"/"native"/(v.name+".npz"))
    require(str(z["normal"]) == digest(house.normal_file(v)) and str(z["camera"]) == v.camera_sha
            and np.array_equal(z["pts"], c.pts[z["idx"]]), "unmatched source verification")
    checks = trial.replay_points(v, g, c, a, st, z, cfg)
    pairs = {}
    if checks is not None:
        j, xyz, _, n, y, uv, groups = checks
        values = [y]
        for cam in (control, clean):
            p = cam.project(g.core, j, xyz)
            require(not p["status"].any(), "lost depth control")
            values.append(y-np.sum(n*(p["uv"]-uv), axis=1))
        for key, take in groups.items():
            if take.any():
                pairs[key] = np.stack(values, axis=1)[take]
    return record, ledger, pairs


def context(args):
    views, ref = local.view_pool(args)
    spec = args.spec.resolve().parent/"ptz_ice_depth.json"
    base = ref/"opening_joint"/"separation"
    source = base/"corners"/"result"/"verification"
    previous = read(source/"summary.json")
    inputs = read(base/"depth"/"summary.json")["inputs"]
    require(inputs["spec"] == digest(spec) and inputs["experiment"] == digest(ref/"inputs.json")
            and inputs["code"] == digest(Path(depth.__file__)) and previous["shots"] == len(views)
            and previous["key"]["fit"] == digest(Path(trial.__file__))
            and previous["key"]["house"] == digest(Path(house.__file__))
            and all(digest(source/k) == sha for k, sha in previous["hashes"].items()), "changed depth control")
    out = (base/"identity").resolve()
    require(out.parent == base and out.name == "identity", "material path")
    key = dict(experiment=inputs["experiment"], source=digest(source/"summary.json"),
               depth=digest(base/"depth"/"summary.json"), code=digest(Path(__file__)))
    return views, out, read(spec), key, corners.read_rows(source/"conflicts.csv")


def confirmed(out, key):
    meta = read(out/"summary.json")
    require(meta["key"] == key and all(digest(out/k) == v for k, v in meta["hashes"].items()),
            "material replay changed")
    return meta


def load_decisions(v, out):
    path = v.name+".npz"
    d = arrays(out/"pool"/path)
    require(str(d["camera"]) == v.camera_sha and str(d["normal"]) == digest(house.normal_file(v))
            and np.array_equal(d["pts"], v.camera().pts), "camera changed")
    return decisions(unpack(d), unpack(arrays(out/"profiles"/path)), arrays(out/"stripes"/path)["stripes"])


def audit(v, out, cfg, watch):
    data, profiles = evidence(v, out, watch)
    bands = separate(v, out, data, cfg["lines"][8:10])
    result = replay(v, out, decisions(data, profiles, bands), cfg)
    result[0].update(screened=sum(len(d["row"]) for d in data.values()),
                     traced=sum(len(d["index"]) for d in profiles.values()))
    return result


def run(args):
    views, out, cfg, key, old = context(args)
    if (out/"summary.json").exists():
        print("verified material replay", confirmed(out, key)["totals"], flush=True)
        return 0
    for k in ("pool", "profiles", "stripes", "controls"):
        (out/k).mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as executor:
        results = list(executor.map(lambda v: audit(v, out, cfg,
                                     [int(r["row"]) for r in old if r["name"] == v.name]), views))
    rows = [r for r, _, _ in results]
    ledger = [item for _, section, _ in results for item in section]
    watched = [r for r in ledger if r["watch"]]
    address = lambda r: (r["name"], int(r["row"]), int(r["pts"]))
    require(sorted(map(address, watched)) == sorted(map(address, old)), "missing audited rows")
    files = ["decisions.csv", "shots.csv", "replay.csv"]
    csv_file(out/files[0], ledger)
    csv_file(out/files[1], rows)
    comparison = []
    programmes = sorted({v.pg for v in views})
    for pg in [*programmes, "all"]:
        for mat in ("R3", "F2", "B1", "bar"):
            selected_rows = [a[mat] for r, _, a in results if (pg == "all" or r["programme"] == pg) and mat in a]
            if selected_rows:
                values = np.vstack(selected_rows)
                for label, col in zip(("working", "control", "revised"), values.T):
                    comparison.append(dict(programme=pg, material=mat, mode=label,
                                           **trial.statistics(col), above10=int((abs(col) > 10.).sum())))
    csv_file(out/files[2], comparison)
    totals = {k:sum(r[k] for r in rows) for k in ("rows", "frames", "midpoints", "screened", "traced",
                                                *CHANGES, "unresolved", "protected")}
    require(all(sum(r["reason"] == k for r in ledger) == totals[k] for k in CHANGES), "incomplete decision log")
    for r in rows:
        folders = ["pool", "profiles", "stripes"]+(["controls"] if any(r[k] for k in CHANGES) else [])
        files.extend(k+"/"+r["name"]+".npz" for k in folders)
    report = dict(key=key, hashes={k:digest(out/k) for k in files}, shots=len(views), programmes=programmes,
                  totals=totals, held_out=0, watched={k:sum(r["reason"] == k for r in watched)
                  for k in sorted({r["reason"] for r in watched})})
    save_json(out/"summary.json", report)
    print("materials", totals, "old conflicts", report["watched"], flush=True)
    return 0
