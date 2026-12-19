"""Reread native YUV, inventory physical parts, and compare held material motion."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

from .ptz_geometry import field, on_ice
from .ptz_inputs import cameras, frames


def model_samples(c, f):
    """The row and midpoint checks are model-only, including at cut boundaries."""
    t = c.time
    times = np.c_[t, t - c.rig[37]/2, t + c.rig[37]/2, np.r_[.5*(t[:-1] + t[1:]), t[-1]]]
    pose = c.pose(f.core, times.ravel())
    data = {k: pose[k].reshape(len(t), 4, -1) for k in
            ("centre", "pan", "tilt", "log_f", "fx", "fy", "status", "rotation")}
    values = np.concatenate([data[k] for k in ("pan", "tilt", "log_f")], axis=2)
    fx = data["fx"][:, 0, 0]
    # Local small-angle equivalent in pixels. No synthetic measurement at t+1/2.
    change = (values[1:, 0] + values[:-1, 0])/2 - values[:-1, 3]
    mid = np.r_[np.linalg.norm(change * np.c_[fx[:-1], fx[:-1], np.full(len(t)-1, 960)], axis=1), np.nan]
    invalid = (data["status"][:, :, 0] != 0) | ~np.isfinite(values).all(axis=2)
    invalid |= (data["fx"][:, :, 0] <= 0) | (data["fy"][:, :, 0] <= 0) | (data["centre"][:, :, 2] <= 0)
    invalid[-1, 3] = False
    return dict(pts=c.pts, times=times, ptz=values, centre=data["centre"], fx=fx, row_fx=data["fx"][:, :, 0],
                pose_status=data["status"][:, :, 0], invalid=invalid, midpoint_px=mid, rig=c.rig)


def inside(xy, margin=0):
    return ((xy[:, 0] >= margin) & (xy[:, 0] < 1920-margin) &
            (xy[:, 1] >= margin) & (xy[:, 1] < 1080-margin))


def blocked(xy, boxes):
    mask = np.zeros(len(xy), bool)
    for x, y, r, b in boxes:
        mask |= (xy[:, 0] >= x) & (xy[:, 0] < r) & (xy[:, 1] >= y) & (xy[:, 1] < b)
    return mask


def people(w, pts):
    ans = [[] for _ in pts]
    at = np.full(len(pts), -1, np.int64)
    if w.get("mask"):
        with np.load(w["mask"]) as z:
            t, b, offsets = z["pts"], z["boxes"], z["offsets"]
        valid = np.flatnonzero((t >= pts[0]) & (t <= pts[-1]))
        for i, p in enumerate(pts):
            if not len(valid):
                break
            j = valid[np.argmin(abs(t[valid] - p))]
            if abs(t[j] - p) <= w["step"]*3:
                ans[i] = b[offsets[j]:offsets[j+1]].tolist()
                at[i] = t[j]
    return ans, at


def tips(f, c):
    """All inner house rings, both axes, full rolling-shutter projection."""
    ans = defaultdict(list)
    for pid, (key, path) in enumerate(f.paths.items()):
        if path["kind"] != 1 or not path["label"].endswith(":inner"):
            continue
        n = 32
        def at(idx, station):
            xyz = f.at(key, station % 1)[0]
            p = c.project(f.core, idx, xyz)
            p["uv"][p["status"] != 0] = np.nan
            return p["uv"]
        frames_idx = np.arange(len(c.pts))
        poly = at(np.repeat(frames_idx, n), np.tile(np.arange(n)/n, len(c.pts))).reshape(-1, n, 2)
        ok = (np.isfinite(poly).all(axis=(1, 2)) & (np.ptp(poly[:, :, 0], axis=1) > 160) &
              (np.ptp(poly[:, :, 1], axis=1) > 20))
        for ax in range(2):
            for side in (-1, 1):
                ids = np.argmax(side*poly[:, :, ax], axis=1)
                guess = poly[frames_idx, ids]
                ii = np.flatnonzero(ok & inside(guess, 14))
                if not len(ii):
                    continue
                u = ids[ii]/n
                for step in (1/n, .1/n, .01/n):
                    xx = at(np.repeat(ii, 3), (u[:, None] + [-step, 0, step]).ravel())[:, ax].reshape(-1, 3)
                    den = xx[:, 0] + xx[:, 2] - 2*xx[:, 1]
                    u += step*.5*np.clip((xx[:, 0] - xx[:, 2])/np.where(abs(den) > 1e-12, den, 1), -2, 2)
                for j, (x, y) in zip(ii, at(ii, u)):
                    if (90 if ax == 0 else 30) < x < (1829 if ax == 0 else 1889) and (
                            30 if ax == 0 else 90) < y < (1049 if ax == 0 else 989):
                        ans[j].append((pid, ax, side, x, y))
    return ans


def read_tip(image, x, y, side, w=65):
    """Two image estimators. Level crossing follows the extremum over adjacent scan lines."""
    xx, yy = round(x), round(y)
    p = image[yy-21:yy+22, xx-w:xx+w+1][:, ::side].astype(float)
    line = gaussian_filter1d(uniform_filter1d(p, 3, axis=0)[1:-1], 1.7, axis=1)
    lo, hi = np.median(line[:, :17], axis=1), np.median(line[:, -17:], axis=1)
    ok = ((hi-lo >= 7) & (hi-lo < 50) & (np.ptp(line[:, :12], axis=1) < 8) &
          (np.ptp(line[:, -12:], axis=1) < 8))
    level = width = peak = row_offset = np.nan
    if ok.sum() >= 4:
        pos = np.arange(-w, w+1)
        q = np.array([np.interp([.1, .5, .9], np.maximum.accumulate((line[j]-lo[j])/(hi[j]-lo[j])), pos)
                      for j in np.flatnonzero(ok)])
        row = np.flatnonzero(ok)-20
        keep = (np.abs(q[:, 1]) < w-16) & (abs(row) < 19) & (q[:, 2]-q[:, 0] < w*1.5)
        if keep.sum() >= 4:
            q, row = q[keep], row[keep]
            j = q[:, 1].argmax()
            neigh = abs(row-row[j]) <= 2
            if neigh.sum() >= 3:
                level = xx-x + side*np.median(q[neigh, 1])
                width = q[j, 2] - q[j, 0]
                row_offset = row[j]
    v = image[yy-4:yy+5, xx-88:xx+89].astype(float)[:, ::side].mean(axis=0)
    grad = gaussian_filter1d(v, 4., order=1)
    j = int(grad.argmax())
    left, right = np.median(v[:18]), np.median(v[-18:])
    if (19 <= j <= 157 and 7 <= right-left <= 45 and grad[j] > .12 and 118 < left < 202 and
            np.ptp(v[:18]) < 10 and np.ptp(v[-18:]) < 10):
        a, b, d = grad[j-1:j+2]
        peak = xx-x + side*(j + .5*(a-d)/(a+d-2*b) - 88)
    return level, peak, width, row_offset


def inventory(f):
    """Quadrant arcs, lane ends and intersections, board samples, paper corners, print subpaths."""
    points, labels, station, part, tangents = [], [], [], [], []
    for pid, (key, p) in enumerate(f.paths.items()):
        kind = p["kind"]
        if kind == 7:
            s = np.arange(768)/768*f.period
            code = np.zeros(len(s), int)
        elif kind == 8:
            paper = any(name in key for name in ("top_edge", "bottom_edge", "_vertical"))
            s = np.array([0., .5, 1.]) if paper else np.array([0., .5])
            code = np.array([1, 0, 2]) if paper else np.array([3, 3])
        elif kind == 1:
            s = np.arange(24)/24
            code = (s * 4).astype(int) + 4
        else:
            s = np.linspace(0, 1, 33 if kind == 0 else 12)
            code = np.zeros(len(s), int)
            code[0], code[-1] = 1, 2
            if "lane" in p["label"]:
                a, b = np.array(p["parameters"]).reshape(2, 3)[:, :2]
                for v in f.paths.values():
                    if v["kind"] == 0 and v["label"].startswith(("ice.B", "ice.C:")):
                        x, y = np.array(v["parameters"]).reshape(2, 3)[:, :2]
                        matrix = np.stack([b-a, x-y], axis=1)
                        if abs(np.linalg.det(matrix)) > 1e-8:
                            u, t = np.linalg.solve(matrix, x-a)
                            if 0 <= u <= 1 and 0 <= t <= 1:
                                s = np.r_[s, u]
                                code = np.r_[code, 8]
        value, derivative = f.at(key, s)
        points.extend(value)
        tangents.extend(derivative)
        labels.extend([pid]*len(s))
        station.extend(s)
        part.extend(code)
    return np.array(points), np.array(labels), np.array(station), np.array(part), np.array(tangents)


def project_inventory(c, f, inv):
    xyz, ids, st, part, derivative = inv
    pose = c.pose(f.core, c.time)
    for start in range(0, len(c.pts), 64):
        sl = slice(start, start + 64)
        # Conservative prefilter only. All retained coordinates use the native forward.
        ray = (xyz[None] - pose["centre"][sl, None]) @ pose["rotation"][sl].transpose(0, 2, 1)
        z = ray[:, :, 2]
        near = ((z > 0) & (abs(ray[:, :, 0])*pose["fx"][sl, None] < z*1750) &
                (abs(ray[:, :, 1])*pose["fy"][sl, None] < z*1090))
        ii, jj = np.nonzero(near)
        if not len(ii):
            continue
        ii += start
        q = c.project(f.core, ii, xyz[jj], jac=True)
        valid = (q["status"] == 0) & inside(q["uv"], -45)
        ii, jj, xy = ii[valid], jj[valid], q["uv"][valid]
        tangent = np.einsum("nij,nj->ni", q["jacobian_xyz"][valid], derivative[jj])
        normals = np.c_[-tangent[:, 1], tangent[:, 0]] / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
        for bounds in np.split(np.arange(len(ii)), np.flatnonzero(np.diff(ii)) + 1):
            if len(bounds):
                yield ii[bounds[0]], jj[bounds], xy[bounds], normals[bounds]


def profiles(y, xy, normal):
    """Closest image-independent test here is a broad peak search; never infer identity from it."""
    data = np.full((len(xy), 3), np.nan)
    ok = inside(xy, 36)
    if not ok.any():
        return data
    sampled = xy[ok, None] + normal[ok, None] * np.arange(-35, 36)[None, :, None]
    raw = cv2.remap(y, sampled.astype(np.float32), None, cv2.INTER_LINEAR).astype(np.float32)
    smoothed = cv2.GaussianBlur(raw, (7, 1), 1.4)
    diff = smoothed[:, 6:]-smoothed[:, :-6]
    amp = abs(diff)
    best = amp.argmax(axis=1)
    strength = diff[np.arange(len(best)), best]
    second = np.where(abs(np.arange(65)[None]-best[:, None]) >= 7, amp, 0).max(axis=1)
    data[ok] = np.c_[best-32, strength, second]
    return data


def stripes(u, v):
    """Scan full-height columns before consulting predicted positions. U,V are native 4:2:0."""
    x = np.arange(12, u.shape[1]-8, 24)
    us = (u[:, x-2].astype(np.float32) + u[:, x] + u[:, x+2])/3
    vs = (v[:, x-2].astype(np.float32) + v[:, x] + v[:, x+2])/3
    blue = (us >= 134) & (us-vs >= 9)
    blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)).astype(bool)
    # A fixed yellow threshold follows the trailing colour bleed in close-ups.
    # Use the half contrast of the local chroma excursion with a minimum floor.
    strength = 128-us
    floor = np.maximum(3., .45*cv2.dilate(strength, np.ones((13, 1), np.uint8)))
    yellow = (strength >= floor) & (vs-us >= 3)
    out = []
    for signal, top in [(blue, True), (yellow, False)]:
        if not top:
            signal = signal[::-1]
        row, col = np.nonzero(signal[1:-2] & signal[2:-1] & ~signal[:-3])
        y = 2*(row+1) - .5
        if not top:
            y = 1079-y
        out.append(np.c_[2*x[col]+.5, y])
    return out


def board_columns(candidates, xy, ids, station, pid, boxes, gate):
    """Interpolate each board edge at the actual image column. Reject ambiguous matches."""
    j = np.flatnonzero(ids == pid)
    if len(j) < 2 or not len(candidates):
        return np.empty((0, 6))
    p, q = xy[j[:-1]], xy[j[1:]]
    good = (np.diff(station[j]) < .01) & (abs(q[:, 0]-p[:, 0]) > .3)
    p, q = p[good], q[good]
    if not len(p):
        return np.empty((0, 6))
    x, y = candidates.T
    frac = (x[:, None]-p[:, 0])/(q-p)[:, 0]
    pred = p[:, 1]+frac*(q-p)[:, 1]
    err = np.where((frac >= 0) & (frac < 1), y[:, None]-pred, np.inf)
    k = np.argmin(abs(err), axis=1)
    err = err[np.arange(len(k)), k]
    visible = ~blocked(candidates, boxes)
    if gate:
        a, b, r, d = gate["xy_bounds"]
        visible &= ~((x >= a) & (x < r) & (y > b) & (y < d))
    group = np.floor(x/48).astype(int)
    near = visible & (abs(err) <= 48)
    counts = np.bincount(group[near], minlength=41)
    status = np.where(~visible, -1, np.where(~near, 0, np.where(counts[group] == 1, 1, 2)))
    return np.c_[x, y, np.where(np.isfinite(err), y-err, np.nan), np.where(np.isfinite(err), err, np.nan), status, group]


def chroma_check(u, x, y):
    """Independent rising U gradient. The cap can have a second, darker blue shoulder."""
    col = (x/2).astype(int)
    row = np.rint((y-.5)/2).astype(int)
    offsets = np.arange(-7, 8)
    v = u[np.clip(row[:, None]+offsets, 0, u.shape[0]-1), col[:, None]].astype(float)
    smooth = cv2.GaussianBlur(v, (3, 1), .8)
    diff = np.diff(smooth, axis=1)
    j = np.argmax(diff, axis=1)
    pos = (row+offsets[j])*2+1.5
    return np.where((diff.max(axis=1) >= 2) & (j > 0) & (j < 13), pos-y, np.nan)



def anchors(i, a, rows, fallback, boxes):
    # At most one per screen cell. Supplement sparse packets with *projected* probes.
    uv = a["uv"][rows]
    ok = (inside(uv, 22) & ~blocked(uv, boxes) &
          (np.linalg.norm(a["duv"][rows], axis=1) < 12) & ~a["gate_row"][rows])
    j = rows[ok]
    extra, xyz = fallback
    keep = inside(extra, 22) & ~blocked(extra, boxes)
    points = np.vstack([uv[ok], extra[keep]])
    world = np.vstack([a["xyz"][j], xyz[keep]])
    origin = np.r_[j, np.full(keep.sum(), -1)]
    if len(points) == 0:
        return None
    cell = (points[:, 1]//90)*20 + points[:, 0]//96
    _, choose = np.unique(cell, return_index=True)
    return i, points[choose], world[choose], origin[choose]


def motion(prev, im, anchors0, boxes, f, c, prior):
    if anchors0 is None:
        return None
    i, uv, xyz, rows = anchors0
    start = ((uv-.5)*.5).astype(np.float32).reshape(-1, 1, 2)
    opts = dict(winSize=(15, 15), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 16, .02))
    end, s, err = cv2.calcOpticalFlowPyrLK(prev, im, start, None, **opts)
    back, r, _ = cv2.calcOpticalFlowPyrLK(im, prev, end, None, **opts)
    dest = end[:, 0]*2 + .5
    fb = np.linalg.norm(back[:, 0]-start[:, 0], axis=1)*2
    good = (s[:, 0].astype(bool) & r[:, 0].astype(bool) & (err[:, 0] < 10) &
            (fb < .8) & inside(dest, 20) & ~blocked(dest, boxes))
    if not good.any():
        return None
    # Local structure tensor separates one observable normal from texture.
    ix, iy = np.round(start[good, 0]).astype(int).T
    y, x = np.mgrid[-4:5, -4:5].reshape(2, -1, 1)
    patch = prev[iy+y, ix+x].astype(float).reshape(9, 9, -1)
    g = np.stack([patch[1:-1, 2:] - patch[1:-1, :-2], patch[2:, 1:-1] - patch[:-2, 1:-1]], axis=-1)
    lam, vec = np.linalg.eigh(np.einsum("abni,abnj->nij", g, g))
    normal = vec[:, :, -1]
    normal *= np.where(normal[:, :1] < 0, -1, 1)
    textured = (lam[:, 0] > lam[:, 1]*.08) & (lam[:, 0] > 180)
    def predict(camera):
        if camera is None:
            return np.full((good.sum(), 2), np.nan)
        active = xyz[good]
        n = len(active)
        result = camera.project(f.core, np.repeat([i, i+1], n), np.tile(active, (2, 1)))
        result["uv"][result["status"] != 0] = np.nan
        return result["uv"][n:]-result["uv"][:n]
    measured = dest[good] - uv[good]
    data = np.c_[np.full(good.sum(), i), rows[good], uv[good], measured, predict(c), predict(prior),
                 fb[good], textured, normal, xyz[good]]
    return data[(lam[:, 1] > 350) & np.isfinite(data[:, 6:8]).all(axis=1)]


def inspect_shot(w, dest):
    cv2.setNumThreads(1)
    f = field(w)
    c, prior, alt = cameras(w)
    model = model_samples(c, f)
    with np.load(dest / "rows.npz") as z:
        a = {k: z[k] for k in ("frame", "path", "keep", "current", "xyz", "uv", "duv", "gate_row")}
    use = np.flatnonzero(a["keep"] & a["current"])
    idx = use[np.argsort(a["frame"][use], kind="stable")]
    indices = np.split(idx, np.searchsorted(a["frame"][idx], np.arange(1, len(c.pts))))
    support = np.zeros(len(a["frame"]), np.uint8)
    people_boxes, model["mask_pts"] = people(w, c.pts)
    ring = tips(f, c)
    old_ring = {}
    if prior:
        old_ring = {(i, pid, ax, side): (x, y)[ax] for i, vals in tips(f, prior).items()
                    for pid, ax, side, x, y in vals}
    inv = inventory(f)
    pos, ids, st, part, _ = inv
    probes = iter(project_inventory(c, f, inv))
    batch = next(probes, None)
    boards = [next(j for j, p in enumerate(f.paths.values()) if p["label"] == "board."+name)
              for name in ("top", "bottom")]
    log = defaultdict(list)
    prev = prev_anchor = None
    for i, (y, u, v), gate in frames(w, c.pts):
        bx = people_boxes[i]
        boxes = bx + w["hud"]
        rows = indices[i]
        uv = a["uv"][rows]
        support[rows] = blocked(uv, bx).astype(np.uint8) + 2*blocked(uv, w["hud"]).astype(np.uint8)
        if batch is not None and batch[0] == i:
            _, jj, xy, normals = batch
            batch = next(probes, None)
        else:
            jj, xy = np.empty(0, int), np.empty((0, 2))
            normals = np.empty((0, 2))
        label, stations = ids[jj], st[jj]
        # Compare observed and projected material by physical ID and image distance.
        live = inside(xy, 5)
        pp, loc = label[live], xy[live]
        hidden = blocked(loc, boxes)
        if gate:
            hidden |= (pp == boards[0]) & blocked(loc, [gate["xy_bounds"]])
        if len(loc):
            dist = np.full(len(loc), np.inf)
            if len(uv):
                tree = cKDTree(np.c_[uv, a["path"][rows]*1e4])
                dist = tree.query(np.c_[loc, pp*1e4], distance_upper_bound=48.)[0]
            x, b = np.rint(loc).astype(int).T
            contrast = np.ptp(np.stack([y[b, x-4], y[b, x+4], y[b-4, x], y[b+4, x]]), axis=0)
            # Sparse part inventory, not a new correspondence or a solve input.
            response = profiles(y, loc, normals[live])
            log["coverage"].append(np.c_[np.full(len(pp), i), jj[live], loc, hidden, dist, contrast,
                                          response, normals[live]].astype(np.float32))
        raw = stripes(u, v)
        for top, (cand, pid) in enumerate(zip(raw, boards)):
            data = board_columns(cand, xy, label, stations, pid, boxes, gate if top == 0 else None)
            if len(data):
                check = chroma_check(u, data[:, 0], data[:, 1])
                log["stripes"].append(np.c_[np.full(len(data), i), np.full(len(data), pid), data, check].astype(np.float32))
        for pid, ax, sign, x, b in ring.get(i, []):
            hint = bool(blocked(np.array([[x, b]]), boxes)[0])
            img, u0, v0 = (y, x, b) if ax == 0 else (y.T, b, x)
            level, peak, width, row_delta = read_tip(img, u0, v0, sign)
            spread = np.nan
            if np.isfinite(level):
                edges = [read_tip(img, u0, v0, sign, half)[0] for half in (55, 75)]
                spread = np.ptp([level, *edges])
            prev_tip = old_ring.get((i, pid, ax, sign), np.nan)
            log["tips"].append([i, pid, ax, sign, x, b, level, peak, width, hint, prev_tip, row_delta, spread])
        # Activity is a proxy from the largest in-shot person box. Never label it skate contact.
        if bx:
            x1, y1, x2, y2 = max(bx, key=lambda r: (r[2]-r[0])*(r[3]-r[1]))
            if 0 < y2 < 1075 and x2-x1 < 1000 and y2-y1 > 90:
                log["proxy"].append([i, (x1+x2)/2, y2])
        small = cv2.resize(y, (960, 540), interpolation=cv2.INTER_AREA)
        if prev is not None:
            log["repeat"].append(np.array_equal(prev, small))
            tracked = motion(prev, small, prev_anchor, boxes, f, c, prior)
            if tracked is not None and len(tracked):
                log["flow"].append(tracked.astype(np.float32))
        fallback = (xy, pos[jj])
        prev_anchor = anchors(i, a, rows, fallback, boxes)
        prev = small
    proxy = np.asarray(log["proxy"]).reshape(-1, 3)
    if len(proxy):
        args = proxy[:, 0].astype(int), proxy[:, 1:]
        xy, inv_j = on_ice(f.core, c, *args)
        scale = w["metres"]*100
        proxy = np.c_[proxy, xy, np.linalg.norm(inv_j, axis=1)*scale]
        for cam in (alt, prior):
            other = on_ice(f.core, cam, *args)[0] if cam else np.full_like(xy, np.nan)
            proxy = np.c_[proxy, np.linalg.norm(other - xy, axis=1)*scale]
    data = {key: np.concatenate(log[key]) if log[key] else np.empty((0, size))
            for key, size in (("flow", 17), ("coverage", 12), ("stripes", 9))}
    np.savez(dest / "pixels.npz", **model, **data, support=support, repeat=log["repeat"],
             proxy=proxy.reshape(-1, 9), probe_path=ids, probe_station=st, part=part,
             tips=np.asarray(log["tips"]).reshape(-1, 13))
    return dict(frames=len(c.pts), gates=len(w["gates"]), model_samples=4*len(c.pts)-1,
                invalid=int(model["invalid"].sum()), ring_probes=len(log["tips"]),
                tracked=int(len(data["flow"])), probes=int(len(data["coverage"])))
