"""Reread projected ring bands and check paired tips on native exposures."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ptz_geometry import field
from .ptz_inputs import cameras, digest, frames, read, require
from .ptz_pixels import blocked, people
from .ptz_report import csv_file
from .ptz_signals import finite, source_time
from rinkspace.session.ptz_experiment import save_arrays


RADII = np.linspace(.68, 1.32, 65)
ANGLES = 48


# Independent luma review of both annuli. All distances in a fit are in the
# original image, never in a stretched or dewarped crop.
BAND_COLUMNS = ("frame", "path", "reason", "sectors", "left", "right", "samples",
                "cx", "cy", "rx", "ry", "shear", "dx", "dy", "diameter_x", "diameter_y",
                "slope", "opening", "blur_x", "blur_y", "contrast", "mad", "arc_dx")
BAND_REASONS = ("measured", "coverage", "contrast", "limit", "arc_disagreement", "mask_gap")


def conic(trace):
    """Fit a projected ellipse as x = cx + a cos(t), y = cy + b sin(t) + k cos(t)."""
    mean, half = trace.mean(0), np.ptp(trace, axis=0)*.5
    if half.min() < 1.:
        return None
    x, y = ((trace-mean)/half).T
    A, B, C, D, E = np.linalg.lstsq(np.c_[x*x, 2*x*y, y*y, x, y], np.ones(len(x)), rcond=None)[0]
    Q = np.array([[A, B], [B, C]])
    if np.linalg.eigvalsh(Q)[0] <= 1.e-7:
        return None
    centre = -.5*np.linalg.solve(Q, [D, E])
    L = np.linalg.cholesky(np.linalg.inv(Q)*(1.+centre@Q@centre))*half[:, None]
    return np.r_[mean+half*centre, L[0, 0], L[1, 1], L[1, 0]]


def contour_grid(f, c, houses):
    """Enumerate independently visible inner and outer bands before consulting any fit rows."""
    paths = {p["label"]: i for i, p in enumerate(f.paths.values()) if p["kind"] == 1}
    clock = defaultdict(list)
    for house in houses:
        for first, last in (("center", "inner"), ("middle", "outer")):
            pair = [paths.get(house+":"+edge) for edge in (first, last)]
            if None in pair:
                continue
            xyz = np.vstack([f.exact(f.keys[i], np.arange(64)/64.) for i in pair])
            for start in range(0, len(c.pts), 128):
                idx = np.arange(start, min(start+128, len(c.pts)))
                q = c.project(f.core, np.repeat(idx, len(xyz)), np.tile(xyz, (len(idx), 1)))
                uv = q["uv"].reshape(len(idx), 2, 64, 2)
                valid = (q["status"].reshape(len(idx), -1) == 0).all(1)
                edge = uv[:, 1]
                x, y = edge.transpose(2, 0, 1)
                inside = (x >= 4) & (x < 1916) & (y >= 4) & (y < 1076)
                for h in np.flatnonzero(valid & (inside.sum(1) >= 32) & (np.ptp(x, axis=1) >= 180.)):
                    big = conic(edge[h])
                    if big is None or not (90 <= big[2] <= 1350 and 10 <= big[3] <= 380):
                        continue
                    small = conic(uv[h, 0])
                    if small is not None:
                        clock[int(idx[h])].append((pair[1], last == "outer", small, big))
    return clock


def band_residual(p, xy, z, ellipses, jac=False):
    """Two softened edges, independent contrasts and an affine local ice background.

    The apparent centre, axes, shear and opening are free. The directional
    blur is evaluated at the current normal, with its orientation derivatives.
    """
    from scipy.special import ndtr
    x, y = xy
    dx, dy, sx, sy, tilt, hole, bx, by = p[:8]
    u, v, a, b, _ = ellipses[0]
    left, up = (x-u)/a, (y-v)/b
    model = p[8]+p[9]*left+p[10]*up
    if jac:
        J = np.zeros((len(x), len(p)))
        J[:, 8:11] = np.c_[np.ones(len(x)), left, up]
    for i, (cx, cy, rx, ry, slope) in enumerate(ellipses):
        width, height = rx*(1.+sx+i*hole), ry*(1.+sy+i*hole)
        k = slope+tilt
        h = (x-cx-dx)/width
        t = (y-cy-dy-k*h)/height
        radius = np.hypot(h, t).clip(1.e-7)
        co, si = h/radius, t/radius
        gx, gy = (co-si*k/height)/width, si/height
        sigma = np.sqrt((bx*gx)**2+(by*gy)**2+1.e-12)
        d = (1.-radius)/sigma
        tone = ndtr(d)
        sign = 1 if i else -1
        amp = sign*p[11+i]
        model += amp*tone
        if jac:
            w = .3989422804014327*amp*np.exp(-.5*d*d)/sigma
            ax, ay = d*gx*bx*bx/sigma, d*gy*by*by/sigma
            angle = (ax*(-si-co*k/height)/width + ay*co/height)/radius
            dh, dt = co-angle*si, si+angle*co
            du = w*(dh-k/height*dt)/width
            dv = w*dt/height
            dw = du*h + w*ax*gx/width
            db = dv*t + w*gy*(ay-ax*k/width)/height
            J[:, 0] += du
            J[:, 1] += dv
            J[:, 2] += dw*rx
            J[:, 3] += db*ry
            J[:, 4] += dv*h+w*ax*gy/width
            if i:
                J[:, 5] = dw*rx+db*ry
            J[:, 6] -= w*ax*gx/bx
            J[:, 7] -= w*ay*gy/by
            J[:, 11+i] = sign*tone
    return J if jac else model-z


def band_support(outer, small, big):
    """The central spot stays in the scene. Fit only the far rim of the inner band."""
    return (.46, (big, small)) if outer else (.62, (big,))


def measure_band(image, boxes, outer, small, big, *, rim_only=False):
    """Use native pixels from the whole visible band and independently drop both tips."""
    from scipy.optimize import least_squares

    cx, cy, rx, ry, k = big
    x0 = np.arange(max(int(cx-rx*1.37), 3), min(int(cx+rx*1.37), 1917), max(2, int(rx/64)))
    y0 = np.arange(max(int(cy-1.55*ry-abs(k)-5), 3), min(int(cy+1.55*ry+abs(k)+5), 1077),
                   max(1, int(ry/24)))
    x, y = np.meshgrid(x0, y0)
    h = (x-cx)/rx
    t = (y-cy-k*h)/ry
    r = np.hypot(h, t)
    Y = image[y, x].astype(float)
    minimum, edges = band_support(outer, small, big)
    if rim_only:
        minimum = max(minimum, .78)
    mask = (r < 1.36) & (r > minimum) & (Y > 106.) & (Y < 244.)
    for x1, y1, x2, y2 in boxes:
        mask &= ~((x >= x1-2) & (y >= y1-2) & (x < x2+2) & (y < y2+2))
    rim = mask & (r > .78) & (r < 1.15)
    sector = np.floor(np.arctan2(t[rim], h[rim])*12/np.pi).astype(int) % 24
    count = int((np.bincount(sector, minlength=24) >= 6).sum())
    lo, hi = np.percentile(h[rim], [3, 97]) if rim.any() else (0., 0.)
    values = [count, lo, hi, int(mask.sum()), *big]
    if count < 15 or lo >= -.64 or hi <= .64 or mask.sum() < 230:
        return [1, *values, *np.full(11, np.nan)]

    def fit(use):
        z = Y[use]
        floor, base = np.percentile(z, [22, 78])
        amp = np.clip(base-floor, 8., 30.)
        start = np.array([0., 0., 0., 0., 0., 0., 10., 2.2, base, 0., 0., amp, .75*amp])
        high = np.array([max(50., .25*rx), 12., .18, .21, 10., .20, 45., 8., 255., 30., 30., 60., 60.])
        low = -high
        low[[6, 7, 8, 11, 12]] = [1., .65, 100., 4., 0.]
        args = ((x[use], y[use]), z, edges)
        free = np.ones(len(start), bool)
        if not outer:
            free[[5, 12]] = False
            start[~free] = 0.
        def residual(value, jac=False):
            full = start.copy()
            full[free] = value
            raw = band_residual(full, *args, jac=jac)
            return raw[:,free] if jac else raw
        result = least_squares(residual, start[free], jac=lambda p: residual(p,True),
                               bounds=(low[free], high[free]), loss="soft_l1", f_scale=3., ftol=1.e-5,
                               max_nfev=35, x_scale="jac")
        start[free] = result.x
        result.x = start
        return result

    full = fit(mask)
    p = full.x
    mad = np.median(abs(full.fun))
    reason, arc = 0, np.nan
    if p[11] <= 9. or mad >= .19*p[11]:
        reason = 2
    elif (not full.success or abs(p[0]) >= .22*rx or abs(p[1]) >= 10.
          or abs(p[2]) >= .14 or abs(p[3]) >= .16):
        reason = 3
    else:
        # Refit the central arcs from scratch. Their radius, centre, slope,
        # contrast and blur estimates do not come from the first fit.
        subset = mask & (abs(x-cx) < .83*rx)
        if subset.sum() >= 150:
            partial = fit(subset)
            if partial.success and partial.x[11] > 9. and np.median(abs(partial.fun)) < .19*partial.x[11]:
                arc = partial.x[0]
        if not np.isfinite(arc) or abs(arc-p[0]) > 12.:
            reason = 4
    return [reason, *values, p[0], p[1], 2*rx*p[2], 2*ry*p[3], *p[4:8], p[11], mad, arc]


def contour_signals(records, labels, n):
    """Keep failed reads in the ledger. Never bridge unsupported exposures."""
    records = np.asarray(records)
    require(records.ndim == 2 and records.shape[1] == len(BAND_COLUMNS), "invalid ring ledger")
    codes = records[:, :3]
    require(np.isfinite(codes).all() and (codes == np.floor(codes)).all()
            and (codes >= 0).all() and (codes < [n, len(labels), len(BAND_REASONS)]).all(),
            "invalid ring frame, path or reason")
    result = {}
    seen = set()
    for row in records:
        frame, pid, reason = row[:3].astype(int)
        key = (frame, str(labels[pid]))
        require(key not in seen, "duplicate ring measurement")
        seen.add(key)
        if reason:
            continue
        if key[1] not in result:
            result[key[1]] = np.full(n, np.nan)
        dx = row[BAND_COLUMNS.index("dx")]
        require(np.isfinite(dx), "invalid ring centre")
        result[key[1]][frame] = dx
    return result


def contour_rows(shot, q):
    """Expose only accepted coordinates as readings. Failed attempts stay in the binary ledger."""
    for row in q.get("bands", ()):
        frame, pid, reason = row[:3].astype(int)
        item = dict(shot=shot, pts=int(q["pts"][frame]), material=q["band_labels"][pid],
                    decision=BAND_REASONS[reason], sectors=int(row[3]), samples=int(row[6]))
        for key in ("dx", "dy", "diameter_x", "diameter_y", "arc_dx"):
            item[key+"_px"] = None if reason else float(row[BAND_COLUMNS.index(key)])
        yield item


def paired_tips(t, labels):
    """Keep every unflagged pair. Select them once using only the audit, not a trial."""
    pairs = defaultdict(dict)
    for j, (i, pid, axis, side) in enumerate(t[:, :4].astype(int)):
        if axis or t[j, 9] or not labels[pid].endswith(":inner"):
            continue
        pair = pairs[i, pid]
        require(side not in pair, "nonunique tip")
        pair[side] = j
    return [(i, p, ends[-1], ends[1]) for (i, p), ends in pairs.items() if -1 in ends and 1 in ends]


def crossing(y, use):
    """A single rising luma crossing between two relatively flat plateaux."""
    curve = gaussian_filter1d(y.astype(float), 1.25, axis=1)
    low, high = curve[:, :7], curve[:, -7:]
    lo, hi = np.median(low, axis=1), np.median(high, axis=1)
    z = curve-(hi+lo)[:, None]/2
    up = (z[:, :-1] <= 0) & (z[:, 1:] > 0)
    idx = up.argmax(axis=1)
    valid = (use & (hi-lo >= 7) & (hi-lo < 50) & (np.ptp(low, axis=1) < 8)
             & (np.ptp(high, axis=1) < 8) & (up.sum(axis=1) == 1) & (idx >= 7) & (idx < len(RADII)-8))
    a = np.arange(len(idx))
    fraction = -z[a, idx]/np.maximum(1e-12, z[a, idx+1]-z[a, idx])
    return np.where(valid, RADII[idx]+fraction*(RADII[1]-RADII[0]), np.nan)


def profile_grid(cam, f, pid, idx):
    """Forward-project radial samples with the original row-dependent camera."""
    p = f.paths[f.keys[pid]]
    require(p["kind"] == 1, "non-circular inner path")
    centre = np.asarray(p["parameters"][:3])
    edge = f.exact(f.keys[pid], np.arange(ANGLES)/ANGLES)
    xyz = centre+(edge[:, None, :]-centre)*RADII[None, :, None]
    q = cam.project(f.core, np.full(ANGLES*len(RADII), idx), xyz.reshape(-1, 3))
    require(not q["status"].any(), "invalid arc projection")
    return q["uv"].reshape(ANGLES, len(RADII), 2).astype(np.float32)


def measure(uv, planes, boxes, midpoint, half):
    safe = ((uv >= 4) & (uv < np.array([1916, 1076]))).all(axis=(1, 2))
    hidden = blocked(uv.reshape(-1, 2), boxes).reshape(uv.shape[:2]).any(axis=1)
    away = abs(uv[:, len(RADII)//2, 0]-midpoint) < .65*half
    usable = safe & ~hidden & away
    samples = np.stack([cv2.remap(plane, uv if not k else (uv-.5)*.5, None, cv2.INTER_LINEAR)
                        for k, plane in enumerate(planes)])
    radii = crossing(samples[0], usable)
    paired = np.mean(radii.reshape(2, -1), axis=0)
    paired = paired[np.isfinite(paired)]
    # Chroma is subsampled. Only record a contrast check, never invent a colour edge.
    colour = samples[1:]
    contrast = abs(np.median(colour[:, :, -7:], axis=2)-np.median(colour[:, :, :7], axis=2)).max(axis=0)
    return samples, usable, radii, paired, contrast


def extract(item):
    w, src, dest = item
    key = digest(Path(__file__))+digest(dest/"scores.npz")+digest(dest/"baseline_replay.npz")
    cache = dest/"arc_check.npz"
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return z["summary"]
    with np.load(dest/"scores.npz") as z, np.load(dest/"baseline_replay.npz") as b:
        t, pts, residual = z["tip_rows"], z["pts"], b["tip_du"]
    labels = [v[1] for v in read(src/"paths.json")]
    todo = defaultdict(list)
    for i, pid, l, r in paired_tips(t, labels):
        todo[i].append((pid, l, r))
    if not todo:
        return []
    cam, _, _ = cameras(w)
    require(np.array_equal(pts, cam.pts), "arc clock")
    f = field(w)
    boxes, _ = people(w, pts)
    first = min(todo)
    result, signals, support, fitted = [], [], [], []
    for j, planes, _ in frames(w, pts[first:max(todo)+1]):
        i = first+j
        for pid, l, r in todo.get(i, []):
            projected = t[[l, r], 4]+t[[l, r], 6]-residual[[l, r]]
            half = (projected[1]-projected[0])/2
            require(half > 0, "unoriented endpoints")
            dy = (residual[r]-residual[l])/2
            dg = dy + ((t[r, 7]-t[r, 6])-(t[l, 7]-t[l, 6]))/2
            uv = profile_grid(cam, f, pid, i)
            yuv, use, radii, opposite, dc = measure(uv, planes, boxes[i], projected.mean(), half)
            arc = (np.median(opposite)-1)*100 if len(opposite) >= 3 else np.nan
            result.append([i, pts[i], pid, l, r, half, dy, dg, 100*dy/half, len(opposite), arc,
                           use.sum(), ((dc >= 6) & use).sum()])
            signals.append(yuv)
            support.append(use)
            fitted.append(radii)
    require(len(result) == sum(map(len, todo.values())), "arc coverage")
    save_arrays(cache, key=key, summary=result, yuv=signals, use=support, fractions=RADII, measured=fitted)
    return np.array(result)


def check_arcs(items, out, workers):
    rows, groups = [], defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (w, src, _), summary in zip(items, pool.map(extract, items)):
            labels = [v[1] for v in read(src/"paths.json")]
            for i, pts, pid, l, r, half, dy, dg, bias, count, arc, use, colour in summary:
                k = labels[int(pid)]
                groups[k].append([dy, dg, bias, arc, use, colour])
                rows.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], path=k,
                                 pts=int(pts), time=source_time(pts, w["tb"]), left=int(l), right=int(r),
                                 projected_half_px=finite(half), level_px=finite(dy), gradient_px=finite(dg),
                                 half_change_pct=finite(bias), diameters=int(count), arc_change_pct=finite(arc),
                                 usable=int(use), colour_contrast_ge6=int(colour)))
    csv_file(out/"arcs.csv", rows)
    checks = {}
    for k, vals in sorted(groups.items()):
        y, g, bias, arc, use, colour = np.array(vals).T
        ok = np.isfinite(arc)
        checks[k] = dict(n=len(y), narrower=int(np.sum((y < 0) & (g < 0))),
            half_px=finite(np.median(y)), gradient_px=finite(np.median(g)),
            half_pct=finite(np.median(bias)), arc_n=int(ok.sum()), arc_narrower=int(np.sum(arc < 0)),
            arc_pct=finite(np.median(arc[ok])) if ok.any() else None,
            paired_half_pct=finite(np.median(bias[ok])) if ok.any() else None,
            support=int(use.sum()), colour=int(colour.sum()))
    return checks


def mirror_read(image, row):
    """Register opposite ends by brightness only, independent of fitted offset, width and tip positions."""
    cx, cy, a, b, k = row[7:12]
    half = int(min(.153*a, 86))
    grid = np.arange(-2*half, 2*half+1)
    dy = np.arange(-int(1.3*b), int(1.3*b)+1)
    x = cx+np.array([-1, 1])[:, None]*(a+grid)
    y = cy+k*(x-cx)/a
    coords = np.stack(np.broadcast_arrays(x[..., None], y[..., None]+dy), axis=-1)
    luma = cv2.remap(image, coords.reshape(-1, len(dy), 2).astype("f"), None, cv2.INTER_LINEAR)
    luma = luma.reshape(2, len(grid), len(dy))
    shifts = np.arange(-half, half+1)
    pos = 2*half+shifts
    left, right = pos-shifts[:, None], pos+shifts[:, None]
    result = []
    for height in (.8, 1.05, 1.3):
        pixels = luma[:, :, abs(dy) <= height*b]
        valid = (pixels.min(2) > 100) & (pixels.max(2) < 244)
        mean = pixels.mean(2)
        weights = (valid[0, left] & valid[1, right]).astype(float)
        count = weights.sum(1)
        weights /= np.maximum(count[:, None], 1.)

        def avg(vec):
            return np.sum(weights*vec, axis=1, keepdims=True)

        # Fit each end's local brightness gradient on precisely the common columns.
        u = shifts/half
        t = u-avg(u)
        def clean(vec):
            return vec-avg(vec)-t*avg(vec*t)/np.maximum(avg(t*t), 1.e-6)

        a0, a1 = clean(mean[0, left]), clean(mean[1, right])
        scale = np.sqrt(avg(a0*a0)*avg(a1*a1))
        score = (avg(a0*a1)/np.maximum(scale, 1.e-6))[:, 0]
        use = ((count >= 1.42*half) & (weights[:, :half//2].sum(1) > .10)
               & (weights[:, -(half//2):].sum(1) > .10) & (scale[:, 0] > .09))
        score[~use] = -1.
        i = int(score.argmax())
        good = score[i] > .65 and 0 < i < len(score)-1 and use[i-1:i+2].all()
        result.append([shifts[i] if good else np.nan, score[i], count[i]])
    values = np.array(result)
    shifts = values[:, 0]
    centre = float(np.median(shifts)) if np.isfinite(shifts).all() and np.ptp(shifts) <= 6. else None
    return centre, values


def mirror_shot(v, out):
    """Blinded read of the native image. Only consult solved displacements for scoring."""
    from .ptz_house_edges import edge_file, mask_data, occlusions
    from .ptz_ice_segments import intervals
    with np.load(edge_file(v)) as z:
        if "index_flat" not in z:
            return []
        raw, factors, index = z["original"], z["factors"], z["index_flat"]
    camera = v.camera()
    masks = mask_data(v)
    clock = raw[:, 0].astype(int)
    result = []
    with np.load(out/"replay.npz") as z:
        require(np.array_equal(z[v.name+"_pts"], camera.pts) and
                np.array_equal(z[v.name+"_contour_frame"][index], clock) and
                np.array_equal(z[v.name+"_contour_path"][index], raw[:, 1]) and
                np.array_equal(z[v.name+"_contour_before"][index], raw[:, 12:14]), "mirror replay mismatch")
        delta = z[v.name+"_contour_after"][index, 0]-raw[:, 12]
    for start, end in intervals(np.isin(np.arange(len(camera.pts)), clock)):
        for h, planes, gate in frames(v.w, camera.pts[start:end]):
            j = start+h
            ids = np.flatnonzero(clock == j)
            if not len(ids):
                continue
            boxes = occlusions(v, camera, masks, j, gate)
            image = planes[0].copy()
            for x, y, u, w in boxes or ():
                image[max(0, int(y-2)):max(0, int(w+3)), max(0, int(x-2)):max(0, int(u+3))] = 0
            for i in ids:
                centre, values = (None, np.full((3, 3), np.nan)) if boxes is None else mirror_read(image, raw[i])
                tip = factors[i, 0] if factors[i, 4] else None
                result.append(dict(programme=v.pg, shot=v.shot, mount=v.mount, pts=int(camera.pts[j]),
                    path=int(raw[i, 1]), mirror_dx=centre, trial_mirror=None if centre is None else centre+delta[i],
                    dx=raw[i, 12], trial_dx=raw[i, 12]+delta[i], tip=tip, trial_tip=None if tip is None else tip+delta[i],
                    **{label+"_"+win:float(t) if np.isfinite(t) else None
                       for win, vals in zip(("080", "105", "130"), values)
                       for label, t in zip(("shift", "score", "columns"), vals)}))
    require(len(result) == len(raw), "incomplete mirror check")
    return result
