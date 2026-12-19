"""Native checks for a discontinuity next to a curved panel. Do not bridge obscured sections."""
from __future__ import annotations

import numpy as np

from . import ptz_panel_shape as panel
from .ptz_inputs import frames, require


def chart(g, c, metres, plan, config):
    """Follow one fixed perimeter coordinate, independently of the installed print's rotation."""
    plane = panel.Plane.create(g, plan["instance"])
    station = plane.origin[0]-plan["seams_m"][config["seam"]]/metres
    u = (station-plane.origin[0])/plane.axes[0, 0]
    ends = plane.coords(np.array([[u, 0.], [u, 1.]]))
    heights = np.asarray(config["heights_m"])/metres
    require(heights.shape == (3, 3) and 0 < u < 1 and 0 < heights[2].min() < heights[2].max()
            < heights[1].min() < heights[1].max() < ends[1, 1] < ends[0, 1]
            < heights[0].min() < heights[0].max() < g.board[5], "invalid seam chart")
    h = np.r_[g.board[5], heights.ravel()]
    sz = np.vstack([np.c_[h*0+station, h], ends])
    q = panel.screen(g, c, sz, np.arange(len(c.pts)), True)
    d = np.array([1.e-5, 0.])
    axes = (panel.surface(g, sz-d)-panel.surface(g, sz+d))/2.e-5
    axes[-2:, 2] = -plane.axes[0, 1]/plane.axes[0, 0]
    derivative = np.einsum("fkij,kj->fki", q["jacobian_xyz"], axes)/metres
    uv = q["uv"]
    good = (q["status"] == 0).all(1) & (derivative[:, :, 0] > 45.).all(1)
    good &= (np.abs(derivative[:, :, 1]) < .25*derivative[:, :, 0]).all(1)
    good &= (uv.min(1) >= [36., 41.]).all(1) & (uv.max(1) < [1884., 1039.]).all(1)
    idx = np.flatnonzero(good)
    return idx, uv[idx], derivative[idx], (ends[:, 0]-station)*metres


def capture(v, g, c, plan, config):
    idx, uv, pitch, offset = chart(g, c, v.w["metres"], plan, config)
    mask = panel.edges.mask_data(v)
    safe = np.zeros((len(idx), 12), bool)
    cap = np.zeros((len(idx), 25, 3, 65), np.uint8)
    white = np.zeros((len(idx), 9, 65), np.uint8)
    edges = np.zeros((len(idx), 2, 49, 65), np.uint8)
    seen = []
    offsets = np.arange(-32., 33.)
    for first, last in panel.edges.intervals(np.isin(np.arange(len(c.pts)), idx)):
        for i, planes, gate in frames(v.w, c.pts[first:last]):
            j = first+i
            k = len(seen)
            if k == len(idx) or idx[k] != j:
                continue
            seen.append(j)
            boxes = panel.edges.occlusions(v, c, mask, j, gate)
            if boxes is None:
                continue
            extent = np.column_stack([np.full(12, 35.), np.r_[23., np.full(9, 11.), 41., 41.]])
            safe[k] = ~panel.edges.footprint(uv[k], extent, boxes)
            along = pitch[k]/pitch[k, :, :1]
            grid = uv[k, :, None]+along[:, None]*offsets[:, None]
            cap[k] = panel.tr.strip(planes, grid[0]+np.arange(-12., 13.)[:, None, None]*[0., 1.])
            white[k] = panel.tr.strip(planes, grid[1:10])[:, 0]
            # Sample the two long borders vertically at fixed horizontal offsets.
            xy = grid[-2:, 8:57, None]+offsets[:, None]*[0., 1.]
            edges[k] = panel.tr.strip(planes, xy)[:, :, 0]
    require(np.array_equal(idx, seen), "missing native seam record")
    return dict(idx=idx, pts=c.pts[idx], uv=uv, pitch=pitch, offset=offset,
                safe=safe, cap=cap, white=white, edges=edges)


def consensus(values, least):
    good = values[np.isfinite(values)]
    if len(good) >= least:
        mid = np.median(good)
        valid = abs(good-mid) <= 2.
        if valid.sum() >= max(least, .7*len(good)):
            return np.median(good[valid])
    return np.nan


def blue_step(cap, safe):
    """Require a darkening towards blue on several rows, independently in luma and chroma."""
    y = cap[:, 0].astype(float)
    blue = cap[:, 1].astype(float)-cap[:, 2]
    left, right = np.median(blue[:, 9:20], axis=1), np.median(blue[:, 45:56], axis=1)
    valid = safe & (right >= 13.) & (right-left >= 8.)
    a = panel.peak(y, valid, -np.ones(len(y)), 18, 2., 14.)
    b = panel.peak(blue, valid, np.ones(len(y)), 18, .65, 5.)
    reliable = np.isfinite(a+b) & (abs(a-b) <= 3.)
    return consensus(a[reliable], 3), int(reliable.sum())


def step_change(values, x):
    """Estimate a jump and a common local slope either side of the physical lower junction."""
    if not np.isfinite(x):
        return np.nan
    d = np.arange(len(values))-len(values)//2-x
    use = np.isfinite(values) & (abs(d) >= 4.) & (abs(d) <= 19.)
    if min(sum(use & (d < 0)), sum(use & (d > 0))) < 8:
        return np.nan
    X = np.c_[np.ones(sum(use)), d[use], d[use] > 0]
    y = values[use]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    if np.percentile(abs(X@beta-y), 85) > 1.5:
        return np.nan
    return beta[2]


def measurements(data):
    # Image motion at the cap, with a one-sided derivative at each visible run boundary.
    speed = np.full(len(data["idx"]), np.nan)
    for run in np.split(np.arange(len(speed)), np.flatnonzero(np.diff(data["idx"]) != 1)+1):
        if len(run) >= 2:
            speed[run] = np.gradient(data["uv"][run, 0, 0])
    for i, (j, pts) in enumerate(zip(data["idx"], data["pts"])):
        safe = data["safe"][i]
        cap, n = blue_step(data["cap"][i], safe[0])
        delta = panel.peak(data["white"][i], safe[1:10], np.ones(9), 18, 4., 3., valley=True)
        upper, lower, yellow = [consensus(a, 2) for a in delta.reshape(3, 3)]
        pitch = data["pitch"][i, :, 0]
        row = dict(frame=int(j), pts=int(pts), safe=int(safe.sum()), blue_rows=n,
                   x=data["uv"][i, 0, 0], px_m=pitch[0], speed=speed[i])
        for key, value, t in zip(("cap", "upper", "lower", "yellow"), (cap, upper, lower, yellow), (0, 2, 5, 8)):
            row[key+"_safe"] = int(safe[t])
            if np.isfinite(value):
                row[key] = value
                row[key+"_mm"] = value*1000./pitch[t]
        for key, other in (("cap", "lower"), ("upper", "lower"), ("lower", "yellow")):
            if key in row and other in row:
                row[other+"_"+key+"_mm"] = row[other+"_mm"]-row[key+"_mm"]
                row[other+"_"+key+"_px"] = row[other]-row[key]
        for k, name in enumerate(("top", "bottom")):
            a = data["edges"][i, k]
            y = panel.peak(a, np.full(len(a), safe[10+k]), np.full(len(a), 2*k-1), 15, 2., 15.)
            # Borders cross at slightly different stations because of the print's registered rotation.
            x = ((cap if k == 0 else lower)/pitch[k*5]+data["offset"][k])*pitch[10+k]
            jump = step_change(y, x)
            if np.isfinite(jump):
                row[name+"_jump"] = jump
        yield row


def matched(readings, panel_edges, plane, m, board_height, plan, config):
    """Extrapolate the cap-to-lower secant to print height only for a same-PTS comparison."""
    index = {(r["name"], int(r["pts"]), r["feature"]):r for r in panel_edges
             if r["panel"] == plan["instance"] and r.get("full_mm") not in ("", None)}
    drop = board_height*m-float(np.median(config["heights_m"][1]))
    require(drop > 0., "invalid secant height")
    for row in readings:
        if "lower_cap_mm" not in row:
            continue
        # Convert from the wall's vertical to a residual relative to the registered print direction.
        expect = row["lower_cap_mm"]*(-plane.axes[1, 1]*m)/drop+plane.axes[1, 0]*m*1000.
        item = {k:row[k] for k in ("name", "pg", "mount", "pts", "frame", "speed", "lower_cap_mm")}
        item["equivalent_mm"] = expect
        for name in ("left", "qr_left", "qr_right", "right"):
            hit = index.get((row["name"], row["pts"], name))
            if hit is not None:
                item[name] = float(hit["full_mm"])
                item[name+"_delta"] = item[name]-expect
        yield item


def qr_sections(pattern):
    groups = pattern[0]
    return np.r_[groups["qr_left"], groups["qr_right"]]


def chroma(v, g, c, plan, data):
    """Native chroma at the same QR cuts. Verify coordinates, mask and decoded luma before reuse."""
    plane = panel.Plane.create(g, plan["instance"])
    pattern = panel.sections(g, plane, plan["instance"], plan, v.w["metres"])
    ii, idx = qr_sections(pattern), data["idx"]
    uv, sl, _, valid = panel.geometry(g, c, pattern, idx, v.w["metres"])
    require(np.array_equal(c.pts[idx], data["pts"]), "changed QR PTS")
    mask = panel.edges.mask_data(v)
    seen = []
    values = np.zeros((len(idx), len(ii), 2, 65), np.uint8)
    for first, last in panel.edges.intervals(np.isin(np.arange(len(c.pts)), idx)):
        for i, planes, gate in frames(v.w, c.pts[first:last]):
            j, k = first+i, len(seen)
            if k == len(idx) or idx[k] != j:
                continue
            seen.append(j)
            boxes = panel.edges.occlusions(v, c, mask, j, gate)
            raw, values[k], safe = panel.sample(planes, boxes, uv[k, ii], sl[k, ii],
                                                 valid[k, ii], pattern[2][ii], len(ii))
            require(np.array_equal(raw, data["raw"][k, ii]) and np.array_equal(safe, data["safe"][k, ii]),
                    "QR luma or visibility mismatch")
    require(np.array_equal(seen, idx), "missing QR timestamps")
    return values


def colour_delta(pattern, data, values):
    """Blue to neutral (both black and white) on one side, neutral to blue on the other."""
    ii = qr_sections(pattern)
    safe = data["safe"][:, ii]
    sign = -np.tile(pattern[3][ii], len(safe))
    contrast = values[:, :, 0].astype(float)-values[:, :, 1]
    hits = panel.peak(contrast.reshape(-1, 65), safe.ravel(), sign, 18., .65, 6.)
    return hits.reshape(safe.shape)


def pairing(y, dx, dy, count=8, span=36.):
    """Compare different detectors only on the intersection of their accepted QR locations."""
    a = panel.line_fit(y, dx, dx, span, count)
    b = panel.line_fit(y, dy, dy, span, count)
    if a is None or b is None:
        return {}
    both = np.intersect1d(a, b)
    if len(both) < count or np.ptp(y[both]) < span:
        return {}
    height = np.ptp(y[both])
    u, v = panel.tr.slope(y[both], np.c_[dx[both], dy[both]], .48*height)*height
    return dict(n=len(both), height=height, first=u, second=v, diff=v-u, shift=np.median(dy[both]-dx[both]))


def sensitivity(g, c, v, plan, data, colour, widths):
    """Check the QR detector on native chroma and on symmetric horizontal integration of slow Y profiles."""
    from scipy.ndimage import uniform_filter1d

    m = v.w["metres"]
    plane = panel.Plane.create(g, plan["instance"])
    pattern = panel.sections(g, plane, plan["instance"], plan, m)
    idx, ii = data["idx"], qr_sections(pattern)
    uv, _, scale, _ = panel.geometry(g, c, pattern, idx, m)
    speed = (panel.screen(g, c, pattern[1][ii], np.minimum(len(c.pts)-1, idx+1))["uv"][:, :, 0]-
             panel.screen(g, c, pattern[1][ii], np.maximum(idx-1, 0))["uv"][:, :, 0])
    speed /= np.maximum(1, np.minimum(len(c.pts)-1, idx+1)-np.maximum(idx-1, 0))[:, None]
    safe = data["safe"][:, ii]
    sign = np.tile(pattern[3][ii], len(idx))
    pitch = np.where(safe, scale[:, ii, 0], 0.)
    raw = data["raw"][:, ii].astype(float)

    def detect(z):
        return panel.peak(z.reshape(-1, 65), safe.ravel(), sign,
                          np.clip(80.*pitch.ravel()+4., 8., 18.), 1.25, 10.).reshape(safe.shape)

    delta = detect(raw)
    widths.extend(width_check(v, c, data, pattern, uv, scale, speed, delta))
    alternate = {"chroma":colour_delta(pattern, data, colour)}
    for width in (9, 17, 25):
        alternate["box"+str(width)] = detect(uniform_filter1d(raw, width, axis=2))
    for feature in ("qr_left", "qr_right"):
        sub = np.flatnonzero(np.isin(ii, np.arange(len(pattern[1]))[pattern[0][feature]]))
        for i, j in enumerate(idx):
            if not safe[i, sub].any():
                continue
            dx = np.median(speed[i, sub])
            for mode, test in alternate.items():
                if mode != "chroma" and abs(dx) >= 5.:
                    continue
                a, b = delta[i, sub], test[i, sub]
                y = uv[i, ii[sub], 1]
                row = dict(name=v.name, pg=v.pg, mount=v.mount, pts=int(c.pts[j]), frame=int(j),
                           feature=feature, mode=mode, speed=dx, safe=int(safe[i, sub].sum()),
                           y_found=int(np.isfinite(a).sum()), test_found=int(np.isfinite(b).sum()))
                row.update(pairing(y, a, b))
                yield row


def register_side(reference, current, ratio, inject=0):
    """Fit horizontal integration and two displacements for one side, without seeing the opposite side."""
    from scipy.ndimage import uniform_filter1d

    require(reference.shape == current.shape == (17, 65) and .75 < ratio < 1.35 and abs(inject) < 16,
            "invalid adjacent QR profiles")
    t = np.arange(-32., 33.)
    sharp = np.array([np.interp(t*ratio, t, line) for line in reference])
    widths, shifts = np.arange(1, 34, 2), np.arange(-15, 16)
    src = np.stack([uniform_filter1d(sharp, w, axis=1, mode="nearest") for w in widths])
    samples = np.arange(17, 48)
    model = src[:, :, samples[None, :]-shifts[:, None]]
    target = current[:, samples-inject].astype(float)

    def normalize(x):
        y = x-x.mean(-1, keepdims=True)
        return y/np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1.)

    ncc = np.einsum("wijs,is->wij", normalize(model), normalize(target))
    score = np.stack([np.median(ncc[:, sl], axis=1) for sl in (slice(0, 7), slice(-7, None))])
    w = np.argmax(score.max(2).mean(0))
    z = score[:, w]
    u, i = np.arange(2), z.argmax(1)
    h = z[u, i]
    left = z[u, np.maximum(i-1, 0)]
    right = z[u, np.minimum(i+1, len(shifts)-1)]
    d = shifts[i]+.5*(right-left)/np.maximum(2*h-left-right, 1.e-7)
    return d, int(widths[w]), float(min(h)), bool(np.all(abs(shifts[i]) < 15) and min(h) >= .92)


def width_check(v, c, data, pattern, uv, scale, speed, delta):
    """Measure changes relative to one slow exposure. Absolute position is never inferred from frame width."""
    ii, idx = qr_sections(pattern), data["idx"]
    raw = data["raw"][:, ii].reshape(-1, 2, 17, 65)
    safe = data["safe"][:, ii].all(1)
    velocity = np.median(speed, axis=1)
    low = np.flatnonzero(safe & (abs(velocity) < 5.))
    if not len(low):
        return
    ref = low[np.argmin(abs(velocity[low]))]
    pitch = np.median(scale[:, ii, 0].reshape(-1, 2, 17), axis=2)
    t = np.linspace(.1, .9, 17)
    pre = {}
    for k in np.flatnonzero(safe):
        for side, sub in enumerate((slice(0, 17), slice(17, 34))):
            y = uv[k, ii[sub], 1]
            a = delta[k, sub]
            ix = panel.line_fit(y, a, a, 36., 8)
            if ix is not None:
                slope = panel.tr.slope(t[ix], a[ix], .48*np.ptp(t[ix]))
                if slope is not None:
                    pre[k, side] = np.median(a[ix]-(t[ix]-.5)*slope)
    for i, j in enumerate(idx):
        if i == ref or not safe[i]:
            continue
        item = dict(name=v.name, pg=v.pg, mount=v.mount, pts=int(c.pts[j]), frame=int(j),
                    reference=int(c.pts[idx[ref]]), speed=velocity[i], ref_speed=velocity[ref])
        item["min_pitch_ratio"] = min(pitch[i]/pitch[ref])
        item["max_pitch_ratio"] = max(pitch[i]/pitch[ref])
        if item["min_pitch_ratio"] < .8 or item["max_pitch_ratio"] > 1.2:
            yield dict(item, reason="scale")
            continue
        shifts, injected = [], []
        ok, tested = True, True
        for side, name in enumerate(("left", "right")):
            args = raw[ref, side], raw[i, side], pitch[ref, side]/pitch[i, side]
            d, width, score, live = register_side(*args)
            check, _, _, seen = register_side(*args, inject=6*side-3)
            item[name+"_ncc"] = score
            item[name+"_kernel"] = width
            item[name+"_shift"] = np.mean(d)
            item[name+"_tilt"] = d[1]-d[0]
            ok &= live
            tested &= seen
            shifts.append(np.mean(d))
            injected.append(np.mean(check))
        if not ok:
            yield dict(item, reason="ambiguous")
            continue
        item["profile"] = shifts[1]-shifts[0]
        if tested:
            item["injected_change"] = injected[1]-injected[0]-item["profile"]
        if all((k, side) in pre for k in (i, ref) for side in (0, 1)):
            old = [pre[i, side]-pre[ref, side]*(pitch[i, side]/pitch[ref, side]) for side in (0, 1)]
            item["gradient"] = old[1]-old[0]
        yield dict(item, reason="paired" if "gradient" in item else "profile_only")
