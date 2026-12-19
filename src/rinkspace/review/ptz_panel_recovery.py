"""Pixel-level rereading of vertical print boundaries at archived source locations."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_panel_shape as panel
from .ptz_inputs import frames, require


def path_id(g, label, suffix):
    keys = [i for i, key in enumerate(g.keys) if key.split("::")[0].split("/")[-1] == label
            and key.endswith("."+suffix)]
    require(len(keys) == 1, ("ambiguous print boundary", label, suffix))
    return keys[0]


def intersect(g, c, path, j, y, branch, segment=None):
    """Intersect the projected finite curve at the measured y, optionally on one side of a closed contour."""
    key = g.keys[path]
    knots = np.array(g.paths[key]["knots"])
    lo, hi = knots[[0, -1]] if segment is None else knots[[segment, segment+1]]
    t = np.unique(np.r_[knots[(knots >= lo) & (knots <= hi)], np.linspace(lo, hi, 129)])
    xyz = g.at(key, t)[0]
    ids, rev = np.unique(j, return_inverse=True)
    q = c.project(g.core, np.repeat(ids, len(t)), np.tile(xyz, (len(ids), 1)))
    uv = q["uv"].reshape(len(ids), -1, 2)[rev]
    good = q["status"].reshape(len(ids), -1)[rev] == 0
    a, b = uv[:, :-1], uv[:, 1:]
    dx, dy = (b-a).transpose(2, 0, 1)
    frac = (y[:, None]-a[:, :, 1])/np.where(abs(dy) > 1.e-7, dy, np.nan)
    valid = (frac >= 0.) & (frac <= 1.) & good[:, :-1] & good[:, 1:]
    x = a[:, :, 0]+frac*dx
    require(branch in ("left", "right"), "unknown side of closed print")
    k = np.argmax(np.where(valid, x if branch == "right" else -x, -np.inf), axis=1)
    idx = np.arange(len(k)), k
    st = t[k]+frac[idx]*np.diff(t)[k]
    slope = dx[idx]/np.where(abs(dy[idx]) > 1.e-7, dy[idx], np.nan)
    return np.where(valid.any(1)[:, None], np.c_[x[idx], st, slope], np.nan)


def capture(v, c, j, xy):
    """Unwarped horizontal source transects. Visibility is tracked per pixel including adjacent rows."""
    raw = np.zeros((len(j), 3, 81), np.uint8)
    valid = np.zeros((len(j), 81), bool)
    masks = panel.edges.mask_data(v)
    seen = np.zeros(len(j), bool)
    for start, end in panel.edges.intervals(np.isin(np.arange(len(c.pts)), j)):
        for k, planes, gate in frames(v.w, c.pts[start:end]):
            fid = start+k
            take = np.flatnonzero(j == fid)
            if not len(take):
                continue
            require(not seen[take].any(), "repeated source exposure")
            seen[take] = True
            boxes = panel.edges.occlusions(v, c, masks, fid, gate)
            if boxes is None:
                continue
            grid = xy[take, None, :]+np.arange(-40., 41.)[:, None]*[1., 0.]
            clear = ~panel.edges.footprint(grid.reshape(-1, 2), np.array([2., 3.]), boxes).reshape(-1, 81)
            valid[take] = clear & (grid >= [2., 3.]).all(2) & (grid < [1918., 1077.]).all(2)
            samples = grid[:, None]+np.arange(-1., 2.)[:, None, None]*[0., 1.]
            raw[take] = np.median(panel.tr.strip(planes, samples), axis=1)
    require(seen.all(), "missing print exposures")
    return raw, valid


def peak(signal, expected, sense, radius, valid):
    """Separate signed peaks, with a five-pixel contrast check on both sides of each candidate."""
    x = np.arange(-40., 41.)
    smooth = gaussian_filter1d(signal.astype(float), 1., axis=1)
    slope = np.gradient(smooth, axis=1)*sense[:, None]
    safe = np.zeros_like(valid)
    safe[:, 6:-6] = np.lib.stride_tricks.sliding_window_view(valid, 13, axis=1).all(-1)
    keep = safe & (abs(x-expected[:, None]) <= radius)
    k = np.where(keep, slope, -np.inf).argmax(1).clip(6, 74)
    i = np.arange(len(k))
    left, top, right = [slope[i, k+j] for j in (-1, 0, 1)]
    other = np.where(keep & (abs(x-x[k, None]) > 6), slope, 0.).max(1)
    move = np.clip(.5*(right-left)/np.maximum(2.*top-left-right, 1.e-8), -.5, .5)
    contrast = (smooth[i, k+5]-smooth[i, k-5])*sense
    ok = keep[i, k] & (top >= left) & (top >= right)
    return np.where(ok, x[k]+move, np.nan), top, contrast, other


def read_edges(raw, safe, sides):
    """Look for a blue-to-neutral transition independently of QR modules or their signed luma edges."""
    n = len(raw)
    sign = np.where(sides == "qr_left", 1., -1.)
    y = raw[:, 0].astype(float)
    blue = raw[:, 1].astype(float)-raw[:, 2]
    zero = np.zeros(n)
    # The original UV centres the 81-pixel crop. No camera or nominal width picks either peak.
    b, bg, bc, competitor = peak(blue, zero, -sign, 28., safe)
    h, g, contrast, _ = peak(y, b, sign, 4., safe)
    strong = ((bg >= .65) & (bc >= 5.) & (g >= 1.6) & (contrast >= 13.)
              & (abs(b-h) <= 2.) & (competitor < .88*bg) & (sides != "neighbour"))
    fall, fg, dark, _ = peak(y, zero, -np.ones(n), 3., safe)
    i = np.arange(n)
    k = np.rint(np.nan_to_num(fall)).astype(int)+40
    gain = blue[i, k+5]-blue[i, k-5]
    outer = ((abs(fall) <= 2.) & (dark >= 25.) & (fg >= 3.) & (gain >= 3.) & (sides != "qr_right"))
    return b, h, strong, fall, gain, outer


def repeats(frame, y, residual, good, min_span=6., tolerance=2.):
    """Require a second height and support in an adjacent exposure. No filling of missing samples."""
    answer = np.zeros(len(frame), bool)
    for j in np.unique(frame[good]):
        ii = np.flatnonzero(good & (frame == j))
        near = np.flatnonzero(good & (abs(frame-j) == 1))
        stable = ((abs(y[ii, None]-y[ii]) >= min_span)
                  & (abs(residual[ii, None]-residual[ii]) <= tolerance))
        close = abs(residual[ii, None]-residual[near]) <= tolerance
        answer[ii] = stable.any(1) & close.any(1)
    return answer


def short_flank(raw, valid, sides, direct, colour):
    """At an independently fitted pair of lines verify the local peak on the short white margin.

    QR modules can intrude at five pixels inside the frame. On these rows check the
    luminance jump at two pixels and the longer colour transition at five pixels.
    """
    sign = np.where(sides == "qr_left", 1., -1.)
    h, gradient, _, _ = peak(raw[:, 0], direct, sign, 3., valid)
    k = np.rint(np.nan_to_num(h)).astype(int)+40
    i = np.arange(len(h))
    luma = raw[:, 0].astype(float)
    blue = raw[:, 1].astype(float)-raw[:, 2]
    jump = sign*(luma[i, k+2]-luma[i, k-2])
    saturation = sign*(blue[i, k-5]-blue[i, k+5])
    ok = ((abs(h-direct) <= 1.5) & (abs(direct-colour) <= 1.5) & (gradient >= 3.)
          & (jump >= 20.) & (saturation >= 5.) & (sides != "neighbour"))
    return h, ok


def assess(records, raw, valid):
    sides = np.array([r["feature"] for r in records])
    b, h, strong, fall, gain, outer = read_edges(raw, valid, sides)
    def col(k):
        return np.array([r.get(k, np.nan) for r in records])
    x, y, frame = col("x"), col("y"), col("frame")
    direct, chroma = col("direct"), col("chroma")
    lines = (abs(direct-chroma) <= 1.5) & np.isfinite(direct+chroma)
    support = strong & lines & (abs(x+h-direct) <= 2.) & (abs(x+b-chroma) <= 2.5)
    local, assisted = short_flank(raw, valid, sides, direct-x, chroma-x)
    assisted &= ~support & lines
    h = np.where(assisted, local, h)
    support |= assisted
    # Two physically separate printed boundaries. Compare the candidate on two camera solutions.
    dist = np.maximum(abs(x-col("outer")), abs(x-col("alt_control")))
    alt = outer & (dist <= 3.5) & (abs(x-col("projected")) > dist+3.) & (abs(col("alt_slope")) < .35)
    for group in sorted({(r["feature"], r["batch"]) for r in records}):
        sel = np.array([(r["feature"], r["batch"]) == group for r in records])
        ok = repeats(frame, y, x-col("outer"), alt & sel)
        # In some crops the other side of the QR code is outside the original 65-pixel scan.
        # Require both transitions, a separate height and a neighbouring exposure for these new rows.
        dx = x+h-col("projected")
        continuation = repeats(frame, y, dx, sel & strong & (abs(dx) < 6.) & (h > 6.)
                               & (sides == "qr_left") & ok, min_span=18., tolerance=1.5)
        for i in np.flatnonzero(sel):
            r = records[i]
            r.update(dark_x=x[i]+fall[i], blue_gain=gain[i], outer_pixel=int(outer[i]),
                     alt_repeat=int(ok[i]), double=int(lines[i]), local_pair=int(strong[i]),
                     short_flank=int(assisted[i]), luma_x=x[i]+h[i] if strong[i] or assisted[i] else np.nan,
                     blue_x=x[i]+b[i] if strong[i] and not assisted[i] else np.nan)
            r["rebind"] = int(ok[i] and not r["protected"] and (sides[i] == "neighbour" or
                              (r["prior"] == "outer_left" or (support[i] and h[i] > 6.))))
            r["confirmed"] = int(support[i])
            r["reread"] = int(not r["protected"] and abs(h[i]) > 3. and
                              (support[i] or (continuation[i] and r["rebind"] and not lines[i])))
