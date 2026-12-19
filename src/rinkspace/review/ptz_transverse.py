"""Native cross sections of an ice band, the rails around a print and upright edges."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_edges as edges, ptz_rail_profiles as rails
from .ptz_inputs import frames, require, digest
from .ptz_replay import arrays
from ..session import ptz_house_fit as house, ptz_house_local as local


def strip(planes, grid):
    """Pixel-centre convention shared with the original rail measurements."""
    target = grid.reshape(-1, grid.shape[-2], 2).astype("f")
    values = [cv2.remap(p, target if i == 0 else (target-.5)*.5, None, cv2.INTER_LINEAR)
              for i, p in enumerate(planes)]
    return np.stack(values, axis=-2).reshape(*grid.shape[:-2], 3, grid.shape[-2])


def stripe_profiles(planes, boxes, obs):
    x, y = obs[:, 0], np.rint(obs[:, 1])
    ok = (x >= 8) & (x < 1912) & (y >= 29) & (y < 1051)
    if boxes is None:
        ok[:] = False
    else:
        ok &= ~edges.footprint(np.c_[x, y], np.tile([7., 28.], (len(y), 1)), boxes)
    raw = np.zeros((len(x), 3, 57), np.uint8)
    if ok.any():
        grid = np.stack(np.broadcast_arrays(x[ok, None, None]+np.arange(-6, 7, 2)[None, :, None],
                                            y[ok, None, None]+np.arange(-28, 29)), axis=-1)
        raw[ok] = np.median(strip(planes, grid), axis=1)
    return ok, raw


def surrounds(g, c, panel):
    """Place both rails on the upright passing through the middle of each paired panel sample."""
    station = np.empty(len(panel["j"]))
    for pid in np.unique(panel["path"]):
        m = panel["path"] == pid
        p = g.paths[g.keys[pid]]
        station[m] = np.interp(panel["station"][m], p["knots"], np.asarray(p["vertices"])[:, 0])
    a, b = station[::2], station[1::2]
    ds = (b-a+.5*g.period) % g.period-.5*g.period
    s = (a+.5*ds) % g.period
    j = panel["j"][::2]
    result = []
    for pid in rails.rails(g):
        xyz, t = g.at(g.keys[pid], s)
        p = c.project(g.core, j, xyz, jac=True)
        require(not p["status"].any(), "invalid upright")
        tx, ty = np.einsum("nij,nj->ni", p["jacobian_xyz"], t).T
        slope = ty/np.where(abs(tx) > .001, tx, np.nan)
        result.append(np.c_[p["uv"], slope])
    return np.c_[j, s, *result]


def co_rails(planes, boxes, loc):
    """Measure exterior and interior boundaries at the same two physical stations as the panel."""
    p = loc[:, 2:].reshape(-1, 2, 3)
    height = p[:, 1, 1]-p[:, 0, 1]
    results = np.zeros((len(p), 2, 15), "f")
    results[:, :, 0] = 1
    if boxes is None:
        return results
    for side, sign in enumerate(rails.SIGNS):
        slope = p[:, side, 2]
        centre = p[:, side, :2]+[0., 24.*sign]
        span = np.c_[np.full(len(p), 11.), 75.+8.*abs(slope)]
        safe = ((height > 60.) & (abs(slope) < .4) & (centre >= span).all(1)
                & (centre+span < [1919., 1079.]).all(1))
        use = np.flatnonzero(safe)
        if not len(use):
            continue
        ix = use[~edges.footprint(centre[use], span[use], boxes)]
        if not len(ix):
            continue
        grid = (p[ix, side, None, None, :2]+rails.X[None, :, None, None]*
                np.c_[np.ones(len(ix)), slope[ix]][:, None, None, :]
                +np.stack([rails.U*0., rails.U], axis=1)[None, None]*sign)
        raw = strip(planes, grid)
        d = rails.detector(raw, side == 0, height[ix])
        # Separate luminance transitions provide a check on the chroma definition.
        y = gaussian_filter1d(np.median(raw[:, :, 0], axis=1), 1.25, axis=1)
        grad = np.gradient(y, axis=1)
        values = []
        for h in range(2):
            score = grad*(2*h-1.)
            u = np.where(abs(rails.U-d["values"][:, h:h+1]) <= 6., score, -np.inf)
            t = u.argmax(1)
            i = np.arange(len(t))
            left, mid, right = score[i, t-1], score[i, t], score[i, t+1]
            pos = rails.U[t]+np.clip(.5*(right-left)/np.maximum(2.*mid-left-right, 1.e-6), -.5, .5)
            values.extend((pos, mid))
        results[ix, side] = np.c_[np.where(d["valid"], 0, 2), d["values"], d["spread"], d["dual"], *values]
    return results


def uprights(g, c, idx):
    """Full panel sides with known orientation. A crest or glyph stroke is not a panel side."""
    s = np.linspace(.10, .90, 17)
    paths = []
    for pid, key in enumerate(g.keys):
        p = g.paths[key]
        if p["kind"] != 8:
            continue
        name = key.split("::")[-1].split("/")[0]
        if name.endswith((".left_vertical", ".right_vertical")):
            paths.append((pid, -1. if name.endswith(".left_vertical") else 1.))
    if not paths or not len(idx):
        return np.empty((0, 7))
    xyz = np.vstack([g.exact(g.keys[pid], s) for pid, _ in paths])
    j = np.repeat(idx, len(xyz))
    q = c.project(g.core, j, np.tile(xyz, (len(idx), 1)))
    uv = q["uv"].reshape(-1, len(s), 2)
    live = (q["status"].reshape(-1, len(s)) == 0).all(1)
    ok = live & (np.ptp(uv[:, :, 1], axis=1) >= 75.) & (np.ptp(uv[:, :, 0], axis=1) < 90.)
    for dim, limit in enumerate((1920, 1080)):
        pad = (44., 7.)[dim]
        ok &= (uv[:, :, dim].min(1) >= pad) & (uv[:, :, dim].max(1) < limit-pad)
    ii = np.flatnonzero(ok)
    pid, sign = np.array(paths)[ii % len(paths)].T
    trace = uv[ii]
    direction = np.gradient(trace, axis=1)
    slope = direction[:, :, 0]/np.where(abs(direction[:, :, 1]) > .01, direction[:, :, 1], np.nan)
    return np.c_[j.reshape(-1, len(s))[ii].ravel(), np.repeat(pid, len(s)), np.repeat(sign, len(s)),
                 np.tile(s, len(ii)), trace.reshape(-1, 2), slope.ravel()]


def vertical_profiles(plane, boxes, lines):
    raw = np.zeros((len(lines), 65), np.uint8)
    valid = abs(lines[:, 6]) <= .3
    if boxes is None:
        valid[:] = False
    else:
        valid &= ~edges.footprint(lines[:, 4:6], np.tile([35., 4.], (len(lines), 1)), boxes)
    if valid.any():
        a = lines[valid]
        grid = (a[:, None, None, 4:6]+np.arange(-2, 3)[None, :, None, None]*
                np.c_[a[:, 6], np.ones(len(a))][:, None, None, :]
                +a[:, None, None, 2:3]*np.c_[np.arange(-32., 33.), np.zeros(65)][None, None])
        raw[valid] = np.median(cv2.remap(plane, grid.reshape(-1, 65, 2).astype("f"), None,
                                         cv2.INTER_LINEAR).reshape(len(a), -1, 65), axis=1)
    return valid, raw


def acquire(v, g, c, sites, parent, out):
    name = v.name+".npz"
    path = out/"native"/name
    ice = sites["ice"]
    b = ice["group"] == 2
    j, obs = ice["j"][b], ice["obs"][b]
    panel = sites.get("panel")
    idx = np.union1d(j, sites["rail"]["j"] if "rail" in sites else np.empty(0, int))
    if panel is not None:
        idx = np.union1d(idx, panel["j"])
    key = dict(code=local.source_key(acquire, stripe_profiles, co_rails, strip, surrounds, uprights,
                                     vertical_profiles, edges.occlusions, rails.detector, frames),
               previous=digest(parent/"summary.json"), camera=v.camera_sha, mask=v.w["mask_sha256"],
               source=v.w["source_sha256"], idx=idx, pts=c.pts[idx], stripe_j=j, obs=obs)
    if not path.exists():
        result = dict(**key)
        loc = (surrounds(g, c, panel) if panel is not None and len(panel["j"]) else np.empty((0, 8)))
        sides = uprights(g, c, idx)
        raw = np.zeros((len(j), 3, 57), np.uint8)
        safe = np.zeros(len(j), bool)
        readings = np.zeros((len(loc), 2, 15), "f")
        vraw, vsafe = np.zeros((len(sides), 65), np.uint8), np.zeros(len(sides), bool)
        masks = edges.mask_data(v)
        seen = []
        take = np.isin(np.arange(len(c.pts)), idx)
        for first, last in edges.intervals(take):
            for i, planes, gate in frames(v.w, c.pts[first:last]):
                t = first+i
                if not take[t]:
                    continue
                seen.append(t)
                boxes = edges.occlusions(v, c, masks, t, gate)
                m = j == t
                if m.any():
                    safe[m], raw[m] = stripe_profiles(planes, boxes, obs[m])
                m = loc[:, 0] == t
                if m.any():
                    readings[m] = co_rails(planes, boxes, loc[m])
                m = sides[:, 0] == t
                if m.any():
                    vsafe[m], vraw[m] = vertical_profiles(planes[0], boxes, sides[m])
        require(np.array_equal(seen, idx), "incomplete transverse decode")
        house.save(path, **result, loc=loc, readings=readings, raw=raw, safe=safe, sides=sides, vraw=vraw, vsafe=vsafe)
    z = arrays(path)
    require(all(np.array_equal(z[k], v0) for k, v0 in key.items()), "changed transverse capture")
    return z


def band_flanks(raw, safe):
    """Read both shoulders and the dark interval without fitting a Gaussian to the ice."""
    y = gaussian_filter1d(raw[:, 0].astype(float), 1.3, axis=1)
    x = np.arange(-28., 29.)
    lo, hi = np.median(y[:, 3:10], axis=1), np.median(y[:, -10:-3], axis=1)
    dip = .5*(lo+hi)[:, None]+(hi-lo)[:, None]*x/44.-y
    peak = dip[:, 21:36].max(1)
    level = dip-.5*peak[:, None]
    rising = (level[:, :-1] <= 0.) & (level[:, 1:] > 0.)
    falling = (level[:, :-1] > 0.) & (level[:, 1:] <= 0.)
    idx = np.arange(len(y))
    def reading(edges):
        t = edges.argmax(1)
        strength = level[idx, t+1]-level[idx, t]
        f = level[idx, t]/np.where(abs(strength) > .01, strength, 1.)
        return x[t]-f, abs(strength)
    left, fall = reading(rising)
    right, rise = reading(falling)
    width, shift = right-left, .5*(left+right)
    valid = (safe & (rising.sum(1) == 1) & (falling.sum(1) == 1) & (peak > 5.) & (abs(hi-lo) < .65*peak)
             & (fall > .4) & (rise > .4) & (left < -1.) & (right > 1.) & (width > 4.) & (width < 32.))
    return dict(valid=valid, shift=shift, left=left, right=right, width=width, contrast=peak)


def vertical_step(raw, safe):
    """Search outward from dark print to bright surrounding board, retaining competing transitions."""
    z = gaussian_filter1d(raw.astype(float), 1.5, axis=1)
    d = np.gradient(z, axis=1)
    idx = np.arange(len(z))
    t = np.arange(11, 54)
    score = d[:, t]+.055*(z[:, t+9]-z[:, t-9])
    peak = score.argmax(1)
    k = t[peak]
    left, mid, right = d[idx, k-1], d[idx, k], d[idx, k+1]
    x = k-32.+np.clip(.5*(right-left)/np.maximum(2*mid-left-right, 1.e-6), -.5, .5)
    separate = abs(t-k[:, None]) > 7
    other = np.max(np.where(separate, score, -np.inf), axis=1)
    # A narrow bright stroke can finish before the long contrast window ends.
    # Check its local outward step independently even when the long-window score is low.
    nearby = z[:, t+4]-z[:, t-4]
    rival = (separate & (d[:, t] >= .85*mid[:, None]) & (nearby > 14.)).any(1)
    contrast = z[idx, k+9]-z[idx, k-9]
    valid = safe & ~rival & (mid > 1.15) & (contrast > 14.) & (abs(x) < 20.) & (other < .85*score[idx, peak])
    return x, valid


def slope(x, y, separation, minimum=3):
    """Median of separated secants. Coordinates and error are in source pixels."""
    dx = x[:, None]-x
    m = dx >= separation
    if m.sum() < minimum:
        return None
    dy = y[:, None]-y
    return np.median(dy[m]/dx[m].reshape((-1,)+(1,)*(y.ndim-1)), axis=0)


def vertical_sites(g, c, capture):
    a = capture["sides"]
    dx, safe = vertical_step(capture["vraw"], capture["vsafe"])
    keep = np.zeros(len(a), bool)
    for i in range(0, len(a), 17):
        ix = i+np.flatnonzero(safe[i:i+17])
        if len(ix) < 9:
            continue
        y = a[ix, 5]
        if np.ptp(y) < 70.:
            continue
        m = slope(y, dx[ix], 40.)
        if m is None:
            continue
        v = dx[ix]-m*(y-np.median(y))
        live = abs(v-np.median(v)) <= 1.5
        if live.sum() >= 9 and np.ptp(y[live]) >= 70.:
            keep[ix[live]] = True
    j = a[keep, 0].astype(int)
    pid = a[keep, 1].astype(int)
    station = a[keep, 3]
    xyz = np.empty((len(j), 3))
    for k in np.unique(pid):
        m = pid == k
        xyz[m] = g.exact(g.keys[k], station[m])
    uv = a[keep, 4:6]
    obs = uv.copy()
    obs[:, 0] += dx[keep]*a[keep, 2]
    if len(j):
        check = c.project(g.core, j, xyz)
        require(not check["status"].any() and np.allclose(check["uv"], uv), "changed upright")
    return dict(j=j, path=pid, xyz=xyz, uv=uv, obs=obs, normal=np.c_[np.ones(len(j)), -a[keep, 6]],
                station=station, index=np.flatnonzero(keep))


def near_scan(v, c, capture, parent, out):
    """Recheck the immediate rail neighbourhood without requiring a clear view of the entire search window."""
    name = v.name+".npz"
    path = out/"short"/name
    key = dict(native=digest(out/"native"/name), walls=digest(parent/"summary.json"),
               code=local.source_key(near_scan, strip, edges.occlusions, frames))
    if not path.exists():
        loc = capture["loc"]
        raw = np.zeros((len(loc), 2, 3, 3, 61), np.uint8)
        seen = []
        usable = np.zeros((len(loc), 2), bool)
        idx = np.unique(loc[:, 0]).astype(int)
        masks = edges.mask_data(v)
        for first, last in edges.intervals(np.isin(np.arange(len(c.pts)), idx)):
            for i, planes, gate in frames(v.w, c.pts[first:last]):
                j = first+i
                m = np.flatnonzero(loc[:, 0] == j)
                if not len(m):
                    continue
                seen.append(j)
                boxes = edges.occlusions(v, c, masks, j, gate)
                if boxes is None:
                    continue
                for side, sign in enumerate(rails.SIGNS):
                    x, y, slope = loc[m, 2+3*side:5+3*side].T
                    centre = np.c_[x, y+14.*sign]
                    span = np.c_[np.full(len(x), 10.), 31.+8.*abs(slope)]
                    good = ((abs(slope) < .4) & (centre >= span).all(1) & (centre+span < [1918., 1078.]).all(1)
                            & ~edges.footprint(centre, span, boxes))
                    take = m[good]
                    if not len(take):
                        continue
                    grid = (np.c_[x[good], y[good]][:, None, None]+rails.X[None, :, None, None]*
                            np.c_[np.ones(len(take)), slope[good]][:, None, None, :]
                            +np.c_[np.zeros(61), np.arange(-16., 45.)*sign][None, None])
                    raw[take, side] = strip(planes, grid)
                    usable[take, side] = True
        require(np.array_equal(idx, seen), "missing short wall scan")
        house.save(path, **key, usable=usable, raw=raw)
    z = arrays(path)
    require(all(np.array_equal(z[k], val) for k, val in key.items()), "changed compact rail scan")
    return z


def colour_edges(block, side, fraction=.49):
    """Measure local shoulders. On narrow rails the end of the strip can already contain dark print."""
    a = block["raw"][:, side].astype(float)
    y, u, v = np.moveaxis(gaussian_filter1d(a, .86, axis=-1), 2, 0)
    sign = rails.SIGNS[side]
    q = sign*(u-128.-(.45 if side == 0 else .25)*(v-128.))
    n = len(q)
    flat = q.reshape(-1, 61)
    lum = y.reshape(-1, 61)
    local_max = ((flat[:, 1:-1] >= flat[:, :-2]) & (flat[:, 1:-1] > flat[:, 2:]) &
                 (flat[:, 1:-1] > (8. if not side else 5.)))
    i, peak = np.nonzero(local_max)
    peak += 1
    high = flat[i, peak]
    level = np.maximum(3., high*fraction)

    def boundary(direction):
        where = np.clip(peak[:, None]+direction*np.arange(42), 0, 60)
        below = flat[i[:, None], where] < level[:, None]
        t = np.clip(peak+direction*np.argmax(below, axis=1), 1, 59)
        h, l = flat[i, t-direction], flat[i, t]
        pos = t-direction*(level-l)/np.maximum(h-l, 1.e-6)
        flank = np.clip(t[:, None]+direction*np.arange(2, 6), 0, 60)
        return pos-16., flat[i[:, None], flank].mean(1), lum[i[:, None], flank].mean(1), below.any(1)

    start, outer, _, live0 = boundary(-1)
    end, inner, bright, live1 = boundary(1)
    length = end-start
    good = (live0 & live1 & (high-np.maximum(outer, inner) > (7. if not side else 4.5))
            & (abs(outer) < 12.) & (abs(inner) < 7.5) & (bright > 135.)
            & (start > -11.) & (start < 11.) & (end < 39.) & (length > 2.5) & (length < 36.))
    if side == 0:
        good &= (lum[i, peak] < 165.) & (bright-lum[i, peak] > 31.)
    # Merge ripples inside one connected colour strip, reject competing disconnected bands.
    best = np.zeros(n*3)
    np.maximum.at(best, i[good], high[good])
    chosen = good & (best[i] == high)
    out = np.zeros((n*3, 3))
    out[i[chosen]] = np.c_[start[chosen], end[chosen], high[chosen]]
    clash = good & ((end < out[i, 0]) | (start > out[i, 1]))
    best[i[clash]] = 0.
    p, r, amp = out.reshape(n, 3, 3).transpose(2, 0, 1)
    valid = (block["usable"][:, side] & (best.reshape(n, 3) > 0.).all(1)
             & (np.ptp(p, axis=1) < 2.6) & (np.ptp(r, axis=1) < 2.6))
    return np.c_[np.median(p, axis=1)*sign, np.median(r-p, axis=1), np.median(amp, axis=1), valid]


def vertical_midpoint(data, sites, width):
    """Half-height between inside and outside plateaus near a registered outward transition."""
    raw = data["vraw"][sites["index"]]
    sign = data["sides"][sites["index"], 2]
    p = gaussian_filter1d(raw.astype(float), 1.5, axis=1)
    u = sign*(sites["obs"][:, 0]-sites["uv"][:, 0])
    j = np.rint(u).astype(int)+32
    i = np.arange(len(j))
    inside, outside = p[i, j-width], p[i, j+width]
    level = .5*(inside+outside)
    d = p-level[:, None]
    mask = (d[:, 1:] >= 0.) & (d[:, :-1] < 0.) & (abs(np.arange(64)-j[:, None]) < width)
    t = np.argmax(mask, axis=1)
    y = t-d[i, t]/np.maximum(d[i, t+1]-d[i, t], 1.e-6)
    ok = (mask.sum(1) == 1) & (outside-inside >= 14.) & (abs(y-j) < 4.)
    return np.where(ok, sign*(y-32.-u), np.nan)
