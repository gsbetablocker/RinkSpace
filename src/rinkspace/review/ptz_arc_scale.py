"""Photometry of two concentric paint boundaries, crossing ink and a separate transverse stripe."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from . import ptz_house_edges as edges, ptz_house_depth as depth, ptz_material_audit as material
from .ptz_geometry import field
from .ptz_inputs import digest, frames, require
from .ptz_replay import arrays
from ..session import ptz_house_fit as house, ptz_house_local as local


def paths(g, spec):
    names = list(p["label"] for p in g.paths.values())
    return np.asarray([[names.index(k+":"+tag) for tag in edges.BOUNDARIES[:4]] for k in spec["outer"]]), \
        names.index(spec["band"]), names.index(spec["crossing"])


def visibility(g, c, rings, band):
    """Choose exposures by projection alone. Test both sides of each house and the straight mark separately."""
    idx = np.arange(len(c.pts))
    parts = []
    for k in [*rings[:, 0], band]:
        s = np.linspace(0., 1., 129)
        xyz = g.exact(g.keys[k], s)
        p = c.project(g.core, np.repeat(idx, len(s)), np.tile(xyz, (len(idx), 1)))
        uv = p["uv"].reshape(len(idx), -1, 2)
        u, y = uv.transpose(2, 0, 1)
        keep = (p["status"].reshape(u.shape) == 0) & (u >= -28.) & (u <= 1948.) & (y >= 10.) & (y <= 1070.)
        span = np.max(np.where(keep, u, -1.e4), axis=1)-np.min(np.where(keep, u, 1.e4), axis=1)
        if k == band:
            parts.append(span >= 150.)
        else:
            ok = (span >= 80.) & (keep.sum(1) >= 2)
            resolved = (np.ptp(y, axis=1) >= 18.) & (y.min(1) >= 12.) & (y.max(1) <= 1067.)
            parts.extend((ok, ok & resolved))
    return np.column_stack(parts)


def crossing_rows(g, c, j, pid, x):
    q = g.exact(g.keys[pid], np.arange(1024)/1024.)
    pr = c.project(g.core, np.full(len(q), j), q)
    if pr["status"].any():
        return np.full((len(x), 2), np.nan)
    return edges.intersections(pr["uv"], x)[:, :, 0].T


def band_rows(g, c, j, pid, x, image, boxes):
    station = np.linspace(0., 1., 1001)
    p = c.project(g.core, np.full(len(station), j), g.exact(g.keys[pid], station))
    u, y = p["uv"].T
    ii = np.flatnonzero((p["status"] == 0) & (u > -120.) & (u < 2040.))
    if len(ii) < 3:
        return np.empty((0, 10))
    ii = ii[u[ii].argsort()]
    cols = x[(x > u[ii[0]]+12.) & (x < u[ii[-1]]-12.)]
    pred = np.interp(cols, u[ii], y[ii])
    slope = np.interp(cols+9, u[ii], y[ii])-np.interp(cols-9, u[ii], y[ii])
    m = (pred > 0.) & (pred < 1100.) & (abs(slope) <= 6.)
    a = material.stripe_columns(image, boxes, cols[m], pred[m])
    return np.c_[np.full(len(a), j), np.full(len(a), pid), np.interp(a[:, 0], u[ii], station[ii]), a]


def capture(g, c, geometry, idx, stream):
    """Preserve raw strips on an integer y grid. Orientation is always from outside toward the house."""
    rings, band, crossing = geometry
    site, profile, bands, counts, seen = [], [], [], [], []
    x = np.arange(24, 1900, 16)
    for j, image, boxes in stream:
        seen.append(j)
        if boxes is None:
            counts.append([j, -1, -1, 0, 0, 0])
            continue
        a = band_rows(g, c, j, band, x, image, boxes)
        bands.append(a)
        counts.append([j, band, -1, len(x), len(a), int(a[:, -1].sum())])
        cross = crossing_rows(g, c, j, crossing, x)
        smooth = cv2.boxFilter(image, -1, (9, 1))
        for ids in rings:
            grid = edges.edge_grid(g, c, j, ids, x)
            for side, sign in enumerate((1, -1)):
                ordered = grid[:, ::sign]
                (y0, s0), (y1, s1) = ordered[:, 0].T, ordered[:, 1].T
                width = sign*(y1-y0)
                valid = (width >= 3.) & (width <= 106.) & (np.minimum(y0, y1) >= 10.) & (np.maximum(y0, y1) <= 1069.)
                full = valid & ~edges.footprint(np.c_[x, .5*(y0+y1)], np.c_[np.full(len(x), 6.), .5*width+12.], boxes)
                counts.append([j, ids[0], side, int(np.isfinite(y0).sum()), int(valid.sum()), int(full.sum())])
                if not full.any():
                    continue
                m = np.flatnonzero(full)
                rows = np.rint(y0[m]).astype(int)[:, None]+sign*np.arange(-24, 136)
                samples = smooth[np.clip(rows, 0, 1079), x[m, None]]
                samples[(rows < 0) | (rows >= 1080)] = 0
                # The nearest inner paint is a nuisance edge even where the centre is unresolved.
                nxt = np.where(np.isfinite(ordered[:, 2, 0]), ordered[:, 2, 0], ordered[:, 6, 0])
                site.append(np.c_[np.full(len(m), j), np.full(len(m), ids[0]), np.full(len(m), side),
                                  x[m], s0[m] % 1., s1[m] % 1., y0[m], y1[m], nxt[m], cross[m]])
                profile.append(samples)
    require(np.array_equal(idx, seen), "incomplete profile clock")
    return dict(site=np.vstack(site).astype("f") if site else np.empty((0, 11), "f"),
                raw=np.vstack(profile) if profile else np.empty((0, 160), np.uint8),
                band=np.vstack(bands).astype("f") if bands else np.empty((0, 10), "f"),
                counts=np.array(counts, np.int32).reshape(-1, 6))


def scan_key():
    return local.source_key(capture, crossing_rows, band_rows, paths, visibility, material.stripe_columns,
                            edges.edge_grid, edges.intersections, edges.footprint, local.native,
                            frames, edges.occlusions)


def scan(v, spec, out):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    geometry = paths(g, spec)
    masks = visibility(g, c, *geometry[:2])
    idx = np.flatnonzero(masks[:, 0])
    if len(idx):
        path = out/"native"/(v.name+".npz")
        local.bind(path.with_suffix(".json"), dict(geometry=v.w["geometry"]["value_sha256"],
                                                   plane=None if g.marking_plane is None else g.marking_plane.tolist()))
        key = dict(code=scan_key(), camera=v.camera_sha, masks=v.w["mask_sha256"], source=v.w["source_sha256"],
                   paths=np.r_[geometry[0].ravel(), *geometry[1:]], policy=v.settings["policy"],
                   idx=idx, pts=c.pts[idx], tb=v.w["tb"])
        if not path.exists():
            house.save(path, **key, **capture(g, c, geometry, idx, local.native(v, c, idx)))
        data = arrays(path)
        require(all(np.array_equal(data[k], value) for k, value in key.items()), "changed arc profiles")
    return dict(name=v.name, pg=v.pg, mount=v.mount, frames=len(c.pts), window=len(idx),
                both=int(masks[:, 1].sum()), triple=int(masks[:, [1, 2, 4]].all(1).sum()))


def candidate(site, raw):
    """Search for a dark interval by two independent signed gradients, also scoring alternative pairings."""
    sign = 1.-2.*site[:, 2]
    width = sign*(site[:, 7]-site[:, 6])
    base = np.rint(site[:, 6])
    phase = sign*(site[:, 6]-base)
    y = gaussian_filter1d(raw.astype(float), 1.25, axis=1, mode="nearest")
    grad = np.gradient(y, axis=1)
    d = np.arange(-14, 15)
    h = 24+d
    idx = np.arange(len(raw))
    gap = np.rint(width).astype(int)
    changes = np.arange(-3, 4)
    end = gap[:, None, None]+h[None, :, None]+changes
    a = -grad[:, h, None]
    b = grad[idx[:, None, None], end]
    score = .7*np.minimum(a, b)+.3*(a+b)
    score = np.where((gap[:, None, None]+changes >= 3), score, -1.e4)
    k = np.argmax(score.reshape(len(raw), -1), axis=1)
    u, v = k//len(changes), k % len(changes)
    left = h[u]
    right = end[idx, u, v]
    strength = np.minimum(-grad[idx, left], grad[idx, right])
    rival = np.max(np.where(abs(d[None, :]-d[u, None]) > 5, score.max(2), -1.e4), axis=1)
    margin = score[idx, u, v]-rival
    outer = left-24.-phase
    inner = right-24.-phase-width
    return np.c_[outer, inner, strength, margin]


def optimize(site, raw, initial, *, crossing=True):
    """Robustly fit two free step locations with common blur, a sloping background and a crossing line.

    The next dark area is a separate step. Stop before that area's far edge.
    All displacements are expressed along the inward direction until the final conversion.
    """
    sign = 1.-2.*site[:, 2]
    width = sign*(site[:, 7]-site[:, 6])
    inner = sign*(site[:, 8]-site[:, 6])
    inner = np.where(np.isfinite(inner), inner, width+40.)
    q = sign[:, None]*(site[:, 9:11]-site[:, 6, None])
    q = np.where(np.isfinite(q), q, -1.e3)
    line = q[np.arange(len(q)), np.argmin(abs(q-.5*width[:, None]), axis=1)]
    has = (line > -14.) & (line < width+14.) & crossing
    base = np.rint(site[:, 6])
    u = np.arange(raw.shape[1])[None]-24.-(sign*(site[:, 6]-base))[:, None]
    x = (u-.5*width[:, None])/(12.+.5*width[:, None])
    b0, b1 = initial[:, 0], initial[:, 1]
    seed = (b0+b1)*.5
    near = inner+seed
    # Avoid support outside the source and below the next stripe.
    mask = (u >= (seed-13.)[:, None]) & (u <= np.minimum(near+3., width+seed+13.)[:, None]) & (raw > 0.)
    good = np.where(mask, raw, np.nan)
    floor = np.nanmin(good, axis=1)
    ceil = np.nanmax(good, axis=1)
    init = np.clip(ceil-floor, 3., 60.)
    # Coordinates: constant, background slope, amplitude, outer, inner, blur, line depth, line shift, next depth.
    p = np.c_[ceil, np.zeros(len(site)), init, b0, b1, np.clip(width*.13, 1.5, 4.),
              3.*has, np.zeros(len(site)), np.zeros(len(site))]
    low = np.array([70., -18., .01, -16., -16., .8, 0., -6., 0.])
    high = np.array([250., 18., 88., 16., 16., 8., 55., 6., 90.])
    scale = np.array([3., 2., 5., 1., 1., .8, 4., 1.5, 5.])
    c0 = 1./np.sqrt(2.*np.pi)
    # Limit work to the part of each strip present in this batch.
    stop = min(raw.shape[1], int(np.ceil(np.max(width+seed)))+40)
    u, x, mask = u[:, :stop], x[:, :stop], mask[:, :stop]
    y = raw[:, :stop].astype(float)
    sigma_cross = np.clip(.16*width+1., 1.6, 6.)[:, None]
    for step in range(10):
        offset, slope, amp, a, b, sigma, stripe, shift, dark = p.T[:, :, None]
        left = (u-a)/sigma
        right = (u-width[:, None]-b)/sigma
        dl = np.exp(-.5*left**2)*c0/sigma
        dr = np.exp(-.5*right**2)*c0/sigma
        ink = ndtr(left)-ndtr(right)
        dx = u-line[:, None]-shift
        dip = np.exp(-.5*(dx/sigma_cross)**2)*has[:, None]
        nxt = ndtr((u-near[:, None])/2.)
        residual = y-(offset+x*slope-amp*ink-stripe*dip-dark*nxt)
        J = np.stack((np.ones_like(x), x, -ink, amp*dl, -amp*dr, amp*(left*dl-right*dr),
                      -dip, -stripe*dip*dx/sigma_cross**2, -nxt), axis=2)*scale
        weight = mask/np.hypot(1., residual/1.8)
        jt = (J*weight[:, :, None]).transpose(0, 2, 1)
        h = jt@J
        rhs = (jt@residual[:, :, None])[:, :, 0]
        # Broad damping for weak nuisance components, no prior forcing either paint edge to zero.
        prior = np.array([0., .07, 0., 0., 0., .08, .03, .15, .02])
        h += np.diag(prior+.08)
        rhs -= prior*(p-np.array([0., 0., 0., 0., 0., 2., 0., 0., 0.]))/scale
        if step == 9:
            break
        delta = np.linalg.solve(h, rhs[:, :, None])[:, :, 0]
        p = np.clip(p+np.clip(delta, -2., 2.)*scale, low, high)

    sd = np.sqrt(np.maximum(0., np.linalg.inv(h)[:, [3, 4], [3, 4]]))
    err = np.nanmedian(np.where(mask, abs(residual), np.nan), axis=1)
    delta = p[:, 4]-p[:, 3]
    separation = np.minimum(abs(line+p[:, 7]-p[:, 3]), abs(line+p[:, 7]-p[:, 4]-width))
    coupled = has & (p[:, 6] >= 2.) & (separation < 2.5)
    stable = (np.max(abs(p[:, 3:5]-initial[:, :2]), axis=1) < 4.) & (np.max(abs(p[:, 3:5]), axis=1) < 13.5)
    valid = ((floor >= 95.) & (ceil <= 247.) & (ceil-floor <= 78.) & (err < 2.1) &
             (p[:, 2] >= 5.) & (p[:, 2] < 87.) & (p[:, 5] < 7.8) & (sd.max(1) < 1.8) &
             (abs(delta) < 2.2+.16*width) & (width+delta > 2.5) & stable & ~coupled &
             (mask.sum(1) >= width+12.) & (initial[:, 2] >= .45) & (initial[:, 3] > .08))
    return np.c_[p[:, 3]*sign, p[:, 4]*sign, p[:, 2], p[:, 5], err, sd.max(1),
                 has, p[:, 6], p[:, 7]*sign, coupled, valid]


def outer_only(raw, site):
    """Control with no ring-width or multi-ink model. An unrelated stronger step is allowed to win."""
    smooth = gaussian_filter1d(raw.astype(float), 1.3, axis=1)
    grad = -np.gradient(smooth, axis=1)[:, 10:39]
    pos = depth.peak(grad)
    strength = grad[np.arange(len(raw)), np.rint(pos).astype(int)]
    shift = (pos-14.)*(1.-2.*site[:, 2])+np.rint(site[:, 6])-site[:, 6]
    return np.c_[shift, strength]


def fit(z):
    chunks = []
    for start in range(0, len(z["site"]), 512):
        s = slice(start, start+512)
        site, raw = z["site"][s].astype(float), z["raw"][s]
        seed = candidate(site, raw)
        best = optimize(site, raw, seed)
        pure = best.copy()
        m = best[:, 6] > 0.
        if m.any():
            pure[m] = optimize(site[m], raw[m], seed[m], crossing=False)
        chunks.append(np.c_[seed, best, pure[:, [0, 1, 4, 10]], outer_only(raw, site)])
    return np.vstack(chunks).astype("f") if chunks else np.empty((0, 21), "f")


def plate(source, dest):
    key = dict(input=digest(source), code=local.source_key(fit, optimize, candidate, outer_only, depth.peak))
    if not dest.exists():
        house.save(dest, **key, measurements=fit(arrays(source)))
    data = arrays(dest)
    require(all(np.array_equal(data[k], value) for k, value in key.items()), "changed profile fit")
    return data["measurements"]


def broadcast(g, spec, path, target, source, settings, window, registered):
    """Reuse cameras already fitted to printed boundaries, without feeding any ice back to them."""
    from .ptz_inputs import Camera
    from . import ptz_house_corners as corners
    data = arrays(path)
    pts = data["pts"]
    require(np.array_equal(pts, corners.unused(window, settings, [])), "wrong broadcast exposure window")
    t = (pts-pts[0])*(settings["tb"][0]/settings["tb"][1])
    dt = t[1]-t[0]
    c = Camera(pts, data["rig"], data["ctrl"], t, -2*dt, dt)
    if "time" in data:
        require(np.allclose(data["time"], t) and np.isclose(data["dt"], dt) and np.isclose(data["first"], -2*dt),
                "mismatched reference clock")
    idx = np.flatnonzero(registered)
    geometry = paths(g, spec)
    key = dict(code=scan_key(), camera=digest(path), source=settings["sha256"],
               plane=np.zeros(2) if g.marking_plane is None else g.marking_plane,
               paths=np.r_[geometry[0].ravel(), *geometry[1:]], masks=window["exclude"]+settings["hud"],
               idx=idx, pts=pts[idx], tb=settings["tb"])
    if not target.exists():
        images = corners.decode(source, pts, settings["tb"], settings["duration"])
        stream = ((i, images[i], key["masks"]) for i in idx)
        house.save(target, **key, **capture(g, c, geometry, idx, stream))
    z = arrays(target)
    require(all(np.array_equal(z[k], v) for k, v in key.items()), "changed broadcast profiles")
    return c


def gaussian(raw, seed):
    """Estimate the stripe centre again, allowing variable blur and a local brightness slope."""
    u = np.arange(raw.shape[1])-raw.shape[1]//2
    mask = raw > 0.
    y = raw.astype(float)
    b = np.nanpercentile(np.where(mask, y, np.nan), 85, axis=1)
    p = np.c_[b, np.zeros(len(b)), np.clip(b-y[:, len(u)//2], 4., 60.), seed, np.full(len(b), 4.)]
    scale = np.array([3., 2., 4., 2., 2.])
    for step in range(10):
        base, tilt, depth0, shift, sigma = p.T[:, :, None]
        t = (u-shift)/sigma
        dip = np.exp(-.5*t**2)
        residual = y-(base+tilt*u/20.-depth0*dip)
        fac = -depth0*dip*t/sigma
        J = np.stack([np.ones_like(dip), np.broadcast_to(u/20., dip.shape), -dip, fac, fac*t], axis=2)*scale
        jt = (J*(mask/np.hypot(1., residual/1.5))[:, :, None]).transpose(0, 2, 1)
        if step == 9:
            break
        delta = np.linalg.solve(jt@J+.05*np.eye(5), jt@residual[:, :, None])[:, :, 0]
        p = np.clip(p+scale*np.clip(delta, -2., 2.), [90., -10., 1., -11., 1.], [250., 10., 90., 11., 17.])
    rmse = np.sqrt(np.sum(mask*residual**2, axis=1)/np.maximum(1, mask.sum(1)))
    span = np.minimum(np.max(np.where(mask, u-shift, -1.), axis=1),
                      np.max(np.where(mask, shift-u, -1.), axis=1))
    valid = ((span >= 2.5*p[:, 4]) & (p[:, 2] > 5.) & (p[:, 4] < 14.) & (rmse < 2.5) &
             (abs(p[:, 3]-seed) < 2.5) & (abs(p[:, 1]) < 9.9))
    return np.c_[p[:, 3], p[:, 2], p[:, 4], rmse, span, valid]


def stripe_fit(g, c, z, stream):
    """Retain original indices, failed checks and the competing identity at each wide-search peak."""
    band = z["band"]
    index = np.flatnonzero(band[:, 9] == 1)
    if not len(index):
        return np.empty((0, 9), "f")
    a = band[index]
    j = a[:, 0].astype(int)
    gap, rival = depth.alternatives(g, c, int(a[0, 1]), j, a[:, [3, 5]])
    seen, results = [], []
    for t, image, boxes in stream:
        seen.append(t)
        first, last = np.searchsorted(j, [t, t+1])
        if first == last:
            continue
        ix = np.arange(first, last)
        x = a[ix, 3].astype(int)
        base = np.rint(a[ix, 5]).astype(int)
        u = base[:, None]+np.arange(-32, 33)
        raw = np.median(image[u.clip(0, 1079)[:, :, None], x[:, None, None]+np.arange(-9, 10)], axis=2)
        raw[(u < 0) | (u > 1079)] = 0.
        fit0 = gaussian(raw, a[ix, 5]-base)
        fit0[:, 0] += base
        require(boxes is not None, "changed stripe mask")
        covered = edges.footprint(np.c_[x, fit0[:, 0]], np.c_[np.full(len(x), 10.), fit0[:, 2]*2.5], boxes)
        fit0[covered, -1] = 0.
        results.append(fit0)
    require(np.array_equal(seen, z["idx"]), "missing stripe exposure")
    return np.c_[index, gap, rival, np.vstack(results)].astype("f")


def stripes(g, c, source, dest, stream):
    key = dict(input=digest(source), code=local.source_key(gaussian, stripe_fit, depth.alternatives))
    if not dest.exists():
        house.save(dest, **key, measurements=stripe_fit(g, c, arrays(source), stream()))
    data = arrays(dest)
    require(all(np.array_equal(data[k], value) for k, value in key.items()), "changed stripe control")
    return data["measurements"]


def side_contrast(image, boxes, point, normal):
    """Check a historical normal at its original image address, with no search near the projected station."""
    step = np.arange(-12., 13.)
    tangent = np.array([-normal[1], normal[0]])
    grid = point+step[None, :, None]*normal+np.arange(-1., 2.)[:, None, None]*tangent
    if (grid < 0).any() or (grid >= np.array(image.shape[::-1])-1).any():
        return dict(state="clipped")
    if boxes is None or edges.footprint(point[None], np.max(abs(grid-point), axis=(0, 1))[None], boxes)[0]:
        return dict(state="masked")
    profile = np.median(cv2.remap(image, grid.astype("f"), None, cv2.INTER_LINEAR), axis=0)
    gradient = np.gradient(gaussian_filter1d(profile, 1.25))
    peak = int(gradient.argmax())
    contrast = np.median(profile[16:21])-np.median(profile[4:9])
    valid = contrast >= 4. and gradient[peak] >= .55 and abs(step[peak]) <= 3.
    return dict(state="supported" if valid else "uncertain", contrast=contrast, peak=step[peak],
                strength=gradient[peak], **{"L"+str(i):x for i, x in enumerate(profile)})
