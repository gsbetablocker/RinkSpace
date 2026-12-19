"""Image evidence for closed ring ends and off-ice controls on the native clock."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_arc_scale as arc, ptz_house_aperture as aperture, ptz_house_edges as edges
from . import ptz_rail_profiles as rails, ptz_vertical as vertical
from .ptz_geometry import field
from .ptz_inputs import digest, frames, require
from .ptz_replay import arrays
from ..session import ptz_house_fit as house, ptz_house_local as local


def closing_profiles(image, curve, side):
    """Five vertical cuts inside the tip, two outside. Positive ink is dark, inside the closed boundary."""
    cx, cy, a, b, shear = curve
    radius = np.array([.80, .84, .88, .92, .96, 1.08, 1.15])
    x = np.rint(cx+side*a*radius).astype(int)
    u = (x-cx)/a
    y = cy+shear*u
    half = np.sqrt(np.maximum(0., 1.-u*u))*b
    h = int(np.ceil(.72*b))+12
    t = np.arange(-h, h+1)
    grid = np.stack(np.broadcast_arrays(x[:, None, None]+np.arange(-2, 3)[None, :, None],
                                        y[:, None, None]+t), axis=-1)
    if (grid < 0.).any() or (grid >= np.array(image.shape[::-1])-1.).any():
        return None
    raw = cv2.remap(image, grid.reshape(-1, len(t), 2).astype("f"), None, cv2.INTER_LINEAR)
    y0 = np.median(raw.reshape(len(x), 5, -1), axis=1)
    smooth = gaussian_filter1d(y0, 1.25, axis=1)
    d = np.gradient(smooth, axis=1)
    peaks = []
    for sign in (-1, 1):
        # Require the expected polarity without using the fitted end position or height.
        score = sign*d
        valid = abs(t-sign*half[:, None]) <= min(14., .30*b+5.)
        j = np.argmax(np.where(valid, score, -np.inf), axis=1)
        ids = np.arange(len(j))
        strength = score[ids, j]
        l, r = score[ids, j-1], score[ids, j+1]
        peak = t[j]+np.clip(.5*(r-l)/np.maximum(2.*strength-l-r, 1.e-6), -.5, .5)
        peaks.append((peak, strength))
    (top, fall), (bottom, rise) = peaks
    mid = (top+bottom)*.5
    width = bottom-top
    # Use the central sample and two outside samples even for a short isolated dip.
    inside = np.array([np.interp(m, t, row) for m, row in zip(mid, smooth)])
    flank = np.minimum(smooth[:, :5].mean(1), smooth[:, -5:].mean(1))
    return np.c_[x, y, half, top, bottom, width, mid, fall, rise, flank-inside, np.ptp(smooth, axis=1)]


def read_end(image, boxes, curve, sign):
    cx, cy, a, b, k = curve
    point = np.array([cx+sign*a, cy+sign*k])
    extent = np.array([.21*a+4., max(1.45*b+4., .72*b+14.)+abs(k)*.21])
    if (point-extent < 1.).any() or (point+extent >= np.array(image.shape[::-1])-1.).any():
        return 1, None
    if boxes is None or edges.footprint(point[None], extent[None], boxes)[0]:
        return 2, None
    profile = closing_profiles(image, curve, sign)
    if profile is None:
        return 1, None
    fits = np.full((3, 10), np.nan)
    for i, (width, gradient) in enumerate(((.20, True), (.14, True), (.20, False))):
        p = local.cap_fit(image, boxes, curve, sign, width, gradient=gradient)
        if p is None:
            break
        fits[i] = p
        if not p[-1]:
            break
    return 3, (profile, fits)


def capture_ends(v, spec, parent, target):
    path = parent/"native"/(v.name+".npz")
    key = dict(source=digest(path), binding=digest(path.with_suffix(".json")), camera=v.camera_sha,
               code=local.source_key(closing_profiles, read_end, capture_ends, local.cap_fit, aperture.projected,
                                     aperture.conic, local.native, edges.occlusions))
    if not target.exists():
        data = arrays(path)
        c, g = v.camera(), field(v.w)
        g.core.motion_projection_threads = 1
        ids = arc.paths(g, spec)[0][0, :2]
        require(np.array_equal(c.pts[data["idx"]], data["pts"]) and np.array_equal(ids, data["paths"][:2]),
                "unmatched arc frames")
        shapes = {}
        for j, traces in aperture.projected(g, c, data["idx"], ids):
            for h, trace in enumerate(traces):
                curve = aperture.conic(trace)
                if curve is not None and curve[2] >= 95 and curve[3] >= 7.:
                    shapes.setdefault(j, []).append((h, curve))
        index = np.array(sorted(shapes), int)
        records, profiles, fits = [], [], []
        for j, image, boxes in local.native(v, c, index):
            # Complement only the contrast of the inner boundary. Keep gradients in native pixel units.
            reverse = np.clip(360-image.astype(np.int16), 0, 255).astype(np.uint8)
            for h, curve in shapes[j]:
                for sign in (-1, 1):
                    state, result = read_end(reverse if h else image, boxes, curve, sign)
                    records.append([j, h, sign, *curve, state, len(profiles) if result else -1])
                    if result:
                        profiles.append(result[0])
                        fits.append(result[1])
        a = np.array(records).reshape(-1, 10)
        require(np.array_equal(np.unique(a[:, 0]), index), "lost closure frame")
        house.save(target, **key, cuts=a, pts=c.pts[a[:, 0].astype(int)], profiles=np.array(profiles, "f").reshape(-1, 7, 11),
                   fits=np.array(fits, "f").reshape(-1, 3, 10))
    bundle = arrays(target)
    require(all(np.array_equal(bundle[k], val) for k, val in key.items()), "changed tip sources")
    return bundle


def mural_paths(g):
    """Pairs of full panel edges in the scene, excluding text strokes."""
    result = []
    for top in g.keys:
        if not top.endswith(".top_edge"):
            continue
        bottom = top[:-len("top_edge")]+"bottom_edge"
        if bottom in g.ids and g.paths[top]["kind"] == g.paths[bottom]["kind"] == 8:
            result.append((g.ids[top], g.ids[bottom]))
    return np.array(result, int).reshape(-1, 2)


def mural_grid(g, c, j, paths):
    # Collect both horizontal boundaries at the same material location even if station orientation is reversed.
    columns = np.linspace(.05, .95, 25)
    data = []
    for top, bottom in paths:
        x = g.exact(g.keys[top], columns)
        y = g.exact(g.keys[bottom], columns)
        reverse = np.linalg.norm(y[-1]-x[0]) < np.linalg.norm(y[0]-x[0])
        if reverse:
            y = y[::-1]
        if np.linalg.norm(x[:, :2]-y[:, :2], axis=1).max() > .0002:
            continue
        data.append((top, bottom, columns, 1.-columns if reverse else columns, x, y))
    if not data:
        return np.empty((0, 8))
    points = np.concatenate([np.stack((x, y), axis=1) for _, _, _, _, x, y in data])
    result = c.project(g.core, np.full(points.size//3, j), points.reshape(-1, 3))
    uv = result["uv"].reshape(len(data), len(columns), 2, 2)
    status = result["status"].reshape(uv.shape[:-1])
    # Only fronts that face the camera and have enough vertical extent for independent plateaus.
    vis = (uv[:, :, 1, 1]-uv[:, :, 0, 1] > 60.) & (np.diff(uv[:, :, 0, 0], axis=1).mean(1)[:, None] != 0.)
    trace = np.gradient(uv, axis=1)
    n = trace[..., ::-1]*[-1., 1.]
    n *= np.sign(n[..., 1:])/np.maximum(np.linalg.norm(n, axis=3, keepdims=True), 1.e-12)
    safe = (status == 0) & (uv > [20., 41.]).all(-1) & (uv < [1900., 1039.]).all(-1) & (n[..., 1] > .92)
    a, b, h = np.nonzero(safe & vis[:, :, None])
    ids = np.array([[top, bottom] for top, bottom, *_ in data])
    stations = np.array([[s0, s1] for _, _, s0, s1, _, _ in data])
    return np.c_[ids[a, h], h, b, stations[a, h, b], uv[a, b, h], n[a, b, h]]


def read_mural(image, boxes, sites):
    if boxes is None or not len(sites):
        return np.empty((0, 12))
    n, xy = sites[:, 6:8], sites[:, 4:6]
    t = n[:, ::-1]*[-1., 1.]
    safe = ~edges.footprint(xy, 39.*abs(n)+6.*abs(t), boxes)
    if not safe.any():
        return np.empty((0, 12))
    grid = (xy[safe, None, None]+t[safe, None, None]*vertical.TANGENT[None, :, None, None]
            +n[safe, None, None]*vertical.DISTANCE[None, None, :, None])
    raw = cv2.remap(image, grid.reshape(-1, len(vertical.DISTANCE), 2).astype("f"), None, cv2.INTER_LINEAR)
    offset, contrast, blur, valid = vertical.transitions(raw.reshape(grid.shape[:-1]))
    return np.c_[sites[safe], offset, contrast, blur, valid]


def capture_wall(v, idx, target):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    key = dict(camera=v.camera_sha, field=v.w["geometry"]["value_sha256"], mask=v.w["mask_sha256"],
               source=v.w["source_sha256"], policy=v.settings["policy"], idx=idx, pts=c.pts[idx], tb=v.w["tb"],
               code=local.source_key(capture_wall, mural_paths, mural_grid, read_mural, vertical.transitions,
                                     rails.scan, rails.paired_grid, rails.detector, rails.detect_rows,
                                     edges.occlusions, frames))
    if not target.exists():
        masks = edges.mask_data(v)
        gates = {x["pts"]:x for x in v.w["gates"]}
        take = np.isin(np.arange(len(c.pts)), idx)
        spans = edges.intervals(take)
        rail, panel, seen = [], [], []
        paths = mural_paths(g)
        for start, stop in spans:
            boxes = [edges.occlusions(v, c, masks, j, gates.get(c.pts[j])) if take[j] else None
                     for j in range(start, stop)]
            small = replace(c, pts=c.pts[start:stop], time=c.time[start:stop])

            def visit(i, planes):
                j = start+i
                if not take[j]:
                    return
                seen.append(j)
                a = read_mural(planes[0], boxes[i], mural_grid(g, c, j, paths))
                if len(a):
                    panel.append(np.c_[np.full(len(a), j), a])

            raw = rails.scan(v.w, g, small, boxes, [], visit=visit)
            d = rails.detect_rows(raw)
            use = raw["use"]
            t, edge = use//2, use%2
            if len(t):
                rail.append(np.c_[start+raw["frame"][t], raw["station"][t], edge, raw["uv"][t, edge],
                                  raw["slope"][t, edge], d["values"][:, :2]*rails.SIGNS[edge, None],
                                  d["valid"], d["dual"], d["spread"]])
        require(np.array_equal(idx, seen), "missing wall exposure")
        house.save(target, **key, rail=np.vstack(rail) if rail else np.empty((0, 11)),
                   panel=np.vstack(panel) if panel else np.empty((0, 13)), pairs=paths)
    a = arrays(target)
    require(all(np.array_equal(a[k], value) for k, value in key.items()), "changed wall evidence")
    return a


def tight_profiles(v, ends, walls, target):
    """Keep short direct intensity cuts. The original long checks remain available for comparison."""
    c = v.camera()
    key = dict(ends=digest(ends), walls=digest(walls) if walls.exists() else "", camera=v.camera_sha,
               code=local.source_key(tight_profiles, local.native, edges.occlusions))
    if not target.exists():
        data = arrays(ends)
        cuts = data["cuts"][data["cuts"][:, 8] == 3]
        p = data["profiles"]
        panel = arrays(walls)["panel"] if walls.exists() else np.empty((0, 13))
        # The centre of the two measured arc branches places the horizontal cut independently of the cap fit.
        yshift = np.median(p[:, :4, 6], axis=1)
        t = np.linspace(-.19, .19, 121)
        raw = np.zeros((len(cuts), 3, len(t)), "f")
        ads = np.zeros((len(panel), 3, 41), "f")
        idx = np.union1d(cuts[:, 0], panel[:, 0]).astype(int)
        seen = []
        for j, image, boxes in local.native(v, c, idx):
            seen.append(j)
            h = np.flatnonzero(cuts[:, 0] == j)
            if len(h):
                side, cx, cy, a, b, k = cuts[h, 2:8].T[:, :, None, None]
                u = side*(1.+t[None, None, :])
                x = cx+a*u
                y = cy+yshift[h, None, None]+k*u+np.arange(-1, 2)[None, :, None]
                grid = np.stack(np.broadcast_arrays(x, y), axis=-1).astype("f")
                raw[h] = cv2.remap(image, grid.reshape(-1, len(t), 2), None,
                                   cv2.INTER_LINEAR).reshape(len(h), 3, len(t))
            h = np.flatnonzero(panel[:, 0] == j)
            if len(h):
                xy = panel[h, 5:7]
                n = panel[h, 7:9]
                grid = (xy[:, None, None]+n[:, None, None]*np.arange(-20., 21.)[None, None, :, None]
                        +n[:, None, None, ::-1]*[-1., 1.]*np.array([-4., 0., 4.])[None, :, None, None])
                ads[h] = cv2.remap(image, grid.reshape(-1, 41, 2).astype("f"), None, cv2.INTER_LINEAR).reshape(-1, 3, 41)
        require(np.array_equal(idx, seen), "missing native contrast check")
        house.save(target, **key, idx=idx, pts=c.pts[idx], raw=raw.astype("f2"), yshift=yshift, grid=t,
                   ads=ads.astype(np.uint8))
    data = arrays(target)
    require(all(np.array_equal(data[k], val) for k, val in key.items()), "changed contrast checks")
    return data


def ad_steps(raw, side):
    """Two bright flanks outside a dark panel, with three spatially separated profiles per edge."""
    # Reverse the horizontal top. At either end the dark panel is on the left in this local coordinate.
    if not len(raw):
        return np.empty((0, 5))
    sign = 2.*side-1.
    ordered = np.where((sign < 0)[:, None, None], raw[:, :, ::-1], raw)
    curve = gaussian_filter1d(ordered.astype(float), 1.25, axis=-1)
    grad = np.gradient(curve, axis=-1)
    candidates = np.arange(9, 32)
    strength = grad[..., candidates]
    contrast = curve[..., candidates+6]-curve[..., candidates-6]
    score = strength+.09*contrast
    ix = np.argmax(score, axis=-1)
    peak = candidates[ix]
    y, x = np.indices(ix.shape)
    def sample(a, shift):
        return a[y, x, peak+shift]
    left = sample(grad, -1)
    high = sample(grad, 0)
    right = sample(grad, 1)
    location = peak-20.+np.clip(.5*(right-left)/np.maximum(1.e-7, 2.*high-left-right), -.5, .5)
    swing = sample(curve, 6)-sample(curve, -6)
    alt = np.max(np.where(abs(peak[:, :, None]-candidates) > 6, score, -np.inf), axis=-1)
    valid = ((high > 1.1) & (swing > 12.) & (abs(location) < 10.) &
             (alt < .88*score[y, x, ix])).all(1) & (np.ptp(location, axis=1) < 2.25)
    return np.c_[np.median(location, axis=1)*sign, np.ptp(location, axis=1), np.median(swing, axis=1),
                 np.median(high, axis=1), valid]


def center_step(raw, side, half_width, grid):
    """Apparent horizontal half height measured from flanks on either side of the 2-D arc closure."""
    profile = np.median(raw.astype(float), axis=1)*(1.-2.*side[:, None])
    smooth = gaussian_filter1d(profile, 2., axis=1)
    inside = np.median(smooth[:, :15], axis=1)
    outside = np.median(smooth[:, -15:], axis=1)
    swing = outside-inside
    level = .5*(inside+outside)
    height = smooth-level[:, None]
    cross = (height[:, :-1] <= 0.) & (height[:, 1:] > 0.)
    j = np.argmax(cross, axis=1)
    i = np.arange(len(j))
    pos = grid[j]-height[i, j]*(grid[j+1]-grid[j])/np.maximum(.001, height[i, j+1]-height[i, j])
    valid = (swing > 4.) & (cross.sum(1) == 1) & (abs(pos) < .115)
    return pos*half_width, swing, valid


def closure(cuts, profiles, fits, raw, grid):
    """Require both closing arms and the transversely measured transition, independent of radius residual."""
    _, ring, sign, cx, _, a, b = cuts[:, :7].T
    fit = fits[:, 0]
    x, _, _, _, _, width, mid, fall, rise, contrast, _ = profiles[:, :5].transpose(2, 0, 1)
    dx = sign*fit[:, 0]
    u = (sign[:, None]*(x-cx[:, None])-dx[:, None])/a[:, None]
    expected = 2*b[:, None]*np.sqrt(np.maximum(0., 1.-u*u))*fit[:, 2:3]
    # When the physical end lies inside the initial model, some of the last columns are already empty.
    good = ((u >= .68) & (u <= .975) & (np.minimum(fall, rise) >= .42) & (width >= 5.)
            & (contrast > 3.) & (abs(mid-fit[:, 1:2]) <= 3.)
            & (abs(width-expected) < np.maximum(3., b[:, None]*.14)))
    first, last = np.argmax(good, axis=1), 4-np.argmax(good[:, ::-1], axis=1)
    ii = np.arange(len(good))
    decline = width[ii, first]-width[ii, last]
    expected_drop = expected[ii, first]-expected[ii, last]
    arms = (good.sum(1) >= 3) & (decline > .55*expected_drop) & (decline > .12*b)
    outside = profiles[:, 5:, 9].max(1)
    isolated = outside <= np.maximum(3., .42*np.median(contrast, axis=1))
    spread = np.ptp(fits[:, :, 0], axis=1)
    stable = spread < np.maximum(2.5, .014*a)
    hor, swing, unique = center_step(raw, ring, a, grid)
    single = unique & (abs(hor-dx) <= np.maximum(3., .03*a))
    valid = np.all(fits[:, :, 9] == 1, axis=1) & np.isfinite(fits).all((1, 2))
    status = np.select([~valid, ~stable, ~arms, ~isolated, ~single], [4, 5, 6, 7, 8], default=0)
    return dict(status=status, horizontal=hor, contrast=swing, spread=spread, count=good.sum(1),
                decline=decline, outside=outside, outward=dx)


def apparent(cuts, profiles, raw, grid):
    """Apparent transition only. Can be measured even when the blur fit is indeterminate."""
    _, ring, sign, cx, _, a, b = cuts[:, :7].T
    hor, swing, unique = center_step(raw, ring, a, grid)
    x, _, _, _, _, width, mid, fall, rise, contrast, _ = profiles[:, :5].transpose(2, 0, 1)
    u = np.abs((sign[:, None]*(x-cx[:, None])-hor[:, None])/a[:, None])
    expected = 2*b[:, None]*np.sqrt(np.maximum(0., 1.-u*u))
    slope = np.minimum(fall, rise)
    good = ((slope >= .42) & (width >= 5.) & (contrast > 3.) & (u < .975)
            & (abs(mid-np.median(mid[:, :4], axis=1, keepdims=True)) < 3.)
            & (abs(width-expected) < np.maximum(3., b[:, None]*.16)))
    first, last = np.argmax(good, axis=1), 4-np.argmax(good[:, ::-1], axis=1)
    i = np.arange(len(good))
    decline = width[i, first]-width[i, last]
    arms = (good.sum(1) >= 3) & (decline > .55*(expected[i, first]-expected[i, last])) & (decline > .12*b)
    clean = profiles[:, 5:, 9].max(1) <= np.maximum(3., .42*np.median(contrast, axis=1))
    return unique & arms & clean
