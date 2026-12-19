"""Measure fixed ice sites for motion and field-position checks in native pixels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import ptz_house_corners as corners, ptz_house_edges as edges, ptz_material_audit as material
from .ptz_geometry import field
from .ptz_inputs import digest, frames, require
from .ptz_replay import arrays
from ..session import ptz_house_fit as house, ptz_house_local as local, ptz_zoom_fit as zoom


def houses(g):
    lookup = {p["label"]:i for i, p in enumerate(g.paths.values()) if p["layer"] == "ice" and p["kind"] == 1}
    paths = []
    for label in sorted(lookup):
        if label.endswith(":outer"):
            ids = [lookup.get(label.rsplit(":", 1)[0]+":"+k) for k in edges.BOUNDARIES[:4]]
            if None not in ids:
                paths.append(ids)
    return paths


def visible(g, c, idx, paths):
    """A coarse projection selects candidate columns only. The fine scan follows both signed boundaries."""
    out = {j:[] for j in idx}
    for ids in paths:
        trial = g.exact(g.keys[ids[0]], np.arange(64)/64.)
        pr = c.project(g.core, np.repeat(idx, len(trial)), np.tile(trial, (len(idx), 1)))
        uv = pr["uv"].reshape(len(idx), -1, 2)
        valid = (pr["status"].reshape(len(idx), -1) == 0).all(1)
        for j, sites in zip(idx[valid], uv[valid]):
            if sites[:, 1].min() > 1066 or sites[:, 1].max() < 14:
                continue
            x = np.arange(24, 1900, 32)
            take = x[(x > sites[:, 0].min()+15) & (x < sites[:, 0].max()-15)]
            if len(take):
                out[j].append((ids, take))
    return out


def scan(g, c, idx, source):
    """One observation per visible side and sensor column. Store failures separately from measurements."""
    catalog = houses(g)
    sites = visible(g, c, idx, catalog)
    hits, failures, seen = [], [], []
    for j, image, boxes in source:
        seen.append(j)
        for ids, x in sites[j]:
            if boxes is None:
                failures.append([j, ids[0], -1, len(x), 0, 0, 0])
                continue
            rec = edges.measure(g, c, j, ids, x, image, boxes)
            for side, a, b in ((0, 0, 1), (1, 7, 6)):
                paired = rec["pair"][:, a]
                y = rec["y"][:, a]
                peak = rec["peak"][:, a]
                stable = paired & (np.minimum(rec["contrast"][:, a], rec["contrast"][:, b]) >= 5.)
                failures.append([j, ids[0], side, len(x), rec["valid"][:, a].sum(), paired.sum(), stable.sum()])
                if stable.any():
                    n = stable.sum()
                    hits.append(np.c_[np.full(n, j), np.full(n, ids[0]), np.full(n, side), x[stable],
                                      rec["station"][stable, a], y[stable], peak[stable],
                                      rec["peak"][stable, b], rec["y"][stable, b]])
    require(np.array_equal(idx, seen), "missing native ring exposure")
    rows = np.vstack(hits) if hits else np.empty((0, 9))
    return dict(ring=rows.astype(np.float32), attempted=np.asarray(failures, np.int32).reshape(-1, 7))


def native(v, parent, out):
    path = parent/"native"/(v.name+".npz")
    if not path.exists():
        return 0
    c, g = v.camera(), field(v.w)
    g.core.motion_projection_threads = 1
    z = arrays(path)
    idx = z["idx"]
    require(str(z["camera"]) == v.camera_sha and np.array_equal(c.pts[idx], z["pts"]), "wrong source camera")
    target = out/"native"/path.name
    key = dict(parent=digest(path), camera=v.camera_sha, mask=v.w["mask_sha256"], source=v.w["source_sha256"],
               policy=v.settings["policy"], pts=c.pts[idx], tb=v.w["tb"],
               code=local.source_key(visible, houses, scan, edges.measure, edges.signed_peaks, edges.edge_grid,
                                     edges.intersections, local.native, frames, edges.occlusions, edges.footprint))
    if not target.exists():
        house.save(target, **key, **scan(g, c, idx, local.native(v, c, idx)))
    data = arrays(target)
    require(all(np.array_equal(data[k], val) for k, val in key.items()), "changed native ring scans")
    return len(data["ring"])


def ice_pixels(g, c, stripe, ring):
    """Keep original indices. Classify each wide search before any grouping or depth selection."""
    from .ptz_house_depth import alternatives
    index = np.flatnonzero(stripe[:, 9] == 1.)
    a = stripe[index]
    gap = np.full(len(a), np.inf)
    rival = np.full(len(a), -1, int)
    for k in np.unique(a[:, 1]).astype(int):
        m = a[:, 1] == k
        gap[m], rival[m] = alternatives(g, c, k, a[m, 0].astype(int), a[m][:, [3, 5]])
    # A profile can peak on another painted line. Also retain out-of-range peaks for inspection.
    dy = a[:, 5]-a[:, 4]
    good = (gap >= 6.) & (abs(dy) <= 20.)
    audit = np.c_[index, a[:, :2], dy, gap, rival, good]
    bands = np.c_[a[:, :2], np.full(len(a), -1.), a[:, 2:4], dy, index][good]
    arcs = np.c_[ring[:, :3], ring[:, 4], ring[:, 3], ring[:, 6]-ring[:, 5], np.arange(len(ring))]
    match = abs(arcs[:, 5]-(ring[:, 7]-ring[:, 8])) <= 2.5
    return np.vstack((bands, arcs[match])), audit


def readings(g, c, pixels):
    """Only compare a resolved arc branch or line. Never pool two sides of an oblique ellipse."""
    if not len(pixels):
        return pixels
    j, pid, side = pixels[:, :3].astype(int).T
    keep = np.zeros(len(j), bool)
    for ix in zoom.groups((j*len(g.keys)+pid)*3+side+1):
        band = side[ix[0]] == -1
        minimum = 6 if band else 4
        if len(ix) < minimum:
            continue
        dy = pixels[ix, 5]
        m = ix[abs(dy-np.median(dy)) <= 3.]
        if len(m) >= max(minimum, .65*len(ix)) and np.ptp(pixels[m, 4]) >= (384. if band else 96.):
            keep[m] = True
    return pixels[keep]


def stations(x):
    """Interpolate residuals, never raw curved y. Every site has two nearby direct readings on the same side."""
    if len(x) < 2:
        return np.empty((0, 5))
    band = x[0, 2] == -1
    steps = 250 if band else 100
    order = np.argsort(x[:, 4])
    s = x[order, 3]
    if not band:
        s = np.unwrap(s, period=1.)
    if s[0] > s[-1]:
        s, order = s[::-1], order[::-1]
    if np.any(np.diff(s) <= 0.):
        return np.empty((0, 5))
    k = np.arange(np.ceil(s[0]*steps), np.floor(s[-1]*steps)+1).astype(int)
    pos = k/steps
    i = np.clip(np.searchsorted(s, pos), 1, len(s)-1)
    alpha = (pos-s[i-1])/(s[i]-s[i-1])
    lo, hi = x[order[i-1]], x[order[i]]
    good = (abs(lo[:, 4]-hi[:, 4]) <= 64.) & (abs(lo[:, 5]-hi[:, 5]) <= 2.5)
    # Also limit world-space gaps, especially at tangencies.
    good &= (s[i]-s[i-1]) <= (.025 if band else .05)
    return np.c_[k if band else k % steps, lo[:, 6], hi[:, 6], alpha,
                 lo[:, 5]+alpha*(hi[:, 5]-lo[:, 5])][good]


def resample(pixels, count):
    result = []
    j, pid, side = pixels[:, :3].astype(int).T
    for ii in zoom.groups((j*count+pid)*3+side+1):
        a = stations(pixels[ii])
        if len(a):
            result.append(np.c_[np.tile(pixels[ii[0], :3], (len(a), 1)), a])
    return np.vstack(result) if result else np.empty((0, 8))


def profiles(g, c, marks, images, boxes):
    """Replay only. Project the same native wide-search columns used in the programme scan."""
    lines = []
    s = np.linspace(0., 1., 1001)
    for pid in marks:
        xyz = g.exact(g.keys[pid], s)
        for j, image in enumerate(images):
            p = c.project(g.core, np.full(len(s), j), xyz)
            visible0 = (p["status"] == 0) & (p["uv"][:, 0] > -120.) & (p["uv"][:, 0] < image.shape[1]+120.)
            if visible0.sum() < 3:
                continue
            u, y = p["uv"][visible0].T
            sort = u.argsort()
            x = np.arange(25, image.shape[1]-20, 32)
            x = x[(x > u.min()+12.) & (x < u.max()-12.)]
            pred = np.interp(x, u[sort], y[sort])
            slope = np.interp(x+9, u[sort], y[sort])-np.interp(x-9, u[sort], y[sort])
            use = (pred > 0.) & (pred < image.shape[0]+20.) & (abs(slope) <= 6.)
            a = material.stripe_columns(image, boxes[j], x[use], pred[use])
            if len(a):
                site = np.interp(a[:, 0], u[sort], s[visible0][sort])
                lines.append(np.c_[np.full(len(a), j), np.full(len(a), pid), site, a])
    return np.vstack(lines) if lines else np.empty((0, 10))


def resect(g, rig, pts, settings, window, marks, images, boxes):
    """Start from the marked print, then re-fit with occluded profile footprints excluded."""
    from dataclasses import replace
    from ..session import ptz_resection as resection
    anchor = np.flatnonzero(pts == window["anchor"])[0]
    seed = np.asarray(window["seed"])
    xyz = marks[::10, :3]
    uv = corners.project(g, rig, seed[None], xyz)[0]
    ok = np.isfinite(uv).all(1)
    tx = corners.follow(images, anchor, uv[ok, 1].mean())
    initial = corners.initialise(g, rig, seed, xyz[ok], tx)
    c, _ = corners.wall_fit(g, rig, initial, pts, settings["tb"], marks, images)
    scale = np.array([10000., 10000., 1000.])
    for repeat in range(4):
        data = corners.print_rows(g, c, marks, images, 8, .95)
        clear = ~edges.footprint(data[4], np.array([18., 18.]), boxes)
        j, group, xyz, n, uv, dy, quality = (a[clear] for a in data)
        if repeat == 3:
            break
        J = np.stack([np.sum((replace(c, ctrl=c.ctrl+step).project(g.core, j, xyz)["uv"]-uv)*n, axis=1)
                      * 1.e7 for step in np.eye(3)*1.e-7], axis=1)/scale
        w = np.minimum(quality/20., 1.)/(1.+(dy/1.8)**2)
        h, b = resection.blocks(len(pts), j, J[:, None], dy[:, None], w)
        pose = c.pose(g.core, c.time)
        state = np.column_stack([pose[k] for k in ("pan", "tilt", "log_f")])
        state += np.linalg.solve(h+.1*np.eye(3), b[..., None])[..., 0]/scale
        c = resection.spline(pts, settings["tb"], rig, state)
    return c, (j, group, xyz, n, uv, dy, quality)


def replay(g, rig, source, pts, settings, window, paths, labels):
    images = corners.decode(source, pts, settings["tb"], settings["duration"])
    boxes = settings["hud"]+window["exclude"]
    c, data = resect(g, rig, pts, settings, window, corners.panels(g, paths), images, boxes)
    j, group, xyz, n, uv, dy, quality = data
    checks = np.zeros((len(pts), 5))
    for k in range(len(pts)):
        m = j == k
        span = np.ptp(uv[m, 0]) if m.any() else 0.
        err = np.median(abs(dy[m])) if m.any() else np.inf
        checks[k] = [m.sum(), span, err, len(set(group[m])), m.sum() >= 120 and span >= 700. and err <= 2.]
    idx = np.arange(len(pts))
    lookup = [p["label"] for p in g.paths.values()]
    lines = [lookup.index(k) for k in labels]
    band = profiles(g, c, lines, images, [boxes]*len(images))
    arc = scan(g, c, idx, ((k, im, boxes) for k, im in enumerate(images)))
    return c, data, checks, band, arc


def dip(image, x, centre, seed, boxes):
    """Fit a signed brightness dip with a sloping background. Both flanks must be visible."""
    from scipy.optimize import least_squares
    rows = np.arange(max(0, round(centre)-43), min(len(image), round(centre)+43))
    profile = np.median(image[rows, x-9:x+10], axis=1)
    u = rows-centre

    def cost(p):
        b, slope, amplitude, mu, sigma = p
        return b+slope*u-amplitude*np.exp(-.5*((u-mu)/sigma)**2)-profile

    initial = [np.clip(np.median(profile), 94., 240.), 0., 10., seed-centre, 6.]
    result = least_squares(cost, initial, loss="soft_l1", f_scale=1.,
                           bounds=([94., -.3, 1., -30., 1.5], [240., .3, 80., 30., 25.]))
    _, _, amp, mu, sigma = result.x
    above, below = mu-u.min(), u.max()-mu
    rmse = np.sqrt(np.mean(result.fun**2))
    clear = boxes is not None and not edges.footprint(np.array([[x, centre+mu]]), np.array([10., 2.5*sigma]), boxes)[0]
    ok = result.success and clear and amp > 5. and rmse < 2.2 and min(above, below) >= 2.5*sigma
    return [centre+mu, amp, sigma, rmse, above, below, int(ok)]


def check_profiles(v, parent, out, request):
    """Compare estimators on the original paired exposures. No converted clock or interpolated pixels."""
    if not request:
        return []
    c = v.camera()
    z = arrays(parent/"native"/(v.name+".npz"))
    a = arrays(out/"sites"/(v.name+".npz"))
    names = list(a["labels"])
    index = np.flatnonzero(np.isin(c.pts, list(request)))
    require(len(index) == len(request), "profile request absent from native clock")
    sites = a["points"]
    rows = []
    seen = []
    for j, image, boxes in local.native(v, c, index):
        seen.append(j)
        pts = int(c.pts[j])
        for k in request[pts]:
            pid = names.index(k)
            select = (sites[:, 0] == j) & (sites[:, 1] == pid) & (sites[:, 2] == -1)
            for i in sites[select, 6].astype(int):
                h, path, s, x, centre, y = z["stripe"][i, :6]
                require(h == j and path == pid, "wrong band profile")
                result = dip(image, int(x), centre, y, boxes)
                rows.append(dict(name=v.name, frame=j, pts=pts, label=k, index=i, station=s, x=x,
                                 predicted=centre, observed=y, **dict(zip(
                                     ("fit_y", "amplitude", "sigma", "rmse", "above", "below", "valid"), result))))
    require(np.array_equal(index, seen), "missing band exposure")
    return rows


def paired_columns(v, out):
    """Test every supported band/arc combination, including both readings of each annulus."""
    from .ptz_house_depth import alternatives
    path = out/"sites"/(v.name+".npz")
    if not path.exists():
        return []
    data = arrays(path)
    raw = arrays(out/"native"/path.name)["ring"]
    labels = list(data["labels"])
    pts = data["points"]
    grouped = []
    for ii in zoom.groups(pts[:, 0]):
        frame = pts[ii]
        band = ii[frame[:, 2] < 0]
        arc = ii[frame[:, 2] >= 0]
        if not len(arc) or not len(band):
            continue
        for i in zoom.groups(pts[band, 1]):
            for k in zoom.groups(pts[arc, 1]*2+pts[arc, 2]):
                b, a = band[i], arc[k]
                left, right = np.where((abs(pts[b, 4, None]-pts[a, 4]) <= 1.) &
                                       (abs(pts[b, 7, None]-pts[a, 7]) >= 6.))
                if len(left) >= 4 and np.ptp(pts[b[left], 4]) >= 96.:
                    grouped.append((b[left], a[right]))
    if not grouped:
        return []
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    require(np.array_equal(c.pts[data["idx"]], data["pts"]), "wrong arc exposure clock")
    both = np.unique(np.concatenate([pair[1] for pair in grouped]))
    gap = np.zeros((len(pts), 2))
    other = np.zeros((len(pts), 2), int)
    for k in np.unique(pts[both, 1]).astype(int):
        ix = both[pts[both, 1] == k]
        ring = raw[pts[ix, 6].astype(int)]
        require(np.all(ring[:, :3] == pts[ix, :3]), "wrong trace reference")
        mate = labels.index(labels[k].rsplit(":", 1)[0]+":middle")
        for side, pid in enumerate((k, mate)):
            gap[ix, side], other[ix, side] = alternatives(
                g, c, pid, ring[:, 0].astype(int), ring[:, [3, 6+side]])
    wall = {int(w[0]):bool(w[9]) for w in data["wall"]}
    result = []
    for ib, ia in grouped:
        j = int(pts[ib[0], 0])
        pos = np.searchsorted(data["idx"], j)
        b, a = pts[ib], pts[ia]
        ring = raw[a[:, 6].astype(int)]
        outer = b[:, 5]-a[:, 5]
        inner = b[:, 5]-(ring[:, 7]-ring[:, 8])
        clear = gap[ia].min(1) >= 6.
        rivals = other[ia][gap[ia] < 6.]
        span = np.ptp(a[clear, 4]) if clear.any() else 0.
        valid = clear.sum() >= 4 and span >= 96.
        def centre(x):
            return np.median(x[clear]) if valid else np.nan
        result.append(dict(name=v.name, pg=v.pg, mount=v.mount, frame=j, pts=int(c.pts[j]),
                           fx=data["fx"][pos], zoom=data["rates"][pos, 2], supported=int(wall.get(j, False)),
                           band=labels[int(b[0, 1])], arc=labels[int(a[0, 1])], side=int(a[0, 2]),
                           columns=len(b), unfiltered=np.median(outer), unfiltered_mate=np.median(inner),
                           clear=int(clear.sum()), span=span, resolved=int(valid),
                           rivals="|".join(labels[k] for k in np.unique(rivals)),
                           x=centre(b[:, 4]), z_gap=centre(b[:, 7]-a[:, 7]),
                           band_dy=centre(b[:, 5]), arc_dy=centre(a[:, 5]),
                           outer=centre(outer), mate=centre(inner), average=centre(.5*(outer+inner))))
    return result
