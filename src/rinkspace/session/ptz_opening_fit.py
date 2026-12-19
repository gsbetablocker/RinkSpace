"""Fit a common painted opening from paired native edges and independent horizontal cuts."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from . import ptz_house_fit as house
from .ptz_experiment import subset_house_solution
from ..review import ptz_house_aperture as aperture
from ..review import ptz_house_edges as edges
from ..review import ptz_house_review as review
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field, residuals
from ..review.ptz_inputs import digest, frames, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_replay import arrays


def inputs(views, ref):
    src = ref/"aperture"
    meta = read(src/"summary.json")
    require(meta["inputs"] == aperture.binding(views, ref)
            and meta["implementation"] == digest(Path(aperture.__file__))
            and all(Path(name).name == name and digest(src/name) == value for name, value in meta["products"].items()),
            "different aperture measurement edition")
    bank = arrays(src/"verified.npz")
    require(str(bank["parent"]) == digest(src/"parents.json") and
            np.array_equal(bank["names"], [v.name for v in views]) and
            np.array_equal(bank["source"], [v.w["source_sha256"] for v in views]) and
            np.array_equal(bank["tb"], [v.w["tb"] for v in views]), "opening clocks or sources")
    require(np.array_equal(bank["side"], np.arange(len(bank["pts"])) % 2) and
            all(np.array_equal(bank[k][::2], bank[k][1::2]) for k in ("shot_id", "frame", "column", "pts", "pid"))
            and np.all(bank["uv"][::2, 0] == bank["uv"][1::2, 0])
            and np.all(bank["uv"][::2, 1] < bank["uv"][1::2, 1]), "unpaired opening readings")
    return bank


def packet(bank, number):
    keep = bank["shot_id"] == number
    return {k:v[keep] for k,v in bank.items() if k not in ("names", "source", "tb", "parent")}


def vertical(v, data):
    """Same-column differential midpoints remove the common PTZ motion and shear."""
    z, guard = aperture.checked(v, v.out/"aperture")
    j = data["frame"][::2]
    i = np.searchsorted(z["clock"], j)
    h = data["column"][::2]
    require(np.array_equal(z["pts"][i], data["pts"][::2]) and guard["use"][i, h].all() and
            np.array_equal(z["reads"][i, h, :2, 0], data["uv"][:, 1].reshape(-1, 2)), "displaced opening")
    opening, ink = z["curves"][i, 0], z["curves"][i, 1]
    x = data["uv"][::2, 0]
    obs = z["reads"][i, h]
    y0, y1, y2, y3 = obs[:, :, 0].T
    def mid(q):
        return q[:, 1]+q[:, 4]*(x-q[:, 0])/q[:, 2]
    center = .5*(y0+y1)-mid(opening)
    red = .5*(y2+y3)-mid(ink)
    relative = center-red
    for ix in np.unique(i):
        m = i == ix
        b = z["curves"][ix, 0, 3]
        # Predictors are from the two RED outer transitions only.
        yield dict(name=v.name, programme=v.pg, mount=v.mount, frame=int(z["clock"][ix]),
                   pts=int(z["pts"][ix]), step=v.w["step"], pairs=int(m.sum()), b=b,
                   opening=np.median(center[m]), red=np.median(red[m]), relative=np.median(relative[m]),
                   upper=np.median(obs[m, 2, 1]), fall=np.median(obs[m, 3, 1]/obs[m, 3, 2]))


def red_prior(X, y, programmes, train):
    """Equally weighted programmes. Regress apparent displacement, never a camera correction."""
    ids, count = np.unique(programmes[train], return_inverse=True, return_counts=True)[1:]
    x, target = X[train], y[train]
    beta = np.zeros(x.shape[1])
    for _ in range(6):
        w = 1./(count[ids]*np.hypot(1., (target-x@beta)/.85))
        beta = np.linalg.solve(x.T@(w[:, None]*x)+.025*np.eye(x.shape[1]), x.T@(w*target))
    return X@beta


def neighbours(pts, step, measured, prior):
    """Same shot only. Skip the frames used for the edge recurrence check."""
    out = prior.copy()
    n = np.zeros(len(pts), int)
    for i, t in enumerate(pts):
        dt = abs(pts-t)
        ok = (dt >= 3*step) & (dt <= 9*step)
        n[i] = ok.sum()
        if n[i] >= 3:
            out[i] += .85*np.median((measured-prior)[ok])
    return out, n


def calibrate(rows):
    pg, mt, key, pts, b, upper, fall, y = [np.array([r[k] for r in rows])
        for k in ("programme", "mount", "name", "pts", "b", "upper", "fall", "relative")]
    X = np.column_stack([*(mt == m for m in np.unique(mt)), (upper-22.)/8., fall-5.])*b[:, None]
    prior = red_prior(X, y, pg, np.ones(len(pg), bool))
    other = np.zeros_like(prior)
    for group in np.unique(pg):
        keep = pg == group
        if not keep.all():
            other[keep] = red_prior(X, y, pg, ~keep)[keep]
    for label in np.unique(key):
        idx = np.flatnonzero(key == label)
        step = rows[idx[0]]["step"]
        actual, n = neighbours(pts[idx], step, y[idx], prior[idx])
        check, _ = neighbours(pts[idx], step, y[idx], other[idx])
        for k, i in enumerate(idx):
            rows[i].update(prior=prior[i], other=other[i], adjacent=int(n[k]), check=check[k], bias=actual[k])
    return rows


def vertical_report(rows, out):
    csv_file(out/"vertical.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        for key in ("all", r["programme"], r["mount"], r["name"]):
            groups[key].append(r)
    scores = []
    for key, batch in groups.items():
        y = np.array([r["relative"] for r in batch])
        for model in ("raw", "other", "check", "bias"):
            d = y if model == "raw" else y-np.array([r[model] for r in batch])
            scores.append(dict(group=key, model=model, n=len(d), signed=np.median(d),
                               mae=np.mean(abs(d)), p95=np.percentile(abs(d), 95)))
    csv_file(out/"vertical_groups.csv", scores)


# Five sheared image rows and a second, disjoint choice of inside/outside plateaux.
HEIGHTS = np.array([-.35, -.17, 0., .17, .35])
SIDES = np.array([-1., 1.])


def crossings(signal, grid, radius, wide):
    """Fall from the light aperture into the ink. No preferred crossing abscissa."""
    a, b, c, d = (.08, .24, 1.42, 1.66) if wide else (.23, .39, 1.18, 1.40)
    inside = signal[..., (grid >= a*radius) & (grid <= b*radius)]
    outside = signal[..., (grid >= c*radius) & (grid <= d*radius)]
    bright = np.median(inside, -1)
    dark = np.median(outside, -1)
    amp = bright-dark
    smooth = gaussian_filter1d(signal, max(1.1, .035*radius), axis=-1)
    z = (smooth-dark[..., None])/np.maximum(.1, amp[..., None])
    slope = z[..., :-1]-z[..., 1:]
    ok = (z[..., :-1] >= .5) & (z[..., 1:] < .5)
    k = np.where(ok, slope, -1.).argmax(-1)
    def at(y, idx):
        return np.take_along_axis(y, idx[..., None], axis=-1)[..., 0]
    def location(idx, value):
        return grid[idx]+(at(z, idx)-value)/np.maximum(at(slope, idx), 1.e-6)
    x = location(k, .5)
    j = np.arange(len(grid)-1)
    first = np.where((j <= k[..., None]) & (z[..., :-1] >= .75) & (z[..., 1:] < .75), j, -1).max(-1)
    last = np.where((j >= k[..., None]) & (z[..., :-1] >= .25) & (z[..., 1:] < .25), j, len(j)).min(-1)
    width = (location(last.clip(max=len(j)-1), .25)-location(first.clip(min=0), .75))/1.349
    support = (amp > 3.5) & ok.any(-1) & (first >= 0) & (last < len(j))
    support &= (x > .33*radius) & (x < 1.32*radius) & (width > .025*radius) & (width < .44*radius)
    # Reject an intervening dark mark or a weak local dip followed by a second bright region.
    step = z[..., 1:]-z[..., :-1]
    rise = np.maximum(0., step)*((j > .25*radius) & (j < 1.32*radius))
    support &= rise.sum(-1) < .60
    return np.stack([np.where(support, x, np.nan), amp, np.where(support, width, np.nan), support], axis=-1)


def cuts(image, boxes, shape, offset):
    """Each side must be visible and supply its own light-to-dark transition."""
    cx, cy, a, b, shear = shape
    grid = np.arange(int(np.ceil(1.7*a))+1)
    x = cx+SIDES[:, None, None]*grid
    heights = np.r_[HEIGHTS, -1.38, -1.15, 1.15, 1.38]
    y = cy+offset+heights[:, None]*b+shear*(x-cx)/a
    p = np.stack(np.broadcast_arrays(x, y), axis=-1)
    visible = ~edges.footprint(p.reshape(-1, 2), np.ones(2), boxes).reshape(y.shape)
    native = cv2.remap(image, p.reshape(-1, len(grid), 2).astype("f"), None,
                       cv2.INTER_LINEAR).reshape(y.shape).astype(float)
    good = (visible & (native > 100.) & (native < 244.)).all(-1)
    n = len(HEIGHTS)
    # Remove the local level and linear slope in the ink. The two flanking
    # samples at each side are outside the hole and inside the red annulus.
    low = native[:, n:n+2].mean(1)
    high = native[:, n+2:].mean(1)
    t = .5+.5*HEIGHTS[:, None]/1.265
    adjusted = native[:, :n]-low[:, None]*(1.-t)-high[:, None]*t
    signals = np.stack((native[:, :n], adjusted))
    values = np.stack([crossings(signals, grid, a, wide) for wide in (False, True)], axis=1)
    values[..., 3] *= good[:, :n]
    values[1, ..., 3] *= good[:, n:].all(1)[:, None]
    return values


def tip_probe(v, table):
    z, _ = aperture.checked(v, v.out/"aperture")
    stamps = np.array([row["frame"] for row in table], int)
    where = np.searchsorted(z["clock"], stamps)
    visible = np.full((len(table), 2, 2, 2, len(HEIGHTS), 4), np.nan)
    c = v.camera()
    masks = edges.mask_data(v)
    for start, end in edges.intervals(np.isin(np.arange(len(c.pts)), stamps)):
        for h, planes, gate in frames(v.w, c.pts[start:end]):
            j = start+h
            index = np.searchsorted(stamps, j)
            if index >= len(stamps) or stamps[index] != j:
                continue
            row = table[index]
            boxes = edges.occlusions(v, c, masks, j, gate)
            require(int(c.pts[j]) == int(row["pts"]) and boxes is not None, "changed source for horizontal cut")
            curve = z["curves"][where[index], 0]
            visible[index] = cuts(planes[0], boxes, curve, row["red"]+row["bias"])
    require(np.isfinite(visible[..., 3]).all(), "missing horizontal scan")
    return visible


def direct_tips(readings, curves, pts, step):
    """Repeatability across independently chosen plateaux, height and time."""
    ends = np.full((len(pts), 2, 4), np.nan)
    valid = np.zeros((len(pts), 2), bool)
    for i, (sample, ring) in enumerate(zip(readings, curves)):
        a = ring[2]
        for h in range(2):
            score = sample[:, h]
            ok = (score[:, :, 3] == 1.).all(0) & (abs(score[0, :, 0]-score[1, :, 0]) < .09*a)
            if not (ok[2] and ok[:2].any() and ok[3:].any()):
                continue
            x = score[:, :, 0].mean(0)
            near = ok & (abs(x-x[2]) <= .13*a)
            if not (near[:2].any() and near[3:].any()):
                continue
            spread = np.max(abs(score[:, near, 0]-x[2]))
            ends[i, h] = [x[2], np.median(score[:, near, 2]), np.median(score[:, near, 1]), spread]
            valid[i, h] = True
    ratio = ends[:, :, 0]/curves[:, 2:3]
    stable = np.zeros_like(valid)
    for i in range(len(pts)):
        dt = pts-pts[i]
        similar = (abs(ratio-ratio[i]) <= .075) & valid
        for sign in (-1., 1.):
            mask = (sign*dt > 0) & (sign*dt <= 4*step)
            if sign < 0:
                stable[i] = similar[mask].any(0)
            else:
                stable[i] &= similar[mask].any(0)
    return ends, stable & valid


def light_fraction(x, r, bx, by, adjusted, vertical=None):
    """Integrated horizontal cut. Inputs are in units of the reference semiaxes."""
    from ..review.ptz_house_print import GRID, HEIGHT
    a = r[:, None]
    d = (x[:, :, None]-a[:, None]*GRID)/bx[:, None, None]
    chord = (a if vertical is None else vertical[:, None])*HEIGHT
    def profile(y):
        return ndtr((chord-y)/by[:, None])+ndtr((chord+y)/by[:, None])-1.
    mass = profile(0.)-.5*adjusted[:, None]*(profile(1.15)+profile(1.38))
    return np.einsum("ijk,ik->ij", np.exp(-.5*d*d), mass)*a/(80.*bx[:, None]*np.sqrt(2.*np.pi))


def recover_width(distance, bx, by, adjusted, vertical=None):
    """Infer the tangent at which both plateau definitions predict the observed half light."""
    x = np.column_stack([distance, np.broadcast_to([.16, .31, 1.29, 1.54], (len(distance), 4))])
    lo, hi = np.full(len(distance), .30), np.full(len(distance), 1.36)
    for _ in range(15):
        radius = .5*(lo+hi)
        value = light_fraction(x, radius, bx, by, adjusted, vertical)
        small = value[:, 0] < value[:, 1:].mean(1)
        lo[small], hi[~small] = radius[small], radius[~small]
    return .5*(lo+hi)


def tip_evidence(v, table, data, readings):
    """Require a simultaneous pair. Never turn a single visible end into a measured diameter."""
    src = v.out/"aperture"
    z = arrays(src/(v.name+"_reads.npz"))
    check = arrays(src/(v.name+"_check.npz"))
    photo = arrays(src/(v.name+"_photo.npz"))
    stamp = np.array([r["pts"] for r in table], np.int64)
    i = np.searchsorted(z["pts"], stamp)
    curve = z["curves"][i, 0]
    a, b = curve[:, 2:4].T
    raw, m = direct_tips(readings[:, 0], curve, stamp, v.w["step"])
    diff, n = direct_tips(readings[:, 1], curve, stamp, v.w["step"])
    plain, contrast = m.all(1), n.all(1)
    matched = plain | contrast
    both = plain & contrast
    combined = np.where(contrast[:, None, None], diff, raw)
    combined[both] = .5*(diff[both]+raw[both])
    gap = np.where(both, np.max(abs(raw[:, :, 0]-diff[:, :, 0]), axis=1), 0.)
    visible = curve[:, :1]+SIDES*combined[:, :, 0]
    # Independent blue vertical blur at the same exposure. Use a full blue
    # annulus fit only if the matched vertical cuts were unavailable.
    widths = check["widths"][i]
    clear = ((widths[:, :, 4] == 1.) & (widths[:, :, 1] > 7.) &
             (widths[:, :, 2] < .2*widths[:, :, 1])).all(1)
    by = np.where(clear, widths[:, :, 0].mean(1), np.nan)
    direct_blue = clear.copy()
    common, ix, iy = np.intersect1d(stamp, photo["pts"], return_indices=True)
    by[ix] = np.where(clear[ix], by[ix], photo["ref"][iy, 3])
    bx = combined[:, :, 1].mean(1)
    # Width at the two observed ends is convolved with the vertical PSF.
    # Vary both blur and the assumption that the image is a projected circle.
    valid = matched & np.isfinite(by)
    distance = combined[:, :, 0].mean(1)/a
    radius = np.full((len(table), 4), np.nan)
    if valid.any():
        u = np.searchsorted(stamp, data["pts"][::2])
        x, y = data["uv"][::2].T
        chord = (data["uv"][1::2, 1]-y)*.5/b[u]
        h = np.hypot((x-curve[u, 0])/a[u], chord)
        vertical = np.array([np.median(h[u == j]) for j in np.flatnonzero(valid)])
        for k, (fx, fy, height) in enumerate(((1., 1., None), (.75, .75, None), (1.25, 1.25, None),
                                              (1., 1., vertical))):
            radius[valid, k] = recover_width(distance[valid], fx*bx[valid]/a[valid], fy*by[valid]/b[valid],
                                             .5*(1.+contrast[valid]*1.-plain[valid]*1.), height)
    shift = (radius[:, 0]-distance)*a
    corrected = visible+SIDES*shift[:, None]
    spread = np.ptp(radius, axis=1)*a
    # This is an uncertainty floor, not a claim that every tangent lies at
    # the ideal disk's endpoint. A centre observed on one side is never copied.
    sigma = np.sqrt(1.5**2+spread**2+gap**2+(.5*combined[:, :, 3].max(1))**2+(.025*a)**2)
    sigma[~both] *= 1.45
    use = valid & (gap <= .10*a) & (spread < .16*a) & (radius[:, 0] > .31) & (radius[:, 0] < 1.34)
    return dict(pts=stamp, frame=z["clock"][i], curve=curve, raw=raw, adjusted=diff, raw_ok=m,
                adjusted_ok=n, paired=matched, both=both, gap=gap, bx=bx, by=by, stripe=direct_blue,
                visible=np.where(matched[:, None], visible, np.nan), estimates=radius, inferred=corrected,
                spread=spread, sigma=sigma, use=use)


def opening_rows(data, table, *, adjusted=True, fresh=False):
    j = np.array([r["frame"] for r in table], int)
    use = data["fresh"] if fresh else np.ones(len(data["frame"]), bool)
    frame = data["frame"][use]
    uv = data["uv"][use].copy()
    if adjusted:
        uv[:, 1] -= np.array([r["bias"] for r in table])[np.searchsorted(j, frame)]
    n = len(frame)
    return dict(row=data["row"][use], frame=frame, uv=uv, station=data["station"][use],
                radius=np.full(n, .09), path=data["pid"][use], keep=np.ones(n, bool),
                fixed=np.zeros(n, bool), weight=np.ones(n))


def pair_transform(keep, normal):
    """The width and midpoint use the same two pixels. Whiten them only once.

    Use a smaller midpoint precision for the remaining shared illumination error.
    An old point must not be counted again to form the missing half of a fresh pair.
    """
    ii = np.flatnonzero(keep)
    row = np.arange(len(ii))
    paired = np.flatnonzero(keep.reshape(-1, 2).all(1))
    lo = np.searchsorted(ii, 2*paired)
    hi = lo+1
    diag = np.full(len(ii), .70)
    diag[lo], diag[hi] = 1./np.sqrt(2.), .55/np.sqrt(2.)
    W = sparse.coo_matrix((np.r_[diag, -diag[lo], diag[hi]],
                           (np.r_[row, lo, hi], np.r_[row, hi, lo])), shape=(len(ii), len(ii)))
    return W.tocsr()@sparse.diags(np.where(normal[:, 1] < 0., -1., 1.))


def paired_rows(v, g, c, B, data, table, *, adjusted=True):
    a = opening_rows(data, table, adjusted=adjusted, fresh=True)
    trace = residuals(g, a, c, init=a["station"], guard_ring=True)
    require(np.isfinite(trace["duv"]).all(), "invalid opening normal")
    chunks = list(house.normal_rows(c, g, a, trace["s"], B, v.settings, v.w["metres"]))
    J = sparse.vstack([r[0] for r in chunks], format="csr")
    y = np.concatenate([r[1] for r in chunks])
    require(all(r[3].all() for r in chunks), "unexpected material")
    # Near a horizontal tangent a vertical chord stops being a reliable
    # horizontal measurement. Reserve that information for the separate cuts.
    normal = trace["normal"]
    cap = np.minimum(1., np.sqrt(6./np.bincount(a["frame"])[a["frame"]]))
    accuracy = .65*cap*np.clip(abs(normal[:, 1]), .10, 1.)
    W = pair_transform(data["fresh"], normal)@sparse.diags(accuracy)
    return W@J, W@y


def horizontal_rows(v, g, c, B, pid, tips):
    """Differentiate the two support abscissae of the entire projected curve."""
    take = tips["use"]
    if not take.any():
        return None
    idx = tips["frame"][take]
    stations = np.arange(64)/64.
    xyz = np.tile(g.exact(g.keys[pid], stations), (len(idx), 1))
    frame = np.repeat(idx, len(stations))
    mark = np.ones(len(frame), bool)
    uv, t, ctrl, world, _ = house.response(c, g, frame, xyz, mark, v.w["metres"])
    world = house.radial_response(g, np.full(len(frame), pid), xyz, world, mark)
    traces = uv.reshape(-1, len(stations), 2)
    W = []
    pred = []
    for trace in traces:
        cx, _, rx, _, _ = aperture.conic(trace)
        pred.append(cx+SIDES*rx)
        x, _, a = house.centre_response(trace, with_radius=True)
        W.append(np.stack((x-a, x+a)))
    W = sparse.bsr_matrix((np.asarray(W).reshape(-1, 2, 128), np.arange(len(idx)), np.arange(len(idx)+1)),
                          shape=(2*len(idx), len(xyz)*2))
    local = house.local_design(c, np.repeat(t, 2), ctrl.reshape(-1, 3), B)
    J = W@sparse.hstack([local, world.reshape(-1, 7)], format="csr")
    precision = 1./tips["sigma"][take]
    return sparse.diags(np.repeat(precision, 2))@J, ((tips["inferred"][take]-pred)*precision[:, None]).ravel()


def add_information(block, factors, point, *, strength=1.):
    """Apply robust new residuals in the same absolute coordinates as the sealed normals."""
    g = block["g"].copy()
    H = list(block["H"])
    for item in factors:
        if item is None:
            continue
        J, y = item
        require(J.shape == (len(y), len(point)) and np.isfinite(y).all()
                and np.isfinite(J.data).all(), "invalid aperture factor")
        precision = strength/np.hypot(1., .5*y)
        M = J.T.multiply(precision).tocsr()
        H[1] = H[1]+M@J
        g[1] -= M@(y+J@point)
    return dict(block, H=H, g=g)


def linearize(v, original, evidence, delta, local, mode):
    if not evidence:
        return original
    data, table, tips = evidence
    base = v.camera()
    B = house.basis(base, v.settings["step_seconds"])
    camera = replace(base, ctrl=base.ctrl+(B@local).reshape(-1, 3))
    g = house.translated(field(v.w), v.settings["house"], delta, v.w["metres"])
    g.core.motion_projection_threads = 1
    factors = []
    if mode != "tips":
        factors.append(paired_rows(v, g, camera, B, data, table, adjusted=mode != "raw"))
    if mode in ("both", "tips"):
        factors.append(horizontal_rows(v, g, camera, B, int(data["pid"][0]), tips))
    return add_information(original, factors, np.r_[local, delta])


def merged(views, old, evidence, start, pool, *, mode="both", scope="center", passes=5):
    cfg = views[0].settings
    sigma = np.asarray(cfg["control_sigma"])
    def reduce(v, block):
        return house.condense(block, **cfg["options"][v.mount])
    delta = np.array(start, float)
    part = [reduce(v, b) for v, b in zip(views, old)]
    history = []
    for iteration in range(passes):
        def update(k):
            v = views[k]
            if v.name not in evidence:
                return old[k], part[k]
            local = part[k]["conditional"]@np.r_[1., delta]
            block = linearize(v, old[k], evidence[v.name], delta, local, mode)
            return block, reduce(v, block)
        blocks, part = zip(*pool.map(update, range(len(views))))
        if scope == "fixed":
            slim = [dict(H=p["H"][:3, :3], g=p["g"][:3]) for p in part]
            estimate = np.r_[house.joint(slim, sigma[:3]), np.zeros(4)]
        else:
            estimate = subset_house_solution(part, sigma, [0] if scope == "center" else [])
        step = np.max(abs(estimate-delta))
        history.append(dict(mode=mode, scope=scope, iteration=iteration+1, max_step=step,
                            **dict(zip(("x", "y", "z", *house.RADII), estimate))))
        delta = estimate
        if step < .002:
            break
    return delta, blocks, part, history


def solve_camera(v, delta, block):
    """Use the standard camera guards, with the additional rows in the objective."""
    c = v.camera()
    options = v.settings["options"][v.mount]
    trial = house.guarded_step(v, c, delta, block, options)
    if trial is c:
        return trial, "unchanged"
    first, before = review.grouped(v, c, trial, delta, detail=False)
    if house.needs_correction(first):
        revised = any(r["layer"] == "revised" and r["trial_p95"] > r["base_p95"] for r in first)
        alt = house.protect(v, c, trial, delta, block, options, revised=revised)
        second, after = review.grouped(v, c, alt, delta, detail=False)
        if house.accept_change(first, second, before, after):
            return alt, "protected"
    return trial, "joint"


def replay(views, dest, delta, blocks, pool, key):
    """The original material ledger and all continuous-time checks remain unchanged."""
    from ..review.ptz_ring_check import mirror_shot
    parameters = dest/"parameters"
    parameters.mkdir(parents=True, exist_ok=True)
    index = dest/"inputs.json"
    if index.exists():
        require(read(index) == key, "different joint inputs")
    else:
        save_json(index, key)
    if not (dest/"fit.json").exists():
        def write(item):
            v, block = item
            record = house.write_trial(v, delta, parameters, solve_camera(v, delta, block))
            print(dest.name, v.name, record["mode"], flush=True)
            return v.name, record
        shots = dict(pool.map(write, zip(views, blocks, strict=True)))
        save_json(dest/"fit.json", dict(inputs=digest(index), delta_cm=delta.tolist(), shots=shots))
    summary = dest/"summary.json"
    if summary.exists():
        meta = read(summary)
        require(meta["held_out"] == 0 and all(digest(dest/k) == sha for k, sha in meta["hashes"].items())
                and read(dest/"fit.json")["inputs"] == digest(index)
                and np.allclose(meta["delta_cm"], delta, atol=1.e-9, rtol=0.), "changed replay")
    else:
        review.validate(views, dest, pool, delta)
    if "mirror.csv" not in read(summary)["hashes"]:
        records = [r for batch in pool.map(lambda v:mirror_shot(v, dest), views) for r in batch]
        if records:
            csv_file(dest/"mirror.csv", records)
            meta = read(summary)
            meta["hashes"]["mirror.csv"] = digest(dest/"mirror.csv")
            save_json(summary, meta)


def prepare(v, data, table, dest):
    path = dest/(v.name+"_cuts.npz")
    probe = tip_probe(v, table)
    tips = tip_evidence(v, table, data, probe)
    house.save(path, sample=probe, **tips, source=v.w["source_sha256"], mask=v.w["mask_sha256"],
               tb=v.w["tb"], parent=digest(dest/"vertical.csv"))
    return data, table, tips


def score_opening(v, entry, dest):
    data, table, tips = entry
    fixed, single = (aperture.trial(v, key) for key in ("fixed", "center_only"))
    controls = [(field(v.w), v.camera()), fixed, single]
    for folder in ("control", "candidate"):
        root = dest/folder
        path = root/"parameters"/(v.name+".npz")
        require(digest(path) == read(root/"fit.json")["shots"][v.name]["sha256"], "unbound opening PTZ")
        controls.append(house.load_trial(v, path))
    parts = defaultdict(list)
    for g, c in controls:
        g.core.motion_projection_threads = 1
        for adjust in (False, True):
            packet = opening_rows(data, table, adjusted=adjust)
            trace = residuals(g, packet, c, init=packet["station"], guard_ring=True)
            err = np.linalg.norm(trace["duv"], axis=1)
            require(np.isfinite(err).all(), "incomplete arc replay")
            for label, where in (("all", slice(None)), ("upper", data["side"] == 0),
                                 ("lower", data["side"] == 1), ("new", data["fresh"])):
                parts[("calibrated_" if adjust else "raw_")+label].append(err[where])
        use = tips["use"]
        if not use.any():
            continue
        idx = tips["frame"][use]
        traces = list(aperture.projected(g, c, idx, [int(data["pid"][0])]))
        require(len(traces) == len(idx), "incomplete horizontal replay")
        q = np.array([aperture.conic(t[0]) for _, t in traces])
        pred = q[:, :1]+q[:, 2:3]*SIDES
        for key in ("inferred", "visible"):
            vec = tips[key][use]-pred
            parts[key].append(abs(vec).ravel())
            parts[key+"_left"].append(abs(vec[:, 0]))
            parts[key+"_right"].append(abs(vec[:, 1]))
            parts[key+"_midpoint"].append(abs(vec.mean(1)))
            parts[key+"_halfwidth"].append(abs(vec[:, 1]-vec[:, 0])*.5)
    return {key:np.column_stack(vals) for key, vals in parts.items() if len(vals[0])}


def opening_report(views, evidence, dest, pool):
    active = [v for v in views if v.name in evidence]
    groups = defaultdict(list)
    rows, ends = [], []
    for v, parts in zip(active, pool.map(lambda v:score_opening(v, evidence[v.name], dest), active), strict=True):
        tips = evidence[v.name][2]
        for i, j in enumerate(tips["frame"]):
            x, y, a, b, _ = tips["curve"][i]
            row = dict(name=v.name, programme=v.pg, mount=v.mount, frame=j, pts=tips["pts"][i],
                       cx=x, cy=y, rx=a, ry=b, paired=int(tips["paired"][i]), both=int(tips["both"][i]),
                       admitted=int(tips["use"][i]), blue_cuts=int(tips["stripe"][i]))
            for which, tag in enumerate(("left", "right")):
                for method in ("raw", "adjusted"):
                    if tips[method+"_ok"][i, which]:
                        row[method+"_"+tag] = x+SIDES[which]*tips[method][i, which, 0]
                if tips["paired"][i]:
                    row["light_"+tag] = tips["visible"][i, which]
                if tips["use"][i]:
                    row["tip_"+tag] = tips["inferred"][i, which]
                    row.update(sigma=tips["sigma"][i], spread=tips["spread"][i], ratio=tips["estimates"][i, 0])
            ends.append(row)
        for label in ("all", v.mount, v.pg, v.name):
            for key, vals in parts.items():
                groups[label, key].append(vals)
    for (label, material), batches in groups.items():
        data = np.vstack(batches)
        row = dict(group=label, material=material, n=len(data))
        for tag, col in zip(("current", "previous_fixed", "previous_center", "control", "candidate"),
                            data.T, strict=True):
            row[tag+"_p50"], row[tag+"_p95"], row[tag+"_p99"] = np.percentile(col, [50, 95, 99])
            row[tag+"_ge8"] = int((col >= 8.).sum())
        rows.append(row)
    csv_file(dest/"endpoints.csv", ends)
    csv_file(dest/"opening.csv", rows)


def run(views, ref, workers):
    dest = (ref/"opening_joint").resolve()
    require(dest.parent == ref and workers > 0, "invalid opening trial")
    dest.mkdir(exist_ok=True)
    bank = inputs(views, ref)
    normals = {v.name:digest(house.normal_file(v)) for v in views}
    require(normals == read(ref/"radii_center"/"inputs.json")["normals"], "changed original equations")
    base = dict(verified=digest(ref/"aperture"/"summary.json"), normals=normals,
                implementation=digest(Path(__file__)))
    index = dest/"inputs.json"
    if index.exists():
        require(read(index) == base, "opening trial has different inputs")
    else:
        save_json(index, base)
    records = {v.name:(v, packet(bank, k)) for k, v in enumerate(views) if (bank["shot_id"] == k).any()}
    rows = calibrate([r for v, data in records.values() for r in vertical(v, data)])
    vertical_report(rows, dest)
    by_shot = defaultdict(list)
    for row in rows:
        by_shot[row["name"]].append(row)
    print("paired exposures", len(rows), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        evidence = dict(zip(records, pool.map(lambda k:prepare(*records[k], by_shot[k], dest), records)))
        total = int(sum(t["use"].sum() for d, tab, t in evidence.values()))
        fresh = int(bank["fresh"].sum())
        print("new edge positions and tip pairs", fresh, total, flush=True)
        key = dict(inputs=digest(index), vertical=digest(dest/"vertical.csv"),
                   horizontal={k:digest(dest/(k+"_cuts.npz")) for k in records},
                   new_positions=fresh, tip_pairs=total)
        old = list(pool.map(house.equations, views))
        start = read(ref/"fit.json")["delta_cm"]
        iterations = []
        for arm, scope in (("candidate", "center"), ("control", "fixed")):
            delta, blocks, _, history = merged(views, old, evidence, start, pool, scope=scope)
            iterations.extend(history)
            print(arm, delta, flush=True)
            csv_file(dest/"iterations.csv", iterations)
            replay(views, dest/arm, delta, blocks, pool, dict(key, scope=scope))
        opening_report(views, evidence, dest, pool)
        for mode, scope in (("raw", "center"), ("paired", "center"), ("tips", "center"), ("both", "all")):
            _, _, _, history = merged(views, old, evidence, start, pool, mode=mode, scope=scope, passes=7)
            iterations.extend(history)
        csv_file(dest/"iterations.csv", iterations)
    files = ("vertical.csv", "vertical_groups.csv", "iterations.csv", "opening.csv", "endpoints.csv",
             "candidate/summary.json", "control/summary.json")
    save_json(dest/"summary.json", dict(**key, hashes={k:digest(dest/k) for k in files}, held_out=0,
              programmes=len(set(v.pg for v in views)), frames=len(rows), stable_points=len(bank["frame"])))
    return 0
