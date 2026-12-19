"""Native paired reads of the light opening inside a painted house."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_edges as edges
from . import ptz_house_print as optics
from .ptz_geometry import residuals
from .ptz_inputs import digest, frames, read, require
from .ptz_ring_check import conic
from .ptz_report import csv_file
from ..session import ptz_house_fit as fit

# Search addresses are fractions of the surrounding ink, not of the unknown hole.
COLUMNS = np.arange(-9, 10)*.034
STRIPS = np.array([-5, -2, 0, 2, 5])
BODY = ("center", "inner", "middle", "outer")


def projected(f, c, indices, keys):
    """Conics for addressing the source, not for final residuals."""
    xyz = np.vstack([f.exact(f.keys[p], np.arange(48)/48.) for p in keys])
    for start in range(0, len(indices), 192):
        idx = indices[start:start+192]
        q = c.project(f.core, np.repeat(idx, len(xyz)), np.tile(xyz, (len(idx), 1)))
        uv = q["uv"].reshape(len(idx), len(keys), 48, 2)
        ok = ~q["status"].reshape(len(idx), -1).any(axis=1)
        for j, u in zip(idx[ok], uv[ok]):
            yield int(j), u


def candidates(f, c, ids):
    """Screen every native exposure, including ones with no legacy readings."""
    work = []
    for j, (u,) in projected(f, c, np.arange(len(c.pts)), ids[1:2]):
        lo, hi = u.min(0), u.max(0)
        if (hi < 4).any() or (lo > [1915, 1075]).any():
            continue
        curve = conic(u)
        if curve is None:
            continue
        x, y, a, b, k = curve
        if -a*.36 < x < 1919+a*.36 and -b*.45 < y < 1079+b*.45 and b >= 6. and a >= 45.:
            work.append(j)
    grid = {}
    for j, traces in projected(f, c, np.array(work, int), ids):
        curves = [conic(u) for u in traces]
        if all(z is not None for z in curves):
            grid[j] = np.array(curves)
    return grid


def peak(smooth, derivative, dy, lo, hi, sign, *, floor=3.):
    """Find the strongest signed peak, retaining subpixel source positions and contrast."""
    q = sign*derivative
    ok = (dy >= np.asarray(lo)[..., None]) & (dy <= np.asarray(hi)[..., None])
    idx = np.argmax(np.where(ok, q, -np.inf), axis=-1)
    inside = (idx >= 4) & (idx < len(dy)-4) & ok.any(-1)
    idx = idx.clip(4, len(dy)-5)
    def at(v, off):
        return np.take_along_axis(v, idx[..., None]+off, axis=-1)[..., 0]
    left, height, right = at(q, -1), at(q, 0), at(q, 1)
    offset = .5*(right-left)/np.maximum(2.*height-left-right, 1.e-9)
    contrast = sign*(at(smooth, 4)-at(smooth, -4))
    valid = (inside & (height >= .55) & (contrast >= floor) & (abs(offset) <= .501)
             & (height >= left) & (height >= right))
    return dy[idx]+offset.clip(-.5, .5), contrast, height, valid


def verify_columns(values, valid, extent=1.65):
    coherent = valid & (abs(values-values[:, 2:3]) <= extent)
    return (coherent[:, 2] & (coherent.sum(1) >= 4) & coherent[:, :2].any(1) & coherent[:, 3:].any(1))


def measure(image, boxes, curve, *, start_bias=0., recenter=False):
    """Measure the two independent light transitions inside a dark interval."""
    cx, cy, a, b, shear = curve
    x = np.rint(cx+a*COLUMNS).astype(int)
    xx = x[:, None]+STRIPS
    y0 = np.rint(cy+shear*(xx-cx)/a+start_bias).astype(int)
    half = int(np.ceil(b*1.42))+6
    dy = np.arange(-half, half+1)
    y = y0[..., None]+dy
    h, w = image.shape
    values = image[y.clip(0, h-1), xx[..., None].clip(0, w-1)]
    smooth = gaussian_filter1d(values.astype(float), .95, axis=-1)
    grad = np.gradient(smooth, axis=-1)
    points = np.c_[xx.ravel(), y0.ravel()]
    def clear(radius):
        visible = (xx >= 1) & (xx < w-1) & (y0-radius >= 1) & (y0+radius < h-1)
        visible &= ~edges.footprint(points, np.array([1., radius]), boxes).reshape(xx.shape)
        sub = values[..., abs(dy) <= radius]
        return visible & (sub.min(-1) > 100) & (sub.max(-1) < 244)
    inside = clear(.58*b+4)
    visible = clear(1.22*b+4)
    actual = b*np.sqrt(np.maximum(.01, 1.-((xx-cx)/a)**2))
    reach = max(.27*b, 4.5) if recenter else .27*b
    rim = [peak(smooth, grad, dy, s*actual-reach, s*actual+reach, s, floor=6.) for s in (-1., 1.)]
    lo, hi = -.59*b, .59*b
    if recenter:
        first, last = rim[0][0], rim[1][0]
        mid = .5*(first+last)
        half = np.minimum(.34*(last-first), .5*(last-first)-3.)
        lo, hi = mid-half, mid+half
    edge = [peak(smooth, grad, dy, lo, hi, s) for s in (1., -1.)]
    verts = []
    for hits, vis in ((edge, inside), (rim, visible)):
        for d, amp, gradmax, valid in hits:
            reliable = verify_columns(y0+d, valid & vis)
            verts.append(np.column_stack((y0[:, 2]+d[:, 2], amp[:, 2], gradmax[:, 2], reliable)))
    readings = np.stack(verts, axis=1)
    y1, y2, left, right = readings[:, :, 0].T
    flags = readings[:, :, 3].astype(bool)
    surrounds = (flags[:, 2:].all(1) & (right-left > 1.4*b)
                 & (y1-left > 4.) & (right-y2 > 4.))
    # Never replace a missing side with a reflection of the one that was read.
    pair = surrounds & flags[:, :2].all(1) & (y2-y1 >= 4.5)
    return x, readings, pair


def temporal(stamps, step, reads, pairs, curves):
    """Check the observed transitions on both sides in time without bridging a cut."""
    q = curves[:, 1]
    expected = q[:, 1, None]+q[:, 4, None]*COLUMNS
    offset = reads[:, :, :2, 0]-expected[..., None]
    bilateral = np.zeros((*pairs.shape, 2), bool)
    for gap in (1, 2):
        i, j = np.arange(len(stamps)-gap), np.arange(gap, len(stamps))
        valid = (stamps[j] > stamps[i]) & (stamps[j]-stamps[i] <= 2*step)
        agreement = np.max(abs(offset[i]-offset[j]), axis=-1) < 1.65
        bilateral[i, :, 1] |= valid[:, None] & agreement & pairs[j]
        bilateral[j, :, 0] |= valid[:, None] & agreement & pairs[i]
    return pairs & bilateral.all(-1)


def read_shot(v, out, manifest):
    path = v.out/"parameters"/(v.name+".npz")
    require(digest(path) == manifest["shots"][v.name]["sha256"], "different aperture seed")
    f, c = fit.load_trial(v, path)
    f.core.motion_projection_threads = 1
    labels = [p["label"] for p in f.paths.values()]
    ids = np.array([labels.index(v.settings["house"]+":"+k) for k in BODY])
    grid = candidates(f, c, ids)
    clock = np.array(sorted(grid), int)
    stamp = c.pts[clock]
    name = out/(v.name+"_reads.npz")
    if not len(clock):
        return v.name, len(c.pts), 0, 0, 0
    curves = np.stack([grid[j] for j in clock])
    masks = edges.mask_data(v)
    dims = (len(clock), len(COLUMNS))
    visible = np.zeros(len(clock), bool)
    reads = np.full((*dims, 4, 4), np.nan)
    cols = np.zeros(dims, int)
    pairs = np.zeros(dims, bool)
    for start, end in edges.intervals(np.isin(np.arange(len(c.pts)), clock)):
        for h, planes, gate in frames(v.w, c.pts[start:end]):
            j = start+h
            if j not in grid:
                continue
            boxes = edges.occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            i = np.searchsorted(clock, j)
            visible[i] = True
            cols[i], reads[i], pairs[i] = measure(planes[0], boxes, curves[i, 1])
    stable = temporal(stamp, v.w["step"], reads, pairs, curves)
    fit.save(name, clock=clock, pts=stamp, tb=v.w["tb"], curves=curves, cols=cols, reads=reads,
             mask_ok=visible, pairs=pairs, stable=stable, paths=ids, source=v.w["source_sha256"],
             mask=v.w["mask_sha256"], seed=digest(path), policy=v.settings["policy"])
    return v.name, len(c.pts), len(clock), int(pairs.sum()), int(stable.sum())


def guard_shot(v, out):
    """Exclude competing ice, retain the rejected distances and the original samples."""
    with np.load(out/(v.name+"_reads.npz")) as data:
        z = dict(data)
    g, c = fit.load_trial(v, v.out/"parameters"/(v.name+".npz"))
    g.core.motion_projection_threads = 1
    ii, hh = np.where(z["stable"])
    if not len(ii):
        return
    x = z["cols"][ii, hh]
    uv = np.c_[x.repeat(2), z["reads"][ii, hh, :2, 0].ravel()]
    distance, rival = edges.other_ice(g, c, z["clock"][ii].repeat(2), uv, z["paths"])
    station = np.full((len(ii), 2), np.nan)
    angles = np.arange(512)/512.
    xyz = g.exact(g.keys[z["paths"][0]], angles)
    for i in np.unique(ii):
        at = ii == i
        q = c.project(g.core, np.full(len(xyz), z["clock"][i]), xyz)
        if not q["status"].any():
            station[at] = edges.intersections(q["uv"], x[at])[:, :, 1].T % 1.
    clear = np.zeros_like(z["stable"])
    clear[ii, hh] = (distance.reshape(-1, 2).min(1) > 2.) & np.isfinite(station).all(1)
    use = clear & (clear.sum(1, keepdims=True) >= 3)
    fit.save(out/(v.name+"_guard.npz"), distance=distance.reshape(-1, 2), rival=rival.reshape(-1, 2),
             station=station, clear=clear, use=use, parents=digest(out/(v.name+"_reads.npz")))
    return v.name, len(ii), int(clear.sum()), int(use.sum()), int(use.any(1).sum())


VARIANTS = {"fixed": ".", "center_only": "radii_center", "free": "all_programmes"}


def trial(v, name):
    root = v.out/VARIANTS[name]
    path = root/"parameters"/(v.name+".npz")
    meta = read(root/"fit.json")
    require(meta["inputs"] == digest(root/"inputs.json") and
            meta["shots"][v.name]["sha256"] == digest(path), "unbound aperture comparison")
    return fit.load_trial(v, path)


def existing(v, f, c):
    """All acquired addresses, including the previous source rescan and old editions."""
    for batch, edition, a, st in fit.packets(v, f, c):
        center = [p["label"] for p in edition.paths.values()].index(v.settings["house"]+":center")
        def locations(rows):
            m = rows["path"] == center
            return np.c_[rows["frame"][m], rows["uv"][m]]
        yield locations(a)
        if batch != "current":
            continue
        z = fit.replay.arrays(edges.edge_file(v))
        if "row" in z:
            revised, _ = edges.apply(z, a, st)
            yield locations(revised)
            extra = edges.supplement(z, revised) if "renew" in z else None
            if extra is not None:
                yield locations(extra)
        if v.name in v.settings["print_control"]["rescan"]:
            data = fit.replay.arrays(edges.scan_file(v))
            yield locations({k[7:]:x for k,x in data.items() if k.startswith("direct_")})


def novelty(frame, uv, known):
    """Same exposure only, compare individual edges against all earlier points."""
    from scipy.spatial import cKDTree
    keys = np.c_[frame, uv]
    scale = np.array([100., 1., 1.])
    fresh = cKDTree(known*scale).query_ball_point(keys*scale, 3., return_length=True) == 0
    index = cKDTree(keys*scale)
    for i in range(len(keys)):
        if fresh[i]:
            ids = index.query_ball_point(keys[i]*scale, 3.)
            fresh[[j for j in ids if j > i]] = False
    return fresh


def checked(v, out):
    data = out/(v.name+"_reads.npz")
    z = fit.replay.arrays(data)
    guard = fit.replay.arrays(out/(v.name+"_guard.npz"))
    require(digest(data) == str(guard["parents"]) and str(z["source"]) == v.w["source_sha256"]
            and str(z["mask"]) == v.w["mask_sha256"] and str(z["policy"]) == v.settings["policy"]
            and np.array_equal(z["pts"], v.camera().pts[z["clock"]])
            and str(z["seed"]) == digest(v.out/"parameters"/(v.name+".npz")), "different read addresses")
    return z, guard


def evaluate(v, out):
    z, guard = checked(v, out)
    i, h = np.where(guard["use"])
    if not len(i):
        return
    f, c = fit.field(v.w), v.camera()
    known = np.vstack(list(existing(v, f, c)))
    st = guard["station"][guard["use"][z["stable"]]].ravel()
    stamp = z["clock"][i].repeat(2)
    uv = np.c_[z["cols"][i, h].repeat(2), z["reads"][i, h, :2, 0].ravel()]
    fresh = novelty(stamp, uv, known)
    n = len(stamp)
    a = dict(row=np.arange(n), frame=stamp, path=np.full(n, z["paths"][0]), station=st, uv=uv,
             radius=np.full(n, .09), keep=np.ones(n, bool), fixed=np.zeros(n, bool))
    errors = {}
    for key in ("base", *VARIANTS):
        g, t = (f, c) if key == "base" else trial(v, key)
        g.core.motion_projection_threads = 1
        result = residuals(g, a, t, init=st, guard_ring=True)
        require(np.isfinite(result["duv"]).all(), "nonfinite central opening projection")
        errors["error_"+key] = np.linalg.norm(result["duv"], axis=1)
    a["pid"] = a.pop("path")
    fit.save(out/(v.name+"_direct.npz"), **a, fresh=fresh, pts=c.pts[stamp], column=h.repeat(2),
             side=np.arange(n) % 2, **errors, known=len(np.unique(known, axis=0)),
             parent=digest(out/(v.name+"_guard.npz")))
    return v.name, n, int(fresh.sum()), int(len(np.unique(stamp[fresh]))), [
        round(float(np.percentile(e, 95)), 2) for e in errors.values()]


# Keep the optical reference independent of the opening. The blue annulus
# already includes common ice, lens, motion, sampling and codec blur.
ARMS = ("nominal", "scale", "spread", "radius", "both", "axes", "unscaled", "plane", "narrow", "wide")
PARAM = ("dx", "dy", "level", "gx", "gy", "contrast", "contrast_y",
         "ratio", "variance", "aspect", "xx", "xy", "yy", "loss", "mad", "sigma", "ok")


def light(p, x, y, shape, ref, jac=False):
    """Additional isotropic object-plane variance, projected with the local scale."""
    cx, cy, rx, ry, k = shape
    sx, sy, bx, by = ref
    u = (x[:, None]-cx)/rx
    v = (y[None, :]-cy-k*u)/ry
    ax, ay = rx*sx, ry*sy
    width = np.sqrt(bx**2+ax**2*p[8])
    height = np.sqrt(by**2+ay**2*p[8])
    disk = cx+p[0], cy+p[1], ax*p[7], ay*(p[7]+p[9]), k*sx*p[7]
    value, d = optics.disk(x, y, disk, width, height, jac)
    gain = p[5]*(1.+v*p[6])
    if not jac:
        return p[2]+p[3]*u+p[4]*v+gain*value+p[10]*u*u+p[11]*u*v+p[12]*v*v
    return np.stack([gain*d[0], gain*d[1], np.ones_like(value), u+0.*v, v,
                     value*(1.+v*p[6]), value*v*p[5],
                     gain*(ax*d[2]+ay*d[3]+k*sx*d[4]),
                     gain*(.5*ax*ax/width*d[5]+.5*ay*ay/height*d[6]), gain*ay*d[3],
                     u*u+0.*v, u*v, v*v], axis=-1)


RADIUS_GRID = (.65, .725, .80, .84, .875, .95, 1., 1.05, 1.125)
SPREAD_GRID = (0., .1, .2, .3)


def photo(x, y, data, mask, shape, ref, start, *, profile=False):
    """Nested fits at identical pixels. Marginalize translation and local illumination in every arm."""
    from scipy.optimize import least_squares
    rx, ry = shape[2:4]
    observed = data[mask]
    dark, bright = np.percentile(observed, [20, 90])
    init = np.r_[start, dark, 0., 0., max(4., bright-dark), 0., 1., 0., 0., 0., 0., 0.]
    # The coefficient bound keeps reflected contrast positive over the entire crop.
    top = np.array([.75*rx, max(6., ry), 245., 14., 14., 52., .49, 1.42, .25, .29, 6., 6., 6.])
    low = -top
    low[[2, 5, 7, 8]] = [105., 1., .38, 0.]
    results = {}
    modes = (("nominal", [], None), ("scale", [], "nominal"),
             ("spread", [8], "scale"), ("radius", [7], "scale"),
             ("both", [7, 8], "radius"), ("axes", [7, 9], "radius"),
             ("unscaled", [7], "radius"), ("plane", [7], "radius"),
             ("narrow", [7], "radius"), ("wide", [7], "radius"))
    if profile:
        modes += tuple(((r, s), [], "radius") for r in RADIUS_GRID for s in SPREAD_GRID)
    for arm, extra, previous in modes:
        core = ref if arm not in ("nominal", "unscaled") else (1., 1., *ref[2:])
        if arm in ("narrow", "wide"):
            core = (*ref[:2], *(np.asarray(ref[2:])*(.75 if arm == "narrow" else 1.25)))
        active = np.array([*range(7), *extra, *([] if arm == "plane" else [10, 11, 12])])
        t = init.copy() if not previous else results[previous][:13].copy()
        if arm == "plane":
            t[10:] = 0.
        if isinstance(arm, tuple):
            t[7:9] = (arm[0], arm[1]**2)
        if 8 in extra:
            t[8] = .01
        def fun(a):
            t[active] = a
            residual = light(t, x, y, shape, core)[mask]-observed
            return np.r_[residual, 2.*t[6]]
        def jac(a):
            t[active] = a
            j = light(t, x, y, shape, core, True)[mask][:, active]
            return np.vstack((j, 2.*(active == 6)))
        r = least_squares(fun, np.clip(t[active], low[active], top[active]), jac=jac,
                          bounds=(low[active], top[active]), loss="soft_l1", f_scale=1.6,
                          x_scale="jac", ftol=2.e-5, max_nfev=30)
        t[active] = r.x
        err = r.fun[:-1]
        mad = np.median(abs(err))
        loss = np.mean(2.*1.6**2*(np.hypot(1., err/1.6)-1.))
        sigma = np.sqrt(max(0., np.linalg.pinv(r.jac.T@r.jac)[7, 7]))*max(1., 1.48*mad) if 7 in extra else 0.
        results[arm] = np.r_[t, loss, mad, sigma, int(r.success)]
    values = np.array([results[name] for name in ARMS])
    if not profile:
        return values
    return values, np.array([[results[r, s][[13, 16]] for s in SPREAD_GRID] for r in RADIUS_GRID])


def reference_rows(v, z):
    """Use the independent blue ring's native axes, converted to the chosen PTZ seed."""
    f, c = fit.field(v.w), v.camera()
    raw = fit.readings(v, f, c)
    path = optics.calibration_path(v, fit.optics_root(v))
    if not len(raw):
        return {}
    require(path.exists(), "missing optical control")
    op = optics.acquire(v, f, c, raw, path.parent)
    ok = op["outer"] & fit.print_quality(op["variable"])
    result = {}
    for row, sol in zip(raw[ok], op["variable"][ok]):
        j = int(row[0])
        i = np.searchsorted(z["clock"], j)
        if i == len(z["clock"]) or z["clock"][i] != j:
            continue
        projected_axes = z["curves"][i, 3, 2:4]
        scale = row[9:11]*(1.+sol[2:4])/projected_axes
        require(j not in result and min(scale) > 0., "duplicate or invalid blue reference")
        result[j] = np.r_[scale, sol[6:8]]
    return result


def pixels(image, boxes, shape):
    """Common native lattice, with support in all four quadrants; exclude the red band's rim."""
    cx, cy, rx, ry, k = shape
    x = np.arange(max(1, round(cx-2*rx)), min(1919, round(cx+2*rx)), max(1, round(rx/16)))
    height = 2.*(ry+abs(k))
    y = np.arange(max(1, round(cy-height)), min(1079, round(cy+height)))
    data = image[y, x[:, None]].astype(float)
    u = (x[:, None]-cx)/rx
    v = (y-cy-k*u)/ry
    rad = np.hypot(u, v)
    mask = (data > 106) & (data < 244) & (rad <= 1.94)
    for x0, y0, x1, y1 in boxes:
        mask &= ~((x[:, None] >= x0-2) & (x[:, None] <= x1+2) & (y >= y0-2) & (y <= y1+2))
    for sx in (-1, 1):
        for sy in (-1, 1):
            region = (sx*u > 0.) & (sy*v > 0.) & (rad < 1.6)
            if (mask & region).sum() < max(30, .65*region.sum()):
                return None
    return x, y, data, mask


def experiment(v, out):
    z, guard = checked(v, out)
    use = guard["use"]
    ref = reference_rows(v, z)
    c = v.camera()
    masks = edges.mask_data(v)
    idx = np.flatnonzero(use.any(1) & np.isin(z["clock"], list(ref)))
    stamps = z["clock"][idx]
    fits = np.full((len(idx), len(ARMS), len(PARAM)), np.nan)
    grid = np.full((len(idx), len(RADIUS_GRID), len(SPREAD_GRID), 2), np.nan)
    n = np.zeros(len(idx), int)
    for a, b in edges.intervals(np.isin(np.arange(len(c.pts)), stamps)):
        for h, planes, gate in frames(v.w, c.pts[a:b]):
            j = a+h
            m = int(np.searchsorted(stamps, j))
            if m == len(idx) or stamps[m] != j:
                continue
            i = idx[m]
            boxes = edges.occlusions(v, c, masks, j, gate)
            require(boxes is not None, "missing aperture mask")
            curve = z["curves"][i, 0]
            part = pixels(planes[0], boxes, curve)
            if part is None:
                continue
            n[m] = part[-1].sum()
            mid = z["reads"][i, use[i], :2, 0].mean(1)
            u = (z["cols"][i, use[i]]-curve[0])/curve[2]
            dy = np.median(mid-curve[1]-curve[4]*u)
            fits[m], grid[m] = photo(*part, curve, ref[j], [0., dy], profile=True)
    # Status is retained for every arm. Common-support comparison includes
    # weak fits too, so a disfavoured model cannot prune its own failures.
    fit.save(out/(v.name+"_photo.npz"), clock=stamps, pts=c.pts[stamps], index=idx, pixels=n,
             grid=grid, radius_grid=RADIUS_GRID, spread_grid=SPREAD_GRID,
             values=fits, ref=np.asarray([ref[j] for j in stamps]).reshape(-1, 4), arms=ARMS, columns=PARAM,
             parent=digest(out/(v.name+"_guard.npz")))
    return v.name, len(idx), int((n>0).sum())


def stripe_width(image, x, upper, lower):
    """Vertical effective blur of an independent dark stripe. No opening pixels."""
    from scipy.optimize import least_squares
    from scipy.special import ndtr
    span = np.median(lower-upper)
    margin = min(10, int(.65*span))
    if margin < 4:
        return np.full(5, np.nan)
    dy = np.arange(-margin, round(span)+margin+1)
    y = upper[:, None]+dy
    yi = np.floor(y).astype(int)
    if yi.min() < 0 or yi.max()+1 >= len(image):
        return np.full(5, np.nan)
    w = y-yi
    profile = np.median((1.-w)*image[yi, x[:, None]]+w*image[yi+1, x[:, None]], axis=0)
    def error(t):
        start, end, sigma, level, slope, amplitude = t
        return (level+slope*(dy/span-.5)-amplitude*(ndtr((dy-start)/sigma)-ndtr((dy-end)/sigma))
                -profile)
    b = min(span*.32, 3.)
    r = least_squares(error, [0., span, 1.8, 180., 0., 20.], loss="soft_l1", f_scale=1.5,
                      bounds=([-b, span-b, .55, 100., -14., 3.], [b, span+b, 7., 244., 14., 90.]),
                      max_nfev=24, ftol=1.e-4)
    return np.r_[r.x[2], r.x[5], np.median(abs(r.fun)), r.x[1]-r.x[0], int(r.success)]


def independent(v, out):
    """Recheck start sensitivity and both blue spans on the same native columns."""
    z, guard = checked(v, out)
    g, c = trial(v, "fixed")
    masks = edges.mask_data(v)
    use = guard["use"]
    repeat = np.zeros((*use.shape, 2), bool)
    anchored = np.zeros_like(repeat)
    blue = np.full((*use.shape, 2), np.nan)
    widths = np.full((len(use), 2, 5), np.nan)
    idx = np.flatnonzero(use.any(1))
    for a, b in edges.intervals(np.isin(np.arange(len(c.pts)), z["clock"][idx])):
        for h, planes, gate in frames(v.w, c.pts[a:b]):
            j = a+h
            i = np.searchsorted(z["clock"], j)
            if i == len(use) or z["clock"][i] != j or not use[i].any():
                continue
            boxes = edges.occlusions(v, c, masks, j, gate)
            require(boxes is not None, "missing mask on repeat")
            image = planes[0]
            for k, offset in enumerate((-2., 2.)):
                for recenter, target in ((False, repeat), (True, anchored)):
                    _, vals, ok = measure(image, boxes, z["curves"][i, 1], start_bias=offset, recenter=recenter)
                    delta = abs(vals[:, :2, 0]-z["reads"][i, :, :2, 0])
                    target[i, :, k] = ok & (delta.max(1) <= .6)
            x = z["cols"][i]
            check = edges.measure(g, c, j, z["paths"][::-1], x, image, boxes)
            ok = (use[i] & check["pair"][:, [0, 7]].all(1)
                  & (check["support"][:, [0, 1, 6, 7]] >= 4).all(1))
            if not ok.any():
                continue
            y, pred = check["peak"][ok], check["y"][ok]
            for k in (0, 1):
                blue[i, ok, k] = (y[:, 7-k]-y[:, k])/(pred[:, 7-k]-pred[:, k])
            if ok.sum() >= 3:
                for k, left in enumerate((0, 6)):
                    widths[i, k] = stripe_width(image, x[ok], y[:, left], y[:, left+1])
    fit.save(out/(v.name+"_check.npz"), repeat=repeat, anchored=anchored, blue=blue, widths=widths,
             parent=digest(out/(v.name+"_guard.npz")))
    return v.name, int(use.sum()), int((use & repeat.all(2)).sum()), int((use & anchored.all(2)).sum()), int(
        (np.isfinite(blue[:, :, 0]).sum(1) >= 3).sum())


def binding(views, ref):
    """Require all tested PTZ packages to belong to this exact full-programme solution."""
    inputs = digest(ref/"inputs.json")
    key = {}
    names = {v.name for v in views}
    require(len(views) == len(names) and "print_control" in views[0].settings,
            "aperture needs the print and radius controls")
    for name, folder in VARIANTS.items():
        root = (ref/folder).resolve()
        require(root == ref or root.parent == ref, "house comparison folder")
        meta = read(root/"fit.json")
        key[name] = digest(root/"fit.json")
        require(meta["inputs"] == digest(root/"inputs.json") and names == set(meta["shots"]),
                "aperture programme scope")
        if name != "fixed":
            expected = read(root/"inputs.json")
            require(expected["reference"] == inputs and expected["pool"] == "all"
                    and expected.get("free_radii") == (["center"] if name == "center_only" else None),
                    "aperture comparison edition")
        for v in views:
            require(meta["shots"][v.name]["sha256"] == digest(root/"parameters"/(v.name+".npz")),
                    "different aperture coefficients")
    return key


def collect(v, out, seed):
    name, n, seen, pairs, stable = read_shot(v, out, seed)
    row = dict(name=name, programme=v.pg, shot=v.shot, mount=v.mount, exposures=n,
               visible=seen, pairs=pairs, stable=stable, clear=0, matched=0, accepted=0,
               direct=0, fresh=0, anchored=0, repeat=0, blue=0, optical=0, fitted=0)
    if stable:
        _, _, row["clear"], row["matched"], row["accepted"] = guard_shot(v, out)
    if row["matched"]:
        _, row["direct"], row["fresh"], _, _ = evaluate(v, out)
        _, _, row["repeat"], row["anchored"], row["blue"] = independent(v, out)
        _, row["optical"], row["fitted"] = experiment(v, out)
    return row


def acquire(views, ref, workers):
    from .ptz_audit import save_json
    out = (ref/"aperture").resolve()
    require(out.parent == ref and workers > 0, "aperture output or worker count")
    key = binding(views, ref)
    out.mkdir(exist_ok=True)
    seed = read(ref/"fit.json")

    try:
        from threadpoolctl import threadpool_limits
        blas = threadpool_limits(1, user_api="blas")
    except ImportError:
        from contextlib import nullcontext
        blas = nullcontext()

    def task(v):
        row = collect(v, out, seed)
        if row["matched"]:
            print(v.name, row["accepted"], row["anchored"], row["fitted"], flush=True)
        return row
    with blas, ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(task, views))
    csv_file(out/"coverage.csv", records)
    save_json(out/"parents.json", key)
    return records


def vertical(z, guard, control):
    """One summary per exposure. Keep the midpoint separate from the visible half chord."""
    for i in np.flatnonzero(guard["use"].any(1)):
        m = guard["use"][i]
        central = m & (abs(COLUMNS) <= .17)
        blue = control["blue"][i, m]
        blue = blue[np.isfinite(blue).all(1)]
        width = control["widths"][i]
        valid = (width[:, 4] == 1) & (width[:, 1] > 7.) & (width[:, 2] < .2*width[:, 1])
        opening, ink = z["curves"][i, :2]
        row = dict(frame=z["clock"][i], pts=z["pts"][i], pairs=m.sum(), joint=central.sum(),
                   resolved=bool(m[COLUMNS < 0].any() and m[COLUMNS > 0].any()), projected_b=opening[3],
                   anchored=control["anchored"][i, m].all(1).sum(), blue_columns=len(blue))
        if len(blue) >= 3:
            row.update(blue_outer=np.median(blue[:, 0]), blue_middle=np.median(blue[:, 1]))
        if valid.all():
            row.update(upper_sigma=width[0, 0], lower_sigma=width[1, 0])
        if central.sum() >= 3:
            x = z["cols"][i, central]
            top, bottom, outer_top, outer_bottom = z["reads"][i, central, :, 0].T
            uc, ur = (x-opening[0])/opening[2], (x-ink[0])/ink[2]
            red_scale = (outer_bottom-outer_top)/(2*ink[3]*np.sqrt(1.-ur*ur))
            center = (top+bottom)*.5-(opening[1]+uc*opening[4])
            surround = (outer_top+outer_bottom)*.5-(ink[1]+ur*ink[4])
            half = (bottom-top)*.5/opening[3]
            row.update(red_scale=np.median(red_scale), mid_px=np.median(center),
                       relative_mid_px=np.median(center-surround), visible_ratio=np.median(np.hypot(half, uc)),
                       red_ratio=np.median(np.hypot(half/red_scale, uc)),
                       upper_contrast=np.median(z["reads"][i, central, 0, 1]),
                       lower_contrast=np.median(z["reads"][i, central, 1, 1]))
            if "blue_outer" in row:
                row["blue_ratio"] = np.median(np.hypot(half/row["blue_outer"], uc))
        yield row


def reliable_pairs(use, anchored):
    """Retain both halves of a pair, including previously acquired pixels for paired analysis."""
    repeat = anchored.all(2) & use
    return repeat & (repeat.sum(1, keepdims=True) >= 3)


def photo_quality(r):
    return ((r[:, 16] == 1.) & (r[:, 5] > 6.) & (r[:, 14] < .2*r[:, 5]) &
            (r[:, 15] < .08) & (abs(r[:, 6]) < .489) & (r[:, 7] > .381) & (r[:, 7] < 1.419))


def sensitivity(parts):
    """Profile common ratios under different measurement-quality and pooling choices."""
    def best(label, subset, loss, n):
        i, j = np.unravel_index(loss.argmin(), loss.shape)
        nominal = RADIUS_GRID.index(1.)
        return dict(subset=subset, group=label, n=n, ratio=RADIUS_GRID[i], spread=SPREAD_GRID[j],
                    loss=loss[i, j], nominal=loss[nominal, 0], spread_only=loss[nominal].min(),
                    radius_only=loss[:, 0].min(),
                    **{"r"+str(round(1000*r)):v.min() for r, v in zip(RADIUS_GRID, loss)})
    for tag, programmes in parts.items():
        means, values = [], []
        for name, batches in programmes.items():
            a = np.concatenate(batches)
            if len(a):
                values.append(a)
                means.append(a.mean(0))
                yield best(name, tag, means[-1], len(a))
        if means:
            yield best("programmes", tag, np.mean(means, axis=0), len(means))
            a = np.concatenate(values)
            yield best("pooled", tag, a.mean(0), len(a))


def summaries(views, out, coverage):
    from .ptz_audit import save_json
    groups, profiles, axis, errors, photos = defaultdict(list), [], [], [], []
    addresses = defaultdict(list)
    subsamples = defaultdict(lambda: defaultdict(list))
    for number, (v, info) in enumerate(zip(views, coverage, strict=True)):
        require(info["name"] == v.name, "shot order changed")
        if not info["matched"]:
            continue
        z, guard = checked(v, out)
        d, check, photo_data = [fit.replay.arrays(out/(v.name+"_"+s+".npz")) for s in ("direct", "check", "photo")]
        parent = digest(out/(v.name+"_guard.npz"))
        require(all(str(a["parent"]) == parent for a in (d, check, photo_data)), "stale opening controls")
        use = guard["use"]
        strong = reliable_pairs(use, check["anchored"])
        confirmed = strong[use].repeat(2)
        for key in ("row", "frame", "pts", "pid", "column", "side", "uv", "station", "fresh"):
            addresses[key].append(d[key][confirmed])
        addresses["shot_id"].append(np.full(confirmed.sum(), number, dtype=np.int32))
        support = photo_data["pixels"] > 0
        vals = photo_data["values"][support]
        grid = photo_data["grid"][support]
        ctrl = photo_data["ref"][support]
        matched = strong[photo_data["index"][support]]
        for tag, keep in (("complete", np.ones(len(vals), bool)),
                          ("strict", photo_quality(vals[:, ARMS.index("radius")])),
                          ("stable", matched.any(1)),
                          ("bilateral", matched[:, COLUMNS < 0].any(1) & matched[:, COLUMNS > 0].any(1)),
                          ("converged", (grid[:, :, :, 1] == 1.).all((1, 2)))):
            subsamples[tag][v.pg].append(grid[keep, :, :, 0])
        axis.extend(dict(name=v.name, programme=v.pg, mount=v.mount, **row) for row in vertical(z, guard, check))
        info.update(verified=int(confirmed.sum()), verified_new=int((confirmed & d["fresh"]).sum()),
                    verified_frames=int(strong.any(1).sum()))
        for group in ("all", v.mount, v.pg, v.name):
            groups[group].append((v, d, confirmed, vals, grid, ctrl))
    variants = ("base", *VARIANTS)
    for label, items in groups.items():
        e = np.vstack([np.column_stack([d["error_"+a] for a in variants]) for _, d, *_ in items])
        side = np.concatenate([d["side"] for _, d, *_ in items])
        new = np.concatenate([d["fresh"] for _, d, *_ in items])
        ok = np.concatenate([item[2] for item in items])
        for name, keep in (("all", np.ones(len(e), bool)), ("fresh", new), ("verified", ok),
                           ("verified_new", ok & new), ("upper", ok & (side == 0)), ("lower", ok & (side == 1))):
            if not keep.any():
                continue
            row = dict(group=label, sample=name, n=int(keep.sum()))
            for j, key in enumerate(variants):
                row[key+"_median"], row[key+"_p95"] = np.percentile(e[keep, j], [50, 95])
            errors.append(row)
        a = np.vstack([item[3] for item in items])
        if not len(a):
            continue
        ref = np.vstack([item[5] for item in items])
        grid = np.vstack([item[4] for item in items])
        for j, arm in enumerate(ARMS):
            r = a[:, j]
            good = photo_quality(r)
            photos.append(dict(group=label, arm=arm, n=len(r), success=int(r[:, 16].sum()),
                               loss=r[:, 13].mean(), mad=np.median(r[:, 14]), sx=np.median(ref[:, 0]),
                               sy=np.median(ref[:, 1]), bx=np.median(ref[:, 2]), by=np.median(ref[:, 3]),
                               radius=np.median(r[:, 7]), vertical=np.median(r[:, 7]+r[:, 9]),
                               scatter=np.median(np.sqrt(r[:, 8])), slope_limit=int((abs(r[:, 6]) >= .489).sum()),
                               strict=int(good.sum()), strict_ratio=np.median(r[good, 7]) if good.any() else None))
        for i, radius in enumerate(RADIUS_GRID):
            for j, spread in enumerate(SPREAD_GRID):
                profiles.append(dict(group=label, ratio=radius, spread=spread, n=len(grid),
                                     loss=grid[:, i, j, 0].mean(), success=int(grid[:, i, j, 1].sum())))
    for tier, keys in (("programme_mean", {v.pg for v in views}), ("shot_mean", {v.name for v in views})):
        for r in RADIUS_GRID:
            for s in SPREAD_GRID:
                subset = [q for q in profiles if q["group"] in keys and q["ratio"] == r and q["spread"] == s]
                if subset:
                    profiles.append(dict(group=tier, ratio=r, spread=s, n=len(subset),
                                         loss=np.mean([q["loss"] for q in subset])))
    fit.save(out/"verified.npz", names=[v.name for v in views], source=[v.w["source_sha256"] for v in views],
             tb=[v.w["tb"] for v in views], parent=digest(out/"parents.json"),
             **{k:np.concatenate(a) for k, a in addresses.items()})
    for name, rows in (("coverage", coverage), ("errors", errors), ("optics", photos), ("profile", profiles),
                       ("exposures", axis), ("sensitivity", list(sensitivity(subsamples)))):
        csv_file(out/(name+".csv"), rows)
    totals = {k:sum(row.get(k, 0) for row in coverage) for k in coverage[0] if isinstance(coverage[0][k], int)}
    totals.update(shots=len(views), programmes=len({v.pg for v in views}), measured=len(axis),
                  verified_frames=sum(row.get("verified_frames", 0) for row in coverage),
                  verified=sum(row.get("verified", 0) for row in coverage),
                  verified_new=sum(row.get("verified_new", 0) for row in coverage))
    save_json(out/"summary.json", dict(totals=totals, inputs=read(out/"parents.json"),
              implementation=digest(Path(__file__)), products={p.name:digest(p) for p in sorted(out.glob("*.npz"))}))
    print(totals, flush=True)


def run(views, ref, workers):
    coverage = acquire(views, ref, workers)
    summaries(views, ref/"aperture", coverage)
    return 0
