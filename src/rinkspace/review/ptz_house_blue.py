"""Read a painted annulus in resolved views, then test its geometry at grazing incidence."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_aperture as ap, ptz_house_edges as edges, ptz_house_profile as profile
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_house_fit as house, ptz_house_local as local

FRACTIONS = np.linspace(-.94, .94, 81)
NEIGHBOURS = np.arange(-4, 5, 2)
SIDES = np.array([-1., 1.])


def screen(v, g, c):
    """Only the fixed working camera determines the search areas."""
    ids = local.paths(v, g)[-2:]
    g.core.motion_projection_threads = 1
    valid = []
    for j, (edge,) in ap.projected(g, c, np.arange(len(c.pts)), ids[-1:]):
        if ((edge.min(0) < [4., 10.]).any() or (edge.max(0) > [1916., 1068.]).any()
                or np.ptp(edge[:, 1]) < 25.):
            continue
        outer = ap.conic(edge)
        if outer is not None and outer[3] > 12.:
            valid.append(j)
    shape = {}
    for j, traces in ap.projected(g, c, np.asarray(valid, int), ids):
        q = [ap.conic(t) for t in traces]
        if all(r is not None for r in q):
            shape[j] = np.asarray(q)
    return shape


def sample_columns(curves):
    return np.rint(curves[..., 0, None]+curves[..., 2, None]*FRACTIONS).astype(int)


def read_rims(image, boxes, curves):
    """Read four signed transitions independently. Never fill an obscured arc by symmetry."""
    # [inner or outer boundary, upper or lower branch, column, neighbour]
    cx, cy, a, b, shear = curves.T[:, :, None, None, None]
    x = sample_columns(curves)[:, None, :, None]+NEIGHBOURS
    u = (x-cx)/a
    side = SIDES[None, :, None, None]
    mid = cy+shear*u
    expected = mid+side*b*np.sqrt(np.maximum(0., 1.-u*u))
    base = np.rint(expected).astype(int)
    x = np.broadcast_to(x, base.shape)
    offsets = np.arange(-14, 15)
    lo, hi = base+offsets[0], base+offsets[-1]
    clear = (lo >= 0) & (hi < image.shape[0]) & (x >= 0) & (x < image.shape[1])
    points = np.stack((x, base), axis=-1)
    clear &= ~edges.footprint(points.reshape(-1, 2), np.array([2., 14.]), boxes).reshape(clear.shape)
    pixel = image[(base[..., None]+offsets).clip(0, image.shape[0]-1),
                  x[..., None].clip(0, image.shape[1]-1)].astype(float)
    signal = gaussian_filter1d(pixel, 1.15, axis=-1, mode="nearest")
    polarity = np.array([-1., 1.])[:, None, None, None]*side
    signed = signal*polarity[..., None]
    dy, amp, height, ok = ap.peak(signed, np.gradient(signed, axis=-1), offsets, -9., 9., 1., floor=5.)
    point = base+dy
    # A separate half-contrast estimate checks the derivative peak location.
    step = np.rint(dy).astype(int)-offsets[0]
    def at(delta):
        return np.take_along_axis(signal, (step+delta)[..., None], axis=-1)[..., 0]
    target = .5*(at(-4)+at(4))
    half = base+np.rint(dy)+(target-at(0))*polarity/np.maximum(height, .1)
    valid = ok & clear & (abs(point-half) < 1.4) & ((point-mid)*side > 2.)
    aligned = point-expected
    valid &= abs(aligned-aligned[..., 2:3]) <= 1.6
    vote = valid[..., 2] & (valid.sum(3) >= 4)
    return np.stack([point[..., 2], half[..., 2], amp[..., 2], height[..., 2], vote], axis=-1)


def capture(v, out):
    g, c = field(v.w), v.camera()
    dest = out/(v.name+"_rims.npz")
    key = dict(camera=v.camera_sha, source=v.w["source_sha256"], mask=v.w["mask_sha256"],
               field=v.w["field"], policy=v.settings["policy"], house=v.settings["house"],
               version=local.source_key(screen, read_rims, sample_columns, local.native, ap.peak, edges.occlusions))
    if not dest.exists():
        shapes = screen(v, g, c)
        idx = np.array(list(shapes), int)
        curves = np.array(list(shapes.values()), float).reshape(-1, 2, 5)
        seen = np.zeros(len(idx), bool)
        raw = np.full((len(idx), 2, 2, len(FRACTIONS), 5), np.nan, np.float32)
        for j, image, boxes in local.native(v, c, idx):
            i = np.searchsorted(idx, j)
            if boxes is not None:
                raw[i] = read_rims(image, boxes, curves[i])
                seen[i] = True
        house.save(dest, **key, idx=idx, pts=c.pts[idx], tb=v.w["tb"], curves=curves, raw=raw,
                   seen=seen, fractions=FRACTIONS, neighbours=NEIGHBOURS, clock=len(c.pts))
    data = arrays(dest)
    require(all(str(data[k]) == str(t) for k, t in key.items())
            and np.array_equal(data["pts"], c.pts[data["idx"]]) and np.array_equal(data["tb"], v.w["tb"])
            and np.array_equal(data["fractions"], FRACTIONS) and np.array_equal(data["neighbours"], NEIGHBOURS)
            and data["clock"] == len(c.pts), "different native annulus inputs")
    return data


def chord_fit(curve, x, values, valid, limit=.94):
    """Estimate both axes, tilt and center freely from opposite native intersections."""
    cx, cy, rx, ry, shear = curve
    u = (x-cx)/rx
    take = valid.all(0) & (abs(u) <= limit+.5/rx)
    k = np.flatnonzero(take)
    if len(k) < 22 or min(np.sum(u[k] < -.60), np.sum(u[k] > .60)) < 4:
        return None
    u = u[k]
    upper, lower = values[:, k].astype(float)
    half = .5*(lower-upper)
    mid = .5*(upper+lower)
    A = np.stack((np.ones_like(u), u, u*u), axis=1)
    if np.linalg.cond(A) > 10. or np.any(half <= 0.):
        return None
    weight = np.ones_like(u)
    # The half-chord squared is quadratic even under shear. Balance pixel errors,
    # since the same error has a larger effect near the middle of the chord.
    for _ in range(5):
        d = np.linalg.lstsq(A[:, :2]*weight[:, None], mid*weight, rcond=None)[0]
        w = weight/np.maximum(half, 3.)
        coef = np.linalg.lstsq(A*w[:, None], half**2*w, rcond=None)[0]
        if coef[2] >= 0.:
            return None
        center = -.5*coef[1]/coef[2]
        b2 = coef[0]-coef[2]*center**2
        if b2 <= 0.:
            return None
        err = np.hypot(A[:, :2]@d-mid, np.sqrt(np.maximum(0., A@coef))-half)
        weight = 1./np.sqrt(1.+(err/1.25)**2)
    a = np.sqrt(-b2/coef[2])
    q = np.array([cx+center*rx, d[0]+center*d[1], a*rx, np.sqrt(b2), d[1]*a])
    if not (.80 < a < 1.20 and abs(center) < .12 and .75 < q[3]/ry < 1.25):
        return None
    return q, len(k), np.median(err), np.percentile(err, 90)


def linear(q):
    return np.array([[q[2], 0.], [q[4], q[3]]])


def relative(ideal, fitted):
    """Cancel common translation, differential magnification and shear with the outer boundary."""
    inner, outer = ideal
    measured, reference = fitted
    T = linear(outer)@np.linalg.inv(linear(reference))
    xy = T@(measured[:2]-reference[:2])+outer[:2]
    M = T@linear(measured)
    return np.r_[xy, M[0, 0], M[1, 1], M[1, 0]]-inner


def project_response(v, g, c, idx):
    """Derivatives of the actual image conic in px/cm, at native row times."""
    p = local.paths(v, g)[-2]
    s = np.arange(48)/48.
    path = g.exact(g.keys[p], s)
    angle = 2.*np.pi*s
    radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(s)))
    basis = [np.broadcast_to(row, path.shape) for row in np.eye(3)[:2]]+[radial]
    step = .005/v.w["metres"]
    xyz = np.vstack([path+side*step*direction for direction in basis for side in SIDES])
    result = []
    for start in range(0, len(idx), 128):
        batch = idx[start:start+128]
        raw = c.project(g.core, np.repeat(batch, len(xyz)), np.tile(xyz, (len(batch), 1)))
        require(not raw["status"].any(), "invalid annulus basis")
        ellipses = [ap.conic(tr) for tr in raw["uv"].reshape(-1, 48, 2)]
        require(all(t is not None for t in ellipses), "insufficient projected radius")
        q = np.asarray(ellipses).reshape(-1, 3, 2, 5)
        result.extend((q[:, :, 1]-q[:, :, 0]).transpose(0, 2, 1))
    return np.asarray(result).reshape(-1, 5, 3)


def displacement(diff, J):
    """Common transverse scale removed. Keep the axis-specific radius estimates for comparison."""
    require(np.linalg.cond(J[:2, :2]) < 100. and np.min(J[2:4, 2]) > 0., "ill-conditioned displacement")
    # For each candidate radius, eliminate X,Y translations from the two measured axes.
    offsets = np.linalg.solve(J[:2, :2], np.c_[diff[:2], J[:2, 2]])
    axes = (diff[2:4]-J[2:4, :2]@offsets[:, 0])/(J[2:4, 2]-J[2:4, :2]@offsets[:, 1])
    dr = axes.mean()
    return np.r_[offsets[:, 0]-dr*offsets[:, 1], dr, axes]


def paired(data, i, J):
    curves = data["curves"][i]
    raw = data["raw"][i]
    xs = sample_columns(curves)
    stats = {}
    if not data["seen"][i]:
        return dict(status="mask")
    for label, limit, col in (("edge", .94, 0), ("half", .94, 1), ("trim", .84, 0)):
        fits = [chord_fit(q, x, z[..., col], z[..., 4] == 1, limit)
                for q, x, z in zip(curves, xs, raw, strict=True)]
        if any(t is None for t in fits):
            return dict(status="coverage_"+label, **stats)
        estimates = np.array([r[0] for r in fits])
        values = displacement(relative(curves, estimates), J)
        if col == 0 and label == "edge":
            stats.update(inner_n=fits[0][1], outer_n=fits[1][1], mad=max(r[2] for r in fits),
                         tail=max(r[3] for r in fits), scaled_x=estimates[1, 2]/curves[1, 2],
                         scaled_y=estimates[1, 3]/curves[1, 3])
        for k, value in zip(("x", "y", "dr", "rx", "ry"), values, strict=True):
            stats[label+"_"+k] = value
    return dict(status="read", **stats)


def main_measures(v, data):
    if not len(data["idx"]):
        return []
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    jac = project_response(v, g, c, data["idx"])
    result = []
    for i, j in enumerate(data["idx"]):
        q = data["curves"][i, 1]
        row = dict(name=v.name, programme=v.pg, frame=j, pts=c.pts[j], a=q[2], b=q[3],
                   cx=q[0], cy=q[1], ratio=q[3]/q[2])
        result.append(dict(**row, **paired(data, i, jac[i])))
    return result


def gate(row):
    """Require both image axes to have sufficient coverage and stable estimates."""
    if row["status"] != "read":
        return row["status"]
    if row["b"] < 18. or min(row["inner_n"], row["outer_n"]) < 45 or row["tail"] >= 1.65:
        return "resolution"
    if max(abs(row["edge_"+key]-row[m+"_"+key])
           for m in ("trim", "half") for key in ("x", "y", "dr")) >= 2.:
        return "sensitive"
    return "admit"


def combine(rows, mode="edge"):
    """Balance programmes even when one has a long still shot."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["programme"]].append([r[mode+"_"+k] for k in ("x", "y", "dr", "rx", "ry")])
    require(buckets, "no admissible resolved annulus measurements")
    summaries = {k:np.median(y, axis=0) for k, y in buckets.items()}
    return np.median(list(summaries.values()), axis=0), summaries


def moved_curves(v, g, c, idx, delta):
    """Exact finite displacement in the rink plane before row-time projection."""
    inner = local.paths(v, g)[-2]
    s = np.arange(48)/48.
    angle = 2.*np.pi*s
    xyz = g.exact(g.keys[inner], s)
    delta_x, delta_y, dr = delta[:3]
    shift = np.column_stack([delta_x+dr*np.cos(angle), delta_y+dr*np.sin(angle), np.zeros_like(s)])
    points = xyz+shift*(.01/v.w["metres"])
    q = c.project(g.core, np.repeat(idx, len(points)), np.tile(points, (len(idx), 1)))
    require(not q["status"].any(), "invalid inner projection")
    return np.stack([ap.conic(tr) for tr in q["uv"].reshape(-1, len(s), 2)])


def annulus_image(p, x, y, curves, red=True, jac=False):
    """Integrate Gaussian-blurred paint on the native lattice, with or without neighboring red ink."""
    from .ptz_house_print import disk
    cx, cy, a, b, k = curves[0]
    u = (x[:, None]-cx)/a
    t = (y-cy-u*k)/b
    dx, dy, sx, sy, tilt, bx, by = p[:7]
    model = p[7]+p[8]*u+p[9]*t
    blue = p[10]+p[11]*u+p[12]*t
    # A separate sensitivity fit lets the flanks differ in background and ink
    # contrast, with a continuous transition across the middle of the target.
    if len(p) == 22:
        side = np.tanh(4.*u)
        model += p[18]*side+p[19]*u*u
        blue += p[20]*side+p[21]*u*u
    if jac:
        A = np.zeros((*model.shape, len(p)))
        A[:, :, 7], A[:, :, 8], A[:, :, 9] = 1., u, t
    for i, (xc, yc, rx, ry, h) in enumerate(curves[:4 if red else 2]):
        scale = p[17] if i == 1 else 0.
        shape = (xc+dx+(p[15] if i == 1 else 0.), yc+dy+(p[16] if i == 1 else 0.),
                 rx*(1.+sx+scale), ry*(1.+sy+scale), h+tilt*rx/a)
        sign = -1. if i%2 == 0 else 1.
        amp = sign*(blue if i < 2 else (p[13]+p[14]*u))
        ink, d = disk(x, y, shape, bx, by, jac)
        model += amp*ink
        if not jac:
            continue
        for entry, axis, gain in ((0, 0, 1.), (1, 1, 1.), (2, 2, rx), (3, 3, ry), (4, 4, rx/a),
                                  (5, 5, 1.), (6, 6, 1.)):
            A[:, :, entry] += amp*gain*d[axis]
        if i < 2:
            A[:, :, 10] += sign*ink
            A[:, :, 11] += sign*u*ink
            A[:, :, 12] += sign*t*ink
        else:
            A[:, :, 13] += sign*ink
            A[:, :, 14] += sign*u*ink
        if i == 1:
            A[:, :, 15] = amp*d[0]
            A[:, :, 16] = amp*d[1]
            A[:, :, 17] = amp*(rx*d[2]+ry*d[3])
    if jac and len(p) == 22:
        A[:, :, 18], A[:, :, 19] = side, u*u
        A[:, :, 20], A[:, :, 21] = side*A[:, :, 10], u*u*A[:, :, 10]
    return A if jac else model


def patch(image, boxes, q, *, stagger=False):
    """One immutable native pixel set for all hypotheses on this exposure."""
    cx, cy, a, b, k = q
    h = int(1.45*b+abs(k)+6)
    step = max(1, int(a/42))
    x = np.arange(max(1, int(cx-1.33*a))+(step//2 if stagger else 0),
                  min(image.shape[1]-1, int(cx+1.33*a)), step)
    y = np.arange(max(1, int(cy-h)), min(image.shape[0]-1, int(cy+h)), max(1, int(b/16)))
    u = (x[:, None]-cx)/a
    radius = np.hypot(u, (y-cy-k*u)/b)
    values = image[y, x[:, None]].astype(float)
    use = (values > 106.) & (values < 244.) & (radius < 1.33) & (radius > .47)
    for left, top, right, bottom in boxes:
        use &= ~((x[:, None] >= left-2) & (x[:, None] <= right+2) & (y >= top-2) & (y <= bottom+2))
    return x, y, use, values[use]


def optical_fit(data, curves, *, red=True, free=False, blur=None, seed=None, split=False):
    """Nuisance fit only. Image translation and scale estimates never enter the PTZ or the field."""
    from scipy.optimize import least_squares
    x, y, use, yy = data
    _, _, a, b, _ = curves[0]
    dark, light = np.percentile(yy, [18, 82])
    upper = np.array([.24*a, 14., .18, .21, 10., .19*a, 10., 245., 30., 30., 65., 16., 16.,
                      65., 16., .15*a, .4*b, .16])
    lower = -upper
    lower[[5, 6, 7, 10, 13]] = [max(.015*a, 1.), .65, 108., 3., 0.]
    start = np.array([0., 0., 0., 0., 0., max(.025*a, 5.), 2., light, 0., 0.,
                      max(light-dark, 8.), 0., 0., max(light-dark, 8.), 0., 0., 0., 0.])
    if split:
        start = np.r_[start, np.zeros(4)]
        lower, upper = np.r_[lower, np.full(4, -16.)], np.r_[upper, np.full(4, 16.)]
    vary = np.ones(len(start), bool)
    if seed is not None:
        start[:15] = seed[:15]
    start = start.clip(lower, upper)
    if not red:
        vary[13:15] = False
    if not free:
        vary[15:18] = False
    if blur is not None:
        start[5:7] = blur
        vary[5:7] = False
    regularized = [11, 12, 14]+([18, 19, 20, 21] if split else [])
    reg = .65*np.eye(len(start))[regularized]

    def parameters(subset):
        p = start.copy()
        p[vary] = subset
        return p

    def residual(subset):
        p = parameters(subset)
        return np.r_[annulus_image(p, x, y, curves, red)[use]-yy, reg@p]

    def derivative(subset):
        p = parameters(subset)
        return np.vstack([annulus_image(p, x, y, curves, red, True)[use], reg])[:, vary]

    fit = least_squares(residual, start[vary], jac=derivative, bounds=(lower[vary], upper[vary]),
                        x_scale="jac", loss="soft_l1", f_scale=1.75, max_nfev=32, ftol=1.e-5)
    p = parameters(fit.x)
    err = fit.fun[:-len(reg)]
    quality = float(np.median(abs(err)))
    score = float(np.mean(np.hypot(err, 1.75)-1.75))
    ok = bool(fit.success and np.isfinite(err).all() and abs(p[15]) < .14*a and abs(p[16]) < .38*b
              and abs(p[17]) < .15 and p[10] > 5. and quality < .25*p[10])
    metrics = dict(dx=p[0], dy=p[1], sx=p[2], sy=p[3], bx=p[5], by=p[6], ink=p[10], red=p[13],
                   x=p[15], y=p[16], dr=p[17], mad=quality, cost=score, ok=int(ok))
    if split:
        metrics.update(side=p[18], background_curve=p[19], side_ink=p[20], ink_curve=p[21])
    return p, metrics


ANGLES = 2.*np.pi*np.arange(24)/24.


def dimensions(v, g):
    ids = local.paths(v, g)[-2:]
    s = np.arange(48)/48.
    rings = np.stack([g.exact(g.keys[pid], s) for pid in ids])
    center = rings.mean(1)
    require(np.ptp(rings[..., 2]) < 1.e-8 and np.linalg.norm(center[1]-center[0]) < 1.e-8,
            "this comparison requires a planar, concentric reference")
    radii = np.linalg.norm(rings-center[:, None], axis=-1)
    require(np.max(np.ptp(radii, axis=1)) < 1.e-8, "reference must be circular")
    return center[0], radii.mean(1)*(100.*v.w["metres"])


def invert_plane(g, c, frame, uv, origin):
    """Invert native rolling-row projection with fixed apparent depth. No center proxy."""
    xyz = np.broadcast_to(origin, (len(frame), 3)).copy()
    for _ in range(5):
        q = c.project(g.core, frame, xyz, jac=True)
        require(not q["status"].any(), "lost native annulus ray")
        err = uv-q["uv"]
        if abs(err).max() < .002:
            return xyz[:, :2]-origin[:2]
        xyz[:, :2] += np.linalg.solve(q["jacobian_xyz"][:, :, :2], err[..., None])[:, :, 0]
    raise ValueError("ice-plane inversion did not converge")


def angular_width(angle, radius, which):
    """Never extrapolate into unobserved sectors. Compare measured radii in the same azimuth."""
    residuals = []
    for band in (0, 1):
        diff = angle[which == band, None]-ANGLES
        dist = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
        points = radius[which == band]
        residuals.append([np.median(points[use]) if use.any() else np.nan
                          for use in (dist <= np.pi/24.).T])
    return np.array(residuals)


def sector_rows(v, data, accepted):
    if not accepted:
        return []
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    center, radii = dimensions(v, g)
    result = []
    for start in range(0, len(accepted), 64):
        samples = []
        for i in accepted[start:start+64]:
            raw, q = data["raw"][i], data["curves"][i]
            xs = sample_columns(q)
            mask = raw[..., 4] == 1
            fitted = chord_fit(q[1], xs[1], raw[1, ..., 0], mask[1])[0]
            T = linear(q[1])@np.linalg.inv(linear(fitted))
            band, side, column = np.where(mask.all(1)[:, None] & mask)
            uv = np.c_[xs[band, column], raw[band, side, column, 0]]
            aligned = (uv-fitted[:2])@T.T+q[1, :2]
            j = data["idx"][i]
            samples.append((j, band, aligned))
        ij = np.concatenate([np.full(len(z), j) for j, _, z in samples])
        unprojected = invert_plane(g, c, ij, np.vstack([s[2] for s in samples]), center)
        n = 0
        for j, band, uv in samples:
            xy = unprojected[n:n+len(uv)]*(100.*v.w["metres"])
            n += len(uv)
            rr = angular_width(np.arctan2(xy[:, 1], xy[:, 0]), np.linalg.norm(xy, axis=1), band)
            for k, (inner, outer) in enumerate(rr.T):
                if np.isfinite(inner+outer):
                    result.append(dict(name=v.name, programme=v.pg, mount=v.mount, frame=j, pts=c.pts[j],
                                       angle=k*15, inner=inner, outer=outer, width=outer-inner,
                                       extra=(outer-inner)-(radii[1]-radii[0])))
    return result


def harmonics(angle):
    return np.column_stack([np.ones_like(angle), np.cos(angle), np.sin(angle),
                            np.cos(2.*angle), np.sin(2.*angle)])


def summarize_sectors(records):
    """One vote per programme and observed angular bin. Model terms beyond the mean are diagnostic."""
    buckets = defaultdict(list)
    for row in records:
        buckets[row["programme"], row["angle"]].append(row["extra"])
    by_angle = defaultdict(list)
    stats = []
    for (programme, angle), rr in sorted(buckets.items()):
        val = np.median(rr)
        stats.append(dict(programme=programme, angle=angle, count=len(rr), extra=val))
        if len(rr) >= 3:
            by_angle[angle].append(val)
    angles, estimates = [], []
    for angle, points in sorted(by_angle.items()):
        val = np.median(points)
        stats.append(dict(programme="all", angle=angle, count=len(points), extra=val))
        if len(points) >= 3:
            angles.append(angle)
            estimates.append(val)
    A = harmonics(np.deg2rad(angles))
    if len(angles) < 10 or np.linalg.cond(A) > 10.:
        return stats, None
    return stats, np.linalg.lstsq(A, estimates, rcond=None)[0]


def sector_projection(v, g, c, idx, weights):
    s = np.arange(96)/96.
    theta = 2.*np.pi*s
    radial = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(s)]
    dr = -(harmonics(theta)@weights)*(.01/v.w["metres"])
    xyz = g.exact(g.keys[local.paths(v, g)[-2]], s)+radial*dr[:, None]
    q = c.project(g.core, np.repeat(idx, len(s)), np.tile(xyz, (len(idx), 1)))
    require(not q["status"].any(), "lost projected band-width correction")
    return np.array([ap.conic(t) for t in q["uv"].reshape(-1, len(s), 2)])


def comparison(data, curves, variants, predicted, staggered=None):
    """Retain comparable, paired pixel losses, plus blur and omitted-paint sensitivity."""
    seed, first = optical_fit(data, curves)
    results = {"stock":first}
    for name, inner in variants.items():
        alt = curves.copy()
        alt[1] = inner
        _, metrics = optical_fit(data, alt, seed=seed)
        results[name] = metrics
    free, measurements = optical_fit(data, curves, free=True, seed=seed)
    results["fit"] = measurements
    _, results["isolated"] = optical_fit(data, curves, free=True, red=False, seed=seed)
    for key, taper in (("sharp", .75), ("soft", 1.25)):
        _, results[key] = optical_fit(data, curves, free=True, blur=[free[5], free[6]*taper], seed=seed)
    if staggered is not None:
        if len(staggered[-1]) >= 160:
            _, results["stagger"] = optical_fit(staggered, curves, free=True, seed=seed)
        wide = [min(.19*curves[0, 2], 1.5*free[5]), free[6]]
        _, results["wide"] = optical_fit(data, curves, free=True, blur=wide, seed=seed)
        _, results["split"] = optical_fit(data, curves, free=True, seed=seed, split=True)
        for key, inner in (("base_light", curves[1]), ("pred_light", predicted)):
            test = curves.copy()
            test[1] = inner
            _, results[key] = optical_fit(data, test, seed=seed, split=True)
    # The recovery experiment is modeled radiance only, at the actual ROI and mask.
    # It never enters the source measurements or the shared estimate.
    x, y, keep, _ = data
    simulated = curves.copy()
    simulated[1] = predicted
    rendered = annulus_image(seed, x, y, simulated)[keep]
    _, results["omitted"] = optical_fit((x, y, keep, rendered), curves, free=True, red=False, seed=seed)
    return results


def projected_pairs(v, g, c, idx):
    ids = local.paths(v, g)[::-1]
    # The central opening may subtend less than one pixel. Scaling the sample coordinates
    # for conic algebra does not promote it to a measurement.
    out = [np.array([ap.conic(16.*t)/16. for t in traces]) for _, traces in ap.projected(g, c, idx, ids)]
    require(len(out) == len(idx), "missing projected edge")
    return np.stack(out)


def transfer(v, idx, delta, weights):
    if not len(idx):
        return [], []
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    curves = projected_pairs(v, g, c, idx)
    predictions = {
        "center":moved_curves(v, g, c, idx, [*delta[:2], 0.]),
        "width":moved_curves(v, g, c, idx, [0., 0., delta[2]]),
        "combined":moved_curves(v, g, c, idx, delta),
    }
    if weights is not None:
        predictions["sector"] = sector_projection(v, g, c, idx, weights)
    comparisons, metrics = [], []
    for j, image, boxes in local.native(v, c, idx):
        i = np.searchsorted(idx, j)
        q = curves[i]
        variants = {k:t[i] for k, t in predictions.items()}
        estimate = variants["combined"]-q[1]
        row = dict(name=v.name, programme=v.pg, mount=v.mount, frame=j, pts=c.pts[j],
                   a=q[0, 2], b=q[0, 3], pred_x=estimate[0], pred_y=estimate[1], pred_a=estimate[2],
                   pred_b=estimate[3], sector_x=variants["sector"][0]-q[1, 0] if "sector" in variants else None)
        comparisons.append(row)
        if boxes is None:
            row.update(status="mask")
            continue
        x, y, a, b, k = q[0]
        full = not edges.footprint(np.array([[x, y]]), np.array([1.34*a, 1.5*b+abs(k)+6]), boxes)[0]
        data = patch(image, boxes, q[0])
        row.update(full=int(full), n=len(data[-1]))
        if len(data[-1]) < 160:
            row.update(status="coverage")
            continue
        staggered = patch(image, boxes, q[0], stagger=True) if v.mount == "end" else None
        fits = comparison(data, q, variants, variants["combined"], staggered)
        for mode, result in fits.items():
            metrics.append(dict(name=v.name, frame=j, pts=c.pts[j], mode=mode, **result))
            row[mode+"_ok"] = result["ok"]
            row[mode+"_cost"] = result["cost"]
            if mode in ("stagger", "wide", "split"):
                row[mode] = result["x"]
            if mode in ("fit", "stagger", "wide", "split"):
                row[mode+"_outer"] = result["dx"]
        row.update(status="scored", dx=fits["fit"]["x"], dy=fits["fit"]["y"],
                   dr=fits["fit"]["dr"], bx=fits["fit"]["bx"], by=fits["fit"]["by"],
                   no_red=fits["isolated"]["x"], sharp=fits["sharp"]["x"], soft=fits["soft"]["x"],
                   synthetic=fits["omitted"]["x"])
    require(len(idx) == len(comparisons), "incomplete annulus replay")
    return comparisons, metrics


def targets(v, root, cohort):
    if v.mount == "end":
        d = local.cache_caps(v, root)
        return d["idx"][d["status"] == 3]
    if v.mount == "secondary":
        return np.array([t["frame"] for t in cohort], int)
    # For the additional photometric comparison use the most covered sample per
    # 16-exposure interval. Every admitted chord contributes to the geometry.
    best = {}
    for t in cohort:
        score = (min(t["inner_n"], t["outer_n"]), -t["tail"])
        key = t["frame"]//16
        if key not in best or score > best[key][0]:
            best[key] = (score, t["frame"])
    return np.array([row[1] for row in best.values()], int)


def transfer_cache(v, idx, out, delta, coefficients):
    from . import ptz_house_print as hp
    if not len(idx):
        return [], []
    dest = out/(v.name+"_light.json")
    key = dict(method=local.source_key(patch, optical_fit, annulus_image, comparison, projected_pairs, transfer,
                                      sector_projection, moved_curves, harmonics, local.native, hp.disk),
               field=v.w["field"], mask=v.w["mask_sha256"], source=v.w["source_sha256"],
               policy=v.settings["policy"], camera=v.camera_sha, frames=idx.tolist(), house=v.settings["house"],
               main=delta.tolist(), harmonics=None if coefficients is None else coefficients.tolist())
    if not dest.exists():
        scores, measurements = transfer(v, idx, delta, coefficients)
        save_json(dest, dict(key=key, scores=scores, measurements=measurements))
    p = read(dest)
    require(p["key"] == key and np.array_equal(v.camera().pts[idx], [r["pts"] for r in p["scores"]]),
            "different optical comparison")
    return p["scores"], p["measurements"]


def score(rows):
    """Only compare paired, converged hypotheses on exactly the same samples."""
    results = []
    for mount in sorted({r["mount"] for r in rows}):
        cohort = [r for r in rows if r["mount"] == mount]
        for pg in ["all"]+sorted({r["programme"] for r in cohort}):
            for clear in (False, True):
                group = [r for r in cohort if (pg == "all" or r["programme"] == pg)
                         and (not clear or r.get("full"))]
                for mode in ("center", "width", "combined", "sector", "pred_light"):
                    ref = "base_light" if mode == "pred_light" else "stock"
                    valid = [r for r in group if r.get(ref+"_ok") and r.get(mode+"_ok")]
                    if not valid:
                        continue
                    base = np.array([r[ref+"_cost"] for r in valid])
                    cost = np.array([r[mode+"_cost"] for r in valid])
                    results.append(dict(mount=mount, programme=pg, full_only=int(clear), mode=mode, reference=ref,
                                        available=len(group), n=len(valid), wins=int((cost < base).sum()),
                                        mean_base=base.mean(), mean_cost=cost.mean(),
                                        median_change=np.median(cost-base),
                                        change_pct=100.*(cost.mean()/base.mean()-1.) if base.mean() > 0. else None))
    return results


def outer_agreement(rows):
    """Assess robustness before looking at a trial shift. No new solver weights."""
    by_shot = defaultdict(list)
    for row in rows:
        by_shot[row["name"]].append(row)
        x = [row[k] for k in ("cap", "ends", "free", "stagger", "wide", "split")]
        row["span"] = float(np.ptp(x)) if all(t is not None and np.isfinite(t) for t in x) else None
        if row["span"] is None:
            row["vote"] = "missing"
            continue
        diff = abs(np.asarray(x)-row["trial"])-abs(np.asarray(x))
        row["vote"] = "base" if min(diff) > 0. else "trial" if max(diff) < 0. else "mixed"
    for batch in by_shot.values():
        for suffix, factor in (("", 1.), ("_relaxed", 1.5)):
            for r in batch:
                r["paired"+suffix] = int(bool(r["use"] and r["full"] and r["span"] is not None
                                               and r["span"] <= factor*r["tol"]))
            for r in batch:
                n = sum(t["paired"+suffix] for t in batch if abs(t["frame"]-r["frame"]) <= 6)
                r["support"+suffix] = n
                r["consistent"+suffix] = int(r["paired"+suffix] and n >= 4)
    return rows


def compare_outer(root, scores):
    """Line up independent cap estimates and annulus fits by exact exposure."""
    import csv
    def records(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return {(r["name"], int(r["frame"]), int(r["pts"])):r for r in csv.DictReader(stream)}

    caps, profiles = records(root/"caps.csv"), records(root/"profiles.csv")
    rows = []
    for r in scores:
        if r["mount"] != "end":
            continue
        key = r["name"], int(r["frame"]), int(r["pts"])
        require(key in caps and key in profiles, "missing baseline measurements")
        a, b = caps[key], profiles[key]
        require(int(a["status"]) == 3 and np.isclose(float(b["outer_shift"]), float(a["joint_shift"])),
                "different outer-rim reference")
        item = dict(name=key[0], frame=key[1], pts=key[2], use=int(a["use"]), full=int(r.get("full", 0)),
                    trial=float(a["joint_shift"]), cap=float(a["base"]),
                    ends=float(b["tips_dx"]) if b.get("tips_ok") == "1" else None,
                    tol=max(2., .008*r["a"]))
        for k in ("fit", "stagger", "wide", "split"):
            item["free" if k == "fit" else k] = r[k+"_outer"] if r.get(k+"_ok") else None
        rows.append(item)
    return outer_agreement(rows)


def check_projection(v, rows, estimates):
    """Compare fitted conic centers to dense rolling-row extrema in the original view."""
    if not rows:
        return []
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    idx = np.array([r["frame"] for r in rows])
    q = projected_pairs(v, g, c, idx)
    origin, radii = dimensions(v, g)
    s = np.arange(1536)/1536.
    radial = np.c_[np.cos(2.*np.pi*s), np.sin(2.*np.pi*s), np.zeros_like(s)]
    errors = {}
    for i, key in enumerate(("outer_conic", "inner_conic")):
        path = local.paths(v, g)[-1-i]
        xyz = g.exact(g.keys[path], s)
        require(np.allclose((xyz-origin)*(100.*v.w["metres"]), radial*radii[1-i], atol=1.e-6),
                "unexpected physical angle convention")
        raw = c.project(g.core, np.repeat(idx, len(s)), np.tile(xyz, (len(idx), 1)))
        require(not raw["status"].any(), "invalid dense rim")
        x = raw["uv"].reshape(len(idx), len(s), 2)[:, :, 0]
        errors[key] = .5*(x.min(1)+x.max(1))-q[:, i, 0]
    for mode, params in estimates.items():
        delta = params[1].get(v.pg) if mode == "per_programme" else params[0]
        if delta is not None:
            errors[mode] = moved_curves(v, g, c, idx, delta)[:, 0]-q[:, 1, 0]
    return [dict(name=v.name, frame=j, pts=c.pts[j], full=rows[i].get("full", 0), x=q[i, 0, 0], y=q[i, 0, 1],
                 prediction=rows[i]["pred_x"], **{k:t[i] for k, t in errors.items()})
            for i, j in enumerate(idx)]


def prepare(v, out):
    data = capture(v, out)
    rows = main_measures(v, data)
    use = []
    for i, row in enumerate(rows):
        row["gate"] = gate(row)
        if row["gate"] == "admit":
            use.append(i)
    return rows, sector_rows(v, data, use), int(data["clock"])


def estimates(source, out):
    rows = []
    for mode in ("edge", "half", "trim"):
        combined, groups = combine(source, mode)
        for k, values in {**groups, "all":combined}.items():
            pick = [r for r in source if k == "all" or r["programme"] == k]
            row = dict(programme=k, method=mode, n=len(pick), shots=len({t["name"] for t in pick}),
                       intervals=len({(t["name"], t["frame"]//16) for t in pick}))
            rows.append(dict(**row, **dict(zip(("x", "y", "dr", "rx", "ry"), values, strict=True))))
    csv_file(out, rows)
    return combine(source)[0]


def run(args):
    views, ref = local.view_pool(args)
    root = ref
    for name in ("opening_joint", "separation", "local", "blue"):
        child = (root/name).resolve()
        require(child.parent == root and child.name == name, "invalid blue-band output")
        root = child
    out, root = root, root.parent
    parent = read(root/"summary.json")
    binding = read(root/"inputs.json")
    check = read(root/"profiles.json")
    require(parent["inputs"] == digest(root/"inputs.json") and binding["code"] == digest(Path(local.__file__))
            and parent["held_out"] == 0 and parent["shots"] == len(views)
            and all(digest(root/k) == h for k, h in parent["hashes"].items())
            and all(digest(root/k) == h for k, h in binding["measurements"].items())
            and check["inputs"]["parent"] == digest(root/"summary.json")
            and check["inputs"]["implementation"] == digest(Path(profile.__file__))
            and check["sha"] == digest(root/"profiles.csv"), "need matching house-local observations")
    out.mkdir(exist_ok=True)
    key = dict(code=digest(Path(__file__)), parent=digest(root/"profiles.json"),
               experiment=digest(ref/"inputs.json"), cameras={v.name:v.camera_sha for v in views})
    receipt = out/"summary.json"
    if receipt.exists():
        summary = read(receipt)
        require(summary["inputs"] == key and all(digest(out/k) == sha for k, sha in summary["hashes"].items()),
                "blue band inputs or results changed")
        return 0
    outputs, counts = [], {}
    with ThreadPoolExecutor(args.workers) as pool:
        source, angular = {}, {}
        delta, coefficients = None, None
        for mount in ("main", "secondary"):
            cohort = [v for v in views if v.mount == mount]
            products = list(pool.map(lambda v:prepare(v, out), cohort))
            observations = [r for batch, _, _ in products for r in batch]
            bins = [r for _, batch, _ in products for r in batch]
            source[mount] = [row for row in observations if row["gate"] == "admit"]
            counts[mount] = dict(exposures=sum(n for _, _, n in products), screened=len(observations),
                                 admitted=len(source[mount]), angular=len(bins),
                                 programmes=len({r["programme"] for r in source[mount]}))
            print(mount, counts[mount], flush=True)
            outputs.extend(v.name+"_rims.npz" for v in cohort)
            if not observations:
                continue
            csv_file(out/(mount+".csv"), observations)
            outputs.append(mount+".csv")
            if not source[mount]:
                continue
            combined = estimates(source[mount], out/(mount+"_estimate.csv"))
            stats, weights = summarize_sectors(bins)
            csv_file(out/(mount+"_sectors.csv"), stats)
            outputs.extend((mount+"_estimate.csv", mount+"_sectors.csv"))
            angular[mount] = None if weights is None else weights.tolist()
            if mount == "main":
                delta, coefficients = combined, weights
        require(delta is not None, "no usable primary camera measurements")
        by_shot = defaultdict(list)
        for records in source.values():
            for row in records:
                by_shot[row["name"]].append(row)

        def evaluate(v):
            selection = targets(v, root, by_shot[v.name])
            return transfer_cache(v, selection, out, delta, coefficients)[0]

        scores, end = [], {}
        for v, batch in zip(views, pool.map(evaluate, views), strict=True):
            if batch:
                scores.extend(batch)
                outputs.append(v.name+"_light.json")
                if v.mount == "end":
                    end[v.name] = batch
        require(sum(1 for r in scores if r["mount"] == "end") == check["exposures"],
                "different grazing cohort")
        csv_file(out/"projection.csv", scores)
        csv_file(out/"comparison.csv", score(scores))
        csv_file(out/"outer_check.csv", compare_outer(root, scores))
        sensitivity = {k:combine(source["main"], mode) for k, mode in
                       (("per_programme", "edge"), ("half", "half"), ("trim", "trim"))}
        dense = [r for v in views if v.name in end for r in check_projection(v, end[v.name], sensitivity)]
        csv_file(out/"projection_check.csv", dense)
        outputs.extend(("projection.csv", "comparison.csv", "outer_check.csv", "projection_check.csv"))
        for mount in ("main", "secondary", "end"):
            counts.setdefault(mount, {})["predictions"] = sum(1 for r in scores if r["mount"] == mount)
    _, radii = dimensions(views[0], field(views[0].w))
    save_json(receipt, dict(inputs=key, counts=counts, estimates_cm=delta.tolist(), radii_cm=radii.tolist(),
                            width_cm=radii[1]-radii[0]-delta[2], angular_cm=angular,
                            hashes={k:digest(out/k) for k in outputs}))
    return 0
