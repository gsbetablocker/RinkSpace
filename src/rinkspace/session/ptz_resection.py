"""Approximate texture depth and robust three-channel PTZ resection for navigation.

Generated texture depths, including spectator-area extensions, are ephemeral.
Only the named raw material reader can generate observations for the rink fit.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import sparse
from scipy.ndimage import median_filter
from scipy.sparse.linalg import spsolve

from ..review.ptz_geometry import field
from ..review.ptz_inputs import Camera, checked, digest, read, require
from .ptz_experiment import save_arrays
from .ptz_navigation import load_bank


def navigation_xyz(board, pose, uv, *, free_ray=False, classify=False):
    """Approximate ray support for tracking, never a measured 3-D landmark.

    Class 0 lands on the ice or rail, 1 on a vertical extension above the
    rail, and 2 misses the footprint or hits the numerical minimum range.
    A camera outside the boards can see equipment on its own side. For
    those rays, free_ray evaluates rotation and optics at the far limit.
    An explicit boolean array fixes the comparison set for both cameras.
    """
    a = (uv[:, 0]-pose["cx"])/pose["fx"]
    b = (uv[:, 1]-pose["cy"])/pose["fy"]
    x, y = a.copy(), b.copy()
    k1, k2, p1, p2 = (pose[k] for k in ("k1", "k2", "p1", "p2"))
    for _ in range(7):
        r = x*x+y*y
        rad = 1+r*(k1+r*k2)
        x, y = ((a-2*p1*x*y-p2*(r+2*x*x))/rad,
                (b-2*p2*x*y-p1*(r+2*y*y))/rad)
    ray = np.einsum("nji,nj->ni", pose["rotation"], np.c_[x, y, np.ones_like(x)])
    o = pose["centre"]
    # Find the far exit of the rounded board, extending it above the rail.
    w, h, rx, ry, power, height = board
    lo, hi = np.zeros(len(x)), np.full(len(x), 3*w)
    for _ in range(16):
        t = (lo+hi)*.5
        xx = np.maximum(0, abs(o[:, 0]+ray[:, 0]*t)-(w-rx))/rx
        yy = np.maximum(0, abs(o[:, 1]+ray[:, 1]*t)-(h-ry))/ry
        inside = xx**power+yy**power <= 1
        lo, hi = np.where(inside, t, lo), np.where(inside, hi, t)
    floor = o[:, 2]/np.maximum(-ray[:, 2], 1.e-8)
    distance = np.minimum(floor, hi)
    xyz = o+np.maximum(.02*w, distance[:, None])*ray
    if free_ray is False and not classify:
        return xyz
    xx = np.maximum(0, abs(xyz[:, 0])-(w-rx))/rx
    yy = np.maximum(0, abs(xyz[:, 1])-(h-ry))/ry
    # Check the unclamped distance and the far exit bracket. Classifying
    # by proximity to the *rounded* boundary alone would mark a valid far
    # exit outside due to the finite number of bisection steps.
    miss = (distance <= .02*w) | ((floor < lo) & (xx**power+yy**power > 1.+1.e-7))
    kind = np.where(miss, 2, xyz[:, 2] > height).astype(np.uint8)
    if free_ray is not False:
        use = miss if free_ray is True else np.asarray(free_ray)
        require(use.dtype == np.bool_ and use.shape == miss.shape, "invalid angular support")
        # A finite homogeneous representative keeps the same native lens,
        # implicit row and motion projector. Range is not an observation.
        xyz[use] = o[use]+(1.e5*w)*ray[use]
    return (xyz, kind) if classify else xyz


def instant(core, rig, states, idx, xyz):
    """Disjoint constant splines for the pose initializer only."""
    return core.project_motion_xyz_jacobian(rig, np.repeat(states, 4, axis=0), 0., 1., 1080,
                                            4.*idx+1.5, xyz)


def action(rig, q, xyz, tilt_axis):
    # First-order local directions. Always re-evaluate the actual native camera.
    jac = q["jacobian_xyz"]
    delta = xyz-rig[15:18]
    u = np.einsum("nij,nj->ni", jac, np.cross(rig[9:12], delta))
    v = np.einsum("nij,nj->ni", jac, np.cross(tilt_axis, delta))
    return np.stack([u, v, q["uv"]-rig[26:28]+rig[29:31]], axis=-1)


def blocks(n, idx, jac, error, weight):
    def acc(x):
        return np.bincount(idx, weights=weight*x, minlength=n)
    b = np.einsum("nki,nk->ni", jac, error)
    h = np.einsum("nki,nkj->nij", jac, jac)
    return (np.stack([acc(x) for x in h.reshape(-1, 9).T], axis=-1).reshape(-1, 3, 3),
            np.stack([acc(x) for x in b.T], axis=-1))


def anchors(f, views, rig, rows, pairs):
    first = np.r_[0, np.cumsum(rows[:, 3].astype(int))]
    estimates, world, obs = [], [], []
    for row, l, r in zip(rows, first, first[1:]):
        _, _, cam, i, _ = views[int(row[1])]
        src, target = np.split(pairs[l:r].astype(float), 2, axis=1)
        pose = cam.pose(f.core, cam.time[i]+cam.rig[37]*(src[:, 1]/1079.-.5))
        xyz = navigation_xyz(f.board, pose, src)
        seed = cam.pose(f.core, cam.time[i])["values"][0, :3].copy()
        mat = row[4:].reshape(2, 3)
        seed[2] += np.log(np.hypot(*mat[:, 0]))
        seed[:2] -= (mat@np.r_[cam.rig[26:28], 1]-rig[26:28])/np.exp(seed[2])
        estimates.append(seed)
        world.append(xyz)
        obs.append(target)
    xyz, uv = np.concatenate(world), np.concatenate(obs)
    n = len(rows)
    x = np.array(estimates)
    idx = np.repeat(np.arange(n), np.diff(first))
    for scale in (40., 15., 6., 4., 3.):
        q = instant(f.core, rig, x, idx, xyz)
        pose = f.core.evaluate_motion_camera(rig, np.repeat(x, 4, 0), 0., 1., np.arange(n)*4.+1.5)
        axes = np.einsum("nji,j->ni", pose["rotation"], rig[12:15])
        err = q["uv"]-uv
        j = action(rig, q, xyz, axes[idx])
        ok = (q["status"] == 0) & np.isfinite(j).all((1, 2))
        weight = 1./(1+np.sum(err[ok]**2, axis=1)/scale**2)
        h, g = blocks(n, idx[ok], j[ok], err[ok], weight)
        step = np.linalg.solve(h + np.diag([2.e4, 2.e4, 50.]), g[..., None])[..., 0]
        x -= step.clip(-.2, .2)
    q = instant(f.core, rig, x, idx, xyz)
    residual = np.linalg.norm(q["uv"]-uv, axis=1)
    residual[q["status"] != 0] = np.inf
    error = np.array([np.median(residual[a:b]) for a, b in zip(first, first[1:])])
    radius = np.array([np.sqrt(uv[a:b].var(0).sum()) for a, b in zip(first, first[1:])])
    score = np.sqrt(rows[:, 2])*np.minimum(1., radius/280.)/(2.+error)
    score[(error > 18.) | ~np.isfinite(error)] = 0
    return x, score, error, radius


def background_travel(tr):
    """Upper quantile in source pixels per native interval. Unknown stays unknown."""
    pairs, offsets = tr["flow"], tr["offsets"]
    travel = np.full(len(offsets)-1, np.nan)
    for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
        z = pairs[a:b]
        z = z[z[:, 6] > 0]
        if len(z) >= 16:
            travel[i] = np.percentile(np.linalg.norm(z[:, 2:4]-z[:, :2], axis=1), 85)
    return travel


def supported_runs(ids, y, travel):
    """Reject a false visit to a repeated design only with two measured transitions."""
    keep = np.ones(len(ids), bool)
    def distance(a, b):
        scale = np.exp(np.minimum(a[..., 2], b[..., 2]))
        return np.hypot(np.linalg.norm(a[..., :2]-b[..., :2], axis=-1)*scale,
                        800.*(a[..., 2]-b[..., 2]))

    # Use a loose bound, allowing for peripheral zoom, pose uncertainty and parallax.
    # A single discontinuity, missing flow or genuine fast pan cannot close a loop.
    bounds = np.array([np.sum(travel[a:b]) for a, b in zip(ids, ids[1:])])
    jump = distance(y[:-1], y[1:])
    breaks = np.flatnonzero(jump > 180.+3.*bounds)
    # A return boundary must never double as the departure for the next run,
    # including when missing data prevented us from resolving the first one.
    for l, r in zip(breaks[::2], breaks[1::2]):
        bridge = distance(y[l], y[r+1])
        if bridge <= 180.+3.*np.sum(bounds[l:r+1]) and bridge < .7*min(jump[l], jump[r]):
            keep[l+1:r+1] = False
    return keep


def terminal_votes(ids, picks, index, x, score, travel):
    """A cut has no return boundary. Check an alternative against two supported neighbours."""
    if len(ids) < 3:
        return []
    changed = []
    for end, adjacent, previous in ((0,1,2),(-1,-2,-3)):
        def plausible(i, j, values):
            a,b = sorted((ids[i], ids[j]))
            limit = 180.+3.*np.sum(travel[a:b])
            delta = values-picks[j]
            scale = np.exp(np.minimum(values[...,2],picks[j,2]))
            dist = np.hypot(np.linalg.norm(delta[..., :2],axis=-1)*scale,800.*delta[...,2])
            return dist, limit
        step, bound = plausible(end, adjacent, picks[end])
        prior, cap = plausible(adjacent, previous, picks[adjacent])
        if not (step > bound and prior <= cap):
            continue
        options = np.flatnonzero((index == ids[end]) & (score > 0))
        d, _ = plausible(end, adjacent, x[options])
        far, allowed = plausible(end, previous, x[options])
        keep = (d <= bound) & (far <= allowed) & (d < .7*step)
        if not keep.any():
            continue
        feasible = options[keep]
        best = feasible[np.argmax(score[feasible])]
        # A weak isolated image match cannot override missing or contradictory flow.
        if score[best] < .5*score[options].max():
            continue
        picks[end] = x[best]
        changed.append(int(ids[end]))
    return changed


def consensus(t, index, x, score, travel=None, *, decisions=None):
    # Keep competing hypotheses for the audit. Resolve repeated lettering with
    # independent reference votes first, and adjacent temporal support second.
    available = np.unique(index[score > 0])
    require(len(available) > 1, "insufficient localization support")
    picks = []
    for i in available:
        ids = np.flatnonzero((index == i) & (score > 0))
        u = x[ids]
        delta = (u[:, None]-u[None, :])*np.exp(np.median(u[:, 2]))
        delta[:, :, 2] = (u[:, None, 2]-u[None, :, 2])*700.
        support = 1/(1+np.sum(delta**2, axis=-1)/20.**2)
        a = support@score[ids]
        weight = support[a.argmax()]*score[ids]
        picks.append(np.average(u, weights=weight, axis=0))
    y = np.array(picks)
    if travel is not None:
        changed = terminal_votes(available, y, index, x, score, travel)
        if decisions is not None:
            decisions.extend(changed)
        keep = supported_runs(available, y, travel)
        available, y = available[keep], y[keep]
    # Temporal outlier removal for isolated bad votes. Measured camera motion
    # is recovered below from flow, never interpolated across shot boundaries.
    for _ in range(3):
        if len(y) < 4:
            break
        d = np.diff(y, axis=0)
        scale = np.c_[np.exp(y[:, 2]), np.exp(y[:, 2]), np.full(len(y), 800.)]
        jump = np.linalg.norm(d*scale[:-1], axis=1)
        forward = np.linalg.norm((d[1:]+d[:-1])*scale[1:-1], axis=1)
        bad = (np.minimum(jump[1:], jump[:-1]) > 100) & (forward < .7*np.maximum(jump[1:], jump[:-1]))
        good = np.r_[True, ~bad, True]
        if good.all():
            break
        available, y = available[good], y[good]
    return np.stack([np.interp(t, available, col) for col in y.T], axis=-1), available, y


def spline(pts, tb, rig, x):
    dt = (pts[1]-pts[0])*float(Fraction(*tb))
    require(np.ptp(np.diff(pts)) == 0 and dt > abs(rig[37])*.5, "spline clock")
    time = (pts-pts[0])*float(Fraction(*tb))
    # At a knot the cubic is (c[-1]+4c[0]+c[1])/6. Linear end extension.
    n = len(x)
    mat = sparse.diags((np.r_[np.ones(n-2), 0.], np.r_[6., np.full(n-2, 4.), 6.],
                        np.r_[0., np.ones(n-2)]), (-1, 0, 1), format="csc")
    c = spsolve(mat, x*6)
    ctrl = np.vstack([3*c[0]-2*c[1], 2*c[0]-c[1], c, 2*c[-1]-c[-2], 3*c[-1]-2*c[-2]])
    return Camera(pts, rig, ctrl, time, -2*dt, dt)


def difference(n):
    return sparse.kron(sparse.diags([-1., 1.], [0, 1], shape=(n-1, n)), sparse.eye(3), format="csr")


def diagonal(h):
    n = len(h)
    return sparse.bsr_matrix((h, np.arange(n), np.arange(n+1)), shape=(3*n, 3*n)).tocsr()


def flow_sample(tr, samples):
    pairs, offsets = tr["flow"], tr["offsets"]
    selected = []
    for a, b in zip(offsets, offsets[1:]):
        live = a+np.flatnonzero(pairs[a:b, 6])
        if samples and len(live) > samples:
            live = live[np.linspace(0, len(live)-1, samples).astype(int)]
        selected.append(live)
    ids = np.concatenate(selected)
    idx = np.repeat(np.arange(len(selected)), list(map(len, selected)))
    return idx, pairs[ids].astype(float)


def shot_flow(w, k, c):
    """All consensus matches between native exposures inside one live shot."""
    root = w["out"]
    file = root/(k+"_track.npz")
    with np.load(file) as tr, np.load(root/(k+"_seed.npz")) as z:
        live = z["live"]
        require(np.array_equal(z["pts"], tr["pts"]) and np.array_equal(z["pts"][live], c.pts)
                and np.all(np.diff(np.flatnonzero(live)) == 1), "tracking clock")
        idx, pairs = flow_sample(tr, None)
        take = live[idx] & live[idx+1]
        change = z["cadence"][live[:-1] & live[1:]]
        return idx[take]-np.flatnonzero(live)[0], pairs[take], change


def slow_sectors(idx, pairs, change, dt):
    """Classify slow intervals from observed motion, independent of camera fit."""
    n = len(change)
    require(dt > 0 and len(pairs) == len(idx) and np.all(np.diff(idx) >= 0)
            and np.all((idx >= 0) & (idx < n)), "flow order")
    count = np.bincount(idx, minlength=n)
    speed = np.full(n, np.nan)
    for i, stop in enumerate(np.cumsum(count)):
        if count[i] < 24 or change[i]:
            continue
        block = pairs[stop-count[i]:stop]
        speed[i] = np.percentile(np.linalg.norm(block[:, 2:4]-block[:, :2], axis=1), 75)/dt
    sector = np.clip((pairs[:, 0]//640).astype(int), 0, 2)
    slow = speed[idx] <= 200.
    counts = np.bincount(3*idx[slow]+sector[slow], minlength=3*n).reshape(n, 3)
    return speed, sector, counts


def flow_error(f, c, idx, pairs, *, free_ray=False, classify=False):
    uv = pairs[:, :2]
    pose = c.pose(f.core, c.time[idx]+c.rig[37]*(uv[:, 1]/1079.-.5))
    xyz = navigation_xyz(f.board, pose, uv, free_ray=free_ray, classify=classify)
    if classify:
        xyz, kind = xyz
    q = c.project(f.core, idx+1, xyz, jac=True)
    v = np.einsum("nji,j->ni", pose["rotation"], c.rig[12:15])
    j = action(c.rig, q, xyz, v)
    use = (q["status"] == 0) & np.isfinite(j).all((1, 2))
    result = q["uv"]-pairs[:, 2:4], j, use
    return (*result, kind) if classify else result


def stabilize(f, rig, pts, tb, x, ids, anchors, tr, witness=None, *, trace=None):
    rows, pair = flow_sample(tr, 35)
    n = len(pts)
    change = cadence(tr)
    d = difference(n)
    dd = difference(n-1)@d
    for step, size in enumerate((30., 8., 2., 1., .7, .65, .65, .65)):
        c = spline(pts, tb, rig, x)
        e, j, use = flow_error(f, c, rows, pair)
        s = np.c_[np.exp(x[:, 2]), np.exp(x[:, 2]), np.full(n, 800.)]
        err = e[use]
        weight = 1./np.sqrt(1.+np.sum(err*err, axis=1)/size**2)
        h, g = blocks(n-1, rows[use], j[use], err, weight)
        support = np.bincount(rows[use], weight, minlength=n-1)
        denom = np.maximum(18, support)
        H = d.T@diagonal(h/denom[:, None, None])@d
        G = d.T@(g/denom[:, None]).ravel()
        # The texture-flow term constrains differences. Absolute views provide
        # the missing low frequencies and fix the per-shot gauge.
        a = (x[ids]-anchors)*s[ids]
        norm = np.linalg.norm(a, axis=1)
        weight = (1./(1+(norm/max(12, size*3))**2))[:, None]
        w = np.zeros_like(s)
        w[ids] = weight*s[ids]**2*(.04 if step < 3 else .012)
        prior = np.zeros_like(x)
        prior[ids] = x[ids]-anchors
        penalty = np.where(change[:-1] | change[1:], .00005, .045)
        regularizer = sparse.diags((s[1:-1]**2*penalty[:, None]).ravel())
        H = H+sparse.diags((w+s**2*1.e-6).ravel())+dd.T@regularizer@dd
        G += (w*prior).ravel()+dd.T@(regularizer@(dd@x.ravel()))
        if witness is not None:
            i, xyz, uv = witness
            q = c.project(f.core, np.full(len(uv), i), xyz, jac=True)
            require(not np.any(q["status"]), "invalid reference propagation")
            axis = c.pose(f.core, c.time[i])["rotation"][0].T@rig[12:15]
            v = action(rig, q, xyz, axis)
            r = q["uv"]-uv
            wt = .012/len(uv)/np.sqrt(1.+np.sum(r*r, axis=1)/36.)
            a1, b1 = blocks(n, np.full(len(uv), i), v, r, wt)
            H += diagonal(a1)
            G += b1.ravel()
        delta = spsolve(H.tocsc(), -G).reshape(-1, 3)
        if trace is not None:
            trace.append(np.max(abs(delta)/[.1,.09,.18],axis=1))
        x = x+np.clip(delta, [-.1, -.09, -.18], [.1, .09, .18])
        require(np.isfinite(x).all(), "non-finite stabilization")
    return x


def wide_reference(preferred, ranges, estimates):
    """Avoid extrapolating the short-focal end of the zoom law from a tight shot."""
    # One vote per target instant. Require at least three distinct instants
    # wider than the reference, even if a repeated logo has many matches.
    if len(estimates) < 3:
        return preferred
    wide = np.partition(estimates, 2)[2]
    # The ratio comes from a local 2-D similarity on a non-planar scene.
    # Leave a 20% margin before replacing an installation-wide calibration
    # with one that may be supported by only one historic shot.
    if wide >= .80*ranges[preferred][0]:
        return preferred
    candidates = [k for k, (lo, hi) in ranges.items() if lo <= wide]
    return max(candidates, key=lambda k: ranges[k][1], default=preferred)


def lens_weight(log_f, full, zero):
    """Quintic partition of unity, with zero first and second slopes at both knots."""
    require(np.isfinite([full, zero]).all() and zero > full, "empty zoom transition")
    u = np.clip((np.asarray(log_f) - full) / (zero - full), 0., 1.)
    return (1.-u)**3 * (1.+3.*u+6.*u**2)


def lens_increment(rig, log_f):
    full, zero = rig[43:45]
    x = np.asarray(log_f) - full
    v = np.stack([np.ones_like(x), x, x*x], axis=-1)
    return (v @ rig[45:].reshape(3, 4)) * lens_weight(log_f, full, zero)[..., None]


def localized_rig(base, target, limits):
    """Continue Brown differences in log focal length below the existing calibration hinge."""
    require(len(base) == len(target) == 43 and np.array_equal(base[[24, 38]], target[[24, 38]]),
            "incompatible zoom references")
    full, zero = np.log(limits)
    require(full < zero and (zero <= base[38] or np.array_equal(base[39:], target[39:])),
            "transition crosses a non-smooth calibration knot")
    diff = target-base
    z = full-np.log(base[24])
    h = max(0., base[38]-full)
    a = diff[[31, 33, 35, 36]]
    b = np.r_[diff[[32, 34]], 0., 0.]
    c = diff[39:43]
    return np.r_[base, full, zero, a+z*b+h*h*c, b-2.*h*c, c]


def zoom_limits(rig, support, safe_minima, maximum):
    """Use the calibrated lower knot and leave readout/iteration headroom before any safe shot."""
    full = float(support[0])
    zero = min(full*1.4, np.exp(rig[38]), float(maximum),
               min(safe_minima, default=np.inf)*.94)
    require(0. < full < zero, "no disjoint calibrated transition")
    return np.array([full, zero])


def lens_domain(rig, focal):
    """Screen the entire sensor disk for loss of monotonicity at each zoom.

    The two eigenvalues of radial distortion are L and L + r*dL/dr.
    Subtract an upper bound on the tangential Jacobian norm. Include a
    small margin outside the corner for the inverse and the row search.
    """
    z = np.log(np.asarray(focal)/rig[24])
    h = np.maximum(rig[38]-np.log(focal), 0.)**2
    basis = np.column_stack((np.ones_like(z), z, h))
    dx = 959.5+abs(rig[26]+z*rig[29]-959.5)
    dy = 539.5+abs(rig[27]+z*rig[30]-539.5)
    radius = 1.08*np.hypot(dx*np.exp(-rig[28]/2.), dy*np.exp(rig[28]/2.))/focal
    p, q = rig[35]+h*rig[41], rig[36]+h*rig[42]
    a, b = basis@rig[[31, 32, 39]], basis@rig[[33, 34, 40]]
    if len(rig) == 57:
        da, db, dp, dq = lens_increment(rig, np.log(focal)).T
        a, b, p, q = a+da, b+db, p+dp, q+dq
    tang = np.hypot(p, q)
    def low(u, v):
        r2 = radius**2
        s = np.clip(-u/np.where(v > 0, 2*v, 1.), 0., r2)
        return 1. + np.minimum(np.minimum(0., r2*(u+v*r2)), np.where(v > 0, s*(u+v*s), 0.))
    return np.minimum(low(a,b), low(3*a,5*b))-6*tang*radius, radius, basis


def condition_zoom(rig, focus_range, estimates, *, measured=False):
    """Regularize an extrapolated, folding radial law before solving poses.

    Keep calibrated displacement in pixel space. Where there is no usable
    calibration, shrink radial displacement towards zero at multiple radii.
    The physical head, focal scale, principal point and timing are untouched.
    """
    valid = np.asarray(estimates)
    valid = valid[np.isfinite(valid) & (valid > 0)]
    if len(rig) != 43:
        return rig
    if measured:
        require(len(valid) and len(valid) == len(estimates), "invalid measured zoom envelope")
        low, high = np.min(valid), np.max(valid)
    elif len(valid) >= 3:
        low, high = np.partition(valid, [2, len(valid)-3])[[2, len(valid)-3]]
    else:
        return rig
    focal = np.geomspace(.92*min(low, high), 1.05*max(low, high), 64)
    margin, radius, basis = lens_domain(rig, focal)
    if margin.min() >= .35:
        return rig
    slots = [31, 32, 39, 33, 34, 40]
    powers = (radius[:, None]*np.linspace(.25, 1., 8))**2
    m = np.concatenate([basis[:, None, :]*powers[:, :, None]**p for p in (1, 2)], axis=2)
    # The cubic/quintic distortions must agree over the image, not just
    # cancel each other at a single radial coordinate.
    trust = ((margin >= .6) & (focal >= focus_range[0]) & (focal <= focus_range[1]))
    ref = (m@rig[slots]) * trust[:, None]
    out = rig.copy()
    out[slots] = np.linalg.lstsq(m.reshape(-1, 6), ref.ravel(), rcond=None)[0]
    require(lens_domain(out, focal)[0].min() >= .35, "unsafe reference lens over target zoom")
    return out


def supported_reference(chosen, rigs, ranges, estimates, metres):
    """Avoid extrapolating a pivot/lever cancellation across a new zoom range.

    Give each independent programme one vote, even with many historic cuts.
    Compare the transverse offset in camera coordinates, not absolute room
    coordinates. Do not combine pieces of two calibrations.
    """
    valid = np.sort([v for v in estimates if np.isfinite(v) and v > 0.])
    if len(valid) < 5 or valid[2] >= ranges[chosen][0]:
        return chosen
    others = {}
    for name, rig in rigs.items():
        programme = name.split("/")[0]
        if programme != chosen.split("/")[0] and len(rig) == len(rigs[chosen]):
            others.setdefault(programme, []).append(rig[19]*metres)
    if len(others) < 2:
        return chosen
    offsets = np.array([np.median(v) for v in others.values()])
    median = np.median(offsets)
    radius = max(.25, 6.*np.median(abs(offsets-median)))
    if abs(rigs[chosen][19]*metres-median) <= radius:
        return chosen
    eligible = [name for name, rig in rigs.items()
                if len(rig) == len(rigs[chosen]) and abs(rig[19]*metres-median) <= radius
                and ranges[name][0] <= ranges[chosen][0]]
    return min(eligible, key=lambda name: (max(ranges[name][0]/valid[2], valid[-3]/ranges[name][1]),
                                           ranges[name][0], -ranges[name][1], name), default=chosen)


def mount_reference(w, mount, views, core):
    """Select one physical installation for all its shots, including single-shot reruns."""
    from ..review.ptz_inputs import read
    root = w["out"]
    bank = root/"references"/"index.json"
    names = read(bank)["views"]
    rigs, ranges, focal, focal_by_view = {}, {}, [], {}
    for _, _, cam, i, number in views:
        name = names[number]["programme"]
        # Historical registrations may carry a different lens in every cut.
        # Only load_bank's verified shared seed can pool the focal ranges.
        if name != w["spec"]["mount_seed"]:
            name += "/"+names[number]["shot"]
        if number not in focal_by_view:
            pose = cam.pose(core, cam.time)
            require(not pose["status"].any(), "reference pose")
            fx = pose["fx"]
            focal_by_view[number] = fx
            require(np.array_equal(rigs.setdefault(name, cam.rig), cam.rig), "split reference mount")
            lo, hi = ranges.get(name, (np.inf, 0.))
            ranges[name] = min(lo, fx.min()), max(hi, fx.max())
        focal.append(focal_by_view[number][i])
    estimates = []
    for k, shot in w["shots"].items():
        path = root/(k+"_matches.npz")
        if shot["mount"] != mount or not path.is_file():
            continue
        with np.load(path) as z:
            require(str(z["bank_sha256"]) == digest(bank) and
                    str(z["track_sha256"]) == digest(root/(k+"_track.npz")), "mount match binding")
            rows = z["rows"]
        scales = np.hypot(rows[:, 4], rows[:, 7])
        fx = np.asarray(focal)[rows[:, 1].astype(int)]*scales
        estimates.extend(np.median(fx[rows[:, 0] == t]) for t in np.unique(rows[:, 0]))
    name = wide_reference(w["spec"]["mount_seed"], ranges, estimates)
    name = supported_reference(name, rigs, ranges, estimates, w["metres"])
    print(mount, "reference", name, "focal range", np.round(ranges[name]), flush=True)
    return name, rigs[name], ranges[name], np.asarray(estimates)


def resect(w, args):
    f = field(w)
    if f.core.supports_parallel_motion_projection:
        f.core.motion_projection_threads = args.workers
    for mount in sorted({s["mount"] for k, s in w["shots"].items() if not args.shot or args.shot == k}):
        if w.get("selected_mount", mount) != mount:
            continue
        views, _ = load_bank(w, mount)
        reference, rig, focus_range, estimates = mount_reference(w, mount, views, f.core)
        original = rig
        if "native_envelope" in w:
            rig = condition_zoom(original, focus_range, w["native_envelope"], measured=True)
        else:
            rig = condition_zoom(original, focus_range, estimates)
        if "transition_limits" in w:
            rig = localized_rig(original, rig, w["transition_limits"])
        conditioning = {}
        if rig is not original:
            conditioning = dict(reference_rig=original, zoom_conditioned=True)
            if "native_envelope" in w:
                conditioning["measured_envelope"] = w["native_envelope"]
            print(mount, "conditioned extrapolated radial coefficients", flush=True)
        for k, s in w["shots"].items():
            if s["mount"] != mount or (args.shot and k != args.shot):
                continue
            root, pts = w["out"], s["pts"]
            navfile = root/(k+"_matches.npz")
            file = root/(k+"_track.npz")
            with np.load(navfile) as z:
                require(str(z["track_sha256"]) == digest(file) and
                        str(z["bank_sha256"]) == digest(root/"references"/"index.json"), "match binding")
                rows, pairs = z["rows"], z["pairs"]
            votes, score, error, radius = anchors(f, views, rig, rows, pairs)
            with np.load(file) as tr:
                require(np.array_equal(pts, tr["pts"]), "resection clock")
                travel = background_travel(tr)
                index = rows[:, 0].astype(int)
                changes = []
                x, ids, y = consensus(np.arange(len(pts)), index, votes, score, travel, decisions=changes)
                if changes:
                    print(k, "reselected terminal anchors", pts[changes].tolist(), flush=True)
                rejected = np.setdiff1d(index[score > 0], ids)
                trace = []
                state = stabilize(f, rig, pts, w["tb"], x, ids, y, tr, intake(w, k),trace=trace)
                idx, pairs = flow_sample(tr, 42)
                jumps = cadence(tr)
            cam = spline(pts, w["tb"], rig, state)
            e, _, valid = flow_error(f, cam, idx, pairs)
            rms = np.linalg.norm(e[valid], axis=1)
            dist = np.linalg.norm((state[ids]-y)*np.c_[np.exp(state[ids, 2]), np.exp(state[ids, 2]),
                                                    np.full(len(ids), 800.)], axis=1)
            print(k, "views", len(y), "deviation", np.round(np.percentile(dist, [50, 95, 100]), 2),
                  "flow", np.round(np.percentile(rms, [50, 95, 100]), 2), "focal",
                  np.round(np.exp([min(state[:, 2]), max(state[:, 2])])), flush=True)
            save_arrays(w.get("seed_output", root)/(k+"_seed.npz"), pts=pts, live=s["live"], votes=votes, weight=score, error=error,
                        radius=radius, anchors=ids, context_ptz=state, context_initial=x, cadence=jumps,
                        anchor_ptz=y, rejected_anchors=rejected, background_travel=travel, step_fraction=trace,
                        reselected_pts=pts[np.asarray(changes,int)],
                        rig=rig, mount_reference=reference, reference_focal=focus_range,
                        estimated_focal=estimates, flow_idx=idx, flow_uv=e, flow_valid=valid,
                        matches_sha256=digest(navfile), source_sha256=w["source_sha256"],
                        config_sha256=w["config_sha256"], field_sha256=w["field"], **conditioning)


def cadence(tr):
    """Relax acceleration only around very well supported displacement changes.

    Native PTS and every decoded image remain unchanged. A large coherent
    jump is evidence about image displacements, not a replacement clock.
    """
    flow = tr["flow"]
    offsets = tr["offsets"]
    diffs, counts = [], []
    for a, b in zip(offsets, offsets[1:]):
        v = flow[a:b]
        v = v[v[:, 6] > 0]
        diffs.append(np.median(v[:, 2:4]-v[:, :2], axis=0) if len(v) else np.zeros(2))
        counts.append(len(v))
    ref = median_filter(np.array(diffs), size=(9, 1))
    dev = np.linalg.norm(diffs-ref, axis=1)
    return (dev > np.maximum(4., .47*np.linalg.norm(ref, axis=1))) & (np.array(counts) >= 16)


def intake(w, k):
    witness = next(s.get("classification_witness") for s in w["scope"]["shots"] if s["id"] == k)
    ref = w["scope"].get("camera_assignment_evidence", {}).get("pixels")
    if not witness:
        return None
    if witness.get("method") == "direct_board_landmark_read":
        data = read(checked(witness["data"]))
        require(data["target_pts"] == witness["target_pts"] and
                data["reference"][:2] == [witness["reference_programme"], witness["reference_shot"]],
                "classification landmark source "+k)
        xyz = np.asarray(data["reference_xyz"], float)
        uv = np.asarray(data["target_uv"], float)
    elif ref:
        xyz, uv = classification_pairs(ref, k, witness["measured_pairs"])
    else:
        return None
    pts = w["shots"][k]["pts"]
    ix = np.flatnonzero(pts == witness["target_pts"])
    count = witness["measured_pairs"]
    require(count > 0 and xyz.shape == (count, 3) and uv.shape == (count, 2), "classification pairs")
    require(len(ix) == 1 and np.isfinite(xyz).all() and np.isfinite(uv).all(), "classification clock")
    # Only the UV was measured. Its position along the reference ray was inferred.
    return int(ix[0]), xyz, uv


def classification_pairs(ref, k, count):
    with np.load(checked(ref)) as z:
        require(k+"_used" in z and k+"_reference_xyz" in z, "missing classification pairs "+k)
        use = z[k+"_used"]
        require(use.dtype == bool and use.ndim == 1 and use.sum() == count, "classification pairs")
        # Older evidence called the same target coordinates "short_uv".
        # Reference UV belongs to a different camera and cannot stand in for them.
        keys = [name for name in (k+"_target_uv", k+"_short_uv") if name in z]
        require(keys, "missing classification target coordinates "+k)
        coords = z[keys[0]]
        reference = z[k+"_reference_xyz"]
        require(coords.shape == (len(use), 2) and reference.shape == (len(use), 3),
                "classification coordinate shape "+k)
        if len(keys) == 2:
            other = z[keys[1]]
            require(other.shape == coords.shape and np.array_equal(coords[use], other[use]),
                    "ambiguous classification target coordinates "+k)
        return reference[use].astype(float), coords[use].astype(float)


def trajectory_domain(cam,field):
    """Check the live clock, both readout extremes and every intermediate midpoint."""
    from ..review.ptz_pixels import model_samples
    data=model_samples(cam,field)
    require(not data["invalid"].any(),"invalid pose over native readout")
    focal=np.exp(data["ptz"][:,:,2])
    require(np.isfinite(focal).all() and np.all(focal>0.),"unsupported native zoom")
    if len(cam.rig) not in (38,43,57):
        raise ValueError("unrecognised camera model")
    if len(cam.rig)==38:
        return focal,np.ones_like(focal)
    margin=lens_domain(cam.rig,focal.ravel())[0].reshape(focal.shape)
    require(np.isfinite(margin).all(),"non-finite lens margin")
    return focal,margin


def measured_envelope(focal):
    """Actual poses are not sparse image-scale guesses. Keep even a single boundary extremum."""
    require(len(focal)>0 and np.isfinite(focal).all() and np.min(focal)>0,"actual focal range")
    return np.array([np.min(focal),np.max(focal)])
