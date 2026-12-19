"""A shot-wide constrained spline solve against fixed physical and native image evidence."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from . import ptz_autofit as auto, ptz_curve_repair as curve, ptz_joint_repair as joint
from . import ptz_local_fit as fit, ptz_resection as nav, ptz_bundle as bundle
from ..review.ptz_inputs import require


def chart(c, *, fine=False):
    """Express a correction at native cadence, even on a subdivided incumbent."""
    dt = c.time[1]-c.time[0]
    order = int(round(np.log2(dt/c.dt)))
    n = len(c.pts)+4
    require(order >= 0 and abs(dt-2**order*c.dt) < 1.e-9
            and len(c.ctrl) == 1+(n-1)*2**order
            and abs(c.first+2*dt-c.time[0]) < 1.e-9, "unexpected PTZ support")
    base = replace(c, ctrl=c.ctrl[::2**order].copy(), dt=dt)
    if fine:
        base = c
        for _ in range(max(0, 2-order)):
            base = curve.bisect(base)
        order = 0
    focal = np.exp(curve.tidy_padding(base).ctrl[:, 2])
    return base, np.c_[focal, focal, np.full(len(focal), 960.)], order


def apply(c, base, mag, order, solution):
    delta = replace(base, ctrl=solution.reshape(-1, 3)/mag)
    for _ in range(order):
        delta = curve.bisect(delta)
    source = c if order else base
    return replace(source, ctrl=source.ctrl+delta.ctrl)


def advertisements(f):
    anchors = [f.exact(key, np.linspace(0., 1., 13)) for key, path in f.paths.items()
               if path["layer"] == "advertisement" and path["kind"] == 8]
    return np.vstack(anchors) if anchors else np.empty((0, 3))


def patch_rows(c, f, records):
    """Interpret template offsets as relative observations, never as absolute surveyed UV."""
    t = np.array([int(r["pts"]) for r in records], np.int64)
    i = np.searchsorted(c.pts, t)
    require((i < len(c.pts)-1).all() and np.array_equal(c.pts[i], t), "non-native patch clock")
    refs = np.array([int(r["reference"]) for r in records], int)
    world = advertisements(f)
    require(((refs >= 0) & (refs < len(world))).all(), "unknown ad point")
    xy = np.array([[float(r["measured_x"]), float(r["measured_y"])] for r in records]).reshape(-1, 2)
    quality = np.array([float(r["axis_ratio"]) for r in records])
    require(np.isfinite(xy).all() and np.isfinite(quality).all(), "bad patch")
    # Preserve even ill-conditioned readings at low mass. Normalize per source interval.
    mass = np.clip(quality/.025, .005, 1.)
    mass /= np.maximum(4., np.bincount(i, mass, minlength=len(c.pts))[i])
    return dict(frame=i, xyz=world[refs], uv=xy, mass=mass)


def patch_residual(c, f, rows):
    i = rows["frame"]
    if not len(i):
        return np.empty((0, 2))
    out = []
    for index in (i, i+1):
        q = c.project(f.core, index, rows["xyz"])
        require(not q["status"].any(), "missing patch projection")
        out.append(q["uv"])
    return out[1]-out[0]-rows["uv"]


def balanced_residual(i, e, n, scale):
    """Robustify deviations from interval motion, preserving coherent large displacements."""
    median = np.column_stack([joint.by_median(i, v, n)[1] for v in e.T])
    return 1./(1.+np.sum((e-median[i])**2, axis=1)/scale**2)


def patch_system(c, base, f, mag, rows):
    i = rows["frame"]
    n = mag.size
    if not len(i):
        return sparse.csr_matrix((n, n)), np.zeros(n)
    e = patch_residual(c, f, rows)
    wt = rows["mass"] * balanced_residual(i, e, len(c.pts), .85)
    H, g = sparse.csr_matrix((n, n)), np.zeros(n)
    for axis in np.eye(2):
        z = dict(rows, relative=True, n=np.tile(axis, (len(i), 1)), base=e@axis)
        A, y, _ = fit.matrix(c, base, f, mag, z)
        require(np.max(abs(y-e@axis)) < 1.e-5, "motion chart mismatch")
        H += A.T.multiply(wt) @ A
        g += A.T @ (wt*y)
    return H, g


def flow_system(w, k, f, c, base, mag):
    """Include the original links on both native row times. No links across edits."""
    idx, pairs, _ = nav.shot_flow(w, k, c)
    n = len(c.pts)-1
    H, g = sparse.csr_matrix((mag.size, mag.size)), np.zeros(mag.size)
    S = sparse.diags(1./mag.ravel())
    for start in range(0, n, 128):
        sl = slice(*np.searchsorted(idx, [start, start+128]))
        i, uv = idx[sl], pairs[sl]
        if not len(i):
            continue
        err, jac, ok = nav.flow_error(f, c, i, uv)
        i, uv, err = i[ok], uv[ok], err[ok]
        if not len(i):
            continue
        cell = i*24 + np.clip(uv[:, 0]//320, 0, 5).astype(int)+6*np.clip(uv[:, 1]//270, 0, 3).astype(int)
        wt = 1./np.maximum(3, np.bincount(cell)[cell])
        band = np.clip((uv[:, 1]//90).astype(int), 0, 11)
        wt *= balanced_residual(i*12+band, err, n*12, .75)
        wt /= np.maximum(1., np.bincount(i, wt)[i])
        A = bundle.relative_motion(base, i, uv, jac[ok]) @ S
        # Keep a large coherent velocity change in the normal equations even
        # when most of the shot has subpixel motion.
        amplitude = joint.by_median(i, np.linalg.norm(err, axis=1), n)[1]
        wt *= 1.+np.minimum(5., (amplitude[i]/1.5)**2)
        wt = np.repeat(wt, 2)
        H += A.T.multiply(wt) @ A
        g += A.T @ (wt*err.ravel())
    return H, g, len(idx)


def envelope(old, ceiling=4., margin=.05, room=.85):
    # Keep the origin feasible even for a previously marginal measurement.
    return np.where(abs(old) < ceiling, np.maximum(ceiling-margin, abs(old)),
                    abs(old)+room)


def coordinate_limits(B, err, raw, fixed):
    """Fixed 2-D observations get a polygonal norm bound in addition to axis bounds."""
    count = len(raw)
    cap = np.where(abs(raw) < 2., 3.90, abs(raw)+.93)
    upper = np.r_[cap, cap[fixed]]
    yield B, -upper-err, upper-err
    ids = np.flatnonzero(fixed)
    if len(ids):
        for angle in np.pi*np.arange(1, 8)/8:
            x, y = np.cos(angle), np.sin(angle)
            radius = cap[ids]*np.cos(np.pi/16)
            d = x*err[ids]+y*err[count:]
            yield x*B[ids]+y*B[count:], -radius-d, radius-d


def screen_system(w, f, c, base, mag, a, q, before, grids):
    """Use vertical displacements at the same material coordinates as the source audits."""
    v = joint.physical_columns(f, a, q)
    book, A = joint.surface(w, f, base, c, mag, q, before["supplement"], v, np.ones(len(c.pts), bool))
    primary = auto.signals(before)
    secondary = {("dense", m, t): val for (h, m, t), val in before["secondary"].items()
                 if h in ("rail_offset", "ice_offset")}
    rows = []
    for key, i in book.items():
        h, label, t = key
        if h == "dense":
            if key in secondary:
                rows.append((i, secondary[key][0], t, False))
            continue
        if key not in primary:
            continue
        y = primary[key][0]
        if h == "ice_vs_blue":
            ice = grids.get(("ice_offset", label, t))
            top = grids.get(("rail_offset", "top", t))
            tests = [] if ice is None or top is None else [u-b for u,b in zip(ice, top)]
        else:
            tests = grids.get(key, [])
        corroborated = len(tests) == 2 and all(np.isfinite(x) and np.sign(y)*x >= 3.5 for x in tests)
        rows.append((i, y, t, corroborated and abs(y) >= 4.))
        if h != "ice_vs_blue":
            for val in tests:
                if np.isfinite(val):
                    rows.append((i, val, t, False))
    if not rows:
        return sparse.csr_matrix((0, mag.size)), np.empty(0), np.empty(0, int), np.empty(0, bool)
    indices, ys, times, trusted = map(np.asarray, zip(*rows))
    return A[indices], ys, np.searchsorted(c.pts, times), trusted


def constrained(H, g, limits, movable):
    """Sparse convex step with a cutting plane for each violated measurement."""
    import clarabel
    cols = np.flatnonzero(movable)
    full = np.zeros(len(g))
    if not len(cols):
        return full
    cost = sparse.triu(H.tocsr()[cols][:, cols], format="csc")
    M = sparse.vstack([A[:, cols] for A, lo, hi in limits], format="csr")
    low, high = (np.concatenate([bound[j] for bound in limits]) for j in (1, 2))
    low, high = np.minimum(low, 0.), np.maximum(high, 0.)
    require(np.isfinite(low+high).all() and np.isfinite(g).all(), "nonfinite bound")
    opts = clarabel.DefaultSettings()
    opts.verbose = False
    opts.max_threads = 1
    active = np.zeros(len(low), bool)
    while True:
        B = M[active]
        jac = sparse.vstack([B, -B], format="csc")
        h = np.r_[high[active], -low[active]]
        result = clarabel.DefaultSolver(cost, g[cols], jac, h, [clarabel.NonnegativeConeT(len(h))], opts).solve()
        require(str(result.status) in ("Solved", "AlmostSolved"), "motion QP "+str(result.status))
        x = np.asarray(result.x)
        d = M@x
        bad = (d < low-1.e-5) | (d > high+1.e-5)
        if not bad.any():
            full[cols] = x
            return full
        require((bad & ~active).any(), "inaccurate feasibility")
        active |= bad


def trajectory_limits(c, base, mag):
    """Limit curvature at quarter, half and three-quarter times, even on fine grids."""
    t = c.time
    native = curve.spline_basis(c, t)
    axes = np.exp((native@c.ctrl)[:-1, 2])
    scale = np.c_[axes, axes, np.full(len(axes), 960.)]
    S = sparse.diags(1./mag.ravel())

    def deviation(cam, frac):
        B = curve.spline_basis(cam, t)
        return (1-frac)*B[:-1]+frac*B[1:]-curve.spline_basis(cam, t[:-1]+np.diff(t)*frac)

    for frac in (.25, .5, .75):
        M = sparse.kron(deviation(base, frac), sparse.eye(3), format="csr")
        A = sparse.diags(scale.ravel()) @ M @ S
        old = (deviation(c, frac) @ c.ctrl)*scale
        cap = np.maximum(.85, abs(old))
        yield A, (-cap-old).ravel(), (cap-old).ravel()


def protect_knots(c, base, protected, include):
    """Only touch supported neighbourhoods. Freeze whole cubic supports over at-risk rows."""
    t = base.first + np.arange(len(base.ctrl))*base.dt
    step = np.median(np.diff(c.time))

    def near(ticks, extent):
        if not len(ticks):
            return np.zeros(len(t), bool)
        idx = np.searchsorted(c.pts, sorted(ticks))
        require(np.array_equal(c.pts[idx], sorted(ticks)), "invalid protection clock")
        ends = c.time[idx]
        return np.searchsorted(ends, t-extent) < np.searchsorted(ends, t+extent, side="right")

    return near(protected, 2*base.dt+abs(c.rig[37])/2+2*step) | ~near(include, 5*step)

class MotionFit:
    """One full measurement block per uncut shot. The physical installation stays fixed."""

    def __init__(self, w, k, f, a, c, z, before, pixels, grids, patches, events, *, fine=None):
        self.c = c
        # A large measured inter-exposure residual can include opposite signs
        # across the readout. Preserve the original spline by exact subdivision.
        self.fine = any(float(r["flow_px"] or "nan") >= 2. for r in events) if fine is None else fine
        self.counts = np.bincount(a["frame"],minlength=len(c.pts))
        base, mag, order = self.chart = chart(c, fine=self.fine)
        self.patches = patch_rows(c, f, patches)
        self.ph, self.pg = patch_system(c, base, f, mag, self.patches)
        H, g, self.links = flow_system(w, k, f, c, base, mag)
        self.H = 5.*H
        self.g = 5.*g
        D = nav.difference(len(base.ctrl))
        D2 = nav.difference(len(base.ctrl)-1) @ D
        smooth = (.012, .018, .0005) if self.fine else (.06, .025, .015)
        self.H += smooth[0]*(D.T@D)+smooth[1]*(D2.T@D2)+sparse.eye(mag.size)*smooth[2]
        self.bounds = []
        original = auto.anchors(f, a, z)
        A, y, weights = fit.matrix(c, base, f, mag, original)
        self.bounds.extend(coordinate_limits(A, y, z["err"], a["fixed"]))
        # The protected refit also constrains the borderline 2-4 px population.
        # Use the signed residual from the Jacobian, including both fixed axes.
        raw = np.r_[z["err"], z["err"][a["fixed"]]]
        cap = envelope(raw, room=.93)
        self.strict = (A, -cap-y, cap-y)
        mass = .34*weights/(1.+(y/3.)**2)
        self.H += A.T.multiply(mass) @ A
        self.g += A.T @ (mass*y)
        # Independently established witnesses must remain valid as well.
        for witness in before.get("witnesses", ()):
            rows = witness["rows"]
            B, error, _ = fit.matrix(c, base, f, mag, rows)
            cap = np.maximum(3.90, abs(rows["base"])-.01)
            self.bounds.append((B, -cap-error, cap-error))
        surface, values, frames, trusted = screen_system(w, f, c, base, mag, a, pixels, before, grids)
        cap = envelope(values)
        self.bounds.append((surface, values-cap, values+cap))
        self.targets = surface[trusted]
        self.error = values[trusted]
        self.frames = frames[trusted]
        self.n = len(c.pts)
        self.direct = np.zeros(self.n, bool)
        for row in before["tables"][2]:
            if row["level"] == "check":
                self.direct |= (c.pts >= int(row["first_pts"])) & (c.pts <= int(row["last_pts"]))
        self.spatial = np.zeros(self.n, bool)
        self.spatial[self.frames] = self.direct[self.frames]
        self.motion = np.zeros(self.n, bool)
        require(np.array_equal([int(r["pts"]) for r in events], c.pts[:-1]), "interval order")
        for j, row in enumerate(events):
            if int(row["alarm"]) or row["preferred_state"] == "repeat":
                self.motion[j:j+2] = True
        self.bounds.append((sparse.eye(mag.size, format="csr"), np.full(mag.size, -22.), np.full(mag.size, 22.)))

    def solve(self, *, use_patches, spatial=True, frozen=None, balance=False):
        base, mag, order = self.chart
        H, g = self.H.copy(), self.g.copy()
        if use_patches:
            H += 10.*self.ph
            g += 10.*self.pg
        area = self.motion.copy()
        if spatial:
            area |= self.spatial
            # Equal influence per exposure, even when nearby scanlines share a contour.
            # For the spatial stress test, give the confirmed signal the nominal
            # mass of one more complete exposure of absolute observations.
            total = 3.+.34*self.counts[self.frames] if balance else 3.
            weight = total/np.bincount(self.frames, minlength=self.n)[self.frames]
            goal = self.error-np.sign(self.error)*3.45
            H += self.targets.T.multiply(weight)@self.targets
            g -= self.targets.T@(weight*goal)
        reach = np.pad(maximum_filter1d(area, 17), (2, 2), mode="edge")
        if self.fine:
            knot = np.rint(np.linspace(0., len(reach)-1, len(base.ctrl))).astype(int)
            reach = reach[knot]
        if frozen is not None:
            reach &= ~frozen
        limits = list(self.bounds)
        if frozen is not None:
            limits.append(self.strict)
            limits.extend(trajectory_limits(self.c, base, mag))
        u = constrained(H, g, limits, np.repeat(reach, 3))
        return apply(self.c, base, mag, order, u), u.reshape(-1, 3)
