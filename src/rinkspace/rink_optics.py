"""Small multi-view optical calibration and sensitivity checks for rink maps.

q16 extends the native q11 convention with k3, p1, p2, fy/fx-1, skew/fx.
The derivatives use the same original pixel domain for rim and ice evidence.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .rink_bundle import boundary


def extended(camera):
    a = np.asarray(camera, float)
    if a.shape[-1] == 16:
        return a.copy()
    if a.shape[-1] != 11:
        raise ValueError("Expected 11 or 16 camera parameters")
    return np.concatenate([a, np.zeros((*a.shape[:-1], 5))], axis=-1)


def _lens(q, x, y):
    k1, k2, _, _, k3, p1, p2 = q[7:14]
    r = x*x+y*y
    m = 1+r*(k1+r*(k2+r*k3))
    d = 2*(k1+r*(2*k2+r*3*k3))
    a = m+d*x*x+2*p1*y+6*p2*x
    b = d*x*y+2*(p1*x+p2*y)
    c = m+d*y*y+6*p1*y+2*p2*x
    return x*m+2*p1*x*y+p2*(r+2*x*x), y*m+p1*(r+2*y*y)+2*p2*x*y, a, b, c


def _monotone(q, r):
    # Minimum radial derivative on [0, r], including interior extrema.
    k1, k2, k3 = q[7], q[8], q[11]
    def slope(u):
        return 1+u*(3*k1+u*(5*k2+7*k3*u))
    good = slope(r) > 0
    if np.ndim(k3):
        disc = (10*k2)**2-252*k1*k3
        cubic = (k3 != 0) & (disc > 0)
        quad = (k3 == 0) & (k2 > 0) & (k1 < 0)
        u = np.where(cubic, (np.sqrt(np.maximum(disc, 0.))-10*k2) /
                     np.where(cubic, 42*k3, 1.), -3*k1/np.where(quad, 10*k2, 1.))
        return good & ~((cubic | quad) & (u > 0) & (slope(u) <= 0) & (r >= u))
    if k3:
        disc = (10*k2)**2-252*k1*k3
        if disc > 0:
            u = (np.sqrt(disc)-10*k2)/(42*k3)
            if u > 0 and slope(u) <= 0:
                good &= r < u
    elif k2 > 0 and k1 < 0:
        u = -3*k1/(10*k2)
        if slope(u) <= 0:
            good &= r < u
    return good


def project_optical(camera, xyz, z=0.):
    """Project in the native UV domain. Return NaN outside the physical branch."""
    q = extended(camera)
    X = np.asarray(xyz, float)
    if X.shape[1] == 2:
        X = np.c_[X, np.broadcast_to(z, len(X))]
    R = Rotation.from_rotvec(q[3:6]).as_matrix()
    p = (X-q[:3]) @ R.T
    x, y = (p[:, :2]/np.where(p[:, 2:] > 0, p[:, 2:], 1.)).T
    u, v, a, b, c = _lens(q, x, y)
    out = q[9:11]+q[6]*np.column_stack([u+q[15]*v, (1+q[14])*v])
    ok = (p[:, 2] > 0) & _monotone(q, x*x+y*y) & (a*c > b*b) & (a > 0)
    out[~ok] = np.nan
    return out


def apparent_print(camera, xyz, depth_scale):
    """Bound apparent print depth at grazing angles, in a frame with ice at z=0.

    This empirical calibration applies only to artwork. The surveyed depth is
    retained at steep angles. The scale (metres) multiplies the tangent of
    the sightline elevation to the ice directly above the print.
    """
    origin = np.asarray(camera, float)[:3]
    p = np.array(xyz, dtype=float, copy=True)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or origin[2] <= 0
            or p.ndim != 2 or p.shape[1] != 3 or np.any(p[:, 2] > 0)
            or not np.isfinite(depth_scale) or depth_scale < 0):
        raise ValueError("Expected a camera above the ice, print XYZ and nonnegative scale")
    radius = np.linalg.norm(p[:, :2] - origin[:2], axis=1)
    limit = np.divide(depth_scale * origin[2], radius, out=np.full_like(radius, np.inf),
                      where=radius > 0)
    p[:, 2] = np.maximum(p[:, 2], -limit)
    return p


def update_optical(cameras, delta):
    """Apply left rotation, log zoom, radial, centre and tangential updates.

    The ten columns are rotation (rad), log fx, k1 at a 1000-pixel radius,
    world centre (m), and p1,p2 normalized at 1000 pixels. Pure zoom holds
    distortion constant in pixel coordinates, as for exposure interpolation.
    """
    q = extended(cameras)
    d = np.asarray(delta, float)
    if (q.ndim != 2 or d.shape != (len(q), 10) or not np.isfinite(d).all()
            or not np.isfinite(q).all() or np.any(q[:, 6] <= 0)):
        raise ValueError("Expected a finite camera array and ten updates per camera")
    if not len(q):
        return q
    q[:, :3] += d[:, 5:8]
    q[:, 3:6] = (Rotation.from_rotvec(d[:, :3].copy()) *
                 Rotation.from_rotvec(q[:, 3:6])).as_rotvec()
    zoom = np.exp(d[:, 3])
    q[:, 6] *= zoom
    q[:, 7] = q[:, 7]*zoom**2 + d[:, 4]*(q[:, 6]/1000.)**2
    q[:, 8] *= zoom**4
    q[:, 11] *= zoom**6
    q[:, 12:14] = q[:, 12:14]*zoom[:, None] + d[:, 8:10]*(q[:, 6:7]/1000.)
    return q


def linearize_optical(cameras, indices, xyz):
    """Project indexed XYZ observations and differentiate update_optical at zero."""
    poses = extended(cameras)
    i = np.asarray(indices)
    X = np.asarray(xyz, float)
    if (poses.ndim != 2 or i.ndim != 1 or i.dtype.kind not in 'iu'
            or X.shape != (len(i), 3) or np.any(i < 0) or np.any(i >= len(poses))
            or np.any(poses[:, 6] <= 0)):
        raise ValueError("Expected one valid camera index per XYZ point")
    if not len(i):
        return np.empty((0, 2)), np.empty((0, 2, 10))
    rot = Rotation.from_rotvec(poses[:, 3:6]).as_matrix()[i]
    q = poses[i]
    p = np.einsum("nij,nj->ni", rot, X-q[:, :3])
    z = np.where(p[:, 2] > 0., p[:, 2], 1.)
    x, y = p[:, 0]/z, p[:, 1]/z
    u, v, a, b, c = _lens(q.T, x, y)
    f, aspect, skew = q[:, 6], 1.+q[:, 14], q[:, 15]
    uv = q[:, 9:11]+np.column_stack((f*(u+skew*v), f*aspect*v))
    # The differential of pixel-space distortion already includes zoom.
    ax, ay = f*(a+skew*b), f*(b+skew*c)
    bx, by = f*aspect*b, f*aspect*c
    J = np.empty((len(i), 2, 10))
    J[:, :, 3] = np.column_stack((ax*x+ay*y, bx*x+by*y))
    ray = np.stack((np.column_stack((ax, ay, -J[:, 0, 3])),
                    np.column_stack((bx, by, -J[:, 1, 3]))), axis=1)/z[:, None, None]
    J[:, :, :3] = np.cross(p[:, None], ray)
    J[:, :, 5:8] = -ray @ rot
    r = x*x+y*y
    for index, dx, dy, scale in ((4, x*r, y*r, (f/1000.)**2),
                                 (8, 2*x*y, r+2*y*y, f/1000.),
                                 (9, r+2*x*x, 2*x*y, f/1000.)):
        J[:, 0, index] = f*scale*(dx+skew*dy)
        J[:, 1, index] = f*scale*aspect*dy
    valid = (p[:, 2] > 0) & _monotone(q.T, r) & (a*c > b*b) & (a > 0)
    uv[~valid], J[~valid] = np.nan, np.nan
    return uv, J


def _cross(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _rot_jac(rot):
    a = np.linalg.norm(rot)
    K = _cross(rot)
    if a < 1.e-5:
        return np.eye(3)+K*.5+K@K/6
    return np.eye(3)+K*((1-np.cos(a))/a**2)+K@K*((a-np.sin(a))/a**3)


def plane_rays(camera, uv, z=0., *, derivatives=False):
    """XY, optionally dXY/dUV, dXY/dq16 and dXY/dZ by implicit differentiation."""
    q = extended(camera)
    f = q[6]
    ux, uy = ((np.asarray(uv, float)-q[9:11])/f).T
    v = uy/(1+q[14])
    u = ux-q[15]*v
    x, y = u.copy(), v.copy()
    for _ in range(10):
        px, py, a, b, c = _lens(q, x, y)
        ex, ey = px-u, py-v
        if np.max(abs(ex)+abs(ey), initial=0.) < 1.e-13:
            break
        det = np.maximum(a*c-b*b, 1.e-6)
        x -= np.clip((ex*c-ey*b)/det, -.35, .35)
        y -= np.clip((ey*a-ex*b)/det, -.35, .35)
    else:
        px, py, a, b, c = _lens(q, x, y)
    den = a*c-b*b
    r = x*x+y*y
    good = _monotone(q, r) & (den > 0) & (a > 0) & ((abs(px-u)+abs(py-v)) < 1.e-8)
    R = Rotation.from_rotvec(q[3:6]).as_matrix()
    ray = x[:, None]*R[0]+y[:, None]*R[1]+R[2]
    depth = (np.asarray(z)-q[2])/ray[:, 2]
    xy = q[:2]+depth[:, None]*ray[:, :2]
    xy[~good | (depth <= 0)] = np.nan
    if not derivatives:
        return xy
    n = len(x)
    dz = ray[:, :2]/ray[:, 2:]
    # B is dXY/d(camera ray direction), before correcting the lens.
    B = (R[:, :2].T[None]-dz[:, :, None]*R[:, 2])*depth[:, None, None]
    jx = (B[:, :, 0]*c[:, None]-B[:, :, 1]*b[:, None])/(f*den[:, None])
    jy = ((B[:, :, 1]*a[:, None]-B[:, :, 0]*b[:, None])/(f*den[:, None])-q[15]*jx)/(1+q[14])
    J = np.empty((n, 2, 16))
    J[:, :, :2] = np.eye(2)
    J[:, :, 2] = -dz
    J[:, :, 3:6] = np.cross(np.stack((x, y, np.ones(n)), axis=1)[:, None], B)*(-1.) @ _rot_jac(q[3:6])
    J[:, :, 6] = -jx*ux[:, None]-jy*uy[:, None]
    J[:, :, 9], J[:, :, 10] = -jx, -jy
    J[:, :, 14], J[:, :, 15] = -f*jy*v[:, None], -f*jx*v[:, None]
    X = -f*jx
    Y = -f*(q[15]*jx+(1+q[14])*jy)
    radial = X*x[:, None]+Y*y[:, None]
    J[:, :, 7] = radial*r[:, None]
    J[:, :, 8] = J[:, :, 7]*r[:, None]
    J[:, :, 11] = J[:, :, 8]*r[:, None]
    J[:, :, 12] = X*(2*x*y)[:, None]+Y*(r+2*y*y)[:, None]
    J[:, :, 13] = X*(r+2*x*x)[:, None]+Y*(2*x*y)[:, None]
    return xy, np.stack([jx, jy], axis=-1), J, dz

class LipProfile:
    """Clamped outward displacement on one straight long-side upper rail.

    Knots are (world X, outward offset), in native scene units. The sign
    selects the side in world Y. The ice contact contour is never moved.
    """
    def __init__(self, knots, side):
        from scipy.interpolate import CubicSpline
        self.knots = arr = np.asarray(knots, float)
        if (arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3 or side not in (-1, 1)
                or not np.isfinite(arr).all() or np.any(np.diff(arr[:, 0]) <= 0)
                or arr[0, 1] or arr[-1, 1]):
            raise ValueError("Invalid straight lip profile")
        self.side = int(side)
        self.spline = CubicSpline(*arr.T, bc_type="clamped", extrapolate=False)

    def offset(self, x, y, derivative=0):
        v = self.spline(x, derivative)
        return np.where((np.sign(y) == self.side) & np.isfinite(v), v, 0.)


def _wall(xy, state, length, kind, lip=None):
    """Optional three zero-mean radius contrasts and one arc-normal offset."""
    signed, n = boundary(xy, state[:5], length, kind)
    signs = np.sign(xy)
    modes = np.c_[signs, signs[:, 0]*signs[:, 1]]
    dr = modes @ state[5:8]
    if np.any(dr):
        q = abs(xy)-[length/2, state[0]/2]+state[1]+dr[:, None]
        ext = np.maximum(q, 0.)
        arc = (q > 0).all(axis=1)
        norm = np.linalg.norm(ext[arc], axis=1)
        # Also cover observations which move across a tangent point.
        touched = ((abs(n) > 0).all(axis=1) | arc)
        off = np.take([0., state[3], state[4]], kind)
        signed[touched] = (np.linalg.norm(ext, axis=1)+np.minimum(q.max(axis=1), 0.)
                           -state[1]-dr-off)[touched]
        n[touched & ~arc] = (np.eye(2)[np.argmax(q[touched & ~arc], axis=1)]
                              *signs[touched & ~arc])
        n[arc] = signs[arc]*ext[arc]/norm[:, None]
    rj = abs(n).sum(axis=1)-1
    wave = (2*n[:, 0]*n[:, 1])**2
    direct = np.column_stack([-abs(n[:, 1])/2, rj, np.zeros(len(kind)),
                              -(kind == 1).astype(float), -(kind == 2).astype(float),
                              rj[:, None]*modes, -wave])
    if state[8]:
        tangent = np.column_stack([-n[:, 1], n[:, 0]])
        a, b = n.T
        factor = -8*state[8]*a*b*(a*a-b*b)/(state[1]+dr+signed+np.take([0., state[3], state[4]], kind))
        shift = factor[:, None]*tangent
        direct[:, 0] -= shift[:, 1]*signs[:, 1]/2
        drs = (shift*signs).sum(axis=1)
        direct[:, 1] += drs
        direct[:, 5:8] += drs[:, None]*modes
        n = n+shift
    if lip is not None:
        if np.max(np.abs(lip.knots[:, 0])) >= length/2-state[1]-np.abs(state[5:8]).sum():
            raise ValueError("Lip profile must remain on the straight section")
        mask = kind != 0
        x, y = xy[mask].T
        signed[mask] -= lip.offset(x, y)
        n[mask, 0] -= lip.offset(x, y, 1)
    return signed-state[8]*wave, n, direct


def _edge_jac(n, direct, kind, dz, time, D):
    direct[:, 2] = (kind != 0)*np.einsum('ni,ni->n', n, dz)
    return np.column_stack([direct, np.zeros(len(n)), (time*n).sum(axis=1),
                            np.einsum('ni,nij->nj', n, D)])


def _whiten(cov):
    a = np.sqrt(cov[:, 0, 0])
    b = cov[:, 1, 0]/a
    c = np.sqrt(cov[:, 1, 1]-b*b)
    w = np.zeros_like(cov)
    w[:, 0, 0], w[:, 1, 0], w[:, 1, 1] = 1/a, -b/(a*c), 1/c
    return w


class OpticalNetwork:
    """Linearize the rim and matched ice patches in local pixel units.

    State is [width, R, height, lip, rear, dR_x, dR_y, dR_xy, arc_bias,
    ice_z, readout_s] followed by one q16 per exposure group.
    Optional field of measured native UV velocities (px/s) per observation
    is evaluated at the frame centre. Positive readout runs top to bottom.
    """
    def __init__(self, length, rims, ties, *, image_height=1080, velocity=None,
                 rim_groups=None, differentiate_metric=True, lip=None):
        self.length = float(length)
        self.lip = lip
        self.rims = rims
        self.ties = t = np.asarray(ties, float).reshape(-1, 7)
        self.n = len(rims)
        self.differentiate_metric = differentiate_metric
        self.group = [None]*self.n
        if rim_groups is not None:
            if len(rim_groups) != self.n:
                raise ValueError("Expected a grouping per view")
            for i, (labels, tau) in enumerate(rim_groups):
                sigma = rims[i][2]
                if (labels.shape != sigma.shape or tau.shape != sigma.shape
                        or not np.isfinite(tau).all() or (tau < 0).any()):
                    raise ValueError("Invalid group noise model")
                _, ids = np.unique(labels, return_inverse=True)
                v = tau/sigma
                norm = np.sqrt(1+np.bincount(ids, weights=v*v))
                self.group[i] = (ids, v, 1/(norm*(1+norm)))
        if (not np.isfinite(t).all() or (t[:, 6] <= 0).any()
                or not np.all(t[:, :2] == t[:, :2].astype(int))
                or ((t[:, :2] < 0) | (t[:, :2] >= self.n)).any()
                or (t[:, 0] == t[:, 1]).any() or image_height <= 0):
            raise ValueError("Invalid native correspondences")
        self.uv, self.slots, self.cols, self.drift = [], [], [], []
        for i, (uv, k, sigma) in enumerate(rims):
            if (uv.shape != (len(k), 2) or sigma.shape != k.shape or k.ndim != 1
                    or not (sigma > 0).all() or not np.isfinite(uv).all()
                    or not np.isfinite(sigma).all() or not np.isin(k, [0, 1, 2]).all()):
                raise ValueError("Invalid native contour data")
            ids = np.flatnonzero(t[:, :2].T.ravel() == i)
            self.slots.append(ids)
            pts = np.vstack((uv, np.vstack([t[:, 2:4], t[:, 4:6]])[ids]))
            self.uv.append(pts)
            self.cols.append(np.arange(11+16*i, 27+16*i))
            v = velocity[i] if velocity is not None else np.zeros_like(pts)
            if v.shape != pts.shape or not np.isfinite(v).all():
                raise ValueError("Velocity array must align with rim then tie UV")
            self.drift.append(v*((pts[:, 1:]+.5)/image_height-.5))
        self.pairs = []
        for i, j in np.unique(t[:, :2].astype(int), axis=0):
            ix = np.flatnonzero((t[:, 0] == i) & (t[:, 1] == j))
            self.pairs.append((np.r_[9, 10, self.cols[i], self.cols[j]], ix))

    def linearize(self, state, *, normal=True, robust=1.):
        """Accumulate by view pair. The ray metric is refreshed at each step."""
        s = state[:11]
        cams = state[11:].reshape(self.n, 16)
        m = len(self.ties)
        X = np.empty((2*m, 2))
        cov = np.empty((2*m, 2, 2))
        if normal:
            G = np.empty((2*m, 2, 18))
            if self.differentiate_metric:
                ray_jac = np.empty((2*m, 2, 2))
                mixed = np.empty((2*m, 2, 2, 18))
            H = np.zeros((len(state),)*2)
            g = np.zeros(len(state))
        cost = 0.
        edges = []

        def add(cols, jac, residual):
            nonlocal cost
            den = np.hypot(1., residual/robust)
            cost += float((residual**2/(1.+den)).sum())
            if normal:
                A = jac/np.sqrt(den[:, None])
                H[np.ix_(cols, cols)] += A.T @ A
                g[cols] += jac.T @ (residual/den)

        for i, (c, (_, kind, sigma)) in enumerate(zip(cams, self.rims, strict=True)):
            k = len(kind)
            z = np.full(len(self.uv[i]), s[9])
            z[:k] = (kind != 0)*s[2]
            uv = self.uv[i]-s[10]*self.drift[i]
            xy, J, D, dz = plane_rays(c, uv, z, derivatives=True)
            if not np.isfinite(xy).all():
                raise ValueError("Ray outside the invertible visible field")
            dist, n, shape_jac = _wall(xy[:k], s, self.length, kind, self.lip)
            image_grad = np.einsum('ni,nij->nj', n, J[:k])
            px = np.linalg.norm(image_grad, axis=1)
            edges.append(dist/px)
            slots = self.slots[i]
            X[slots] = xy[k:]
            cov[slots] = J[k:] @ J[k:].transpose(0, 2, 1)
            jac = None
            if normal:
                time = -np.einsum('nij,nj->ni', J, self.drift[i])
                raw = _edge_jac(n, shape_jac, kind, dz[:k], time[:k], D[:k])
                jac = raw/(px*sigma)[:, None]
                G[slots, :, 0] = dz[k:]
                G[slots, :, 1] = time[k:]
                G[slots, :, 2:] = D[k:]
                if self.differentiate_metric:
                    # Mixed derivatives via two pixel perturbations, independent
                    # of the number of active optical parameters.
                    ray_jac[slots] = J[k:]
                    eps = .0005
                    for axis in (0, 1):
                        shifted = uv.copy()
                        shifted[:, axis] += eps
                        Y, V, L, Z = plane_rays(c, shifted, z, derivatives=True)
                        _, M, S = _wall(Y[:k], s, self.length, kind, self.lip)
                        T = -np.einsum('nij,nj->ni', V, self.drift[i])
                        dv = (_edge_jac(M, S, kind, Z[:k], T[:k], L[:k])-raw)/eps
                        jac -= dv*(dist*image_grad[:, axis]/(sigma*px**3))[:, None]
                        mixed[slots, :, axis, 0] = (Z[k:]-dz[k:])/eps
                        mixed[slots, :, axis, 1] = (T[k:]-time[k:])/eps
                        mixed[slots, :, axis, 2:] = (L[k:]-D[k:])/eps
            err = edges[-1]/sigma
            if self.group[i] is not None:
                # The inverse square root of I + v v' per group. The common
                # displacement is oriented towards increasing projected height.
                ids, base, factor = self.group[i]
                v = base*np.sign((dz[:k]*n).sum(axis=1))
                err = err-v*(np.bincount(ids, weights=v*err)*factor)[ids]
                if normal:
                    sums = np.zeros((len(factor), jac.shape[1]))
                    np.add.at(sums, ids, jac*v[:, None])
                    jac -= (v*factor[ids])[:, None]*sums[ids]
            add(np.r_[0:11, self.cols[i]], jac, err)
        W = _whiten(cov[:m]+cov[m:])
        delta = np.einsum('nij,nj->ni', W, X[:m]-X[m:])
        std = self.ties[:, 6, None]
        if normal:
            G[:m, :, :2] -= G[m:, :, :2]
            F = np.concatenate((G[:m], -G[m:, :, 2:]), axis=2)
            A = W @ F
            if self.differentiate_metric:
                # For C=LL', d(L^-1 delta) includes the lower triangle of
                # L^-1 dC L^-T with half the diagonal. Both rays enter C.
                for ix, col in [(slice(0, m), 2), (slice(m, None), 18)]:
                    B = W @ ray_jac[ix]
                    L = (W @ mixed[ix].reshape(m, 2, 36)).reshape(m, 2, 2, 18)
                    h = np.einsum('nij,nkjl->nikl', B, L)
                    h[:, 1, 0] += h[:, 0, 1]
                    h[:, 0, 1] = 0.
                    corr = np.einsum('nijl,nj->nil', h, delta)
                    A[:, :, :2] -= corr[:, :, :2]
                    A[:, :, col:col+16] -= corr[:, :, 2:]
            A /= std[:, :, None]
        for cols, ix in self.pairs:
            jac = A[ix].reshape(-1, len(cols)) if normal else None
            add(cols, jac, (delta[ix]/std[ix]).ravel())
        if normal:
            return cost, H, g
        return cost, edges, delta, X.reshape(2, m, 2)


def adjust_optics(net, initial, scale, prior, *, extra=None, robust=1.,
                  iterations=35, tolerance=1.e-7):
    """Damped block normal steps. Zero scale fixes a value at its initial state.

    prior = (centre, sigma). A sigma of infinity removes that prior.
    extra(state) returns additional standardized residuals and their Jacobian.
    """
    state = np.asarray(initial, float).copy()
    scale = np.asarray(scale, float)
    centre, sigma = (np.asarray(a, float) for a in prior)
    if (not all(x.shape == (11+16*net.n,) for x in (state, scale, centre, sigma))
            or not np.isfinite(np.r_[state, scale, centre]).all() or not (sigma > 0).all()
            or (scale < 0).any() or not (scale > 0).any()
            or iterations < 1 or robust <= 0):
        raise ValueError("Invalid calibration parameters")
    active = np.flatnonzero(scale)
    units = scale[active]
    damping = .001
    history = []

    def objective(x, normal=False):
        result = net.linearize(x, normal=normal, robust=robust)
        u = (x-centre)/sigma
        value = result[0]+.5*(u@u)
        if extra is not None:
            r, B = extra(x)
            value += .5*(r@r)
        if not normal:
            return value
        H, g = result[1:]
        H.flat[::len(x)+1] += 1/sigma**2
        g += u/sigma
        if extra is not None:
            H += B.T@B
            g += B.T@r
        return value, H[np.ix_(active, active)]*np.outer(units, units), g[active]*units

    for _ in range(iterations):
        value, H, g = objective(state, True)
        history.append(value)
        if not np.isfinite(value):
            raise ValueError("Nonfinite cost")
        diag = np.maximum(H.diagonal(), 1.)
        for _ in range(16):
            step = np.linalg.solve(H+np.diag(damping*diag), -g)
            trial = state.copy()
            trial[active] += units*step
            try:
                new = objective(trial)
            except ValueError:
                new = np.inf
            if new < value:
                state = trial
                damping = max(damping*.25, 1.e-10)
                break
            damping *= 8.
        if value-new <= tolerance*max(value, 1.):
            break
    if not (net.length > state[0] > 2*state[1] > 0 and state[2] > 0
            and np.all(state[13::16] > state[2]) and np.all(state[17::16] > 0)):
        raise ValueError("Unphysical calibration")
    return state, np.array([*history, objective(state)])

def lens_samples(cameras, radii):
    """Image-space radial displacement at ideal radii, principal point and decentring.

    Last two columns are p1,p2 in pixels for a squared radius of max(radii)^2.
    Derivative shape is (n, number of channels, 16).
    """
    cams = extended(cameras)
    r = np.asarray(radii, float)
    f = cams[:, 6:7]
    nr = len(r)
    vals = np.zeros((len(f), nr+4))
    J = np.zeros((*vals.shape, 16))
    for k, power in ((7, 2), (8, 4), (11, 6)):
        scale = r*(r/f)**power
        term = cams[:, k:k+1]*scale
        vals[:, :nr] += term
        J[:, :nr, k] = scale
        J[:, :nr, 6] -= power*term/f
    vals[:, nr:nr+2] = cams[:, 9:11]
    vals[:, nr+2:] = cams[:, 12:14]*max(r)**2/f
    J[:, nr, 9] = J[:, nr+1, 10] = 1.
    J[:, nr+2, 12] = J[:, nr+3, 13] = max(r)**2/f[:, 0]
    J[:, nr+2:, 6] = -vals[:, nr+2:]/f
    return vals, J


class ZoomProfile:
    """Shared, regularized optical trends in reciprocal focal length.

    Linear coefficients of each trend are eliminated exactly at every
    iteration. Channel-specific dispersion retains image-space uncertainty
    and accounts for unmodelled crop changes. Never pool unrelated lenses.
    """
    def __init__(self, indices, radii, scatter, *, order=(4, 1, 1), curvature=(20., 7., 1.)):
        self.ids = np.asarray(indices, int)
        self.radii = np.asarray(radii, float)
        self.scatter = np.asarray(scatter, float)
        nr = len(radii)
        self.order = [order[0]]*nr+[order[1]]*2+[order[2]]*2
        self.curvature = [curvature[0]]*nr+[curvature[1]]*2+[curvature[2]]*2
        if (nr < 1 or min(radii) <= 0 or len(self.ids) < 2 or min(self.ids) < 0
                or len(set(self.ids)) != len(self.ids) or len(scatter) != nr+4
                or not np.all(self.scatter > 0) or min(self.order) < 0 or min(self.curvature) <= 0):
            raise ValueError("Invalid zoom group")

    @staticmethod
    def basis(u, order):
        # Chebyshev basis on the measured reciprocal focal interval.
        return np.polynomial.chebyshev.chebvander(u, order)

    def fit(self, state, *, derivative=True):
        c = state[11:].reshape(-1, 16)[self.ids]
        f = c[:, 6]
        if (not np.isfinite(f).all() or min(f) <= 0 or
                (max(self.order) > 0 and np.ptp(f) <= 1.e-8*max(f))):
            raise ValueError("Need positive focal lengths spanning the zoom range")
        y, J = lens_samples(c, self.radii)
        n = len(c)
        u = (1000/f-.7)/.4
        rows = []
        params = []
        jac = []
        ids = 11+16*self.ids
        for k, (degree, sd, curv) in enumerate(zip(self.order, self.scatter, self.curvature, strict=True)):
            m = degree+1
            A = self.basis(u, degree)/sd
            penalties = np.arange(m, dtype=float)**2/curv
            penalties[:2] = 0.
            A = np.vstack([A, np.diag(penalties)])
            b = np.r_[y[:, k]/sd, np.zeros(m)]
            G = np.linalg.inv(A.T@A)
            h = G@(A.T@b)
            err = b-A@h
            params.append(h)
            rows.append(err)
            if not derivative:
                continue
            D = np.zeros((n+m, len(state)))
            D[np.arange(n)[:, None], ids[:, None]+np.arange(16)] = J[:, k, :]/sd
            # Differentiate both the observations and the moving focal basis.
            if degree:
                dA = np.column_stack([np.polynomial.chebyshev.chebval(
                    u, np.polynomial.chebyshev.chebder(a)) for a in np.eye(m)])
                dA *= (-2500/f**2/sd)[:, None]
                D[np.arange(n), ids+6] -= dA@h
            rhs = A.T@D
            if degree:
                rhs[:, ids+6] += dA.T*err[:n]
            jac.append(D-A@(G@rhs))
        return params, np.concatenate(rows), np.vstack(jac) if derivative else None

    def __call__(self, state):
        _, r, B = self.fit(state)
        return r, B

    def predict(self, state, focal):
        """Predict within the sampled focal range. Unsupported zoom returns NaN."""
        f = np.atleast_1d(np.asarray(focal, float))
        seen = state[11:].reshape(-1, 16)[self.ids, 6]
        coeff, _, _ = self.fit(state, derivative=False)
        valid = (f >= seen.min()) & (f <= seen.max())
        u = (1000/np.where(valid, f, seen.min())-.7)/.4
        y = np.column_stack([self.basis(u, len(a)-1)@a for a in coeff])
        y[~valid] = np.nan
        return y

    def camera_at(self, state, pose_f):
        """Initialize q16 from (centre XYZ, Rodrigues, fx) in the sampled range.

        Reconstruct the three radial terms from three displacement channels.
        Gaps between focal clusters still require native-image verification.
        """
        v = np.asarray(pose_f, float)
        if (v.shape != (7,) or not np.isfinite(v).all() or v[6] <= 0 or
                self.radii.shape != (3,) or len(set(self.radii)) != 3):
            raise ValueError("Expected a finite pose and three distinct radii")
        f = v[6]
        pred = self.predict(state, f)[0]
        if not np.isfinite(pred).all():
            raise ValueError("Cannot extrapolate beyond measured focal lengths")
        r = self.radii[:, None]
        k1, k2, k3 = np.linalg.solve(r*(r/f)**np.array([2, 4, 6]), pred[:3])
        return np.r_[v, k1, k2, pred[3:5], k3, pred[5:]*f/max(self.radii)**2, 0., 0.]


def refit_optical_archive(data, out):
    """Replay a v2 optical calibration from native measurements on the data drive."""
    views = data["views"]
    n = len(views)
    if views.dtype.kind not in "iu" or views.ndim != 1 or n < 2 or len(set(views)) != n:
        raise ValueError("Expected unique integer reference PTS")
    rims, groups = [], []
    for i in range(n):
        rims.append(tuple(data[f"{k}_{i}"] for k in ("uv", "kind", "sigma")))
        groups.append((data[f"group_{i}"], data[f"tau_{i}"]))
        pts = data[f"pts_{i}"]
        if pts.dtype.kind not in "iu" or pts.shape != rims[-1][1].shape:
            raise ValueError("Expected integer PTS for every contour observation")
    ties = data["ties"]
    stamps = data["tie_pts"]
    if stamps.dtype.kind not in "iu" or stamps.shape != (len(ties), 2):
        raise ValueError("Expected two integer PTS per correspondence")
    lip = LipProfile(data["lip_knots"], int(data["lip_side"])) if "lip_knots" in data else None
    net = OpticalNetwork(float(data["length"]), rims, ties, rim_groups=groups, lip=lip,
                         differentiate_metric=bool(data.get("differentiate_metric", True)))
    zoom = None
    if len(data["zoom_ids"]):
        zoom = ZoomProfile(data["zoom_ids"], data["radii"], data["scatter"],
                           order=data["order"], curvature=data["curvature"])
    initial, scale, centre, sigma = (data[k] for k in ("initial", "scale", "centre", "sigma"))
    if (any(v.shape != (11+16*n,) or not np.isfinite(v).all()
            for v in (initial, scale, centre, sigma)) or (zoom is not None and max(zoom.ids) >= n)
            or initial[10] != 0 or scale[10] != 0 or np.any(scale < 0) or np.any(sigma <= 0)):
        raise ValueError("Invalid v2 calibration configuration")
    s, h = adjust_optics(net, initial, scale, (centre, sigma), extra=zoom,
                         iterations=int(data["iterations"]), tolerance=float(data["tolerance"]))
    loss, edges, symmetric, xy = net.linearize(s, normal=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez(stream, views=views, c=s[11:].reshape(n, 16), shape=s[:11], length=net.length,
                 time_base=data["time_base"], source_sha256=data["source_sha256"], s=s, h=h,
                 cost=h[-1], data_loss=loss, rim_px=np.concatenate(edges),
                 symmetric_px=symmetric, xy=xy)
    return {"out": str(out), "poses": n, "rims": sum(map(len, edges)),
            "ties": len(ties), "shape": s[:11].tolist(), "cost": float(h[-1])}
