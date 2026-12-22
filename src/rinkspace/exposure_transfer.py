"""Tie new broadcast exposures to measured 3D rink features and neighbouring frames."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .rink_optics import LipProfile, plane_rays, project_optical, linearize_optical, update_optical


def static_mask(shape, box, overlays, padding=14):
    mask = np.full(shape[:2], 255, np.uint8)
    for x0, y0, x1, y1 in overlays:
        mask[y0:y1, x0:x1] = 0
    if box is not None and np.isfinite(box).all():
        x0, y0, x1, y1 = np.rint(box).astype(int)
        mask[max(0, y0-padding):y1+padding, max(0, x0-padding):x1+padding] = 0
    return mask


def static_flow(prev, nxt, mask, next_mask, count=400):
    """Return full-resolution u,v pairs, patch residual and round trip on a half-scale pyramid."""
    import cv2
    u = cv2.goodFeaturesToTrack(prev, count, .00032, 10, mask=mask, blockSize=5)
    if u is None:
        return np.empty((0, 6), np.float32)
    u = u[:, 0]
    kw = dict(winSize=(23, 23), maxLevel=3, criteria=(3, 20, .02),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    v, ok, err = cv2.calcOpticalFlowPyrLK(prev, nxt, u, u.copy(), **kw)
    w, rev, _ = cv2.calcOpticalFlowPyrLK(nxt, prev, v, u.copy(), **kw)
    fb = np.linalg.norm(w-u, axis=1)
    good = (ok[:, 0] > 0) & (rev[:, 0] > 0) & (fb < 1.2) & (err[:, 0] < 30)
    h, width = prev.shape
    good &= ((v > 2) & (v < [width-3, h-3])).all(axis=1)
    jj = np.flatnonzero(good)
    x, y = np.rint(v[jj]).astype(int).T
    jj = jj[next_mask[y, x] > 0]
    return np.column_stack((2*u+.5, 2*v+.5, err[:, 0], fb))[jj]


def static_features(bgr, mask, limit=1700):
    import cv2
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=.012, edgeThreshold=14)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    key, desc = sift.detectAndCompute(gray, mask)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    return np.array([k.pt for k in key], np.float32), desc.astype(np.uint8)


def root(desc):
    d = np.asarray(desc, np.float32)
    return np.sqrt(d/np.maximum(d.sum(1, keepdims=True), .001))


def rays(q, uv):
    local = np.array(q, dtype=float)
    local[:6] = [0, 0, -1, 0, 0, 0]
    ray = np.c_[plane_rays(local, uv), np.ones(len(uv))]
    return ray @ Rotation.from_rotvec(q[3:6]).as_matrix()


def board_intersection(q, directions, scene, surface='screen'):
    """Far intersection with the straight and circular faces of the boards."""
    ice, board = scene['ice'], scene['boards']
    L, W = ice['length_m']/2, ice['width_m']/2
    rad = ice['radius_m']
    x, y, z = q[:3]
    u, v, w = directions.T
    h = board['height_m']
    tex = board['texture_support']
    lip = LipProfile(board['upper_profile']['knots_x_outward_m'], -1)
    r = rad
    for _ in range(3 if surface == 'screen' else 1):
        t = np.full(len(u), -np.inf)
        for a, b, dx, dy, A, B in [(x, y, u, v, L-rad, W-rad),
                                    (y, x, v, u, W-rad, L-rad)]:
            t1 = (np.copysign(A+r, dx)-a)/np.where(abs(dx) > 1.e-10, dx, 1.e-10)
            t = np.where((abs(b+t1*dy) <= B) & (t1 > t), t1, t)
        norm2 = np.maximum(u*u+v*v, 1.e-16)
        for sx in (-1, 1):
            for sy in (-1, 1):
                a, b = x-sx*(L-rad), y-sy*(W-rad)
                dot = a*u+b*v
                disc = dot*dot-norm2*(a*a+b*b-r*r)
                t1 = (-dot+np.sqrt(np.maximum(0, disc)))/norm2
                keep = (disc >= 0) & (sx*(a+t1*u) >= 0) & (sy*(b+t1*v) >= 0)
                t = np.where(keep & (t1 > t), t1, t)
        t[t <= 0] = np.nan
        xyz = np.asarray(q[:3]) + t[:, None]*directions
        if surface == 'screen':
            dz = xyz[:, 2]
            offset = -tex['a_m']-tex['b']*(dz-tex['ref_z_m'])+tex['c']*lip.offset(
                xyz[:, 0], xyz[:, 1])*dz/h
            r = rad+np.where(abs(xyz[:, 1]+W) < .12, np.clip(offset, -.08, .03), -.032)
    return xyz


def rink_features(q, uv, scene, rings):
    """Keep frame-supported LED features and printed ice only, omitting reflections."""
    import cv2
    direct = rays(q, uv)
    ice = scene['ice']
    z = ice['print_z_m']
    xyz = board_intersection(q, direct, scene)
    active = (xyz[:, 2] > .22) & (xyz[:, 2] < scene['boards']['height_m']-.015)
    mask = np.zeros((1080, 1920), np.uint8)
    for paths in rings.values():
        rr = []
        for poly in paths:
            v = project_optical(q, np.asarray(poly), z)
            if np.isfinite(v).all() and abs(v).max() < 30000:
                rr.append(np.rint(v).astype(np.int32))
        if rr:
            cv2.fillPoly(mask, rr, 255)
    mask = cv2.dilate(mask, np.ones((19, 19), np.uint8))
    x, y = uv.astype(int).T
    on_ice = (mask[y, x] > 0) & (direct[:, 2] < -.01) & ~active
    xyz[on_ice] = q[:3] + direct[on_ice]*((z-q[2])/direct[on_ice, 2:3])
    return xyz, (on_ice | active) & np.isfinite(xyz).all(1)



def angles(q):
    """World yaw toward +X from -Y, downward pitch, optical roll."""
    r = Rotation.from_rotvec(q[..., 3:6].reshape(-1, 3)).as_matrix()
    return np.column_stack([np.arctan2(r[:, 2, 0], -r[:, 2, 1]),
                            np.arcsin(-r[:, 2, 2]),
                            np.arctan2(-r[:, 0, 2], -r[:, 1, 2])]).reshape(*q.shape[:-1], 3)


def look(ang):
    yaw, tilt, roll = np.asarray(ang).reshape(-1, 3).T
    c, s = np.cos(yaw), np.sin(yaw)
    d, h = np.cos(tilt), np.sin(tilt)
    r = np.stack([np.c_[-c, -s, 0*s], np.c_[-h*s, h*c, -d], np.c_[d*s, -d*c, -h]], 1)
    rot = Rotation.from_rotvec(np.c_[0*s, 0*s, -roll])*Rotation.from_matrix(r)
    return rot.as_rotvec().reshape(np.shape(ang))


def vote(q, uv, xyz, strength, focal_grid, tol=20., candidates=3):
    """Cluster possible (pan, tilt, focal) from single calibrated scene point bearings."""
    if len(uv) < 4:
        return []
    base = q.copy()
    base[3:6] = look(np.array([0., 0., angles(base)[2]]))
    ray = rays(base, uv)
    ux, uy = (-ray[:, [0, 2]] * q[6]).T
    f = np.asarray(focal_grid)[:, None]
    u, v = ux/f, uy/f
    diff = xyz-q[:3]
    az = np.arctan2(diff[:, 0], -diff[:, 1])
    sinb = -diff[:, 2]/np.linalg.norm(diff, axis=1)
    pitch = np.arcsin(np.clip(sinb*np.sqrt(1+u*u/(1+v*v)), -1., 1.))-np.arctan(v)
    yaw = az+np.arctan2(u, np.cos(pitch)-v*np.sin(pitch))
    weights = np.broadcast_to(strength, yaw.shape).ravel()
    score = np.zeros_like(yaw)
    for off in [0., .5]:
        x = np.floor(yaw*f/tol+off).astype(np.int64)
        y = np.floor(pitch*f/tol+off).astype(np.int64)
        code = ((np.arange(len(f))[:, None]*32768 + x)*32768+y).ravel()
        _, ix = np.unique(code, return_inverse=True)
        score += np.bincount(ix.ravel(), weights)[ix].reshape(score.shape)
    results = []
    for _ in range(candidates):
        i, k = np.unravel_index(score.argmax(), score.shape)
        l = f[i, 0]
        a = np.array([yaw[i, k], pitch[i, k], angles(q)[2]])
        trial = update_optical(q[None], np.array([[0, 0, 0, np.log(l/q[6]), 0, 0, 0, 0, 0, 0]]))[0]
        trial[3:6] = look(a)
        results.append(trial)
        score[(abs(yaw-a[0])*l < 45) & (abs(pitch-a[1])*l < 45) & (abs(np.log(f/l)) < .08)] = 0
    return results


def refine_static(q, uv, xyz, scales=(40, 20, 10, 6, 4), free_roll=True):
    """Robust 3D to pixel refinement with bounded angular and focal updates."""
    for scale in scales:
        pred, J = linearize_optical(q[None], np.zeros(len(xyz), int), xyz)
        err = uv-pred
        weight = (1+np.sum((err/scale)**2, axis=1))**-1
        keep = weight > .05
        if keep.sum() < 4:
            break
        A = J[keep, :, :4].reshape(-1, 4)
        left = A.T*np.repeat(weight[keep], 2)
        ridge = np.array([1., 1., (scale/.012 if free_roll else 1.e8), scale/.12])
        step = np.linalg.solve(left@A+np.diag(ridge**2), left@err[keep].ravel())
        q = update_optical(q[None], np.r_[step, np.zeros(6)][None])[0]
    return q, np.linalg.norm(uv-project_optical(q, xyz), axis=1)



def motion_step(q, flow, init=None, roll_sigma=.00055):
    """Local rotation / log zoom from bidirectionally checked image ties."""
    if len(flow) < 6:
        return np.zeros(4) if init is None else init.copy(), 0, np.nan
    f = q[6]
    world = rays(q, flow[:, :2]) + q[:3]
    uv, J = linearize_optical(q[None], np.zeros(len(flow), int), world)
    disp = flow[:, 2:4]-uv
    J = J[:, :, :4]
    J[:, :, :2] /= f
    J[:, :, 2:] /= 1000.
    A = J.reshape(-1, 4)
    weights = 1./(1+(flow[:, 4]/15)**2+(flow[:, 5]/.75)**2)
    t = np.zeros(4)
    t[:2] = np.median(disp, axis=0)[::-1]*[-1, 1]
    good = np.isfinite(disp).all(1)
    if not good.all():
        return motion_step(q, flow[good], init, roll_sigma)
    for scale in (12., 4., 1.8, 1.0, .65):
        v = (A@t).reshape(-1, 2)-disp
        w = weights/(1+np.sum(v*v, 1)/scale**2)
        h = A.T*np.repeat(w, 2)
        t = np.linalg.solve(h@A+np.diag([.0001, .0001, (.9/1000/roll_sigma)**2, .015]), h@disp.ravel())
    prediction = q.copy()
    change = t/[f, f, 1000., 1000.]
    prediction = update_optical(q[None], np.r_[change, np.zeros(6)][None])[0]
    res = project_optical(prediction, world)-flow[:, 2:4]
    keep = np.linalg.norm(res, axis=1) < 2.6
    if keep.sum() >= 7:
        dw = np.linalg.solve(h@A+np.diag([.0001,.0001, (.9/1000/roll_sigma)**2,.015]), h@res.ravel())
        change -= dw/[f, f, 1000., 1000.]
    return change, int(keep.sum()), np.median(np.linalg.norm(res[keep], axis=1)) if keep.any() else np.nan


def integrate_motion(flow, index, seed, anchor, camera_model):
    """Estimate motion on each side of a seed without advancing over duplicate presentations."""
    count = len(index)
    edges = np.searchsorted(flow[:, 0], np.arange(count))
    p = np.empty((count, 3))
    p[anchor] = seed
    support = np.zeros((count-1, 2))
    for di, stop in ((1, count-1), (-1, 0)):
        prev = np.zeros(4)
        for i in range(anchor, stop, di):
            j = min(i, i+di)
            row = flow[edges[j]:edges[j+1], 1:]
            if di < 0:
                row = row[:, [2, 3, 0, 1, 4, 5]]
            q = camera_model(p[i])
            step, n, err = motion_step(q, row, prev)
            support[j] = n, err
            if n < 7 or not np.isfinite(step).all():
                step = prev
            prev = step
            q = update_optical(q[None], np.r_[step, np.zeros(6)][None])[0]
            p[i+di] = np.r_[angles(q)[:2], np.log(q[6])]
    return p, support



def profile_points(scene):
    """Sample both material rails in order along the ice perimeter."""
    from .rink_bundle import board_surface
    ice, board = scene['ice'], scene['boards']
    shape = [ice['width_m'], ice['radius_m']]
    station = np.linspace(0., ice['perimeter_m'], 2700, endpoint=False)
    foot = board_surface(station, 0., shape, ice['length_m'])
    lip = LipProfile(board['upper_profile']['knots_x_outward_m'], -1)
    offsets = lip.offset(foot[:, 0], foot[:, 1])+board['top_outward_m']
    top = board_surface(station, board['height_m'], shape, ice['length_m'], offset=offsets)
    ext = np.array([ice['length_m'], ice['width_m']])/2-ice['radius_m']
    normal = foot[:, :2]-np.clip(foot[:, :2], -ext, ext)
    return foot, top, normal


def read_rails(frame, q, curves, mask, radius=34, step=26):
    """Read the skirt/ice and screen/header boundaries along their image normals."""
    import cv2
    foot, top, normal = curves
    visible = np.einsum('ij,ij->i', foot[:, :2]-q[:2], normal) > 0.
    output = []
    for kind, path in enumerate((foot, top)):
        X = path[visible]
        projected = project_optical(q, X)
        valid = ((projected > [-160, -200]) & (projected < [2080, 1280])).all(1)
        if valid.sum() < 3:
            continue
        ind = np.flatnonzero(valid)
        idx = ind[np.argsort(projected[ind, 0])]
        x, y = projected[idx].T
        u = np.arange(20, 1906, step)
        u = u[(u > x[0]) & (u < x[-1])]
        if len(u) < 3:
            continue
        line = np.interp(u, x, y)
        slope = (np.interp(u+7, x, y)-np.interp(u-7, x, y))/14.
        base = np.rint(line).astype(int)
        offsets = np.arange(-radius-6, radius+7)
        r = base[:, None]+offsets
        a = np.clip(r, 0, 1079)
        rgb = frame[a, u[:, None]].astype(np.float32)
        rgb = cv2.GaussianBlur(rgb, (7, 1), 1.2)
        light = rgb @ np.array([.10,.63,.27], np.float32)
        blue = rgb[:, :, 0]-rgb[:, :, 2]
        if kind == 0:
            field = light-.28*blue
            admit = (blue[:, :-8] > 23) & (light[:, 8:] > 100)
            threshold = 37
        else:
            field = light
            admit = (light[:, :-8] < 124) & (light[:, 8:] > 40)
            threshold = 20
        score = field[:, 8:]-field[:, :-8]
        score *= np.exp(-.5*(offsets[None, 4:-4]/(.72*radius))**2)
        score = np.where(admit & (r[:, 4:-4] > 5) & (r[:, 4:-4] < 1075), score, -1.)
        j = score.argmax(1)+4
        rows = np.arange(len(j))
        strength = score[rows, j-4]
        grad = np.gradient(field, axis=1)
        j += grad[rows[:, None], j[:, None]+np.arange(-3,4)].argmax(1)-3
        g, l, b = grad[rows, j], grad[rows, j-1], grad[rows, j+1]
        v = r[rows, j]+np.clip(.5*(b-l)/np.maximum(2*g-l-b, .001), -.65,.65)
        gap = v-line
        good = (strength > threshold) & (g > 2.8) & (abs(gap) < radius)
        # A reflection just inside a cropped frame is not the skirt of a
        # board whose projected edge is above it.
        good &= (line > 5) & (line < 1075)
        good &= mask[np.clip(v.astype(int), 0, 1079), u] > 0
        if good.sum() < 4:
            continue
        mid = np.median(gap[good])
        good &= abs(gap-mid) < max(3.8, np.median(abs(gap[good]-mid))*3.8)
        xyz = np.stack([np.interp(u, x, col) for col in X[idx].T], axis=1)
        output.append(np.column_stack([u, v, xyz, -slope, np.ones(len(v)),
                                       np.full(len(v), kind+1), strength, gap])[good])
    return np.vstack(output) if output else np.empty((0, 10))


def print_profile(rings, spacing=.058):
    samples = []
    for paths in rings.values():
        for loop in paths:
            poly = np.vstack([loop, loop[0]])
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
            if s[-1] < .26:
                continue
            ticks = np.arange(.013, s[-1], spacing)

            def at(dx):
                return np.column_stack([np.interp((ticks+dx) % s[-1], s, col)
                                        for col in poly.T])
            samples.append(np.c_[at(0), at(.035)-at(-.035)])
    return np.vstack(samples)


def read_print(frame, q, samples, z, mask, radius=14, *, bright_outside=False):
    """Find ink-to-ice contrast peaks without constraining the tangential position."""
    import cv2
    uv = project_optical(q, samples[:, :2], z)
    ok = ((uv > [8, 8]) & (uv < [1912, 1072])).all(1)
    if not ok.any():
        return np.empty((0, 10))
    uv = uv[ok]
    xy = samples[ok, :2]
    z = np.broadcast_to(z, len(samples))[ok]
    tangent = project_optical(q, xy+samples[ok, 2:], z)-uv
    length = np.linalg.norm(tangent, axis=1)
    n = np.column_stack([-tangent[:, 1], tangent[:, 0]])/np.maximum(length[:, None], .01)
    bins = np.arange(-radius-6, radius+7)
    grid = (uv[:, None]+n[:, None]*bins[None, :, None]).astype(np.float32)
    rgb = cv2.remap(frame, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = rgb @ np.array([0., .38, .62], np.float32)
    light = cv2.GaussianBlur(light, (13, 1), 1.95)
    grad = np.gradient(light, axis=1)
    # Work with either winding (letter counters and outside edges).
    i = np.arange(len(uv))
    slope = grad[:, 6:-6] if bright_outside else np.abs(grad[:, 6:-6])
    score = slope*np.exp(-.5*(bins[6:-6]/(.73*radius))**2)
    j = score.argmax(1)+6
    l, k, b = grad[i, j-1], grad[i, j], grad[i, j+1]
    extra = .5*(b-l)*np.sign(k)/np.maximum((2*k-l-b)*np.sign(k), .001)
    offset = bins[j]+np.clip(extra, -.7, .7)
    strength = np.abs(light[i, j+5]-light[i, j-5])
    valid = (strength > 21) & (abs(k) > 2.6) & (length > 1.55)
    if bright_outside:
        valid &= (k > 0) & (light[i, j+5] > light[i, j-5])
    valid &= np.maximum(light[i, j+5], light[i, j-5]) > 154
    measured = uv + n*offset[:, None]
    u, v = measured.astype(int).T
    valid &= mask[v.clip(0, 1079), u.clip(0, 1919)] > 0
    return np.column_stack([measured, xy, z, n,
                            np.full(len(uv), 3), strength, offset])[valid]



def _accumulate(n, index, J, residual, w):
    """Accumulate sparse normal blocks without constructing a full pixel Jacobian."""
    width = J.shape[2]
    diag = np.zeros((n, width, width))
    grad = np.zeros((n, width))
    if len(index):
        order = np.argsort(index, kind='stable')
        ii = index[order]
        offsets = np.r_[0, np.flatnonzero(ii[1:] != ii[:-1])+1]
        ids = ii[offsets]
        E = np.einsum('nij,ni,n->nj', J, residual, w)
        grad[ids] = np.add.reduceat(E[order], offsets, axis=0)
        for j in range(width):
            G = np.einsum('nij,ni,n->nj', J[:, :, :j+1], J[:, :, j], w)
            diag[ids, j, :j+1] = np.add.reduceat(G[order], offsets, axis=0)
            diag[ids, :j, j] = diag[ids, j, :j]
    return diag, grad


def reprojection_blocks(q, tie, edges, scales, radius, max_error=200.):
    """Point and edge-normal terms. Edges constrain only a single direction."""
    n = len(q)
    h = np.zeros((n, scales.shape[1], scales.shape[1]))
    g = np.zeros((n, scales.shape[1]))
    for group, rows in enumerate((tie, edges)):
        for start in range(0, len(rows), 50000):
            tr = rows[start:start+50000]
            i = tr[:, 0].astype(int)
            uv, J = linearize_optical(q, i, tr[:, 3:6])
            J = J[:, :, :scales.shape[1]]*scales[i, None]
            diff = uv-tr[:, 1:3]
            if group == 0:
                weight = 1./(1.+(tr[:, 6]/.48)**4)
                weight *= np.where(tr[:, 0] == tr[:, -1], 1., .46)
                weight *= np.where(tr[:, 5] < -.001, .7, 1.)
            else:
                J = np.einsum('ni,nij->nj', tr[:, 6:8], J)[:, None]
                diff = np.sum(tr[:, 6:8]*diff, axis=1, keepdims=True)
                kind = tr[:, 8].astype(int)
                weight = np.choose(kind, [0., .66, .18, .16])
                if radius > 9:
                    weight *= np.where(kind == 3, .06, .38)
            squared = np.sum(diff*diff, axis=1)
            valid = (squared < max_error**2) & np.isfinite(squared)
            weight *= 1/(1+squared/(radius*radius))
            ht, gt = _accumulate(n, i[valid], J[valid], diff[valid], weight[valid])
            h += ht
            g += gt
    return h, g


def camera_series(seed, tie, edges, support, *, mobile=False, stages=(38, 20, 12, 7, 5, 3, 2.5)):
    """Robust adjustment around a measured optical walk in one shot.

    Parameterize rotation and zoom near the central ray in pixel units. Use
    per-interval support to reduce coupling when a flow step is unobservable.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    n, width = len(seed), 5
    z = np.zeros((n, width))
    I = sparse.eye(n, format='csr')
    D = I[1:]-I[:-1]
    D2 = D[1:]-D[:-1]
    scales = np.tile([1., 1., .001, .001, .001], (n, 1))
    scales[:, :2] /= seed[:, 6:7]
    sigma = [.36, .38, .15, .4, .127] if not mobile else [4.8, 4.8, .9, 1.1, .22]
    scale = np.maximum(1., np.sqrt(60./np.maximum(1., support)))
    scale = np.minimum(scale, 6.)
    # A fixed accumulated angular error grows with focal length during zoom.
    fac = np.ones_like(z)
    fac[:, :2] *= 6000./seed[:, 6:7]
    V = sparse.diags(fac.ravel())
    first = sparse.diags(1./(scale[:, None]*sigma).ravel()) @ sparse.kron(D, sparse.eye(width)) @ V
    second = sparse.kron(D2, sparse.diags(1./np.array([.64,.64,.22,.56,.19]))) @ V
    base = first.T@first+second.T@second
    center = (60., 50., 1.6, 50., 2.8) if not mobile else (46., 46., 1.6, 6., 2.8)
    base += sparse.diags(np.tile(1./np.square(center), n))
    q = seed.copy()
    for step, radius in enumerate(stages):
        h, g = reprojection_blocks(q, tie, edges, scales, radius, max(18.,radius*4))
        h += np.eye(width)*.00001
        mat = sparse.bsr_matrix((h, np.arange(n), np.arange(n+1)), shape=(n*width, n*width)).tocsr()
        lam = min(radius, 12.)*.85
        dz = spsolve(mat+lam*base, -g.ravel()-lam*(base@z.ravel())).reshape(n, width)
        z += np.clip(dz, [-44,-44,-4,-32,-5], [44,44,4,32,5])
        z = np.clip(z, [-155,-110,-10,-110,-14], [155,110,10,110,14])
        q = update_optical(seed, np.column_stack([scales*z, np.zeros_like(z)]))
    return q, z



def triangulate_control(cameras, observations, initial, *, radii=(12., 6., 3., 2., 2.),
                        min_angle_deg=5.):
    """Refine a static 3D point with robust, distorted native-pixel reprojection.

    Rows contain camera index, u, v and precision. The caller balances precision
    across mounts. Return the point, observed minus projected UV and the largest
    inlier ray crossing angle (acute). Pan or zoom alone supplies no depth.
    """
    cameras = np.asarray(cameras, float)
    rows = np.asarray(observations, float)
    point = np.array(initial, dtype=float, copy=True)
    if (rows.ndim != 2 or rows.shape[1] != 4 or len(rows) < 2 or
            point.shape != (3,) or not np.isfinite(point).all() or
            not np.isfinite(rows).all() or np.any(rows[:, 3] <= 0) or
            np.any(rows[:, 0] != np.floor(rows[:, 0])) or
            not 0 < min_angle_deg < 90 or not len(radii) or
            not np.all(np.isfinite(radii)) or np.min(radii) <= 0):
        raise ValueError('Invalid control observations or triangulation settings')
    ix = rows[:, 0].astype(int)
    if np.any(ix < 0) or np.any(ix >= len(cameras)):
        raise ValueError('Invalid control camera index')
    poses, idx = np.unique(ix, return_inverse=True)
    idx = idx.reshape(-1)
    cams = cameras[poses]
    for radius in radii:
        uv, J = linearize_optical(cams, idx, np.broadcast_to(point, (len(rows), 3)))
        residual = rows[:, 1:3] - uv
        # Translation of the point has the opposite sign to centre motion.
        J = -J[:, :, 5:8]
        if not np.isfinite(residual).all() or not np.isfinite(J).all():
            raise ValueError('Control projects outside the valid camera branch')
        wt = np.sqrt(rows[:, 3] / (1. + np.sum(residual**2, axis=1) / radius**2))
        step, _, rank, _ = np.linalg.lstsq((J * wt[:, None, None]).reshape(-1, 3),
                                          (residual * wt[:, None]).ravel(), rcond=1.e-9)
        if rank < 3:
            raise ValueError('No triangulation baseline')
        point += step
    uv, _ = linearize_optical(cams, idx, np.broadcast_to(point, (len(rows), 3)))
    residual = rows[:, 1:3] - uv
    good = np.linalg.norm(residual, axis=1) <= 3. * radii[-1]
    rays3 = point - cams[np.unique(idx[good]), :3]
    if len(rays3) < 2:
        raise ValueError('Not enough consistent control views')
    rays3 /= np.linalg.norm(rays3, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(np.min(np.abs(rays3 @ rays3.T)), 0., 1.)))
    if not np.isfinite(angle) or angle < min_angle_deg:
        raise ValueError('Insufficient inlier ray intersection angle')
    return point, residual, float(angle)


def refine_grid(seed, points, normals, flow, *, mount='pivot', stages=(10., 6., 4., 2.5, 1.8, 1.4, 1.2),
                prior_scale=1., initial=None, centre_sigma_cm=None, breaks=(), bearing_pairs=None,
                centre_span=None, centre_bend_mm=None, ice_pairs=None):
    """Fit shots on one mount to edges, positions and measured pixel displacements.

    Use one row per independent exposure. Points have (i, uv, xyz, precision),
    normals (i, uv, xyz, normal, precision), and flow (i, uv0, uv1, xyz, precision).
    The last kind joins i and i+1. A locked mount has just one centre correction.
    Breaks are indices starting a new shot, excluding zero. Bearing pairs use
    (i, j, uv0, uv1, precision) within a shot. They constrain relative rotation
    and zoom only, for distant features of unknown depth. Local yaw/pitch
    corrections are expressed in approximate sensor pixels. A positive integer
    centre_span ties centre corrections to a cubic spline with at least this
    many independent exposures per segment. It never couples separate shots.
    For a moving rig, centre_bend_mm regularises absolute centre acceleration
    (second differences on the uniform exposure clock) in millimetres. This
    differs from the regularisation of incremental corrections to the seed.
    ice_pairs joins arbitrary exposures within the same shot with measured
    image points on a common horizontal plane (i,j,uv0,uv1,z_m,precision).
    Neither endpoint is assigned a known position on the rink.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from .exposure_camera import motion_normal_equations

    n, nd = len(seed), 8
    if n < 2 or mount not in ('pivot', 'locked', 'moving'):
        raise ValueError('Expected one continuous shot and a known mount type')
    for a, width, end in [(points, 7, n), (normals, 9, n), (flow, 9, n-1)]:
        if (a.ndim != 2 or a.shape[1] != width or not np.isfinite(a).all() or
                np.any(a[:, -1] < 0) or np.any(a[:, 0] < 0) or np.any(a[:, 0] >= end)
                or np.any(a[:, 0] != np.floor(a[:, 0]))):
            raise ValueError('Invalid grid observations or exposure indices')
    cuts = np.asarray(breaks)
    if cuts.ndim != 1 or (cuts.size and (cuts.dtype.kind not in 'iu' or
            np.any(cuts < 1) or np.any(cuts >= n) or np.any(cuts[1:] <= cuts[:-1]))):
        raise ValueError('Expected increasing shot start indices')
    segment = np.searchsorted(cuts, np.arange(n), side='right')
    if np.any(np.isin(flow[:, 0]+1, cuts)):
        raise ValueError('Flow crosses a shot boundary')
    links = np.empty((0, 7)) if bearing_pairs is None else np.asarray(bearing_pairs, float)
    if (links.ndim != 2 or links.shape[1] != 7 or not np.isfinite(links).all() or
            np.any(links[:, :2] != np.floor(links[:, :2])) or np.any(links[:, 0] < 0)
            or np.any(links[:, 0] >= links[:, 1]) or np.any(links[:, 1] >= n)
            or np.any(links[:, 6] < 0)):
        raise ValueError('Invalid bearing pair')
    first, last = links[:, :2].astype(int).T
    if np.any(segment[first] != segment[last]):
        raise ValueError('Bearing pair crosses a shot boundary')
    ice = np.empty((0, 8)) if ice_pairs is None else np.asarray(ice_pairs, float)
    if (ice.ndim != 2 or ice.shape[1] != 8 or not np.isfinite(ice).all()
            or np.any(ice[:, :2] != np.floor(ice[:, :2])) or np.any(ice[:, 0] < 0)
            or np.any(ice[:, 0] >= ice[:, 1]) or np.any(ice[:, 1] >= n)
            or np.any(ice[:, 7] < 0)):
        raise ValueError('Invalid ice pair')
    left, right = ice[:, :2].astype(int).T
    if np.any(segment[left] != segment[right]):
        raise ValueError('Ice pair crosses a shot boundary')
    directions = np.empty((len(links), 3))
    for i in np.unique(first):
        sel = first == i
        directions[sel] = rays(seed[i], links[sel, 2:4])
    scale = np.tile([1., 1., .001, .001, .001, .01, .01, .01], (n, 1))
    scale[:, :2] /= seed[:, 6:7]
    moving = mount == 'moving'
    # The last three variables are centre translation in centimetres.
    prior = [85., 85., 1.6, 40. if not moving else 16., 2.3, 5., 5., 1.6]
    if centre_span is not None and (mount == 'locked' or type(centre_span) is not int
                                    or centre_span < 2):
        raise ValueError('Expected a variable centre and a span of at least two exposures')
    if mount == 'locked':
        prior[-3:] = [1.6, 1.6, .45]
    elif moving:
        prior[-3:] = [9., 9., 7.]
    if centre_sigma_cm is not None:
        sig = np.asarray(centre_sigma_cm, float)
        if sig.shape != (3,) or not np.all(np.isfinite(sig) & (sig > 0)):
            raise ValueError('Expected three positive centre standard deviations')
        prior[-3:] = sig.tolist()
    walk = [4., 4., .12, 1.9, .14, .20, .20, .105]
    if moving:
        walk = [9., 9., .45, 2.4, .16, 1.2, 1.2, .75]
    bend = [1.6, 1.6, .065, .86, .09, .083, .083, .05]
    if moving:
        bend = [3.5, 3.5, .32, 1.5, .1, .48, .48, .34]
    eye = sparse.eye(n, format='csr')
    d1 = eye[1:]-eye[:-1]
    d2 = d1[1:]-d1[:-1]
    if cuts.size:
        d1 = d1[segment[1:] == segment[:-1]]
        d2 = d2[segment[2:] == segment[:-2]]
    penalties = [sparse.kron(diff, sparse.diags(1./np.asarray(sig)), format='csr')
                 for diff, sig in ((eye, prior), (d1, walk), (d2, bend))]
    penalty = sum(h.T@h for h in penalties) * prior_scale
    bend_gradient = None
    if centre_bend_mm is not None:
        sig = np.broadcast_to(np.asarray(centre_bend_mm, float), (3,))
        if not moving or not np.all(np.isfinite(sig) & (sig > 0)):
            raise ValueError('Centre acceleration prior requires a moving mount and positive scales')
        select = sparse.hstack([sparse.csr_matrix((3, 5)), sparse.diags(10./sig)])
        accel = sparse.kron(d2, select, format='csr')
        bend_gradient = accel.T @ ((d2 @ seed[:, :3]) * (1000./sig)).ravel()
        penalty = penalty + accel.T @ accel
    if mount == 'locked':
        cols = np.arange(n*nd).reshape(n, nd)
        cols[:, :5] = np.arange(n*5).reshape(n, 5)
        cols[:, 5:] = n*5+np.arange(3)
        tie = sparse.csr_matrix((np.ones(n*nd), (np.arange(n*nd), cols.ravel())),
                                shape=(n*nd, n*5+3))
    elif centre_span is not None:
        from scipy.interpolate import BSpline
        blocks = []
        for ii in np.split(np.arange(n), cuts.astype(int)):
            degree = min(3, len(ii)-1)
            if degree == 0:
                blocks.append(sparse.eye(1))
                continue
            extent = len(ii)-1
            spans = max(1, extent//centre_span)
            knots = np.r_[np.zeros(degree), np.linspace(0., extent, spans+1),
                          np.full(degree, extent)]
            blocks.append(BSpline.design_matrix(ii-ii[0], knots, degree))
        basis = sparse.block_diag(blocks, format='csr')
        basis.eliminate_zeros()
        selector = np.arange(n*nd).reshape(n, nd)
        order = np.r_[selector[:, :5].ravel(), selector[:, 5:].ravel()]
        tie = sparse.block_diag([sparse.eye(n*5), sparse.kron(basis, sparse.eye(3))],
                                format='csr')[order.argsort()]
    else:
        tie = None

    def chunks(a):
        for start in range(0, len(a), 32000):
            yield a[start:start+32000]

    def lin(i, xyz):
        uv, jac = linearize_optical(q, i, xyz)
        return uv, jac[:, :, :nd]*scale[i, None]

    state = np.zeros((n, nd))
    q = seed.copy()
    if initial is not None:
        if initial.shape != state.shape or not np.isfinite(initial).all():
            raise ValueError('Invalid initial shot corrections')
        state[:] = initial
        if mount == 'locked':
            state[:, 5:] = state[:, 5:].mean(axis=0)
        elif centre_span is not None:
            state[:, 5:] = basis @ spsolve((basis.T@basis).tocsc(), basis.T@state[:, 5:])
        q = update_optical(seed, np.column_stack([state*scale, np.zeros((n, 2))]))
    for radius in stages:
        h = np.zeros((n, nd, nd))
        grad = np.zeros((n, nd))
        for features in (points, normals):
            for batch in chunks(features):
                ix = batch[:, 0].astype(int)
                est, J = lin(ix, batch[:, 3:6])
                diff = est - batch[:, 1:3]
                edge = features is normals
                if edge:
                    direction = batch[:, 6:8]
                    diff = np.sum(diff*direction, axis=1, keepdims=True)
                    J = np.einsum('ni,nij->nj', direction, J)[:, None]
                r2 = (diff**2).sum(1)
                good = np.isfinite(r2)
                weight = batch[:, -1]/(1.+r2/(radius if edge else radius*1.65)**2)
                partial, g = _accumulate(n, ix[good], J[good], diff[good], weight[good])
                h += partial
                grad += g
        matrix = sparse.bsr_matrix((h, np.arange(n), np.arange(n+1)), shape=penalty.shape).tocsr()
        grad = grad.ravel()
        for batch in chunks(flow):
            a = batch[:, 0].astype(int)
            b = a+1
            u, ja = lin(a, batch[:, 5:8])
            v, jb = lin(b, batch[:, 5:8])
            err = (v-u) - (batch[:, 3:5]-batch[:, 1:3])
            good = np.isfinite(err).all(1)
            if not good.any():
                continue
            w = batch[:, -1]/(1.+(err**2).sum(1)/max(.85, .56*radius)**2)
            hm, gm = motion_normal_equations(n, a[good], b[good], ja[good], jb[good], err[good], w[good])
            matrix += hm
            grad += gm
        if len(ice):
            xyz, transfer, residual = ice_correspondences(q, ice)
            # The first endpoint fixes a ray, not a new landmark. Varying
            # its camera moves the intersection on the horizontal plane.
            _, ja = lin(left, xyz)
            _, jb = lin(right, xyz)
            ja = transfer @ ja
            weights = ice[:, -1]/(1.+(residual**2).sum(1)/max(.95, .67*radius)**2)
            hm, gm = motion_normal_equations(n, left, right, ja, jb, residual, weights)
            matrix += hm
            grad += gm
        if len(links):
            u, ja = lin(first, directions + q[first, :3])
            v, jb = lin(last, directions + q[last, :3])
            ja[:, :, 5:] = 0.
            jb[:, :, 5:] = 0.
            err = (v-u) - (links[:, 4:6]-links[:, 2:4])
            good = np.isfinite(err).all(1)
            if np.any(good):
                w = links[:, 6]/(1.+(err**2).sum(1)/max(.85, .56*radius)**2)
                hm, gm = motion_normal_equations(n, first[good], last[good], ja[good],
                                                  jb[good], err[good], w[good])
                matrix += hm
                grad += gm
        matrix += penalty
        grad += penalty@state.ravel()
        if bend_gradient is not None:
            grad += bend_gradient
        if tie is not None:
            inc = tie@spsolve((tie.T@matrix@tie).tocsc(), -tie.T@grad)
        else:
            inc = spsolve(matrix.tocsc(), -grad)
        state += inc.reshape(n, nd)
        q = update_optical(seed, np.column_stack([state*scale, np.zeros((n, 2))]))
    return q, state



def refine_control_network(cameras, initial_xyz, readings, mounts, *, rounds=3,
                           min_angle_deg=5., radii=(12., 6., 3., 2., 2.),
                           first_stages=(4., 2.7, 1.9, 1.45, 1.25, 1.22),
                           next_stages=(1.6, 1.3, 1.22, 1.22)):
    """Alternate triangulation and optical refinement of a fixed control network.

    Each reading is (point, camera, u, v, triangulation precision, pose precision).
    Use mount-balanced triangulation precisions for unequal shot lengths. Camera
    rows outside the selected mounts are fixed survey views. Mounts are dicts
    containing global indices, a fixed linearization seed, local points, normals
    and flow, and any remaining refine_grid options. Local indices are ordered by
    shot then time. Breaks prevent temporal regularization through a cut.

    Return adjusted cameras, triangulated coordinates, crossing angles and local
    correction arrays in mount order. A failed baseline is an error, never a
    substitute measurement at the initial location.
    """
    q = np.array(cameras, dtype=float, copy=True)
    xyz = np.asarray(initial_xyz, dtype=float)
    rows = np.asarray(readings, dtype=float)
    if (q.ndim != 2 or q.shape[1] != 16 or xyz.ndim != 2 or xyz.shape[1] != 3
            or len(xyz) == 0 or rows.ndim != 2 or rows.shape[1] != 6
            or not np.isfinite(rows).all() or np.any(rows[:, :2] < 0)
            or np.any(rows[:, :2] != np.floor(rows[:, :2]))
            or np.any(rows[:, 0] >= len(xyz)) or np.any(rows[:, 1] >= len(q))
            or np.any(rows[:, 4] <= 0.) or np.any(rows[:, 5] < 0.)
            or not isinstance(rounds, (int, np.integer)) or rounds < 1):
        raise ValueError("Invalid control network")
    point_id, camera_id = rows[:, :2].astype(int).T
    measurements = [rows[point_id == k, 1:5] for k in range(len(xyz))]
    blocks = []
    occupied = np.zeros(len(q), dtype=bool)
    for mount in mounts:
        options = dict(mount)
        indices = np.asarray(options.pop("indices"))
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) < 2
                or np.any(indices < 0) or np.any(indices >= len(q))
                or len(np.unique(indices)) != len(indices) or occupied[indices].any()):
            raise ValueError("Invalid or overlapping mount indices")
        occupied[indices] = True
        seed = np.asarray(options.pop("seed"), dtype=float)
        if seed.shape != (len(indices), 16) or not np.isfinite(seed).all():
            raise ValueError("Invalid mount seed")
        local = np.full(len(q), -1, dtype=int)
        local[indices] = np.arange(len(indices))
        i = local[camera_id]
        use = np.flatnonzero((i >= 0) & (rows[:, 5] > 0.))
        blocks.append((indices, seed, options.pop("points"), options, i[use], use))

    states = [None] * len(blocks)
    updated = np.empty_like(xyz)
    angles_deg = np.empty(len(xyz))
    for iteration in range(rounds + 1):
        for k, observations in enumerate(measurements):
            updated[k], _, angles_deg[k] = triangulate_control(
                q, observations, xyz[k], radii=radii, min_angle_deg=min_angle_deg)
        if iteration == rounds:
            break
        for k, (indices, seed, base, options, local, use) in enumerate(blocks):
            controls = np.c_[local, rows[use, 2:4], updated[point_id[use]], rows[use, 5]]
            q[indices], states[k] = refine_grid(
                seed, np.vstack([base, controls]), initial=states[k],
                stages=first_stages if iteration == 0 else next_stages, **options)
    return q, updated, angles_deg, states


def ice_correspondences(q, rows):
    """Intersect left rays with a plane and transfer UV defects to the right.

    The XY columns of the centre Jacobian are the negative of the world XY
    Jacobian, so their signs cancel in the perspective transfer matrix.
    """
    a, b = rows[:, :2].astype(int).T
    xyz = np.empty((len(rows), 3))
    xyz[:, 2] = rows[:, 6]
    for i in np.unique(a):
        ix = np.flatnonzero(a == i)
        xyz[ix, :2] = plane_rays(q[i], rows[ix, 2:4], z=rows[ix, 6])
    _, left = linearize_optical(q, a, xyz)
    uv, right = linearize_optical(q, b, xyz)
    if not np.isfinite(uv).all() or not np.isfinite(left).all():
        raise ValueError("Ice anchor outside the optically valid region")
    mat = right[:, :, 5:7] @ np.linalg.inv(left[:, :, 5:7])
    return xyz, mat, uv-rows[:, 4:6]

