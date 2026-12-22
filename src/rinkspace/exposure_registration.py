"""Register source shots against a calibrated venue and previous mounted views.

The media clock and programme cuts are supplied by the caller. All image
measurements use the original source pixel grid. No motion model spans a cut.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import exposure_transfer as et
from .rink_optics import project_optical, linearize_optical


def _prefix(index, rows):
    return np.column_stack((np.full(len(rows), index), rows))


def _stack(groups, width):
    groups = [a for a in groups if len(a)]
    return np.vstack(groups) if groups else np.empty((0, width))


def foreground_boxes(detections, frames):
    """Block the foreground from registration even when it briefly disappears."""
    ix = np.searchsorted(detections["frame"], frames)
    np.testing.assert_array_equal(detections["frame"][ix], frames)
    boxes = detections["boxes"][ix].copy()
    x = np.arange(len(ix))
    ok = np.isfinite(boxes).all(axis=1)
    ok &= (boxes[:, 3] > 175) & (boxes[:, 3]-boxes[:, 1] > 65)
    if ok.any():
        for col in boxes.T:
            col[~ok] = np.interp(x[~ok], x[ok], col[ok])
    else:
        boxes[:] = [760, 260, 1160, 880]
    return boxes


def measure_shot(images, first, frames, boxes, overlays, *, interval=5, workers=6,
                 feature_count=1700, flow_count=420):
    """Measure masked motion at every distinct exposure and descriptor keyframes."""
    import cv2
    if (len(frames) != len(boxes) or np.any(np.diff(frames) <= 0) or
            frames[0] < first or frames[-1] >= first+len(images)):
        raise ValueError("Bad frame index")
    idx = np.arange(len(frames))
    keep = (idx % interval == 0) | (idx == idx[-1])
    cv2.setNumThreads(1)

    def frame(i):
        a = images[frames[i]-first]
        m = et.static_mask(a.shape, boxes[i], overlays, padding=19)
        b = cv2.cvtColor(cv2.resize(a, (960, 540), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        return b, m[::2, ::2].copy()

    def run(block):
        flow, indices, uv, desc = [], [], [], []
        b0, m0 = frame(block[0])
        for i in block:
            if keep[i]:
                a = images[frames[i]-first]
                m = et.static_mask(a.shape, boxes[i], overlays, padding=22)
                u, d = et.static_features(a, m, limit=feature_count)
                indices.append(np.full(len(u), i, np.int32))
                uv.append(u)
                desc.append(d)
            if i < len(frames)-1:
                b1, m1 = frame(i+1)
                flow.append(_prefix(i, et.static_flow(b0, b1, m0, m1, flow_count)))
                b0, m0 = b1, m1
        return flow, indices, uv, desc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        blocks = np.array_split(idx, max(1, min(workers*4, len(frames)//12)))
        groups = list(pool.map(run, blocks))
    flow, ix, uv, desc = ([a for group in groups for a in group[j]] for j in range(4))
    return dict(frame=frames, flow=_stack(flow, 7).astype(np.float32),
                index=np.concatenate(ix), uv=np.vstack(uv), desc=np.vstack(desc), boxes=boxes)


def match_bank(features, reference, count=5, *, device="cuda", chunk=2048):
    """Exact cosine neighbours of RootSIFT features with bounded temporary memory."""
    import torch
    if not 1 <= count <= len(reference):
        raise ValueError("Invalid number of candidates")
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    ref = torch.as_tensor(et.root(reference), device=device, dtype=dtype).T.contiguous()
    matches = np.empty((len(features), count), np.int32)
    dist = np.empty((len(features), count), np.float32)
    for start in range(0, len(features), chunk):
        s = slice(start, start+chunk)
        query = et.root(features[s])
        score = torch.as_tensor(query, device=device, dtype=dtype) @ ref
        indices = score.topk(count, dim=1).indices.cpu().numpy()
        del score
        bank = et.root(reference[indices].reshape(-1, 128)).reshape(*indices.shape, 128)
        error = np.linalg.norm(bank-query[:, None], axis=2)
        order = np.argsort(error, axis=1)
        matches[s] = np.take_along_axis(indices, order, axis=1)
        dist[s] = np.take_along_axis(error, order, axis=1)
    return matches, dist


class MountModel:
    """Nominal zoom-dependent camera from the calibrated venue mount table."""

    def __init__(self, record):
        self.table = np.asarray(record["lens"], float)
        self.centre = np.asarray(record["centre"], float)
        self.axis = np.asarray(record["axis"], float)
        self.roll = np.asarray(record["roll"], float)
        self.fixed = np.asarray(record["fixed"], float)
        self.sigma = record["sigma_cm"]
        self.focals = np.geomspace(*record["focal"], 53)
        self.bounds = np.array(record["bounds"])

    def __call__(self, par):
        v = np.asarray(par)
        yaw, tilt, lf = v.reshape(-1, 3).T
        sn, cs = np.sin(yaw), np.cos(yaw)
        f = np.exp(lf)
        sincos = np.c_[np.ones(len(sn)), sn, cs]
        q = np.zeros((len(f), 16))
        q[:, :3] = self.centre+np.c_[sn, cs, f/1000.] @ self.axis
        q[:, 3:6] = et.look(np.c_[yaw, tilt, sincos@self.roll])
        q[:, 6] = f
        for col in range(2):
            q[:, 7+col] = np.interp(f, self.table[:, 0], self.table[:, col+1])
        q[:, 9:] = self.fixed
        q[:, 12:14] *= f[:, None]/1000.
        return q.reshape(*v.shape[:-1], 16)


def ptz(q):
    return np.concatenate([et.angles(q)[..., :2], np.log(q[..., 6:7])], axis=-1)


def _match_rows(m, idx, bank, i):
    lo, hi = np.searchsorted(m["index"], [i, i+1])
    uv = m["uv"][lo:hi]
    nearest = idx["indices"][lo:hi]
    query, rank = np.indices(nearest.shape)
    d = idx["d"][lo:hi]
    return uv[query.ravel()], bank["xyz"][nearest.ravel()], d.ravel(), query.ravel(), rank.ravel()


def reference_votes(model, m, idx, bank, *, frames=None, limit=370, tol=25., trials=3):
    """Select distributed, distinct static features, with no athlete or clock prior."""
    all_votes = []
    for i in (np.unique(m["index"]) if frames is None else frames):
        uv, xyz, d, parent, rank = _match_rows(m, idx, bank, i)
        good = (rank < 3) & (d < .51)
        if good.sum() < 5:
            continue
        # Limit votes cast by many similar descriptors from a single patch.
        order = np.flatnonzero(good)
        wt = (1.+(d/.29)**3)**-1/(1.+.22*rank)
        order = order[np.argsort(-wt[order])[:limit]]
        base = model([0., .08, np.log(5100.)])
        guesses = et.vote(base, uv[order], xyz[order], wt[order], model.focals, tol, trials)
        for q in guesses:
            par = ptz(q)
            if np.any(par[:2] < model.bounds[0]) or np.any(par[:2] > model.bounds[1]):
                continue
            # Re-evaluate the actual pivot model after each coarse correction.
            for scales in ((42., 23., 13.), (18., 9., 5.), (9., 6., 4.)):
                q, err = et.refine_static(model(par), uv[good], xyz[good], scales, False)
                par = ptz(q)
            ok = err < 10.
            if not ok.any():
                continue
            u = uv[good][ok]
            extent = np.ptp(u, axis=0)
            quantized = np.floor(u/[38., 30.]).astype(int)
            n = len(np.unique(quantized[:, 0]*64+quantized[:, 1]))
            points = len(np.unique(parent[good][ok]))
            score = n*np.clip(np.linalg.norm(extent)/820., .1, 1.)
            if n >= 3:
                all_votes.append(np.r_[i, par, score, n, points, extent, np.median(err[ok])])
    return np.asarray(all_votes).reshape(-1, 10)


def anchor_walk(walk, votes, *, max_offset=(900., 250., 160.), scale=5000.):
    """Correct accumulated yaw/zoom drift only with locally consistent bearings."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    n = len(walk)
    units = np.array([scale, scale, 1000.])
    delta = (votes[:, 1:4]-walk[votes[:, 0].astype(int)])*units
    ok = ((np.abs(delta) < max_offset).all(1) & (votes[:, 4] >= 8) &
          (votes[:, 7] > 180))
    ii = votes[ok, 0].astype(int)
    y = delta[ok]
    strength = np.minimum(votes[ok, 4]/35, 2.) / (1+(votes[ok, 9]/4.5)**2)
    if len(ii) < 2:
        raise ValueError("Insufficient absolute references")
    # Only the best consistent pose at each anchor participates in the walk.
    dx = abs(ii[:, None]-ii)
    dy = np.sum(((y[:, None]-y)/[35, 18, 26])**2, axis=2)
    support = np.sum((dx > 0)*strength/(1+dy+(dx/12)**2)**1.5, axis=1)
    merit = strength*support
    sel = [ids[merit[ids].argmax()] for i in np.unique(ii)
           if len(ids := np.flatnonzero((ii == i) & (support > .26)))]
    if len(sel) < 2:
        raise ValueError("Inconsistent absolute references")
    k, x = ii[sel], y[sel]
    w = np.clip(merit[sel], .08, 2.)
    I = sparse.eye(n, format="csr")
    D = I[1:]-I[:-1]
    B = D[1:]-D[:-1]
    L = D.T@D+28.*(B.T@B)
    z = np.zeros_like(walk)
    for radius in (80., 35., 20., 15., 12.):
        weights = w/(1+np.sum(((z[k]-x)/[1.8, .65, 1.])**2, 1)/radius**2)
        z = spsolve((L+sparse.diags(np.bincount(k, weights, minlength=n))).tocsc(),
                    I[k].T@(weights[:, None]*x))
    return walk+z/units, np.column_stack([k, x, weights])


def match_points(m, idx, bank, q, radius=75., *, max_dist=.53, prefer=1., cap=370,
                 avoid=None):
    """One vote per source image descriptor, disambiguated by geometric agreement."""
    rows = []
    for i in np.unique(m["index"]):
        uv, xyz, d, parent, rank = _match_rows(m, idx, bank, i)
        error = np.linalg.norm(project_optical(q[i], xyz)-uv, axis=1)
        keep = (error < radius) & (d < max_dist)
        if avoid is not None:
            keep &= ~avoid(xyz)
        if not keep.any():
            continue
        score = np.where(keep, d + .015*rank+.135*prefer*np.log1p(error**2/(radius*.25)**2), 10.)
        ix = np.flatnonzero(np.r_[True, np.diff(parent) != 0])
        best = ix+score.reshape(len(ix), -1).argmin(1)
        best = best[keep[best]]
        best = best[score[best].argsort()[:cap]]
        rows.append(_prefix(i, np.c_[uv, xyz, d, error, parent, parent*0+i][best]))
    return _stack(rows, 10)


def read_normals(images, first, m, q, scene, samples, overlays, *, rail_radius=30,
                 ink_radius=13, depth=None, step=23, workers=6, bright_outside=False):
    """Read both material rails and artwork. Only the in-ice print has apparent depth."""
    import cv2
    from .rink_optics import apparent_print
    curves = et.profile_points(scene)
    z = scene["ice"]["print_z_m"]
    cv2.setNumThreads(1)

    def work(i):
        image = images[m["frame"][i]-first]
        mask = et.static_mask(image.shape, m["boxes"][i], overlays, padding=15)
        rails = et.read_rails(image, q[i], curves, mask, radius=rail_radius, step=step)
        z0 = z
        if depth is not None:
            xyz = np.c_[samples[:, :2], np.full(len(samples), z)]
            z0 = apparent_print(q[i], xyz, depth)[:, 2]
        ink = et.read_print(image, q[i], samples, z0, mask, radius=ink_radius,
                            bright_outside=bright_outside)
        return _prefix(i, np.vstack((rails, ink)))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return _stack(list(pool.map(work, range(len(q)))), 11)


def errors(q, rows, *, normal=False):
    """Signed residuals of fixed observations in full-size source pixels."""
    uv = []
    for a in range(0, len(rows), 32000):
        batch = rows[a:a+32000]
        uv.append(linearize_optical(q, batch[:, 0].astype(int), batch[:, 3:6])[0])
    diff = _stack(uv, 2)-rows[:, 1:3]
    return np.sum(diff*rows[:, 6:8], axis=1) if normal else diff


def mobile_optics(pose, zoom):
    """Apply the registered zoom model in its supported interval."""
    p = np.asarray(pose, dtype=float)
    f = p[..., 6]
    fx = np.clip(f, *zoom["range_fx_px"])
    coeff = zoom["coefficients"]
    t = (1000./fx-.7)/.4
    ch = np.stack([np.polynomial.chebyshev.chebval(t, h) for h in coeff], axis=-1)
    r = np.array([460., 740., 970.])
    inv = np.linalg.inv(r[:, None]*(r[:, None]/970.)**np.array([2, 4, 6]))
    lens = (ch[..., :3]@inv.T)*(f[..., None]/970.)**np.array([2, 4, 6])
    result = np.zeros((*p.shape[:-1], 16))
    result[..., :7] = p[..., :7]
    result[..., 7:9] = lens[..., :2]
    result[..., 9:11] = ch[..., 3:5]
    result[..., 11] = lens[..., 2]
    result[..., 12:14] = ch[..., 5:]*f[..., None]/970.**2
    return result


def mobile_from_print(correspondence, scene, start, sigma, *, uncertainty_px=3.):
    """Pose for one moving-camera frame from hand identified ink corners."""
    from scipy.optimize import least_squares
    t = np.array(correspondence)
    z = scene["ice"]["print_z_m"]

    def trial(delta):
        c = start+delta*sigma
        return mobile_optics(np.r_[c[:3], et.look(c[3:6]), c[6]], scene["zoom"])

    def cost(delta):
        err = project_optical(trial(delta), t[:, :2], z)-t[:, 2:4]
        return np.r_[err.ravel()/uncertainty_px, delta]
    solution = least_squares(cost, np.zeros(7), loss="soft_l1", f_scale=3, x_scale="jac")
    return trial(solution.x), cost(solution.x)[:-7].reshape(-1, 2)*uncertainty_px


def _flow_geometry(q, uv, scene, height, *, plane_only=False):
    directions = et.rays(q, uv)
    z = np.broadcast_to(height, len(uv))
    d = directions[:, 2]
    xyz = q[:3]+directions*((z[:, None]-q[2])/np.minimum(d[:, None], -1.e-6))
    ice = scene["ice"]
    ext = np.array([ice["length_m"], ice["width_m"]])/2-ice["radius_m"]
    outside = np.linalg.norm(xyz[:, :2]-np.clip(xyz[:, :2], -ext, ext), axis=1)
    floor = (outside < ice["radius_m"]-.12) & (d < -.001)
    panel = np.zeros(len(uv), bool)
    if not plane_only:
        boards = et.board_intersection(q, directions, scene)
        panel = (boards[:, 2] > .025) & (boards[:, 2] < scene["boards"]["height_m"]+.03)
        xyz[panel] = boards[panel]
        floor &= ~panel
    return xyz, floor, panel


def mobile_walk(m, scene, anchor, reference, *, plane_only=False):
    """Propagate a moving camera through field tracks in both directions.

    With a surveyed reference curve, estimate the correction relative to its
    increments. With a single seed, integrate per-frame camera displacements.
    """
    from .rink_optics import update_optical
    from scipy.spatial.transform import Rotation
    flow = m["flow"]
    frames = m["frame"]
    starts = np.searchsorted(flow[:, 0], np.arange(len(frames)))
    positions = np.array(reference).ndim == 2
    ref = np.broadcast_to(reference, (len(frames), 16))
    result = ref.copy()
    count = np.zeros((len(frames)-1, 2))
    scale = np.array([.01, .01, .01, .01, .001, .07, .07, .02, .001, .001])
    for direction, stop in ((1, len(frames)-1), (-1, 0)):
        velocity = np.zeros(10)
        for i in range(anchor, stop, direction):
            i2 = i+direction
            j = min(i, i2)
            mp = flow[starts[j]:starts[j+1], 1:]
            if direction < 0:
                mp = mp[:, [2, 3, 0, 1, 4, 5]]
            xyz, floor, board = _flow_geometry(result[i], mp[:, :2], scene,
                                              scene["ice"]["print_z_m"], plane_only=plane_only)
            sel = (floor | board) & np.isfinite(xyz).all(1)
            xyz = xyz[sel]
            meas = mp[sel, 2:4]
            weight = 1./(1.+(mp[sel, 4]/9.)**2+(mp[sel, 5]/.45)**2)
            prior = velocity.copy()
            if positions:
                prior[5:8] = ref[i2, :3]-ref[i, :3]
                prior[3] = np.log(ref[i2, 6]/ref[i, 6])
                prior[:3] = (Rotation.from_rotvec(ref[i2, 3:6].copy())*
                             Rotation.from_rotvec(ref[i, 3:6].copy()).inv()).as_rotvec()
            step = prior.copy()
            ids = np.zeros(len(xyz), int)
            ridge = np.array([.06, .06, .11, .35, 1.e5, 2., 2., 2., 1.e5, 1.e5])
            if not positions:
                ridge[5:8] = [.5, .5, 1.4]
            for radius in (25., 8., 2., .92, .64):
                q = update_optical(result[i:i+1], step[None])
                uv, jac = linearize_optical(q, ids, xyz)
                error = uv-meas
                ok = np.isfinite(error).all(axis=1)
                if ok.sum() < 6:
                    break
                w = weight[ok]/(1.+np.sum(error[ok]**2, axis=1)/radius**2)
                a = (jac[ok]*scale).reshape(-1, 10)
                b = a.T*np.repeat(w, 2)
                diag = ridge**2*max(1., radius)
                delta = np.linalg.solve(b@a+np.diag(diag),
                                        b@error[ok].ravel()+diag*((step-prior)/scale))
                step -= scale*delta
            q = update_optical(result[i:i+1], step[None])[0]
            result[i2] = mobile_optics(q, scene["zoom"])
            distance = np.linalg.norm(project_optical(result[i2], xyz)-meas, axis=1)
            count[j] = np.sum(distance < 2.5), np.nanmedian(distance) if len(distance) else np.nan
            velocity = step.copy()
    return result, count


def surveyed_interpolant(frames, known, q):
    """Interpolate sparse moving-camera references including a possible rotation wrap."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation
    u = np.asarray(q, float).copy()
    base = Rotation.from_rotvec(u[0, 3:6])
    u[:, 3:6] = (Rotation.from_rotvec(u[:, 3:6])*base.inv()).as_rotvec()
    estimate = CubicSpline(known, u, bc_type="natural")(frames)
    estimate[:, 3:6] = (Rotation.from_rotvec(estimate[:, 3:6])*base).as_rotvec()
    return estimate


def control_templates(reference, observations, groups, xyz, coordinates, frames,
                      max_per_point=5):
    """Sample subpixel templates from already triangulated views of a rigid point.

    Reference frames are decoded lazily. Choose several magnifications for each
    point. Store the reference sightline so warping is a pure bearing transfer.
    """
    import cv2
    rows = []
    for group in np.unique(groups):
        for pt, pos in zip(coordinates, xyz, strict=True):
            subset = observations[(observations[:, 0] == pt) &
                                  (observations[:, 3] == group) & (observations[:, 6] > .79)]
            if not len(subset):
                continue
            index = subset[:, 2].astype(int)
            focus = reference[index, 6]
            u, v = subset[:, 4:6].T
            error = np.linalg.norm(subset[:, -3:-1], axis=1)
            quality = subset[:, 6]+.15*subset[:, 7]-error*.055
            quality[(u < 32) | (v < 18) | (u > 1887) | (v > 1062) | (error > 2.7)] = -1
            for _ in range(max_per_point):
                k = quality.argmax()
                if quality[k] < .64:
                    break
                f = int(subset[k, 1])
                rows.append((f, int(group), int(pt), pos, reference[index[k]],
                             subset[k, 4:6], quality[k]))
                quality[np.abs(np.log(focus/focus[k])) < .15] = -1
    patches = []
    meta = []
    for f, group, pt, pos, q, uv, quality in sorted(rows, key=lambda r: r[0]):
        image = frames(f)
        if image is None:
            continue
        center = np.rint(uv).astype(int)
        grid = np.stack(np.meshgrid(np.arange(-114, 115), np.arange(-72, 73)), -1)
        patch = cv2.remap(image, (grid+center).astype(np.float32), None, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        patches.append(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
        meta.append(np.r_[group, pt, f, pos, q, uv-center+[114, 72], quality])
    return dict(patches=np.asarray(patches), meta=np.asarray(meta))


def _peak(corr, u, v):
    """Quadratic refinement including a competing-peak score."""
    import cv2
    def shift(a, b, c):
        return np.clip(.5*(c-a)/max(.00001, 2*b-a-c), -.7, .7)
    b = corr[v, u]
    x = shift(corr[v, u-1], b, corr[v, u+1])
    y = shift(corr[v-1, u], b, corr[v+1, u])
    corr[max(0, v-4):v+5, max(0, u-6):u+7] = -1
    return x, y, cv2.minMaxLoc(corr)[1]


def _movement(q, xyz):
    if len(q) < 2:
        return np.zeros((len(xyz), 2))
    return (project_optical(q[-1], xyz)-project_optical(q[0], xyz))/(len(q)-1)


def control_readings(image, mask, neighbours, q, controls, *, radius=34):
    """Read background anchors with a same-station angular warp and smear estimate."""
    import cv2
    from scipy.spatial.transform import Rotation
    table, patches = controls["meta"], controls["patches"]
    xyz = table[:, 3:6]
    uvs = project_optical(q, xyz)
    valid = (np.all((uvs > [23., 15.]) & (uvs < [1896., 1064.]), axis=1) &
             (np.linalg.norm(table[:, 6:9]-q[:3], axis=1) < 1.05))
    rows = []
    for pt in np.unique(table[valid, 1]):
        inds = np.flatnonzero(valid & (table[:, 1] == pt))
        scale = q[6]/table[inds, 12]
        rank = np.abs(np.log(scale))-.62*table[inds, -1]
        for k in inds[np.argsort(rank)[:2]]:
            source = table[k, 6:22]
            uv = uvs[k]
            xyz0 = xyz[k:k+1]
            center = np.rint(uv).astype(int)
            if mask[center[1], center[0]] == 0:
                continue
            width = np.clip(int(.42*q[6]/np.linalg.norm(xyz0[0]-q[:3])), 22, 74)
            height = int(np.clip(.44*width, 12, 41))
            width = min(width, center[0]-2, 1917-center[0])
            height = min(height, center[1]-2, 1077-center[1])
            # Local affine projection from target offsets to source feature.
            rays = et.rays(q, uv+[[0., 0.], [1., 0.], [0., 1.]])
            origin = rays[0]
            rays = (rays-origin)*np.linalg.norm(xyz0[0]-q[:3])/np.linalg.norm(origin)
            plane = project_optical(source, xyz0+rays)
            jac = plane[1:]-plane[0]
            if not np.isfinite(jac).all():
                continue
            sx = np.linalg.norm(jac[0])
            sy = np.linalg.norm(jac[1])
            width = min(width, int(110/max(sx, .1)))
            height = min(height, int(69/max(sy, .1)))
            if width < 12 or height < 6 or min(sx, sy) < .25:
                continue
            uv0 = table[k, 22:24]
            patch = cv2.warpAffine(patches[k], np.c_[jac.T, uv0-[width, height]@jac],
                                   (2*width+1, 2*height+1),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
            sigma = min(.16*abs(_movement(neighbours, xyz0)[0, 0]), .32*width)
            if sigma > 1.:
                patch = cv2.GaussianBlur(patch, (0, 1), sigma)
            if patch.std() < 3.:
                continue
            lo = np.maximum([0, 0], center-[width+radius, height+radius//2])
            hi = np.minimum([1920, 1080], center+[width+radius+1, height+radius//2+1])
            search = image[lo[1]:hi[1], lo[0]:hi[0]]
            gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
            score = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
            _, best, _, (x, y) = cv2.minMaxLoc(score)
            if not (0 < x < score.shape[1]-1 and 0 < y < score.shape[0]-1):
                continue
            dx, dy, second = _peak(score, x, y)
            measured = lo+[x+dx+width, y+dy+height]
            rows.append(np.r_[measured, xyz0[0], best, second, pt, table[k, 2], uv, sigma])
    return _stack([np.array(rows)], 12)


class BoardAtlas:
    """Project a library of independently measured board patches onto a new shot."""

    def __init__(self, scene, coords, patches, origin_s, pixels_per_metre, *,
                 screen_offset, exclude=()):
        import cv2
        self.ppm = pixels_per_metre
        self.origin_s = origin_s
        self.ice = scene["ice"]
        self.boards = scene["boards"]
        self.height = self.boards["height_m"]
        self.lip = et.LipProfile(self.boards["upper_profile"]["knots_x_outward_m"], -1)
        self.offset = screen_offset
        self.size = patches.shape[-1]//2
        if patches.shape != (len(coords), self.size*2+1, self.size*2+1):
            raise ValueError("Invalid patch data")
        self.coords = coords
        self.station = coords[:, 1]/self.ppm+self.origin_s
        self.z = self.height-coords[:, 2]/self.ppm
        self.valid = np.ones(len(self.station), bool)
        for a, b in exclude:
            self.valid &= (self.station < a) | (self.station > b)
        self.xyz = self.at(self.station, self.z)
        self.blurs = [patches]
        for sigma in (1.5, 3., 5., 7.5):
            blurred = cv2.GaussianBlur(patches.reshape(-1, patches.shape[-1]), (0, 1), sigma)
            self.blurs.append(blurred.reshape(patches.shape))
        self.normal = self.xyz[:, :2]-np.clip(self.xyz[:, :2],
                                             -self.extents, self.extents)

    @property
    def extents(self):
        return np.array([self.ice["length_m"], self.ice["width_m"]])/2-self.ice["radius_m"]

    def at(self, station, height):
        from .rink_bundle import board_surface
        tex = self.boards["texture_support"]
        shape = [self.ice["width_m"], self.ice["radius_m"]]
        length = self.ice["length_m"]
        base = board_surface(station, height, shape, length)
        x, y, _ = base.T
        off = -tex["a_m"]-tex["b"]*(height-tex["ref_z_m"])
        off = off+tex["c"]*self.lip.offset(x, y)*height/self.height
        off = np.where((abs(x) <= self.extents[0]) & (y < 0), off, self.offset)
        return board_surface(station, height, shape, length, offset=off)

    def read(self, image, mask, neighbours, q, *, radius=17, vertical=8):
        import cv2
        active = self.valid & (np.einsum("ij,ij->i", self.xyz[:, :2]-q[:2], self.normal) > 0.)
        uv = project_optical(q, self.xyz)
        active &= np.all((uv > [18, 15]) & (uv < [1901, 1064]), axis=1)
        ids = np.flatnonzero(active)
        if not len(ids):
            return np.empty((0, 15))
        u, v = np.rint(uv[ids]).astype(int).T
        ids = ids[mask[v, u] > 0]
        if not len(ids):
            return np.empty((0, 15))
        # Rectify all candidates within each visible run in one remap.
        movement = _movement(neighbours, self.xyz[ids])
        d = project_optical(q, self.at(self.station[ids]+.1, self.z[ids]))-uv[ids]
        blur = abs(movement[:, 0])/np.maximum(abs(d[:, 0]), 1)*(.1*self.ppm)*.14
        levels = np.searchsorted([1.05, 2.2, 3.9, 6.1], blur)
        points = []
        cut = np.flatnonzero(np.diff(self.coords[ids, 1]) > 500)+1
        for block in np.split(np.arange(len(ids)), cut):
            jj = ids[block]
            left = int(self.coords[jj[0], 1])-self.size-radius
            width = int(self.coords[jj[-1], 1])+self.size+radius+1-left
            top = int(self.coords[jj, 2].min())-self.size-vertical
            height = int(self.coords[jj, 2].max())+self.size+vertical+1-top
            yy, xx = np.mgrid[0:height+4:4, 0:width+4:4]
            xyz = self.at(self.origin_s+(xx.ravel()+left)/self.ppm,
                          self.height-(yy.ravel()+top)/self.ppm)
            small = project_optical(q, xyz).reshape(*xx.shape, 2).astype("f")
            y, x = np.mgrid[:height, :width].astype("f")
            grid = cv2.remap(small, x*.25, y*.25, cv2.INTER_LINEAR)
            strip = cv2.cvtColor(cv2.remap(image, grid, None, cv2.INTER_LINEAR),
                                 cv2.COLOR_BGR2GRAY)
            for j in block:
                k = ids[j]
                ox = int(self.coords[k, 1])-left
                oy = int(self.coords[k, 2])-top
                dx, dy = self.size+radius, self.size+vertical
                crop = strip[oy-dy:oy+dy+1, ox-dx:ox+dx+1]
                score = cv2.matchTemplate(crop, self.blurs[levels[j]][k], cv2.TM_CCOEFF_NORMED)
                _, best, _, (ix, iy) = cv2.minMaxLoc(score)
                if not (0 < ix < 2*radius and 0 < iy < 2*vertical):
                    continue
                a, b, second = _peak(score, ix, iy)
                points.append((k, best, second, levels[j], ix-radius+a, iy-vertical+b))
        if not points:
            return np.empty((0, 15))
        rows = np.array(points)
        k = rows[:, 0].astype(int)
        obs = self.at(self.station[k]+rows[:, 4]/self.ppm, self.z[k]-rows[:, 5]/self.ppm)
        return np.c_[project_optical(q, obs), self.xyz[k], rows, uv[k],
                     self.station[k], self.coords[k, 0]]


def scene_motion(m, q, scene, *, low=False, mobile=False, plane_only=False,
                 max_ground=134, max_background=65):
    """Classify tracked material by ray/rink intersection.

    Keep point-depth flow on the physical screen and on the printed ice. Outside
    the rink, use rotation-only residuals, and only on stationary mounts.
    """
    flow = m["flow"]
    bounds = np.searchsorted(flow[:, 0], np.arange(len(q)))
    pairs, background, raw = [], [], []
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        rows = flow[a:b, 1:].astype(float)
        if not len(rows):
            continue
        uv, obs = rows[:, :2], rows[:, 2:4]
        xyz, floor, wall = _flow_geometry(q[i], uv, scene, 0., plane_only=plane_only)
        # Do not treat reflected board ink as ink fixed in the ice.
        x, y = xyz[:, :2].T
        mark = (((abs(x) < 6.5) & (y > -.3) & (y < 5.6)) |
                ((abs(x+.6) < 4.1) & (y >= -7.8) & (y < .25)) |
                ((abs(abs(x)-17.3) < 5.2) & (abs(y) < 2.2)))
        xyz[mark & floor, 2] = scene["ice"]["print_z_m"]
        if low:
            xyz[mark & floor, 2] = 0.
        if np.any(mark & floor):
            d = et.rays(q[i], uv[mark & floor])
            xyz[mark & floor] = q[i, :3]+d*((xyz[mark & floor, 2:3]-q[i, 2])/d[:, 2:3])
        # Unmodelled distant background constrains the bearing change, not centre.
        bg = (~(wall | floor)) & (et.rays(q[i], uv)[:, 2] > -.2)
        if not mobile:
            xyz[bg] = q[i, :3]+et.rays(q[i], uv[bg])*10000.
        pred = project_optical(q[i+1], xyz)
        dist = np.linalg.norm(pred-obs, axis=1)
        precision = 1./(1.+(rows[:, 4]/9.)**2+(rows[:, 5]/.36)**2)
        kind = np.select([wall, floor & mark, floor, bg], [1, 2, 3, 4])
        good = (dist < (9. if not mobile else 14.)) & (precision > .075)
        g = np.flatnonzero(good & (wall | floor))
        w = precision*np.where(wall | mark | mobile, 1., .075 if low else .18)
        # Uniform spatial coverage rather than hundreds of near-identical corners.
        cell = (uv[:, 0]//80+24*(uv[:, 1]//70)).astype(int)
        if len(g) > max_ground:
            occ = np.bincount(cell[g])
            g = g[np.argsort(-w[g]/np.sqrt(occ[cell[g]]))[:max_ground]]
        pairs.append(_prefix(i, np.c_[rows[g, :4], xyz[g], 5.5*w[g]]))
        if not mobile:
            g2 = np.flatnonzero(good & bg)
            if len(g2) > max_background:
                occ = np.bincount(cell[g2])
                g2 = g2[np.argsort(-precision[g2]/np.sqrt(occ[cell[g2]]))[:max_background]]
            background.append(_prefix(i, np.c_[np.full(len(g2), i+1),
                                               rows[g2, :4], precision[g2]*(2. if low else .7)]))
        raw.append(_prefix(i, np.c_[rows, kind, dist, precision]))
    return _stack(pairs, 9), _stack(background, 7), _stack(raw, 10)


def select_controls(raw, *, minimum=.79):
    if not len(raw):
        return np.empty((0, 7))
    score = raw[:, 6]
    gap = score-raw[:, 7]
    valid = (score > minimum) & (gap > .021) & np.isfinite(raw).all(1)
    order = np.flatnonzero(valid)
    order = order[np.argsort(-(score[order]+np.minimum(.3, gap[order])*.17))]
    key = raw[order, 0]*1.e6+raw[order, 8]
    keep = order[np.unique(key, return_index=True)[1]]
    weight = np.clip(gap[keep]*9., .18, 1.)*np.clip((score[keep]-minimum)*10., .15, 1.)
    return np.c_[raw[keep, :6], weight]


def select_letters(rows, *, minimum=.81):
    if not len(rows):
        return np.empty((0, 7))
    score, gap = rows[:, 7], rows[:, 7]-rows[:, 8]
    eligible = (score > minimum) & (gap > .038) & np.isfinite(rows).all(1)
    strength = np.clip((score-.73)*4., .08, 1.)*np.clip((gap-.015)*7., .14, 1.)
    return np.c_[rows[:, :6], strength][eligible]


def first_light(image, foot):
    """Find the first strong bright edge below the dark skirt, ahead of glare."""
    import cv2
    if not len(foot):
        return np.empty((0, 10))
    u = np.rint(foot[:, 0]).astype(int)
    base = np.rint(foot[:, 1]).astype(int)
    steps = np.arange(-13, 11)
    v = base[:, None]+steps
    bgr = image[v.clip(0, 1079), u[:, None]].astype("f")
    gray = cv2.GaussianBlur(bgr@[.21, .56, .23], (5, 1), .83)
    grad = np.gradient(gray, axis=1)
    peak = (grad[:, 1:-1] > grad[:, :-2]) & (grad[:, 1:-1] >= grad[:, 2:])
    before = bgr[:, :-2, 0]-bgr[:, :-2, 2]
    # A dark panel above the blue band can produce a *second* positive
    # gradient. Ice loses the saturation of the skirt as it gets brighter.
    # Compare colours on either side, without gating on a predicted offset.
    chroma = bgr[:, :, 0]-bgr[:, :, 2]
    after_idx = np.minimum(np.arange(1, len(steps)-1)+4, len(steps)-1)
    prior_idx = np.maximum(np.arange(1, len(steps)-1)-3, 0)
    ice = ((gray[:, after_idx] > 104.) &
           (chroma[:, after_idx]+12. < np.maximum(before, chroma[:, prior_idx])))
    accept = (peak & (grad[:, 1:-1] > 7.) & (before > 30.) &
              (grad[:, 1:-1] > grad.max(1, keepdims=True)*.48) & ice)
    idx = np.flatnonzero(accept.any(axis=1))
    k = 1+np.argmax(accept[idx], axis=1)
    lo, mid, hi = grad[idx, k-1], grad[idx, k], grad[idx, k+1]
    pos = v[idx, k]+np.clip(.5*(hi-lo)/np.maximum(.001, 2*mid-lo-hi), -.6, .6)
    out = foot[idx].copy()
    out[:, -1] += pos-out[:, 1]
    out[:, 1] = pos
    out[:, 7:9] = np.c_[4+idx*0, mid]
    return out


def rail_first_light(images, first, m, edges):
    foot = edges[edges[:, 8] == 1]
    ind = np.searchsorted(foot[:, 0], np.arange(len(m["frame"])+1))
    return _stack([_prefix(i, first_light(images[m["frame"][i]-first], foot[a:b, 1:]))
                   for i, (a, b) in enumerate(zip(ind, ind[1:])) if b > a], 11)


def select_normals(readings, *, low=False, mobile=False, cap=280):
    """Balance contour samples spatially so large logos cannot overwhelm the rails."""
    all_rows = []
    for kind in (1, 2, 3, 4):
        rows = readings[readings[:, 8] == kind]
        if not len(rows):
            continue
        if kind == 3:
            scale = np.clip((rows[:, 9]-12.)/47., .16, 1.15)
            cell = (rows[:, 0].astype(np.int64)*1000000+
                    np.floor(rows[:, 1]/15).astype(int)*1024+np.floor(rows[:, 2]/13).astype(int))
            order = np.argsort(-scale/(1.+(rows[:, 10]/8.)**2))
            keep = order[np.unique(cell[order], return_index=True)[1]]
            group, size = np.unique(rows[keep, 0], return_counts=True)
            scale[keep] *= np.minimum(1., cap/np.repeat(size, size))
            scale *= (.31 if low else (1.5 if mobile else .85))
            rows, weight = rows[keep], scale[keep]
        elif kind == 2:
            weight = np.clip(rows[:, 9]/73., .18, 1.)*(.45 if not low else .72)
        elif kind == 4:
            weight = np.clip(rows[:, 9]/16., .25, 1.)*(.78 if not low else 1.28)
        else:
            weight = np.clip(rows[:, 9]/70., .15, 1.)*(.79 if not low else .27)
        all_rows.append(np.c_[rows[:, :8], weight])
    return _stack(all_rows, 9)


def bundle_inputs(seed, ties, normals, flow, links, controls, letters, *,
                  low=False, mobile=False, extra=None):
    chunks = []
    if len(ties):
        precision = np.clip(1/(1.+(ties[:, 6]/.32)**4), .12, 1.)
        chunks.append(np.c_[ties[:, :6], precision*(.38 if low else .64)])
    if len(controls):
        chunks.append(np.c_[controls[:, :6], controls[:, 6]*(12. if low else 2.)])
    if len(letters):
        chunks.append(np.c_[letters[:, :6], letters[:, 6]*(1.2 if low else .85)])
    if extra is not None:
        chunks.append(extra)
    return dict(seed=seed, points=_stack(chunks, 7),
                normals=select_normals(normals, low=low, mobile=mobile),
                flow=flow, bearing_pairs=links)


def reading_summary(q, points, normals, flow, *, cut_percentiles=(50, 90, 95)):
    def s(a):
        return np.nanpercentile(np.abs(a), cut_percentiles).round(3).tolist() if len(a) else []
    result = {}
    for key, rows in points.items():
        result[key] = s(np.linalg.norm(errors(q, rows), axis=1)) if len(rows) else []
    for key, code in [("foot", 1), ("top", 2), ("print", 3), ("first", 4)]:
        group = normals[normals[:, 8] == code]
        result[key] = s(errors(q, group, normal=True)) if len(group) else []
    if len(flow):
        d = errors(q, flow[:, [0, 1, 2, 5, 6, 7]])
        r = errors(q[1:], flow[:, [0, 3, 4, 5, 6, 7]])
        result["motion"] = s(np.linalg.norm(r-d, axis=1))
    return result


def _projected_mask(image_shape, q, outline, *, depth=None):
    import cv2
    from .rink_optics import apparent_print
    xyz = outline.xyz[outline.print_mask]
    if depth is not None:
        xyz = apparent_print(q, xyz, depth)
    uv = project_optical(q, xyz)
    result = np.zeros(image_shape[:2], np.uint8)
    paths = []
    start = 0
    for name, ix, _ in outline.groups:
        if name != "ice":
            continue
        count = ix.stop-ix.start
        curve = uv[start:start+count]
        start += count
        if np.isfinite(curve).all() and np.max(abs(curve)) < 50000:
            paths.append(np.rint(curve*16.).astype(np.int32))
    if paths:
        cv2.fillPoly(result, paths, 255, lineType=cv2.LINE_AA, shift=4)
    return result


def print_tiles(image, q, mask, outline, *, depth=None, radius=16, width=40, height=52):
    """Fit the full vertical ink profile, including multiple unresolved strokes.

    At grazing incidence a letter can be only a few pixels tall. Vertical
    high-pass filtering attenuates long specular streaks. Keep failed and
    ambiguous maxima for audit. Positive offsets indicate ink below the model.
    """
    import cv2
    from .rink_optics import apparent_print, plane_rays
    target = _projected_mask(image.shape, q, outline, depth=depth)
    spans = np.flatnonzero(target.max(axis=1))
    if len(spans) < 2:
        return np.empty((0, 12))
    pad = radius+22
    lo, hi = max(0, spans[0]-pad), min(len(target), spans[-1]+pad+1)
    if hi-lo <= 2*radius+12:
        return np.empty((0, 12))
    size = (image.shape[1]//4, hi-lo)

    def down(a):
        return cv2.resize(a[lo:hi], size, interpolation=cv2.INTER_AREA).astype("f")

    def hp(a):
        x = cv2.GaussianBlur(a, (5, 7), 1.12, sigmaY=1.33)
        hp = x-cv2.GaussianBlur(x, (1, 39), 0., sigmaY=6.4)
        scale = cv2.GaussianBlur(hp*hp, (9, 31), 3., sigmaY=7.)
        return hp/np.sqrt(scale+22.)

    bgr = down(image)
    measured = hp(255.-(.56*bgr[:, :, 1]+.44*bgr[:, :, 2]))
    template = hp(down(target)*.09)
    valid = down(mask) > 254
    measured *= valid
    dy, dx = np.gradient(template)
    dx *= .25
    selected = []
    for x in range(0, size[0], width):
        xx = slice(x, min(size[0], x+width))
        power = dy[:, xx]**2
        signs = np.flatnonzero((np.max(power, axis=1) > .001) &
                               (np.arange(len(power)) >= radius) &
                               (np.arange(len(power)) < len(power)-radius))
        if not len(signs):
            continue
        for y in range(max(radius, signs[0]-6), signs[-1]+1, height):
            yy = slice(y, min(y+height, len(power)-radius))
            w = power[yy]*valid[yy, xx]
            den = w.sum()
            if den < 5. or den < .63*power[yy].sum():
                continue
            xc = w.sum(0)@np.arange(xx.start, xx.stop)/den*4+1.5
            yc = w.sum(1)@np.arange(yy.start, yy.stop)/den+lo
            slope = np.sum(dx[yy, xx]*dy[yy, xx]*valid[yy, xx])/den
            region = measured[yy.start-radius:yy.stop+radius, xx]
            temp = template[yy, xx]*valid[yy, xx]
            cost = cv2.matchTemplate(region, temp, cv2.TM_CCORR_NORMED)[:, 0]
            i = np.argmax(cost)
            a = cost[i]
            delta, b = 0., 1.
            if 0 < i < 2*radius:
                u, v = cost[i-1], cost[i+1]
                delta = .5*(v-u)/max(1.e-5, 2*a-u-v)
                cost[max(i-4, 0):i+5] = -1
                b = cost.max()
            selected.append([xc, yc, slope, i-radius+delta, a, b, den])
    if not selected:
        return np.empty((0, 12))
    t = np.array(selected)
    xyz = np.c_[plane_rays(q, t[:, :2]), np.zeros(len(t))]
    z0 = np.min(outline.xyz[outline.print_mask, 2])
    xyz[:, 2] = z0
    if depth is not None:
        xyz = apparent_print(q, xyz, depth)
    xyz[:, :2] = plane_rays(q, t[:, :2], xyz[:, 2])
    return np.c_[t[:, 0], t[:, 1]+t[:, 3], xyz, t[:, 2], np.ones(len(t)),
                 np.full(len(t), 5.), t[:, 4:7], t[:, 3]]


def select_tiles(rows, *, minimum=.56, separation=.12):
    score, gap, strength = rows[:, 9], rows[:, 9]-rows[:, 10], rows[:, 11]
    good = ((score > minimum) & (gap > separation) & (strength > 8) &
            (np.abs(rows[:, 6]) < .48) & np.isfinite(rows).all(1))
    weight = score**2*np.minimum(1., gap/.4)*np.minimum(strength/24., 1.)
    return np.c_[rows[:, :8], weight][good]


def board_patches(geometry, references, station_limits, *, contrast=.011, spacing=15):
    """Build temporary panel templates from the current programme, between cuts only."""
    import cv2
    ppm = geometry.ppm
    left, right = np.rint((np.asarray(station_limits)-geometry.origin_s)*ppm).astype(int)
    h = int(np.rint(geometry.height*ppm))
    yy, xx = np.mgrid[:h, left:right]
    xyz = geometry.at(geometry.origin_s+xx.ravel()/ppm, geometry.height-yy.ravel()/ppm)
    rows, tiles = [], []
    r = geometry.size
    for f, image, q, foreground in references:
        uv = project_optical(q, xyz).reshape(h, -1, 2).astype("f")
        g = cv2.cvtColor(cv2.remap(image, uv, None, cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
        mask = cv2.remap(foreground, uv, None, cv2.INTER_NEAREST)
        mask[:18] = mask[-18:] = 0
        mask[:, :r] = mask[:, -r:] = 0
        mask = cv2.erode(mask, np.ones((17, 25), np.uint8))
        pts = cv2.goodFeaturesToTrack(g, 900, contrast, spacing, mask=mask, blockSize=7)
        if pts is None:
            continue
        for u, v in pts[:, 0].astype(int):
            if not (r <= u < g.shape[1]-r and r <= v < h-r):
                continue
            rows.append((f, u+left, v, *uv[v, u]))
            tiles.append(g[v-r:v+r+1, u-r:u+r+1])
    if not rows:
        raise ValueError("No readable temporary lettering")
    order = np.argsort(np.array(rows)[:, 1])
    return np.asarray(rows)[order], np.asarray(tiles)[order]


def cut_epipolar_profiles(q, at, observed, *, tick_ms=40, offsets=None, reference=None):
    """Compare lag hypotheses on the common epipolar bearing at a camera cut.

    All image observations remain on their original timestamps. Short linear
    and nonlinear fits use multiple windows; across-view centre transport is
    approximate on moving rigs. A weakly exciting phase is not a clock anchor.
    """
    from .rink_optics import plane_rays
    if offsets is None:
        offsets = np.arange(-160, 161, 2)
    after = at >= 0
    if not (np.any(after) and np.any(~after)):
        raise ValueError("Need both sides of a cut")
    r = np.flatnonzero(after)[0]
    anchors = np.array([r-1, r])
    center = q[anchors, :3]
    j = anchors[np.argmax(center[:, 2])]
    if reference is None:
        reference = plane_rays(q[j], observed[j, [15, 16], :2], .1).mean(axis=0)
    base = center[1]-center[0]
    base /= np.linalg.norm(base)
    u = np.cross(base, [0., 0., 1.])
    u /= np.linalg.norm(u)
    v = np.cross(base, u)
    groups = [[0, 1, 2, 3, 4], [5, 6], [11, 12], [13, 14], [15, 16], [3, 4]]
    obs = np.concatenate([observed[:, :23], np.stack(
        [np.mean(observed[:, group], axis=1) for group in groups], axis=1)], axis=1)
    heights = np.array([1.3]*5+[1.19]*2+[1.]*4+[.78]*2+[.43]*2+[.1]*8+
                       [1.3, 1.19, .78, .43, .1, 1.3])
    X = np.c_[np.tile(reference, (len(heights), 1)), heights]
    rays = np.array([et.rays(c, p[:, :2]) for c, p in zip(q, obs, strict=True)])
    distances = ((X-q[:, None, :3])*rays).sum(2)/(rays**2).sum(2)
    rays = rays*distances[:, :, None]+(q[:, :3]-center[after.astype(int)])[:, None]
    theta = np.arctan2(rays@v, rays@u)
    angle = np.angle(np.exp(1j*(theta-theta[r-1])))
    span = np.linalg.norm(np.cross(base, np.r_[reference, .8]-center[0]))
    y = angle*span*100.
    curves = []
    index = []
    for window in (3, 4, 5, 6, 8, 11):
        ix = (at >= -window) & (at < window)
        time = at[ix][None]-after[ix][None]*np.asarray(offsets)[:, None]/tick_ms
        for degree in (2, 3):
            basis = time[..., None]**np.arange(degree+1)
            residual = y[ix]-basis@(np.linalg.pinv(basis)@y[ix])
            curves.append(np.sqrt(np.mean(residual**2, axis=1)))
            index.append([window, degree])
    return dict(profiles=np.array(curves), offsets_ms=offsets, windows=np.array(index),
                epipolar_cm=y, observed=obs, reference=reference, baseline_m=span)



def board_edge_readings(image, mask, q, neighbours, lines, color_weights, *, search=20):
    """Read vertical colour transitions at several panel heights.

    The estimator records the appearance in the image, including the shift
    of a saturated edge under motion blur. Do not treat this as geometry
    without compensating or modelling it. Projection is evaluated per row.
    color_weights is an (N,3) array of signed BGR contrasts. Columns returned:
    index, projected uv, horizontal speed, raw u, contrast, MAD, coverage,
    number of consistent rows and projected pixels per vertical metre.
    """
    import cv2
    if len(lines) == 0:
        return np.empty((0, 10))
    uv = project_optical(q, lines)
    ok = np.flatnonzero(np.all((uv > [22, 14]) & (uv < np.array(image.shape[1::-1])-[22, 14]), axis=1))
    if not len(ok):
        return np.empty((0, 10))
    spots = lines[ok, None, :]+np.linspace(-.195, .195, 13)[None, :, None]*[0., 0., 1.]
    p = project_optical(q, spots.reshape(-1, 3)).reshape(len(ok), -1, 2)
    speed = _movement(neighbours, lines[ok])[:, 0]
    radius = int(np.ceil(min(125, search + np.max(abs(speed))*.26))) + 12
    offsets = np.arange(-radius, radius+1, dtype=np.float32)
    mx = (p[:, :, 0, None] + offsets).reshape(-1, len(offsets)).astype("f")
    my = np.broadcast_to(p[:, :, 1, None], (*p.shape[:2], len(offsets))).reshape(mx.shape).astype("f")
    pix = cv2.remap(image, mx, my, cv2.INTER_LINEAR).reshape(len(ok), -1, len(offsets), 3)
    valid = cv2.remap(mask, mx, my, cv2.INTER_NEAREST).reshape(pix.shape[:-1]) > 0
    out = []
    for slot, idx in enumerate(ok):
        scale = abs(p[slot, -1, 1] - p[slot, 0, 1])/.39
        sw = abs(speed[slot])
        if not np.isfinite(scale) or scale < 16:
            continue
        signal = (pix[slot]@color_weights[idx]).astype("f")
        signal = cv2.GaussianBlur(signal, (0, 1), np.clip(.006*scale+.009*sw, 1.2, 3.3))
        d = max(3, int(np.clip(round(scale*.019+.027*sw), 3, 10)))
        delta = signal[:, 2*d:]-signal[:, :-2*d]
        x = offsets[d:-d]
        # A strong edge next to an occluded mark is often the athlete's boot
        # or another letter. Inspect the visibility of the nominal line too.
        good = valid[slot, :, 2*d:] & valid[slot, :, :-2*d] & valid[slot, :, radius:radius+1]
        good &= (abs(x) <= min(search+.26*sw, radius-d-2))
        merit = np.where(good, delta/(1+(x[None]/(14+sw*.26))**2), -1.)
        row = np.arange(len(p[slot]))
        j = np.clip(np.argmax(merit, axis=1), 1, len(x)-2)
        l, y, r = (delta[row, j+k] for k in (-1, 0, 1))
        shift = np.clip(.5*(r-l)/np.maximum(2*y-l-r, 1.e-3), -.75, .75)
        pos = x[j]+shift
        keep = good[row, j] & (y > 10.)
        if np.count_nonzero(keep) < 4:
            continue
        u = np.median(pos[keep])
        mad = np.median(abs(pos[keep]-u))
        usable = keep & (abs(pos-u) <= np.clip(.035*sw+2., 2., 7.))
        if not usable.any():
            continue
        x0, y0 = uv[idx]
        out.append((idx, x0, y0, speed[slot], x0+np.median(pos[usable]), np.median(y[usable]),
                    mad, keep.mean(), usable.sum(), scale))
    return np.asarray(out, float).reshape(-1, 10)


def refit_with_evidence(seed, obs, profile, *, low=False, mobile=False,
                        temporary=None, edge_points=None, contacts=None,
                        centre_prior=None, centre_span=None, centre_sigma=None, centre_bend_mm=None,
                        profile_strength=None, ice_pairs=None,
                        stages=(4.5, 3.2, 2.5, 1.9, 1.6, 1.35, 1.2, 1.2)):
    """Finish a shot using ground-plane textures, signs and fixed controls.

    Vertical profiles replace isolated outline gradients at grazing incidence.
    Only an explicit *inferred* adjacent-view constraint may tie an ice-plane
    contact to a boot pixel. Those rows are (i, u, v, x, y, weight) in the
    current shot, with an extrapolated XY in metres from the adjacent view.
    Pixel precision is lower along the runner. No optical flow bridges a cut.
    """
    q0 = np.array(seed, float)
    if centre_prior is not None:
        q0[:, :3] = centre_prior
    edges = obs["edges"]
    if low:
        edges = edges[edges[:, 8] != 3]
    inputs = bundle_inputs(q0, obs["ties"], edges, obs["flow"], obs["links"],
                           obs["controls"], obs["letters"], low=low, mobile=mobile)
    if low:
        inputs["points"][:len(obs["ties"]), -1] *= .65
    if temporary is not None and len(temporary):
        inputs["points"] = np.vstack([inputs["points"], temporary])
    normal = [inputs["normals"]]
    scale = (53. if low else (1.7 if mobile else 2.5)) if profile_strength is None else profile_strength
    normal.append(np.c_[profile[:, :8], profile[:, 8]*scale])
    if edge_points is not None:
        normal.append(edge_points)
    if contacts is not None and len(contacts):
        c = np.asarray(contacts, float)
        for dx, dy in ((.125, 0.), (0., .4)):
            normal.append(np.column_stack([c[:, :5], np.tile([0., dx, dy], (len(c), 1)),
                                           1.25*c[:, 5]]))
    inputs["normals"] = np.vstack(normal)
    mount = "moving" if mobile else ("locked" if low and centre_span is None else "pivot")
    return et.refine_grid(**inputs, mount=mount, centre_span=centre_span, ice_pairs=ice_pairs,
                          centre_sigma_cm=centre_sigma, centre_bend_mm=centre_bend_mm,
                          stages=stages)


def visible_markers(raw, *, minimum=6, gates=None):
    """Check colour support and motion blur independently of the fit residual.

    Optional per-marker gates are minimum contrast, maximum displacement
    divided by vertical pixels per metre, maximum MAD and image margin.
    A narrow panel boundary may merge with the next glyph during a pan.
    The projected offset is deliberately *not* a validity criterion.
    """
    usable = ((raw[:, 7] < 1.7+.019*abs(raw[:, 4])) &
              (raw[:, 9] >= minimum) & (raw[:, 6] > 18.))
    if gates is not None and len(raw):
        table, width = gates
        contrast, limit, mad, margin = np.asarray(table)[raw[:, 1].astype(int)].T
        usable &= ((raw[:, 6] > contrast) & (abs(raw[:, 4]) < limit*raw[:, 10]) &
                   (raw[:, 7] < mad) & (raw[:, 2] >= margin) & (width-raw[:, 2] >= margin))
    return usable


def marker_normals(raw, xyz, model, *, minimum=6, gates=None):
    """Convert reliable multilevel readings to horizontal line observations.

    Each model row gives the signed appearance offsets (constant, motion, scale)
    and a precision. Treat zero precision as dormant. Do not snap to a detected
    peak and then claim that peak as independent evidence.
    """
    if not len(raw):
        return np.empty((0, 9))
    ind = raw[:, 1].astype(int)
    b, m, s, weight = np.asarray(model)[ind].T
    u = raw[:, 5] - (b + m*abs(raw[:, 4]) + s*raw[:, 10])
    valid = visible_markers(raw, minimum=minimum, gates=gates) & (weight > 0.)
    w = weight/(1.+(raw[:, 7]/2.)**2)
    return np.c_[raw[:, 0], u, raw[:, 3], xyz[ind], np.ones(len(u)), np.zeros(len(u)), w][valid]


def grouped_error(rows, errors_px, count, *, minimum=1):
    """Report exposure medians only where enough separate samples exist."""
    out = np.full(count, np.nan)
    ids = rows[:, 0].astype(int)
    order = np.argsort(ids)
    bounds = np.searchsorted(ids[order], np.arange(count+1))
    for i in np.flatnonzero(np.diff(bounds) >= minimum):
        a, b = bounds[i:i+2]
        ok = errors_px[order[a:b]]
        if np.isfinite(ok).sum() >= minimum:
            out[i] = np.nanmedian(np.abs(ok))
    return out


def camera_evidence(q, readings, profile, *, temporary=None, edge_points=None):
    """Per-exposure same-image residuals, including motion and midpoint tests.

    Positioned observations count as absolute support, flow does not. Motion
    half-step checks compare a physically interpolated camera against midpoints
    of foreground-masked tracks; there is no intervening sensor image.
    """
    from .exposure_camera import interpolate_q16
    n = len(q)
    channels = {}
    raw = {}
    stack = []
    clips = []
    for label, rows, minimum, is_normal in [
            ("fixed", readings["controls"], 1, False),
            ("letter", readings["letters"], 5, False),
            ("match", readings["ties"], 6, False),
            ("name", temporary, 5, False),
            ("marker", edge_points, 1, True),
            ("ink", profile, 3, True),
            *[(tag, readings["edges"][readings["edges"][:, 8] == kind], 5, True)
              for tag, kind in (("skirt", 1), ("top", 2), ("blue", 4), ("outline", 3))]]:
        if rows is None:
            rows = np.empty((0, 9))
        residual = errors(q, rows, normal=is_normal) if len(rows) else np.empty(0)
        value = np.abs(residual) if is_normal or not len(rows) else np.linalg.norm(residual, axis=1)
        raw[label] = value
        channels[label] = grouped_error(rows, value, n, minimum=minimum)
        keep = value <= 6.
        if label != "outline":
            stack.append(rows[keep, :1])
            clips.append(value[keep])
    ii = np.vstack(stack)
    channels["n"] = np.bincount(ii[:, 0].astype(int), minlength=n)
    channels["inlier_median"] = grouped_error(ii, np.concatenate(clips), n)
    pairs = readings["flow"]
    prev = pairs[:, [0, 1, 2, 5, 6, 7]]
    nxt = pairs[:, [0, 3, 4, 5, 6, 7]]
    mid = (prev + nxt)*.5
    inter = interpolate_q16(q[:-1], q[1:], .5)
    if not np.isfinite(inter).all():
        raise ValueError("Non-finite camera in step")
    if len(pairs):
        # The pair has measured 2-D endpoints, not a surveyed world point.
        # Its 3-D reference was back-projected with the linearisation camera.
        # Subtract that starting displacement in both the full and half step.
        start = errors(q, prev)
        raw["flow"] = np.linalg.norm(start - errors(q[1:], nxt), axis=1)
        half = errors(inter, mid)
        raw["seed_half"] = np.linalg.norm(half, axis=1)
        raw["half"] = np.linalg.norm(half - start, axis=1)
    else:
        raw.update(flow=np.empty(0), half=np.empty(0))
    for key in ("flow", "half"):
        channels[key] = grouped_error(pairs, raw[key], n, minimum=6)
    channels["flow_n"] = np.bincount(pairs[:, 0].astype(int), minlength=n)
    return channels, raw


def camera_presentations(frame, pts, reference, tick, shot, centre, delay_ms,
                         counts, error, *, time_base, motion_rate, dissolve=None):
    """Expand unique exposures of one shot to source display frames."""
    frame, pts, reference, tick = (np.asarray(x, np.int64) for x in (frame, pts, reference, tick))
    unique = frame == reference
    ii = np.searchsorted(frame[unique], reference)
    if len(centre) != np.sum(unique) or np.any(ii >= len(centre)) or not np.array_equal(
            frame[unique][ii], reference):
        raise ValueError("Bad source to exposure map")
    strong = counts >= 8
    flags = []
    for i, f in enumerate(frame):
        tags = []
        if not strong[ii[i]]:
            tags.append("weak")
        if dissolve is not None and f <= dissolve:
            tags.append("dissolve")
        if delay_ms:
            tags.append("mobile_delay_estimate")
        if not unique[i]:
            tags.append("repeat")
        flags.append("|".join(tags))
    role = np.where(strong, "matched+propagated", np.where(counts > 0, "flow_or_normal", "walk_only"))
    return dict(frame=frame, pts=pts, exposure_frame=reference, motion_tick=tick,
                shot=np.full(len(frame), shot), weight=np.ones(len(frame)), c=centre[ii],
                delay_ms=np.full(len(frame), delay_ms, dtype=np.int64), n=counts[ii],
                error=error[ii], role=role[ii], flags=np.array(flags),
                time_base=np.array(time_base, np.int64), motion_rate=np.array(motion_rate, np.int64))


def triangulate_patches(views, *, min_view_rows=8, min_count=36, min_gain_px=.35,
                        sigma_m=(.052, .014, .011)):
    """Estimate atlas-point offsets from independent camera groups.

    views yields (view_id, q, readings). Identical atlas positions must denote
    the same template within one stable display state. Do not include text
    spanning a screen change. Each mount keeps a separate error estimate.
    Columns in the result are xyz, offset in metres, n, views, robust pixel
    medians before/after and an acceptance flag. No change to the rink mesh.
    """
    arrays = []
    for i, q, rows in views:
        rows = np.asarray(rows, float)
        if not len(rows):
            continue
        observed = errors(q, rows)
        D = np.stack([errors(q, np.c_[rows[:, :3], rows[:, 3:6]+delta])-observed
                      for delta in np.eye(3)*.001], axis=-1)
        arrays.append(np.c_[rows[:, 3:6], np.full(len(rows), i), observed,
                            D.reshape(-1, 6), rows[:, 6]])
    if not arrays:
        return np.empty((0, 11))
    data = np.vstack(arrays)
    key, groups = np.unique(data[:, :3], axis=0, return_inverse=True)
    order = groups.ravel().argsort()
    result = []
    for pos, ix in zip(key, np.split(order, np.cumsum(np.bincount(groups.ravel()))[:-1])):
        if len(ix) < min_count:
            continue
        sub = data[ix, 3:]
        mount, count = np.unique(sub[:, 0], return_counts=True)
        valid = mount[count >= min_view_rows]
        if len(valid) < 2:
            continue
        a = sub[:, 3:9].reshape(-1, 2, 3)
        b = sub[:, 1:3]
        w0 = np.zeros(len(sub))
        for s in valid:
            chosen = sub[:, 0] == s
            w0[chosen] = sub[chosen, -1]/np.sqrt(chosen.sum())
        w0 *= len(valid)/w0.sum()
        ridge = np.diag((1.7/(np.asarray(sigma_m)*1000))**2)
        offset = np.zeros(3)
        magnitude = lambda u: np.linalg.norm(a@u+b, axis=1)
        initial = magnitude(offset)
        for delta in (10., 6., 4., 3., 2.3, 1.8, 1.6, 1.6, 1.6):
            w = w0/(1+(magnitude(offset)/delta)**2)
            normal = np.einsum("ijk,i,ijl->kl", a, w, a)
            offset = np.linalg.solve(normal+ridge, -np.einsum("ijk,i,ij->k", a, w, b))
        after = magnitude(offset)
        scores = np.array([[np.median(d[sub[:, 0] == s]) for d in (initial, after)]
                           for s in valid])
        accept = (np.median(initial)-np.median(after) >= min_gain_px and
                  np.all(abs(offset) <= 2100*np.asarray(sigma_m)) and
                  np.max(scores[:, 1]-scores[:, 0]) < .48 and
                  np.median(after) < 2.5)
        result.append([*pos, *(offset*.001), len(sub), len(valid),
                       np.median(initial), np.median(after), float(accept)])
    return np.array(result).reshape(-1, 11)


def apply_patch_offsets(rows, fit):
    """Return new rows, keeping measured template UV and quality unchanged."""
    out = np.array(rows, float, copy=True)
    lookup = {tuple(r[:3]): r[3:6] for r in fit if r[-1]}
    if lookup and len(out):
        keys, inv = np.unique(out[:, 3:6], axis=0, return_inverse=True)
        delta = np.array([lookup.get(tuple(row), (0., 0., 0.)) for row in keys])
        out[:, 3:6] += delta[inv.ravel()]
    return out


def strengthen_consensus(q, flow, *, floor_px=.85, gain_limit=24., max_scatter_px=1.3):
    """Rescue coherent flow intervals that were saturated as individual outliers.

    Preserve each original observation and its relative precision. Only promote
    a group when tracks span multiple image bins and agree on the displacement.
    A single mistracked panel or a reflection must not dominate a transition.
    """
    result = np.array(flow, dtype=float, copy=True)
    boosts = np.ones(len(q)-1)
    if not len(flow):
        return result, boosts
    u = flow[:, [0, 1, 2, 5, 6, 7]]
    v = flow[:, [0, 3, 4, 5, 6, 7]]
    residual = errors(q, u)-errors(q[1:], v)
    index = flow[:, 0].astype(int)
    starts = np.cumsum(np.bincount(index))
    for i, ix in enumerate(np.split(index.argsort(), starts[:-1])):
        if len(ix) < 15:
            continue
        center = np.median(residual[ix], axis=0)
        size = np.linalg.norm(center)
        if not np.isfinite(size) or size < .45:
            continue
        dist = np.linalg.norm(residual[ix]-center, axis=1)
        scatter = np.percentile(dist, 65)
        good = ix[dist < max_scatter_px]
        extent = np.ptp(flow[good, 1:3], axis=0) if len(good) else np.zeros(2)
        if scatter > max_scatter_px or max(extent) < 260:
            continue
        scale = min(gain_limit, 1.+(size/floor_px)**2/(1.+(scatter/floor_px)**2))
        result[ix, -1] *= scale
        boosts[i] = scale
    return result, boosts


def measure_ice_pair(first, second, q0, q1, mask0, mask1, scene, *,
                     window=14, search=11, spacing=58, max_points=270):
    """Read ice texture over a camera move, compensating perspective and zoom.

    Return unadjusted pixel pairs with plane height, weight, peak correlation,
    ambiguity margin and offsets. Exclude competitors, captions and boards.
    Sheet of ice is the reference plane outside the known buried prints.
    """
    import cv2
    from .rink_optics import plane_rays
    h, w = mask0.shape
    radius = window+search
    def detail(im):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        g = cv2.GaussianBlur(gray.astype("f"), (5, 5), .8)
        return g-cv2.GaussianBlur(g, (25, 25), 5.)
    a, b = detail(first), detail(second)
    valid0 = cv2.erode((mask0 > 0).astype("uint8"), np.ones((2*window+1,)*2, np.uint8))
    points = cv2.goodFeaturesToTrack(a.clip(-5., 5.), max_points, .001,
                                    spacing, mask=valid0, blockSize=9)
    if points is None:
        return np.empty((0, 10))
    uv = points.reshape(-1, 2).astype(float)
    xyz, ice, _ = _flow_geometry(q0, uv, scene, 0., plane_only=True)
    x, y = xyz[:, :2].T
    ink = ((abs(x) < 6.) & (y > -7.65) & (y < 5.43)) | ((abs(abs(x)-17.2) < 4.8) & (abs(y) < 1.8))
    z = np.where(ink, scene["ice"]["print_z_m"], 0.)
    xyz = np.c_[plane_rays(q0, uv, z=z), z]
    target = project_optical(q1, xyz)
    ok = ice & (uv.min(1) > radius) & (([w,h]-uv).min(1) > radius)
    ok &= np.isfinite(target).all(1) & (target.min(1) > radius) & (([w,h]-target).min(1) > radius)
    uv, z = uv[ok], z[ok]
    if not len(uv):
        return np.empty((0, 10))
    # Warp sparse local patches. Sample the map on a coarse lattice and
    # interpolate within the patch to retain lens curvature when zoom changes.
    u = np.linspace(-radius, radius, 7)
    grid = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    def carry(v, levels):
        return project_optical(q1, np.c_[plane_rays(q0, v, z=levels), levels])
    warped = carry((uv[:,None]+grid).reshape(-1, 2), np.repeat(z, len(grid)))
    warped = warped.reshape(-1, 7, 7, 2).astype("f")
    n = 2*radius+1
    u = np.linspace(0., 6., n)
    x = np.minimum(u.astype(int), 5)
    frac = (u-x).astype("f")[:, None]
    t = warped[:, :, x]*(1.-frac) + warped[:, :, x+1]*frac
    field = t[:, x]*(1.-frac[:, None]) + t[:, x+1]*frac[:, None]
    mapping = np.ascontiguousarray(field.reshape(-1, n, 2))
    piece = cv2.remap(b, mapping, None, cv2.INTER_LINEAR).reshape(-1, n, n)
    good = cv2.remap((mask1 > 0).astype("uint8"), mapping, None, cv2.INTER_NEAREST).reshape(-1, n, n)
    samples = []
    for i, (u, v) in enumerate(uv.astype(int)):
        anchor = a[v-window:v+window+1, u-window:u+window+1]
        if not good[i].all() or anchor.std() < .91:
            continue
        scores = cv2.matchTemplate(piece[i], anchor, cv2.TM_CCOEFF_NORMED)
        _, maximum, _, (ix, iy) = cv2.minMaxLoc(scores)
        if maximum < .48 or min(ix, iy, 2*search-ix, 2*search-iy) < 1:
            continue
        def peak(a, b, c):
            return .5*(c-a)/max(2*b-c-a, .0001)
        dx = ix-search+peak(*scores[iy, ix-1:ix+2])
        dy = iy-search+peak(*scores[iy-1:iy+2, ix])
        scores[max(0,iy-4):iy+5, max(0,ix-4):ix+5] = -1.
        gap = maximum-scores.max()
        wt = np.clip((maximum-.51)*3., 0., 1.)*np.clip((gap-.04)*6., 0., 1.)
        samples.append((u, v, dx, dy, z[i], wt, maximum, gap))
    if not samples:
        return np.empty((0, 10))
    rows = np.asarray(samples)
    return np.c_[rows[:, :2], carry(rows[:, :2]+rows[:, 2:4], rows[:, 4]),
                 rows[:, 4:], rows[:, 2:4]]

