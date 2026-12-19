"""Bounded local PTZ updates on a fixed physical camera and fixed material stations."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from . import ptz_motion_recovery as fit
from ..review.ptz_geometry import batches, house_centers
from ..review.ptz_inputs import require


def ice_scale(f, c, a, z, metres, live=None):
    """Local mm per pixel in the ground normal of each measured ice curve.

    A fixed landmark uses the two-component inverse at its measured station.
    For a curve the tangential coordinate is unobserved. Pull back its
    *normal covector* and divide by its norm, rather than inverting a
    guessed 2-D displacement at grazing incidence.
    """
    ice = np.array([p["layer"] == "ice" for p in f.paths.values()]) & ~house_centers(f)
    mask = a["keep"] & ice[a["path"]]
    if live is not None:
        mask &= live[a["frame"]]
    scale = np.full(len(mask), np.nan)
    for i in batches(dict(keep=mask, path=a["path"])):
        xyz, _ = f.at(f.keys[a["path"][i[0]]], z["station"][i])
        proj = c.project(f.core, a["frame"][i], xyz, jac=True)
        require(not proj["status"].any(), "invalid ice station")
        jac = proj["jacobian_xyz"][:, :, :2]
        scale[i] = metres * 1000 / np.linalg.norm(np.einsum("ni,nij->nj", z["normal"][i], jac), axis=1)
        flag = a["fixed"][i]
        if flag.any():
            uv = z["duv"][i[flag]]
            norm = np.linalg.norm(uv, axis=1)
            vec = np.linalg.solve(jac[flag], uv[..., None])[..., 0]
            scale[i[flag]] = metres * 1000 * np.linalg.norm(vec, axis=1) / np.maximum(norm, 1.e-12)
    require(np.isfinite(scale[mask]).all(), "invalid metric scale")
    return scale


def moment_limits(A, error, weight, allowed):
    # A conservative first-order boundary for each baseline SSE. The final
    # test always recomputes the exact projection, including tangent rotation.
    for use in allowed:
        v = np.where(use, weight, 0.)
        if not v.any():
            continue
        derivative = np.asarray(A.T @ (error * v)).ravel()
        d = np.linalg.norm(derivative)
        if d > 1.e-10:
            yield sparse.csr_matrix(derivative[None, :] / d), [-1.e6], [0.]


def long_links(w, c, keep):
    """Independent unseeded two-interval flow for the fit, not the template audit."""
    boxes, stamps = fit.pixels.people(w, c.pts)
    require(np.array_equal(stamps, c.pts), "mismatched motion mask")
    buf, tests = [], []
    lo, hi = np.flatnonzero(keep)[[0, -1]]
    lo = max(lo - 2, 0)
    for i, planes, gate in fit.frames(w, c.pts[lo:hi + 3]):
        j = i + lo
        hide = w["hud"] + ([gate["xy_bounds"]] if gate else [])
        view = fit.background(planes[0], boxes[j], hide)
        if i >= 2:
            rows = fit.links(buf.pop(0), view, [0., 0.])
            tests.extend([j - 2, *r] for r in rows if r[6])
        buf.append(view)
    return np.asarray(tests).reshape(-1, 8)


def metric_system(f, c, mag, live, data):
    """Penalise background drift at a fixed ice query. No body velocity is used."""
    use = np.flatnonzero((live[:-1] | live[1:]) & np.isfinite(data["local_mm"][:-1]))
    if not len(use):
        return sparse.csr_matrix((mag.size, mag.size)), np.zeros(mag.size)
    xyz = data["xyz"][use]
    observed = np.stack((data["local_x"][use], data["local_y"][use]), axis=1)
    shift = c.project(f.core, use + 1, xyz)["uv"] - c.project(f.core, use, xyz)["uv"]
    rows = dict(relative=True, frame=use, xyz=xyz, uv=shift + observed,
                mass=np.ones(len(use)), base=np.zeros(len(use)))
    h, y = sparse.csr_matrix((mag.size, mag.size)), np.zeros(mag.size)
    # Whiten in centimetres, tapering extrapolations and incoherent background.
    for v in data["inv"][use].transpose(1, 0, 2):
        A, e, _ = fit.model.fit.matrix(c, c, f, mag, dict(rows, n=v / 10.))
        wt = 1. / (1. + (data["local_scatter"][use] / 2.) ** 2)
        h += A.T.multiply(wt) @ A
        y += A.T @ (wt * e)
    # Anchor low frequency motion to the absolute material readings when
    # they span both image axes. The location stays fixed on both sides.
    use = np.flatnonzero(live & np.isfinite(data["equivalent_mm"]))
    if len(use):
        absolute = data["uv"][use] + np.stack((data["static_dx"][use], data["static_dy"][use]), axis=1)
        rows = dict(frame=use, xyz=data["xyz"][use], uv=absolute, mass=np.ones(len(use)),
                    base=np.zeros(len(use)))
        wt = .25 / (1. + (data["scatter"][use] / 2.) ** 2)
        for v in data["inv"][use].transpose(1, 0, 2):
            A, e, _ = fit.model.fit.matrix(c, c, f, mag, dict(rows, n=v / 10.))
            h += A.T.multiply(wt) @ A
            y += A.T @ (wt * e)
    return h, y


def tile_limits(f, b, j, p, mag):
    """Keep an upper or lower image region from absorbing the opposite zoom error."""
    r, jac, ok = fit.nav.flow_error(f, b, j, p)
    j, p, r = j[ok], p[ok], r[ok]
    tile = j * 6 + (p[:, 1] >= 540).astype(int) * 3 + (p[:, 0] // 640).astype(int)
    _, bucket = np.unique(tile, return_inverse=True)
    size = np.bincount(bucket)
    energy = np.bincount(bucket, (r * r).sum(axis=1))
    use = (size >= 4) & (energy > size * 4)
    if not use.any():
        return
    A = fit.model.bundle.relative_motion(b, j, p, jac[ok]) @ sparse.diags(1. / mag.ravel())
    aggregate = sparse.csr_matrix((r.ravel(), (np.repeat(bucket, 2), np.arange(r.size))),
                                  shape=(len(size), r.size))
    M = (aggregate @ A)[use]
    yield M, np.full(M.shape[0], -1.e7), np.zeros(M.shape[0])


def motion_limits(f, c, i, uv, mag, minimum):
    """Keep the inner half of tracked points inside their passing median band."""
    r, jac, ok = fit.nav.flow_error(f, c, i, uv)
    i, uv, r = i[ok], uv[ok], r[ok]
    norms = np.linalg.norm(r, axis=1)
    ids, caps = [], []
    for tick in np.unique(i):
        rows = np.flatnonzero(i == tick)
        if len(rows) < minimum:
            continue
        median = np.median(norms[rows])
        if median >= 3.:
            continue
        keep = rows[np.argsort(norms[rows])[:len(rows) // 2 + 1]]
        ids.extend(keep)
        caps.extend([1.48 if median < 1.5 else 2.97] * len(keep))
    if not ids:
        return
    A = fit.model.bundle.relative_motion(c, i[ids], uv[ids], jac[ok][ids]) @ sparse.diags(1. / mag.ravel())
    cap = np.asarray(caps) * np.cos(np.pi / 12)
    for angle in np.arange(6) * np.pi / 6:
        x, y = np.cos(angle), np.sin(angle)
        e = r[ids] @ [x, y]
        yield x * A[0::2] + y * A[1::2], -cap - e, cap - e


def propose(w, k, f, c, a, z, tr, live, *, radius, smooth, lock=(), axes=(True, True, True),
            weight=1., lag_weight=0., columns=False, cap=12., tiles=False, metric=0., guard=False,
            damping=0.):
    """All active raw rows enter the cost. Only spline controls can move."""
    b, mag, _ = fit.model.chart(c, fine=True)
    times = b.first + np.arange(len(b.ctrl)) * b.dt
    dt = c.time[1] - c.time[0]
    support = np.clip(np.rint((times - c.time[0]) / dt).astype(int), 0, len(live) - 1)
    allowed = live[support].copy()
    for stamp in lock:
        hit = np.flatnonzero(c.pts == stamp)
        require(len(hit) == 1, "unknown risk address")
        allowed &= abs(times - c.time[hit[0]]) > 2 * b.dt + abs(c.rig[37]) / 2 + 1.e-9
    free = (allowed[:, None] & np.array(axes)[None, :]).ravel()
    keep = maximum_filter1d(live, 5)
    idx, uv = fit.consensus(tr)
    old, raw, _ = fit.nav.shot_flow(w, k, c)
    H = sparse.eye(mag.size, format="csr") * 0.0005
    g = np.zeros(mag.size)
    limits = list(fit.model.trajectory_limits(c, b, mag))
    for j, p, rate in ((idx, uv, 1.), (old, raw, .14)):
        take = keep[j] | keep[j + 1]
        if guard:
            limits.extend(motion_limits(f, b, j[take], p[take], mag, 8 if rate < 1. else 12))
        # Never force camera rotation to follow an extrapolated near-board range.
        _, _, ok, kind = fit.nav.flow_error(f, c, j[take], p[take], classify=True)
        use = np.flatnonzero(take)[ok & (kind != 2)]
        h, y = fit.motion_equations(f, b, b, mag, j[use], p[use], np.full(len(c.pts) - 1, rate))
        H += h
        g += y
    if metric:
        h, y = metric_system(f, b, mag, keep, tr["metric"])
        H += metric * h
        g += metric * y
    if lag_weight:
        for parity in (0, 1):
            b2 = replace(b, time=b.time[parity::2], pts=b.pts[parity::2])
            lag = tr["lag"]
            group = lag[(lag[:, 0] % 2) == parity]
            j, p = group[:, 0].astype(int) // 2, group[:, 1:]
            if not len(j):
                continue
            _, _, ok, kind = fit.nav.flow_error(f, b2, j, p, classify=True)
            use = ok & (kind != 2)
            if tiles and use.any():
                limits.extend(tile_limits(f, b2, j[use], p[use], mag))
            h, y = fit.motion_equations(f, b2, b2, mag, j[use], p[use], np.full(len(b2.pts) - 1, lag_weight))
            H += h
            g += y
    rows, ids = fit.anchor_rows(f, a, z, keep)
    if len(ids):
        A, r, mass = fit.model.fit.matrix(b, b, f, mag, rows)
        scale = ice_scale(f, c, a, z, w["metres"], keep)[ids]
        ice = np.isfinite(scale)
        regular = ~house_centers(f)[a["path"][ids]]
        good = abs(z["err"][ids]) < 4.
        alpha = weight * (.012 * good + .08 * mass + .006 * ice) * regular
        alpha *= 1. + np.minimum(1., np.nan_to_num(scale / 40.) ** 2)
        if guard:
            alpha += (.08 * good + .04) * regular
        H += A.T.multiply(alpha) @ A
        g += A.T @ (alpha * r)
        limits.extend(fit.original_limits(A, r, ids, a["fixed"][ids], abs(z["err"][ids]), radius))
        limits.extend(moment_limits(A, r, np.ones_like(r), [good, np.ones_like(good)]))
        limits.extend(moment_limits(A, r, np.nan_to_num(scale / 30.) ** 2, [ice]))
    if columns:
        limits.extend(fit.station_limits(w, k, f, a, c, b, mag, keep))
    D = fit.nav.difference(len(times))
    DD = fit.nav.difference(len(times) - 1) @ D
    H += smooth * (DD.T @ DD) + .003 * (D.T @ D)
    if damping:
        H += sparse.diags(np.tile([0., damping, damping], len(times)))
    limits.append((sparse.eye(mag.size, format="csr"), np.full(mag.size, -cap), np.full(mag.size, cap)))
    delta = fit.model.constrained(H, g, limits, free)
    return replace(b, ctrl=b.ctrl + delta.reshape(-1, 3) / mag)
