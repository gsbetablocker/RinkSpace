"""Transfer a registered print plane to cameras at grazing incidence.

Observations stay in the original pixel grid. The scale in a small rectified
pattern is shared only for the purpose of matching. The atlas can be built
from other shots or from external artwork registered to the ice.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .rink_optics import plane_rays, project_optical
from .rink_bundle import boundary


def band(g, mask, sig=2.0, large=18.0, lower=5.0):
    """Normalize local contrast without adding sharp edges around missing data."""
    if g.ndim != 2 or g.shape != mask.shape or not 0 < sig < large or lower <= 0:
        raise ValueError("Invalid image, validity mask or filter scales")

    def conv(g, w):
        return cv2.GaussianBlur(g, (0, 0), w)

    w = mask.astype("f")
    a = g.astype("f")
    h = conv(a * w, sig) / np.maximum(0.001, conv(w, sig))
    r = h - conv(h * w, large) / np.maximum(0.001, conv(w, large))
    r = r / np.maximum(
        lower, (conv(r * r * w, large * 1.5) / np.maximum(0.001, conv(w, large * 1.5))) ** 0.5
    )
    return np.clip(r, -3, 3) * w


def robust_uv(A, B, am, bm, src, dst, radius=69, step=3, iters=8):
    """Fit gain, bias and subpixel translation with a symmetric image gradient."""
    if (
        A.shape != am.shape
        or B.shape != bm.shape
        or A.ndim != 2
        or B.ndim != 2
        or src.shape != dst.shape
        or src.shape[1:] != (2,)
        or radius < step
        or step <= 0
        or iters < 1
        or len(src) < 1
    ):
        raise ValueError("Invalid rectified images, seeds or search window")
    grid = np.indices((2 * radius // step + 1,) * 2, dtype="f").reshape(2, -1)[::-1].T * step - radius
    tap = np.exp(-(grid**2).sum(axis=1) / radius**2)
    n = len(src)

    def get(img, centers):
        xy = grid[None] + centers[:, None].astype("f")
        return cv2.remap(img, xy, None, cv2.INTER_LINEAR)

    a = get(A, src)
    wa = get(am, src)
    b0 = dst.copy()
    ma = cv2.Sobel(A, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    mb = cv2.Sobel(A, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    ax = get(ma, src)
    ay = get(mb, src)
    dx = cv2.Sobel(B, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(B, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    gain = np.ones((n, 1), dtype="f")
    bias = gain * 0
    for j in range(iters):
        b = get(B, b0)
        bx = get(dx, b0)
        by = get(dy, b0)
        valid = wa * get(bm, b0)
        residual = gain * b + bias - a
        w = valid * tap / (1 + (residual / (0.27 if j > 2 else 0.55)) ** 2)
        vec = np.stack([0.5 * (ax + gain * bx), 0.5 * (ay + gain * by), b, np.ones_like(b)], axis=1)
        W = vec * w[:, None]
        gram = W @ vec.transpose(0, 2, 1)
        g = W @ residual[:, :, None]
        change = -np.linalg.solve(gram + 0.002 * np.eye(4), g)[:, :, 0]
        change[~np.isfinite(change)] = 0.0
        b0 = b0 + np.clip(change[:, :2], -4.0, 4.0)
        gain = np.clip(gain + change[:, 2:3].astype("f"), 0.45, 1.85)
        bias = np.clip(bias + change[:, 3:4].astype("f"), -0.35, 0.35)
    denom = np.maximum(0.001, np.sqrt((valid * a * a).sum(1) * (valid * b * b).sum(1)))
    ncc = (valid * a * b).sum(1) / denom
    eig = np.linalg.eigvalsh(gram[:, :2, :2])[:, 0]
    support = np.mean(valid, axis=1)
    noise = np.sqrt((w * residual**2).sum(1) / (w.sum(1) + 1e-5))
    return b0, np.c_[ncc, eig, support, noise, gain]


def align_patches(A, B, am, bm, pa, pb, rad=69):
    """Return target positions and NCC, conditioning, support, cycle gap and noise."""
    q, quality = robust_uv(A, B, am, bm, pa, pb, radius=rad)
    p, q2 = robust_uv(B, A, bm, am, pb, pa, radius=rad)
    delta = 0.5 * ((q - pb) - (p - pa))
    closure = np.linalg.norm((q - pb) + (p - pa), axis=1)
    return (
        pb + delta,
        np.c_[np.minimum(quality[:, :3], q2[:, :3]), closure, np.maximum(quality[:, 3], q2[:, 3])],
    )


def pack(c):
    """Use pixel displacements at radius 1000 instead of powers of focal length."""
    f = c[6]
    return np.r_[
        c[:7],
        c[7] * (1000 / f) ** 2 * 1000,
        c[8] * (1000 / f) ** 4 * 1000,
        c[9:11],
        c[12:14] * (1000**2 / f),
    ]


def unpack_camera(v):
    f = v[6]
    return np.r_[
        v[:7],
        v[7] * (f / 1000) ** 2 / 1000,
        v[8] * (f / 1000) ** 4 / 1000,
        v[9:11],
        0.0,
        v[11:13] * (f / 1000**2),
        0.0,
        0.0,
    ]


def low_fit(c0, x, uv, foot, shape, length, sig, foot_sig, prior, strength, maxiter=30,
            *, spatial=None, aspect_sigma=None):
    """Fit a pose, focal, two radial terms, principal point and decentring.

    Fixed anisotropic whitening uses initial rays and atlas scatter. Foot
    normals use the current ray Jacobian, including for numerical derivatives.
    Optional independent 3D anchors supply (xyz, native_uv, whitener); the
    last is a fixed 2x2 inverse Cholesky factor per measurement. With these
    anchors the effective fy/fx - 1 may vary under a zero-centred prior.
    """
    start = pack(c0)
    if (
        x.shape != uv.shape
        or x.shape[1:] != (2,)
        or len(x) < 4
        or foot.shape[1:] != (2,)
        or sig.shape != (len(x),)
        or foot_sig.shape != (len(foot),)
        or strength.shape != prior.shape
        or prior.shape != start.shape
        or not np.isfinite(
            np.r_[start, x.ravel(), uv.ravel(), foot.ravel(), sig, foot_sig, prior, strength]
        ).all()
        or min(np.r_[sig, foot_sig, strength]) <= 0
        or c0[6] <= 0
        or maxiter < 1
    ):
        raise ValueError("Invalid native UV, anchors or transfer priors")
    _, J, _, _ = plane_rays(c0, uv, shape[9], derivatives=True)
    A = np.linalg.inv(J)
    K = np.linalg.inv(
        np.linalg.cholesky(0.4**2 * np.eye(2) + (A @ A.transpose(0, 2, 1)) * sig[:, None, None] ** 2)
    )
    kind = np.zeros(len(foot), int)
    if spatial is not None:
        points, measured, weights = (np.asarray(a, float) for a in spatial)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or measured.shape != (len(points), 2) or weights.shape != (len(points), 2, 2)
                or not all(np.isfinite(a).all() for a in (points, measured, weights))
                or np.any(np.linalg.det(weights) <= 0)):
            raise ValueError("Invalid 3D anchor positions, UV or precision factors")
    if aspect_sigma is not None:
        if spatial is None or not np.isfinite(aspect_sigma) or aspect_sigma <= 0:
            raise ValueError("Aspect estimation needs spatial anchors and a positive prior")
        start = np.r_[start, 0.]

    def camera(v):
        c = unpack_camera(v[:13])
        if aspect_sigma is not None:
            c[14] = v[13] / 1000.
        return c

    def fun(v):
        c = camera(v)
        hit, B, _, _ = plane_rays(c, foot, 0.0, derivatives=True)
        d, n = boundary(hit, shape[:5], length, kind)
        den = np.linalg.norm(np.einsum("ij,ijk->ik", n, B), axis=1)
        delta = project_optical(c, x, shape[9]) - uv
        e = np.einsum("nij,nj->ni", K, delta)
        residual = np.r_[e.ravel(), d / (den * foot_sig), (v[:13] - prior) / strength]
        if spatial is not None:
            diff = project_optical(c, points) - measured
            residual = np.r_[residual, np.einsum("nij,nj->ni", weights, diff).ravel()]
        if aspect_sigma is not None:
            residual = np.r_[residual, v[13] / (1000. * aspect_sigma)]
        return residual

    out = least_squares(fun, start, loss="soft_l1", x_scale="jac", max_nfev=maxiter, ftol=2e-7)
    c = camera(out.x)
    if not np.isfinite(out.cost) or c[2] <= shape[2] or c[6] <= 0 or c[14] <= -1:
        raise ValueError("Unphysical transferred camera")
    return c, out


def refit_transfer(data, out):
    """Replay native per-view measurements with the frozen shared priors."""
    pts, shape, length = data["views"], data["shape"], float(data["length"])
    if (
        pts.ndim != 1
        or pts.dtype.kind not in "iu"
        or len(set(pts)) != len(pts)
        or not length > shape[0] > 2 * shape[1] > 0
    ):
        raise ValueError("Invalid transfer archive")
    cameras, costs, counts = [], [], []
    spatial_count = 0
    has_anchors = "spatial_counts" in data
    if "schema" in data and str(data["schema"]) == "rinkspace.rink_transfer.v2" and not has_anchors:
        raise ValueError("Missing spatial transfer metadata")
    if has_anchors:
        sizes = data["spatial_counts"]
        if (sizes.shape != pts.shape or sizes.dtype.kind not in "iu" or (sizes < 0).any()
                or data["aspect_sigma"].shape != pts.shape):
            raise ValueError("Invalid spatial transfer metadata")
    for i in range(len(pts)):
        x, uv, foot, sig, foot_sig = (data[f"{k}_{i}"] for k in ("xy", "uv", "foot", "sig", "foot_sig"))
        spatial = aspect = None
        if has_anchors and sizes[i]:
            spatial = tuple(data[f"{k}_{i}"] for k in ("xyz", "xyz_uv", "xyz_whitener"))
            if len(spatial[0]) != sizes[i]:
                raise ValueError("Wrong number of 3D anchors")
            spatial_count += len(spatial[0])
            aspect = float(data["aspect_sigma"][i]) or None
        c, fit = low_fit(
            data["initial"][i],
            x,
            uv,
            foot,
            shape,
            length,
            sig,
            foot_sig,
            data["prior"][i],
            data["strength"][i],
            int(data["max_iter"]),
            spatial=spatial,
            aspect_sigma=aspect,
        )
        if not fit.success:
            raise RuntimeError(f"Transfer failed at PTS {pts[i]}: {fit.message}")
        counts.append((len(uv), len(foot)))
        costs.append(fit.cost)
        cameras.append(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez(
            stream,
            views=pts,
            c=cameras,
            shape=shape,
            length=length,
            cost=costs,
            time_base=data["time_base"],
            source_sha256=data["source_sha256"],
        )
    return {
        "out": str(out),
        "poses": len(pts),
        "points": sum(a for a, b in counts),
        "rims": sum(b for a, b in counts),
        "spatial_anchors": spatial_count,
        "cost": float(sum(costs)),
    }
