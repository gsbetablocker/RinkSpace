"""Conditional multi-view fit of a rounded rink, its board rims and floor.

Camera vectors [Cx,Cy,Cz,rx,ry,rz,f,k1,k2,cx,cy] use world-to-camera
Rodrigues rotations and radial coefficients in normalized ray coordinates.
The ice plane is z=0. The origin is the centre, and the x-axis is the long
direction. A fixed length provides scale. All residuals use native pixels.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _radial_fold(c, r2):
    """True where radial distance stops increasing anywhere along a ray."""
    k1, k2 = c[7:9]
    at = np.minimum(r2, -3*k1/(10*k2)) if k2 > 0 and k1 < 0 else r2
    return 1 + at*(3*k1 + 5*k2*at) <= 0


def project(camera, xy, z=0.):
    """Return UV or an off-screen sentinel for hidden or folded rays."""
    c = np.asarray(camera)
    x = np.asarray(xy, dtype=float)
    if x.shape[1] == 2:
        x = np.column_stack((x, np.broadcast_to(z, len(x))))
    p = (x-c[:3]) @ Rotation.from_rotvec(c[3:6]).as_matrix().T
    v = p[:, :2]/np.where(p[:, 2:] > 0, p[:, 2:], 1.)
    r2 = (v*v).sum(axis=1)
    uv = c[9:11]+v*(c[6]*(1+r2*(c[7]+c[8]*r2)))[:, None]
    uv[(p[:, 2] <= 0) | _radial_fold(c, r2)] = -1e6
    return uv


def unproject(camera, uv, z=0.):
    c = np.asarray(camera)
    d = (np.asarray(uv, dtype=float)-c[9:11])/c[6]
    rr = np.sum(d*d, axis=1)
    scale = np.ones(len(d))
    for _ in range(8):
        x = rr*scale**2
        f = scale*(1+x*(c[7]+c[8]*x))-1
        # Trial steps may temporarily cross a fold of the distortion model.
        # Damp invalid Newton steps and reject any non-invertible ray.
        step = f/np.maximum(.05, 1+x*(3*c[7]+5*c[8]*x))
        scale -= np.clip(step, -.5*scale, .5*scale)
    x = rr*scale**2
    invalid = _radial_fold(c, x) | (np.abs(scale*(1+x*(c[7]+c[8]*x))-1) > 1.e-8)
    scale[invalid] = np.nan
    ray = np.column_stack((d*scale[:, None], np.ones(len(d)))) @ Rotation.from_rotvec(c[3:6]).as_matrix()
    return c[:2]+ray[:, :2]*((z-c[2])/ray[:, 2])[:, None]


def inverse_jacobian(camera, uv, z=0.):
    uv = np.asarray(uv, float)
    x = unproject(camera, uv, z)
    return np.stack([(unproject(camera, uv+offset, z)-x)*100 for offset in
                     ([.01, 0.], [0., .01])], axis=-1)


def boundary(xy, shape, length, kind):
    """Signed distance and outward unit normal of a rounded rectangle.

    kind 0 is the ice contact, 1 the visible top, 2 the rear top lip.
    shape = width, corner radius, rim height, front and rear horizontal offsets.
    """
    width, radius, _, front, rear = shape
    q = np.abs(xy)-np.array([length, width])*.5+radius
    ext = np.maximum(q, 0.)
    dist = np.linalg.norm(ext, axis=1)
    normal = ext / np.maximum(dist[:, None], 1e-12)
    inside = dist == 0
    normal[inside] = np.eye(2)[np.argmax(q[inside], axis=1)]
    offset = np.take([0., front, rear], kind)
    return dist+np.minimum(np.max(q, axis=1), 0.)-radius-offset, normal*np.sign(xy)


def board_surface(s, z, shape, length, *, offset=0.):
    """Sample the wall above the ice contact, or a parallel contour.

    s measures clockwise metres on the contact from (0, width/2).
    Offset is outward and preserves contact stations, including on arcs.
    """
    width, radius = shape[:2]
    if not length > width > 2*radius > 0:
        raise ValueError("Invalid rink dimensions")
    a, b = length/2-radius, width/2-radius
    quarter = a+b+np.pi*radius/2
    s, z, offset = np.broadcast_arrays(np.asarray(s, float), z, offset)
    t = (s+2*quarter) % (4*quarter)-2*quarter
    u = np.minimum(abs(t), 2*quarter-abs(t))
    angle = np.clip((u-a)/radius, 0., np.pi/2)
    x = np.minimum(u, a)+(radius+offset)*np.sin(angle)
    y = np.minimum(quarter-u, b)+(radius+offset)*np.cos(angle)
    return np.stack([np.where(t < 0, -x, x), np.where(abs(t) > quarter, -y, y), z], axis=-1)


def _metric(c, uv, z, shape, length, kind):
    xy = unproject(c, uv, z)
    _, n = boundary(xy, shape, length, kind)
    ray = inverse_jacobian(c, uv, z)
    return np.maximum(1.e-7, np.linalg.norm((n[:, None] @ ray)[:, 0], axis=1))


def _rig_data(cameras, shape, length, rims, ties):
    """Linearize image noise on the ground plane at the current solution."""
    edges, scale, markers, slots = [], [], [], []
    for c, (uv, kind, sigma) in zip(cameras, rims, strict=True):
        z = np.where(kind == 0, 0., shape[2])
        scale.append(_metric(c, uv, z, shape, length, kind))
        edges.append((uv, kind, sigma))
        markers.append([])
        slots.append([])
    cov = np.zeros((len(ties), 2, 2))
    for i, c in enumerate(cameras):
        for offset in (0, 1):
            ids = np.flatnonzero(ties[:, offset] == i)
            uv = ties[ids, 2+offset*2:4+offset*2]
            j = inverse_jacobian(c, uv)
            cov[ids] += j @ j.transpose(0, 2, 1)
            markers[i].append(uv)
            slots[i].append(ids + offset*len(ties))
    whitening = np.linalg.inv(np.linalg.cholesky(cov))
    return edges, scale, [np.vstack(x) for x in markers], [np.concatenate(x) for x in slots], whitening


def surface_fit(cameras, shape, length, rims, ties, scales, *, initial=None,
                robust_px=1., max_evaluations=55, rounds=2):
    """Robust simultaneous physical fit from UV observations only.

    rims contains (uv, kind, sigma_px) per camera. Rows of ties are
    (camera_index_1, camera_index_2, u1, v1, u2, v2, sigma_px).
    The two ray covariances are summed in the ice plane, eliminating each
    unknown material point locally. Ties on one side of a board are never
    treated as ice points. Independent focal and distortion priors are
    permitted. Zero prior sigma fixes that parameter. Positive finite
    entries also set optimization units. Each round updates the metric.
    """
    ref = np.r_[shape, np.asarray(cameras).ravel()].astype(float)
    scales = np.asarray(scales, float)
    ties = np.asarray(ties, float).reshape(-1, 7)
    if (len(shape) != 5 or np.shape(cameras) != (len(rims), 11)
            or scales.shape != ref.shape or not np.all(np.isfinite(scales))
            or not np.isfinite(ref).all() or not (np.isfinite(length) and length > 0)
            or not (np.isfinite(robust_px) and robust_px > 0)
            or np.any(scales < 0) or not (scales > 0).any() or rounds < 1):
        raise ValueError("Invalid camera, shape or scale array")
    if not np.isfinite(ties).all() or np.any(ties[:, -1] <= 0):
        raise ValueError("Invalid tie measurements")
    ids = ties[:, :2]
    if np.any((ids < 0) | (ids >= len(rims)) | (ids % 1 != 0)) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError("Invalid tie indices")
    rims = [(np.asarray(u, float), np.asarray(k), np.asarray(s, float))
            for u, k, s in rims]
    for uv, kind, sigma in rims:
        if (kind.ndim != 1 or kind.dtype.kind not in 'iu'
                or np.shape(uv) != (len(kind), 2) or np.shape(kind) != np.shape(sigma)
                or np.any(np.asarray(sigma) <= 0) or not np.isfinite(sigma).all()
                or not np.isfinite(uv).all() or not np.isin(kind, [0, 1, 2]).all()):
            raise ValueError("Invalid rim measurements")
    active = np.flatnonzero(scales > 0)
    x = np.zeros(len(active)) if initial is None else (initial-ref)[active]/scales[active]
    def unpack(x):
        state = ref.copy()
        state[active] += scales[active]*x
        return state[:5], state[5:].reshape(-1, 11)
    for _ in range(rounds):
        sh, cams = unpack(x)
        edges, scale, markers, slots, white = _rig_data(cams, sh, length, rims, ties)
        def evaluate(x, jac=False):
            sh, views = unpack(x)
            raw = np.empty((2*len(ties), 2))
            signals = []
            n_edge = sum(len(e[0]) for e in edges)
            if jac:
                J = np.zeros((n_edge+2*len(ties)+len(active), len(active)))
                J[-len(active):] = np.eye(len(active))
            row = 0
            for i, cam in enumerate(views):
                uv, kind, std = edges[i]
                z = (kind != 0)*sh[2]
                xy = unproject(cam, uv, z)
                dist, normal = boundary(xy, sh, length, kind)
                signals.append(dist/scale[i]/std)
                raw[slots[i]] = floor = unproject(cam, markers[i])
                if not jac:
                    continue
                rows = slice(row, row+len(uv))
                row += len(uv)
                for a, col in enumerate(active):
                    if col < 5:
                        alt = sh.copy()
                        alt[col] += 1.e-6
                        u = unproject(cam, uv, (kind != 0)*alt[2]) if col == 2 else xy
                        delta = boundary(u, alt, length, kind)[0]-dist
                        J[rows, a] = delta*(scales[col]*1.e6)/scale[i]/std
                    elif (col-5)//11 == i:
                        alt = cam.copy()
                        step = 1.e-7*scales[col]
                        alt[(col-5)%11] += step
                        delta = unproject(alt, uv, z)-xy
                        J[rows, a] = np.sum(delta*normal, axis=1)*1.e7/scale[i]/std
                        dt = (unproject(alt, markers[i])-floor)*1.e7
                        k = slots[i] % max(1, len(ties))
                        signs = np.where(slots[i] < len(ties), 1., -1.)
                        jt = (white[k] @ dt[:, :, None])[:, :, 0]
                        jt *= (signs/ties[k, 6])[:, None]
                        J[n_edge+2*k, a] = jt[:, 0]
                        J[n_edge+2*k+1, a] = jt[:, 1]
            diff = raw[:len(ties)]-raw[len(ties):]
            delta = (white @ diff[:, :, None])[:, :, 0]/ties[:, 6, None]
            data = np.concatenate([*signals, delta.ravel()])
            # Pseudo-Huber on observation residuals. Keep the priors quadratic.
            v = np.hypot(1., data/robust_px)
            w = np.sqrt(2./(1.+v))
            if jac:
                J[:len(data)] *= (.5*w*(1.+1./v))[:, None]
                return J
            return np.r_[data*w, x]
        result = least_squares(evaluate, x, jac=lambda x: evaluate(x, True),
                               max_nfev=max_evaluations, ftol=1.e-9, x_scale='jac')
        x = result.x
    sh, cams = unpack(x)
    if not (length > sh[0] > 2*sh[1] > 0 and sh[2] > 0
            and np.all(cams[:, 2] > sh[2]) and np.all(cams[:, 6] > 0)):
        raise ValueError("Unphysical solution")
    return sh, cams, result


def residuals(cameras, shape, length, rims, ties):
    """Report unweighted signed rim errors and symmetric two-camera errors."""
    ties = np.asarray(ties, float).reshape(-1, 7)
    edges, scale, markers, slots, white = _rig_data(cameras, shape, length, rims, ties)
    raw = np.empty((2*len(ties), 2))
    signed = []
    for i, (cam, (uv, kind, _)) in enumerate(zip(cameras, edges, strict=True)):
        xy = unproject(cam, uv, (kind != 0)*shape[2])
        signed.append(boundary(xy, shape, length, kind)[0]/scale[i])
        raw[slots[i]] = unproject(cam, markers[i])
    err = raw[:len(ties)]-raw[len(ties):]
    return signed, np.linalg.norm((white @ err[:, :, None])[:, :, 0], axis=1)


def refit_archive(observations, output):
    """Reproduce the full joint adjustment from saved native UV and priors."""
    from pathlib import Path
    from .storage import AssetStore

    out = Path(output).resolve()
    root = AssetStore(Path(__file__).resolve().parents[2]).data.resolve()
    if not out.is_relative_to(root) or out.suffix.lower() != ".npz":
        raise ValueError("Choose a new .npz under the data root")
    if out.exists():
        raise FileExistsError(out)
    with np.load(observations, allow_pickle=False) as data:
        if data["schema"].item() in ("rinkspace.rink_transfer.v1", "rinkspace.rink_transfer.v2"):
            from .rink_transfer import refit_transfer
            return refit_transfer(data, out)
        if data["schema"].item() == "rinkspace.rink_optics.v2":
            from .rink_optics import refit_optical_archive
            return refit_optical_archive(data, out)
        if data["schema"].item() != "rinkspace.rink_bundle.v1":
            raise ValueError("Invalid bundle version")
        views = data["views"]
        if views.dtype.kind not in "iu" or views.ndim != 1 or len(set(views)) != len(views):
            raise ValueError("Expected unique integer reference PTS")
        rims = [tuple(data[f"{field}_{i}"] for field in ("uv", "kind", "sigma"))
                for i in range(len(views))]
        length = float(data["length"])
        ties = data["ties"]
        shape, cameras, fit = surface_fit(
            data["camera_prior"], data["shape_prior"], length, rims, ties,
            data["scales"], initial=data["initial"], rounds=int(data["rounds"]),
            max_evaluations=int(data["max_evaluations"]))
        if not fit.success:
            raise RuntimeError(f"Solver did not converge: {fit.message}")
        edges, errors = residuals(cameras, shape, length, rims, ties)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as stream:
            np.savez(stream, views=views, c=cameras, shape=shape, length=length,
                     time_base=data["time_base"], source_sha256=data["source_sha256"],
                     cost=fit.cost, grad=fit.optimality, converged=fit.success,
                     rim_px=np.concatenate(edges), symmetric_px=errors)
    return {"out": str(out), "poses": len(views), "rims": sum(map(len, edges)),
            "ties": len(ties), "shape": shape.tolist(), "cost": float(fit.cost)}
