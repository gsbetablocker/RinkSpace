"""Native luma integration of two concentric painted contours under image blur."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .ptz_inputs import frames, require, digest
from .ptz_ring_check import conic
from . import ptz_house_edges as edges

INV_ROOT = 1./np.sqrt(2.*np.pi)
# Midpoint integration across the full horizontal extent. Integrate the vertical
# Gaussian exactly between BOTH chords even at a grazing projection.
GRID = (np.arange(160)+.5)/80.-1.
HEIGHT = np.sqrt(1.-GRID**2)


def disk(x, y, shape, bx, by, jac):
    cx, cy, a, b, shear = shape
    dx = (x[:, None]-cx-a*GRID)/bx
    weight = np.exp(-.5*dx**2)*(INV_ROOT*a/(80.*bx))
    mid = cy+shear*GRID[:, None]-y
    high, low = (mid+b*HEIGHT[:, None])/by, (mid-b*HEIGHT[:, None])/by
    chord = ndtr(high)-ndtr(low)
    value = weight@chord
    if not jac:
        return value, None
    gh, gl = [np.exp(-.5*d*d)*(INV_ROOT/by) for d in (high, low)]
    vertical = gh-gl
    da = weight*dx/bx
    return value, (da@chord, weight@vertical,
                   value/a+(da*GRID)@chord, weight@((gh+gl)*HEIGHT[:, None]),
                   weight@(vertical*GRID[:, None]), (weight*(dx**2-1.)/bx)@chord,
                   weight@(low*gl-high*gh))


def blurred(p, x, y, curves, jac=False):
    """Fit outer dimensions, opening, shear, blur and separate lighting and paint gradients."""
    cx, cy, a, b, k = curves[0]
    dx, dy, sx, sy, tilt, opening, bx, by = p[:8]
    u = (x[:, None]-cx)/a
    v = (y[None, :]-cy-k*u)/b
    model = p[8]+p[9]*u+p[10]*v
    slope = p[13]*u+p[14]*v
    if jac:
        J = np.zeros((*model.shape, len(p)))
        J[:, :, 8] = 1.
        J[:, :, 9] = u
        J[:, :, 10] = v
    for i, (xc, yc, rx, ry, shear) in enumerate(curves):
        shape = xc+dx, yc+dy, rx*(1.+sx+i*opening), ry*(1.+sy+i*opening), shear+tilt*rx/a
        f, g = disk(x, y, shape, bx, by, jac)
        sign = 2*i-1
        amp = sign*(p[11+i]+slope)
        model += amp*f
        if jac:
            for h, j, scale in ((0, 0, 1.), (1, 1, 1.), (2, 2, rx), (3, 3, ry),
                                (4, 4, rx/a), (6, 5, 1.), (7, 6, 1.)):
                J[:, :, h] += amp*scale*g[j]
            if i:
                J[:, :, 5] = amp*(rx*g[2]+ry*g[3])
            J[:, :, 11+i] = sign*f
            J[:, :, 13] += sign*f*u
            J[:, :, 14] += sign*f*v
    return J if jac else model


def fit_print(image, boxes, row, small, outer, *, limits=(-.57, .30), gradient=True, origin=(0, 0)):
    """The former fit only provides an address and initial iterate. Retain failures."""
    cx, cy, a, b, k = row[7:12]
    curves = (row[7:12], small)
    h = int(1.5*b+abs(k)+5)
    x = np.arange(max(1, origin[0], int(cx-1.35*a)), min(1919, origin[0]+image.shape[1], int(cx+1.35*a)), max(1, int(a/35)))
    y = np.arange(max(1, origin[1], int(cy-h)), min(1079, origin[1]+image.shape[0], int(cy+h)), max(1, int(b/14)))
    u = (x[:, None]-cx)/a
    v = (y-cy-k*u)/b
    rad = np.hypot(u, v)
    data = image[y-origin[1], x[:, None]-origin[0]].astype(float)
    mask = (data > 106.) & (data < 244.) & (rad < 1.33) & (rad > (.47 if outer else 0.))
    for x0, y0, x1, y1 in boxes:
        mask &= ~((x[:, None] >= x0-2) & (x[:, None] <= x1+2) & (y >= y0-2) & (y <= y1+2))
    if mask.sum() < 160:
        return None
    observed = data[mask]
    dark, light = np.percentile(observed, [22, 78])
    init = np.r_[row[12:14], row[14]/(2*a), row[15]/(2*b), row[16:20],
                 light, 0., 0., row[20], .8*row[20], 0., 0.]
    upper = np.array([max(.24*a, 45.), 15., .18, .21, 11., limits[1], max(60., .19*a), 10.,
                      245., 30., 30., 65., 65., 16., 16.])
    if not gradient:
        upper[13:] = .00001
    lower = -upper
    lower[[5, 6, 7, 8, 11, 12]] = [limits[0], max(.015*a, 1.), .65, 108., 3., .01]
    # A weak smoothness prior only on contrast gradients, in luma units.
    prior = np.zeros((2, 15))
    prior[0, 13] = prior[1, 14] = .65
    def fun(t):
        return np.r_[blurred(t, x, y, curves)[mask]-observed, prior@t]
    def jac(t):
        return np.vstack((blurred(t, x, y, curves, True)[mask], prior))
    fit = least_squares(fun, np.clip(init, lower, upper), jac=jac, bounds=(lower, upper),
                        loss="soft_l1", x_scale="jac", f_scale=2., max_nfev=32, ftol=3.e-5)
    err = np.median(abs(fit.fun[:-2]))
    sigma = np.sqrt(np.maximum(np.diag(np.linalg.pinv(fit.jac.T@fit.jac)), 0.))*max(1., 1.48*err)
    return fit.x, err, sigma, int(fit.success), fit.nfev



def calibration_path(v, root):
    return root/(v.name+"_optics.npz")


def reference(v, raw):
    from pathlib import Path
    return dict(implementation=digest(Path(__file__)), native=digest(v.raw), camera=v.camera_sha,
                mask=v.w["mask_sha256"], source=v.w["source_sha256"], house=v.settings["house"],
                policy=v.settings["policy"], addresses=raw[:, :2].astype(int))


def acquire(v, f, c, raw, root):
    from ..session import ptz_house_fit as fit
    from .ptz_ice_segments import intervals
    if not len(raw):
        return {}
    path = calibration_path(v, root)
    expect = reference(v, raw)
    if path.exists():
        with np.load(path) as z:
            require(all(np.array_equal(z[k], x) for k, x in expect.items()), "stale native print evidence")
            return {k:z[k] for k in ("variable", "uniform", "outer")}
    labels = {p["label"].partition(":")[-1]:k for k,p in enumerate(f.paths.values())
              if p["label"].partition(":")[0] == v.settings["house"]}
    outer = raw[:, 1] == labels["outer"]
    clock = raw[:, 0].astype(int)
    masks = edges.mask_data(v)
    small = np.empty((len(raw), 5))
    for flag, key in ((True, "middle"), (False, "center")):
        keep = np.flatnonzero(outer == flag)
        if not len(keep):
            continue
        xyz = f.exact(f.keys[labels[key]], np.arange(64)/64.)
        q = c.project(f.core, np.repeat(clock[keep], 64), np.tile(xyz, (len(keep), 1)))
        require(not q["status"].any(), "invalid aperture projection")
        small[keep] = np.array([conic(trace) for trace in q["uv"].reshape(-1, 64, 2)])
    result = {k:np.full((len(raw), 33), np.nan) for k in ("variable", "uniform")}
    for a, b in intervals(np.isin(np.arange(len(c.pts)), clock)):
        for h, planes, gate in frames(v.w, c.pts[a:b]):
            j = a+h
            ii = np.flatnonzero(clock == j)
            if not len(ii):
                continue
            boxes = edges.occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            for i in ii:
                for label, records in result.items():
                    res = fit_print(planes[0], boxes, raw[i], small[i], outer[i], gradient=label == "variable")
                    if res is not None:
                        p, mad, sigma, ok, steps = res
                        records[i] = np.r_[p, mad, sigma, ok, steps]
    result["outer"] = outer
    fit.save(path, **expect, **result)
    return result


def calibrate(v, root):
    """Collect and cache only fit statistics. The two fits share every native coordinate."""
    from ..session import ptz_house_fit as fit
    f, c = fit.field(v.w), v.camera()
    f.core.motion_projection_threads = 1
    raw = fit.readings(v, f, c)
    acquire(v, f, c, raw, root)
    return v.name, len(raw)
