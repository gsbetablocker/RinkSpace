"""Disentangle horizontal image motion, interior texture and the two sides of a printed frame."""
from __future__ import annotations

import cv2
import numpy as np

from . import ptz_panel_shape as panel
from .ptz_inputs import frames, require


def schedule(g, c, plan, data, cuts):
    """Coverage uses native masks, the working projection and availability of a direct tilt only."""
    if cuts is None or len(c.pts) < 2:
        return None
    idx = data["idx"]
    require(np.array_equal(c.pts[idx], data["pts"]), "changed source PTS")
    q = panel.screen(g, c, panel.path(g, plan["instance"], plan["frame"])[:4], np.arange(len(c.pts)))
    uv = q["uv"]
    # Adjacent-exposure displacement, in pixels per native interval.
    vel = np.gradient(uv.mean(1), axis=0)
    finite = np.isfinite(uv).all((1, 2)) & np.isfinite(vel).all(1)
    corners = np.where(finite[:, None, None], uv, 0.)
    a = np.floor(corners.min(1)-[22, 10]).astype(int)
    b = np.ceil(corners.max(1)+[23, 11]).astype(int)
    ok = (finite & (q["status"] == 0).all(1) & (a >= 0).all(1) & (b <= [1920, 1080]).all(1)
          & (np.ptp(uv, axis=1) >= [48., 100.]).all(1))
    sides = ("qr_left", "qr_right")
    direct = np.isin(idx, cuts.j[np.isin(cuts.part, sides)])
    fast = (abs(vel[idx, 0]) >= 9.) & ok[idx] & direct
    if not fast.any():
        return None
    slow = ok[idx] & (np.linalg.norm(vel[idx], axis=1) <= 5.)
    selected = idx[fast | slow]
    return dict(idx=selected, pts=c.pts[selected], uv=uv[selected], velocity=vel[selected],
                fast=fast[fast | slow], lo=a[selected], hi=b[selected])


def capture(v, c, task):
    """Collect only luma within the predicted rectangle. Reject any overlap with a person or overlay."""
    mask = panel.edges.mask_data(v)
    keep = np.isin(np.arange(len(c.pts)), task["idx"])
    seen, samples = [], {}
    for first, last in panel.edges.intervals(keep):
        for i, planes, gate in frames(v.w, c.pts[first:last]):
            j = first+i
            if not keep[j]:
                continue
            k = len(seen)
            seen.append(j)
            lo, hi = task["lo"][k], task["hi"][k]
            boxes = panel.edges.occlusions(v, c, mask, j, gate)
            if boxes is None or panel.edges.footprint((lo+hi)[None]*.5, (hi-lo)[None]*.5, boxes)[0]:
                continue
            x, y = lo
            r, b = hi
            samples["y"+str(k)] = planes[0][y:b, x:r].copy()
    require(np.array_equal(seen, task["idx"]), "missing native rectangle")
    return samples


def smear(image, velocity):
    """Integrate the two-dimensional translation symmetrically about exposure centre."""
    n = int(np.linalg.norm(velocity)*2)+3
    dx, dy = np.asarray(velocity)[:, None]*((np.arange(n)+.5)/n-.5)
    w, h = int(abs(dx).max())+1, int(abs(dy).max())+1
    kernel = np.zeros((2*h+1, 2*w+1), "f")
    x, y = dx+w, dy+h
    for i in (0, 1):
        for j in (0, 1):
            np.add.at(kernel, (y.astype(int)+j, x.astype(int)+i),
                      (1.-abs(y%1-j))*(1.-abs(x%1-i))/n)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def align(source, observed, quad, margin, side=0):
    """Estimate shear from either the interior or a single edge. Profile out photometric change."""
    left, top = quad[0]
    width, height = quad[1, 0]-left, quad[3, 1]-top
    y, x = np.indices(source.shape, dtype="f")
    ny, nx = (y-top)/height-.5, (x-left)/width-.5
    if side:
        ok = (abs(ny) < .41) & (abs((nx-side*.5)*width) < margin)
    else:
        ok = (abs(ny) < .39) & (abs(nx) < .5-margin/width)
    ok &= (y%2 == 0)
    require(ok.sum() >= 90 and side in (-1, 0, 1), "insufficient printed area")
    xx, yy = x[ok], y[ok]
    px, py = nx[ok]-side*.5, ny[ok]
    z = observed[ok].astype(float)
    gx = cv2.Sobel(source, -1, 1, 0, scale=.125)
    gy = cv2.Sobel(source, -1, 0, 1, scale=.125)
    block = cv2.merge((source, gx, gy))
    p = np.zeros(6)
    for _ in range(14):
        grid = np.c_[xx-p[0]-p[1]*py-p[2]*px, yy-p[3]-p[4]*py-p[5]*px]
        t, gx, gy = cv2.remap(block, grid.astype("f")[:, None], None, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float).T
        M = np.c_[t, t*py, py, np.ones(len(t))]
        gain = np.linalg.lstsq(M, z, rcond=None)[0]
        residual = z-M@gain
        J = -np.c_[gx, gx*py, gx*px, gy, gy*py, gy*px]*np.maximum(gain[0]+gain[1]*py, .5)[:, None]
        B = np.c_[J, M]
        damp = np.diag([2., 5., 60., 10., 20., 120., 1.e-7, 1.e-7, 1.e-7, 1.e-7])
        step = np.linalg.solve(B.T@B+damp, B.T@residual)[:6]
        p += step.clip(-2., 2.)
        if np.max(abs(step)) < .015:
            break
    # Detrend the vertical illumination ramp before checking correlation.
    gradient = M[:, 2:]
    pair = np.c_[t, z]
    u, w = (pair-gradient@np.linalg.lstsq(gradient, pair, rcond=None)[0]).T
    corr = float(u@w/max(1.e-9, np.linalg.norm(u)*np.linalg.norm(w)))
    return p, float(residual.std()), corr, float(gain[0])


def displaced(image, quad, dx, dy, shear):
    y, x = np.indices(image.shape, dtype="f")
    t = (y-quad[0, 1])/(quad[3, 1]-quad[0, 1])-.5
    return cv2.remap(image, (x-dx-t*shear).astype("f"), (y-dy).astype("f"),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def register(cache, ref, index):
    """Choose the integration length from texture only. Independently fit both margin patches."""
    quads = cache["uv"]-cache["lo"][:, None]
    q = quads[index]
    source, observed = (cache["y"+str(k)].astype("f") for k in (ref, index))
    transform = cv2.getPerspectiveTransform(quads[ref].astype("f"), q.astype("f"))
    sharp = cv2.warpPerspective(source, transform, observed.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    velocity = cache["velocity"][index]
    width = q[1, 0]-q[0, 0]
    margin = max(10., .55*abs(velocity[0])+7.)
    if margin > .4*width:
        return
    trials = []
    for fraction in (.5, .65, .8, .95, 1.1):
        tex = smear(sharp, velocity*fraction)
        p, sd, cc, gain = align(tex, observed, q, margin)
        trials.append((sd, fraction, cc, gain, p, tex))
    sd, fraction, cc, gain, p, tex = min(trials, key=lambda x:x[0])
    # The length here is effective blur only. Scaling, reference optics and compression also contribute.
    notes = dict(rms=sd, fraction=fraction, blur=abs(velocity[0])*fraction, texture_cc=cc,
                 gain=gain, x=p[0], y=p[3], texture=p[1])
    probes = [displaced(observed, q, 0., 0., s) for s in (-3., 3.)]
    band = min(margin, .27*width)
    for side, key in ((-1, "left"), (1, "right"), (0, "texture")):
        result, _, score, _ = align(tex, observed, q, band, side) if side else (p, sd, cc, gain)
        test = [align(tex, im, q, band if side else margin, side)[0][1] for im in probes]
        notes[key] = result[1]
        notes[key+"_cc"] = score
        notes[key+"_test"] = float(np.max(abs(np.array(test)-result[1]-[-3., 3.])))
    return notes, displaced(sharp, q, p[0], p[3], 0.), displaced(tex, q, p[0], p[3], 0.)


def replay_peak(image, grid, slope, pitch, sign, allowed):
    """Replay the original five-row gradient detector on an image with no added shear."""
    t = np.arange(-2., 3.)
    x = np.arange(-32., 33.)
    xy = grid[:, None, None, :]+np.c_[slope, np.ones(len(grid))][:, None, None, :]*t[None, :, None, None]
    xy = xy+np.c_[x, x*0.][None, None, :, :]
    raw = cv2.remap(image, xy.reshape(-1, 65, 2).astype("f"), None, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    # Only the detector's finite search and contrast support may use the reference.
    radius = np.clip(80.*pitch+4., 8., 18.)
    raw = np.median(raw.reshape(-1, 5, 65), axis=1)
    return panel.peak(raw, allowed, np.full(len(grid), sign), radius, 1.25, 10.)


def differential(y, x, span, pitch=None):
    """Keep the original support and inlier gate even for synthetic replays."""
    scale = 1. if pitch is None else pitch
    ids = panel.line_fit(y, x, x/scale, 36., 8)
    if ids is not None and np.ptp(y[ids]) >= .65*span:
        return float(panel.tr.slope(y[ids], x[ids], .48*np.ptp(y[ids]))*span)


def blue(cuts, safe, ref, j, ratio):
    """A separate registration of native U minus V. Weak bottom flanks remain unresolved."""
    from .ptz_panel_motion import match
    if not safe[[ref, j]].all() or not .55 < ratio < 1.9:
        return
    values = cuts[[ref, j], :, 0].astype(float)-cuts[[ref, j], :, 1]
    x = np.arange(-32., 33.)
    reference = np.array([np.interp(x/ratio, x, row) for row in values[0]])
    result = match(reference, values[1], 1.)
    if result.trusted() and result.resolved[3:].all() and np.max(abs(result.errors()[2:])) <= 1.:
        return float(result.motion[1]-result.motion[0])


def precision(row, sigma):
    """Discount a suspect gradient without ever creating an absolute pixel from the template."""
    if row.get("status") != "measured":
        return 1., row.get("status", "missing")
    side = row["feature"][3:]
    other = "right" if side == "left" else "left"
    if (row["texture_cc"] < .9 or not .65 <= row["gain"] <= 1.4 or row["texture_test"] > .8
            or row[side+"_cc"] < .9 or row[side+"_test"] > .8):
        return 1., "probe"
    if row.get("repeat_error", np.inf) > sigma:
        return 1., "reference"
    if abs(row["texture_px"]-row["margin_px"]) > sigma:
        return 1., "texture_conflict"
    if row["colour_px"] is not None:
        if abs(row["colour_px"]-row["margin_px"]) > sigma:
            return 1., "colour_conflict"
    elif (row[other+"_cc"] < .9 or row[other+"_test"] > .8 or
          abs(row["opposite_px"]-row["margin_px"]) > sigma):
        return 1., "weak_colour"
    delta = row["raw"]-row["reference_px"]-.5*(row["texture_px"]+row["margin_px"])
    return float(1./(1.+(delta/sigma)**2)), "colour" if row["colour_px"] is not None else "opposite"
