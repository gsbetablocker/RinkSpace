"""Separate two intersecting ice markings using directly observed half-contrast edges."""
from __future__ import annotations

import cv2
import numpy as np

from .ptz_stripe_tracks import CENTRE, HALO, OFFSETS
from .ptz_inputs import require
from .ptz_continuity import apply, compact, consistent, geometry, sustained, temporal_component


def read_centres(a):
    """Locate a local minimum with a measurable shoulder on each side in this exposure."""
    y = a["raw"][..., :3, :].astype(np.float32).mean(-2)
    z = cv2.GaussianBlur(y.reshape(-1, 49), (5, 1), 1.1).reshape(y.shape)
    # A sloping background contributes to neither side of the minimum.
    x = np.arange(-24, 25, dtype=np.float32)
    drift = (z[..., 35:39].mean(-1)-z[..., 10:14].mean(-1))/25.
    z = z-drift[..., None]*x
    profile = z.reshape(-1, 49)
    r = np.arange(len(profile))
    # Find the most prominent trough, allowing competing shapes outside the expected centre.
    kernel = np.ones((1, 11), np.uint8)
    left = cv2.dilate(profile, kernel, anchor=(10, 0))
    right = cv2.dilate(profile, kernel, anchor=(0, 0))
    signal = np.minimum(left, right)-profile
    k = np.argmax(signal[:, 12:-12], axis=1)+12
    low = profile[r, k]
    strength = signal[r, k]
    edges = []
    for direction, side in ((-1, left), (1, right)):
        limit = .5*(low+side[r, k])
        trials = k[:, None]+direction*np.arange(1, 11)
        at = trials[r, (profile[r[:, None], trials] >= limit[:, None]).argmax(1)]
        start = profile[r, at-direction]
        sub = np.clip((limit-start)/np.maximum(profile[r, at]-start, 1.e-6), 0., 1.)
        edges.append(at+direction*(sub-1.)-24.)
    centre = (edges[0]+edges[1])*.5
    width = edges[1]-edges[0]
    rival = np.max(np.where(abs(x[None, :]+24-k[:, None]) >= 9, signal, 0), axis=1)
    valid = ((width >= 2.3) & (width <= 12.) & (abs(centre) <= 6.) & (strength >= 1.45)
             & (abs(centre+24-k) <= 2.4) & (rival <= strength*.92))
    shape = y.shape[:-1]
    return dict(centre=centre.reshape(shape), width=width.reshape(shape), contrast=strength.reshape(shape),
                rival=rival.reshape(shape), direct=valid.reshape(shape) & a["safe"])


def outside(a):
    # Remove the central overlap before fitting any direction.
    normal = a["normal"][:, :, CENTRE]
    other = np.arange(len(normal)) ^ 1
    pos = a["base"][:, :, CENTRE]
    delta = a["base"]-pos[other, :, None]
    distance = np.abs(np.sum(delta*normal[other, :, None], -1))
    return (distance >= 12.) & (np.abs(OFFSETS) >= 50.) & (np.abs(OFFSETS) <= 340.)


def carrier_centres(a):
    """Choose the scale from the remote arms only. Central blobs cannot set the width."""
    m = read_centres(a)
    off, amplitude, width = np.moveaxis(a["score"][..., :3], -1, 0)
    strong = a["strong"] & a["safe"] & (abs(off) <= 6.) & (amplitude >= 7.)
    far = strong & outside(a)
    wide = far & (width > 12.)
    broad = ((2*wide.sum(-1) > far.sum(-1)) & ((wide & (OFFSETS < 0)).sum(-1) >= 4)
             & ((wide & (OFFSETS > 0)).sum(-1) >= 4))
    broad &= broad.sum(1, keepdims=True) >= 3
    # Use the original three-profile two-edge measurement with 15 px shoulders.
    # It requires directly visible shoulders, consistent widths and no competing trough.
    m["centre"][broad] = off[broad]
    m["width"][broad] = width[broad]
    m["contrast"][broad] = amplitude[broad]
    m["direct"][broad] = (strong & (width >= 9.) & (width < 23.))[broad]
    m["broad"] = broad
    return m


def persistent(a, m):
    valid = m["direct"] & outside(a)
    centre = m["centre"]
    ok = np.zeros_like(valid)
    for i in range(valid.shape[1]):
        similar = (abs(centre-centre[:, i:i+1]) <= 1.65) & (abs(m["width"]-m["width"][:, i:i+1]) <= 2.5)
        ok[:, i] = (valid & similar).sum(1) >= 3
    return valid & ok


def endpoints(x, y):
    """Small-slope least squares in pixel coordinates centred on the nomination."""
    dx = x-x.mean()
    slope = (dx@y)/(dx@dx)
    return np.array([slope, y.mean()-slope*x.mean()])


def fit_arms(x, y, width):
    """Opposite-side consensus and disjoint, interleaved checks of the fitted line."""
    neg = x < 0.
    i, j = np.flatnonzero(neg), np.flatnonzero(~neg)
    if min(len(i), len(j)) < 4 or len(x) < 10:
        return None
    slope = ((y[i, None]-y[j])/(x[i, None]-x[j])).ravel()
    bias = np.repeat(y[i], len(j))-slope*np.repeat(x[i], len(j))
    ok = (abs(slope) < .025) & (abs(bias) <= 6.)
    if not ok.any():
        return None
    r = abs(slope[ok, None]*x+bias[ok, None]-y)
    good = r <= 1.45
    balance = np.minimum(good[:, i].sum(1), good[:, j].sum(1))
    score = np.maximum(0., 1.-(r/1.45)**2).sum(1)+balance
    inside = good[score.argmax()]
    for _ in range(2):
        if min(inside[i].sum(), inside[j].sum()) < 4:
            return None
        a, b = endpoints(x[inside], y[inside])
        inside = abs(y-a*x-b) <= 1.45
    left, right = i[inside[i]], j[inside[j]]
    if (min(len(left), len(right)) < 4 or inside.sum() < max(10, .64*len(x))
            or min(np.ptp(x[left]), np.ptp(x[right])) < 40. or min(-x[left].min(), x[right].max()) < 115.
            or abs(np.median(width[left])-np.median(width[right])) > 2.5):
        return None
    split = [np.r_[left[k::2], right[k::2]] for k in range(2)]
    coef = np.stack([endpoints(x[s], y[s]) for s in (inside, *split)])
    a, b = coef[0]
    rms = np.sqrt(np.mean((y[inside]-a*x[inside]-b)**2))
    if (rms > 1.05 or abs(a) > .025 or abs(b) > 6. or abs(coef[1, 1]-coef[2, 1]) > 1.5):
        return None
    return inside, coef, rms


def tangent(normal):
    return normal[..., ::-1]*[1., -1.]


def lines(a, m):
    support = persistent(a, m)
    base, n = a["base"][:, :, CENTRE], a["normal"][:, :, CENTRE]
    point = a["base"]+a["normal"]*m["centre"][..., None]
    normals = np.full(base.shape[:2]+(3, 2), np.nan)
    bias = np.full(normals.shape[:-1], np.nan)
    used = np.zeros_like(support)
    rms = np.full(bias.shape[:2], np.nan)
    width = rms.copy()
    reach = rms.copy()
    for i, h in zip(*np.nonzero((support.sum(2) >= 10) & a["projected"][:, :, CENTRE])):
        take = np.flatnonzero(support[i, h])
        delta = point[i, h, take]-base[i, h]
        normal = n[i, h]
        x, y = delta@tangent(normal), delta@normal
        fit = fit_arms(x, y, m["width"][i, h, take])
        if fit is None:
            continue
        inside, coeff, rms[i, h] = fit
        reach[i, h] = min(-x[inside].min(), x[inside].max())
        used[i, h, take[inside]] = True
        width[i, h] = np.median(m["width"][i, h, take[inside]])
        slope, shift = coeff.T
        norm = np.hypot(1., slope)
        normals[i, h] = (normal-slope[:, None]*tangent(normal))/norm[:, None]
        bias[i, h] = shift/norm
    return dict(support=support, point=point, normals=normals, bias=bias, used=used,
                rms=rms, width=width, reach=reach, contrast=m["contrast"], direct=m["direct"], breadth=m["width"])


def intersection(n, b):
    det = n[0, 0]*n[1, 1]-n[0, 1]*n[1, 0]
    if not np.isfinite(det) or abs(det) < .08:
        return None
    return np.linalg.solve(n, b)


def check_order(a, xy, state):
    """Check different crossings of the same stripe at common native exposures only."""
    comparisons = np.zeros(state.shape, int)
    invalid = np.zeros_like(comparisons, bool)
    for i, h in zip(*np.nonzero(state == "four_arms")):
        same = ((a["times"][::2] == a["times"][2*i, h]) & (state == "four_arms")
                & (a["path"][::2, None] == a["path"][2*i]) & (a["path"][1::2, None] != a["path"][2*i+1]))
        for j, k in zip(*np.nonzero(same)):
            axis = tangent(a["normal"][2*i, h, CENTRE])
            expected = a["base"][2*j, k, CENTRE]-a["base"][2*i, h, CENTRE]
            actual = xy[j, k]-xy[i, h]
            comparisons[i, h] += 1
            if (expected@axis)*(actual@axis) <= 0.:
                invalid[i, h] = True
    state[invalid] = "swapped"
    return comparisons


def crossings(a):
    m = carrier_centres(a)
    z = lines(a, m)
    z["broad"] = m["broad"]
    pos = a["base"][:, :, CENTRE]
    normal = a["normal"][:, :, CENTRE]
    valid = np.isfinite(z["rms"])
    shape = valid[::2].shape
    xy = np.full(shape+(2,), np.nan)
    split = np.full(shape, np.nan)
    centre = xy.copy()
    state = np.full(shape, "missing_both", "U24")
    state[valid[::2]] = "missing_cross"
    state[valid[1::2]] = "missing_stripe"
    for g, h in zip(*np.nonzero(valid[::2] & valid[1::2])):
        pair = slice(2*g, 2*g+2)
        base = pos[pair, h]
        n = z["normals"][pair, h]
        b = z["bias"][pair, h]
        # Relative to the first station, also for both displaced controls.
        ref = normal[pair, h]
        nominal = intersection(ref, np.sum((base-base[0])*ref, 1))
        result = [intersection(nn, bb+np.sum((base-base[0])*nn, 1))
                  for nn, bb in zip(n.transpose(1, 0, 2), b.T)]
        if nominal is None or any(r is None for r in result):
            state[g, h] = "shallow_angle"
            continue
        centre[g, h] = base[0]+nominal
        xy[g, h] = base[0]+result[0]
        split[g, h] = np.linalg.norm(result[1]-result[2])
        state[g, h] = "four_arms"
        if split[g, h] > 6. or np.linalg.norm(result[0]-nominal) > 18.:
            state[g, h] = "unstable_position"
            continue
        for k in (0, 1):
            i = 2*g+k
            pts = z["point"][i, h, z["used"][i, h]]
            far = (pts-xy[g, h])@n[1-k, 0]
            if min((far < -8.).sum(), (far > 8.).sum()) < 4:
                state[g, h] = "overlap"
    compared = check_order(a, xy, state)
    delta = xy-centre
    nearby = np.linalg.norm(delta-delta[:, HALO:HALO+1], axis=2) <= 5.
    common = (z["used"] & z["used"][:, HALO:HALO+1]).sum(2) >= 6
    time = (state == "four_arms") & nearby & common[::2] & common[1::2]
    track = np.stack([temporal_component(row) for row in time])
    accepted = np.array([sustained(row) for row in track])
    return dict(z, compared=compared, xy=xy, split=split, cross_state=state, cross_track=track, accepted=accepted)

def grid_slice(a, indices):
    return {k:a[k][indices] for k in ("base", "normal", "raw", "projected", "safe", "times",
                                      "path", "live", "color", "score", "uv", "strong", "s", "row")}


def band_test(delta, normals, across, widths, ref_width, direct):
    """Both half-contrast edges must follow one and the same line through the entire junction."""
    offset = np.sum(delta*normals[..., None, :], -1)
    half = (widths-ref_width[..., None])*.5
    # Compare against the other direction with a free intercept, including when the
    # other stripe is not measurable. Recentring makes this test insensitive to PTZ translation.
    competing = np.sum(delta*across[..., None, :], -1)
    alternate = competing.std(-1)
    rms = np.sqrt(np.mean(offset**2, -1))
    edge = (abs(offset)+abs(half)).max(-1)
    clear = (direct.all(-1) & (edge <= 1.6) & (abs(half).max(-1) <= .9)
             & (abs(offset).max(-1) <= 1.2) & (rms <= .8)
             & (alternate >= 3.) & (alternate >= 4.*rms))
    return clear, edge, rms, alternate


def near_band(a, z):
    p, q = slice(0, None, 2), slice(1, None, 2)
    site = slice(CENTRE-4, CENTRE+5)
    near = z["point"][p, :, site]-a["base"][p, :, CENTRE, None]
    n = z["normals"][p, :, 0]
    delta = near-n[:, :, None]*z["bias"][p, :, 0, None, None]
    direct = z["direct"][p, :, site] & (z["contrast"][p, :, site] >= 4.)
    clear, edge, rms, alt = band_test(delta, n, a["normal"][q, :, CENTRE], z["breadth"][p, :, site],
                                      z["width"][p], direct)
    # Do not bypass a second visible line or a failed four-arm fit.
    isolated = ~np.isfinite(z["rms"][q]).any(1)
    shared = (z["used"][p] & z["used"][p, HALO:HALO+1]).sum(2) >= 6
    return dict(band=clear & isolated[:, None] & shared, edge_error=edge, band_rms=rms,
                other_rms=alt, isolated=isolated)


def observe(a, pixel, red, ordered):
    """Image-only decision. Displaced negative controls follow the same procedure."""
    g = a["group"]
    p, q = 2*g, 2*g+1
    start = 2*len(a["cases"])
    b, raw = grid_slice(a, slice(start)), grid_slice(a, slice(start, None))
    z = crossings(b)
    z.update(near_band(b, z))
    corr, local, _, _ = consistent(raw)
    xy = raw["uv"][:, :, CENTRE].copy()
    xy[:, HALO] = pixel+a["offset"]*raw["normal"][:, HALO, CENTRE]
    shift = np.linalg.norm(raw["uv"][:, HALO, CENTRE]-xy[:, HALO], axis=1)
    def distance(i):
        return abs(np.sum((xy-b["base"][i, :, CENTRE])*z["normals"][i, :, 0], -1)-z["bias"][i, :, 0])
    stripe, other = distance(p), distance(q)
    near = read_centres(dict(raw=raw["raw"][:, :, CENTRE], safe=raw["safe"][:, :, CENTRE]))
    point = raw["base"][:, :, CENTRE]+raw["normal"][:, :, CENTRE]*near["centre"][..., None]
    centre = np.linalg.norm(point-xy, axis=2)
    match = (local & near["direct"] & (near["contrast"] >= 5.) & (centre <= 1.)
             & (abs(near["width"]-z["width"][p]) <= 1.8) & (stripe <= 1.))
    apart = ((other >= z["width"][q]*.5+1.) & (other-stripe >= 2.5))
    resolved = z["cross_track"][g] & z["accepted"][g, None] & apart
    good = match & (resolved | z["band"][g])
    tr = np.stack([temporal_component(row) for row in good])
    stable = np.array([sustained(row, 7) for row in tr])
    verdict = np.full(len(g), "stripe", "U32")
    far_colour = b["color"][..., 1]-b["color"][..., 0]
    tint = np.full(len(g), np.nan)
    hue = np.zeros(len(g), bool)
    for n, k in enumerate(g):
        i = p[n]
        now = n, HALO
        use = z["used"][i] & tr[n, :, None]
        if use.any():
            tint[n] = np.median(far_colour[i][use])
        hue[n] = tint[n] >= .8 if red[n] else tint[n] <= -.35
        opposite = tint[n] < -.25 if red[n] else tint[n] > .25
        if not raw["safe"][n, HALO, CENTRE]:
            verdict[n] = "masked"
        elif not np.isfinite(stripe[now]):
            verdict[n] = "missing_stripe"
        elif stripe[now] > 1.:
            verdict[n] = "off_centre"
        elif not z["isolated"][k] and not z["accepted"][k]:
            verdict[n] = "unstable_cross"
        elif z["accepted"][k] and not apart[now]:
            verdict[n] = "merged"
        elif z["isolated"][k] and not z["band"][k, HALO]:
            verdict[n] = "unclear_edges"
        elif not match[now] or shift[n] > 1.75 or raw["score"][n, HALO, CENTRE, 1] < 6.:
            verdict[n] = "missing_centre"
        elif not stable[n]:
            verdict[n] = "weak_time"
        elif opposite or not (hue[n] or ordered[n]):
            verdict[n] = "colour_or_order"
    return dict(z, verdict=verdict, raw_shift=shift, stable=stable, tracks=tr, tint=tint, hue=hue,
                correlation=corr[:, :, CENTRE], local=local, centre=centre, near_width=near["width"],
                stripe_distance=stripe, other_distance=other, band_match=match, apart=apart,
                both=np.isfinite(stripe[:, HALO]), actual=z["used"][p], group=g, cases=a["cases"])


def for_replay(a, src, j, z):
    """Feed only measured stripe centres to the existing spatial deduplication and replay."""
    p = 2*z["group"]
    raw = slice(2*len(z["cases"]), None)
    strong = a["strong"][p] & (np.linalg.norm(a["uv"][p]-z["point"][p], axis=3) <= 1.)
    data = dict(positions=j, times=a["times"][p], path=a["path"][p], strong=strong,
                uv=z["point"][p], s=a["s"][p])
    data["uv"][:, :, CENTRE] = a["uv"][raw, :, CENTRE]
    data["s"][:, CENTRE] = a["s"][raw, CENTRE]
    data["strong"][:, :, CENTRE] = a["strong"][raw, :, CENTRE]
    # No new arc readings were sampled for this diagnostic.
    empty = np.empty(0, int)
    source = dict(src, arc_indices=empty, frame=empty, path=empty, uv=np.empty((0, 2)),
                  station=np.empty(0), strong=np.empty(0, bool))
    return compact(data, source, z)


def assess(shot, e, previous, prior, j, src, u, a, red):
    z = {k:prior[k][j].copy() for k in ("ids", "row", "frame", "pts", "pid", "rival", "station",
         "nearest_measured", "original_gap", "alternative_gap", "circle_gap", "old_station", "arc_confirmed",
         "arc_count", "local_arc", "ordered", "manual", "auto", "lineage", "bounded")}
    k, g = z["ids"], a["group"]
    raw = slice(2*len(a["cases"]), None)
    require(float(a["offset"]) == 0. and np.array_equal(a["pts"], shot.c.pts)
            and np.array_equal(a["row"][raw], z["row"]) and np.array_equal(a["path"][raw], z["rival"])
            and np.array_equal(a["times"][raw, HALO], z["frame"])
            and np.array_equal(a["times"][raw], a["times"][2*g])
            and np.array_equal(a["cases"][g, 0], z["pts"]) and np.array_equal(a["cases"][g, 1], z["rival"])
            and np.array_equal(a["cases"][:, 1:].ravel(), a["path"][:raw.start])
            and np.array_equal(z["pid"], u["path"][k]) and np.array_equal(src["ids"][j], k)
            and u["temporal"][k].all() and z["auto"].all() and z["lineage"].all()
            and not z["manual"].any() and not z["bounded"].any(), "grid input mismatch")
    pixel = u["original"][k]
    ok = geometry(shot, previous, src, z, pixel)
    z.update(observe(a, pixel, red, z["ordered"]))
    z["verdict"][(z["verdict"] == "stripe") & (prior["raw_shift"][j] > 1.75)] = "prior_centre"
    z["verdict"][~ok] = "camera_disagreement"
    dist = np.linalg.norm(pixel-a["base"][2*g, HALO, CENTRE], axis=1)
    info = np.full((len(j), 5), np.nan)
    info[:, 0], info[:, 4] = z["stripe_distance"][:, HALO], z["reach"][2*g, HALO]
    z.update(junction_distance=dist, remote=info, sampled=a["sampled"], arc=prior["arc"],
             arc_clear=prior["arc_clear"])
    change = apply(shot, e, u, z)
    return for_replay(a, src, j, z), z, change
