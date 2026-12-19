"""Native image evidence for paired annulus boundaries and weak lateral measurements."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ptz_ice_segments import intervals
from .ptz_inputs import digest, frames, read, require
from .ptz_profiles import footprint

# Order of the eight intersections of a vertical scan with the two dark bands.
BOUNDARIES = ("outer", "middle", "inner", "center", "center", "inner", "middle", "outer")
POLARITY = np.array([-1., 1.] * 4)
STRIPS = np.array([-14., -7., 0., 7., 14.])


def mask_data(v):
    with np.load(v.w["mask"]) as z:
        return z["pts"], z["boxes"], z["offsets"]


def occlusions(v, c, data, j, gate):
    stamps, boxes, offsets = data
    t = c.pts[j]
    k = stamps.searchsorted(t)
    indices = [k] if k < len(stamps) and stamps[k] == t else [k-1, k]
    hide = list(v.w["hud"])+v.settings["hud"]
    if gate:
        hide.append(gate["xy_bounds"])
    for i in indices:
        if not (0 <= i < len(stamps) and c.pts[0] <= stamps[i] <= c.pts[-1]
                and abs(stamps[i]-t) <= 3*v.w["step"] and offsets[i+1] > offsets[i]):
            return None
        hide.extend(boxes[offsets[i]:offsets[i+1]].tolist())
    return hide


def intersections(trace, x):
    """Interpolate both halves of a closed projected path, retaining periodic stations."""
    n = len(trace)
    a, b = np.argmin(trace[:, 0]), np.argmax(trace[:, 0])
    if a == b:
        return np.full((2, len(x), 2), np.nan)
    arcs = []
    for ids in (a+np.arange((b-a) % n+1), a-np.arange((a-b) % n+1)):
        u, v = trace[ids % n].T
        if np.any(np.diff(u) <= 0.):
            return np.full((2, len(x), 2), np.nan)
        arcs.append(np.column_stack([np.interp(x, u, y, left=np.nan, right=np.nan) for y in (v, ids/n)]))
    if trace[(a+((b-a) % n)//2) % n, 1] > trace[(a-((a-b) % n)//2) % n, 1]:
        arcs.reverse()
    return np.array(arcs)


def edge_grid(g, c, j, paths, x):
    s = np.arange(512)/512.
    xyz = np.vstack([g.exact(g.keys[h], s) for h in paths])
    q = c.project(g.core, np.full(len(xyz), j), xyz)
    result = np.full((len(x), 8, 2), np.nan)
    for h, trace in enumerate(q["uv"].reshape(4, len(s), 2)):
        if not np.any(q["status"].reshape(4, len(s))[h]):
            result[:, h], result[:, 7-h] = intersections(trace, x)
    return result


def signed_peaks(signal):
    """Subpixel contrast peaks with no attraction to the old point."""
    smooth = gaussian_filter1d(signal.astype(float), 1.2, axis=-1, mode="nearest")
    grad = np.gradient(smooth, axis=-1)*POLARITY[None, :, None, None]
    k = 5+np.argmax(grad[..., 5:-5], axis=-1)

    def at(a, off):
        return np.take_along_axis(a, (k+off)[..., None], axis=-1)[..., 0]

    l, m, r = [at(grad, i) for i in (-1, 0, 1)]
    shift = k-signal.shape[-1]//2+np.clip(.5*(r-l)/np.maximum(2*m-l-r, 1.e-6), -.5, .5)
    contrast = (at(smooth, 4)-at(smooth, -4))*POLARITY[None, :, None]
    good = (np.abs(shift) < 5.7) & (m > .55) & (contrast >= 3.5) & (at(smooth, 0) > 94.)
    return shift, contrast, good


def measure(g, c, j, paths, xs, image, boxes, *, offset_y=0.):
    """Require signed edges on independent neighbouring columns and a plausible opposing edge."""
    x = xs[:, None]+STRIPS
    grid = edge_grid(g, c, j, paths, x.ravel()).reshape(len(x), 5, 8, 2)
    y = grid[..., 0].transpose(0, 2, 1)+offset_y
    centre = y[:, :, 2]
    st = grid[:, 2, :, 1] % 1.
    points = np.stack(np.broadcast_arrays(x[:, None], y), axis=-1)
    ok = np.isfinite(y) & (y >= 13) & (y <= 1066) & (x[:, None] >= 2) & (x[:, None] <= 1917)
    ok &= ~footprint(points.reshape(-1, 2), np.array([2., 13.]), boxes).reshape(y.shape)
    # Do not read unstable tangencies or unresolved pairs.
    ok &= np.abs(y-centre[:, :, None]) < 8.
    u = points[..., None, :]+np.c_[np.zeros(23), np.arange(-11, 12)]
    values = cv2.remap(image, np.nan_to_num(u.reshape(-1, 23, 2)).astype("f"),
                       None, cv2.INTER_LINEAR).reshape(*y.shape, 23)
    shift, contrast, signal = signed_peaks(values)
    valid = signal & ok & (np.abs(shift-shift[:, :, 2:3]) < 1.55)
    count = valid.sum(2)
    vote = valid[:, :, 2] & valid[:, :, :2].any(2) & valid[:, :, 3:].any(2)
    offset = shift[:, :, 2]
    measured = centre+offset
    # Adjacent negative and positive edges must delimit the same dark interval.
    mate = np.arange(8) ^ 1
    gap = (centre-centre[:, mate])*POLARITY
    width = (measured-measured[:, mate])*POLARITY
    paired = (vote & vote[:, mate] & (gap >= 4.5) & (width >= 4.) &
              (abs(gap-width) < 1.5+.12*gap))
    return dict(y=centre, station=st, peak=measured, contrast=contrast[:, :, 2],
                support=count.astype(np.int8), valid=vote, pair=paired)


def eligible(v, f):
    """Only designated legacy machine observations may change association."""
    if v.automatic:
        return None
    house = v.settings["house"]
    lookup = {p["label"]:i for i, p in enumerate(f.paths.values())}
    paths = np.array([lookup[house+":"+s] for s in BOUNDARIES])
    with np.load(v.w["packet"]) as z:
        if "material" not in z:
            return None
        allow = z.get("eligible", np.ones(len(z["pts"]), bool)).astype(bool)
        if v.w["roles"] is not None and "fold" in z:
            allow &= np.isin(z["fold"], v.w["roles"])
        allow &= ~z.get("station_fixed", np.zeros(len(allow), bool)).astype(bool)
        keys, materials = z["path"], z["material"]
        path = np.full(len(allow), -1, int)
        for name, k in zip(BOUNDARIES[:4], paths[:4]):
            path[(keys == f.keys[k]) & (materials == "paired_annulus_"+name)] = k
        idx = np.flatnonzero(allow & (path >= 0))
        if not len(idx):
            return None
        requested = z["station"][idx] if "station" in z else np.full(len(idx), np.nan)
        return dict(row=idx, path=path[idx], pts=z["pts"][idx], uv=z["uv"][idx], paths=paths,
                    requested=requested)


def collect(v, g, c):
    packet = eligible(v, g)
    if packet is None:
        return {}
    masks = mask_data(v)
    clock = np.searchsorted(c.pts, packet["pts"])
    require(np.array_equal(c.pts[clock], packet["pts"]), "annulus time")
    packet["frame"] = clock
    packet["clear"] = np.zeros(len(clock), bool)
    shape = (len(clock), 8)
    for key in ("y", "station", "peak", "contrast"):
        packet[key] = np.full(shape, np.nan)
    packet.update(support=np.zeros(shape, np.int8), valid=np.zeros(shape, bool), pair=np.zeros(shape, bool))
    order = np.argsort(clock)
    for start, end in intervals(np.isin(np.arange(len(c.pts)), clock)):
        for h, planes, gate in frames(v.w, c.pts[start:end]):
            j = start+h
            boxes = occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            a, b = np.searchsorted(clock[order], [j, j+1])
            ii = order[a:b]
            packet["clear"][ii] = ~footprint(packet["uv"][ii], np.array([3., 5.]), boxes)
            for begin in range(0, len(ii), 512):
                sub = ii[begin:begin+512]
                data = measure(g, c, j, packet["paths"][:4], packet["uv"][sub, 0], planes[0], boxes)
                for k, values in data.items():
                    packet[k][sub] = values
    return packet


def other_ice(g, c, frame, uv, paths):
    """Proximity is a veto on an exchange, never sufficient to assign another line."""
    from .ptz_depth_fit import projected_paths
    out = np.full(len(frame), np.inf)
    other = np.full(len(frame), -1, np.int32)
    for j, p, d, pid, *_ in projected_paths(g, c, np.unique(frame)):
        keep = ~np.isin(pid, paths)
        if not keep.any():
            continue
        p, d, pid = p[keep], d[keep], pid[keep]
        rows = np.flatnonzero(frame == j)
        delta = uv[rows, None]-p
        t = np.einsum("ijk,jk->ij", delta, d)/np.maximum(1.e-12, (d*d).sum(1))
        dist = np.linalg.norm(delta-np.clip(t, 0., 1.)[..., None]*d, axis=2)
        k = dist.argmin(1)
        out[rows] = dist[np.arange(len(rows)), k]
        other[rows] = pid[k]
    return out, other


def neighbours(v, g, c, z):
    """Follow both possible material stations, then measure pixels on each adjacent exposure."""
    d = classify(z)
    n = len(z["row"])
    slots = np.column_stack((d["source"], d["alternate"]))
    idx = np.arange(n)
    eligible = (d["previous_gap"] >= 5.) & np.isfinite(d["previous_gap"]) & z["clear"]
    other = np.full(n, -1, np.int32)
    distance = np.full(n, np.inf)
    values = np.full((n, 2, 4), np.nan)
    double = np.zeros_like(values, bool)
    result = dict(adjacent=values, paired_next=double, competitor=other, clearance=distance)
    if not eligible.any():
        return result
    distance[eligible], other[eligible] = other_ice(g, c, z["frame"][eligible], z["uv"][eligible], z["paths"])
    active = eligible[:, None] & z["valid"][idx[:, None], slots]
    active[:, 1] &= d["other_gap"] < 4.5
    if not active.any():
        return result
    ii, branch = np.where(active)
    selected = slots[ii, branch]
    keys = z["paths"][selected]
    world = np.zeros((len(ii), 3))
    for k in np.unique(keys):
        keep = keys == k
        world[keep] = g.exact(g.keys[k], z["station"][ii[keep], selected[keep]])
    target = z["frame"][ii, None]+np.array([-2, -1, 1, 2])
    rid, delta = np.where((target >= 0) & (target < len(c.pts)))
    clock = target[rid, delta]
    projected = c.project(g.core, clock, world[rid])
    uv = projected["uv"]
    source = z["frame"][ii[rid]]
    ok = ((projected["status"] == 0) & (uv[:, 0] >= 3) & (uv[:, 0] < 1917)
          & (uv[:, 1] >= 14) & (uv[:, 1] < 1066) & (c.pts[clock] != c.pts[source])
          & (abs(c.pts[clock]-c.pts[source]) <= 2*v.w["step"]))
    masks = mask_data(v)
    for a, b in intervals(np.isin(np.arange(len(c.pts)), clock[ok])):
        for h, planes, gate in frames(v.w, c.pts[a:b]):
            j = a+h
            loc = np.flatnonzero(ok & (clock == j))
            if not len(loc):
                continue
            boxes = occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            for start in range(0, len(loc), 512):
                pick = loc[start:start+512]
                q = measure(g, c, j, z["paths"][:4], uv[pick, 0], planes[0], boxes)
                r = rid[pick]
                k = selected[r]
                key = np.arange(len(r)), k
                # Same side of the ellipse, including in a fast pan.
                agree = q["valid"][key] & (abs(q["y"][key]-uv[pick, 1]) < .5)
                where = ii[r[agree]], branch[r[agree]], delta[pick[agree]]
                values[where] = (q["peak"][key]-q["y"][key])[agree]
                double[where] = q["pair"][key][agree]
    return result


def consensus(z, src, alt):
    """Corroboration must straddle the original PTS. Never synthesize its position."""
    slot = np.column_stack((src, alt))
    key = np.arange(len(src))[:, None], slot
    offset = z["peak"][key]-z["y"][key]
    votes = abs(z["adjacent"]-offset[..., None]) <= 1.75
    pairs = votes & z["paired_next"]
    both = votes[:, :, :2].any(2) & votes[:, :, 2:].any(2)
    strong = pairs[:, :, :2].any(2) & pairs[:, :, 2:].any(2)
    return z["valid"][key] & both & (strong | (z["pair"][key] & pairs.any(2)))


def classify(z):
    """An exchange needs two resolved edges and a unique crossing at the *original* pixel."""
    y = z["uv"][:, 1, None]
    match = z["paths"][None] == z["pid"][:, None]
    gap = np.nan_to_num(abs(z["y"]-y), nan=np.inf)
    miss = np.nan_to_num(abs(z["peak"]-y), nan=np.inf)
    i = np.arange(len(y))
    choices = np.where(match, gap, np.inf)
    src = np.argmin(choices, axis=1)
    missing = ~np.isfinite(choices.min(axis=1))
    src[missing] = match[missing].argmax(1)
    alt = np.argmin(gap, axis=1)
    resolved = z["valid"] & (z["support"] >= 4)
    pair = z["pair"] & resolved
    visible = z["clear"]
    direct = choices[i, src]
    # A missing x-intersection near a tangent cannot disprove the old label.
    available = np.isfinite(direct) & visible
    different = ~match[i, alt]
    isolated = np.partition(gap, 1, axis=1)[:, 1] >= 4.
    rival = different & pair[i, alt] & (gap[i, alt] <= 3.) & (miss[i, alt] < 2.)
    change = available & isolated & rival & (direct >= 6.)
    confirm = available & pair[i, src] & (miss[i, src] < 2.5)
    # The original edge may be identifiable several pixels away even when
    # no other edge can be assigned to the old address. Preserve that row.
    dispute = available & ~change & (direct > 5.) & (
        (pair[i, src] & (miss[i, src] > 5.)) |
        (different & resolved[i, alt] & (miss[i, alt] < 2.) & isolated))
    stable = np.zeros((len(y), 2), bool)
    line = np.zeros(len(y), bool)
    if "adjacent" in z:
        stable = consensus(z, src, alt)
        line = z["clearance"] <= 3.
        corroborated = (available & isolated & different & (direct >= 6.) & stable[:, 1]
                        & (gap[i, alt] <= 3.5) & (miss[i, alt] < 2.25))
        change = (change | corroborated) & ~line
        dispute |= available & (direct > 5.) & (
            line | (stable[:, 0] & (miss[i, src] > 5.))
            | (different & stable[:, 1] & (miss[i, alt] < 2.5)))
        dispute &= ~change
    trust = np.ones(len(y))
    trust[dispute] = .15
    dest = np.where(change, alt, src)
    return dict(source=src, index=dest, rebound=change, conflict=dispute, confirmed=confirm,
                precision=trust, new_path=z["paths"][dest], new_station=z["station"][i, dest],
                peak_gap=miss[i, dest], other_gap=gap[i, alt], previous_gap=direct,
                alternate=alt, visible=visible, resolved=pair[i, dest], stable=stable, rival_ice=line)


def recover(g, c, z):
    """Keep a new, observed address separately from an off-ring historical pixel."""
    d = classify(z)
    i = np.arange(len(z["row"]))
    key = i, d["source"]
    arc = abs((z["requested"]-z["station"][key]+.5) % 1.-.5)
    valid = (d["conflict"] & (d["other_gap"] > 5.) & (d["peak_gap"] > 5.) & (arc < .05)
             & d["stable"][:, 0] & z["pair"][key] & (z["support"][key] >= 4))
    found = np.flatnonzero(valid)
    if len(found):
        uv = np.c_[z["uv"][:, 0], z["peak"][key]]
        distance, _ = other_ice(g, c, z["frame"][found], uv[found], z["paths"])
        valid[found] &= distance > 3.
    return valid


def supplement(z, a):
    """Deduplicate against the revised observations and other new reads on this exposure."""
    from scipy.spatial import cKDTree
    ix = np.flatnonzero(z["renew"])
    rows = np.searchsorted(a["row"], z["row"][ix])
    locked = a["fixed"][rows] | a["gate_row"][rows] | a["protected"][rows]
    ix = ix[~locked]
    if not len(ix):
        return None
    src = classify(z)["source"]
    uv = np.c_[z["uv"][:, 0], z["peak"][np.arange(len(src)), src]]
    known = np.isin(a["path"], z["paths"])
    old = np.c_[100*a["frame"][known], 100*a["path"][known], a["uv"][known]]
    new = np.c_[100*z["frame"][ix], 100*z["pid"][ix], uv[ix]]
    skip = cKDTree(old).query_ball_point(new, 3., return_length=True) > 0
    tree = cKDTree(new)
    unique = []
    for j in np.argsort(-z["support"][ix, src[ix]], kind="stable"):
        if not skip[j]:
            unique.append(ix[j])
            skip[tree.query_ball_point(new[j], 3.)] = True
    n = len(unique)
    if not n:
        return None
    ix = np.sort(unique)
    return dict(uv=uv[ix], frame=z["frame"][ix], path=z["pid"][ix], station=z["station"][ix, src[ix]],
                row=z["row"][ix], fixed=np.zeros(n, bool), keep=np.ones(n, bool), radius=np.full(n, .05),
                weight=np.full(n, .65))


def tip_read(image, origin, row, side, fraction=.30, height=0.):
    """Fit one horizontal cut with its own contrast, background, blur and position."""
    from scipy.optimize import least_squares
    from scipy.special import ndtr
    cx, cy, a, b, slope, _, dy, _, _, tilt = row[7:17]
    # dx and width from the first fit play no part in locating a tip.
    half = min(fraction*a, 185.)
    grid = np.arange(-int(half), int(half)+1.)
    x = cx+side*(a+grid)
    y = cy+dy+(slope+tilt)*(x-cx)/a+height*b
    p = np.stack(np.broadcast_arrays(x[:, None], y[:, None]+np.arange(-1, 2)), axis=-1)-origin
    z = cv2.remap(image, p.astype("f"), None, cv2.INTER_LINEAR)
    good = (z.min(axis=1) > 100) & (z.max(axis=1) < 244)
    u = grid[good]
    if len(u) < 38:
        return np.full(7, np.nan)
    y = z[good].astype(float).mean(1)
    dark, white = np.percentile(y, [16, 85])
    contrast = white-dark
    # A signed outer edge is dark-to-light when walking out of the paint.
    def model(t, jac=False):
        d, blur, floor, amp, grad = t
        r = (u-d)/blur
        f = ndtr(r)
        if jac:
            q = -.3989422804014327*np.exp(-.5*r*r)*amp/blur
            return np.c_[q, q*r, np.ones_like(u), f, u/half]
        return floor+amp*f+grad*(u/half)-y

    lo = [-.78*half, 1., 90., 1., -5.]
    hi = [.78*half, min(60., half*.44), 245., 85., 5.]
    init = np.clip([0., min(17., .22*half), dark, contrast, 0.], lo, hi)
    fit = least_squares(model, init, jac=lambda t:model(t, True), bounds=(lo, hi),
                        loss="soft_l1", f_scale=1.2, max_nfev=32, ftol=1.e-5)
    d, blur, floor, amp, grad = fit.x
    span = min((u < d-1.6*blur).sum(), (u > d+1.6*blur).sum())
    inner = (abs(u-d) < max(3., blur*.8)).sum()
    mad = np.median(abs(fit.fun))
    valid = (fit.success and abs(d) < .76*half and 4.5 < amp < 60. and mad < .17*amp and
             blur < .42*half and span >= 7 and inner >= max(4., blur*.96) and abs(grad)<4.95)
    return np.array([d*side, blur, amp, mad, span, grad, float(valid)])


def probe(image, origin, row):
    return np.array([[tip_read(image, origin, row, side, width, height) for side in (-1., 1.)]
                     for width, height in ((.235, 0.), (.30, 0.), (.355, 0.), (.30, -.23), (.30, .23))])


def tip_quality(reads, row):
    """Only use two observed ends. The off-axis cuts test the centre without tracing the central pixel."""
    valid = reads[..., -1] == 1
    mid = reads[:3]
    both = valid[:3].all(1)
    sides = np.where(valid[:3], mid[..., 0], np.nan)
    if np.any(valid[:3].sum(0)<2):
        return np.nan, np.nan, np.nan, 0
    ends = np.nanmedian(sides, axis=0)
    sigma = np.nanmedian(np.where(valid[:3], mid[..., 1], np.nan), axis=0)
    centre = np.mean(ends)
    width = ends[1]-ends[0]
    spread = np.nanmax(abs(sides-ends))
    if not both.any() or abs(width) > .13*row[9] or sigma.max() > 3.0*sigma.min() or spread > 4.:
        return centre, width, spread, 0
    return centre, width, spread, 1


def tip_factor(values, row):
    """Check lateral observability separately from vertical and retain positive legacy precision."""
    centre, width, spread, valid = tip_quality(values, row)
    side_ok = (values[3:, :, -1] == 1).all(axis=1)
    extra = np.mean(values[3:, :, 0], axis=1)
    # Two off-axis cuts probe different pixels. Do not interpolate a missing end.
    strong = bool(valid and side_ok.all() and np.max(abs(extra-centre)) <= 4.5)
    independent = np.median(extra) if side_ok.all() else np.nan
    if strong:
        mass = 1./(1.+(spread/2.5)**2+((independent-centre)/3.)**2)
        original = .24/(1.+((row[12]-centre)/4.)**2)
    else:
        mass = 0.
        original = .16/(1.+(row[14]/(.06*row[9]))**2)
    return np.array([centre, width, spread, independent, valid, strong, original, mass])


def witnessed_tips(raw, cuts, factors, stamps, step):
    """One good off-axis pair can be corroborated by two separate bilateral exposures."""
    valid = (cuts[:, 3:, :, -1] == 1).all(2)
    means = cuts[:, 3:, :, 0].mean(2)
    witness = np.full(len(raw), np.nan)
    bilateral = factors[:, 4] > 0
    for i in np.flatnonzero(bilateral & (factors[:, 5] == 0) & (valid.sum(1) == 1)):
        test = means[i, valid[i]][0]
        if abs(test-factors[i, 0]) > 4.5:
            continue
        mask = (bilateral & (raw[:, 1] == raw[i, 1]) & (abs(stamps-stamps[i]) <= 5*step)
                & (abs(factors[:, 0]-factors[i, 0]) <= 4.5))
        if np.any(mask & (stamps < stamps[i])) and np.any(mask & (stamps > stamps[i])):
            witness[i] = test
    return witness


def tip_links(raw, cuts, factors, stamps, step):
    """Pair measured endpoints of one band, cancelling common fractional radius error."""
    ends = {}
    for i, (probes, _, factor) in enumerate(zip(cuts, raw, factors, strict=True)):
        if factor[4]:
            continue
        for j, side in enumerate((-1, 1)):
            observations = probes[:, j]
            good = observations[:, -1] == 1
            primary = observations[:3][good[:3]]
            if len(primary) < 2 or not good[3:].any():
                continue
            x, blur = np.median(primary[:, :2], axis=0)
            spread = np.max(abs(primary[:, 0]-x))
            if spread <= 4.:
                checks = np.where(good[3:], observations[3:, 0], np.nan)
                ends[i, side] = x, blur, spread, checks
    options = []
    for (i, a), (x, b1, e1, u) in ends.items():
        for (j, b), (y, b2, e2, v) in ends.items():
            if j <= i or raw[i, 1] != raw[j, 1]:
                continue
            gap = abs(int(stamps[i])-int(stamps[j]))/step
            r, s = raw[i, 9], raw[j, 9]
            if not 0 < gap <= (4 if a == b else 10) or abs(r-s) > .04*min(r, s):
                continue
            if max(b1, b2) > 2.5*min(b1, b2):
                continue
            # Equal and opposite fractional half-width shifts vanish for either sign.
            scale = 2.*r*s/(r+s)
            p, q = .5*scale/r, -.5*a*b*scale/s
            observed = p*x+q*y
            test = p*u+q*v
            test = test[np.isfinite(test)]
            if not len(test) or np.max(abs(test-observed)) > 4.5:
                continue
            spread = np.hypot(e1, e2)
            weight = .32/(1.+(spread/3.)**2+((np.mean(test)-observed)/3.)**2+(gap/8.)**2)
            options.append(((a == b, -len(test), gap, -weight), [i, j, a, b, p, q, observed, np.mean(test), weight]))
    used, pairs = set(), []
    for _, record in sorted(options):
        i, j = record[:2]
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append(record)
    return np.asarray(pairs, float).reshape(-1, 9)


def measure_tips(v, c, raw):
    selected = np.flatnonzero(raw[:, 10] < raw[:, 9]*v.settings["edge_control"]["max_aspect"])
    if not len(selected):
        return {}
    masks = mask_data(v)
    clock = raw[selected, 0].astype(int)
    cuts = np.full((len(selected), 5, 2, 7), np.nan)
    for a, b in intervals(np.isin(np.arange(len(c.pts)), clock)):
        for h, planes, gate in frames(v.w, c.pts[a:b]):
            j = h+a
            ii = np.flatnonzero(clock == j)
            if not len(ii):
                continue
            boxes = occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            im = planes[0].copy()
            for x, y, u, w in boxes:
                im[max(0, int(y-2)):max(0, int(w+3)), max(0, int(x-2)):max(0, int(u+3))] = 0
            for i in ii:
                cuts[i] = probe(im, np.zeros(2), raw[selected[i]])
    factors = np.stack([tip_factor(q, row) for q, row in zip(cuts, raw[selected])])
    result = dict(index_flat=selected, cuts=cuts, factors=factors, original=raw[selected])
    if v.settings["edge_control"].get("temporal"):
        args = raw[selected], cuts, factors, c.pts[clock], v.w["step"]
        result["links"] = tip_links(*args)
        checks = result["witness"] = witnessed_tips(*args)
        valid = np.isfinite(checks)
        factors[valid, 7] = .25/(1.+((checks[valid]-factors[valid, 0])/3.)**2+(factors[valid, 2]/3.)**2)
    return result


def edge_file(v):
    return v.out/(v.name+"_edges.npz")


def prepare(v, c, raw):
    from dataclasses import replace
    from ..session import ptz_house_fit as fit
    root = v.out.parent/v.settings["edge_control"]["parent"]
    old = replace(v, out=root, settings={k:val for k,val in v.settings.items() if k != "edge_control"})
    trial = root/"parameters"/(v.name+".npz")
    require(digest(trial) == read(root/"fit.json")["shots"][v.name]["sha256"], "changed edge reference")
    g, ctrl = fit.load_trial(old, trial)
    pack = collect(v, g, ctrl)
    if pack:
        pack["pid"] = pack.pop("path")
        if v.settings["edge_control"].get("temporal"):
            pack.update(neighbours(v, g, ctrl, pack))
            pack["renew"] = recover(g, ctrl, pack)
    flat = measure_tips(v, c, raw)
    fit.save(edge_file(v), **pack, **flat, origin=digest(trial), source=v.w["source_sha256"],
             camera=v.camera_sha, mask=v.w["mask_sha256"], raw=digest(v.raw), policy=v.settings["policy"],
             packet=v.w.get("packet_sha256", ""))
    return pack, flat


def apply(z, a, st):
    """Revise only machine labels. Coordinates, acquired PTS and row sequence are immutable."""
    from scipy.spatial import cKDTree
    decision = classify(z)
    rows = np.searchsorted(a["row"], z["row"])
    require(np.all(np.diff(a["row"]) > 0) and (rows < len(st)).all()
            and np.array_equal(a["row"][rows], z["row"]) and np.array_equal(a["uv"][rows], z["uv"])
            and np.array_equal(a["path"][rows], z["pid"]) and np.array_equal(a["frame"][rows], z["frame"]),
            "stale boundary addresses")
    locked = a["fixed"][rows] | a["gate_row"][rows] | a["protected"][rows]
    change = decision["rebound"] & ~locked
    target = rows[change]
    path = a["path"].copy()
    path[target] = decision["new_path"][change]
    station = a["station"].copy()
    station[target] = decision["new_station"][change]
    init = st.copy()
    init[target] = station[target]
    weight = a["weight"].copy()
    weight[rows[~locked]] *= decision["precision"][~locked]
    if len(target):
        # Do not count a newly coincident measurement twice.
        keys = np.c_[100*z["frame"], 100*path[rows], z["uv"]]
        close = cKDTree(keys).query_ball_point(keys[change], 3., return_length=True)
        weight[target] /= np.sqrt(close)
    require((weight > 0.).all() and np.isfinite(init).all(), "bad edge update")
    return dict(a, path=path, station=station, weight=weight), init


def merge_horizontal(y, trust, selected, factors):
    """Combine independent horizontal readings in the normal equations, leaving vertical evidence intact."""
    if not len(selected):
        return y, trust
    x = y.copy()
    w = trust.copy()
    old = trust[selected]*factors[:, 6]
    new = factors[:, 7]
    require(np.all(old > 0.) and np.all(new >= 0.), "invalid horizontal precision")
    w[selected] = old+new
    target = np.where(new > 0., factors[:, 0], 0.)
    x[selected] = (old*y[selected]+new*target)/w[selected]
    require(np.isfinite(x).all(), "unresolved tip")
    return x, w


def scan_pairs(data):
    """An outer contour beyond the visible opening pairs with its own opposite arc."""
    y, peak = data["y"], data["peak"]
    n = len(y)
    ii = np.arange(n)[:, None]
    mate = np.tile(np.arange(8) ^ 1, (n, 1))
    for a in (0, 2):
        # Only when BOTH sides of the opening are geometrically absent.
        solid = ~np.isfinite(y[:, a+1]) & ~np.isfinite(y[:, 6-a])
        mate[solid, a], mate[solid, 7-a] = 7-a, a
    resolved = data["valid"] & (data["support"] >= 4) & (data["contrast"] >= 4.5)
    gap = (y-y[ii, mate])*POLARITY
    width = (peak-peak[ii, mate])*POLARITY
    good = (resolved & resolved[ii, mate] & (gap >= 6.) & (width >= 5.)
            & (abs(width-gap) < 2.+.14*gap))
    # Reject a fused gap to the next paint of the same polarity or opposite band.
    dist = abs(peak[:, :, None]-y[:, None, :])
    dist[:, np.arange(8), np.arange(8)] = np.inf
    free = ~np.any(dist < 4., axis=2)
    return good & free & free[ii, mate], mate


def sequence_votes(clock, frame, data, step):
    """Verify both sides in time on the same visible arc. Never fill a missing frame."""
    good = data["photometric"]
    result = np.zeros((*good.shape, 2), bool)
    shift = data["peak"]-data["y"]
    for i, sign in enumerate((-1, 1)):
        for k in (1, 2):
            j = np.searchsorted(frame, frame+sign*k)
            where = np.flatnonzero(j < len(frame))
            h = j[where]
            ok = ((frame[h]-frame[where] == sign*k)
                  & (np.abs(clock[frame[h]]-clock[frame[where]]) <= 2*step))
            where, h = where[ok], h[ok]
            arc = abs((data["station"][where]-data["station"][h]+.5) % 1.-.5)
            result[where, :, :, i] |= good[h] & (arc < .012) & (abs(shift[h]-shift[where]) <= 1.6)
    return result.all(-1) & good


def scan_native(v, g, c, paths):
    """Start at a fresh lattice across the whole house, including the gaps in legacy sampling."""
    from .ptz_ring_check import contour_grid
    grid = contour_grid(g, c, [v.settings["house"]])
    clock = np.array(sorted(j for j, curves in grid.items() if any(r[1] for r in curves)), int)
    if not len(clock):
        return {}
    fractions = np.linspace(-.93, .93, 65)
    xs = []
    for j in clock:
        cx, _, rx, *_ = next(curve[-1] for curve in grid[j] if curve[1])
        xs.append(cx+rx*fractions)
    xs = np.array(xs)
    shape = (*xs.shape, 8)
    data = {k:np.full(shape, np.nan) for k in ("y", "peak", "station", "contrast")}
    data.update(photometric=np.zeros(shape, bool), support=np.zeros(shape, np.int8),
                perturb=np.full((*shape, 2), np.nan),
                mate=np.full(shape, -1, np.int8), mask_ok=np.zeros(len(clock), bool))
    masks = mask_data(v)
    for a, b in intervals(np.isin(np.arange(len(c.pts)), clock)):
        for h, planes, gate in frames(v.w, c.pts[a:b]):
            j = a+h
            i = np.searchsorted(clock, j)
            if i >= len(clock) or clock[i] != j:
                continue
            boxes = occlusions(v, c, masks, j, gate)
            if boxes is None:
                continue
            r = measure(g, c, j, paths[:4], xs[i], planes[0], boxes)
            for trial, offset in enumerate((-2., 2.)):
                q = measure(g, c, j, paths[:4], xs[i], planes[0], boxes, offset_y=offset)
                data["perturb"][i, :, :, trial] = np.where(q["valid"], q["peak"]-r["peak"], np.nan)
            data["mask_ok"][i] = True
            data["photometric"][i], data["mate"][i] = scan_pairs(r)
            for key in ("y", "peak", "station", "contrast", "support"):
                data[key][i] = r[key]
    stable = sequence_votes(c.pts, clock, data, v.w["step"])
    a, b, k = np.where(stable)
    clearance = np.full(shape, np.nan)
    if len(a):
        uv = np.c_[xs[a, b], data["peak"][a, b, k]]
        clearance[a, b, k], _ = other_ice(g, c, clock[a], uv, paths)
    valid = stable & (clearance > 3.)
    valid &= np.take_along_axis(valid, data["mate"].clip(0), axis=2)
    data.update(clock=clock, pts=c.pts[clock], x=xs, stable=stable, clearance=clearance, valid=valid, paths=paths)
    return data


def sampled(data, a, extra):
    """One new row per independently verified location. Avoid double counting near old addresses."""
    from scipy.spatial import cKDTree
    j, b, k = np.where(data["valid"])
    if not len(j):
        return None
    uv = np.c_[data["x"][j, b], data["peak"][j, b, k]]
    frame, path = data["clock"][j], data["paths"][k]
    keys = np.c_[100*frame, 100*path, uv]
    keep = np.ones(len(j), bool)
    for packet in (a, extra):
        if packet is None:
            continue
        use = np.isin(packet["path"], data["paths"])
        known = np.c_[100*packet["frame"][use], 100*packet["path"][use], packet["uv"][use]]
        keep &= cKDTree(known).query_ball_point(keys, 4., return_length=True) == 0
    if not keep.any():
        return None
    stamp = frame[keep]
    # Correlated within an exposure. Limit total precision per native image.
    scale = np.minimum(1., np.sqrt(20./np.bincount(stamp)[stamp]))
    n = len(stamp)
    return dict(row=np.flatnonzero(data["valid"])[keep], frame=stamp, path=path[keep],
                uv=uv[keep], station=data["station"][j, b, k][keep], keep=np.ones(n, bool),
                fixed=np.zeros(n, bool), radius=np.full(n, .035), weight=.60*scale)


def scan_file(v):
    return v.out/(v.name+"_scan.npz")
