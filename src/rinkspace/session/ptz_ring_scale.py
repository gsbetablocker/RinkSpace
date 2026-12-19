"""Same-column comparison of ice-only scale, wall reference, and blurred annulus edges."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from . import ptz_lens_depth as lens
from ..review import ptz_ring_scale as image
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_replay import arrays


def peaks(raw, predicted):
    """Find two opposite, ordered peaks in each of three independent luma strips."""
    n = len(raw)
    smooth = gaussian_filter1d(raw.astype(float), 1.05, axis=-1, mode="nearest")
    grad = np.gradient(smooth, axis=-1)
    pos = np.arange(raw.shape[-1])-image.HALF
    k = np.arange(n)
    centre = np.median(grad, axis=1)
    width = predicted[:, 1]-predicted[:, 0]
    # Do not prefer a small residual. Compete the three strongest descending transitions
    # with each compatible ascending transition. Seed positions are only search bounds.
    valley = (centre <= np.roll(centre, 1, 1)) & (centre < np.roll(centre, -1, 1))
    left = np.where(valley & (abs(pos-predicted[:, :1]) < 15.), -centre, 0.)
    i = np.argpartition(left, -3, axis=1)[:, -3:]
    length = pos-pos[i, None]
    plausible = ((length >= np.maximum(3., .46*width)[:, None, None]) &
                 (length <= (1.6*width+1.)[:, None, None]) &
                 (abs(pos-predicted[:, 1:]) < 15.)[:, None, :])
    right = np.where(plausible, centre[:, None, :], 0.)
    score = left[k[:, None], i]*np.maximum(0., right.max(2))
    best = score.argmax(1)
    index = np.c_[i[k, best], right[k, best].argmax(1)]
    kernel = np.arange(-2, 3)
    h = np.clip(index[:, None, :, None]+kernel, 4, len(pos)-5)
    signal = grad[k[:, None, None, None], np.arange(3)[None, :, None, None], h]*np.array([-1., 1.])[:, None]
    t = np.clip(index[:, None]+signal.argmax(-1)-2, 4, len(pos)-5)
    def at(a, offset):
        return a[k[:, None, None], np.arange(3)[None, :, None], t+offset]
    a, b, c = [at(grad, o)*[-1., 1.] for o in (-1, 0, 1)]
    loc = pos[t]+np.clip(.5*(c-a)/np.maximum(2.*b-a-c, 1.e-6), -.5, .5)
    amp = (at(smooth, 4)-at(smooth, -4))*[-1., 1.]
    q = np.median(loc, axis=1)
    live = ((abs(loc-q[:, None]) < 1.85) & (b > .46) & (amp > 3.)).all(2)
    ok = ((score.max(1) > 0.) & live[:, 1] & (live.sum(1) >= 2) &
          (np.max(abs(q-predicted), axis=1) < 14.5) & (q[:, 1]-q[:, 0] >= 3.))
    return q, ok


def optical(p, x):
    """Uniform dark interval with Gaussian line spread and an affine illumination baseline."""
    left, right, width, offset, slope, amp = p.T[:, :, None]
    a, b = (x-left)/width, (x-right)/width
    u, v = [np.exp(-.5*z*z)*amp/(np.sqrt(2.*np.pi)*width) for z in (a, b)]
    dark = ndtr(a)-ndtr(b)
    model = offset+slope*x-amp*dark
    return model, np.stack([u, -v, a*u-b*v, np.ones_like(a), np.broadcast_to(x, a.shape), -dark], -1)


def adjust(light, bounds, p, free=True, iterations=9):
    """Batched robust profile fits in a fixed window. No position or width prior."""
    x = np.arange(light.shape[1])-image.HALF
    low, high = bounds.T
    use = (x >= low[:, None]) & (x <= high[:, None])
    n = np.arange(len(p))
    index = [0, 1, 2, 3, 4, 5] if free else [0, 1, 3, 4, 5]
    p = p.copy()
    for step in range(iterations+1):
        pred, jac = optical(p, x)
        jac = jac[:, :, index]
        err = light-pred
        weight = use/np.hypot(1., err/1.6)
        jt = (jac*weight[:, :, None]).transpose(0, 2, 1)
        h = jt@jac
        reg = np.eye(len(index))*(1.e-6+.002*np.diagonal(h, axis1=1, axis2=2)[:, None])
        if step == iterations:
            break
        delta = np.linalg.solve(h+reg, jt@err[:, :, None])[:, :, 0]
        cap = np.array([1.25, 1.25, .8, 10., .5, 12.])[index]
        p[:, index] += delta/np.maximum(1., np.max(abs(delta)/cap, axis=1, keepdims=True))
        p[:, 2] = np.clip(p[:, 2], .45, 8.)
        p[:, 5] = np.clip(p[:, 5], 1., 90.)
    rms = np.sqrt((weight*err**2).sum(1)/np.maximum(weight.sum(1), 1.))
    cov = np.linalg.inv(h+1.e-7*np.eye(len(index)))
    se = np.sqrt(np.maximum(0., cov[n, 0, 0]+cov[n, 1, 1]-2.*cov[n, 0, 1]))*np.maximum(.7, rms)
    return p, rms, se


def fit_strip(raw, predicted, inset):
    peak, supported = peaks(raw, predicted)
    light = np.median(raw, axis=1)
    margin = np.clip((peak[:, 1]-peak[:, 0])*.46+2., 5., 10.)
    bounds = peak+np.c_[-margin, np.minimum(margin, np.maximum(3., inset*.75))]
    n = np.arange(len(light))
    mid = np.rint(peak.mean(1)).astype(int)+image.HALF
    i, k = np.clip(np.rint(bounds).astype(int)+image.HALF, 0, light.shape[1]-1).T
    bg = .5*(light[n, i]+light[n, k])
    amp = np.maximum(4., bg-light[n, mid])
    init = np.c_[peak, np.full(len(n), 1.8), bg, np.zeros(len(n)), amp]
    p, noise, se = adjust(light, bounds, init)
    width = p[:, 1]-p[:, 0]
    resolved = (supported & (bounds[:, 0] > -image.HALF) & (bounds[:, 1] < image.HALF)
                & (np.max(abs(p[:, :2]-peak), 1) <= 2.6) & (p[:, 2] > .46) & (p[:, 2] < 7.9)
                & (p[:, 5] >= 4.) & (p[:, 5] >= 4.*noise) & (abs(p[:, 4]) < .65)
                & (width >= 2.6*p[:, 2]) & (se < 1.9))
    alt = []
    for factor in (.75, 1.25):
        test = p.copy()
        test[:, 2] *= factor
        r, _, _ = adjust(light, bounds, test, False, 5)
        alt.append(r[:, :2])
    return np.c_[supported, resolved, peak, p[:, :3], noise, se, *alt]


def bands(z):
    """Read near and far in opposite directions. Return results in image order."""
    edge = z["edge"].reshape(-1, 2, 2).astype(float)
    origin = np.rint(edge.mean(2))
    predicted = edge-origin[:, :, None]
    predicted[:, 1] = -predicted[:, 1, ::-1]
    raw = z["raw"].copy()
    raw[:, 1] = raw[:, 1, :, ::-1]
    inset = (z["inner"]-edge[:, [0, 1], [1, 0]])*[1., -1.]
    inset = np.nan_to_num(inset, nan=np.inf)
    width = np.diff(predicted, axis=2)[:, :, 0]
    use = z["safe"] & (width >= 4.) & (width < 56.) & (inset > 2.5)
    idx, side = np.where(use)
    result = np.full((len(edge), 2, 13), np.nan)
    for start in range(0, len(idx), 512):
        k, h = idx[start:start+512], side[start:start+512]
        result[k, h] = fit_strip(raw[k, h], predicted[k, h], inset[k, h])
    d = dict(supported=(result[:, :, 0] == 1.).all(1), resolved=(result[:, :, 1] == 1.).all(1),
             blur=result[:, :, 6], noise=result[:, :, 7], uncertainty=result[:, :, 8])
    for key, col in (("peak", 2), ("fit", 4), ("narrow", 9), ("wide", 11)):
        q = result[:, :, col:col+2].copy()
        q[:, 1] = -q[:, 1, ::-1]
        d[key] = (q+origin[:, :, None]-edge).reshape(-1, 4)
    return d


def contrasts(y):
    """Image midpoint, centre-to-centre distance, outer and middle spans, mean band width."""
    a, b, c, d = y.T
    return np.c_[y.mean(1), .5*((c+d)-(a+b)), d-a, c-b, .5*((d-c)+(b-a))]


def accepted(z, d):
    ordered = np.diff(z["edge"]+d["fit"], axis=1)[:, 1]
    gap = np.diff(z["edge"], axis=1)[:, 1]
    # Opposite sides must delimit distinct bands, not the same interval or the central disk.
    return d["resolved"] & (ordered >= np.maximum(4., .5*gap))


def line_mask(z):
    """Check other projected material at the observed band too, allowing the whole measured shift."""
    dy, amp, width = z["score"][:, :3].T
    simple = z["line_ok"] & (amp >= 3.5) & (abs(dy) < 12.) & (width >= 2.5) & (width < 21.)
    seed = simple & (z["line_rival"] > .5*width+6.)
    return seed, seed & (z["line_rival"] > abs(dy)+.5*width+6.)


def pairs(z, valid, gap):
    """Use each distinct pair once. Never borrow a control from a different column or frame."""
    k = np.flatnonzero(valid)
    line = z["line"][k]
    require(np.all(np.diff(line) >= 0), "unsorted line addresses")
    pairs = []
    for lag in range(1, int(np.bincount(line).max(initial=0))):
        ix = np.flatnonzero(line[lag:] == line[:-lag])
        pairs.append(np.c_[k[ix], k[ix+lag]])
    if not pairs:
        return k[:0], k[:0]
    ix = np.vstack(pairs)
    y = z["line_y"][ix]
    ix = ix[(np.ptp(y, axis=1) >= gap) & (np.diff(z["pid"][ix], axis=1)[:, 0] != 0)]
    return np.take_along_axis(ix, np.argsort(z["line_y"][ix], axis=1), axis=1).T


def estimate(position, low, high, err_low, err_high):
    """Line-only estimate. Output intercept at the ring, scale change and interpolation fraction."""
    require(np.all(high > low), "invalid ice ruler")
    fraction = (position-low)/(high-low)
    return (err_low+fraction*(err_high-err_low), (err_high-err_low)/(high-low), fraction)


def summarise(frame, **data):
    require(len(frame) > 0, "empty support")
    v = lens.audit.per_exposure(frame, np.column_stack(list(data.values())))
    result = dict(n=len(frame), frames=len(v))
    for k, y in zip(data, v.T):
        require(np.isfinite(y).all(), "missing scalar in "+k)
        result.update({k:float(np.median(y)), k+"_abs":float(np.median(abs(y))),
                       k+"_p95":float(np.percentile(abs(y), 95))})
    return result


def split(v, z, d, cfg):
    ok = accepted(z, d)
    frame, toe = z["frame"], z["toe"]
    base = contrasts(z["edge"].astype(float))
    observed = contrasts(d["fit"])
    raw, soft, hard = [contrasts(d[k]) for k in ("peak", "wide", "narrow")]
    clear = (z["rival"].min(1) > 6.) & ok
    both = ok & np.isfinite(toe)
    ids = dict(name=v.name, pg=v.pg, mount=v.mount)
    seed, safe = line_mask(z)
    counts = dict(**ids, columns=len(frame), attempted=len(np.unique(frame)),
                  visible=int(z["safe"].all(1).sum()), supported=int(d["supported"].sum()),
                  resolved=int(d["resolved"].sum()), used=int(ok.sum()), exposures=len(np.unique(frame[ok])),
                  clear=int(clear.sum()), toe=int(both.sum()), lines=len(seed),
                  seed=int(seed.sum()), controlled=int(safe.sum()))
    strata, controls, anchors, materials = [], [], [], []
    left, right = pairs(z, safe & ok[z["line"]], cfg["line_min_gap_px"])
    k = z["line"][left]
    a, b = z["line_y"][left], z["line_y"][right]
    off, slope, fraction = estimate(base[k, 0], a, b, z["score"][left, 0], z["score"][right, 0])
    between = (fraction >= 0.) & (fraction <= 1.)
    outside = ~between & (fraction >= -1.5) & (fraction <= 2.5)
    parallel = abs(z["line_dy"][left]-z["line_dy"][right]) < .08
    strict = clear[k]
    entries = [("bracket", between), ("outside", outside), ("distant", ~(between | outside)),
               ("parallel", parallel & (between | outside)), ("clear", strict & (between | outside)),
               ("toe", np.isfinite(toe[k]) & (between | outside))]
    for t in np.unique(np.c_[z["pid"][left], z["pid"][right]], axis=0):
        same = (z["pid"][left] == t[0]) & (z["pid"][right] == t[1])
        entries.append((" + ".join(cfg["lines"][i] for i in t), same & (between | outside)))
    for kind, mask in entries:
        if not mask.any():
            continue
        i = k[mask]
        y = observed[i]
        s = slope[mask]
        params = dict(fraction=fraction[mask], slope_pct=100.*s,
                      mid=y[:, 0], predicted=off[mask], mid_left=y[:, 0]-off[mask],
                      span=y[:, 1], predicted_span=s*base[i, 1], span_left=y[:, 1]-s*base[i, 1],
                      outer_left=y[:, 2]-s*base[i, 2], middle_left=y[:, 3]-s*base[i, 3],
                      width_left=y[:, 4]-s*base[i, 4])
        if kind == "toe":
            params.update(toe=toe[i], gap=y[:, 0]-toe[i], predicted_gap=off[mask]-toe[i])
        controls.append(dict(**ids, kind=kind, **summarise(frame[i], **params)))
    counts.update(pairs=len(k), bracket=int(between.sum()), outside=int(outside.sum()))
    for pid in np.unique(z["pid"]):
        mask = z["pid"] == pid
        use = mask & safe
        row = dict(**ids, target=cfg["lines"][pid], attempts=int(mask.sum()), seed=int((mask & seed).sum()),
                   controlled=int(use.sum()))
        if use.any():
            row.update(summarise(frame[z["line"][use]], shift=z["score"][use, 0], amp=z["score"][use, 1]))
        materials.append(row)
    # A wall plus one straight line measures a different quantity. Do not mix it with ice-only scale.
    h = np.flatnonzero(safe & both[z["line"]])
    j = z["line"][h]
    below = (z["line_y"][h] > base[j, 0]) & (z["line_y"][h]-z["rail"][j] >= cfg["line_min_gap_px"])
    for pid in [-1, *np.unique(z["pid"][h])]:
        use = below & ((pid < 0) | (z["pid"][h] == pid))
        if not use.any():
            continue
        i = j[use]
        s = (z["score"][h[use], 0]-toe[i])/(z["line_y"][h[use]]-z["rail"][i])
        gap = observed[i, 0]-toe[i]
        anchors.append(dict(**ids, target="all" if pid < 0 else cfg["lines"][pid],
                            **summarise(frame[i], gap=gap, mid=observed[i, 0], toe=toe[i], slope_pct=100.*s,
                                        left=gap-s*(base[i, 0]-z["rail"][i]), span=observed[i, 1],
                                        span_left=observed[i, 1]-s*base[i, 1])))
    for key, i in [("all", ok), ("clear", clear), ("toe", both), ("central", ok & (z["fraction"] == 0)),
                   ("left", ok & (z["fraction"] < -.3)), ("right", ok & (z["fraction"] > .3)),
                   ("ambiguous", ok & ~clear)]:
        if not i.any():
            continue
        mid, span, outer, middle, width = observed[i].T
        data = dict(mid=mid, span=span, outer=outer, middle=middle, width=width,
                    diameter_pct=100.*span/base[i, 1], width_pct=100.*width/base[i, 4],
                    sigma=d["blur"][i].mean(1), gradient=raw[i, 1], peak_change=span-raw[i, 1],
                    narrow=hard[i, 1], wide=soft[i, 1],
                    envelope=np.max(abs(np.c_[hard[i, 1], soft[i, 1]]-span[:, None]), axis=1))
        if key == "toe":
            data.update(toe=toe[i], gap=mid-toe[i])
        strata.append(dict(**ids, kind=key, **summarise(frame[i], **data)))
    return counts, strata, controls, anchors, materials


def identity(v):
    return dict(name=v.name, pg=v.pg, mount=v.mount)


def normal_rows(err, jac, normal, fixed, weight):
    """One signed equation per sliding point and both pixel coordinates for fixed points."""
    y = (err*normal).sum(1)
    d = np.einsum("nj,njk->nk", normal, jac)
    if not fixed.any():
        return y, d, weight
    return (np.r_[y[~fixed], err[fixed].ravel()], np.vstack([d[~fixed], jac[fixed].reshape(-1, d.shape[1])]),
            np.r_[weight[~fixed], np.repeat(weight[fixed], 2)])


def packet(v, c, out, ctx, cfg):
    """Recover the admitted populations. Other materials have zero derivative for this trial."""
    base = lens.base
    g, work, _, clock = base.panel.setup(v, out)
    block = base.house.equations(v)
    sites, _, counts, _, _ = base.sites(v, g, work, out, ctx.cfg, ctx.spec, ctx.risks[v.name], block)
    require(counts["rows"] == int(clock["rows"]) and counts["added"] == int(clock["added"])
            and np.array_equal(c.pts, work.pts) and np.array_equal(c.pts, clock["pts"]), "changed population")
    j = np.arange(len(c.pts))
    require(c.pts.dtype.kind in "iu" and np.all(np.diff(c.time) >= 0.), "invalid exposure times")
    for k, t in ((j, c.time), (j[:-1], .5*(c.time[1:]+c.time[:-1]))):
        p = c.project(g.core, k, clock["xyz"][k], times=t)
        require(not p["status"].any() and np.isfinite(p["uv"]).all(), "unprojectable time probe")
    info = dict(**identity(v), frames=len(j), middle=len(j)-1, **counts,
                depth_mm=v.w.get("marking_depth_mm", 0.), affected=0)
    chunks, names = [], []
    for row in sites:
        labels = np.array([p["label"].partition(":")[0] == cfg["ring"] for p in row.g.paths.values()])
        i = np.flatnonzero(labels[row.pid])
        if not len(i):
            continue
        tag = np.empty(len(i), int)
        uv = np.zeros((len(i), 2))
        for pid in np.unique(row.pid[i]):
            p = row.g.paths[row.g.keys[pid]]
            mask = row.pid[i] == pid
            tag[mask] = image.house.RADII.index(p["label"].partition(":")[2])
            q = np.array(p["parameters"])
            uv[mask] = (row.xyz[i[mask], :2]-q[:2])/q[3]
        require(np.max(abs(np.linalg.norm(uv, axis=1)-1.)) < 1.e-5, "inconsistent circle parametrisation")
        chunks.append(np.c_[row.j[i], row.xyz[i], row.uv[i], row.n[i], row.fixed[i], row.weight[i],
                            tag, uv, np.full(len(i), len(names))])
        names.append(row.name)
        info["affected"] += len(i)
    if not chunks:
        return info, None
    a = np.vstack(chunks)
    # Reach all retained ring rows, including original, archive, rebound and added groups.
    from types import SimpleNamespace
    return info, SimpleNamespace(v=v, g=g, c=c, scale=.001/v.w["metres"], j=a[:, 0].astype(int),
                                 xyz=a[:, 1:4], xy=a[:, 4:6], n=a[:, 6:8], fixed=a[:, 8].astype(bool),
                                 weight=a[:, 9], tag=a[:, 10].astype(int), radial=a[:, 11:13],
                                 group=a[:, 13].astype(int), names=names)


def linear(job):
    p = job.c.project(job.g.core, job.j, job.xyz, jac=True)
    require(not p["status"].any(), "invalid ring projection")
    xyz = p["jacobian_xyz"]*job.scale
    dr = np.einsum("nij,nj->ni", xyz[:, :, :2], job.radial)
    jac = np.concatenate([xyz, dr[:, :, None]*(job.tag[:, None, None] == [2, 3])], axis=2)
    return normal_rows(job.xy-p["uv"], jac, job.n, job.fixed, job.weight)


def models(jobs):
    """Common material increments in mm on fixed screened cameras. No refit of diagnostic pixels."""
    y, design, weights = zip(*(linear(job) for job in jobs))
    y, design, weights = np.concatenate(y), np.vstack(design), np.concatenate(weights)
    require(np.isfinite(design).all() and np.isfinite(y).all() and np.all(weights > 0.), "invalid ring input")
    steps = {"selected":np.zeros(5)}
    for key, free in [("radii", [3, 4]), ("plane", [0, 1, 3, 4]), ("height", [0, 1, 2, 3, 4])]:
        d = design[:, free]
        delta = np.zeros(len(free))
        for _ in range(12):
            precision = weights**2/np.hypot(1., weights*(y-d@delta)/3.)
            a = d.T*precision
            candidate = np.linalg.solve(a@d, a@y)
            if np.max(abs(delta-candidate)) < 1.e-5:
                delta = candidate
                break
            delta = candidate
        step = steps[key] = np.zeros(5)
        step[free] = delta
        for divisor in (2, 4, 8):
            steps[key+"_"+str(divisor)] = step/divisor
    return steps


def test_material(job, steps):
    """Exact projections, preserving the original address, normal and fixed point semantics."""
    errors = {}
    for key, change in steps.items():
        xyz = job.xyz+change[:3]*job.scale
        xyz[:, :2] += job.scale*job.radial*np.r_[0., 0., change[3:]][job.tag, None]
        pr = job.c.project(job.g.core, job.j, xyz)
        require(not pr["status"].any() and np.isfinite(pr["uv"]).all(), "lost ring measurement")
        err = job.xy-pr["uv"]
        errors[key] = np.where(job.fixed, np.linalg.norm(err, axis=1), (err*job.n).sum(1))
    labels = [("all", np.ones(len(job.j), bool))]
    labels += [(k, job.group == i) for i, k in enumerate(job.names)]
    labels += [(s, job.tag == i) for i, s in enumerate(image.house.RADII) if (job.tag == i).any()]
    for label, use in labels:
        row = dict(**identity(job.v), group=label, n=int(use.sum()), frames=len(np.unique(job.j[use])))
        for k, y in errors.items():
            row[k+"_median"], row[k+"_p95"] = np.percentile(abs(y[use]), [50, 95])
        yield row


def test_columns(v, c, z, d, steps, cfg):
    """Reintersect the actual curves at the same image columns after each physical perturbation."""
    g = image.field(v.w)
    wanted = accepted(z, d)
    if not wanted.any():
        return []
    i = np.flatnonzero(wanted)
    j = z["frame"][i]
    reference = z["edge"][i]
    measured = reference+d["fit"][i]
    station = z["station"][i].astype(float)
    labels = [p["label"] for p in g.paths.values()]
    ring = [labels.index(cfg["ring"]+":"+k) for k in ("outer", "middle")]
    ids = np.tile(np.array(ring)[[0, 1, 1, 0]], len(i))
    values = {}
    common = np.ones(len(i), bool)
    for key, delta in steps.items():
        moved = image.house.translated(g, cfg["ring"], np.r_[delta[:3], 0., 0., delta[3:]]*.1, v.w["metres"])
        y = circle_intersections(moved, c, j.repeat(4), z["x"][i].repeat(4), ids, station.ravel())
        y = y.reshape(-1, 4)
        live = np.isfinite(y).all(1) & (np.diff(y, axis=1) > 0.).all(1)
        if key == "selected":
            require(np.max(abs(y[live]-reference[live]), initial=0.) < .005, "changed column projection")
        common &= live
        values[key] = contrasts(measured-y)
    rows = []
    matched = symmetric_columns(j, z["fraction"][i], common)
    for key, r in values.items():
        use = common & np.isfinite(z["toe"][i])
        data = dict(**identity(v), trial=key, attempts=len(i), lost=int((~common).sum()))
        if common.any():
            data.update(summarise(j[common], **dict(zip(("mid", "span", "outer", "middle", "width"),
                                                        r[common].T))))
        if use.any():
            result = summarise(j[use], gap=r[use, 0]-z["toe"][i[use]])
            data.update({"wall_"+k:q for k, q in result.items()})
        if len(matched):
            a, b = matched.T
            result = summarise(j[a], even=.5*(r[a, 1]+r[b, 1]), odd=.5*(r[b, 1]-r[a, 1]))
            data.update({"symmetric_"+k:q for k, q in result.items()})
        rows.append(data)
    return rows


def circle_intersections(g, c, j, x, ids, initial):
    """Recompute fixed-x intersections without truncating a circle at its station seam."""
    y = np.full(len(x), np.nan)
    for pid in np.unique(ids):
        i = np.flatnonzero(ids == pid)
        s = initial[i].astype(float)
        for _ in range(7):
            xyz, tangent = g.at(g.keys[pid], s % 1.)
            p = c.project(g.core, j[i], xyz, jac=True)
            t = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
            ok = (p["status"] == 0) & (abs(t[:, 0]) > 1.e-4)
            dx = x[i]-p["uv"][:, 0]
            if np.max(abs(dx[ok]), initial=0.) < .0001:
                break
            s += np.clip(np.divide(dx, t[:, 0], out=np.zeros(len(i)), where=ok), -.02, .02)
        ok &= (abs(dx) < .001) & (abs(t[:, 1]) < .4*abs(t[:, 0])) & (abs(s-initial[i]) < .02)
        y[i[ok]] = p["uv"][ok, 1]
    return y


def supplementary(v, z, d, cfg):
    """Retain separate controls for an observed blue arc and same-frame symmetric columns."""
    use = accepted(z, d)
    y = contrasts(d["fit"])
    basis = contrasts(z["edge"].astype(float))
    frame = z["frame"]
    _, safe = line_mask(z)
    j = z["line"]
    paint = (z["paint"][:, 3] == 1.) & (abs(z["paint"][:, 0]) <= 12.)
    live = paint & use & (basis[:, 0]-z["blue"] > 0.)
    k = np.flatnonzero(safe & live[j] & (z["line_y"] > basis[j, 0]) &
                       (z["line_y"]-z["blue"][j] >= cfg["line_min_gap_px"]))
    i = j[k]
    row = dict(**identity(v), targets=int(np.isfinite(z["blue"]).sum()), blue=int(paint.sum()),
               matched=int(live.sum()), pairs=len(i))
    if len(i):
        off, s, f = estimate(basis[i, 0], z["blue"][i], z["line_y"][k], z["paint"][i, 0], z["score"][k, 0])
        row.update(summarise(frame[i], fraction=f, slope_pct=s*100., paint=z["paint"][i, 0],
                             line=z["score"][k, 0], mid=y[i, 0], predicted=off,
                             mid_left=y[i, 0]-off, span=y[i, 1], span_left=y[i, 1]-s*basis[i, 1]))
    pairs = symmetric_columns(frame, z["fraction"], use)
    symmetric = dict(**identity(v), pairs=len(pairs))
    if len(pairs):
        a, b = pairs.T
        symmetric.update(summarise(frame[a], left=y[a, 1], right=y[b, 1],
                                   even=.5*(y[a, 1]+y[b, 1]), odd=.5*(y[b, 1]-y[a, 1]),
                                   mid=.5*(y[a, 0]+y[b, 0])))
    return row, symmetric


def example(v, z, d, pts, fraction, cfg):
    """Native same-PTS crop and a contrast-enhanced enlargement around the four ring edges."""
    from ..review.ptz_inputs import frames
    i, = np.flatnonzero((z["pts"] == pts) & np.isclose(z["fraction"], fraction))
    require(accepted(z, d)[i] and np.isfinite(z["toe"][i]), "unavailable ring example")
    _, live = line_mask(z)
    h = np.flatnonzero(live & (z["line"] == i))
    require(len(h) >= 2, "example lacks controls")
    x = int(round(z["x"][i]))
    lines = z["line_y"][h]
    edge = z["edge"][i]
    centre = int(round(edge.mean()))
    projected = np.r_[z["rail"][i], edge, lines]
    actual = projected+np.r_[z["toe"][i], d["fit"][i], z["score"][h, 0]]
    _, frame, _ = next(frames(v.w, [pts], bgr=True))
    board = np.full((668, 1110, 3), (30, 25, 23), "uint8")
    def text(line, at, size=.55):
        cv2.putText(board, line, at, 0, size, (233, 234, 232), 1, cv2.LINE_AA)

    zoom = 3 if np.max(abs(np.r_[edge, actual[1:5]]-centre)) <= 60. else 2
    half = 192//zoom
    radius = 240//zoom
    require(radius <= x <= 1920-radius and half <= centre <= 1080-half, "example too close to border")
    text(v.name.replace("_", " ")+"     PTS "+str(pts)+"    x = %.1f"%z["x"][i], (16, 27), .62)
    text("Source 1:1    /    F2 at %dx, contrast enhanced"%zoom, (612, 27))
    x0 = int(np.clip(x-288, 0, 1920-576))
    y0 = int(np.clip(np.min(projected)-31., 0, 1080-612))
    board[42:654, 10:586] = frame[y0:y0+612, x0:x0+576]
    crop = frame[centre-half:centre+half, x-radius:x+radius].astype(float)
    crop = np.clip((crop-np.median(crop))*3.2+145., 0., 255.).astype("uint8")
    board[42:426, 610:1090] = cv2.resize(crop, (480, 384), interpolation=cv2.INTER_LINEAR)
    for model, readout in ((projected, False), (actual, True)):
        colour = (26, 224, 95) if readout else (50, 68, 255)
        for yy in model:
            for scale, xx, ref, miny, maxy in [(1, 10+x-x0, y0, 42, 654), (zoom, 850, centre-half, 42, 426)]:
                y = miny+round((yy-ref+.5)*scale-.5)
                if miny <= y < maxy:
                    start, end = (-26, -5) if readout else (5, 26)
                    cv2.line(board, (xx+start, y), (xx+end, y), colour, 1 if scale == 1 else 2, cv2.LINE_AA)
    mid, span = contrasts(d["fit"][i:i+1])[0, :2]
    text("Green, left   measured         Red, right   projected", (611, 455))
    text("Measured minus projected   /   px", (611, 484))
    text("Toe  %+.2f     F2 mid  %+.2f    span  %+.2f"%(z["toe"][i], mid, span), (611, 515))
    for h1, k in enumerate(h[:4]):
        text("%s     %+.2f"%(cfg["lines"][z["pid"][k]], z["score"][k, 0]), (611, 548+h1*27))
    return board


def execute(args, views, ref):
    root = args.spec.resolve().parent
    folder = (ref/"opening_joint"/"separation").resolve()
    parent = folder/"lens_depth"
    out = folder/"ring_scale"
    scans = out/"scans"
    require(all(p == p.resolve() for p in (parent, out, scans)), "invalid ring trial path")
    scans.mkdir(exist_ok=True, parents=True)
    cfg = read(root/"ptz_ring_scale.json")
    require(cfg["schema"] == "rinkspace.ptz-ring-scale/1" and cfg["line_min_gap_px"] > 0.
            and len(set(cfg["lines"])) == len(cfg["lines"]) and len(cfg["lines"]) >= 2
            and all(abs(f) < 1. for f in cfg["fractions"])
            and cfg["fractions"] == sorted(set(cfg["fractions"])), "invalid ring scale controls")
    limit = read(root/"ptz_exposure_clock.json")["limits"]["material_px"]
    key = dict(parent=digest(parent/"summary.json"), config=cfg, limit=limit, session=digest(Path(__file__)),
               review=digest(Path(image.__file__)))
    report = out/"summary.json"
    if report.exists():
        prior = read(report)
        if prior["key"] == key:
            require(all(digest(out/k) == sha for k, sha in prior["files"].items()), "changed scale evidence")
            print("ring scale", prior["totals"], flush=True)
            return 0
    ctx = lens.base.context(root, out, read(root/"ptz_panel_depth.json"))
    total = read(parent/"summary.json")["totals"]
    workers = args.workers

    def load(v):
        c = lens.selected_camera(v, parent)
        info, job = packet(v, c, out, ctx, cfg)
        return info, job, c

    with ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(load, views))
    population, shots, cameras = zip(*records)
    jobs = [j for j in shots if j is not None]
    totals = dict(shots=len(views), programmes=len({v.pg for v in views}), held_out=0)
    for k in ("frames", "middle", "rows", "added", "zero", "renew", "sampled", "affected"):
        totals[k] = sum(r[k] for r in population)
    require(all(totals[k] == total[k] for k in ("frames", "middle", "rows", "added", "shots", "programmes",
                                                    "held_out")), "incomplete replay")
    steps = models(jobs)
    print("ring trials (dx,dy,dz,middle,outer mm)", {k:v.round(3).tolist() for k,v in steps.items()}, flush=True)
    files = []
    tables = dict(clock=list(population), material=[r for job in jobs for r in test_material(job, steps)],
                  bands=[], scale=[], wall=[], lines=[], trial=[], colour=[], symmetry=[], coverage=[])
    require(sum(r["n"] for r in tables["material"] if r["group"] == "all") == totals["affected"],
            "incomplete material projection")

    def process(item):
        v, c = item
        z = image.survey(v, c, cfg, scans, key["parent"])
        if z is None:
            return None
        require(np.array_equal(z["pts"], c.pts[z["frame"]]), "invalid profile clock")
        d = bands(z)
        examples = {(n, pts):example(v, z, d, pts, f, cfg) for n, pts, f in cfg["examples"] if n == v.name}
        return (split(v, z, d, cfg), test_columns(v, c, z, d, steps, cfg), supplementary(v, z, d, cfg), examples)

    images = {}
    with ThreadPoolExecutor(workers) as pool:
        for v, capture in zip(views, pool.map(process, zip(views, cameras))):
            if capture is None:
                tables["coverage"].append(dict(**identity(v), columns=0, attempted=0, used=0, exposures=0))
                continue
            (counts, strata, controls, anchors, lines), trials, (paint, symmetry), samples = capture
            tables["coverage"].append(counts)
            for k, rows in (("bands", strata), ("scale", controls), ("wall", anchors), ("lines", lines),
                            ("trial", trials), ("colour", [paint]), ("symmetry", [symmetry])):
                tables[k].extend(rows)
            images.update(samples)
            files.append(scans/(v.name+".npz"))
    totals["profiles"] = {k:sum(r.get(k, 0) for r in tables["coverage"]) for k in
                          ("columns", "attempted", "visible", "supported", "resolved", "used", "exposures",
                           "clear", "toe", "lines", "seed", "controlled", "pairs", "bracket", "outside")}
    totals["profiles"].update(shots=sum(r["used"] > 0 for r in tables["coverage"]),
                              programmes=len({r["pg"] for r in tables["coverage"] if r["used"]}),
                              lost=sum(r["lost"] for r in tables["trial"] if r["trial"] == "selected"))
    require(totals["profiles"]["used"] == sum(r["n"] for r in tables["bands"] if r["kind"] == "all"),
            "mismatched ring counts")
    tables["regressions"] = list(regressions(tables["material"], tables["trial"], steps, limit))
    for key1, rows in tables.items():
        dst = out/(key1+".csv")
        csv_file(dst, rows)
        files.append(dst)
    if cfg["examples"]:
        dst = out/"native.jpg"
        board = np.vstack([images[name, pt] for name, pt, _ in cfg["examples"]])
        require(cv2.imwrite(str(dst), board, [cv2.IMWRITE_JPEG_QUALITY, 95]), "write example")
        files.append(dst)
    result = dict(key=key, totals=totals, registered=False, cameras="lens_depth/selected",
                  parameters_mm={k:v.tolist() for k,v in steps.items()},
                  files={p.relative_to(out).as_posix():digest(p) for p in files})
    save_json(report, result)
    print("ring scale", totals, flush=True)
    return 0


def symmetric_columns(frame, fraction, valid):
    address = {(j, f):k for k, (j, f) in enumerate(zip(frame, fraction)) if valid[k]}
    return np.asarray([(k, address[j, -f]) for (j, f), k in address.items()
                       if f < 0. and (j, -f) in address], dtype=int).reshape(-1, 2)


def regressions(material, trial, steps, limit):
    """Apply the camera experiment's material tolerance at every tested step, per shot."""
    baseline = {r["name"]:r for r in trial if r["trial"] == "selected"}
    for key in steps:
        if key == "selected":
            continue
        rows = [r for r in trial if r["trial"] == key]
        require({r["name"] for r in rows} == set(baseline), "missing trial shot")
        yield_row = dict(trial=key, material_px=limit, lost=sum(r["lost"] for r in rows))
        for group, items in [
            ("shot", [(r["name"], r["group"], r[key+"_p95"]-r["selected_p95"])
                      for r in material if r["group"] == "all"]),
            ("family", [(r["name"], r["group"], r[key+"_p95"]-r["selected_p95"])
                        for r in material if r["group"] != "all"]),
            ("profile", [(r["name"], k, r[k]-baseline[r["name"]][k]) for r in rows
                         for k in ("mid_p95", "span_p95", "outer_p95", "middle_p95", "wall_gap_p95") if k in r])
        ]:
            if not items:
                continue
            name, what, value = max(items, key=lambda x:x[-1])
            yield_row.update({group+"_up":len({n for n, _, y in items if y > 0.}),
                              group+"_over":len({n for n, _, y in items if y > limit}),
                              group+"_max":float(value), group+"_shot":name, group+"_measure":what})
        yield yield_row


def run(args):
    cv2.setNumThreads(1)
    lens.run(args)
    return execute(args, *lens.review.local.view_pool(args))
