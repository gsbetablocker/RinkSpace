"""Compare repeated native transects with an explicit horizontal exposure kernel."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from . import ptz_panel_shape as panel, ptz_sweep_panels as sweep, ptz_transverse as tr
from .ptz_inputs import frames, require


# The centre three rows do not determine the tilt. Positive is always image right.
ENDS = (slice(0, 7), slice(-7, None))
PROBES = (0., 3., -3., 1.5, -4.25)


@dataclass
class Match:
    moves: np.ndarray
    width: np.ndarray
    relative_rms: np.ndarray
    resolved: np.ndarray

    @property
    def motion(self):
        return self.moves[0]

    def errors(self, probes=PROBES):
        return self.moves[1:]-self.motion-np.asarray(probes[1:])[:, None]

    def trusted(self):
        # Quality control for the two integer probes. Other displacements remain separate checks.
        return self.resolved[:3].all() and np.max(abs(self.errors()[:2])) <= 1.


def match(reference, target, ratio, probes=PROBES):
    """Fit each side in isolation. Pool nearby blurs, retaining photometric information on broad ramps."""
    require(reference.shape == target.shape == (17, 65) and .75 < ratio < 1.35 and probes[0] == 0.
            and np.max(np.abs(probes)) < 10., "invalid profile comparison")
    t = np.arange(-32., 33.)
    source = np.stack([np.interp(t*ratio, t, row) for row in reference])
    widths, offsets = np.arange(1, 34, 2), np.arange(-12, 13)
    blurred = np.stack([uniform_filter1d(source, w, axis=1, mode="nearest") for w in widths])
    # Use a common target window, including both flanks of the widest blur.
    samples = np.arange(11, 54)
    model = blurred[:, :, np.clip(samples[None, :]-offsets[:, None], 0, 64)]
    loc = samples[None, :]-np.asarray(probes)[:, None]
    i = np.floor(loc).astype(int)
    obs = target[:, i]*(i+1-loc)+target[:, i+1]*(loc-i)
    mm = np.sum(model**2, axis=-1)
    yy = np.sum(obs**2, axis=-1)
    xy = np.einsum("wdjs,dks->kwdj", model, obs, optimize=True)
    # Profile out a regularized additive brightness change per scan. A free gain and
    # offset (NCC) can make different translated ramps indistinguishable.
    diff = model.sum(-1)[None]-obs.sum(-1).T[:, None, :, None]
    cost = (mm[None]+yy.T[:, None, :, None]-2*xy-.7*diff**2/len(samples)).clip(min=0.)
    scores = np.stack([np.sort(cost[:, :, sl], axis=2)[:, :, :5].mean(2) for sl in ENDS], axis=2)
    loss = scores.min(-1).mean(-1)
    best = loss.min(1, keepdims=True)
    mass = np.exp(-(loss-best)/np.maximum(.12*best, .4))
    mass /= mass.sum(1, keepdims=True)
    z = np.einsum("kw,kwij->kij", mass, scores)
    a, b = np.indices(z.shape[:2])
    k = z.argmin(2)
    centre = z[a, b, k]
    left = z[a, b, np.maximum(0, k-1)]
    right = z[a, b, np.minimum(len(offsets)-1, k+1)]
    move = offsets[k]+.5*(left-right)/np.maximum(left+right-2*centre, 1.e-7)
    sigma = np.stack([np.median(obs[sl].std(-1), axis=0) for sl in ENDS], axis=1)
    rel = np.sqrt(centre/len(samples))/np.maximum(sigma, 1.)
    valid = ((abs(offsets[k]) < 12) & (sigma > 1.8) & (rel <= .6)).all(1)
    return Match(move, mass@widths, rel, valid)


def segment(raw, sign):
    """Original gradient selection. Fit the offsets of the two endpoint groups."""
    oriented = raw if sign > 0 else raw[:, :, ::-1]
    x, ok = tr.vertical_step(oriented.reshape(-1, 65), np.ones(len(raw)*17, bool))
    d = np.where(ok, x*sign, np.nan).reshape(-1, 17)
    return centres(d)


def centres(d):
    out = np.full((len(d), 2), np.nan)
    for k, sl in enumerate(ENDS):
        n = np.isfinite(d[:, sl]).sum(1)
        ii = np.flatnonzero(n >= 5)
        if len(ii):
            x = d[ii, sl]
            median = np.nanmedian(x, axis=1)
            good = (abs(x-median[:, None]) <= 2.).sum(1) >= 5
            out[ii[good], k] = median[good]
    return out


def midpoint(raw, sign):
    """A separate estimator for isolated steps, using only the native destination profile."""
    a = raw if sign > 0 else raw[:, :, ::-1]
    y = gaussian_filter1d(a.reshape(-1, 65).astype(float), 1., axis=1)
    flanks = np.stack([y[:, 2:10], y[:, -10:-2]], axis=1)
    dark, light = np.median(flanks, axis=2).T
    level = .5*(dark+light)
    cross = (y[:, 8:56] <= level[:, None]) & (y[:, 9:57] > level[:, None])
    x = np.argmax(cross, axis=1)+8
    i = np.arange(len(y))
    jump = light-dark
    step = y[i, x+1]-y[i, x]
    stable = flanks.std(2).max(1) < .08*jump
    # Reject visible intervening strokes, not just a second midpoint crossing.
    reversal = np.max(np.maximum.accumulate(y[:, 5:60], axis=1)-y[:, 5:60], axis=1)
    valid = ((cross.sum(1) == 1) & stable & (jump > 22.) & (step > 1.)
             & (abs(x-32) < 16) & (reversal < .12*jump))
    d = x-32.+(level-y[i, x])/np.maximum(step, 1.e-8)
    return centres(np.where(valid, d*sign, np.nan).reshape(-1, 17))


def candidates(g, c):
    """Project all named vertical pairs. Geometry and masks determine the coverage denominator."""
    inv = sweep.inventory(g)
    if inv is None:
        return None
    paths, points, locations, normals = inv
    xyz = points[:, ::-1]  # top to bottom, for either drawing direction
    quick = xyz[:, [0, 8, -1]].reshape(-1, 3)
    fr = np.arange(len(c.pts))
    q = c.project(g.core, np.repeat(fr, len(quick)), np.tile(quick, (len(fr), 1)))
    uv = q["uv"].reshape(len(fr), -1, 3, 2)
    live = (q["status"].reshape(len(fr), -1, 3) == 0).all(2)
    ok = live & (uv.min(2) >= [36., 9.]).all(2) & (uv.max(2) < [1884., 1071.]).all(2)
    ok &= (np.ptp(uv[:, :, :, 1], axis=2) >= 70.) & (np.ptp(uv[:, :, :, 0], axis=2) < 90.)
    jj, indices = np.where(ok)
    if not len(jj):
        return None
    face = sweep.ptz_conflicts.incidence(g, c, jj, uv[jj, indices, 1], locations[indices], normals[indices])
    after, before = np.minimum(len(fr)-1, jj+1), np.maximum(0, jj-1)
    speed = (uv[after, indices, 1, 0]-uv[before, indices, 1, 0])/np.maximum(after-before, 1)
    centre = c.project(g.core, jj, xyz[indices, 8], jac=True)
    tangent = np.cross([0., 0., 1.], np.c_[normals[indices], np.zeros(len(jj))])
    horizontal = np.einsum("nij,nj->ni", centre["jacobian_xyz"], tangent)
    vertical = uv[jj, indices, -1]-uv[jj, indices, 0]
    scale = abs(horizontal[:, 0]-horizontal[:, 1]*vertical[:, 0]/vertical[:, 1])
    use = ((face > .001) & live[after, indices] & live[before, indices] & (scale > 1.)
           & (centre["status"] == 0))
    if not use.any():
        return None
    js, ix = jj[use], indices[use]
    p = c.project(g.core, np.repeat(js, 17), xyz[ix].reshape(-1, 3))
    trace = p["uv"].reshape(-1, 17, 2)
    d = np.gradient(trace, axis=1)
    slopes = d[:, :, 0]/np.where(abs(d[:, :, 1]) > .01, d[:, :, 1], np.nan)
    require(not p["status"].any(), "lost upright")
    return js, paths[ix], np.where(ix%2 == 0, -1, 1), speed[use], scale[use], trace, slopes


def capture(v, c, sites):
    """Keep only one shot's luma strips in memory. Compare on the unaltered native clock."""
    j, _, _, _, _, uv, slopes = sites
    mask = panel.edges.mask_data(v)
    raw = np.zeros((len(j), 17, 65), np.uint8)
    safe = np.zeros(len(j), bool)
    seen = []
    for start, end in panel.edges.intervals(np.isin(np.arange(len(c.pts)), j)):
        for i, planes, gate in frames(v.w, c.pts[start:end]):
            frame = start+i
            lo, hi = np.searchsorted(j, [frame, frame+1])
            if lo == hi:
                continue
            seen.append(frame)
            boxes = panel.edges.occlusions(v, c, mask, frame, gate)
            lines = np.zeros(((hi-lo)*17, 7))
            lines[:, 2] = 1.
            lines[:, 4:6] = uv[lo:hi].reshape(-1, 2)
            lines[:, 6] = slopes[lo:hi].ravel()
            valid, pixels = tr.vertical_profiles(planes[0], boxes, lines)
            safe[lo:hi] = valid.reshape(-1, 17).all(1)
            raw[lo:hi] = pixels.reshape(-1, 17, 65)
    require(np.array_equal(seen, np.unique(j)), "missing upright timestamps")
    return raw, safe


def upright_records(g, c, sites, raw, safe):
    """One row per visible side and exposure. Never use the destination midpoint to select a match."""
    j, paths, signs, speed, scale, uv, _ = sites
    for pid in np.unique(paths):
        pick = np.flatnonzero(paths == pid)
        k = g.keys[pid]
        sign = signs[pick[0]]
        label = k.split("::")[0].split("/")[-1]
        gradient = segment(raw[pick], sign)
        centre = midpoint(raw[pick], sign)
        good = safe[pick] & np.isfinite(gradient).all(1)
        refs = np.flatnonzero(good & (abs(speed[pick]) < 5.))
        for n, i in enumerate(pick):
            item = dict(panel=label, path=int(pid), side="left" if sign < 0 else "right", frame=int(j[i]),
                        pts=int(c.pts[j[i]]), x=uv[i, 8, 0], y=uv[i, 8, 1], speed=speed[i])
            if not safe[i]:
                yield dict(item, reason="masked")
                continue
            if good[n]:
                item["gradient"] = gradient[n].mean()
            if np.isfinite(centre[n]).all():
                item["midpoint"] = centre[n].mean()
            if not len(refs):
                yield dict(item, reason="no_anchor")
                continue
            rel = scale[i]/scale[pick[refs]]
            choices = np.flatnonzero((refs != n) & (rel >= .8) & (rel <= 1.2))
            if not len(choices):
                yield dict(item, reason="scale_or_self")
                continue
            # Prefer similar scale and small residual motion, then proximity in the same shot.
            score = (abs(np.log(rel))+.02*abs(speed[pick[refs]])+.00025*abs(j[i]-j[pick[refs]]))
            a = refs[choices[np.argmin(score[choices])]]
            ref = pick[a]
            ratio = scale[i]/scale[ref]
            found = match(raw[ref], raw[i], 1./ratio)
            error = abs(found.errors())
            estimate = ratio*gradient[a]+found.motion
            item.update(reference=int(c.pts[j[ref]]), ratio=ratio, ref_speed=speed[ref],
                        upper=estimate[0], lower=estimate[1], profile=estimate.mean(),
                        blur=found.width[0], rms=found.relative_rms[0].max(),
                        test=error[:2].max(), fractional=error[2:].max(),
                        fractional_ok=int(found.resolved[3:].all()))
            if np.isfinite(centre[[n, a]]).all():
                item["transfer_error"] = np.mean(centre[n]-ratio*centre[a]-found.motion)
            reason = "accepted" if found.trusted() else ("unresolved" if not found.resolved[0] else "unstable")
            yield dict(item, reason=reason)


@dataclass
class Link:
    part: str
    frame: int
    reference: int
    stations: np.ndarray
    ratio: float
    slope: np.ndarray
    shift: np.ndarray
    anchor: np.ndarray


def pair_results(left, right):
    """Measure both signs of a size change and a common translation on independent sides."""
    dl, dr = left.moves.mean(1), right.moves.mean(1)
    width = dr[0]-dl[0]
    return dict(profile=width, expand=dr[1]-dl[2]-width, shrink=dr[2]-dl[1]-width,
                translate=.5*((dr[1]-dr[0])+(dl[1]-dl[0])),
                fractional=dr[3]-dl[4]-width, accepted=int(left.trusted() and right.trusted()),
                valid=int(left.resolved[0] and right.resolved[0]),
                worst=max(abs(left.errors()[:2]).max(), abs(right.errors()[:2]).max()),
                independent=max(abs(left.errors()[2:]).max(), abs(right.errors()[2:]).max()),
                independent_ok=int(left.resolved[3:].all() and right.resolved[3:].all()))


def panel_links(v, g, c, plan, label, data):
    """Reuse the exact earlier QR schedule. Form only relative measurements from the matched profiles."""
    metres = v.w["metres"]
    plane = panel.Plane.create(g, label)
    pattern = panel.sections(g, plane, label, plan, metres)
    groups, sz = pattern[:2]
    idx = data["idx"]
    require(np.array_equal(data["pts"], c.pts[idx]) and np.array_equal(data["sz"], sz),
            "changed native panel profiles")
    uv, sl, scale, _ = panel.geometry(g, c, pattern, idx, metres)
    delta, _ = panel.read_sections(data, pattern, scale, plan)
    next_frame, prev = np.minimum(len(c.pts)-1, idx+1), np.maximum(0, idx-1)
    speed = (panel.screen(g, c, sz, next_frame)["uv"][:, :, 0]-panel.screen(g, c, sz, prev)["uv"][:, :, 0])
    speed /= np.maximum(1, next_frame-prev)[:, None]
    info = dict(name=v.name, pg=v.pg, mount=v.mount, panel=label)
    records, links = [], []
    for features in (("qr_left", "qr_right"), ("left",), ("right",)):
        hh = np.concatenate([np.arange(groups[k].start, groups[k].stop) for k in features])
        safe = data["safe"][:, hh].all(1)
        dx = np.median(speed[:, hh], axis=1)
        low = np.flatnonzero(safe & (abs(dx) < 5.))
        if not len(low):
            continue
        ref = low[np.argmin(abs(dx[low]))]
        pitch = np.array([np.median(scale[:, groups[k], 0], axis=1) for k in features]).T
        for i in np.flatnonzero(safe):
            if i == ref:
                continue
            ratio = pitch[i]/pitch[ref]
            if np.min(ratio) < .8 or np.max(ratio) > 1.2:
                continue
            measured = []
            for k, part in enumerate(features):
                sub = groups[part]
                found = match(data["raw"][ref, sub], data["raw"][i, sub], 1./ratio[k])
                measured.append(found)
                if not found.trusted():
                    continue
                h = sub.start+np.array([3, 13])
                anchor = centres(delta[ref:ref+1, sub])[0]
                links.append(Link(part, int(idx[i]), int(idx[ref]), h, ratio[k],
                                  sl[np.ix_([i, ref], h)], found.motion, anchor))
            if len(features) == 2:
                records.append(dict(info, frame=int(idx[i]), pts=int(c.pts[idx[i]]),
                                    reference=int(c.pts[idx[ref]]), speed=dx[i], **pair_results(*measured)))
    return sz, links, records


def short_sections(g, c, ledger, segments):
    """Read only the declared top and bottom print supports when the full upright has no anchor."""
    select = np.flatnonzero((ledger["reason"] == "no_anchor") & np.isin(ledger["panel"], list(segments)))
    if not len(select):
        return None
    select = select[np.argsort(ledger["frame"][select], kind="stable")]
    pid, j = ledger["pid"][select], ledger["frame"][select]
    unique, inv = np.unique(pid, return_inverse=True)
    points = []
    for k in unique:
        key = g.keys[k]
        label = key.split("::")[0].split("/")[-1]
        (a, b), (u, v) = segments[label]
        require(0 < a < b < .5 < u < v < 1., "invalid visible panel sections")
        heights = np.r_[np.linspace(a, b, 7), np.linspace(b, u, 5)[1:-1], np.linspace(u, v, 7)]
        ends = g.exact(key, np.array([0., 1.]))
        points.append(g.exact(key, heights if ends[0, 2] > ends[1, 2] else 1.-heights))
    q = c.project(g.core, np.repeat(j, 17), np.stack(points)[inv].reshape(-1, 3))
    trace = q["uv"].reshape(-1, 17, 2)
    d = np.gradient(trace, axis=1)
    slopes = d[:, :, 0]/np.where(abs(d[:, :, 1]) > .01, d[:, :, 1], np.nan)
    valid = ((q["status"].reshape(-1, 17) == 0).all(1) & (trace.min(1) >= [36., 9.]).all(1)
             & (trace.max(1) < [1884., 1071.]).all(1))
    for sl in ENDS:
        valid &= np.ptp(trace[:, sl, 1], axis=1) >= 6.
    if not valid.any():
        return None
    ix = select[valid]
    sign = np.where(ledger["side"][ix] == "left", -1, 1)
    # Ratio only, at a fixed station, recovered from the same horizontal derivative as the main survey.
    xyz = np.stack(points)[inv[valid], 8]
    p = c.project(g.core, j[valid], xyz, jac=True)
    s = np.array([np.mean(np.array(g.paths[g.keys[k]]["vertices"])[:, 0]) for k in unique])
    top = next(k for k, r in g.paths.items() if r["kind"] == 7 and r["label"] == "board.top")
    tangent = g.at(top, s % g.period)[1][inv[valid]]
    horizontal = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent/np.linalg.norm(tangent, axis=1)[:, None])
    pitch = abs(horizontal[:, 0]-slopes[valid, 8]*horizontal[:, 1])
    require(not p["status"].any() and np.isfinite(pitch).all() and (pitch > 0.).all(), "invalid short edge")
    return j[valid], pid[valid], sign, ledger["speed"][ix], pitch, trace[valid], slopes[valid]


def opposite(yuv, separation):
    """Outer panel left darkens, inner white frame brightens. Require a blue interval between the two."""
    x = np.arange(65)-32
    y = gaussian_filter1d(yuv[:, 0].astype(float), 1., axis=1)
    blue = yuv[:, 1].astype(float)-yuv[:, 2]
    grad = np.gradient(y, axis=1)
    outer = np.argmin(np.where(abs(x) <= 3, grad, np.inf), axis=1)
    inner = np.argmax(np.where(abs(x-separation[:, None]) <= 4., grad, -np.inf), axis=1)
    i = np.arange(len(y))
    centre = (inner+outer)//2
    drop = y[i, outer-4]-y[i, centre]
    rise = y[i, np.minimum(64, inner+2)]-y[i, centre]
    saturation = blue[i, centre]-blue[i, outer-4]
    valid = ((abs(outer-32) <= 2) & (abs(inner-32-separation) <= 3.5) & (inner-outer >= 6)
             & (grad[i, outer] < -1.6) & (grad[i, inner] > 1.6)
             & (drop >= 14.) & (rise >= 10.) & (saturation >= 3.))
    return valid, outer-32, inner-32, drop, rise, saturation


def inspect_rows(v, c, checks):
    """Raw pixel test at the original reading, with visibility and same-frame repeat support."""
    pending = {}
    for row in checks:
        x, y = row["x"], row["y"]
        if "alternative" not in row or abs(row["alternative"]) > 3. or not 7. <= row["model_x"]-x <= 24.:
            continue
        row["identity"] = "outside"
        if x >= 9. and x < 1886. and 3. <= y < 1077.:
            pending.setdefault(row["frame"], []).append(row)
    if not pending:
        return
    mask = panel.edges.mask_data(v)
    for start, end in panel.edges.intervals(np.isin(np.arange(len(c.pts)), list(pending))):
        for i, planes, gate in frames(v.w, c.pts[start:end]):
            group = pending.get(start+i)
            if not group:
                continue
            boxes = panel.edges.occlusions(v, c, mask, start+i, gate)
            xy = np.array([[r["x"], r["y"]] for r in group])
            clear = np.zeros(len(group), bool) if boxes is None else ~panel.edges.footprint(
                xy+[12., 0.], np.array([21., 3.]), boxes)
            # Scores, including the derivative support, use only [-8, +33].
            grid = (xy[:, None, None]+np.arange(-1., 2.)[:, None, None]*[0., 1.]
                    +np.arange(-32., 33.)[:, None]*[1., 0.])
            pixels = np.median(tr.strip(planes, grid), axis=1)
            sep = np.array([r["model_x"]-r["x"] for r in group])
            found, outer, inner, dark, rise, blue = opposite(pixels, sep)
            for k, row in enumerate(group):
                if not clear[k]:
                    row["identity"] = "masked"
                    continue
                row.update(outer=outer[k], inner=inner[k], drop=dark[k], rise=rise[k], blue=blue[k])
                repeated = np.any(clear & found & (abs(xy[:, 1]-xy[k, 1]) >= 6.) &
                                  np.array([r["batch"] == row["batch"] for r in group]))
                row["identity"] = "outer_left" if found[k] and repeated else ("single" if found[k] else "unclear")
