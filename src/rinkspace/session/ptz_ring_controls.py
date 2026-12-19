"""Material-specific crossing traces and independent horizontal tangencies, on the native clock."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import linprog, minimize

from . import ptz_ice_contact as contact, ptz_ring_scale as ring, ptz_panel_depth as base
from ..review import ptz_ring_controls as image
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_replay import arrays


def dips(w):
    """Signed luma troughs. Blank, one-sided, edge-of-window and non-ice samples stay unavailable."""
    y = gaussian_filter1d(w["raw"].astype("f")/len(image.FAN), 1.4)
    d = .5*(y[..., :-22]+y[..., 22:])-y[..., 11:-11]
    k = d.argmax(-1).clip(1, d.shape[-1]-2)
    def at(a, offset):
        return np.take_along_axis(a, (k+offset)[..., None], axis=-1)[..., 0]
    left, amp, right = [at(d, h) for h in (-1, 0, 1)]
    sub = .5*(right-left)/np.maximum(2.*amp-left-right, 1.e-5)
    dy = k-11+np.clip(sub, -.5, .5)
    shoulder = np.minimum(at(y, 0), at(y, 22))-at(y, 11)
    rival = np.fmin(w["rival"], abs(w["y"]-w["y"][:, ::-1]))
    found = (w["safe"] & (at(y, 11) > 98.) & (amp < 45.) & (amp >= 1.35)
             & (shoulder > 1.) & (abs(dy) < 9.5))
    seed = found & (rival > 8.+abs(dy))
    return NS(found=found, seed=seed, dy=dy, amp=amp, rival=rival)


def arms(x, y, use):
    """Fit signed residual, never the nominal curve, between two independently visible arms."""
    left, right = use & (x < 0.), use & (x > 0.)
    def side(mask):
        if mask.sum() < 2:
            return None
        t, d = x[mask], y[mask]
        loc = np.median(d)
        stable = abs(d-loc) <= 2.5
        if stable.sum() < 2 or np.ptp(t[stable]) < 16.:
            return None
        return np.median(t[stable]), np.median(d[stable])
    a, b = side(left), side(right)
    if a is None or b is None:
        return None
    slope = (b[1]-a[1])/(b[0]-a[0])
    offset = a[1]-slope*a[0]
    if abs(slope) > .024 or abs(a[1]-b[1]) > 5.:
        return None
    inside = use & (abs(y-offset-slope*x) <= 2.)
    if (inside & left).sum() < 2 or (inside & right).sum() < 2:
        return None
    t, d = x[inside], y[inside]
    scatter = np.median(abs(d-offset-slope*t))
    if scatter > 1.3:
        return None
    return offset, slope, t.min(), t.max(), scatter, len(t)


def track(w):
    """Follow both branches through a crossing. The shared dark pixels cannot train either arm."""
    r = dips(w)
    count = len(w["frame"])
    width = len(image.OFF)
    fit = np.full((count, 2, 6), np.nan)
    for i, k in zip(*np.where(r.seed[:, :, :width].sum(-1) >= 4)):
        a = arms(image.OFF, r.dy[i, k, :width], r.seed[i, k, :width])
        if a is not None:
            fit[i, k] = a
    valid = np.isfinite(fit[..., 0])
    live = np.zeros_like(valid)
    for k in (0, 1):
        take = np.flatnonzero(valid[:, k])
        votes = contact.repeated(w["frame"][take], w["branch"][take], fit[take, k, 0])
        live[take, k] = votes >= 2
    dx = w["x"][:, None]-w["centre"][:, 0, None, None]
    delta = fit[:, :, 0, None]+fit[:, :, 1, None]*dx
    predicted = w["y"]+delta
    supported = (live[:, :, None] & (dx >= fit[:, :, 2, None]) & (dx <= fit[:, :, 3, None])
                 & np.isfinite(predicted))
    clean = r.seed & supported & (abs(r.dy-delta) <= 2.)
    # The other tracked branch may move closer after fitting. Keep that veto independent
    # of any downstream preference for either material.
    gap = abs(w["y"]+r.dy-predicted[:, ::-1])
    clean &= ~supported[:, ::-1] | (gap > 9.)
    clean &= ~(clean & clean[:, ::-1] & (abs(np.diff(w["y"]+r.dy, axis=1)) < 9.))
    r.fit, r.live, r.delta, r.direct = fit, live, delta, clean
    r.inferred = supported & ~clean
    return r


def recover_columns(w, r, metres_per_station):
    """Verify a separated near-line address locally if the crossing itself is inaccessible."""
    n = len(image.OFF)
    separated = r.seed[:, 0] & (r.rival[:, 0] > 12.+abs(r.dy[:, 0]))
    # If the arc is visible use its measured correction as a second, independent veto.
    arc_gap = abs(w["y"][:,0]+r.dy[:,0]-w["y"][:,1]-r.delta[:,1])
    separated &= ~np.isfinite(arc_gap) | (arc_gap > 12.)
    votes = np.zeros_like(w["source"])
    for i, h in zip(*np.where((w["source"] >= 0) & separated[:, n:] & ~r.live[:, :1])):
        u = h+n
        off = w["x"][i,u]-w["centre"][i,0]
        x = image.OFF-off
        y = r.dy[i,0,:n]-r.dy[i,0,u]
        k = (separated[i,:n] & (off*image.OFF > 0.) & (abs(x) >= 12.) & (abs(x) <= 115.)
             & (abs(y) < 1.75))
        if k.sum() < 3 or x[k].min() > 0. or x[k].max() < 0. or np.ptp(x[k]) < 48.:
            continue
        slope, bias = np.polyfit(x[k], y[k], 1)
        if abs(slope) > .025 or abs(bias) > 1.25 or y[k].std() > 1.:
            continue
        frame = abs(w["frame"]-w["frame"][i])
        a = (frame > 0) & (frame <= 4) & (w["branch"] == w["branch"][i])
        ds = abs(w["station"][a,0,:n]-w["station"][i,0,u])*metres_per_station
        dy = abs(r.dy[a,0,:n]-r.dy[i,0,u])
        seen = (separated[a,:n] & (ds <= .24) & (dy <= 2.5)).any(1)
        votes[i,h] = len(np.unique(w["frame"][a][seen]))
    return votes


def source_pairs(v, w, r, z, far, minimum_gap):
    """Use only exact prior columns, with distinct estimates for direct and inferred near readings."""
    lookup = {int(row["column"]):row for row in far if row["name"] == v.name and int(row["ring"])}
    if not lookup:
        return []
    used = {}
    for i, u in zip(*np.where(w["source"] >= 0)):
        col = int(w["source"][i, u])
        require(col in lookup and z["frame"][col] == w["frame"][i], "wrong far pair")
        used[col] = i, u+len(image.OFF)
    d = ring.bands(z)
    ok = ring.accepted(z, d)
    model, truth = ring.contrasts(z["edge"].astype(float)), ring.contrasts(d["fit"])
    samples = []
    for col, item in lookup.items():
        require(ok[col] and int(item["pts"]) == z["pts"][col], "lost four edges")
        row = dict(**ring.identity(v), column=col, pts=int(item["pts"]), frame=int(item["frame"]),
                   x=float(item["x"]), prior=int(item["bracket"]), status="outside")
        samples.append(row)
        if col not in used:
            continue
        i, h = used[col]
        require(abs(w["x"][i, h]-row["x"]) < .001, "different column")
        # A propagated reading always needs two visible arms and a clear contemporaneous pixel footprint.
        row.update(status="unresolved", branch=int(w["branch"][i]), arc=int(r.live[i, 1]))
        segment = r.segment[i, h-len(image.OFF)] >= 2
        if not w["safe"][i, 0, h] or not (segment or r.direct[i, 0, h] or r.inferred[i, 0, h]):
            continue
        direct = segment or r.direct[i, 0, h]
        near = (r.dy if direct else r.delta)[i, 0, h]
        low, high = float(item["predicted_y"]), w["y"][i, 0, h]
        far_err = float(item["observed_y"])-low
        edge = z["edge"][col]+d["fit"][col]
        if high-low < minimum_gap or low+far_err >= edge[0]-5. or high+near <= edge[-1]+5.:
            row["status"] = "not_bracketing"
            continue
        shift, scale, _ = ring.estimate(model[col, 0], low, high, far_err, near)
        row.update(status="segment" if segment else "direct" if direct else "inferred",
                   votes=int(r.segment[i, h-len(image.OFF)]), near=near, far=far_err,
                   mid=truth[col, 0], predicted=shift, mid_left=truth[col, 0]-shift,
                   span=truth[col, 1], span_left=truth[col, 1]-scale*model[col, 1],
                   arc_shift=r.delta[i, 1, h] if r.live[i, 1] else None)
    return samples


def horizontal(a):
    """Free quadratic through per-row outward rises. The two ends share no fit or origin."""
    u, v = image.U, image.V
    s = gaussian_filter1d(gaussian_filter1d(a.astype("f"), .85, axis=1), 1.35, axis=2)
    valid = minimum_filter1d(minimum_filter1d(a, 7, axis=1), 19, axis=2)[:, :, 5:-5] > 85
    score = np.where(valid, s[:, :, 10:]-s[:, :, :-10], 0.)
    k = score.argmax(2).clip(1, score.shape[2]-2)
    i = np.arange(len(k))[:, None]
    j = np.arange(len(v))
    left, amp, right = (score[i, j, k+h] for h in (-1, 0, 1))
    pos = u[k+5]+np.clip(.5*(right-left)/np.maximum(2.*amp-left-right, 1.e-5), -.5, .5)
    good = (amp >= 3.5) & (amp < 65.) & (pos > -43.) & (pos < 21.) & (abs(v) <= 32.)
    # Select a curved arc, resisting unrelated dim edges towards the corners.
    design = np.stack([np.ones_like(v), v/20., (v/20.)**2], 1)
    def solve(weights):
        h = design.T @ (weights[:, :, None]*design)
        b = (weights*pos) @ design
        return np.linalg.solve(h+1.e-6*np.eye(3), b[..., None])[..., 0]
    weights = good*np.sqrt(np.maximum(amp, 0.))*np.exp(-.5*(v/14.)**2)
    for limit in (12., 6., 3.5, 3., 3.):
        coef = solve(weights)
        error = abs(pos-coef@design.T)
        weights = good*np.sqrt(np.maximum(amp, 0.))/(1.+(error/limit)**4)
    b0, b1, b2 = coef.T
    v0 = -.5*b1/np.minimum(b2, -.1)
    t = b0+.5*b1*v0
    y = v0*20.
    near = (abs(v-y[:, None]) < 19.) & good & (error <= 3.)
    arms = np.minimum((near & (v < y[:, None]-3.)).sum(1), (near & (v > y[:, None]+3.)).sum(1))
    rms = np.sqrt((near*error**2).sum(1)/np.maximum(near.sum(1), 1))
    contrast = (near*amp).sum(1)/np.maximum(near.sum(1), 1)
    ok = ((arms >= 5) & (near.sum(1) >= 16) & (abs(y) < 19.) & (abs(t) < 19.)
          & (b2 < -5.) & (b2 > -120.) & (rms < 1.8) & (contrast >= 4.))
    return NS(t=t, y=y, ok=ok, rms=rms, curve=-b2, contrast=contrast, arms=arms)


def vertical(a, fraction=.5):
    """Extrapolate the zero length of independent vertical chords at a photometric level."""
    u, v = image.U, image.V
    s = gaussian_filter1d(gaussian_filter1d(a.astype("f"), .85, axis=2), 1.20, axis=1)
    mask = minimum_filter1d(minimum_filter1d(a, 9, axis=1), 7, axis=2) > 85
    def field(left, right):
        subset = (u >= left) & (u <= right)
        valid = mask[:, :, subset]
        return (s[:, :, subset]*valid).sum(2)/np.maximum(1, valid.sum(2)), valid.sum(2)
    dark, ni = field(-35., -23.)
    light, no = field(18., 28.)
    i = np.arange(len(a))
    contrast = light-dark
    use = (ni >= 6) & (no >= 6)
    centre = np.where(use & (abs(v) <= 20), contrast, -np.inf).argmax(1)
    zone = use & (abs(v-centre[:, None]-v[0]) <= 5)
    pivot = ((dark+fraction*contrast)*zone).sum(1)/np.maximum(zone.sum(1), 1)
    valid = (zone.sum(1) >= 6) & (contrast[i, centre] > 5.) & (contrast[i, centre] < 70.)
    # Locate both boundaries of a connected interior, without using any row-wise X edge.
    k = (u >= -38.) & (u <= 13.)
    d = s[:, :, k]-pivot[:, None, None]
    avail = mask[:, :, k]
    inside = (d < 0.) & avail
    j = np.arange(len(v))[None, :, None]
    seed = np.where(inside & (abs(v[:, None]) <= 23.), abs(j-centre[:, None, None]), 100).argmin(1)
    low = np.where(~inside & (j <= seed[:, None]), j, -1).max(1)
    high = np.where(~inside & (j >= seed[:, None]), j, len(v)).min(1)
    good = (low >= 0) & (high < len(v)) & (high-low >= 6) & (high-low <= 59)
    x = u[k]
    def at(f, h):
        return f[i[:, None], h.clip(0, len(v)-1), np.arange(len(x))]
    good &= at(avail, low) & at(avail, high) & valid[:, None]
    def subpixel(h, step):
        level = at(d, h)
        return h+step*np.clip(level/np.maximum(level-at(d, h+step), .01), 0, 1)
    top, bottom = subpixel(low, 1), subpixel(high, -1)
    half2 = ((bottom-top)/2.)**2
    good &= (half2 > 9.) & (half2 < 760.)
    # Local expansion X = t - k*(L/2)^2. No diameter or radius from the camera fit.
    w = good.astype(float)
    for radius in (6., 4., 3., 3.):
        n = np.maximum(w.sum(1), 1.)
        u0, b0 = w@x/n, (w*half2).sum(1)/n
        diff = half2-b0[:, None]
        kappa = -(w*diff@x)/np.maximum((w*diff**2).sum(1), 1.)
        t = u0+kappa*b0
        err = abs(x-t[:, None]+kappa[:, None]*half2)
        w = good/(1.+(err/radius)**4)
    trusted = good & (err < 3.)
    spread = np.where(trusted, x, -np.inf).max(1)-np.where(trusted, x, np.inf).min(1)
    near = (trusted & (x > t[:, None]-12.)).sum(1)
    ok = ((trusted.sum(1) >= 10) & (spread > 12.) & (near >= 3) & (abs(t) < 23.)
          & (kappa > .012) & (kappa < .3))
    return NS(t=t, ok=ok, kappa=kappa, count=trusted.sum(1))


def ends(z):
    """Keep all attempts, including weak, singly visible and mutually inconsistent tips."""
    n = len(z["ends"])
    keys = "t y rms contrast curve arms chord lower upper dx dy spread disagreement rival"
    r = NS(**{k:np.full(n, np.nan) for k in keys.split()})
    r.reason = np.where(z["status"] == 0, "mask", "footprint").astype("U20")
    r.votes, r.other = np.zeros(n, int), np.full(n, -1, int)
    for split in range(0, n, 128):
        k = np.arange(split, min(split+128, n))
        k = k[z["status"][k] == 2]
        if not len(k):
            continue
        a = z["raw"][k]
        step, pitch = z["ends"][k, 7:].T
        h = horizontal(a)
        lo, b, hi = (vertical(a, f) for f in (.45, .50, .55))
        for name in ("t", "y", "rms", "contrast", "curve", "arms"):
            getattr(r, name)[k] = getattr(h, name)
        side = z["ends"][k, 1]
        r.chord[k], r.lower[k], r.upper[k] = (q.t*side*step for q in (b, lo, hi))
        r.dx[k], r.dy[k] = h.t*side*step, h.y*pitch
        gap = abs(h.t-b.t)*step
        spread = (hi.t-lo.t)*step
        r.spread[k], r.disagreement[k] = spread, gap
        r.reason[k] = np.select([~h.ok, ~b.ok, gap > 8., ~lo.ok | ~hi.ok | (spread < 0.) | (spread > 12.)],
                                ["row_shape", "chord_shape", "disagreement", "unstable_level"], "check")
    return r


def certify(g, c, z, r):
    """Veto close material and require separate corroborating exposures of the same end."""
    j, side, _, x, y = z["ends"][:, :5].T
    j = j.astype(int)
    require(np.array_equal(c.pts[j], z["pts"]), "changed horizontal clock")
    k = np.flatnonzero(r.reason == "check")
    if len(k):
        uv = np.c_[x[k]+r.dx[k], y[k]+r.dy[k]]
        r.rival[k], r.other[k] = image.tr.edges.other_ice(g, c, j[k], uv, [int(z["pid"])])
        r.reason[k[r.rival[k] <= 7.]] = "rival"
        k = k[r.rival[k] > 7.]
        r.votes[k] = contact.repeated(j[k], side[k], r.dx[k]/3.)
        r.reason[k] = np.where(r.votes[k] >= 2, "direct", "isolated")
    r.ok = r.reason == "direct"
    r.pairs = matching(j, side, r.ok)
    # Sensitivity only. Do not condition admission on passing an artificially shifted crop.
    r.recenter = np.full(len(j), np.nan)
    live = np.flatnonzero(r.ok)
    for start in range(0, len(live), 128):
        q = live[start:start+128]
        px = z["raw"][q]
        offsets = []
        for shift in (-4, 4):
            moved = np.roll(px, shift, axis=2)
            if shift > 0:
                moved[:, :, :shift] = 0
            else:
                moved[:, :, shift:] = 0
            a = horizontal(moved)
            offsets.append(np.where(a.ok, abs(a.t-shift-r.t[q])*z["ends"][q,7], np.nan))
        r.recenter[q] = np.maximum(*offsets)
    return r


def matching(j, side, ok):
    """Both extrema must be seen in this very exposure, once and only once."""
    left, right = (np.flatnonzero(ok & (side == s)) for s in (-1, 1))
    require(all(len(np.unique(j[k])) == len(k) for k in (left, right)), "duplicate end")
    _, a, b = np.intersect1d(j[left], j[right], return_indices=True)
    return np.c_[left[a], right[b]]


def branches(job, w, trace):
    """Only separated pixels enter the update. Extra columns enter only on previously untracked arms."""
    require(np.array_equal(job.c.pts[w["frame"]], w["pts"]), "changed crossing clock")
    out = {}
    for a, key in enumerate(("line", "arc")):
        k, u = np.where(trace.direct[:, a, :len(image.OFF)])
        if a == 0:
            i, h = np.where(trace.segment >= 2)
            k, u = np.r_[k, i], np.r_[u, h+len(image.OFF)]
        if len(k):
            j = w["frame"][k]
            x = w["x"][k, u].astype(float)
            ids = np.full(len(k), w["paths"][a])
            r = contact.address(job.g, job.c, j, x, ids, w["station"][k, a, u].astype(float))
            r.err = w["y"][k, a, u]+trace.dy[k, a, u]-r.y
            out[key] = r
    return out


def tangent(job, z, r):
    """At the extremum dx/dstation vanishes. Only the X component is observed here."""
    k = np.flatnonzero(r.ok)
    if not len(k):
        return
    j, side, t, x = z["ends"][k, :4].T
    j = j.astype(int)
    pid = int(z["pid"])
    key = job.g.keys[pid]
    xyz = job.g.exact(key, t)
    p = job.c.project(job.g.core, j, xyz, jac=True)
    require(not p["status"].any() and np.allclose(p["uv"][:, 0], x, atol=.001, rtol=0.), "changed tangent")
    centre = job.g.paths[key]["parameters"]
    world = p["jacobian_xyz"][:, 0]/(1000.*job.m)
    radial = (world[:, :2]*(xyz[:, :2]-centre[:2])).sum(1)/centre[3]
    return NS(j=j, xyz=xyz, x=x, side=side, err=r.dx[k], chord=r.chord[k],
              n=np.tile([1., 0.], (len(k), 1)), key=key, t=t,
              pairs=np.searchsorted(k, r.pairs), columns=np.c_[r.dx[k], world, radial])


def response(job, evidence, tip):
    r = evidence.get("ring")
    row = contact.contrast(job, r) if r else ring.identity(job.v)
    if tip is None:
        return row
    for sign, label in ((-1, "left"), (1, "right")):
        a = tip.columns[tip.side == sign]
        if len(a):
            row.update({label+"_"+k:v for k, v in zip(("err", "x", "y", "z", "r"), np.median(a, axis=0))})
    if not len(tip.pairs):
        return row
    l, h = tip.pairs.T
    centre = .5*(tip.columns[l]+tip.columns[h])
    for name, value in (("centre", centre), ("diameter", tip.columns[h]-tip.columns[l])):
        row.update({name+"_"+k:v for k, v in zip(("err", "x", "y", "z", "r"), np.median(value, axis=0))})
    row["centre_n"] = len(l)
    row["chord_centre"] = np.median(.5*(tip.chord[l]+tip.chord[h]))
    row["chord_diameter"] = np.median(tip.chord[h]-tip.chord[l])
    if r is None or not len(r.pairs):
        return row
    den = contact.bilateral(r.n[:, 0], r.pairs)
    jj = r.j[4*r.pairs[:, 0]]
    k = (abs(den) > .002) & np.isin(jj, tip.j[l])
    if k.any():
        equiv = contact.bilateral(r.err, r.pairs)[k]/den[k]
        q = np.searchsorted(tip.j[l], jj[k])
        row.update({"matched_"+key:val for key,val in ring.summarise(
            jj[k], indirect=equiv, direct=centre[q, 0], difference=centre[q, 0]-equiv).items()})
    return row


def measure(v, out, cfg, spec, setup):
    c = ring.lens.selected_camera(v, out.parent/"lens_depth")
    g = ring.image.field(v.w)
    g.core.motion_projection_threads = 1
    job = NS(v=v, g=g, c=c, m=v.w["metres"])
    name = v.name+".npz"
    evidence, z = {}, {}
    if "scans/"+name in setup.baseline["files"]:
        z = arrays(out.parent/"ring_scale"/"scans"/name)
        old = arrays(out.parent/"ice_contact"/"scans"/name)
        a = contact.controls(v, g, c, z, old, cfg, spec)
        evidence = contact.readings(job, z, old, a, cfg, spec)
    w = image.cross_scan(v, c, out/"junctions", setup.parent, cfg, [s for s in setup.rivals if s["name"] == v.name])
    u = track(w)
    line = np.asarray(g.paths[g.keys[w["paths"][0]]]["parameters"])
    u.segment = recover_columns(w, u, np.linalg.norm(line[3:6]-line[:3])*job.m)
    fields = branches(job, w, u)
    checks = source_pairs(v, w, u, z, setup.far, spec["line_min_gap_px"])
    raw = image.end_scan(v, c, out/"ends", setup.parent, cfg)
    r = certify(g, c, raw, ends(raw))
    tip = tangent(job, raw, r)
    row = response(job, evidence, tip)
    support = dict(**ring.identity(v), junctions=len(w["frame"]), both=int(u.live.all(1).sum()),
                   windows=len(r.ok), tips=int(r.ok.sum()), pairs=len(r.pairs),
                   left=int((r.ok & (raw["ends"][:,1] < 0)).sum()),
                   four_frames=len(np.unique(evidence["ring"].j)) if "ring" in evidence else 0)
    for a, key in enumerate(("line", "arc")):
        support[key+"_tracks"] = int(u.live[:, a].sum())
        support[key+"_direct"] = len(fields[key].j) if key in fields else 0
    for mode in ("direct", "segment", "inferred"):
        active = [t for t in checks if t["status"] == mode]
        support[mode] = len(active)
        support[mode+"_frames"] = len({t["pts"] for t in active})
    # Keep the small derived arrays. Full source pixels already have a lossless disk cache.
    return NS(fields=fields, evidence=evidence, tip=tip, response=row, support=support, checks=checks,
              trace=u, tips=r, pts=raw["pts"], ends=raw["ends"], crossing=w["pts"], branch=w["branch"])


def directions(rows):
    """A unit step maximising the weakest signed direction across paired tips and mount averages."""
    blocks = []
    for key in ("centre", "diameter", "span", "mid", "odd", "left", "right"):
        for mount in sorted({r["mount"] for r in rows}):
            group = [r for r in rows if r["mount"] == mount and key+"_err" in r]
            if not group:
                continue
            a = np.array([[r[key+"_"+k] for k in ("err","x","y","z","r")] for r in group])
            signed = np.sign(a[:, :1])*a[:, 1:]
            if key in ("centre", "diameter"):
                blocks.extend(signed)
            else:
                blocks.append(np.mean(signed, axis=0))
    a = np.array(blocks)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.e-10)
    fit = linprog([0., 0., 0., 0., -1.], A_ub=np.c_[-a, np.ones(len(a))], b_ub=np.zeros(len(a)),
                  bounds=[(-1., 1.)]*4+[(0., None)], method="highs")
    require(fit.success, "infeasible direction")
    return fit.x[:4]


def proposals(rows, limit, previous):
    """Challenge the vertical solution with a centre-only move and a guarded common print."""
    def block(group, key):
        return np.asarray([[r[key+"_"+k] for k in ("err", "x", "y", "z", "r")]
                           for r in group if key+"_err" in r], float).reshape(-1, 5)
    # A diagnostic in which *only* independent double tips set the XY displacement.
    pairs = block(rows, "centre")
    require(np.linalg.matrix_rank(pairs[:, 1:3]) == 2, "unobservable common centre")
    xy = np.linalg.lstsq(pairs[:, 1:3], pairs[:, 0], rcond=None)[0]
    objectives, constraints = [], []
    for mount in sorted({r["mount"] for r in rows}):
        group = [r for r in rows if r["mount"] == mount]
        for name in ("mid", "span", "odd", "left", "right", "centre", "diameter"):
            a = block(group, name)
            if not len(a):
                continue
            constraints.extend(a)
            # The paired statistics are not two extra independent measurements.
            if name not in ("centre", "diameter"):
                sigma = 5. if name in ("left", "right") else 1.
                objectives.append(a/(np.sqrt(len(a))*sigma))
    e, A = np.vstack(objectives)[:, 0], np.vstack(objectives)[:, 1:]
    terms = np.array(constraints)
    G = np.vstack([terms[:, 1:], -terms[:, 1:]])
    d = terms[:, 0]
    b = np.r_[abs(d)+d, abs(d)-d]+limit
    def loss(x):
        error = A@x-e
        return .5*error@error, A.T@error
    fit = minimize(loss, np.zeros(4), jac=True, method="SLSQP",
                   constraints=dict(type="ineq", fun=lambda x:b-G@x, jac=lambda x:-G),
                   options={"ftol":1.e-11, "maxiter":300})
    require(fit.success and np.all(G@fit.x <= b+1.e-6), "invalid endpoint proposal")
    unit = directions(rows)
    return dict(centre_only=np.r_[xy, 0., 0.], balanced_2=np.array(previous), direction=unit, direction_2=unit/2.,
                coupled=fit.x, coupled_2=fit.x/2., coupled_4=fit.x/4.)


def tangent_error(job, camera, tip, g):
    """Re-solve the tangency on the moved 3-D circle, including the implicit sensor time."""
    t = tip.t.copy()
    h = 1./1024.
    def project(s):
        p = camera.project(job.g.core, tip.j, g.exact(tip.key, s%1.))
        require(not p["status"].any(), "lost tip")
        return p["uv"][:, 0]
    for _ in range(3):
        a, b, c = project(t-h), project(t), project(t+h)
        second = a+c-2.*b
        require(np.all(tip.side*second < -1.e-7), "changed curvature at tip")
        t += np.clip(.5*(a-c)/second*h, -.02, .02)
    x = project(t)
    require(np.max(abs(project(t+h)-project(t-h))) < .001, "unresolved extremum")
    return tip.x+tip.err-x


def assess(job, tip, rows, cams, shifts, spec):
    if tip is None:
        return
    for row in rows:
        name = row["trial"]
        g = job.g
        if name in shifts:
            x, y, z, r = shifts[name]
            g = base.house.translated(g, spec["ring"], .1*np.array([x, y, z, 0., 0., r, r]), job.m)
        err = tangent_error(job, cams.get(name, job.c), tip, g)
        if name == "prior":
            require(np.max(abs(err-tip.err)) < .002, "displaced reference tangent")
        for side, label in ((-1, "left_tip"), (1, "right_tip")):
            k = tip.side == side
            if k.any():
                row.update({u:v for u,v in ring.summarise(tip.j[k], **{label:err[k]}).items() if u.startswith(label)})
        if len(tip.pairs):
            l, h = tip.pairs.T
            row.update({u:v for u,v in ring.summarise(tip.j[l], centre=.5*(err[l]+err[h]),
                           diameter=err[h]-err[l]).items() if u.startswith(("centre", "diameter"))})
        row["tip_abs"] = float(np.median(abs(err)))
        row["tip_p95"] = float(np.percentile(abs(err), 95))
        row["tip_growth"] = max([0.]+[row[k]-rows[0][k] for k in (
            "left_tip_p95", "right_tip_p95", "tip_p95", "centre_p95", "diameter_p95") if k in row])
        if name != "prior":
            row["direct_growth"] = max(row["direct_growth"], row["tip_growth"])


def augmented(job, a):
    """Keep all original equations. Bound the precision of correlated samples in one exposure."""
    data = list(job.data)
    for key, r in {**a.fields, "tip":a.tip}.items():
        if r is None:
            continue
        if key == "tip":
            uv = np.c_[r.x+r.err, np.zeros(len(r.j))]
            sigma = np.hypot(4., r.err-r.chord)
        else:
            uv = np.c_[r.x, r.y+r.err]
            sigma = 1.5
        weight = 1./sigma/np.sqrt(np.bincount(r.j)[r.j])
        data.append(NS(g=job.g, j=r.j, xyz=r.xyz, n=r.n, uv=uv, weight=weight, fixed=np.zeros(len(r.j), bool)))
    return NS(**dict(vars(job), data=data))


def process(v, out, ctx, cfg, spec, a, shifts, previous):
    job = contact.setup(v, out, ctx)
    evidence = {**a.evidence, **a.fields}
    end = v.mount == cfg["parity_mount"]
    steps = {}
    if previous != "prior":
        k = int(previous.split("_")[-1]) if "_" in previous else 1
        steps["previous"] = contact.reduced(job, a.evidence, end)["joint"]/k
    if a.fields or a.tip is not None:
        solution = contact.reduced(augmented(job, a), a.evidence, end)["joint"]
        steps.update(joint=solution, joint_2=solution/2., joint_4=solution/4., joint_8=solution/8.)
    info, data, flow, trials, cams = contact.compare(job, evidence, steps, out, spec, shifts)
    if "previous" in cams:
        old = contact.candidate_camera(v, out.parent/"ice_contact")
        require(all(np.allclose(getattr(old, k), getattr(cams["previous"], k), rtol=0., atol=1.e-9)
                    for k in ("ctrl","rig","time")), "different contact candidate")
    if a.tip is not None:
        for label in shifts:
            if any(r["trial"] == label for r in trials):
                continue
            # A horizontal-only shot can lack both a four-edge column and an old ring row.
            trials.append(dict(trials[0], trial=label, material_growth=0., direct_growth=0.))
    assess(job, a.tip, trials, cams, shifts, spec)
    return NS(info=info, data=data, flow=flow, trials=trials, cams=cams)


def record(v, a, tables):
    tables["coverage"].append(a.support)
    tables["response"].append(a.response)
    tables["brackets"].extend(a.checks)
    r = a.tips
    pairs = {k:partner for l,h in r.pairs for k,partner in ((l,h), (h,l))}
    for i, (j, side, _, x, y, width, height, *_) in enumerate(a.ends):
        row = dict(name=v.name, pts=int(a.pts[i]), frame=int(j), side=int(side), x=x, y=y,
                   width=width, height=height, status=r.reason[i], votes=r.votes[i], pair=int(i in pairs))
        for key in ("dx", "dy", "rms", "arms", "contrast", "chord", "lower", "upper", "spread",
                    "disagreement", "rival", "other", "recenter"):
            value = getattr(r, key)[i]
            if np.isfinite(value):
                row[key] = value
        if r.ok[i]:
            row["measured_x"] = x+r.dx[i]
            row["peak_y"] = y+r.dy[i]
            if i in pairs and side < 0:
                row["centre"] = .5*(r.dx[i]+r.dx[pairs[i]])
                row["diameter"] = r.dx[pairs[i]]-r.dx[i]
        tables["endpoints"].append(row)
    for i, pts in enumerate(a.crossing):
        row = dict(name=v.name, pts=int(pts), branch=int(a.branch[i]))
        for k, key in enumerate(("line", "arc")):
            row[key+"_direct"] = a.trace.direct[i,k,:len(image.OFF)].sum()
            row[key+"_live"] = int(a.trace.live[i,k])
            if a.trace.live[i,k]:
                row[key+"_interpolated"] = a.trace.fit[i,k,0]
                row[key+"_slope"] = a.trace.fit[i,k,1]
                row[key+"_scatter"] = a.trace.fit[i,k,4]
        tables["crossings"].append(row)


def screen(trials, limits, protected=()):
    """Only compare camera-only trials here. All retained optical families must remain usable."""
    ref = trials[0]
    targets = [key for key in ("line_err_abs", "arc_err_abs", "tip_abs", "centre_abs") if key in ref]
    targets.extend(key for key in protected if key in ref)
    for r in trials[1:]:
        if not r["trial"].startswith("joint"):
            continue
        reasons = [k for k in ("material", "direct", "flow")
                   if r[k+"_growth"] > limits["flow_px" if k == "flow" else "material_px"]]
        if r["lost"] or not all(k in r for k in targets):
            reasons.append("lost")
        elif not targets or not all(r[k] < ref[k] for k in targets):
            reasons.append("target")
        if "tip_abs" in ref and "centre_abs" not in ref and not any(k in ref for k in ("arc_err_abs","line_err_abs")):
            reasons.append("single_tip_only")
        r["veto"] = ",".join(reasons)
    ok = [r for r in trials if r.get("veto") == ""]
    return min(ok, key=lambda r:sum(r[k] for k in targets))["trial"] if ok else "prior"


def totals_for(tables, parent, shifts, limit):
    baseline = parent["totals"]
    totals = dict(shots=len(tables["clock"]), programmes=len({r["pg"] for r in tables["coverage"]}), held_out=0)
    for k in ("frames", "middle", "rows", "added", "renew", "sampled", "zero", "affected", "evaluated"):
        totals[k] = sum(r[k] for r in tables["clock"])
    require(all(baseline[k] == y for k, y in totals.items()), "changed material or exposure population")
    require(totals["evaluated"] == sum(r["n"] for r in tables["material"] if r["target"] == "all"),
            "partial population")
    totals["solved"] = sum(r["solved"] for r in tables["selection"])
    totals["candidates"] = sum(r["trial"] != "prior" for r in tables["selection"])
    totals["profiles"] = {k:sum(r[k] for r in tables["coverage"])
                          for k in tables["coverage"][0] if k not in ("name", "pg", "mount")}
    require(len(tables["brackets"]) == baseline["profiles"]["ring"], "missing crossing address")
    for label in shifts:
        t = [r for r in tables["trial"] if r["trial"] == label]
        tables["decisions"].append(dict(trial=label, shots=len(t), lost=sum(r["lost"] for r in t),
            material_fail=sum(r["material_growth"] > limit for r in t),
            direct_fail=sum(r["direct_growth"] > limit for r in t),
            tip_fail=sum(r.get("tip_growth", 0.) > limit for r in t)))
    return totals


def execute(args, views, ref):
    root = args.spec.resolve().parent
    folder = (ref/"opening_joint"/"separation").resolve()
    prior, out = folder/"ice_contact", folder/"ring_controls"
    report = out/"summary.json"
    require(all(p.resolve() == p for p in (prior, out, out/"ends", out/"junctions", report)), "indirect folder")
    for d in ("ends", "junctions"):
        (out/d).mkdir(parents=True, exist_ok=True)
    spec = read(root/"ptz_ring_scale.json")
    cfg = {**read(root/"ptz_ice_contact.json"), "ring":spec["ring"], **read(root/"ptz_ring_controls.json")}
    limits = read(root/"ptz_exposure_clock.json")["limits"]
    names = {v.name:v for v in views}
    require(cfg["schema"] == "rinkspace.ptz-ring-controls/1" and cfg["arc"] != cfg["near"]
            and set(cfg["cross_examples"]+cfg["tip_examples"]) <= set(names), "invalid ring controls")
    parent = digest(prior/"summary.json")
    key = dict(parent=parent, config=cfg, limits=limits, review=digest(Path(image.__file__)),
               session=digest(Path(__file__)))
    if report.exists():
        result = read(report)
        if result["key"] == key:
            require(all(digest(out/k) == sha for k,sha in result["files"].items()), "changed source controls")
            print("ring controls", result["totals"], flush=True)
            return 0
    read_rows = base.motion.base.corners.read_rows
    setup = NS(parent=parent, baseline=read(prior/"summary.json"),
               far=read_rows(prior/"far.csv"), rivals=read_rows(prior/"rivals.csv"))
    previous = {r["name"]:r["trial"] for r in read_rows(prior/"selection.csv")}
    tables = dict(coverage=[], response=[], endpoints=[], crossings=[], brackets=[], trial=[], clock=[],
                  material=[], motion=[], selection=[], decisions=[])
    files = []
    ctx = base.context(root, out, read(root/"ptz_panel_depth.json"))
    order = sorted(views, key=lambda v:v.name not in cfg["tip_examples"])
    with ThreadPoolExecutor(args.workers) as pool:
        def observe(v):
            return measure(v, out, cfg, spec, setup)
        measured = {}
        for i, (v, a) in enumerate(zip(order, pool.map(observe, order))):
            measured[v.name] = a
            if i < len(cfg["tip_examples"]) or (i+1)%20 == 0:
                print("ring controls", i+1, v.name, a.support["tips"], a.support["pairs"], flush=True)
        for v in views:
            record(v, measured[v.name], tables)
            files.extend(out/d/(v.name+".npz") for d in ("ends", "junctions"))
        shifts = proposals(tables["response"], limits["material_px"], setup.baseline["parameters_mm"]["balanced_2"])
        print("ring controls mm", {k:x.round(3).tolist() for k,x in shifts.items()}, flush=True)

        def fit(v):
            return process(v, out, ctx, cfg, spec, measured[v.name], shifts, previous[v.name])
        results = {}
        for i, (v, a) in enumerate(zip(order, pool.map(fit, order))):
            results[v.name] = a
            if i < len(cfg["tip_examples"]) or (i+1)%10 == 0:
                print("ring replay", i+1, v.name, a.info["evaluated"], flush=True)
    for v in views:
        t = results[v.name]
        tables["clock"].append(t.info)
        tables["material"].extend(t.data)
        tables["motion"].extend(t.flow)
        tables["trial"].extend(t.trials)
        protected = ()
        if v.mount == cfg["depth_mount"]:
            protected = ("mid_abs", "span_abs", "wall_gap_abs")
        elif v.mount == cfg["parity_mount"]:
            protected = ("paired_odd_abs", "span_abs")
        choice = screen(t.trials, limits, protected)
        tables["selection"].append(dict(**ring.identity(v), trial=choice, previous=previous[v.name],
                                        solved=int("joint" in t.cams)))
        if choice != "prior":
            c = t.cams[choice]
            path = contact.clock.store_camera(v, out, "candidate", c, parent)
            replay = contact.clock.restore(v, path, parent)
            require(all(np.array_equal(getattr(replay,k), getattr(c,k)) for k in ("time","ctrl","rig","pts")),
                    "camera roundtrip")
            files.append(path)
    totals = totals_for(tables, setup.baseline, shifts, limits["material_px"])
    for table_name, data in tables.items():
        path = out/(table_name+".csv")
        require(path.resolve() == path, "indirect controls")
        csv_file(path, data)
        files.append(path)
    for name, examples in (("cross", cfg["cross_examples"]), ("tip", cfg["tip_examples"])):
        pictures = []
        for n in examples:
            if name == "cross":
                w = arrays(out/"junctions"/(n+".npz"))
                pictures.append(image.cross_example(names[n], w, measured[n].trace))
                if measured[n].support["segment"]:
                    pictures.append(image.segment_example(names[n], w, measured[n].trace))
            else:
                pictures.append(image.end_example(names[n], measured[n]))
        if pictures:
            path = out/(name+".jpg")
            require(path.resolve() == path and cv2.imwrite(str(path), np.vstack(pictures),
                    [cv2.IMWRITE_JPEG_QUALITY, 96]), "failed native example")
            files.append(path)
    save_json(report, dict(key=key, totals=totals, registered=False, cameras="lens_depth/selected",
                           parameters_mm={k:a.tolist() for k,a in shifts.items()},
                           files={p.relative_to(out).as_posix():digest(p) for p in files}))
    require(read(report)["key"] == key and key["parent"] == parent, "invalid output signature")
    for v in views:
        if "joint" in results[v.name].cams:
            candidate_camera(v, out)
    print("ring controls", totals, flush=True)
    return 0


def candidate_camera(v, out):
    """Explicit camera-only preview on the unchanged reference field."""
    summary = read(out/"summary.json")
    parent = summary["key"]["parent"]
    require(digest(out.parent/"ice_contact"/"summary.json") == parent
            and digest(out/"selection.csv") == summary["files"]["selection.csv"], "changed camera sources")
    rows = [r for r in base.motion.base.corners.read_rows(out/"selection.csv") if r["name"] == v.name]
    require(len(rows) == 1, "ambiguous control camera")
    if rows[0]["trial"] == "prior":
        return ring.lens.selected_camera(v, out.parent/"lens_depth")
    key = "solution/candidate/"+v.name+".npz"
    require(rows[0]["trial"] in ("joint", "joint_2", "joint_4", "joint_8") and
            digest(out/key) == summary["files"][key], "unverified control camera")
    return contact.clock.restore(v, out/key, parent)


def run(args):
    cv2.setNumThreads(1)
    contact.run(args)
    return execute(args, *ring.lens.review.local.view_pool(args))
