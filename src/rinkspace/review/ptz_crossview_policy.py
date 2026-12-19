"""Measure station-wise continuity, then gate local evidence with other programmes only."""
from __future__ import annotations

import numpy as np

from . import ptz_junctions as junction
from .ptz_continuity import apply, consistent, geometry, sustained, temporal_component
from .ptz_crossview import DISTANCE, FAR, H, C
from .ptz_inputs import require
from .ptz_mounts import line_fit


def clipped_line(a, z):
    """One long, measured arm when the other runs out of unmasked image. Never use as a crossing."""
    short = np.zeros(z["rms"].shape, bool)
    for i in range(0, len(a["path"]), 2):
        for h in np.flatnonzero(~np.isfinite(z["rms"][i])):
            origin = a["base"][i, h, C]
            ref = a["normal"][i, h, C]
            if not a["safe"][i, h, C]:
                continue
            for side in (1, -1):
                distance = side*junction.OFFSETS
                if (a["safe"][i, h] & (distance <= -50.) & (distance >= -180.)).sum() >= 6:
                    continue
                ix = np.flatnonzero(z["support"][i,h] & (distance >= 50.))
                if len(ix) < 12:
                    continue
                fit = line_fit(z["point"][i,h,ix])
                if fit is None:
                    continue
                centre, n, _, sel = fit
                ix = ix[sel]
                if len(ix) < 12 or a["strong"][i,h,ix].sum() < 4:
                    continue
                if n@ref < 0.:
                    n = -n
                d = z["point"][i,h,ix]-origin
                x = d@junction.tangent(ref)
                y = d@ref
                split = np.array([junction.endpoints(x[k::2], y[k::2]) for k in (0, 1)])
                bias = (centre-origin)@n
                rms = np.sqrt(np.mean((d@n-bias)**2))
                if (np.ptp(x) < 150. or abs(x).min() > 125. or abs(bias) > 4. or rms > .8
                        or abs(n@junction.tangent(ref)) > .018 or np.ptp(split[:, 1]) > 1.):
                    continue
                z["normals"][i,h,0], z["bias"][i,h,0] = n, bias
                z["used"][i,h,ix] = True
                z["width"][i,h] = np.median(z["breadth"][i,h,ix])
                z["rms"][i,h], short[i,h] = rms, True
                break
    return short


def read_bands(a, clipped=False):
    far = {k:a[k][:, :, :FAR] for k in ("base", "normal", "raw", "projected", "safe", "strong", "score")}
    far.update(times=a["times"], path=a["path"])
    z = junction.crossings(far)
    z["clipped"] = clipped_line(far, z) if clipped else np.zeros_like(z["rms"], bool)
    near = slice(FAR, None)
    m = junction.read_centres(dict(raw=a["raw"][:, :, near], safe=a["safe"][:, :, near]))
    b = z["broad"]
    y = a["score"][:, :, near]
    for i, name in enumerate(("centre", "contrast", "width")):
        m[name][b] = y[b, :, i]
    m["direct"][b] = (a["strong"][:, :, near][b] & (abs(m["centre"][b]) <= 6.) & (m["width"][b] >= 9.))
    point = a["base"][:, :, near]+m["centre"][..., None]*a["normal"][:, :, near]
    n = z["normals"][:, :, 0]
    delta = point-a["base"][:, :, C, None]-z["bias"][:, :, 0, None, None]*n[:, :, None]
    residual = np.sum(delta*n[:, :, None], -1)
    width = z["width"][..., None]
    scale = np.maximum(1., width/6.)
    diff = abs(m["width"]-width)
    edge = abs(residual)+.5*diff
    good = (m["direct"] & (m["contrast"] >= 3.) & (abs(residual) <= 1.2*scale)
            & (diff <= 1.8*scale) & (edge <= 1.6*scale))
    return dict(z, local_good=good, near_direct=m["direct"], near_width=m["width"],
                near_contrast=m["contrast"], near_point=point, residual=residual, edge=edge)


def repeats(valid, minimum=7):
    return sustained(temporal_component(valid), minimum)


def reference(a, z, k):
    """Return a vote and a physical station map, never borrowed pixel coordinates."""
    i = 2*k
    require(not z["clipped"][i].any(), "no one-sided line in reference votes")
    inside = abs(DISTANCE) <= .181
    left, right = DISTANCE < -.36, DISTANCE > .36
    hit = z["local_good"][i]
    visible = a["safe"][i, :, FAR:]
    flanks = ((hit[:, left].sum(1) >= 5) & (hit[:, right].sum(1) >= 5)
              & visible[:, inside].all(1))
    good = flanks & (hit[:, inside].sum(1) >= 11)
    broken = flanks & (hit[:, inside].sum(1) <= 4)
    repeat = (z["local_good"][i:i+2].sum(1) >= 7) & z["local_good"][i:i+2, H]
    return dict(through=repeats(good), broken=repeats(broken), p=repeats(np.isfinite(z["rms"][i])),
                q=repeats(np.isfinite(z["rms"][i+1])), middle=int(good.sum()), breaks=int(broken.sum()),
                stations=repeat.astype(int).tolist())


def consensus(refs, programme, pair):
    """A programme gets at most one vote. Disagreement is explicit and cannot count as a clean vote."""
    voters = sorted({r["programme"] for r in refs if r["programme"] != programme
                     and (r["p"], r["q"]) == tuple(pair)})
    through, broken, cross = [], [], []
    coverage = np.zeros((2, len(DISTANCE)), int)
    for name in voters:
        data = [v["evidence"] for v in refs if v["programme"] == name and (v["p"],v["q"]) == tuple(pair)]
        if any(v["broken"] for v in data):
            broken.append(name)
        elif any(v["through"] for v in data):
            through.append(name)
            coverage += np.any([v["stations"] for v in data if v["through"]], 0)
        if any(v["q"] for v in data):
            cross.append(name)
    return dict(through=through, broken=broken, cross=cross, programmes=voters, stations=coverage[0].tolist())


def reference_decision(evidence, position):
    """This decision may veto a local reading, but cannot propose one."""
    station = np.argmin(abs(DISTANCE-position))
    votes = evidence["stations"][station]
    if len(evidence["broken"]) >= 2:
        return "repeated_break", votes
    if len(evidence["through"]) < 3 or len(evidence["cross"]) < 2:
        return "few_views", votes
    if votes < 3 or not np.isfinite(position) or abs(position) > DISTANCE[-1]:
        return "unconfirmed_station", votes
    return "", votes


def local_support(a, z):
    """A contiguous two-edged trace across the crossing in the target exposure."""
    n = z["normals"][::2, :, 0]
    xy = z["near_point"][::2]-a["base"][::2, :, C, None]
    along = np.sum(xy*junction.tangent(n)[:, :, None], -1)
    alt = np.sum(xy*a["normal"][1::2, :, C, None], -1)
    valid = z["local_good"][::2] & (z["near_contrast"][::2] >= 4.)
    centre = len(DISTANCE)//2
    # Stop at the first unsafe or failed station on either side.
    valid[:, :, :centre] = np.logical_and.accumulate(valid[:, :, :centre+1][:, :, ::-1], 2)[:, :, 1:][:, :, ::-1]
    valid[:, :, centre:] = np.logical_and.accumulate(valid[:, :, centre:], 2)
    use = valid & (abs(along) <= 50.)
    count = use.sum(2)
    left = np.max(np.where(use, -along, 0.), 2)
    right = np.max(np.where(use, along, 0.), 2)
    def mean(x):
        return np.where(use, x, 0.).sum(2)/np.maximum(1, count)
    rms = np.sqrt(mean(z["residual"][::2]**2))
    other = np.sqrt(mean((alt-mean(alt)[:, :, None])**2))
    shared = (z["used"][::2] & z["used"][::2, H:H+1]).sum(2)
    ok = ((count >= 9) & (left >= 25.) & (right >= 25.) & (rms <= .8)
          & (other >= 2.) & (other >= 4.*rms) & (shared >= 6))
    return dict(reached=valid, left=left, right=right, band_rms=rms, other_rms=other,
                clear=ok, section=count)


def observe(a, z, raw, pixel, g, evidence, red, ordered):
    """Foreign votes constrain eligibility. All geometric distances below come from this shot."""
    z.update(local_support(a, z))
    p, q = 2*g, 2*g+1
    h = H
    corr, local, _, _ = consistent(raw)
    xy = raw["uv"][:, :, C].copy()
    xy[:, h] = pixel+a["offset"]*raw["normal"][:, h, C]
    shift = np.linalg.norm(xy[:, h]-raw["uv"][:, h, C], axis=1)
    def distance(i):
        return abs(np.sum((xy-a["base"][i, :, C])*z["normals"][i, :, 0], -1)-z["bias"][i, :, 0])
    stripe, other = distance(p), distance(q)
    near = junction.read_centres(dict(raw=raw["raw"][:, :, C], safe=raw["safe"][:, :, C]))
    point = raw["base"][:, :, C]+raw["normal"][:, :, C]*near["centre"][..., None]
    centre = np.linalg.norm(point-xy, axis=2)
    st = a["s"][p, FAR:]
    physical = (raw["s"][:, C]-st[:, len(DISTANCE)//2])*.03/(st[:, 1]-st[:, 0])
    nearest = np.argmin(abs(DISTANCE-physical[:, None]), axis=1)
    vetoes, votes = zip(*(reference_decision(v, x) for v, x in zip(evidence, physical)))
    local_match = (local & near["direct"] & (near["contrast"] >= 5.) & (centre <= 1.)
                   & (abs(near["width"]-z["width"][p]) <= 1.8) & (stripe <= 1.))
    linked = z["reached"][g, :, nearest]
    apart = ~np.isfinite(other) | ((other >= z["width"][q]*.5+1.) & (other-stripe >= 2.5))
    tr = np.stack([temporal_component(row) for row in local_match & z["clear"][g] & apart & linked])
    verdict = np.full(len(g), "stripe", "U32")
    stable = np.array([sustained(r, 7) for r in tr])
    tint = np.full(len(g), np.nan)
    hue = np.zeros(len(g), bool)
    far_colour = a["color"][:, :, :FAR, 1]-a["color"][:, :, :FAR, 0]
    for j in range(len(g)):
        use = z["used"][p[j]] & tr[j, :, None]
        if use.any():
            tint[j] = np.median(far_colour[p[j]][use])
        hue[j] = tint[j] >= .8 if red[j] else tint[j] <= -.35
        opposite = tint[j] < -.25 if red[j] else tint[j] > .25
        if not raw["safe"][j,h,C]:
            verdict[j] = "masked"
        elif not np.isfinite(stripe[j,h]):
            verdict[j] = "missing_stripe"
        elif stripe[j,h] > 1.:
            verdict[j] = "off_centre"
        elif not apart[j,h]:
            verdict[j] = "overlap"
        elif not z["clear"][g[j],h] or not linked[j,h]:
            verdict[j] = "broken_edges"
        elif not local_match[j,h] or shift[j] > 1.75 or raw["score"][j,h,C,1] < 6.:
            verdict[j] = "missing_centre"
        elif not stable[j]:
            verdict[j] = "weak_time"
        elif opposite or not (hue[j] or ordered[j]):
            verdict[j] = "colour_or_order"
    local_verdict = verdict
    verdict = np.where(np.asarray(vetoes) != "", vetoes, local_verdict)
    return dict(z, verdict=verdict, local_verdict=local_verdict, raw_shift=shift, stable=stable, tracks=tr, tint=tint, hue=hue,
                correlation=corr[:, :, C], local=local, centre=centre, raw_width=near["width"],
                stripe_distance=stripe, other_distance=other, band_match=local_match, apart=apart,
                both=np.isfinite(stripe[:, h]) & ~z["clipped"][p,h], actual=z["used"][p],
                group=g, cases=a["cases"], position=physical, votes=np.asarray(votes), connected=linked)


def align(a, old, j, positions):
    """The original per-row stations and the new common grid must refer to the same native images."""
    require(float(a["offset"]) == float(old["offset"]) and np.array_equal(a["pts"], old["pts"]),
            "different clock or control")
    g = positions
    past = old["group"][j]
    now = np.unique(np.c_[g, past], axis=0)
    current = (2*now[:, :1]+[0,1]).ravel()
    prior = (2*now[:, 1:]+[0,1]).ravel()
    require(np.array_equal(a["cases"][g], old["cases"][past])
            and np.array_equal(a["times"][current], old["times"][prior])
            and np.array_equal(a["path"][current], old["path"][prior])
            and np.array_equal(a["raw"][current, :, :FAR], old["raw"][prior])
            and np.array_equal(a["safe"][current, :, :FAR], old["safe"][prior]), "source reread changed")
    raw = junction.grid_slice(old, 2*len(old["cases"])+j)
    require(np.array_equal(raw["times"], a["times"][2*g]), "row time mismatch")
    return raw


def assess(shot, e, previous, prior, j, src, u, a, raw, g, refs, red):
    z = {key:prior[key][j].copy() for key in ("ids", "row", "frame", "pts", "pid", "rival", "station",
         "nearest_measured", "original_gap", "alternative_gap", "circle_gap", "old_station", "arc_confirmed",
         "arc_count", "local_arc", "ordered", "manual", "auto", "lineage", "bounded")}
    k = z["ids"]
    require(float(a["offset"]) == 0. and np.array_equal(a["pts"], shot.c.pts)
            and np.array_equal(raw["row"], z["row"]) and np.array_equal(raw["path"], z["rival"])
            and np.array_equal(raw["times"][:, H], z["frame"]) and np.array_equal(z["pid"], u["path"][k])
            and np.array_equal(a["cases"][g, 0], z["pts"]) and np.array_equal(a["cases"][g, 1], z["rival"])
            and (prior["action"][j] == "keep").all() and u["temporal"][k].all()
            and z["lineage"].all() and z["auto"].all() and not z["manual"].any() and not z["bounded"].any(),
            "invalid automatic origin or clock")
    pixel = u["original"][k]
    ok = geometry(shot, previous, src, z, pixel)
    z.update(observe(a, read_bands(a, True), raw, pixel, g, refs, red, z["ordered"]))
    for key in ("verdict", "local_verdict"):
        z[key][(z[key] == "stripe") & (prior["raw_shift"][j] > 1.75)] = "prior_centre"
        z[key][~ok] = "camera_disagreement"
    z["prior_reason"] = prior["verdict"][j]
    z["sampled"] = np.isin(np.arange(len(a["pts"])), raw["times"])
    info = np.full((len(j), 5), np.nan)
    info[:, 0], info[:, 4] = z["stripe_distance"][:, H], z["reach"][2*g, H]
    z.update(remote=info, junction_distance=prior["junction_distance"][j],
             arc=prior["arc"], arc_clear=prior["arc_clear"])
    change = apply(shot, e, u, z)
    # Preserve the replay interface. Only native observations from this shot enter the remote check.
    combined = {key:np.concatenate([a[key][:, :, :FAR], raw[key]]) for key in ("uv", "strong")}
    combined.update(s=np.vstack([a["s"][:, :FAR], raw["s"]]), times=a["times"], path=a["path"])
    return junction.for_replay(combined, src, j, z), z, change
