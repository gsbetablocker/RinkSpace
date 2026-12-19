"""Turn pixel measurements into conservative, reversible, per-row proposals."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .ptz_geometry import residuals
from .ptz_inputs import require
from .ptz_quality import blur, line_readings


def line_test(raw, seen):
    """Independent local backgrounds, two flanks, three transverse strips at each time."""
    v = raw[:, :, :3].astype(np.float32)
    n = len(v)
    stats, strong, clear = line_readings(blur(v).reshape(-1, 3, 49))
    stats = stats.reshape(n, 3, 6)
    shift, contrast, width = np.moveaxis(stats[:, :, :3], 2, 0)
    local = clear.reshape(n, 3) & (contrast >= 5) & (width >= 2.5) & (width < 23)
    good = ((local & seen).all(1) & strong.reshape(n, 3)[:, 1]
            & (abs(shift[:, 1]) <= 1.75) & (np.ptp(shift, axis=1) <= 3.5)
            & (np.ptp(width, axis=1) <= 5.))
    chroma = raw[:, :, 3:].astype(float)
    bg = (chroma[:, :, :, 4:11]+chroma[:, :, :, 38:45]).mean(-1)*.5
    delta = chroma[:, :, :, 21:28].mean(-1)-bg
    return good, stats, np.median(delta, axis=1)


def neighbours(d, good, offset):
    """Bound spatial support to one exposure, original path and proposed material."""
    result = np.zeros(len(good), bool)
    rows = np.flatnonzero(good)
    if not len(rows):
        return result
    keys = np.column_stack([d[k][rows] for k in ("frame", "path", "rival")])
    _, group = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(group, kind="stable")
    for ids in np.split(rows[order], np.where(np.diff(group[order]))[0]+1):
        if len(ids) < 3:
            continue
        xy = d["uv"][ids]
        for j in ids:
            local = xy[(np.linalg.norm(xy-d["uv"][j], axis=1) <= 180.)
                       & (abs(offset[ids]-offset[j]) <= 2.)]
            result[j] = len(local) >= 3 and np.linalg.norm(np.ptp(local, axis=0)) >= 30.
    return result


def ink_measure(v):
    """Locate the rising left flank before a bright crest. Never snap to model x."""
    y = v.astype(float)
    # x=70 is the old reading. Search backward for the crest of that stroke.
    peak = 41+np.argmax(y[41:70])
    base = np.median(y[4:16])
    strength = y[peak]-base
    if strength < 28 or np.ptp(y[4:16]) > 14:
        return np.nan
    half = base+.5*strength
    start = np.flatnonzero(y[:peak] <= half)
    if not len(start):
        return np.nan
    x = start[-1]
    if x < 16 or x > 55 or y[x+6]-y[x-6] < 18 or y[x:peak+1].size < 6:
        return np.nan
    if np.max(y[6:x], initial=0.) > half+3.:
        return np.nan
    return float(x-70+(half-y[x])/(y[x+1]-y[x]))


def ink_test(d, expected):
    # Examine opposite polarity only on configured left contours, not all glyphs.
    ink = (d["source"] == "letter") & d["seen"][:, 1] & (expected < -14.)
    wrong = np.zeros(len(ink), bool)
    clear = np.zeros(len(ink), bool)
    shift = np.full((len(ink), 3), np.nan)
    for i in np.flatnonzero(ink):
        v = d["stroke"][i].astype(float)
        decline = (v[:, :, 62:65]-v[:, :, 76:79]).mean(-1)
        measured = np.array([[ink_measure(y) for y in frame] for frame in v])
        delta = np.median(measured, axis=1)
        shift[i] = delta
        x = int(round(70+expected[i]))
        if x < 8 or x > 92:
            continue
        rise = (v[1, :, x+6:x+9]-v[1, :, x-8:x-5]).mean(-1)
        wrong[i] = np.median(decline[1]) >= 10. and np.median(rise) >= 10.
        clear[i] = (wrong[i] and d["seen"][i].all() and np.isfinite(measured).all()
                    and np.max(np.ptp(measured, axis=1)) <= 5.
                    and np.ptp(delta) <= 4. and abs(delta[1]-expected[i]) <= 7.)
    return wrong, clear, shift


def occupied(d, e, shot, xy, target, selected):
    """Check the packet, old visual rereads and other proposals, at the same PTS."""
    distance = np.full(len(selected), np.inf)
    for pid in np.unique(target[selected]):
        ix = np.flatnonzero((target == pid) & selected)
        active = np.flatnonzero(e["path"] == pid)
        proposals = np.c_[d["frame"][ix]*1.e4, xy[ix]]
        distance[ix] = cKDTree(proposals).query(proposals, k=2)[0][:, 1]
        for uv in (shot.pixel, e["uv"]):
            if not len(active):
                continue
            tab = cKDTree(np.c_[e["frame"][active]*1.e4, uv[active]])
            dist, ids = tab.query(proposals, k=2)
            same = active[ids[:, 0]] == d["index"][ix]
            distance[ix] = np.minimum(distance[ix], np.where(same, dist[:, 1], dist[:, 0]))
    return distance


def decide(shot, e, d):
    idx, path, family = d["index"], d["path"], d["family"]
    n = len(idx)
    reason = np.full(n, "unresolved", "U28")
    action = np.full(n, "keep", "U12")
    scale = np.ones(n)
    target = path.copy()
    uv = d["original"].copy()
    station = shot.a["s"][idx].copy()
    proposal = uv.copy()
    raw = np.full((n, 3, 6), np.nan)
    color = np.full((n, 2), np.nan)
    temporal = np.zeros(n, bool)
    ice = np.flatnonzero((d["source"] == "ice") & (family != "unknown"))
    if len(ice):
        temporal[ice], raw[ice], color[ice] = line_test(d["raw"][ice], d["seen"][ice])
    shift = raw[:, 1, 0]
    width = raw[:, 1, 2]
    u, v = color.T
    # Absolute residual triggers inspection only. Require spatial evidence of the
    # same rival, measured flanks at three times, and a gap under both cameras.
    old = np.min(abs(d["old_error"]), axis=1)
    dist = abs(d["distance"]+shift[:, None]).max(1)
    separated = (old >= 9.) & (dist <= 5.) & (old-dist >= 6.) & (d["other"] > dist+2.5)
    stripe = np.isin(family, ["red", "blue"])
    plausible = ((stripe & separated & (d["align"] >= .94))
                 | ((family == "crease") & separated & (width >= 10.) & (u-v >= 1.))
                 | ((family == "spot") & (old >= 10.) & (v-u >= .65))
                 | ((family == "house") & (old >= 8.)))
    spatial = neighbours(d, temporal & plausible, np.where(stripe, d["distance"][:, 0]+shift, 0.))
    # A disk and a filled area do not supply a painted-line centre.
    # A curling band also requires two distinct contours to be identified.
    conf = spatial & ~stripe
    for label in ("spot", "house", "crease"):
        reason[conf & (family == label)] = label+"_overlap"
    expected = e["anchor_uv"][idx, 0, 0]-d["original"][:, 0]
    wrong, ink, left = ink_test(d, expected)
    reason[wrong] = "opposite_flank"
    back = d["source"] == "back"
    reason[back] = "backface"
    line = spatial & stripe
    proposal[line] = d["uv"][line]+shift[line, None]*d["normal"][line]
    proposal[ink, 0] += left[ink, 1]
    rival = np.where(line, d["rival"], path)
    near = occupied(d, e, shot, proposal, rival, line | ink)
    color_ok = ((family == "red") & (v-u >= .8)) | ((family == "blue") & (u-v >= .35))
    # Do not infer a hue from low-saturation ice. A neighbouring readout
    # attributed to the same stripe can still demonstrate a duplicate.
    reason[line] = "weak_chroma"
    duplicate = (line | ink) & (near < 6.)
    reason[duplicate] = "duplicate"
    disputed = conf | wrong | back | duplicate
    reason[line & color_ok & ~duplicate] = "stripe"
    reason[ink & ~duplicate] = "stroke"
    locked = np.array([any(token in s.lower() for token in
                  ("review", "accepted", "confirm", "manual", "user", "frozen"))
                     for s in d["material"]], bool)
    locked |= d["fixed"] | d["gate"] | np.isfinite(d["radius"])
    # Leave reviewed, fixed and bounded evidence intact, including its weight.
    attenuate = disputed & ~locked
    action[attenuate], scale[attenuate] = "soft", .05
    select = ((line & color_ok) | ink) & ~duplicate & ~locked
    ids = np.flatnonzero(select)
    if len(ids):
        a = dict(row=d["row"][ids], path=rival[ids], frame=d["frame"][ids], uv=proposal[ids],
                 keep=np.ones(len(ids), bool), fixed=np.zeros(len(ids), bool),
                 station=np.full(len(ids), np.nan), radius=np.full(len(ids), np.inf))
        s = residuals(shot.f, a, shot.c)
        ok = (np.isfinite(s["err"]) & (s["s"] > .015) & (s["s"] < .985)
              & (np.linalg.norm(s["duv"], axis=1) <= 6.))
        reason[ids[~ok]] = "corner_or_mismatch"
        chosen = ids[ok]
        target[chosen], uv[chosen], station[chosen] = rival[chosen], proposal[chosen], s["s"][ok]
        action[chosen], scale[chosen] = "replace", 1.
    # Do not increase the total influence of a densely sampled destination.
    mapped = (action == "replace") & (path != target)
    groups = target[mapped]*len(shot.c.pts)+d["frame"][mapped]
    if len(groups):
        _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
        used = e["path"]*len(shot.c.pts)+e["frame"]
        orig = np.bincount(used, weights=shot.weight[:shot.n]**2,
                           minlength=int(groups.max())+1)[groups]
        scale[mapped] = np.sqrt(np.minimum(1., np.maximum(1., 12.-orig)/counts[inv]))
    require(np.isfinite(uv).all() and np.isfinite(station).all() and (scale > 0).all(), "invalid revision")
    return dict(index=idx, row=d["row"], pts=d["pts"], frame=d["frame"], path=path, original=d["original"],
                disputed=disputed | (line & color_ok),
                target=target, uv=uv, station=station, weight=shot.weight[idx], scale=scale,
                proposed=proposal, locked=locked, action=action, reason=reason, spatial=spatial,
                strength=raw, temporal=temporal, left=left, color=color, duplicate_distance=near)
