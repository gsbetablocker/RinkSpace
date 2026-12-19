"""Read rising material-to-ice edges and require spatial and temporal support."""
from __future__ import annotations

import numpy as np

from .ptz_contours import SHIFTS
from .ptz_inputs import require
from .ptz_stripe_tracks import HALO


def transition(profiles, area):
    """Subpixel centre of the positive luma transition, never the dark band centre."""
    x = profiles.astype(float)
    side = x[:, :3]
    y, blue = side.mean(1), x[:, 3]-x[:, 4]
    h = 3 if area else 2
    rise = y[:, 9+h:40+h]-y[:, 9-h:40-h]
    i = np.arange(len(y))
    j = rise.argmax(1)+9
    # Use a local derivative centroid. Reject peaks at the search limit.
    step = j[:, None]+np.arange(-4, 4)
    grad = np.maximum(0., np.diff(y, axis=1)[i[:, None], step])
    peak = (grad*(step+.5)).sum(1)/np.maximum(grad.sum(1), 1.e-8)
    def band(data, start, stop):
        return data[i[:, None], ..., j[:, None]+np.arange(start, stop)].mean(1)
    inner = band(side, -6 if area else -4, -1)
    outer = band(side, 4, 8)
    contrast = outer-inner
    level = contrast.mean(1)
    hue = band(blue, -10, -3)-band(blue, 4, 10)
    sustained = band(y, 7, 10)-inner.mean(1)
    local = ((abs(j-24) < 15) & (abs(peak-24) <= 14) & (inner.min(1) >= 115)
             & (level >= (4.5 if area else 6.)) & (level <= 55.)
             & (contrast.min(1) >= .5*level) & (sustained >= .72*level)
             & (rise.max(1) >= .52*level) & (grad.sum(1) >= .72*level))
    if area:
        local &= (hue >= 1.2) & (hue <= 12.) & (band(blue, -10, -3) >= -.5)
    return dict(local=local, shift=peak-24, contrast=level, hue=hue)


def bend(base, normal, shift):
    """Compare a translated, tilted arc to the best free line on the same pixels."""
    uv = base+normal*shift[:, None]
    direction = base[-1]-base[0]
    span = np.linalg.norm(direction)
    if span < 120.:
        return None
    direction /= span
    t = (uv-uv.mean(0))@direction
    cross = direction[::-1]*[-1., 1.]
    y = uv@cross
    ref = base@cross
    def detrend(v):
        return v-v.mean()-t*(t@v)/(t@t)
    curve, actual = detrend(ref), detrend(y)
    line = np.std(actual)
    rms = np.std(actual-curve)
    gain = (curve@actual)/max(curve@curve, 1.e-8)
    tilt = abs(t@(y-ref)/(t@t))
    return np.array([span, np.std(curve), line, rms, gain, tilt])


def spatial(a, z):
    """Reject isolated edges, straight stripes, arc tips, and unsupported jumps."""
    shape = np.zeros((len(z["local"]), 6))
    passed = np.zeros(len(shape), bool)
    frame = a["frame"]
    cuts = np.flatnonzero((np.diff(frame) != 0) | (np.diff(a["path"]) != 0))+1
    for ids in np.split(np.arange(len(frame)), cuts):
        k = ids[z["local"][ids]]
        if len(k) < 10:
            continue
        # Restrict each run to one limb. Do not bridge any masked station.
        count = np.cumsum(~z["safe"][ids])
        br = ((np.diff(k) > 4) | (np.diff(count[k-ids[0]]) > 0)
              | (abs(np.diff(z["shift"][k])) > 3.)
              | (np.sum(a["normal"][k[1:]]*a["normal"][k[:-1]], axis=1) < .95))
        for group in np.split(k, np.flatnonzero(br)+1):
            if len(group) < 10:
                continue
            fit = bend(z["origin"][group], a["normal"][group], z["shift"][group])
            if fit is None:
                continue
            shape[group] = fit
            _, curve, line, rms, gain, tilt = fit
            passed[group] = (curve >= .45 and rms <= 1.25 and line >= rms+.20
                             and .55 <= gain <= 1.65 and tilt <= .018)
    return shape, passed


def temporal(a, shifts, passed):
    """Require the actual exposure and neighbours on both sides at the same ice station."""
    count = np.zeros(len(shifts), np.int16)
    stable = np.zeros(len(shifts), bool)
    for pid in np.unique(a["path"]):
        ids = np.flatnonzero(a["path"] == pid)
        idx = np.full((len(a["pts"]), a["slot"][ids].max()+1), -1, int)
        idx[a["frame"][ids], a["slot"][ids]] = ids
        k = ids[passed[ids]]
        if not len(k):
            continue
        dt = np.arange(-HALO, HALO+1)
        frames = a["frame"][k, None]+dt
        t = idx[np.clip(frames, 0, len(idx)-1), a["slot"][k, None]]
        ok = ((frames >= 0) & (frames < len(idx)) & (t >= 0) & passed[t]
              & (abs(shifts[t]-shifts[k, None]) <= 2.))
        count[k] = ok.sum(1)
        stable[k] = (count[k] >= 7) & ok[:, dt <= -2].any(1) & ok[:, dt >= 2].any(1)
    return count, stable


def detect(a, col):
    n = len(a["frame"])
    z = dict(origin=a["base"]+a["normal"]*SHIFTS[col], safe=a["safe"][:, col], local=np.zeros(n, bool),
             shift=np.full(n, np.nan), contrast=np.full(n, np.nan), hue=np.full(n, np.nan))
    for area in (True, False):
        k = np.flatnonzero(z["safe"] & (a["area"] == area))
        if len(k):
            for key, v in transition(a["profiles"][k, col], area).items():
                z[key][k] = v
    z["shape"], z["arc"] = spatial(a, z)
    z["count"], z["stable"] = temporal(a, z["shift"], z["arc"])
    z["uv"] = z["origin"]+z["shift"][:, None]*a["normal"]
    return z


def independent(shot, a, z, eligible):
    """Keep direct readings away from all existing measurements and each other."""
    distance = np.full(len(eligible), np.inf)
    accepted = np.zeros(len(eligible), bool)
    for frame in np.unique(a["frame"][eligible]):
        k = np.flatnonzero(eligible & (a["frame"] == frame))
        existing = shot.pixel[shot.frame == frame]
        uv = z["uv"][k]
        if len(existing):
            distance[k] = np.linalg.norm(uv[:, None]-existing, axis=2).min(1)
        for j in k[np.argsort(-z["contrast"][k], kind="stable")]:
            if distance[j] < 10.:
                continue
            accepted[j] = True
            other = k[~accepted[k]]
            distance[other] = np.minimum(distance[other], np.linalg.norm(z["uv"][other]-z["uv"][j], axis=1))
    return accepted, distance


def assess(shot, a):
    require(np.array_equal(a["pts"], shot.c.pts), "source time")
    z = detect(a, 0)
    minus, plus = (detect(a, j) for j in (1, 2))
    veto = minus["stable"] | plus["stable"]
    observed = a["target"] & z["stable"] & ~veto
    accepted, distance = independent(shot, a, z, observed)
    links = dict(z, minus=minus["stable"], plus=plus["stable"], veto=veto, observed=observed,
                 accepted=accepted, duplicate_distance=distance)
    for key in ("frame", "path", "station", "normal", "xyz", "base", "pts"):
        links[key] = a[key]
    return links
