"""Independent simultaneous board colours and printed ink, sampled from native YUV."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import ptz_quality as quality
from .ptz_conflicts import incidence, inward
from .ptz_geometry import field
from .ptz_ice_segments import intervals
from .ptz_inputs import camera, frames, require
from .ptz_pixels import people
from .ptz_profiles import RADIUS, footprint, strips

TOP, FOOT, INK = range(3)
BINS = 512


def ink_stations(path, metres):
    """Sample arclength in the unwrapped board plane, ignoring corners and short paths."""
    v = np.asarray(path["vertices"])
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1)*metres)]
    count = int(d[-1]/.055)
    if not count:
        return None
    s = (np.arange(count)+.5)*(d[-1]/count)
    sample = s[:, None]+np.array([-.022, 0., .022])
    ends = np.stack([np.interp(sample, d, col) for col in v.T], axis=-1)
    direction = np.diff(ends, axis=1)*metres/.022
    keep = (direction[:, 0]*direction[:, 1]).sum(1) >= .94
    return ends[keep], np.interp(s[keep], d, path["knots"])


@lru_cache(maxsize=2)
def inventory(f, unit):
    """Do not use paper edges as independent controls for the adjacent rails."""
    top, foot = [next(k for k, v in f.paths.items() if v["kind"] == 7 and v["label"] == name)
                 for name in ("board.top", "board.bottom")]
    s = (np.arange(BINS)+.5)*f.period/BINS
    coarse = np.stack([f.at(k, s)[0] for k in (top, foot)], axis=1)
    pieces = []
    for kind, key in enumerate((top, foot)):
        xyz, tangent = f.at(key, s)
        pieces.append((np.full(BINS, kind), np.full(BINS, f.ids[key]), s, s, xyz, tangent))
    for k, p in f.paths.items():
        if p["kind"] != 8 or any(token in k for token in ("top_edge", "bottom_edge", "_vertical")):
            continue
        result = ink_stations(p, unit)
        if result is None or not len(result[1]):
            continue
        ends, st = result
        u, v = ends.reshape(-1, 2).T
        a = np.asarray(f.core.board_points(f.board, u, v)).reshape(-1, 3, 3)
        pieces.append((np.full(len(st), INK), np.full(len(st), f.ids[k]), st, ends[:, 1, 0] % f.period,
                       a[:, 1], a[:, 2]-a[:, 0]))
    kind, pid, station, board, xyz, tangent = map(np.concatenate, zip(*pieces))
    bucket = np.floor(board*BINS/f.period).astype(int) % BINS
    point, vec = f.at(top, board)
    return dict(kind=kind, path=pid, station=station, xyz=xyz, tangent=tangent,
                bucket=bucket, point=point[:, :2], face=inward(point[:, :2], vec[:, :2])), coarse


def measure(raw, kind):
    """Signed chroma transitions for the rails, unique luma transitions on ink."""
    shift, strength = np.zeros((2, len(raw)))
    ok = np.zeros(len(raw), bool)
    rail = kind != INK
    if rail.any():
        blue = kind[rail] == TOP
        sign = np.where(blue, 1., -1.)
        u, v = raw[rail, 3:].astype(np.float32).transpose(1, 0, 2)
        color = quality.blur((u-v)*sign[:, None].astype(np.float32))
        t, amp, width, diff, rival, broken = quality.transition(color, sign)
        j, pos = np.arange(len(t)), np.rint(t).astype(int).clip(-15, 15)+RADIUS
        inside = color[j, pos+4*sign.astype(int)]
        outside = color[j, pos-4*sign.astype(int)]
        ok[rail] = ((abs(t) < 15.) & (inside >= np.where(blue, 8., 5.)) & (inside-outside >= 3.)
                    & (amp >= np.where(blue, 6., 4.)) & (diff <= 2.) & (rival < .8)
                    & (width > 0.) & (width < 13.) & ~broken)
        shift[rail], strength[rail] = t, amp
    if (~rail).any():
        d, strong, clear = quality.measure(raw[~rail], np.full((~rail).sum(), quality.PRINT),
                                           np.zeros((~rail).sum()))
        shift[~rail], strength[~rail] = d[:, 0], d[:, 1]
        ok[~rail] = strong & clear & (d[:, 1] >= 15.)
    return shift, strength, ok


def positions(f, c, i, inv, visible):
    ids = np.flatnonzero(visible[inv["bucket"]])
    if not len(ids):
        return None
    q = c.project(f.core, np.full(len(ids), i), inv["xyz"][ids], jac=True)
    along = np.einsum("ijk,ik->ij", q["jacobian_xyz"], inv["tangent"][ids])
    rate = np.linalg.norm(along, axis=1)
    normal = along[:, ::-1]*[-1., 1.]/np.maximum(rate[:, None], 1.e-9)
    normal[normal[:, 1] < 0] *= -1.
    uv = q["uv"]
    mask = ((q["status"] == 0) & (uv >= 0).all(1) & (uv < [1920, 1080]).all(1)
            & np.where(inv["kind"][ids] == INK, rate >= 2., (rate > .1) & (normal[:, 1] > .85)))
    if not mask.any():
        return None
    ids, uv, normal = ids[mask], uv[mask], normal[mask]
    front = incidence(f, c, np.full(len(ids), i), uv, inv["point"][ids], inv["face"][ids]) > .001
    return ids[front], uv[front], normal[front]


def samples(planes, ids, uv, normal, hide, inv):
    extent = RADIUS*abs(normal)+6*abs(normal[:, ::-1])+3
    safe = (((uv-extent >= 0) & (uv+extent < [1920, 1080])).all(1) & ~footprint(uv, extent, hide))
    k = np.flatnonzero(safe)
    raw = strips(planes, uv[k].astype("f"), normal[k].astype("f")) if len(k) else np.empty((0, 5, 49), np.uint8)
    shift, strength, ok = measure(raw, inv["kind"][ids[k]])
    j = k[ok]
    return k, j, shift[ok], strength[ok], raw[ok]


def capture(job, want):
    w, _, qual, _, _, cfg, *_ = job[0][0]
    f = field(w)
    with np.load(w["camera"]) as z:
        c = camera(z, w)
    inv, coarse = inventory(f, w["metres"])
    boxes, _ = people(w, c.pts)
    with np.load(qual/"profiles.npz") as data:
        timer = data["timer_on"]
    seen = np.zeros_like(want)
    counts = np.zeros((len(want), 3, 2), int)
    parts = []
    for lo, hi in intervals(want):
        for j, planes, gate in frames(w, c.pts[lo:hi]):
            i = lo+j
            if not want[i]:
                continue
            require(not seen[i], "duplicate exposure")
            seen[i] = True
            q = c.project(f.core, np.full(2*BINS, i), coarse.reshape(-1, 3))
            xy = q["uv"].reshape(-1, 2, 2)
            visible = ((q["status"].reshape(-1, 2) == 0).all(1)
                       & (xy.max(1) >= [-180., -180.]).all(1) & (xy.min(1) <= [2100., 1260.]).all(1))
            result = positions(f, c, i, inv, visible)
            if result is None:
                continue
            ids, base, normal = result
            hide = w["hud"]+list(boxes[i])
            if timer[i]:
                hide.append(cfg["timer_xyxy"])
            if gate:
                hide.append(gate["xy_bounds"])
            tested, sel, shift, strength, raw = samples(planes, ids, base, normal, hide, inv)
            for h, k in enumerate((tested, sel)):
                counts[i, :, h] = np.bincount(inv["kind"][ids[k]], minlength=3)
            if not len(sel):
                continue
            z = {k:inv[k][ids[sel]] for k in ("kind", "path", "station", "xyz")}
            z.update(frame=np.full(len(sel), i), normal=normal[sel], base=base[sel], raw=raw,
                     uv=base[sel]+normal[sel]*shift[:, None], contrast=strength)
            parts.append(z)
    require(np.array_equal(seen, want), "missed requested controls")
    d = {k:np.concatenate([v[k] for v in parts]) for k in parts[0]} if parts else {}
    return dict(d, pts=c.pts, sampled=seen, counts=counts)
