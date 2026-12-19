"""Sample native 4:2:0 profiles across finite ice boundaries at registered row times."""
from __future__ import annotations

import numpy as np

from .ptz_ice_segments import intervals
from .ptz_inputs import frames, require
from .ptz_pixels import people
from .ptz_profiles import footprint, strips, RADIUS
from .ptz_stripe_tracks import window

SHIFTS = np.array([0., -32., 32.])


def targets(rows, policy):
    """Only circular outside rims and the painted half-ellipse, never the goal line."""
    allowed = {label+":outer" for label in policy["houses"]} | set(policy["filled"])
    return sorted({(int(v["frame"]), int(v["rival"]), v["alternative"]) for v in rows
                   if v["alternative"] in allowed and abs(float(v["trial_anchor"])) >= 8.})


def grid(shot, targets, policy):
    c, f = shot.c, shot.f
    want = np.zeros(len(c.pts), bool)
    groups = []
    for pid in sorted({p for _, p, _ in targets}):
        path = f.paths[f.keys[pid]]
        label = path["label"]
        area = label in policy["filled"]
        arc = np.array(path["parameters"][-2:])
        require(path["layer"] == "ice" and path["kind"] == (6 if area else 1)
                and np.isclose(abs(np.diff(arc)[0]), np.pi if area else 2*np.pi)
                and all(key == label for _, p, key in targets if p == pid), "unsupported arc")
        focus = sorted({i for i, p, _ in targets if p == pid})
        times = np.unique(window(np.asarray(focus), len(c.pts)))
        times = times[times >= 0]
        want[times] = True
        n = 128 if area else 256
        t = (np.arange(n)+.5)/n
        xyz, vec = f.at(f.keys[pid], t)
        radial = xyz-np.asarray(path["parameters"][:3])
        ii = np.repeat(times, n)
        k = np.tile(np.arange(n), len(times))
        q = c.project(f.core, ii, xyz[k], jac=True)
        J = q["jacobian_xyz"]
        along = np.einsum("ijk,ik->ij", J, vec[k])
        outward = np.einsum("ijk,ik->ij", J, radial[k])
        rate = np.linalg.norm(along, axis=1)
        normal = along[:, ::-1]*[-1., 1.]/np.maximum(rate[:, None], 1.e-8)
        dot = (normal*outward).sum(1)
        normal *= np.sign(dot[:, None])
        # Exclude grazing turns, cut ends and invalid projections. Never close the half-ellipse.
        valid = ((q["status"] == 0) & (abs(dot) > 8.) & (rate/n >= 3.)
                 & ((t[k] > .04) & (t[k] < .96) if area else True))
        groups.append(dict(path=np.full_like(ii, pid), frame=ii, slot=k, station=t[k], xyz=xyz[k],
                           area=np.full(len(ii), area), base=q["uv"], normal=normal, valid=valid,
                           target=np.isin(ii, focus)))
    return {key:np.concatenate([g[key] for g in groups]) for key in groups[0]}, want


def capture(job, shot, targets, policy):
    w, _, quality, _, _, cfg, *_ = job[0][0]
    c = shot.c
    require(np.all(np.diff(c.pts) == w["step"]), "non-native exposure interval")
    d, want = grid(shot, targets, policy)
    boxes, _ = people(w, c.pts)
    with np.load(quality/"profiles.npz") as p:
        timer = p["timer_on"]
    seen = np.zeros_like(want)
    safe = np.zeros((len(d["frame"]), len(SHIFTS)), bool)
    pixels = np.zeros(safe.shape+(5, 2*RADIUS+1), np.uint8)
    for lo, hi in intervals(want):
        for j, planes, gate in frames(w, c.pts[lo:hi]):
            i = lo+j
            if not want[i]:
                continue
            require(not seen[i], "repeated exposure")
            seen[i] = True
            hide = w["hud"]+list(boxes[i])
            if timer[i]:
                hide.append(cfg["timer_xyxy"])
            if gate:
                hide.append(gate["xy_bounds"])
            ids = np.flatnonzero((d["frame"] == i) & d["valid"])
            n = d["normal"][ids]
            extent = RADIUS*abs(n)+6*abs(n[:, ::-1])+3
            for col, move in enumerate(SHIFTS):
                uv = d["base"][ids]+n*move
                ok = (((uv-extent >= 0) & (uv+extent < [1920, 1080])).all(1)
                      & ~footprint(uv, extent, hide))
                keep = ids[ok]
                if len(keep):
                    safe[keep, col] = True
                    pixels[keep, col] = strips(planes, uv[ok].astype("f"), n[ok].astype("f"))
    require(np.array_equal(want, seen), "missed source exposure")
    return dict(d, pts=c.pts, sampled=seen, safe=safe, profiles=pixels)
