"""Candidate identities and original-pixel measurements. No PTZ changes here."""
from __future__ import annotations

import cv2
import numpy as np

from .ptz_geometry import on_ice, residuals
from .ptz_inputs import frames, require
from .ptz_pixels import people
from .ptz_profiles import footprint, strips


def candidates(shot, e, z, spec, back):
    names = shot.names
    require(shot.w["field"] in spec["fields"] and np.array_equal(shot.idx, e["row"])
            and np.array_equal(z["row"], e["row"]) and np.array_equal(z["pts"], shot.c.pts)
            and np.array_equal(shot.c.pts, e["pts"]) and np.array_equal(shot.a["path"], e["path"]),
            "identity input alignment")
    source = spec["priority"]+spec["inspect"]
    require(all((names == v).sum() == 1 for v in source), "ambiguous source")
    ice = np.isin(names[e["path"]], source) & (e["kind"] == 1)
    # Use either camera only to nominate a location to inspect.
    ice &= np.maximum(abs(z["anchor_err"][:, 0]), abs(z["anchor_err"][:, -1])) >= 7.
    letter = np.isin(np.array(shot.f.keys)[e["path"]], spec["positive_x_contours"])
    hidden = np.zeros(shot.n, bool)
    for row in back:
        j = np.searchsorted(e["row"], int(row["row"]))
        require(row["evidence"] == "packet" and int(row["row"]) == e["row"][j]
                and int(row["pts"]) == shot.c.pts[e["frame"][j]] and int(row["pid"]) == e["path"][j]
                and row["path"] == shot.f.keys[e["path"][j]], "visibility link")
        hidden[j] = True
    require(hidden.sum() == len(back), "duplicate backface")
    ii = np.flatnonzero(ice | letter | hidden)
    n = len(ii)
    return dict(index=ii, row=shot.idx[ii], frame=e["frame"][ii], path=e["path"][ii],
                pts=shot.c.pts[e["frame"][ii]], kind=e["kind"][ii], original=shot.pixel[ii],
                uv=e["uv"][ii].astype(float), old_error=z["anchor_err"][ii][:, [0, -1]],
                source=np.select([hidden[ii], letter[ii]], ["back", "letter"], default="ice"),
                fixed=shot.a["fixed"][ii], gate=shot.a["gate_row"][ii], radius=shot.a["radius"][ii],
                rival=np.full(n, -1, int), family=np.full(n, "unknown", "U12"),
                xy=np.full((n, 2), np.nan), distance=np.full((n, 2), np.nan),
                other=np.full(n, np.inf), station=np.full(n, np.nan),
                align=np.full(n, np.nan), normal=e["normal"][ii].astype(float),
                world=shot.a["xyz"][ii].copy())


def rivals(shot, d, spec, control):
    c, f = shot.c, shot.f
    unit = shot.w["metres"]
    ix = np.flatnonzero(d["source"] == "ice")
    if not len(ix):
        return
    def label(name):
        hit = np.flatnonzero(shot.names == name)
        require(len(hit) == 1, "missing unique ice label "+name)
        return hit[0]
    def circle(name):
        p = f.paths[f.keys[label(name)]]
        require(p["kind"] == 1, "expected circle")
        a = np.array(p["parameters"])*unit
        return a[:2], a[3]
    frame, uv = d["frame"][ix], d["uv"][ix]
    xy = on_ice(f.core, c, frame, uv)[0]*unit
    require(np.isfinite(xy).all(), "ice inverse")
    d["xy"][ix] = xy
    d["world"][ix, :2] = xy/unit
    d["world"][ix, 2] = 0.
    # Search regions are only negative evidence. Never use their centres
    # as a point correspondence or fit an approximate spot to the scene.
    centres = [circle(name)[0] for name in spec["spot_centres"]]+spec["spot_search_xy_m"]
    for j, center in enumerate(centres):
        hit = ix[np.linalg.norm(xy-center, axis=1) <= .49]
        d["family"][hit], d["rival"][hit] = "spot", -2-j
    for group in spec["houses"]:
        center, radius = circle(group+":outer")
        r = np.linalg.norm(xy-center, axis=1)
        hit = ix[(r < radius+.15) & (r > .1)]
        d["family"][hit], d["rival"][hit] = "house", label(group+":outer")
    for name in [*spec["filled"], *spec["stripes"]]:
        p = label(name)
        n = len(ix)
        loc = dict(row=ix, keep=np.ones(n, bool), frame=frame, path=np.full(n, p), uv=uv,
                   fixed=np.zeros(n, bool), radius=np.full(n, np.inf), station=np.full(n, np.nan))
        a = residuals(f, loc, c)
        projected = control.project(f.core, frame, a["xyz"])
        signed = np.sum((uv-projected["uv"])*a["normal"], axis=1)
        dist = np.c_[a["err"], signed]
        orient = abs(np.sum(shot.a["normal"][d["index"][ix]]*a["normal"], axis=1))
        ok = ((p != d["path"][ix]) & (a["s"] > .002) & (a["s"] < .998)
              & (np.linalg.norm(a["duv"], axis=1) < 10.) & (projected["status"] == 0)
              & (orient >= .90) & np.isfinite(dist).all(1))
        score = abs(dist).max(1)
        prev = np.nan_to_num(abs(d["distance"][ix]).max(1), nan=np.inf)
        d["other"][ix] = np.minimum(d["other"][ix], np.where(ok, np.maximum(score, prev), np.inf))
        use = ok & (score < prev)
        jj = ix[use]
        d["rival"][jj], d["distance"][jj], d["align"][jj] = p, dist[use], orient[use]
        d["family"][jj] = spec["stripes"].get(name, "crease")
        d["normal"][jj] = a["normal"][use]
        d["station"][jj] = a["s"][use]


def collect(shot, d, timer_on, rect):
    """Follow a station for one adjacent exposure each way, measure each strip separately."""
    n = len(d["row"])
    d["raw"] = np.zeros((n, 3, 5, 49), np.uint8)
    d["seen"] = np.zeros((n, 3), bool)
    d["centre"] = np.full((n, 3, 2), np.nan)
    # Horizontal letter profiles span both flanks of a bright stroke.
    d["stroke"] = np.zeros((n, 3, 3, 101), np.uint8)
    probe = np.flatnonzero((d["source"] == "letter") | (d["family"] != "unknown"))
    if not len(probe):
        return
    c = shot.c
    box, _ = people(shot.w, c.pts)
    idx = np.repeat(probe, 3)
    col = np.tile(np.arange(3), len(probe))
    fr = d["frame"][idx]+col-1
    keep = (fr >= 0) & (fr < len(c.pts))
    idx, col, fr = idx[keep], col[keep], fr[keep]
    q = c.project(shot.native, fr, d["world"][idx])
    uv = q["uv"].copy()
    glyph = d["source"][idx] == "letter"
    # Follow the printed station's displacement, retaining the observed scanline.
    uv[glyph] += (d["original"][idx[glyph]] -
                  c.project(shot.native, d["frame"][idx[glyph]], d["world"][idx[glyph]])["uv"])
    d["centre"][idx, col] = uv
    active = np.flatnonzero((q["status"] == 0) & np.isfinite(uv).all(1))
    if not len(active):
        return
    order = active[np.argsort(fr[active])]
    start, end = fr[order[0]], fr[order[-1]]
    offsets = np.searchsorted(fr[order], np.arange(start, end+2))
    for k, planes, gate in frames(shot.w, c.pts[start:end+1]):
        ii = order[offsets[k]:offsets[k+1]]
        if not len(ii):
            continue
        i = k+start
        boxes = shot.w["hud"]+list(box[i])+([rect] if timer_on[i] else [])
        if gate:
            boxes.append(gate["xy_bounds"])
        for ink in (False, True):
            sub = ii[glyph[ii] == ink]
            if not len(sub):
                continue
            normal = d["normal"][idx[sub]]
            span = abs(normal)*24+abs(normal[:, ::-1])*6+1
            mid = uv[sub].copy()
            if ink:
                span[:] = [51, 4]
                mid[:, 0] -= 20
            safe = ((mid-span >= 0) & (mid+span < [1920, 1080])).all(1)
            sub = sub[safe & ~footprint(mid, span, boxes)]
            if not len(sub):
                continue
            rr, cc = idx[sub], col[sub]
            d["seen"][rr, cc] = True
            if ink:
                xy = uv[sub, None, None, :]+np.stack(np.meshgrid(np.arange(-70, 31), [-2, 0, 2]), -1)
                grid = xy.reshape(-1, 101, 2).astype(np.float32)
                d["stroke"][rr, cc] = cv2.remap(planes[0], grid, None, cv2.INTER_LINEAR).reshape(-1, 3, 101)
            else:
                d["raw"][rr, cc] = strips(planes, uv[sub].astype(np.float32), d["normal"][rr].astype(np.float32))


def read_materials(job, spec, back):
    from ..session.ptz_direction import read_shot
    from .ptz_quality_replay import trial
    item, guard, _ = job
    task = item[0]
    shot, e = read_shot(item)
    with np.load(guard/"replay.npz") as z:
        d = candidates(shot, e, z, spec, back)
    with np.load(task[3]/"packet.npz") as z:
        d["material"] = z["material"][d["row"]]
        require(np.array_equal(z["pts"][d["row"]], d["pts"])
                and np.allclose(z["uv"][d["row"]], d["original"], atol=.001, rtol=0), "raw rows")
    rivals(shot, d, spec, trial(shot.c, guard/"guarded.npz"))
    with np.load(task[2]/"profiles.npz") as z:
        collect(shot, d, z["timer_on"], task[5]["timer_xyxy"])
    return d
