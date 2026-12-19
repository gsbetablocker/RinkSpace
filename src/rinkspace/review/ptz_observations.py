"""Measure visible rink materials on the programme itself, in original pixels."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import ptz_quality as quality
from .ptz_conflicts import inward
from .ptz_geometry import field
from .ptz_inputs import digest, frames, require
from .ptz_offset_controls import ink_stations
from .ptz_pixels import people
from .ptz_profiles import footprint, strips
from .ptz_reconstruction import seed_camera
from ..session.ptz_experiment import save_arrays


def inventory(f, w):
    fields = []
    for pid, (key, p) in enumerate(f.paths.items()):
        kind, layer = p["kind"], p["layer"]
        family = quality.family(w["materials"], p["label"], layer)
        require(family != quality.UNKNOWN, p["label"])
        panel = any(v in key for v in ("top_edge", "bottom_edge", "_vertical"))
        if kind == 8 and not panel:
            result = ink_stations(p, w["metres"])
            if result is None or not len(result[1]):
                continue
            s = result[1]
        else:
            end = f.period if kind == 7 else 1.
            grid = np.linspace(0, end, 257)
            length = np.linalg.norm(np.diff(f.exact(key, grid), axis=0), axis=1).sum()*w["metres"]
            stride = .13 if kind == 7 else (.055 if panel else .075)
            n = max(12, int(length/stride))
            s = (np.arange(n)+.5)*end/n
            if panel or kind == 6:
                s = s[(s > .045) & (s < .955)]
        if not len(s):
            continue
        xyz, tangent = f.at(key, s)
        face = np.zeros((len(s), 2))
        if kind in (7, 8):
            loc = s if kind == 7 else np.interp(s, p["knots"], np.array(p["vertices"])[:, 0])
            wall = next(key for key, v in f.paths.items() if v["kind"] == 7)
            wall_xyz, vec = f.at(wall, loc % f.period)
            face = inward(wall_xyz[:, :2], vec[:, :2])
        radial = xyz-np.array(p["parameters"][:3]) if kind in (1, 6) else np.zeros_like(xyz)
        paint = w["spec"].get("wide_lines", {}).get(p["label"])
        color = {"red":1, "blue":-1, None:0}[paint]
        edge = 1 if "bottom_edge" in key else -1 if "top_edge" in key else 0
        names = (pid, family, kind, panel, color, edge)
        fields.append(dict(zip(("path", "family", "kind", "panel", "color", "edge"),
                               (np.full(len(s), x) for x in names)),
                           station=s, xyz=xyz, tangent=tangent, face=face, radial=radial))
    return {key:np.concatenate([r[key] for r in fields]) for key in fields[0]}


def sites(f, c, i, inv, pose):
    # Broad-phase visibility only. All final coordinates, derivatives and
    # row exposures come from the same native model that is used in fitting.
    offset = inv["xyz"]-pose["centre"][i]
    loc = offset@pose["rotation"][i].T
    wall = inv["kind"] >= 7
    view = ((loc[:, 2] > 0) & (abs(loc[:, 0])*pose["fx"][i] < 1400*loc[:, 2]) &
            (abs(loc[:, 1])*pose["fy"][i] < 950*loc[:, 2]) &
            (~wall | (np.sum(-offset[:, :2]*inv["face"], axis=1) > .001)))
    ids = np.flatnonzero(view)
    if not len(ids):
        return None
    q = c.project(f.core, np.full(len(ids), i), inv["xyz"][ids], jac=True)
    j = q["jacobian_xyz"]
    v = np.einsum("nij,nj->ni", j, inv["tangent"][ids])
    radial = np.einsum("nij,nj->ni", j, inv["radial"][ids])
    norm = np.linalg.norm(v, axis=1)
    normal = v[:, ::-1]*[-1, 1]/np.maximum(1.e-9, norm[:, None])
    align = np.sum(radial*normal, axis=1)
    arc = np.isin(inv["kind"][ids], [1, 6])
    normal[np.where(arc, align < 0, normal[:, 1] < 0)] *= -1
    uv = q["uv"]
    valid = ((q["status"] == 0) & (norm > .01) & (uv >= 0).all(1) & (uv < [1920, 1080]).all(1)
             & (~arc | (abs(align) > 7.)) & ((inv["kind"][ids] != 7) | (normal[:, 1] > .75)))
    # Thin adjacent stations along long projected curves, retaining both ends.
    ii = np.flatnonzero(valid)
    if not len(ii):
        return None
    cells = (uv[ii]//10).astype(int)
    _, keep = np.unique(inv["path"][ids[ii]]*30000+cells[:, 0]*120+cells[:, 1], return_index=True)
    sel = ii[np.sort(keep)]
    return ids[sel], uv[sel], normal[sel], norm[sel]


def bracket_mask(boxes, missing, i, limit):
    """Conservative exclusion only. Never propagate an image measurement."""
    before = np.flatnonzero(~missing[max(0,i-limit):i]) + max(0,i-limit)
    after = np.flatnonzero(~missing[i+1:i+limit+1]) + i+1
    if not len(before) or not len(after) or after[0]-before[-1] > limit:
        return None
    left, right = boxes[before[-1]], boxes[after[0]]
    if len(left) != 1 or len(right) != 1:
        return None
    pair = np.asarray([left[0], right[0]])
    width = pair[:, 2:]-pair[:, :2]
    common = pair[:, 2:].min(0)-pair[:, :2].max(0)
    if (common < .5*width.max(0)).any():
        return None
    padding = np.maximum([70., 60.], .5*width.max(0))
    return np.r_[pair[:, :2].min(0)-padding, pair[:, 2:].max(0)+padding].tolist()


def occluders(w, pts, *, bridge=None):
    boxes, stamps = people(w, pts)
    require(np.array_equal(pts, stamps), "need exact mask entries")
    missing = np.array([not len(b) for b in boxes])
    # Record missing detections. Conservative nearby boxes only mask pixels.
    for i in np.flatnonzero(missing):
        for j in range(max(0, i-4), min(len(pts), i+5)):
            if not missing[j]:
                boxes[i].extend((np.asarray(boxes[j])+[-55, -45, 55, 45]).tolist())
        if not len(boxes[i]) and bridge is not None:
            limit = int(.24*w["tb"][1]/(w["step"]*w["tb"][0]))
            box = bracket_mask(boxes, missing, i, limit)
            if box is not None:
                boxes[i].append(box)
                bridge.append([i, *box])
        if not len(boxes[i]):
            boxes[i].append([0, 0, 1920, 1080])
    return boxes, missing


def profile(planes, ids, base, normal, inv, boxes):
    extent = abs(normal)*24+abs(normal[:, ::-1])*6+3
    inside = ((base-extent >= 0) & (base+extent < [1920, 1080])).all(1)
    safe = inside & ~footprint(base, extent, boxes)
    ii = np.flatnonzero(safe)
    out = np.full(len(ids), 1, np.int8)
    out[~inside] = 2
    stats = np.zeros((len(ids), 6), np.float32)
    if not len(ii):
        return out, stats
    raw = strips(planes, base[ii].astype("f"), normal[ii].astype("f"))
    families = inv["family"][ids[ii]]
    vals, strong, clear = quality.measure(raw, families, normal[ii, 1])
    stats[ii] = vals
    ink = families == quality.PRINT
    strong &= ~ink | (vals[:, 1] >= 15)
    # Require ice-coloured shoulders and reject reflections and dark silhouettes.
    ice = inv["kind"][ids[ii]] < 7
    shoulders = np.minimum(raw[:, 0, :5].mean(1), raw[:, 0, -5:].mean(1))
    strong &= ~ice | (shoulders > 111)
    out[ii] = np.where(~strong, 3, np.where(~clear, 4, 0))
    # Where the white substrate continues into white framing, the nearest
    # contrast often belongs to coloured trim. Require the printed side to be
    # darker, the outside light and near neutral *at the measured transition*.
    edge = inv["edge"][ids[ii]]
    j = np.flatnonzero((edge != 0) & (out[ii] == 0))
    if len(j):
        step = edge[j, None]*np.arange(3, 7)
        at = 24+np.rint(vals[j, :1]).astype(int)
        inside = raw[j[:, None], 0, at-step].mean(1)
        outside = raw[j[:, None], 0, at+step].mean(1)
        hue = raw[j[:, None], 3, at+step].mean(1)-raw[j[:, None], 4, at+step].mean(1)
        ok = (outside-inside >= 9.) & (outside >= 144.) & (abs(hue) <= 11.)
        out[ii[j[~ok]]] = 7
    # Resolve broad ice paint against a nearby lane. A narrow shoulder pair
    # without the expected signed colour change is not a measured stripe.
    sign = inv["color"][ids[ii]]
    j = np.flatnonzero(sign)
    if len(j):
        chroma = (raw[j, 4].astype(float)-raw[j, 3])*sign[j, None]
        at = 24+np.rint(vals[j, :1]).astype(int)
        mid = np.take_along_axis(chroma, at+np.arange(-1, 2), axis=1).mean(1)
        side = np.maximum(chroma[:, :4].mean(1), chroma[:, -4:].mean(1))
        out[ii[j[mid-side < 1.25]]] = 7
    return out, stats


def yellow_exit(chroma):
    """Locate the lower half-height of one diffuse yellow band on three scans.

    A reflection can give a second, weaker yellow plateau on the ice. Measure
    the exit relative to that local shoulder, with white board above the band.
    """
    v = cv2.GaussianBlur(chroma.astype("f"), (5, 1), 1.)
    peak = v.max(1)
    left, right = v[:, :5].mean(1), v[:, -5:].mean(1)
    height = peak-right
    level = (peak+right)*.5
    inside = v >= level[:, None]
    i = np.arange(len(v))
    k = (v.shape[1]-1-inside[:, ::-1].argmax(1)).clip(0, v.shape[1]-2)
    frac = (v[i, k]-level)/np.maximum(.01, v[i, k]-v[i, k+1])
    shift = 2*(k+frac.clip(0., 1.))-(v.shape[1]-1)
    width = 2*inside.sum(1)
    clean = ((peak >= 8.) & (peak-left >= 6.) & (height >= 5.) &
             (np.count_nonzero(np.diff(inside, axis=1), axis=1) == 2) &
             (width >= 12.) & (width <= 50.) & (abs(shift) < 32.) &
             (np.ptp(v[:, -5:], axis=1) <= 3.))
    q = np.c_[shift, height, width].reshape(-1, 3, 3)
    spread = np.ptp(q[:, :, 0], axis=1)
    good = clean.reshape(-1, 3).all(1) & (spread <= 4.) & (np.ptp(q[:, :, 2], axis=1) <= 8.)
    return np.c_[np.median(q, axis=1), spread, np.zeros((len(q), 2))], good


def long_profiles(planes, ids, base, normal, inv, boxes, flags, stats):
    """Retry unresolved lines and kick plates at double spacing, before corroboration."""
    family = inv["family"][ids]
    line = family == quality.LINE
    yellow = (family == quality.YELLOW) & (normal[:, 1] > .75)
    extra = np.zeros(len(ids), bool)
    for is_line, choose, reach in ((True, line, 48), (False, yellow, 64)):
        ii = np.flatnonzero(choose & np.isin(flags, [3, 4, 7]))
        if not len(ii):
            continue
        extent = abs(normal[ii])*reach+abs(normal[ii, ::-1])*9+3
        safe = (((base[ii]-extent >= 0) & (base[ii]+extent < [1920, 1080])).all(1)
                & ~footprint(base[ii], extent, boxes))
        jj = ii[safe]
        if not len(jj):
            continue
        p = (base[jj, None, None]+normal[jj, None, None]*np.arange(-reach, reach+1, 2)[None, None, :, None]
             +normal[jj, None, None, ::-1]*[-1, 1]*np.array([0, -9, 9])[None, :, None, None])
        grid = p.reshape(-1, p.shape[2], 2).astype("f")
        if is_line:
            raw = cv2.remap(planes[0], grid, None, cv2.INTER_LINEAR).astype("f")
            y = quality.blur(raw.reshape(-1, 3, grid.shape[1]))
            values, strong, clear = quality.line_readings(y)
            values[:, [0, 2, 3, 4]] *= 2.
            shoulders = np.minimum(raw[:, :5].mean(1), raw[:, -5:].mean(1))
            good = (strong & clear & (values[:, 2] >= 8.) & (values[:, 3] <= 4.)
                    & (shoulders.reshape(-1, 3).min(1) > 111.))
            # The original short scan might have sampled the shoulder. At the
            # measured dark centre still require the signed paint colour.
            sign = inv["color"][ids[jj]]
            ix = np.flatnonzero((sign != 0) & good)
            if len(ix):
                sub = (grid.reshape(-1, 3, grid.shape[1], 2)[ix].reshape(-1, grid.shape[1], 2)-.5)*.5
                u, v = [cv2.remap(a, sub, None, cv2.INTER_LINEAR).astype("f") for a in planes[1:]]
                hue = (v-u).reshape(len(ix), 3, -1)*sign[ix, None, None]
                pos = np.rint((reach+values[ix, 0])/2).astype(int)
                centre = np.take_along_axis(hue, pos[:, None, None]+np.arange(-2, 3), axis=2).mean(2)
                shoulder = np.maximum(hue[:, :, :4].mean(2), hue[:, :, -4:].mean(2))
                good[ix] &= ((centre-shoulder) >= 1.25).sum(1) >= 2
        else:
            grid = (grid-.5)*.5
            u, v = [cv2.remap(plane, grid, None, cv2.INTER_LINEAR).astype("f") for plane in planes[1:]]
            values, good = yellow_exit(v-u)
        stats[jj[good]] = values[good]
        flags[jj[good]] = 0
        extra[jj[good]] = True
    return extra


def corroborate(flags, stats, ids, base, normal, inv):
    path = inv["path"][ids]
    kind = inv["kind"][ids]
    j = np.flatnonzero(flags == 0)
    if not len(j):
        return
    uv = base+stats[:, :1]*normal
    # Two competing model paths may find the very same stripe. Reject both
    # assignments if the local profiles do not resolve their identities.
    pairs = cKDTree(uv[j]).query_pairs(6., output_type="ndarray")
    if len(pairs):
        l, r = j[pairs].T
        conflict = (path[l] != path[r]) & (abs(np.sum(normal[l]*normal[r], axis=1)) > .86)
        flags[l[conflict]] = 5
        flags[r[conflict]] = 5
    j = np.flatnonzero(flags == 0)
    if not len(j):
        return
    # Require support from separated neighbouring sites on this same physical
    # path. Do not reward closeness to the projection in the profile search.
    u = np.c_[uv[j], path[j]*300.]
    pairs = cKDTree(u).query_pairs(165., output_type="ndarray")
    a, b = j[pairs].T
    distance = np.linalg.norm(uv[a]-uv[b], axis=1)
    similar = ((distance > 8.) & (abs(stats[a, 0]-stats[b, 0]) < 3.5) &
               (np.sum(normal[a]*normal[b], axis=1) > .87))
    neighbours = np.bincount(np.r_[a[similar], b[similar]], minlength=len(path))
    flags[(flags == 0) & (neighbours < np.where(kind == 8, 1, 2))] = 6


def wide_profiles(planes, ids, base, normal, inv, boxes, flags, stats):
    """Broad coloured paint may be wider than either shoulder of a short strip."""
    color = inv["color"][ids]
    ii = np.flatnonzero(color != 0)
    if not len(ii):
        return
    extent = abs(normal[ii])*147+abs(normal[ii, ::-1])*8+3
    valid = (((base[ii]-extent >= 0) & (base[ii]+extent < [1920, 1080])).all(1)
             & ~footprint(base[ii], extent, boxes))
    k = ii[valid]
    if not len(k):
        return
    # ±144 native pixels with three parallel scans. Demand the same tint,
    # both clean background shoulders and consistent width and midline.
    t = np.arange(-144, 145, 2)
    p = (base[k, None, None]+normal[k, None, None]*t[None, None, :, None]
         +normal[k, None, None, ::-1]*[-1, 1]*np.array([-8, 0, 8])[None, :, None, None])
    grid = p.reshape(-1, len(t), 2).astype("f")
    def sample(a, g):
        return cv2.remap(planes[a], g, None, cv2.INTER_LINEAR).astype("f")
    y = sample(0, grid)
    uv = (grid-.5)*.5
    v = (sample(2, uv)-sample(1, uv))*np.repeat(color[k], 3)[:, None]
    v = cv2.GaussianBlur(v.astype("f"), (5, 1), 1.)
    lo, hi = v[:, :10].mean(1), v[:, -10:].mean(1)
    peak = v[:, 47:-47].max(1)
    amp = peak-np.maximum(lo, hi)
    edges = []
    for vals, background in [(v, lo), (v[:, ::-1], hi)]:
        level = (peak+background)*.5
        j = (vals > level[:, None]).argmax(1).clip(1)
        i = np.arange(len(vals))
        prev = vals[i, j-1]
        frac = (level-prev)/np.maximum(vals[i, j]-prev, 1.e-5)
        edges.append(t[j-1]+2*frac.clip(0., 1.))
    left, right = edges[0], -edges[1]
    centre, width = .5*(left+right), right-left
    strong = ((amp > 5.) & (width >= 18.) & (width < 220.) & (abs(centre) < 42.) &
              (np.minimum(y[:, :10].mean(1), y[:, -10:].mean(1)) > 118.))
    span = np.ptp(centre.reshape(-1, 3), axis=1)
    spread = np.ptp(width.reshape(-1, 3), axis=1)
    ok = strong.reshape(-1, 3).all(1) & (span <= 3.) & (spread < 10.)
    if ok.any():
        med = np.median(np.c_[centre, amp, width].reshape(-1, 3, 3), axis=1)
        stats[k[ok], :3] = med[ok]
        stats[k[ok], 3:] = np.c_[span, spread, np.full(len(span), -1.)][ok]
        flags[k[ok]] = 0


def capture(w, k, *, destination=None, legacy=False, bridge_mask=True):
    cv2.setNumThreads(1)
    f = field(w)
    c = seed_camera(w, k)
    inv = inventory(f, w)
    bridged = []
    boxes, missing = occluders(w, c.pts, bridge=bridged if bridge_mask and not legacy else None)
    counts = np.zeros((len(c.pts), 8), np.int32)
    entries = []
    pose = c.pose(f.core, c.time)
    require(not np.any(pose["status"]), "invalid camera")
    for i, planes, _ in frames(w, c.pts):
        result = sites(f, c, i, inv, pose)
        if result is None:
            continue
        ids, base, normal, rate = result
        hide = w["hud"]+boxes[i]
        flags, stats = profile(planes, ids, base, normal, inv, hide)
        wide_profiles(planes, ids, base, normal, inv, hide, flags, stats)
        extended = np.zeros(len(ids), bool)
        if not legacy and pose["fx"][i] >= 10*planes[0].shape[1]:
            extended = long_profiles(planes, ids, base, normal, inv, hide, flags, stats)
        corroborate(flags, stats, ids, base, normal, inv)
        counts[i] = np.bincount(flags, minlength=8)
        entries.append(dict(frame=np.full(len(ids), i, np.int32), site=ids.astype(np.int32),
                            base=base.astype("f"), normal=normal.astype("f"), rate=rate.astype("f"),
                            flags=flags, stats=stats, extended=extended))
    require(entries and counts[:, 0].sum() > 0, k+" no material support")
    data = {key:np.concatenate([v[key] for v in entries]) for key in entries[0]}
    if legacy:
        del data["extended"]
    if bridged:
        data["bracket_masks"] = np.asarray(bridged)
    file = destination if destination is not None else w["out"]/(k+"_source.npz")
    save_arrays(file, **data, counts=counts, clock=c.pts, mask_missing=missing, source_sha256=w["source_sha256"],
                field_sha256=w["field"], seed_sha256=digest(w["out"]/(k+"_seed.npz")),
                mask_sha256=digest(w["mask"]), path_keys=f.keys, site_path=inv["path"],
                site_station=inv["station"], site_family=inv["family"], site_panel=inv["panel"])
    live = data["flags"] == 0
    print("observed", k, counts[:, 0].sum(), "unsupported", sum(counts[:, 0] == 0),
          "by family", np.bincount(inv["family"][data["site"][live]], minlength=7), flush=True)


def recover(w, k):
    """Reproduce a lost native capture without overwriting a seed, fit or profile."""
    from ..ptz_storage import staging, publish

    root = w["out"]
    path = root / (k + "_source.npz")
    require(path.resolve().parent == root and not path.is_symlink(), "unsafe recovery destination")
    with np.load(root / (k + "_final_data.npz")) as z:
        require(str(z["source_sha256"]) == w["source_sha256"] and str(z["field_sha256"]) == w["field"],
                "different source or geometry")
        expected = str(z["profiles_sha256"])
    seed_camera(w, k)
    if not path.exists():
        with staging(path) as temp:
            # Older captures predate the long-focal search and its per-site flag.
            # Only the recorded file digest can select the correct reader.
            capture(w, k, destination=temp, legacy=True)
            if digest(temp) != expected:
                capture(w, k, destination=temp)
                with np.load(temp) as z:
                    bracketed = "bracket_masks" in z
                if bracketed and digest(temp) != expected:
                    capture(w, k, destination=temp, bridge_mask=False)
            require(digest(temp) == expected, k + " different regenerated image profiles")
            publish(temp, path, replace=False)
    require(digest(path) == expected, k + " changed image profiles")
    with np.load(path) as z:
        shot = w["shots"][k]
        require(np.array_equal(z["clock"], shot["pts"][shot["live"]])
                and str(z["source_sha256"]) == w["source_sha256"] and str(z["field_sha256"]) == w["field"]
                and str(z["mask_sha256"]) == digest(w["mask"])
                and str(z["seed_sha256"]) == digest(root / (k + "_seed.npz")), k + " profile binding")
    print("verified original profile", k, expected, path.stat().st_size, flush=True)


def observe(w, args):
    shots = [args.shot] if args.shot else list(w["shots"])
    if "selected_mount" in w:
        shots = [k for k in shots if w["shots"][k]["mount"] == w["selected_mount"]]
    if len(shots) == 1:
        capture(w, shots[0])
        return
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(capture, w, k) for k in sorted(shots, key=lambda k: -len(w["shots"][k]["pts"]))]
        for job in jobs:
            job.result()


def read_panels(w, k):
    """Full-height independent trace, including lateral support in tight crops."""
    from .ptz_sweep_panels import capture as edges, inventory as panels
    c = seed_camera(w, k)
    f = field(w)
    wanted = np.ones(len(c.pts), bool)
    d = edges(w, c, panels(f), wanted, ~wanted, w["materials"]["timer_xyxy"])
    require(np.array_equal(d["mask_pts"], c.pts), k+" mask clock")
    save_arrays(w["out"]/(k+"_panels.npz"), **d, source_sha256=w["source_sha256"],
                seed_sha256=digest(w["out"]/(k+"_seed.npz")))
    print(k, "confirmed edges", int(d["edges"][:, -1].sum()), flush=True)
