"""Source-level quality pass on a verified PTZ audit. Does not write fit inputs."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..session.ptz_experiment import save_arrays
from .ptz_audit import check, save_json
from .ptz_inputs import digest, plan, read, require
from .ptz_profiles import (BORDER, PERSON, HUD, GATE, FOOTPRINT, INVALID, RADIUS,
                           sample, sample_key, valid)


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = [(root/p).resolve() for p in (args.audit, args.out)]
    require(args.workers > 0 and src.is_relative_to(root) and out.is_relative_to(root) and
            not out.is_relative_to(src) and not src.is_relative_to(out), "separate audit and output under data_root")
    spec = read(args.spec)
    require(spec["schema"] == "rinkspace.ptz-quality/1", "quality schema")
    timer = spec.get("timer_xyxy")
    if timer:
        x, y, r, b = timer
        require(all(type(i) is int for i in timer) and 0 <= x < r <= 1920 and 0 <= y < b <= 1080, "timer")
    job = args.spec.parent/spec["job"]
    require(read(src/"audit.json")["job"] == digest(job), "audit job mismatch")
    work = plan(job, args.programme, args.shot)
    require(all(Path(v).name == v and v not in (".", "..") for w in work
                for v in (w["programme"], w["shot"])), "unsafe shot name")
    meta = dict(spec=digest(args.spec), job=digest(job), audit=str(src))
    if out.exists():
        require(args.resume and (out/"quality.json").is_file() and read(out/"quality.json") == meta,
                "choose a fresh directory or --resume with the original inputs")
    else:
        require(args.stage in ("sample", "all"), "sample required")
        out.mkdir(parents=True)
        save_json(out/"quality.json", meta)
    tasks = []
    for w in work:
        section = Path(w["programme"])/w["shot"]
        require(all((p/section).resolve().is_relative_to(p) for p in (src, out)), "invalid shot path")
        require(read(src/section/"source.json") == w, "changed source or registration")
        tasks.append((w, src/section, out/section, spec))
    return tasks, out


def run(args):
    items, out = setup(args)
    stages = ["sample", "classify", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        print(stage, len(items), out, flush=True)
        if stage == "report":
            from .ptz_quality_report import report
            if args.programme or args.shot:
                out = out/"subsets"/(args.programme or "all")/(args.shot or "all")
            out.mkdir(exist_ok=True, parents=True)
            report(items, out, args.cases, args.compare, args.workers, bool(args.programme or args.shot))
            continue
        worker = sample if stage == "sample" else classify
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(worker, item):item[2] for item in items}
            for i, future in enumerate(as_completed(jobs), 1):
                print(stage, i, jobs[future].relative_to(out), future.result(), flush=True)
    return 0


# The image reader never receives the projected pixel or a residual.
LINE, RISE, FALL, BLUE, YELLOW, PRINT, CONTOUR, UNKNOWN = range(8)
FAMILIES = ("line", "outer_or_inner", "middle_or_center", "blue", "yellow", "print", "outline", "unknown")
WEAK, MIXED, MASKED, MATCH, SUSPECT, OFFSET, UNSUPPORTED, CONFLICT = range(8)
STATES = ("weak", "ambiguous", "masked", "supported", "reread", "projection", "unresolved", "conflict")
COLUMNS = ("shift", "strength", "width", "spread", "peak_gap", "rival")
GRID = np.arange(-RADIUS, RADIUS+1)
W = len(GRID)


def family(spec, label, layer):
    if layer == "advertisement":
        return PRINT
    if label == spec.get("blue_top"):
        return BLUE
    if label == spec.get("yellow_bottom"):
        return YELLOW
    if layer != "ice":
        return UNKNOWN
    if label in spec["outline_labels"]:
        return CONTOUR
    if label.endswith(tuple(spec["outline_suffixes"])):
        return RISE if label.endswith((":outer", ":inner")) else FALL
    return LINE


def blur(x):
    return cv2.GaussianBlur(x.reshape(-1, W), (7, 1), 1.35).reshape(x.shape)


def subpixel(gradient, center):
    rows = np.arange(len(center))
    a, b, c = (gradient[rows, center+k] for k in (-1, 0, 1))
    return center + np.clip(.5*(c-a)/np.maximum(2*b-a-c, 1e-6), -.5, .5)


def line_readings(y):
    """Each side of a dark stripe has its own background. Require two edges."""
    n = len(y)
    v = y.reshape(-1, W)
    idx = np.arange(len(v))
    kernel = np.ones((1, 16), np.uint8)
    left = cv2.dilate(v, kernel, anchor=(15, 0))
    right = cv2.dilate(v, kernel, anchor=(0, 0))
    contrast = np.minimum(left, right)-v
    j = contrast[:, 11:-11].argmax(axis=1)+11
    amp = contrast[idx, j]
    bottom = v[idx, j]
    edges = []
    for direction, side in [(-1, left), (1, right)]:
        limit = .5*(side[idx, j]+bottom)
        p = np.clip(j[:, None]+direction*np.arange(1, 16), 0, W-1)
        cross = v[idx[:, None], p] >= limit[:, None]
        k = p[idx, np.argmax(cross, axis=1)]
        a = v[idx, k-direction]
        frac = np.clip((limit-a)/np.maximum(v[idx, k]-a, 1e-6), 0., 1.)
        edges.append(k+direction*(frac-1.))
    center = .5*(edges[0]+edges[1])
    width = edges[1]-edges[0]
    rival = np.max(np.where(abs(GRID[None, :]+RADIUS-j[:, None]) > 10, contrast, 0), axis=1)
    q = np.column_stack([center-RADIUS, amp, width, abs(center-j),
                         rival/np.maximum(amp, .1)]).reshape(n, 3, 5)
    med = np.median(q, axis=1)
    spread = np.ptp(q[:, :, 0], axis=1)
    width_range = np.ptp(q[:, :, 2], axis=1)
    result = np.column_stack([med[:, :3], spread, med[:, 3:]])
    strong = ((med[:, 1] >= 7) & (q[:, 0, 1] >= 5) & (med[:, 2] >= 2.5) &
              (med[:, 2] < 23) & (abs(med[:, 0]) < 12))
    clear = (spread <= 2.8) & (width_range <= 5) & (med[:, 3] <= 3) & (med[:, 4] < .78)
    return result, strong, clear


def transition(v, sign):
    """Peak and local half contrast on a signed edge. Detect competing steps."""
    ii = np.arange(len(v))
    grad = v[:, 6:]-v[:, :-6]
    strength = np.where(sign[:, None] == 0, abs(grad), grad*sign[:, None])
    j = np.argmax(strength[:, 5:-5], axis=1)+5
    peak = subpixel(strength, j)+3
    height = strength[ii, j]
    rival = np.max(np.where(abs(np.arange(W-6)-j[:, None]) >= 8, strength, 0), axis=1)
    polarity = np.sign(grad[ii, j])
    at = j+3
    # Interpolate the central crossing between local shoulders.
    q = v[ii[:, None], at[:, None]+np.arange(-7, 8)]*polarity[:, None]
    lo, hi = q[:, :3].mean(1), q[:, -3:].mean(1)
    delta = hi-lo
    center = .5*(lo+hi)
    rising = (q[:, :-1] < center[:, None]) & (q[:, 1:] >= center[:, None])
    z = np.argmax(rising, axis=1)
    fraction = (center-q[ii, z])/np.maximum(q[ii, z+1]-q[ii, z], .01)
    half = at-7+z+np.clip(fraction, 0., 1.)
    width = 6*delta/np.maximum(height, .1)
    conflict = (rising.sum(axis=1) != 1) | (height <= 0)
    return half-RADIUS, delta, width, abs(peak-half), rival/np.maximum(height, .1), conflict


def plateau(v):
    """Use long shoulders only where a single step connects two flat plateaux."""
    a, b = v[:, :5].mean(1), v[:, -5:].mean(1)
    delta = b-a
    level = (v-a[:, None])/np.where(abs(delta) > .1, delta, 1.)[:, None]
    good = ((np.ptp(level[:, :5], axis=1) < .16) & (np.ptp(level[:, -5:], axis=1) < .16) &
            ((np.maximum.accumulate(level, axis=1)-level).max(1) < .20))
    ii = np.arange(len(v))
    def cross(x):
        j = np.argmax(level >= x, axis=1).clip(1)
        u = level[ii, j-1]
        return j-1-RADIUS+np.clip((x-u)/np.maximum(level[ii, j]-u, .001), 0., 1.)
    return cross(.5), abs(delta), cross(.9)-cross(.1), good


def edge_readings(y, kinds, chroma, normal_y):
    v = y.mean(1)
    sign = (kinds == RISE).astype(np.int8)-(kinds == FALL).astype(np.int8)
    shift, amp, width, diff, rival, broken = transition(v, sign)
    # Look for the same signed edge in all three parallel strips.
    g = y[:, :, 6:]-y[:, :, :-6]
    ii = np.arange(len(v))
    ix = np.rint(shift+RADIUS-3).astype(int).clip(4, W-11)
    pol = np.sign(g.mean(1)[ii, ix])
    loc = ix[:, None]+np.arange(-4, 5)
    slopes = g[ii[:, None], :, loc]*pol[:, None, None]
    spread = np.ptp(slopes.argmax(1), axis=1)
    neighbour = slopes.max(1).min(1)
    strong = (amp >= 9) & (width > 0) & (width <= 12.5) & (abs(shift) < 15)
    clear = (spread <= 3) & (diff <= 1.65) & (rival < .72) & (neighbour >= 4.) & ~broken
    # A printed stroke may have two equally strong boundaries. A projected
    # letter name supplies no evidence that a different peak is its edge.
    rail = (kinds == BLUE) | (kinds == YELLOW)
    if rail.any():
        ids = np.flatnonzero(rail)
        u, cr = chroma[ids].astype(np.float32).transpose(1, 0, 2)
        blue = kinds[ids] == BLUE
        color = blur((u-cr)*np.where(blue, 1., -1.).astype(np.float32)[:, None])
        # The top edge enters blue going down the picture. The bottom
        # edge exits yellow. A stronger step on the other side is irrelevant.
        direction = np.sign(normal_y[ids])*np.where(blue, 1., -1.)
        cs, ca, cw, cd, cratio, fail = transition(color, direction)
        k = np.rint(cs).astype(int)+RADIUS
        sample = np.arange(len(ids))
        inner = color[sample, (k+4*direction).astype(int).clip(0, W-1)]
        outer = color[sample, (k-4*direction).astype(int).clip(0, W-1)]
        vivid = ((abs(normal_y[ids]) > .15) & (inner >= np.where(blue, 8, 5)) &
                 (ca >= np.where(blue, 6, 4)) & (inner-outer >= 3))
        distance = abs(cs-shift[ids])
        agree = (distance <= 3.) & (amp[ids] >= 6.) & ~broken[ids]
        # Native chroma has one sample per two pixels. A flat luma edge
        # can corroborate an existing point in colour only, never move it.
        stable = vivid & ~fail & (cd <= 2.) & (cratio < .8) & (cw > 0.) & (cw < 13.)
        strong[ids] = vivid & (abs(cs) < 15)
        clear[ids] = stable & ((agree & (spread[ids] <= 3.)) | ((abs(cs) <= 3) & (ca >= 10)))
        shift[ids], amp[ids], width[ids] = cs, ca, cw
        diff[ids], rival[ids] = distance, cratio
        ls, la, lw, single = plateau(v[ids])
        bs, ba, _, solid = plateau(color)
        wide = (single & solid & vivid & (la > 32) & (ba >= 9) & (lw >= 7) & (lw <= 30) &
                ((color[:, -1]-color[:, 0])*direction > 0))
        select = ids[wide]
        shift[select], amp[select], width[select] = ls[wide], la[wide], lw[wide]
        diff[select] = abs(bs-ls)[wide]
        side = plateau(y[select].reshape(-1, W))[0].reshape(-1, 3)
        spread[select] = np.ptp(side, axis=1)
        strong[select] = abs(shift[select]) < 12
        clear[select] = (diff[select] <= 3.5) & (spread[select] <= 3.)
    result = np.column_stack([shift, amp, width, spread, diff, rival])
    return result, strong, clear


def measure(raw, kinds, normal_y):
    y = blur(raw[:, :3].astype(np.float32))
    n = len(y)
    stats = np.empty((n, len(COLUMNS)), np.float32)
    strong = np.zeros(n, bool)
    clear = np.zeros(n, bool)
    for line in [True, False]:
        take = (kinds == LINE) == line
        if take.any():
            fn = (line_readings(y[take]) if line else
                  edge_readings(y[take], kinds[take], raw[take, 3:], normal_y[take]))
            stats[take], strong[take], clear[take] = fn
    return stats, strong, clear


def decide(stats, strong, clear, flags, kinds, signed, probes):
    shift = stats[:, 0]
    result = np.full(len(kinds), WEAK, np.uint8)
    result[strong] = MIXED
    reliable = strong & clear
    band = (kinds == BLUE) | (kinds == YELLOW)
    radius = np.where(band, np.maximum(3., .25*stats[:, 2]), 2.5)
    near = abs(shift) <= radius
    result[reliable & near] = MATCH
    result[reliable & (abs(shift) >= radius+2.) & (kinds != PRINT)] = SUSPECT
    # Only image-supported observations can diagnose the fitted curve.
    # Probe-only shifts are reported as gaps, never as observation errors.
    result[(result == MATCH) & (abs(signed+shift) >= np.maximum(4, radius*1.5)) & (abs(signed) >= 3)] = OFFSET
    result[probes & reliable] = MATCH
    result[probes & reliable & (abs(shift) >= 4)] = OFFSET
    result[(flags & (PERSON | HUD | GATE | FOOTPRINT)) != 0] = MASKED
    result[((flags & (BORDER | INVALID)) != 0) | (kinds == UNKNOWN) | ~np.isfinite(signed)] = UNSUPPORTED
    return result


def apply_crossings(states, fixed, secondary, origin, normal, shifts):
    """Keep diagnostics on both axes. One good line does not verify an intersection."""
    out = states.copy()
    out[fixed] = UNSUPPORTED
    second = np.flatnonzero(secondary)
    if not len(second):
        return out
    lookup = np.full(int(origin.max())+1, -1, int)
    primary = np.flatnonzero(fixed & ~secondary)
    lookup[origin[primary]] = primary
    p = lookup[origin[second]]
    require((p >= 0).all() and len(np.unique(p)) == len(p), "unpaired intersection")
    n = np.stack([normal[p], normal[second]], axis=1)
    angle = abs(np.linalg.det(n))
    for j, (a, b) in enumerate(zip(p, second)):
        pair = states[[a, b]]
        if MASKED in pair:
            out[a] = MASKED
        elif UNSUPPORTED in pair:
            out[a] = UNSUPPORTED
        elif WEAK in pair or angle[j] < .4:
            out[a] = WEAK
        elif all(x in (MATCH, OFFSET) for x in pair):
            delta = np.linalg.solve(n[j], shifts[[a, b]])
            out[a] = MIXED if np.linalg.norm(delta) > 3 else max(pair)
        else:
            out[a] = MIXED
    return out


def band_overlap(xy, jac, normal, width, center, inner, outer):
    """Could a dark stripe be the annulus between two projected boundaries?

    Local inverse derivative maps the measured width into world units.
    This is a veto on identity, never a positive assignment to the ring.
    """
    d = xy-center
    radius = np.linalg.norm(d, axis=1)
    grad = np.einsum("ni,nij->nj", d/np.maximum(radius[:, None], 1e-12), jac)
    radial = abs(np.sum(grad*normal, axis=1))
    expected = (outer-inner)/np.maximum(radial, 1e-12)
    rival = ((abs(radius-.5*(inner+outer)) <= .45*(outer-inner)) &
             (radial >= .85*np.linalg.norm(grad, axis=1)) &
             (width >= 6.) & (width >= .60*expected) & (width <= 1.60*expected))
    return rival, expected


def competing_bands(w, src, paths, ii, origin, normal, measurements):
    from .ptz_geometry import field
    if not len(ii):
        return
    f = field(w)
    labels = {label: i for i, (_, label, layer) in enumerate(paths) if layer == "ice"}
    with np.load(src/"ice.npz") as g:
        rows = g["index"]
        j = np.searchsorted(rows, origin[ii])
        require(np.array_equal(rows[j], origin[ii]), "missing ground ray")
        xy = g["xy"][j]
        jac = g["cm_per_px"][j]/(100*w["metres"])
    n = normal[ii]
    xy += np.einsum("nij,nj->ni", jac, n*measurements[ii, :1])
    for label, pid in labels.items():
        if not label.endswith(":outer"):
            continue
        partner = labels.get(label[:-6]+":middle")
        if partner is None:
            continue
        a, b = [f.paths[paths[k][0]] for k in (partner, pid)]
        if a["kind"] != 1 or b["kind"] != 1:
            continue
        inside, outside = a["parameters"], b["parameters"]
        center = np.array(outside[:2])
        r0, r1 = inside[3], outside[3]
        if r0 >= r1 or np.linalg.norm(center-inside[:2]) > .1*(r1-r0):
            continue
        matched, width = band_overlap(xy, jac, n, measurements[ii, 2], center, r0, r1)
        if matched.any():
            yield ii[matched], pid, width[matched]



def classify_key(dest, spec):
    return dict(code=digest(Path(__file__)), strips=digest(dest/"profiles.json"), materials=spec)


def classify(item):
    w, src, dest, spec = item
    cv2.setNumThreads(1)
    for stage in ("geometry", "pixels"):
        check(w, src, stage)
    require(valid(dest, "profiles", sample_key(src, spec)), f"stale strips {dest}")
    key = classify_key(dest, spec)
    if valid(dest, "scores", key):
        return "cached"
    with np.load(dest/"profiles.npz") as z:
        pts, origin, frame, pid, normal, flags, secondary, raw = (
            z[k] for k in ("pts", "origin", "frame", "path", "normal", "flags", "secondary", "raw"))
    paths = read(src/"paths.json")
    families = np.array([family(spec, label, layer) for _, label, layer in paths]+[UNKNOWN], np.int8)
    kinds = families[pid]
    probes = origin < 0
    ii = np.flatnonzero(~probes)
    actual = ii[~secondary[ii]]
    n = len(frame)
    fixed, near = np.zeros(n, bool), np.zeros(n, bool)
    signed = np.zeros(n, np.float32)
    row = np.full(n, -1, np.int32)
    with np.load(src/"rows.npz") as z, np.load(src/"pixels.npz") as pix:
        require(np.array_equal(pix["pts"], pts), "classifier PTS")
        require(np.array_equal(np.sort(origin[actual]), np.flatnonzero(z["current"] & z["keep"])),
                "incomplete packet")
        row[ii] = z["row"][origin[ii]]
        fixed[ii] = z["fixed"][origin[ii]]
        xyz = z["xyz"][origin[ii]]
        near[ii] = np.sum(pix["centre"][frame[ii], 0, :2]*xyz[:, :2], axis=1) > 0
        signed[ii] = np.sum(normal[ii]*z["duv"][origin[ii]], axis=1)
    measurements = np.empty((n, len(COLUMNS)), np.float32)
    lateral = np.empty(n, np.uint8)
    for i in range(0, n, 10000):
        s = slice(i, i+10000)
        m, strong, clear = measure(raw[s], kinds[s], normal[s, 1])
        measurements[s] = m
        lateral[s] = decide(m, strong, clear, flags[s], kinds[s], signed[s], probes[s])
    del raw
    state = apply_crossings(lateral, fixed, secondary, origin, normal, measurements[:, 0])
    competing = np.full(n, -1, np.int32)
    band_width = np.full(n, np.nan, np.float32)
    lines = np.flatnonzero(~probes & ~fixed & (kinds == LINE) & np.isin(state, [MATCH, OFFSET, SUSPECT]))
    for ids, pid_other, width in competing_bands(w, src, paths, lines, origin, normal, measurements):
        competing[ids], band_width[ids], state[ids] = pid_other, width, CONFLICT
    # For a sharp contour, lack of evidence at the UV itself is distinct from
    # knowing which of several other edges is the correct one.
    counts = np.bincount(state[actual], minlength=len(STATES))
    save_arrays(dest/"scores.npz", pts=pts, row=row, frame=frame, path=pid, origin=origin, secondary=secondary,
                near=near, fixed=fixed, flags=flags, family=kinds, signed=signed, lateral=lateral,
                state=state, competing=competing, band_width=band_width, measurements=measurements,
                columns=COLUMNS, families=FAMILIES, states=STATES)
    save_json(dest/"scores.json", dict(key=key, sha256=digest(dest/"scores.npz"),
              rows=len(actual), counts=dict(zip(STATES, counts.tolist()))))
    return counts.tolist()
