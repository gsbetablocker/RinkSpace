"""Read both ends and vertical chords of projected paint, blind to fitted offsets."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ptz_audit import save_json
from .ptz_comparison import replace_camera
from .ptz_geometry import field
from .ptz_ice_segments import intervals
from .ptz_inputs import checked, digest, frames, read, require
from .ptz_pixels import people
from .ptz_report import csv_file
from .ptz_ring_check import BAND_COLUMNS, BAND_REASONS, contour_signals
from .ptz_visual_check import house_policy, policy, runs


def sample(image, boxes, x, y):
    x, y = np.broadcast_arrays(x, y)
    live = (x >= 2) & (x < image.shape[1]-2) & (y >= 2) & (y < image.shape[0]-2)
    for a, b, c, d in boxes:
        live &= (x < a-2) | (x > c+2) | (y < b-2) | (y > d+2)
    z = cv2.remap(image, x.astype("f"), y.astype("f"), cv2.INTER_LINEAR).astype(float)
    return z, live & (z > 100) & (z < 244)


def robust_fit(A, z):
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(4):
        residual = abs(A @ coef-z)
        w = (1 / np.maximum(1., residual / max(1.e-6, 1.5*np.median(residual))))[:, None]
        coef = np.linalg.lstsq(A*w, z*w[:, 0], rcond=None)[0]
    return coef


def chords(image, boxes, projected, raw=None):
    """Find two opposite signed transitions per column with no horizontal end pixels.

    For an ellipse the midpoint of the two edges is affine and the squared
    half-height is quadratic in x. Fit these separately. The centre estimate
    uses neither the midline slope nor a horizontal radius constraint.
    """
    cx, cy, a, b, tilt = projected
    h = np.linspace(-.82, .82, 81)
    t = np.arange(-np.ceil(1.4*b)-6, np.ceil(1.4*b)+7)
    z, live = sample(image, boxes, cx+a*h[:, None], (cy+tilt*h)[:, None]+t)
    smooth = gaussian_filter1d(z, 1.35, axis=1)
    grad = np.gradient(smooth, axis=1)
    edges, ok = [], np.ones(len(h), bool)
    for side in (-1, 1):
        r = side*t-b*np.sqrt(1-h*h)[:, None]
        signal = np.where((abs(r) <= max(6., .26*b)) & (side*t > .32*b), side*grad, -np.inf)
        ids = signal.argmax(axis=1)
        j = np.arange(len(h))
        prev, top, post = [side*grad[j, ids+off] for off in (-1, 0, 1)]
        ok &= (top > .85) & (prev < top) & (post <= top)
        ok &= live[j[:, None], ids[:, None]+np.arange(-4, 5)].all(1)
        edge = t[ids]+.5*(post-prev)/np.maximum(2*top-prev-post, 1.e-8)
        edges.append(edge)
    u = h[ok]
    if raw is not None:
        raw["edges"] = np.stack([*edges, ok])
    result = dict(columns=len(u))
    if min((u < -.42).sum(), (u > .42).sum()) < 6 or (abs(u) < .32).sum() < 8:
        return result
    y, Y = (edge[ok] for edge in edges)
    H = .5*(Y-y)
    A = np.column_stack([np.ones(len(u)), u, u*u])
    mid = robust_fit(A[:, :2], (Y+y)/2)
    q = robust_fit(A, H*H)
    if q[2] >= 0:
        return result
    centre = -.5*q[1]/q[2]
    height = np.sqrt(max(0., q[0]-q[2]*centre**2))
    radius = height/np.sqrt(-q[2])
    error = abs(A[:, :2] @ mid-(Y+y)/2)+abs(np.sqrt(np.maximum(A @ q, 0))-H)
    result.update(chord_mad=float(np.median(error)), chord_dy=mid[0], chord_tilt=mid[1])
    if (np.median(error) <= 1.6 and np.percentile(error, 80) <= 3.
            and .73 <= radius <= 1.24 and .7*b <= height <= 1.26*b and abs(centre) <= .25):
        result.update(chord_dx=centre*a, chord_width=2*a*(radius-1), chord_height=2*(height-b))
    return result


def lateral(image, boxes, projected, mid, slope, raw=None):
    """Five independent transverse cuts, each with local dark and light plateaux.

    Interpolate 35, 50 and 65 percent crossings. A monotone edge must survive
    all three levels. Compare the two sides at matched heights so a narrower
    ring cannot masquerade as a shifted centre.
    """
    cx, cy, a, b, tilt = projected
    h = np.array([-.24, -.12, 0., .12, .24])
    side = np.repeat([-1., 1.], len(h))[:, None]
    offset = np.tile(h, 2)[:, None]
    R = np.sqrt(1-offset**2)
    g = np.linspace(-.265, .265, 161)
    u = side*(R+g)
    z, live = sample(image, boxes, cx+a*u, cy+mid+(tilt+slope)*u+offset*b)
    smooth = gaussian_filter1d(z, max(1.5, 1.6/(a*(g[1]-g[0]))), axis=1)
    dark, white = smooth[:, 1:24], smooth[:, -24:-1]
    low, high = np.median(dark, 1), np.median(white, 1)
    contrast = high-low
    valid = live.all(axis=1) & (contrast >= 6.) & (contrast < 55.)
    valid &= np.maximum(np.ptp(dark, 1), np.ptp(white, 1)) <= .34*contrast
    values = []
    for level in (.35, .5, .65):
        y = smooth-(low+level*contrast)[:, None]
        up = (y[:, :-1] <= 0) & (y[:, 1:] > 0)
        i = up.argmax(axis=1)
        j = np.arange(len(i))
        valid &= (up.sum(1) == 1) & (i >= 24) & (i < len(g)-25)
        t = g[i]-(g[1]-g[0])*y[j, i]/np.maximum(1.e-9, y[j, i+1]-y[j, i])
        values.append(t*a*side[:, 0])
    v = np.array(values).reshape(3, 2, -1)
    use = valid.reshape(2, -1)
    if raw is not None:
        raw["cuts"] = np.concatenate([np.where(use[None], v, np.nan),
                                      contrast.reshape(1, 2, -1)])
    both = use.all(0)
    out = dict(left_cuts=int(use[0].sum()), right_cuts=int(use[1].sum()), pairs=int(both.sum()))
    for i, name in enumerate(("left", "right")):
        if use[i].sum() >= 3:
            out[name+"_dx"] = np.median(v[1, i, use[i]])
    if both.sum() < 3 or not (both[:2].any() and both[3:].any()):
        return out
    ends = v[:, :, both]
    centres = ends.mean(1)
    widths = ends[1, 1]-ends[1, 0]
    scatter = np.ptp(centres[1])
    levels = np.ptp(np.median(centres, 1))
    out.update(cut_spread=scatter, level_spread=levels, width_spread=np.ptp(widths))
    if max(scatter, levels) <= 6. and np.ptp(widths) <= 12.:
        out.update(pair_dx=float(np.median(centres[1])), pair_width=float(np.median(widths)))
    return out


def reread(image, boxes, projected, raw=None):
    arc = chords(image, boxes, projected, raw)
    mid, tilt = (arc["chord_dy"], arc["chord_tilt"]) if "chord_dx" in arc else (0., 0.)
    return {**arc, **lateral(image, boxes, projected, mid, tilt, raw)}


def selected(w):
    """Verify the actual frozen inputs, including old runs from earlier solver revisions."""
    folder = w["out"] / "automatic"
    info = read(folder / "summary.json")
    config = policy(w)
    wanted = dict(source=w["source_sha256"], field=w["field"], step=w["step"], tb=w["tb"],
                  scope=w["scope_sha256"], config=w["config_sha256"], mask=digest(w["mask"]),
                  job=digest(w["job"]), identity=house_policy(w)[1], grazing=config)
    require(info["programme"] == w["scope"]["programme_id"] and info["held_out"] == 0
            and list(info["shots"]) == list(w["shots"])
            and all(info["binding"][k] == v for k, v in wanted.items()), "foreign audit inputs")
    export = checked(info["camera"])
    require(export == (w["out"] / "export/camera.npz").resolve(), "audit export")
    with np.load(export) as z:
        for k, item in info["shots"].items():
            root = folder/item["selected"]
            path, ledger = root/(k+".npz"), root/(k+".pixels.npz")
            sig = item["final"]
            require(item == read(folder/(k+".json")) and digest(path) == sig["camera"]
                    and digest(ledger) == sig["ledger"], "changed selection "+k)
            c = replace_camera(path)
            for key, src in (("pts", "pts"), ("rig", "rig"), ("controls", "ctrl"),
                             ("times", "time"), ("first", "first"), ("dt", "dt")):
                require(np.array_equal(z[k+"_"+key], getattr(c, src)), "export mismatch "+k)
            with np.load(ledger) as a:
                require(np.array_equal(a["pts"], c.pts) and np.array_equal(a["tb_clock"], w["tb"])
                        and np.all(np.diff(c.pts) == w["step"]) and list(a["band_columns"]) == list(BAND_COLUMNS)
                        and all(str(a[key+"_sha256"]) == value for key, value in
                                dict(camera=sig["camera"], mask=wanted["mask"], source=wanted["source"],
                                     field=wanted["field"], identity=wanted["identity"]).items()),
                        "foreign audit readings "+k)
                yield k, item["mount"], c, a["bands"], a["band_labels"], a["tip_pairs"]


def record_shot(w, f, k, mount, c, bands, labels, pairs, out):
    boxes, stamps = people(w, c.pts)
    require(np.array_equal(stamps, c.pts), "mask clock")
    cfg = policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    pose = c.pose(f.core, c.time)
    require(not pose["status"].any(), "invalid camera pose")
    signals = contour_signals(bands, labels, len(c.pts))
    hits = {(int(i), label) for label, dx in signals.items() for ids in runs(dx, 8., 3) for i in ids}
    old = {(int(r[0]), int(r[1])): r[2:] for r in pairs}
    by_frame = defaultdict(list)
    for j, row in enumerate(bands):
        by_frame[int(row[0])].append(j)
    ends = np.full((len(bands), 4, 2, 5), np.nan)
    edges = np.full((len(bands), 3, 81), np.nan)
    result = []
    for start, end in intervals(np.isin(np.arange(len(c.pts)), list(by_frame))):
        for h, planes, gate in frames(w, c.pts[start:end]):
            i = start+h
            if i not in by_frame:
                continue
            hide = list(hud)+boxes[i]+([gate["xy_bounds"]] if gate else [])
            for j in by_frame[i]:
                row = bands[j]
                pid, reason = row[1:3].astype(int)
                lab = str(labels[pid])
                require(lab == f.paths[f.keys[pid]]["label"], "ring identity")
                projected = row[7:12]
                x = dict(programme=w["scope"]["programme_id"], shot=k, mount=mount, material=lab,
                         pts=int(c.pts[i]), frame=i, path=pid, sample=j, fx=pose["fx"][i],
                         legacy=BAND_REASONS[reason], alarm=int((i, lab) in hits))
                if boxes[i] and np.isfinite(projected).all():
                    raw = {}
                    x.update(zip(("cx", "cy", "rx", "ry", "tilt"), projected))
                    x.update(reread(planes[0], hide, projected, raw))
                    ends[j], edges[j] = raw["cuts"], raw["edges"]
                else:
                    require(reason != 0, "unmasked contour expected")
                if not reason:
                    x.update(original_dx=row[12], original_dy=row[13], original_width=row[14],
                             original_height=row[15], blur=row[18])
                if (i, pid) in old:
                    left, right, l, r = old[i, pid]
                    x.update(tip_dx=.5*(left+right), tip_width=right-left, tip_chord=.5*(l+r))
                result.append(x)
    require(len(result) == len(bands), "incomplete audit")
    np.savez_compressed(out/(k+".npz"), frame_path=bands[:, :2].astype(int), pts=c.pts,
                        cuts=ends, edges=edges)
    return result


def scan(task):
    from ..session.ptz_reconstruct import prepare
    path, tag, name, dest = task
    cv2.setNumThreads(1)
    w = prepare(path, tag, name)
    f = field(w)
    f.core.motion_projection_threads = 1
    programme = w["scope"]["programme_id"]
    out = dest/programme
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for args in selected(w):
        rows.extend(record_shot(w, f, *args, out))
    csv_file(out/"readings.csv", rows)
    print(programme, len(rows), "attempts,", sum(x["alarm"] for x in rows), "alarms", flush=True)
    return dict(programme=programme, source=w["source_sha256"], field=w["field"], tb=w["tb"],
                step=w["step"], scope=w["scope_sha256"], attempts=len(rows),
                summary=digest(w["out"]/"automatic/summary.json"), readings=digest(out/"readings.csv"))


def audit_root(path, tag):
    from ..storage import AssetStore
    spec = read(path)
    batch = spec["schema"] == "rinkspace.ptz-batch/1"
    require(batch or spec["schema"] == "rinkspace.ptz-reconstruct/1", "unsupported ring inputs")
    event = path.parent if batch else path.parents[2]
    require(tag and Path(tag).name == tag and tag not in (".", ".."), "run name")
    suffix = tag if batch else path.parent.name+"_"+tag
    return (AssetStore(Path.cwd()).data/"events"/event.name/"qa"/"ring_audit"/suffix,
            list(spec["programmes"]) if batch else [None])


def run(args):
    path = args.job.resolve()
    require(not any((args.shot, args.mount, args.programme, args.from_navigation, args.use_registered,
                     args.marking_depth_mm, args.calibrate_head, args.source_ice)) and args.workers > 0,
            "audit takes a full frozen run")
    dest, names = audit_root(path, args.output)
    dest.mkdir(parents=True, exist_ok=True)
    require(not (dest/"inputs.json").exists(), "audit exists, use ring-report to repeat analysis")
    tasks = [(path, args.output, name, dest) for name in names]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        inputs = list(pool.map(scan, tasks))
    save_json(dest/"inputs.json", dict(job=digest(path), reader=digest(Path(__file__)), runs=inputs))
    print(dest, flush=True)
    return 0
