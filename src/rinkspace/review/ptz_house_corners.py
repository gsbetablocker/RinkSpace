"""Raw broadcast measurements of a transverse stripe and its two longitudinal boundaries."""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import av
import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_depth as depth
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from ..session import ptz_house_fit as house, ptz_house_local as local, ptz_resection as resection
from ..storage import AssetStore


def decode(source, pts, tb, duration):
    """Seek to integers only. Never infer the broadcast clock from a programme frame index."""
    with av.open(str(source)) as cap:
        st = cap.streams.video[0]
        st.thread_count = 3
        require([st.time_base.numerator, st.time_base.denominator] == tb and st.duration == duration
                and (st.width, st.height) == (1920, 1080), "broadcast clock or pixel grid changed")
        cap.seek(int(pts[0]), stream=st)
        raw = []
        for fr in cap.decode(st):
            if fr.pts < pts[len(raw)]:
                continue
            require(fr.pts == pts[len(raw)] and fr.format.name in ("yuv420p", "yuvj420p"), "missing native Y")
            raw.append(np.frombuffer(fr.planes[0], np.uint8).reshape(-1, fr.planes[0].line_size)[:1080, :1920].copy())
            if len(raw) == len(pts):
                break
        require(len(raw) == len(pts), "short broadcast")
        return raw


def panels(g, names):
    """Use the outside contour of the shield and rectangular print, plus the outer ink rings."""
    rows = []
    for i, name in enumerate(names):
        # Uniformly sample a support path, preserving its declared orientation.
        s = np.linspace(.035, .965, 48) if i < 4 else (np.arange(80)+.5)/80.
        x, t = g.at(name, s)
        rows.append(np.c_[x, t, np.full(len(x), i)])
    return np.vstack(rows)


def profile(image, xy, n, offsets):
    uv = xy[:, None, :]+n[:, None, :]*offsets[None, :, None]
    return cv2.remap(image, uv.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def follow(images, anchor, row):
    """Local similarity from the wall band. This only seeds resection, never supplies ice observations."""
    transforms = np.tile(np.eye(3), (len(images), 1, 1))
    for step in (1, -1):
        for j in range(anchor+step, len(images) if step == 1 else -1, step):
            im = images[j-step]
            mid = int((transforms[j-step] @ [960, row, 1])[1])
            mask = np.zeros_like(im)
            mask[max(0, mid-170):mid+135] = 255
            points = cv2.goodFeaturesToTrack(im, 560, .004, 7, mask=mask)
            require(points is not None and len(points) > 24, "wall tracking unsupported")
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(im, images[j], points, None, winSize=(31, 31), maxLevel=4)
            a, b = points[ok[:, 0] > 0], nxt[ok[:, 0] > 0]
            mat, select = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3., maxIters=2000)
            require(mat is not None and select.sum() >= 18 and .82 < mat[0, 0] < 1.2, "lost wall")
            transforms[j] = np.vstack([mat, [0., 0., 1.]]) @ transforms[j-step]
    return transforms


def project(g, rig, states, xyz):
    count = len(states)
    q = resection.instant(g.core, rig, states, np.repeat(np.arange(count), len(xyz)), np.tile(xyz, (count, 1)))
    return q["uv"].reshape(count, len(xyz), 2)


def initialise(g, rig, seed, xyz, transforms):
    q = np.tile(seed, (len(transforms), 1))
    p = project(g, rig, q[:1], xyz)[0]
    require(np.isfinite(p).all(), "bad wall seed")
    uv = np.einsum("nij,sj->nsi", transforms[:, :2], np.c_[p, np.ones(len(p))])
    for _ in range(5):
        u = project(g, rig, q, xyz)
        J = np.stack([(project(g, rig, q+x, xyz)-u)*1.e6 for x in np.eye(3)*1.e-6], -1)
        h = np.einsum("nsij,nsik->njk", J, J)
        b = np.einsum("nsij,nsi->nj", J, uv-u)
        q += np.linalg.solve(h, b[..., None])[..., 0]
    return q


def print_rows(g, c, ref, images, radius, blur):
    """Read directed print boundaries and ink ridges with independent shoulders."""
    idx = np.repeat(np.arange(len(images)), len(ref))
    xyz, tangent, family = np.split(np.tile(ref, (len(images), 1)), [3, 6], axis=1)
    q = c.project(g.core, idx, xyz, jac=True)
    xy = q["uv"]
    n = depth.anchors.normalize(np.einsum("nij,nj->ni", q["jacobian_xyz"], tangent))
    pad = radius+9
    good = (q["status"] == 0) & (xy > pad).all(1) & (xy < [1919-pad, 1079-pad]).all(1)
    ii = np.flatnonzero(good)
    frame, group = idx[ii], family[ii, 0].astype(int)
    n = n[ii]
    # Orient the normals out of the dark print for both vertex orders.
    n[group == 4] *= -1.
    d = np.arange(-pad, pad+1)
    raw = np.vstack([profile(im, xy[ii[frame == j]], n[frame == j], d)
                     for j, im in enumerate(images) if (frame == j).any()])
    s = gaussian_filter1d(raw.astype(float), blur, axis=1)
    contrast = s[:, 12:-6]-s[:, 6:-12]
    grad = s[:, 10:-8]-s[:, 8:-10]
    score = .6*grad+.4*contrast
    rings = group >= 5
    score[rings] = (.5*(s[:, 5:-13]+s[:, 13:-5])-s[:, 9:-9])[rings]
    peak = depth.peak(score)
    j, k = np.arange(len(ii)), peak.round().astype(int)
    quality = score[j, k]
    dist = peak-radius
    keep = (quality > np.where(rings, 3., 8.)) & (abs(dist) < radius-.4)
    return (frame[keep], group[keep], xyz[ii[keep]], n[keep], xy[ii[keep]],
            dist[keep], quality[keep])


def wall_fit(g, rig, states, pts, tb, ref, images):
    schedule = [(23, 2.7, 9.), (17, 2., 6.), (12, 1.4, 4.), (10, 1., 2.5),
                                (8, .95, 2.), (8, .95, 1.8), (8, .95, 1.8)]
    for step_id, (radius, blur, sigma) in enumerate(schedule):
        c = resection.spline(pts, tb, rig, states)
        j, h, xyz, n, xy, delta, qual = print_rows(g, c, ref, images, radius, blur)
        J = np.stack([np.sum((replace(c, ctrl=c.ctrl+step).project(g.core, j, xyz)["uv"]-xy)*n, axis=1)
                      * 1.e7 for step in np.eye(3)*1.e-7], axis=1)/[10000., 10000., 1000.]
        weight = np.minimum(qual/20., 1.)/(1.+(delta/sigma)**2)
        H, b = resection.blocks(len(states), j, J[:, None, :], delta[:, None], weight)
        move = np.linalg.solve(H+np.eye(3)*.1, b[..., None])[..., 0]
        if step_id+1 < len(schedule):
            states = states+move/[10000., 10000., 1000.]
    return c, (j, h, xyz, n, xy, delta, qual)


def lattice(g, ids, scale):
    """Construct strips separated from other crossings in rink space."""
    ends = g.exact(g.keys[ids[4]], np.array([0., 1.]))
    blocks = {}
    for i, code in enumerate((8, 9)):
        key = g.keys[ids[code]]
        x0, x1 = g.exact(key, np.array([0., 1.]))
        s = (ends[i, 0]-x0[0])/(x1[0]-x0[0])
        require(np.linalg.norm(x0+s*(x1-x0)-ends[i])*scale < .001, "open corner")
        for tag, low, high in (("back", -3.95, -1.15), ("front", 1.15, 5.85)):
            station = s+np.linspace(low, high, 81)/((x1[0]-x0[0])*scale)
            blocks[f"edge{2*i}_{tag}"] = (code, station)
    for i in range(2):
        blocks[f"bar{i*2}"] = (4, np.linspace(.075, .395, 51)+i*.53)
    blocks["B1"] = (16, np.linspace(.02, .98, 481))
    xyz, t, pieces = [], [], {}
    start = 0
    for tag, (code, s) in blocks.items():
        x, direction = g.at(g.keys[ids[code]], s)
        xyz.append(x)
        t.append(direction)
        pieces[tag] = slice(start, start+len(s))
        start += len(s)
    return np.vstack(xyz), np.vstack(t), pieces, ends


def centre(p, spans, radius, blur):
    """Profile consensus. Each candidate uses the same raw support, with no attraction to zero."""
    smooth = gaussian_filter1d(p.astype(float), blur, axis=1)
    mid = smooth.shape[1]//2
    grid = mid+np.arange(-radius, radius+1)
    rows = []
    for span in spans:
        left, right = (smooth[:, grid+sign*span]-smooth[:, grid] for sign in (-1, 1))
        drop = .5*(left+right)
        score = np.median(drop, axis=0)
        peak = depth.peak(score[None])[0]
        i = round(peak)
        rows.append([peak-radius, score[i], np.median(np.minimum(left[:, i], right[:, i]))])
    x, contrast, floor = np.asarray(rows).T
    return np.median(x), np.ptp(x), min(contrast), min(floor)


def stripe(image, xy, normal, boxes, tag):
    """Near boundary runs across the rows of the sensor. Scan in x to avoid cutting a transverse mark."""
    across = tag.startswith("edge2")
    axis = 0 if across else 1
    if across:
        spans, radius, blur = (28, 36, 44), 28, 4.
    elif tag.startswith("edge"):
        spans, radius, blur = (10, 14, 18), 13, 1.6
    elif tag.startswith("B1"):
        spans, radius, blur = (12, 16, 21), 16, 1.6
    else:
        spans, radius, blur = (8, 10, 13), 15, 1.2
    pad = radius+max(spans)+3
    ext = np.array([2., 2.])
    ext[axis] += pad
    ok = ((xy > ext).all(1) & (xy < [1919., 1079.]-ext).all(1)
          & ~depth.edges.footprint(xy, ext, boxes) & (abs(normal[:, axis]) > (.28 if across else .72)))
    idx = np.flatnonzero(ok)
    info = dict(n=0, span=0., accepted=0)
    if len(idx) < 8:
        return info
    n = np.zeros_like(xy[idx])
    n[:, axis] = 1.
    p = profile(image, xy[idx], n, np.arange(-pad, pad+1))
    # Reject skater edges and board/desk crossings even outside the mask.
    keep = (p.min(1) >= 95) & (np.ptp(p, axis=1) <= (60 if tag.startswith("B1") else 42))
    idx, p = idx[keep], p[keep]
    if len(idx) < 8:
        return info
    _, ii = np.unique(np.rint(xy[idx, 1-axis]), return_index=True)
    idx, p = idx[ii], p[ii]
    length = np.ptp(xy[idx, 1-axis])
    info.update(n=len(idx), span=length)
    if len(idx) < 8 or length < (13 if across else 33):
        return info
    shift, spread, dip, floor = centre(p, spans, radius, blur)
    accepted = (abs(shift) < radius-1 and spread <= (6. if across else 2.)
                and dip >= (2.5 if across else 1.8) and floor >= (1.25 if across else .9))
    ref = np.median(xy[idx], axis=0)
    nx, ny = np.median(normal[idx], axis=0)
    info.update(shift=shift, spread=spread, contrast=dip, floor=floor, x=ref[0], y=ref[1],
                nx=nx, ny=ny, vertical=shift*(nx/ny if across else 1.), accepted=int(accepted))
    return info


def measures(g, c, j, image, boxes, grid, rings, scale):
    xyz, t, parts, ends = grid
    p = c.project(g.core, np.full(len(xyz), j), xyz, jac=True)
    xy = p["uv"]
    xy[p["status"] != 0] = np.nan
    n = depth.anchors.normalize(np.einsum("nij,nj->ni", p["jacobian_xyz"], t))
    n *= np.sign(n[:, 1:])
    rows = {tag:stripe(image, xy[sl], n[sl], boxes, tag) for tag, sl in parts.items()}
    sl = parts["B1"]
    references = {}
    for k, (low, high) in enumerate(((40., 890.), (1030., 1880.))):
        select = (xy[sl, 0] >= low) & (xy[sl, 0] <= high)
        rows["B1_"+str(k)] = stripe(image, xy[sl][select], n[sl][select], boxes, "B1")
    for k in range(8):
        select = (xy[sl, 0] >= 240*k) & (xy[sl, 0] < 240*(k+1))
        b = stripe(image, xy[sl][select], n[sl][select], boxes, "B1")
        if b["accepted"]:
            references["B"+str(k)] = [b["x"], b["y"], b["vertical"]]
    for tag, key in zip(("F1", "F2"), rings):
        rows[tag] = arc_pair(g, c, j, key, image, boxes, references, tag)
    for tag in ("bar0", "bar2"):
        r = rows[tag]
        if not r["accepted"]:
            continue
        u = xy[parts[tag]]
        i = np.nanargmin(abs(u[:, 0]-r["x"]))+parts[tag].start
        # Signed vertical displacement per cm along the rink and per mm in height.
        kx, _, kz = n[i] @ p["jacobian_xyz"][i]/n[i, 1]/scale
        r.update(kx=kx*.01, kz=kz*.001,
                 station=(xyz[i, 1]-ends[0, 1])/(ends[1, 1]-ends[0, 1]))
    return rows, references


def paired_path(g, c, j, pid, step=10.):
    # Only interpolate between projected points on one monotone branch.
    s = np.arange(1025)/1024.
    xyz = g.exact(g.keys[pid], s)
    q = c.project(g.core, np.full(len(s), j), xyz)
    if q["status"].any():
        return None
    p = q["uv"][:-1]
    left, right = np.argmin(p[:, 0]), np.argmax(p[:, 0])
    if left == right:
        return None
    x = np.arange(max(12., p[left, 0]+12.), min(p[right, 0]-12., 1906.), step)
    if len(x) < 5:
        return None
    y = depth.edges.intersections(p, x)[:, :, 0]
    return np.c_[x, y.T] if np.isfinite(y).all() else None

def arc_pair(g, c, j, pid, image, boxes, references, tag):
    """Use both outside gradients in a column. The mean displacement cancels symmetric band thickness."""
    info = dict(n=0, accepted=0)
    p = paired_path(g, c, j, pid)
    if p is None:
        return info
    x, y0, y1 = p.T
    half = (y1-y0)*.5
    xy = np.c_[x, (y0+y1)*.5]
    keep = ((half > 8.) & (y0 > 17.) & (y1 < 1062.) &
            ~depth.edges.footprint(xy, np.c_[np.full(len(p), 5.), half+16.], boxes))
    if keep.sum() < 6:
        return info
    xy = xy[keep]
    x, y0, y1 = p[keep].T
    raw = []
    for y, sign in ((y0, -1), (y1, 1)):
        u = np.c_[x, y]
        a = profile(image, u, np.tile([0., 1.], (len(u), 1)), np.arange(-15, 16))
        grad = sign*np.gradient(gaussian_filter1d(a.astype(float), 1.3, axis=1), axis=1)
        s = depth.peak(grad[:, 5:26])
        ii = (np.arange(len(u)), s.round().astype(int)+5)
        raw.append(np.c_[s-10, grad[ii], a.min(axis=1), np.ptp(a, axis=1)])
    top, bottom = raw
    valid = np.ones(len(x), bool)
    for side in raw:
        valid &= (abs(side[:, 0]) < 9.) & (side[:, 1] >= .9) & (side[:, 2] > 95) & (side[:, 3] <= 68)
    mid = .5*(bottom[:, 0]+top[:, 0])
    width = bottom[:, 0]-top[:, 0]
    valid &= abs(width) < 9.
    if not valid.any():
        return info
    d = np.median(mid[valid])
    good = valid & (abs(mid-d) < 2.5)
    span = np.ptp(x[good]) if good.any() else 0.
    info.update(n=int(good.sum()), span=span, accepted=int(good.sum() >= 6 and span >= 50.
                and good.sum() >= .4*len(x)), available=len(x))
    if good.any():
        xx, yy = np.median(xy[good], axis=0)
        info.update(x=xx, y=yy, top=np.median(top[good, 0]), bottom=np.median(bottom[good, 0]),
                    vertical=np.median(mid[good]), spread=np.median(abs(mid[good]-d)))
    if info["accepted"]:
        for k, idx in enumerate(np.array_split(np.flatnonzero(good), min(6, good.sum()//5))):
            if len(idx) >= 5 and np.ptp(x[idx]) >= 35.:
                references[tag+"_"+str(k)] = [np.median(x[idx]), np.median(xy[idx, 1]), np.median(mid[idx])]
    return info


def field_test(row, bar):
    # Allow a separate slope across the image at the two reference depths.
    tags = ("F1", "F2", "B1_0", "B1_1")
    if not all(k in row and int(row[k]["accepted"]) for k in tags+(bar,)):
        return {}

    def evidence(k):
        return np.array([float(row[k][s]) for s in ("x", "y", "vertical")])
    x, y, z = evidence(bar)
    refs = np.stack([evidence(k) for k in tags]).reshape(2, 2, 3)
    span = refs[:, 1, 0]-refs[:, 0, 0]
    if min(span) < 250.:
        return {}
    u = (x-refs[:, 0, 0])/span
    if min(u) < -.25 or max(u) > 1.25:
        return {}
    y0, y1 = refs[:, 0, 1]+u*(refs[:, 1, 1]-refs[:, 0, 1])
    if not (min(y0, y1)+12. < y < max(y0, y1)-12.):
        return {}
    t = (y-y0)/(y1-y0)
    weight = np.outer([1.-t, t], [1., 1.])*np.stack([1.-u, u], axis=1)
    ref = np.sum(weight*refs[:, :, 2])
    return dict(observed=z, predicted=ref, relative=z-ref, fraction=t, left=u[0], right=u[1],
                near_slope=refs[1, 1, 2]-refs[1, 0, 2], far_slope=refs[0, 1, 2]-refs[0, 0, 2],
                inside=int(u.min() >= 0. and u.max() <= 1.))


def interpolate(refs, x):
    """Bracket the query at one depth, with no horizontal extrapolation."""
    if len(refs) < 2:
        return
    p = np.array(sorted(refs, key=lambda v: v[0]))
    if x < p[0, 0] or x > p[-1, 0]:
        return
    j = np.clip(np.searchsorted(p[:, 0], x), 1, len(p)-1)
    a, b = p[j-1], p[j]
    if b[0]-a[0] < 1.:
        return
    alpha = (x-a[0])/(b[0]-a[0])
    y, z = a[1:]*(1.-alpha)+b[1:]*alpha
    return y, z, b[0]-a[0]


def local_test(row, bar, refs):
    if not row[bar]["accepted"]:
        return {}
    x, y, observed = (row[bar][k] for k in ("x", "y", "vertical"))
    a, b = [interpolate([v for k, v in refs.items() if k.startswith(tag)], x) for tag in ("F", "B")]
    if a is None or b is None or not min(a[0], b[0])+12. < y < max(a[0], b[0])-12.:
        return {}
    t = (y-a[0])/(b[0]-a[0])
    correction = (1.-t)*a[1]+t*b[1]
    return dict(fraction=t, distant=a[1], near=b[1], distant_span=a[2], near_span=b[2],
                predicted=correction, observed=observed, relative=observed-correction,
                f2=int(bool(row["F2"]["accepted"])), both=int(row["F2"]["accepted"] and row["F1"]["accepted"]))


def intersection(g, c, j, grid, row, boxes, i):
    """Intersect two *measured* supports. The intersection itself remains inferred."""
    ends = grid[3]
    codes = (f"bar{2*i}", f"edge{2*i}_back", f"edge{2*i}_front")
    point = c.project(g.core, np.array([j]), ends[i:i+1])
    u = point["uv"][0]
    result = dict(accepted=0)
    if point["status"][0] or not ((u > 36.).all() and (u < [1883., 1043.]).all()):
        return result
    result.update(x=u[0], y=u[1])
    if depth.edges.footprint(u[None], np.array([36., 36.]), boxes)[0]:
        return result
    if not all(row[k]["accepted"] for k in codes):
        return result
    bar, back, front = (row[k] for k in codes)

    def line(r):
        return -r["nx"]/r["ny"]

    # Interpolate the longitudinal displacement, requiring the two samples to bracket this end.
    a, b = (np.array([r["x"], r["y"]])-u for r in (back, front))
    if a@b >= 0:
        return result
    t = np.linalg.norm(a)/(np.linalg.norm(a)+np.linalg.norm(b))
    slope = (1.-t)*line(back)+t*line(front)
    long_y = (1.-t)*back["vertical"]+t*front["vertical"]
    gap = abs(back["vertical"]-front["vertical"])
    result.update(difference=gap, along=long_y)
    if gap > 3. or abs(slope-line(bar)) < .12:
        return result
    dx = (bar["vertical"]-long_y)/(slope-line(bar))
    dy = bar["vertical"]+line(bar)*dx
    result.update(dx=dx, dy=dy, accepted=int(abs(dx) < 36. and abs(dy) < 36.))
    return result


def layout(g, spec, settings, scale):
    ids = depth.paths(g, spec)
    labels = {v["label"]: i for i, v in enumerate(g.paths.values())}
    return lattice(g, ids, scale), [labels[k] for k in settings["outer"]], scale


def assess(g, c, j, image, boxes, layout_data, info, lists):
    evidence, controls, frames = lists
    meta = dict(info, frame=int(j), pts=int(c.pts[j]))
    if boxes is None:
        frames.append(dict(meta, masked=1))
        return
    raw, refs = measures(g, c, j, image, boxes, *layout_data)
    controls.extend(dict(meta, ref=k, x=u, y=v, vertical=d) for k, (u, v, d) in refs.items())
    count = 0
    for i in range(2):
        bar = "bar"+str(2*i)
        raw[bar].update({"plane_"+k: v for k, v in field_test(raw, bar).items()})
        local_row = local_test(raw, bar, refs)
        raw[bar].update(local_row)
        count += int(bool(local_row))
        raw["corner"+str(2*i)] = intersection(g, c, j, layout_data[0], raw, boxes, i)
    evidence.extend(dict(meta, tag=k, **u) for k, u in raw.items())
    tally = {k: value["accepted"] for k, value in raw.items()}
    frames.append(dict(meta, masked=0, **tally, local_parts=count,
                       paired=tally["corner0"]*tally["corner2"]*tally["B1"]))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def registered(v, pts, spec, settings):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    idx = np.flatnonzero(np.isin(c.pts, pts))
    require(np.array_equal(np.sort(pts), c.pts[idx]), "unmatched source PTS")
    grid = layout(g, spec, settings, v.w["metres"])
    info = dict(source="programme", name=v.name, programme=v.pg, mount=v.mount,
                tb="/".join(map(str, v.w["tb"])), supported=1)
    lists = ([], [], [])
    for j, im, boxes in local.native(v, c, idx):
        assess(g, c, j, im, boxes, grid, info, lists)
    require([r["frame"] for r in lists[2]] == idx.tolist(), "missing registered frame")
    return lists


def unused(window, settings, excluded):
    pts = np.arange(window["first"], window["last"]+1, settings["step"], dtype=np.int64)
    require(len(pts) > 2 and pts[-1] == window["last"] and window["anchor"] in pts
            and pts[0] % settings["step"] == 0 and 0 <= pts[0] and pts[-1] < settings["duration"]
            and all(pts[-1] < lo or pts[0] >= hi for lo, hi in excluded), "overlapping or invalid broadcast PTS")
    return pts


def broadcast(source, views, settings, spec, window, pts, out):
    tag = window["mount"]
    witness = settings["mounts"][tag]
    require(all(views[k].mount == tag for k in witness), "different reference camera")
    ref = views[witness[0]]
    rig, g = ref.camera().rig, field(ref.w)
    g.core.motion_projection_threads = 1
    grid = layout(g, spec, settings, ref.w["metres"])
    im = decode(source, pts, settings["tb"], settings["duration"])
    marks = panels(g, settings["print_paths"])
    seed = np.array(window["seed"])
    anchor = np.flatnonzero(pts == window["anchor"])[0]
    xyz = marks[::10, :3]
    mid = project(g, rig, seed[None], xyz)[0, :, 1].mean()
    transform = follow(im, anchor, mid)
    initial = initialise(g, rig, seed, xyz, transform)
    c, (idx, family, world, n, xy, distance, quality) = wall_fit(g, rig, initial, pts, settings["tb"], marks, im)
    name = str(window["anchor"])
    house.save(out/(name+".npz"), **c.__dict__, frame=idx, family=family, world=world,
               normal=n, predicted=xy, distance=distance, quality=quality, transform=transform)
    lists = ([], [], [])
    for j, image in enumerate(im):
        sel = idx == j
        width = np.ptp(xy[sel, 0]) if sel.any() else 0.
        error = np.median(abs(distance[sel])) if sel.any() else np.inf
        supported = sel.sum() >= 120 and width >= 700. and error <= 2.
        info = dict(source="broadcast", name=name, programme="", mount=tag,
                    tb="/".join(map(str, settings["tb"])), supported=int(supported),
                    print_rows=sel.sum(), print_span=width, print_median=error)
        assess(g, c, j, image, window["exclude"]+settings["hud"], grid, info, lists)
    return lists


def ranges(root, names, settings):
    registry = read(root/"model_constraints"/"source_clock_registry.json")
    data = next(s for s in registry["sources"] if s["source_sha256"] == settings["sha256"])
    require(data["time_base"] == "/".join(map(str, settings["tb"])), "source time base mismatch")
    covered = data["exposure_proof"]["coverage"]
    excluded = []
    for name in sorted(names):
        job = read(root/"programmes"/name/"rebuild_scope.json")
        match = job.get("full_broadcast_correspondence")
        if match:
            excluded.append((match["first_full_pts"], match["last_full_pts"]+settings["step"]))
        else:
            excluded.append((covered["start_pts"], covered["end_pts_exclusive"]))
    return [list(item) for item in excluded]


def run(args):
    pool, ref = local.view_pool(args)
    root = args.spec.resolve().parent
    views = {v.name: v for v in pool}
    config = root/"ptz_ice_corners.json"
    settings = read(config)
    specfile = root/"ptz_ice_depth.json"
    spec = read(specfile)
    require(settings["schema"] == "rinkspace.ptz-ice-corners/1" and len(settings["outer"]) == 2
            and len(settings["print_paths"]) == 7, "invalid corner specification")
    base = ref/"opening_joint"/"separation"
    parent = base/"depth"
    previous = read(parent/"summary.json")
    require(previous["inputs"]["spec"] == digest(specfile) and previous["shots"] == len(views)
            and previous["inputs"]["code"] == digest(Path(depth.__file__))
            and previous["inputs"]["experiment"] == digest(ref/"inputs.json")
            and all(digest(parent/k) == val for k, val in previous["hashes"].items()), "depth comparison changed")
    media = (AssetStore(Path.cwd()).data/"events"/root.name/"media"/"originals").resolve()
    source = (media/settings["source"]).resolve()
    require(source.parent == media and digest(source) == settings["sha256"], "wrong native broadcast")
    out = (base/"corners"/"result").resolve()
    require(out.parent.parent == base and out.name == "result" and out.parent.name == "corners", "bad output")
    out.mkdir(parents=True, exist_ok=True)
    excluded = ranges(root, {v.pg for v in pool}, settings)
    key = dict(code=digest(Path(__file__)), config=digest(config), depth=digest(parent/"summary.json"),
               excluded=list(excluded), projection=digest(Path(resection.__file__)))
    receipt = out/"observations.json"
    if receipt.exists():
        meta = read(receipt)
        require(meta["key"] == key and all(digest(out/k) == val for k, val in meta["hashes"].items()),
                "corner inputs or evidence changed")
    else:
        selected = {}
        for r in read_rows(parent/"optics.csv"):
            selected.setdefault(r["name"], []).append(int(r["pts"]))
        require({views[k].pg for k in selected} == {v.pg for v in pool}, "incomplete programme coverage")
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(args.workers) as executor:
            data = list(executor.map(lambda k: registered(views[k], selected[k], spec, settings), selected))
        print("programme frames", sum(len(a[2]) for a in data), flush=True)
        files = []
        for window in settings["windows"]:
            pts = unused(window, settings, excluded)
            excluded.append((int(pts[0]), int(pts[-1])+settings["step"]))
            data.append(broadcast(source, views, settings, spec, window, pts, out))
            print("broadcast anchor", window["anchor"], "native PTS", len(pts), flush=True)
            files.append(str(window["anchor"])+".npz")
        for i, file in enumerate(("readings.csv", "references.csv", "frames.csv")):
            csv_file(out/file, [r for a in data for r in a[i]])
            files.append(file)
        save_json(receipt, dict(key=key, hashes={k: digest(out/k) for k in files}))
    from ..session import ptz_corner_fit
    return ptz_corner_fit.run(pool, spec, settings, parent, out, args.workers)
