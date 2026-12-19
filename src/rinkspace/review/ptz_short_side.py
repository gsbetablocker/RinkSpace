"""Re-read a distant short board on the native image, before bundle and after replay.

The trim fraction and print identities belong to the venue. Keep raw source
profiles immutable. Candidate selection never receives a reprojection error.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from scipy.special import ndtr

from .ptz_geometry import field
from .ptz_inputs import digest, frames, read, require
from .ptz_observations import occluders
from .ptz_profiles import footprint
from .ptz_quality import BLUE
from .ptz_reconstruction import seed_camera
from ..session.ptz_experiment import save_arrays

TRIM_STATUS = ("accepted", "outside_far_view", "crop", "occluded", "profile", "window", "neighbours")
MARK_STATUS = ("accepted", "outside_far_view", "crop", "occluded", "template_or_peak", "weak",
               "rival", "contrast", "shifted_occlusion")


def policy(w, k):
    entry = w.get("short_side")
    return entry if entry and w["shots"][k]["mount"] in entry["mounts"] else None


def settings(w):
    path = w["job"].parent/"ptz_short_side.json"
    if not path.is_file():
        return None
    s = read(path)
    if s["field_sha256"] != w["field"]:
        return None
    require(s["schema"] == "rinkspace.ptz-short-side/1" and s["end_sign"] in (-1, 1)
            and 0 < s["trim_fraction"] < .2 and 0 < s["near_depth_m"] < s["min_depth_m"]
            and len(set(s["motifs"])) == len(s["motifs"]) >= 2 and s["alarm_px"] > 0
            and s["alarm_frames"] > 0, "invalid short board calibration")
    return dict(s, sha256=digest(path))


def trim_fit(y, chroma, width):
    """Locate the white return, then infer the narrow blue entrance.

    Slopes share a blurred two-edge shape, but have separate luma and
    chroma amplitudes. The coloured support must be *above* the white face.
    A bright clock or a background edge alone cannot establish the rail.
    """
    n, m = y.shape
    ix = np.arange(n)
    smooth = cv2.GaussianBlur(y, (5, 1), .85)
    grad = smooth[:, 4:]-smooth[:, :-4]
    peak = np.argmax(grad[:, 2:-2], axis=1)+2
    a, b, c = (grad[ix, peak+j] for j in (-1, 0, 1))
    white = peak+2+np.clip(.5*(c-a)/np.maximum(2*b-a-c, .01), -.5, .5)
    width = np.asarray(width)
    # Evaluate both shoulders on their own sampling grids. The thin blue
    # layer is often unresolved in 4:2:0, so only use its sign and shape.
    t = np.arange(m)[None, :]-white[:, None]
    band = t+width[:, None]
    sl = (band >= -5.) & (t <= 5.)
    yy = np.where(sl, y, 0.)
    cc = np.where(sl, chroma, 0.)
    best = np.full(n, np.inf)
    blur = np.zeros(n)
    valid = np.zeros(n, bool)
    for sigma in (.85, 1.45, 2.25, 3.25):
        # Fit the measured substrate and the local blue contrast separately.
        def design(scale):
            left, right = ndtr(band/scale), ndtr(t/scale)
            return np.stack((1-left, left-right, right), axis=2)*sl[:, :, None]

        def fit(mat, signal):
            tr = mat.transpose(0, 2, 1)
            v = np.linalg.solve(tr@mat+np.eye(3)*.001, tr@signal[:, :, None])
            e = (mat@v)[:, :, 0]-signal
            return v[:, :, 0], (e*e).sum(1)/sl.sum(1)

        lum, le = fit(design(sigma), yy)
        col, ce = fit(design(np.hypot(sigma, 1.4)), cc)
        score = le+3.*ce
        take = score < best
        best[take], blur[take] = score[take], sigma
        valid[take] = ((lum[:, 2] > 135) & (lum[:, 2]-lum[:, 1] > 28)
                       & (col[:, 1] > 5) & (col[:, 1]-col[:, 2] > 3)
                       & (col[:, 1]-col[:, 0] > 2) & (lum[:, 1] < lum[:, 0]+30))[take]
    good = valid & (b >= 25) & (best < 230.) & (white-width >= 5) & (white < m-6)
    return white-width-(m-1)/2, white-(m-1)/2, blur, best, good


def trim_samples(planes, xy, width):
    v = xy[:, None]+np.arange(-29, 30)[None, :, None]*[0., 1.]
    values = []
    for j, plane in enumerate(planes):
        grid = v[:, :, None]+[[-2., 0.], [0., 0.], [2., 0.]]
        if j:
            grid = (grid-.5)*.5
        patch = cv2.remap(plane, grid.reshape(len(xy), -1, 2).astype("f"), None, cv2.INTER_LINEAR)
        values.append(patch.reshape(len(xy), 59, 3).mean(2).astype("f"))
    return trim_fit(values[0], values[1]-values[2], width)


def coherent(x, v, good):
    """Adjacent stations must see the same edge. Allow a slope across the board."""
    sep = abs(x[:, None]-x[None, :])
    nearby = (sep > 5.) & (sep < 82.) & good[None, :]
    same = abs(v[:, None]-v[None, :]) < 1.9
    return good & ((nearby & same).sum(1) >= np.maximum(2, .5*nearby.sum(1)))


def trim_rows(w, k, f, c, s, data):
    """Select by physical side, not by screen half or player position."""
    active = np.flatnonzero(data["site_family"] == BLUE)
    if not len(active):
        return active, active, np.empty((0, 2)), np.empty(0)
    x = f.exact("board/continuous/top", data["site_station"][active])
    sites = active[np.isclose(s["end_sign"]*x[:, 0], f.board[0], rtol=0, atol=1.e-8)]
    idx = np.flatnonzero(np.isin(data["site"], sites))
    if not len(idx):
        return idx, idx, np.empty((0, 2)), np.empty(0)
    station = data["site_station"][data["site"][idx]]
    ii = data["frame"][idx]
    top, bottom = [c.project(f.core, ii, f.exact("board/continuous/"+name, station))
                   for name in ("top", "bottom")]
    height = bottom["uv"][:, 1]-top["uv"][:, 1]
    ok = (top["status"] == 0) & (bottom["status"] == 0) & (height > 20.)
    return idx[ok], ii[ok], top["uv"][ok], height[ok]


@lru_cache(maxsize=8)
def motif(f, label):
    """Use all closed strokes and holes. Tie the 2D translation to an actual
    contour station close to the template centre, never to an ellipse centre.
    """
    parts, anchors = [], []
    for pid, (key, p) in enumerate(f.paths.items()):
        if p["label"] != label or p["kind"] != 8:
            continue
        xy = np.asarray(p["vertices"])
        if len(xy) < 4 or np.linalg.norm(xy[0]-xy[-1]) > .00002:
            continue
        poly = cv2.approxPolyDP(xy.astype("f"), .00004, True)[:, 0]
        if len(poly) < 3:
            continue
        parts.append(poly)
        knots = np.asarray(p["knots"])
        for j in np.flatnonzero(np.diff(knots) > 1.e-8):
            anchors.append((pid, (knots[j]+knots[j+1])/2, *(xy[j]+xy[j+1])*.5))
    require(parts and anchors, "no closed print surface for "+label)
    uv = np.vstack(parts).astype(float)
    v = np.asarray(anchors)
    pid, station = v[np.linalg.norm(v[:, 2:]-uv.mean(0), axis=1).argmin(), :2]
    xyz = f.core.board_points(f.board, uv[:, 0], uv[:, 1])
    point = f.at(f.keys[int(pid)], np.array([station]))[0]
    return np.vstack((xyz, point)), np.cumsum(list(map(len, parts)))[:-1], int(pid), station


def locate(y, uv, split, hide, radius=26, *, light=False, crop_left=0., smear=1):
    """Match a print in raw luma. Clip connected contours only at a specified cut."""
    lo, hi = uv.min(0), uv.max(0)
    width = hi-lo
    if min(width) < 8. or width.prod() > 250000:
        return None
    left, top = np.floor(lo-4).astype(int)
    right, bottom = np.ceil(hi+5).astype(int)
    if crop_left:
        left = int(np.floor(lo[0]+width[0]*crop_left))
        if right-left < 45:
            return None
        lo = np.array([left, lo[1]])
        width = hi-lo
    pad = np.minimum(radius, [left, top, y.shape[1]-right, y.shape[0]-bottom])
    if pad.min() < 4 or footprint(((lo+hi)/2)[None], width/2+3, hide)[0]:
        return None
    a, b, r, d = pad
    mask = np.zeros(((bottom-top)*3, (right-left)*3), np.uint8)
    pts = np.rint((uv-[left, top])*3.+1.).astype(np.int32)
    cv2.fillPoly(mask, np.split(pts, split), 255)
    templ = cv2.resize(mask, (right-left, bottom-top), interpolation=cv2.INTER_AREA)
    templ = cv2.GaussianBlur(templ, (7, 7), 1.25)
    if smear > 1:
        templ = cv2.blur(templ, (smear, 1), borderType=cv2.BORDER_CONSTANT)
    if templ.std() < 12:
        return None
    src = y[top-b:bottom+d, left-a:right+r]
    score = cv2.matchTemplate(src, templ if light else 255-templ, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (i, j) = cv2.minMaxLoc(score)
    if min(i, j, score.shape[1]-i-1, score.shape[0]-j-1) < 1:
        return None

    def correction(low, high):
        return np.clip(.5*(high-low)/max(1.e-8, 2*peak-low-high), -.5, .5)

    du = i-a+correction(score[j, i-1], score[j, i+1])
    dv = j-b+correction(score[j-1, i], score[j+1, i])
    shoulder = max(6, smear//3)
    score[max(0, j-6):j+7, max(0, i-shoulder):i+shoulder+1] = -1.
    margin = peak-score.max()
    strength = src[j:j+len(templ), i:i+templ.shape[1]].std()
    clean = not footprint(((lo+hi)/2+[du, dv])[None], width/2+3, hide)[0]
    return du, dv, peak, margin, strength, clean and peak >= .54 and margin >= .09 and strength >= 8.


def scan(w, k, c, s):
    """Decode the shot once. Reapply the identical image tests at acceptance."""
    f, root = field(w), w["out"]
    with np.load(root/(k+"_source.npz")) as z:
        require(np.array_equal(z["clock"], c.pts) and str(z["source_sha256"]) == w["source_sha256"]
                and str(z["field_sha256"]) == w["field"] and str(z["mask_sha256"]) == digest(w["mask"])
                and str(z["seed_sha256"]) == digest(root/(k+"_seed.npz")), "short board inputs")
        rows, ii, xy, height = trim_rows(w, k, f, c, s, z)
        prior = z["flags"][rows]
    result = read_samples(w, c, s, ii, xy, height, prior)
    return dict(result, rows=rows, profiles_sha256=digest(root/(k+"_source.npz")))


def read_samples(w, c, s, ii, xy, height, prior, *, boxes=None):
    """Apply the source tests to a projected station schedule, also for registered views."""
    f = field(w)
    require(np.all(np.diff(ii) >= 0) and len(ii) == len(xy) == len(height) == len(prior),
            "invalid short-side station order")
    pose = c.pose(f.core, c.time)
    far = (f.board[0]-s["end_sign"]*pose["centre"][:, 0])*w["metres"] >= s["min_depth_m"]
    bounds = np.searchsorted(ii, np.arange(len(c.pts)+1))
    names = s["motifs"]
    templates = [motif(f, name) for name in names]
    reasons = np.ones(len(ii), np.uint8)
    mark_reasons = np.ones((len(c.pts), len(names)), np.uint8)
    bands = np.full((len(ii), 6), np.nan)
    bands[:, -1] = 0.
    marks = np.full((len(c.pts), len(names), 10), np.nan)
    marks[:, :, -1] = 0.
    if boxes is None:
        boxes, _ = occluders(w, c.pts)
    require(len(boxes) == len(c.pts), "short board masks")
    for i, planes, _ in frames(w, c.pts):
        if not far[i] or bounds[i] == bounds[i+1]:
            continue
        ids = np.arange(bounds[i], bounds[i+1])
        hide = w["hud"]+boxes[i]
        v = xy[ids]
        inside = ((v >= [6., 31.]) & (v < [1914., 1047.])).all(1) & (prior[ids] != 2)
        blocked = footprint(v+[0., 1.5], np.array([6., 31.5]), hide) | (prior[ids] == 1)
        reasons[ids] = np.where(inside, 3, 2)
        js = ids[inside & ~blocked]
        if len(js):
            scale = height[js]*s["trim_fraction"]
            dy, white, blur, score, valid = trim_samples(planes, xy[js], scale)
            # Test a shifted search window. Do not use proximity to the seed
            # to break ties between image candidates.
            alt = trim_samples(planes, xy[js]+[0., 3.], scale)
            stable = alt[-1] & (abs(dy-alt[0]-3.) < .65)
            keep = coherent(xy[js, 0], dy, valid & stable)
            bands[js] = np.c_[dy, white, blur, score, stable, keep]
            reasons[js] = np.select([~valid, ~stable, ~keep], [4, 5, 6], default=0)
        for j, (xyz, split, _, _) in enumerate(templates):
            mark_reasons[i, j] = 2
            p = c.project(f.core, np.full(len(xyz), i), xyz)
            if p["status"].any():
                continue
            uv = p["uv"][:-1]
            if uv.min() < 0 or (uv.max(0) > [1919, 1079]).any():
                continue
            marks[i, j, :4] = [*p["uv"][-1], *np.ptp(uv, axis=0)]
            if footprint(((uv.max(0)+uv.min(0))/2)[None], np.ptp(uv, axis=0)/2+3, hide)[0]:
                mark_reasons[i, j] = 3
                continue
            result = locate(planes[0], uv, split, hide)
            mark_reasons[i, j] = 4
            if result is not None:
                marks[i, j, 4:] = result
                _, _, peak, margin, strength, passed = result
                mark_reasons[i, j] = (0 if passed else 5 if peak < .54 else 6 if margin < .09
                                      else 7 if strength < 8. else 8)
    return dict(pts=c.pts, frame=ii, xy=xy, height=height, prior=prior, trim=bands,
                trim_status=reasons, trim_status_names=np.asarray(TRIM_STATUS), mark_status=mark_reasons,
                mark_status_names=np.asarray(MARK_STATUS),
                marks=marks, labels=np.asarray(names), anchor_path=np.array([p[2] for p in templates]),
                anchor_station=np.array([p[3] for p in templates]), policy_sha256=s["sha256"],
                source_sha256=w["source_sha256"])


def capture(w, k):
    s = policy(w, k)
    if not s:
        return
    cv2.setNumThreads(1)
    result = scan(w, k, seed_camera(w, k), s)
    save_arrays(w["out"]/(k+"_side.npz"), **result)
    print(k, "short side, verified trim / motifs", int(result["trim"][:, -1].sum()),
          int(result["marks"][:, :, -1].sum()), flush=True)


def evidence(w, k, c):
    s = policy(w, k)
    if not s:
        return None
    with np.load(w["out"]/(k+"_side.npz")) as z:
        require(str(z["profiles_sha256"]) == digest(w["out"]/(k+"_source.npz"))
                and str(z["source_sha256"]) == w["source_sha256"]
                and str(z["policy_sha256"]) == s["sha256"]
                and np.array_equal(z["pts"], c.pts), k+" stale short-side evidence")
        return {key:z[key] for key in z.files}


def check_binding(w, k, a):
    s = policy(w, k)
    if not s and "side_sha256" not in a:
        return
    path = w["out"]/(k+"_side.npz")
    require(s and "side_sha256" in a and "trim_inferred" in a and str(a["side_sha256"]) == digest(path),
            k+" rebuild short-side packet")
    with np.load(path) as z:
        require(str(z["policy_sha256"]) == s["sha256"], k+" changed short-side settings")


def trim_selection(z, s):
    # Wider than two independent colour samples plus edge shoulders:
    # leave the resolved, directly measured blue entry intact.
    narrow = z["height"]*s["trim_fraction"] < 6.5
    tested = z["trim_status"] != 1
    return narrow & tested, narrow & tested & (z["trim_status"] == 0)


def anchors(z):
    # Use one translation per installation, only for small, complete motifs.
    # The source coordinate refers to a fixed station on a real print path.
    marks = z["marks"]
    use = (marks[:, :, -1] > 0) & (marks[:, :, 3] <= 82.)
    i, j = np.nonzero(use)
    loc = marks[i, j]
    return i, z["anchor_path"][j], z["anchor_station"][j], loc[:, :2]+loc[:, 4:6], j


def depth_bins(w, f, c, frame, path, station):
    """Distance to observed material in scene units, also for oblique views."""
    xyz = np.empty((len(frame), 3))
    order = np.argsort(path)
    for ix in np.split(order, np.flatnonzero(np.diff(path[order]))+1):
        if len(ix):
            xyz[ix] = f.at(f.keys[path[ix[0]]], station[ix])[0]
    pose = c.pose(f.core, c.time)
    dist = np.linalg.norm(xyz-pose["centre"][frame], axis=1)*w["metres"]
    s = w["short_side"]
    return np.searchsorted([s["near_depth_m"], s["min_depth_m"]], dist).astype(np.int8)


def rail_support(w, k, c):
    z = evidence(w, k, c)
    if z is None:
        return None
    guard = np.full(len(c.pts), 10.)
    selected = z["trim"][:, -1] > 0
    for i in np.unique(z["frame"][selected]):
        ids = (z["frame"] == i) & selected
        if ids.sum() >= 5:
            margin = z["height"][ids]*w["short_side"]["trim_fraction"]+1.5*z["trim"][ids, 2]
            guard[i] = np.clip(np.median(margin), 4., 10.)
    return dict(seed=c, guard=guard,
                by_label={name:z["marks"][:, j] for j, name in enumerate(z["labels"])})


def spread_mass(value, layer, frame, group_id, area, uv, normal, motif):
    """Reallocate within-layer mass; never multiply density by the number of bins."""
    cell = (area.astype(int)*2+(uv[:, 0] >= 960.))*2+(abs(normal[:, 1]) >= .707)
    key = (frame*3+layer).astype(np.int64)
    codes = key*12+cell
    # A motif shares its information ceiling with any matching stroke normals.
    value[motif] = 10.
    related = np.bincount(group_id, motif.astype(float))[group_id] > 0
    value[related & ~motif] *= .25
    limit = np.where(layer == 2, 20., 12.)
    value *= np.minimum(1., limit/np.maximum(np.bincount(group_id, value)[group_id], 1.))
    mass = np.bincount(codes, value)[codes]
    # Temper the contribution of densely repeated normals. Preserve the
    # within-layer budget and prevent a lone observation gaining huge weight.
    adj = value/np.maximum(mass, 1.)**.45
    ratio = np.bincount(key, value)/np.maximum(np.bincount(key, adj), 1.e-9)
    adjusted = np.minimum(value*2., adj*ratio[key])
    return np.where(motif, value, .35*value+.65*adjusted)


def range_weights(weight, frame, zone, family, fixed):
    """Give shared calibration leverage to views that resolve distinct depths.

    Apply after the per-exposure caps. Repeated strokes alone cannot increase
    the exposure multiplier. The bottom contact provides a second, near edge
    only where distant installations also have identifiable translations.
    """
    mass = weight**2
    near = np.bincount(frame, (zone == 0)*mass)
    far = np.bincount(frame, (zone == 2)*mass)
    marks = np.bincount(frame, (family == 5) & fixed)
    support = np.minimum(marks/2., 1.)
    view = 1.+2.*support*np.minimum(near/10., 1.)*np.minimum(far/10., 1.)
    contact = (family == 4) & (zone == 0)
    dual = np.minimum(np.bincount(frame, mass*contact)/4., 1.)*support
    return weight*np.sqrt(view[frame]*(1.+2.*contact*dual[frame]))


def frame_signals(z, i, s):
    """Signed raw-minus-projection differences. Never interpolate missing logos."""
    marks = z["marks"][i]
    live = marks[:, -1] == 1
    row = z["frame"] == i
    idx = np.flatnonzero(row & (z["trim"][:, -1] > 0))
    values = z["trim"][idx, 0]
    pos = z["xy"][idx, 0]
    top = float(np.median(values)) if len(idx) >= 5 else None
    slope = None
    if len(idx) >= 12 and np.ptp(pos) >= 230.:
        lo, hi = np.percentile(pos, [100/3, 200/3])
        slope = float(np.median(values[pos >= hi])-np.median(values[pos <= lo]))
    du, dv = marks[live, 4:6].T
    gap = None
    left = right = None
    local = {}
    for label, mark in zip(s["motifs"], marks):
        nearby = abs(pos-mark[0]) < 90.
        local[label+"_relative_dy"] = (float(mark[5]-np.median(values[nearby]))
                                       if mark[-1] == 1 and nearby.sum() >= 4 else None)
    relative = None
    if len(dv) >= 2:
        order = np.argsort(marks[live, 0])
        gap = float(dv[order[-1]]-dv[order[0]])
        left, right = (s["motifs"][j] for j in np.flatnonzero(live)[order[[0, -1]]])
        ldy, rdy = local[left+"_relative_dy"], local[right+"_relative_dy"]
        if ldy is not None and rdy is not None:
            relative = rdy-ldy
    count = int(row.sum())
    return dict(stations=count, top_n=len(idx), top_dy=top, top_slope=slope,
                board_height=float(np.median(z["height"][row])) if count else None,
                motif_n=len(dv), motif_dx=float(np.median(du)) if len(dv) >= 2 else None,
                motif_dy=float(np.median(dv)) if len(dv) >= 2 else None, motif_slope=gap,
                left_motif=left, right_motif=right, relative_slope=relative, **local,
                worst_dy=float(max(dv, key=abs)) if len(dv) else None,
                insufficient=int(count >= 10 and (len(dv) < 2 or top is None)))


def runs(rows, s):
    """One series per material and direction. Never span a missing value or a cut."""
    records = []
    if not rows:
        return records
    cuts = np.array([a["shot"] != b["shot"] for a, b in zip(rows, rows[1:])], dtype=bool)
    identity = np.array([any(a.get(key) != b.get(key) for key in ("left_motif", "right_motif"))
                         for a, b in zip(rows, rows[1:])], dtype=bool)
    keys = ("top_dy", "top_slope", "resolved_top_dy", "motif_dx", "motif_dy", "motif_slope", "relative_slope",
            "near_ice_dy", "side_dy", "motion_px", "insufficient")
    for key in (*keys, *(label+suffix for label in s["motifs"] for suffix in ("_dx", "_dy"))):
        data = np.array([r.get(key) for r in rows], dtype=float)
        threshold = 0. if key == "insufficient" else s["alarm_px"]
        sign = np.where(np.isfinite(data) & (abs(data) > threshold), np.sign(data), 0)
        boundary = cuts | (np.diff(sign) != 0)
        if key in ("motif_slope", "relative_slope"):
            boundary |= identity
        for group in np.split(np.arange(len(data)), np.flatnonzero(boundary)+1):
            if len(group) < s["alarm_frames"] or not sign[group[0]]:
                continue
            peak = group[np.argmax(abs(data[group]))]
            records.append(dict(shot=rows[group[0]]["shot"], signal=key, first_pts=rows[group[0]]["pts"],
                                last_pts=rows[group[-1]]["pts"], count=len(group), peak_pts=rows[peak]["pts"],
                                median=float(np.median(data[group])), worst=float(data[peak])))
    return records


def validate(w, k, c, a, current, motion):
    """Re-render the templates at the solved camera and search the film again."""
    s = policy(w, k)
    require(s and str(a["side_sha256"]) == digest(w["out"]/(k+"_side.npz")), k+" stale side scan")
    evidence(w, k, c)
    z = scan(w, k, c, s)
    rows = []
    # Preserve the directly observed, resolved entrance as a separate check
    # on the width-based estimate. Never backdate a conversion into a pixel.
    wide = z["height"]*s["trim_fraction"] >= 6.5
    resolved = np.isin(a["profile_index"], z["rows"][wide])
    if "trim_inferred" in a:
        resolved &= ~a["trim_inferred"]
    order = np.argsort(a["frame"])
    bounds = np.searchsorted(a["frame"][order], np.arange(len(c.pts)+1))
    for i, pts in enumerate(c.pts):
        record = dict(shot=k, pts=int(pts), **frame_signals(z, i, s))
        for label, v, code in zip(s["motifs"], z["marks"][i], z["mark_status"][i]):
            record[label+"_status"] = MARK_STATUS[code]
            record[label+"_ncc"] = float(v[6]) if np.isfinite(v[6]) else None
            record[label+"_margin"] = float(v[7]) if np.isfinite(v[7]) else None
            for name, shift in zip(("_dx", "_dy"), v[4:6]):
                record[label+name] = float(shift) if v[-1] == 1 else None
        ids = order[bounds[i]:bounds[i+1]]
        entry = current["duv"][ids[resolved[ids]], 1]
        record["resolved_top_n"] = len(entry)
        record["resolved_top_dy"] = float(np.median(entry)) if len(entry) >= 5 else None
        fam, depth = a["family"][ids], a["depth_bin"][ids]
        horizontal = abs(a["normal"][ids, 0]) > abs(a["normal"][ids, 1])
        for zone, distance in enumerate(("near", "middle", "far")):
            sel = depth == zone
            mass = a["weight"][ids]**2*sel
            record[distance+"_n"] = int(sel.sum())
            record[distance+"_weight"] = float(mass.sum())
            record[distance+"_left_weight"] = float(mass[a["uv"][ids, 0] < 960.].sum())
            record[distance+"_x_weight"] = float(mass[horizontal & ~a["fixed"][ids]].sum())
            record[distance+"_xy_weight"] = float(mass[a["fixed"][ids]].sum())
        ice = np.isin(fam, [0, 1, 2, 6])
        for key, take in (("near_ice", ice & (depth == 0)), ("far_ice", ice & (depth == 2)),
                          ("side", (fam == 4) & (depth == 0))):
            keep = ids[take]
            record[key+"_n"] = len(keep)
            record[key+"_weight"] = float(np.sum(a["weight"][keep]**2))
            record[key+"_p95"] = float(np.percentile(abs(current["err"][keep]), 95)) if len(keep) else None
            v = keep[abs(a["normal"][keep, 1]) > .7]
            record[key+"_dy"] = float(np.median(current["duv"][v, 1])) if len(v) >= 3 else None
        record["motion_px"] = float(motion[i]) if i < len(motion) and np.isfinite(motion[i]) else None
        rows.append(record)
    return rows, runs(rows, s)


def save_review(w, k, c, a, current, motion, solution):
    from .ptz_audit import save_json
    rows, alarms = validate(w, k, c, a, current, motion)
    save_json(w["out"]/"review"/(k+"_side.json"),
              dict(camera_sha256=digest(solution), side_sha256=str(a["side_sha256"]),
                   policy_sha256=w["short_side"]["sha256"], frames=rows, alarms=alarms))
    print(k, "short-side replay", len(rows), "sustained signals", len(alarms), flush=True)


def summarize(w, result):
    from .ptz_replay import record
    from .ptz_report import csv_file
    dest = w["out"]/"review"
    rows, alerts = [], []
    for k, info in result["lineage"].items():
        if "side" not in info["files"]:
            continue
        entry = dest/(k+"_side.json")
        z = read(entry)
        require(z["camera_sha256"] == result["shots"][k]["camera_sha256"] and
                z["policy_sha256"] == w["short_side"]["sha256"] and
                z["side_sha256"] == info["files"]["side"], "stale short-side validation")
        shot = w["shots"][k]
        require(np.array_equal([v["pts"] for v in z["frames"]], shot["pts"][shot["live"]]),
                "incomplete short-side validation")
        rows.extend(z["frames"])
        alerts.extend(z["alarms"])
        result["evidence"][entry.name] = record(entry)
    if not rows:
        return
    csv_file(dest/"short_side.csv", rows)
    csv_file(dest/"short_side_alerts.csv", alerts,
             fields=["shot", "signal", "first_pts", "last_pts", "count", "peak_pts", "median", "worst"])
    for fn in ("short_side.csv", "short_side_alerts.csv"):
        result["evidence"][fn] = record(dest/fn)
    result["short_side"] = dict(policy=w["short_side"], frames=len(rows), alerts=len(alerts),
                                insufficient=sum(r["insufficient"] for r in rows),
                                comparable=sum(r["motif_n"] >= 2 for r in rows))
