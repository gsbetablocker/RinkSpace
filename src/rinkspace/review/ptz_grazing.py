"""Independent luma measurements at grazing incidence, in native pixel coordinates."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import ptz_circle_views as cv, ptz_line_audit as la, ptz_line_native as nt
from .ptz_audit import save_json
from .ptz_inputs import digest, frames, read, require
from .ptz_pixels import people
from .ptz_replay import arrays
from ..session.ptz_experiment import save_arrays

X = np.arange(30, 1920, 60)
STRIP = 15
STRIP_X = X[:, None, None] + np.array([-16, 0, 16])[None, :, None] + np.arange(-7, 8)


def strip_sums(luma):
    return luma[:, STRIP_X].sum(axis=3, dtype=np.uint16).transpose(1, 2, 0)


def capture(w, c, path):
    """Integrate disjoint strips without rescaling, RGB conversion or y padding."""
    boxes, mask = people(w, c.pts)
    require(np.array_equal(c.pts, mask), "missing native occlusion mask")
    raw = np.empty((len(c.pts), len(X), 3, 1080), np.uint16)
    for j, planes, _ in frames(w, c.pts):
        raw[j] = strip_sums(planes[0])
    path.parent.mkdir(exist_ok=True, parents=True)
    save_arrays(
        path,
        raw=raw,
        x=X,
        pts=c.pts,
        tb=w["tb"],
        source=w["source_sha256"],
        boxes=np.asarray([b for bb in boxes for b in bb]).reshape(-1, 4),
        offsets=np.r_[0, np.cumsum(list(map(len, boxes)))],
        mask=digest(Path(w["mask"])),
    )
    return digest(path)


def collect(ctx, job, out, cfg, workers, *, folder=None):
    root = out / "grazing" / "strips" if folder is None else folder
    root.mkdir(exist_ok=True, parents=True)
    masks = read(out / "occlusion" / "files.json")
    book = root / "files.json"
    saved = read(book) if book.exists() else {}
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in cv.items(ctx, job):
            pg, k, m, _, _, _, c, _ = item
            if m not in cfg["mounts"]:
                continue
            w = nt.work_for(item, out, masks)
            name = pg + "/" + k + ".npz"
            path = root / name
            if name in saved:
                require(saved[name] == digest(path), "changed grazing profiles")
                with np.load(path) as z:
                    require(
                        np.array_equal(z["pts"], c.pts)
                        and np.array_equal(z["x"], X)
                        and str(z["source"]) == w["source_sha256"]
                        and str(z["mask"]) == digest(Path(w["mask"]))
                        and np.array_equal(z["tb"], w["tb"]),
                        "changed source data",
                    )
            else:
                pending[name] = pool.submit(capture, w, c, path)
        for name, future in pending.items():
            saved[name] = future.result()
            save_json(book, saved)
            print("luma", name, flush=True)
    return saved


def at_x(f, c, key, frame, x, station, iterations=3):
    """Intersect the full rolling projection with each measured x, retaining the branch."""
    s = station.copy()
    ring = f.paths[key]["kind"] == 1
    ok = np.ones(len(s), bool)
    for j in range(iterations):
        if ring:
            s %= 1.0
        xyz, tangent = f.at(key, np.clip(s, 0, 1))
        p = c.project(f.core, frame, xyz, jac=True)
        t = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
        valid = (p["status"] == 0) & (abs(t[:, 0]) > 1.0) & np.isfinite(p["uv"]).all(1)
        dx = p["uv"][:, 0] - x
        ok &= valid
        if j + 1 < iterations:
            s -= np.where(ok, dx / np.where(ok, t[:, 0], 1.0), 0.0)
    ok &= (s >= 0) & (s <= 1) & (abs(dx) < 0.03)
    slope = t[:, 1] / np.where(ok, t[:, 0], 1.0)
    return s, p["uv"][:, 1], slope, ok


def addresses(f, c, key, minimum, *, max_slope=0.13, max_span=140.0):
    """Use three stations to form a pinhole seed. Refine against the native camera."""
    pose = c.pose(f.core, c.time)
    frame = np.flatnonzero((pose["fx"] >= minimum) & (pose["status"] == 0))
    if not len(frame):
        return
    rot = pose["rotation"][frame]
    axes = (
        rot[:, 0, None, :]
        - (X[None, :, None] - pose["cx"][frame, None, None]) / pose["fx"][frame, None, None] * rot[:, 2, None, :]
    )
    ring = f.paths[key]["kind"] == 1
    pos = f.at(key, np.array([0.0, 0.25, 0.5]) if ring else np.array([0.0, 1.0]))[0]
    if ring:
        centre = (pos[0] + pos[2]) / 2
        u, v = pos[:2] - centre
        a, b = axes @ u, axes @ v
        length = np.hypot(a, b)
        ratio = np.sum(axes * (pose["centre"][frame, None, :] - centre), axis=-1) / np.maximum(length, 1.0e-10)
        i, k = np.nonzero(abs(ratio) < 0.88)
        theta = np.arctan2(b[i, k], a[i, k])
        delta = np.arccos(ratio[i, k])
        s = np.column_stack((theta - delta, theta + delta)).ravel() / (2 * np.pi) % 1.0
        i, k = np.repeat(i, 2), np.repeat(k, 2)
    else:
        d = axes @ (pos[1] - pos[0])
        ratio = np.sum(axes * (pose["centre"][frame, None, :] - pos[0]), axis=-1) / np.where(
            abs(d) > 1.0e-6, d, np.nan
        )
        i, k = np.nonzero((ratio >= 0) & (ratio <= 1))
        s = ratio[i, k]
    if not len(i):
        return
    j = frame[i]
    ray = f.at(key, s)[0] - pose["centre"][j]
    z = np.sum(ray * rot[i, 2], axis=1)
    y = pose["cy"][j] + pose["fy"][j] * np.sum(ray * rot[i, 1], axis=1) / np.maximum(0.001, z)
    take = (z > 0.07) & (y > 190) & (y < 1140)
    if ring:
        take = np.repeat(take.reshape(-1, 2).all(1), 2)
    if not take.any():
        return
    j, k, s = j[take], k[take], s[take]
    s, y, slope, ok = at_x(f, c, key, j, X[k], s)
    ok &= (abs(slope) < max_slope) & (y >= 230) & (y < 1080)
    if ring:
        order = np.arange(len(y)).reshape(-1, 2)
        order[y[::2] > y[1::2]] = order[y[::2] > y[1::2], ::-1]
        lo, hi = order.T
        span = y[hi] - y[lo]
        keep = ok[lo] & ok[hi] & (span > 21.0) & (span < max_span)
        lo, hi = lo[keep], hi[keep]
    else:
        lo = hi = np.flatnonzero(ok)
    if len(lo):
        return dict(
            frame=j[lo],
            col=k[lo],
            station=np.c_[s[lo], s[hi]],
            y=np.c_[y[lo], y[hi]],
            slope=np.c_[slope[lo], slope[hi]],
        )


def wide_band(raw, rows, cols, y, slope, *, detrend=False):
    """Read both half-height crossings after aligning three independent luma strips.

    Resolve the nearest dark basin with a bright shoulder on each side. Require
    repeatable centres and widths even when foreshortening changes across x.
    Never mirror a shoulder over the image boundary.
    """
    n = len(rows)
    v = np.arange(-38, 39)
    pos = y[:, :1] + slope[:, :1] * [-16, 0, 16]
    t = pos[:, :, None] + v
    ix = np.floor(t).astype(int)
    grid = np.clip(ix, 0, raw.shape[-1] - 2)
    at = (rows[:, None, None], cols[:, None, None], np.arange(3)[None, :, None])
    mix = t - ix
    strip = (raw[at + (grid,)] * (1 - mix) + raw[at + (grid + 1,)] * mix) / STRIP
    a = ndimage.gaussian_filter1d(strip, 1.45, axis=-1)
    left = np.median(a[:, :, :9], axis=-1)
    right = np.median(a[:, :, -9:], axis=-1)
    if detrend:
        # Estimate only the background gradient, on the two outer shoulders.
        trend = (right - left) / float(v[-5] - v[4])
        a = a - trend[:, :, None] * v
        left, right = left - trend * v[4], right - trend * v[-5]
    floor = np.minimum(left, right)
    index = np.argmin(a[:, :, 19:-19], axis=-1) + 19
    u = np.arange(n)[:, None], np.arange(3)[None, :]
    peak = a[u + (index,)]
    depth = floor - peak
    half = (floor + peak) * 0.5
    high = a > half[:, :, None]
    j = np.arange(len(v))
    l = np.maximum(0, np.where(high & (j < index[:, :, None]), j, -1).max(2))
    r = np.minimum(len(v) - 1, np.where(high & (j > index[:, :, None]), j, len(v)).min(2))

    def crossing(k, direction):
        outer = a[u + (k,)]
        diff = outer - a[u + (k + direction,)]
        return v[k] + direction * np.clip((outer - half) / np.maximum(diff, 1.0e-6), 0, 1)

    offsets = np.stack((crossing(l, 1), crossing(r, -1)), axis=2)
    span = offsets[:, :, 1] - offsets[:, :, 0]
    good = (
        (t[:, :, 0] >= 0)
        & (t[:, :, -1] <= raw.shape[-1] - 1)
        & (l >= 5)
        & (r < len(v) - 5)
        & (peak > 92)
        & (depth > 3.0)
        & (abs(left - right) < np.maximum(5, depth * 0.8))
        & (span > 4.0)
        & (span < 32.0)
        & (abs(offsets.mean(2)) < 18.0)
    )
    mid = np.median(offsets, axis=1)
    agree = good & (np.max(abs(offsets - mid[:, None]), axis=2) < 2.5)
    count = agree.sum(1)
    obs = y + np.where(agree[:, :, None], offsets, 0.0).sum(1) / np.maximum(count[:, None], 1)
    return dict(
        edges=obs,
        count=count,
        contrast=depth,
        crossings=offsets,
        flags=np.where(count >= 2, 0, 1).astype(np.uint8),
    )


def edges(raw, rows, cols, y, slope, ring, limit=24):
    """A dark band needs both flanks. A house needs both exterior boundaries.

    Move the sampled window inwards at the image margin, but never synthesize a
    shoulder by clamping or reflecting the data. Rank candidates by contrast, not
    distance to the predicted row. All three strips vote in native coordinates.
    """
    n = len(rows)
    width = limit + 16
    origin = np.clip(np.rint(y).astype(int), width, 1079 - width)
    u = origin[:, :, None] + np.arange(-width, width + 1)
    profiles = raw[
        rows[:, None, None, None], cols[:, None, None, None], np.arange(3)[None, None, :, None], u[:, :, None, :]
    ]
    a = np.concatenate((profiles, profiles.mean(axis=2, keepdims=True, dtype=np.float32)), axis=2) / STRIP
    a = ndimage.gaussian_filter1d(a, 1.45, axis=-1)
    g = np.gradient(a, axis=-1)
    # Geometric orientation is known. The sign of the error is not.
    index = np.arange(n)[:, None, None]
    centre = np.rint(y).astype(int) - origin + width
    changes = np.arange(-limit, limit + 1)[None, :, None]
    if ring:
        l = centre[:, 0, None, None] + changes
        r = centre[:, 1, None, None] + changes + np.arange(-5, 6, 2)
    else:
        l = centre[:, 0, None, None] + changes - np.arange(2, 10)
        r = centre[:, 1, None, None] + changes + np.arange(2, 10)
    a0 = -g[index, 0, 3, l.clip(0, 2 * width)]
    a1 = g[index, 1, 3, r.clip(0, 2 * width)]
    good = (l >= 5) & (r <= 2 * width - 5) & (l <= 2 * width - 5) & (r >= 5)
    score = np.where(good, np.minimum(a0, a1) + 0.18 * (a0 + a1), -np.inf)
    pick = score.reshape(n, -1).argmax(1)
    ix = np.arange(n)
    b, d = np.unravel_index(pick, score.shape[1:])
    loc = np.c_[np.broadcast_to(l, score.shape)[ix, b, d], r[ix, b, d]]
    h = g * np.array([-1.0, 1.0])[None, :, None, None]
    ii = ix[:, None, None]
    jj = np.arange(2)[None, :, None]
    kk = np.arange(4)[None, None, :]
    offsets = np.rint(slope[:, :, None] * [-16.0, 0.0, 16.0, 0.0]).astype(int)
    pos = loc[:, :, None] + offsets
    window = (pos[:, :, :, None] + np.arange(-3, 4)).clip(1, 2 * width - 1)
    v = h[ii[:, :, :, None], jj[:, :, :, None], kk[:, :, :, None], window]
    peak = (pos + v.argmax(-1) - 3).clip(1, 2 * width - 1)
    left, mid, right = [h[ii, jj, kk, peak + j] for j in (-1, 0, 1)]
    dy = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1.0e-6)
    obs = peak + np.clip(dy, -0.5, 0.5) + origin[:, :, None] - width
    both = (peak >= 5) & (peak <= 2 * width - 5) & (mid > 0.205)
    continuous = abs(obs[:, :, :3] - slope[:, :, None] * [-16.0, 0.0, 16.0] - obs[:, :, 3:]) < 2.75
    count = (both[:, :, :3] & continuous).sum(2)
    obs = obs[:, :, 3]
    depth = mid[:, :, 3]
    span = obs[:, 1] - obs[:, 0]
    flags = np.zeros(n, np.uint8)

    def reject(t, flag):
        flags[t & (flags == 0)] = flag

    reject(~both[:, :, 3].all(1) | (depth.min(1) < 0.265), 1)
    reject((count < 2).any(1), 2)
    if ring:
        reject(abs(span - (y[:, 1] - y[:, 0])) > np.maximum(4.0, (y[:, 1] - y[:, 0]) * 0.16), 3)
    else:
        reject((span < 3.3) | (span > 19.0), 3)
    reject((abs((obs - y).mean(1)) > limit - 0.5) | (obs[:, 0] < 5.0) | (obs[:, 1] > 1074.0), 4)
    # Keep shoulder contrast and all failed peaks in the ledger.
    side = np.array([-1, 1])
    p = peak[:, :, 3]
    low = a[ix[:, None], np.arange(2), 3, (p - 3 * side).clip(0, 2 * width)]
    high = a[ix[:, None], np.arange(2), 3, (p + 4 * side).clip(0, 2 * width)]
    contrast = high - low
    reject((contrast.min(1) < 1.25) | (low.min(1) < 92.0), 5)
    return dict(edges=obs, strength=depth, count=count, contrast=contrast, flags=flags)


def occluded(z, q, hud):
    j = q["frame"]
    x = X[q["col"]]
    lo = q["edges"][:, 0] - 6
    hi = q["edges"][:, 1] + 6
    begin = z["offsets"][j]
    count = z["offsets"][j + 1] - begin
    blocked = count == 0

    def intersects(x0, y0, x1, y1):
        return (x + 23 >= x0) & (x - 23 < x1) & (hi >= y0) & (lo < y1)

    for box in hud:
        blocked |= intersects(*box)
    for k in range(count.max(initial=0)):
        boxes = z["boxes"][np.minimum(begin + k, len(z["boxes"]) - 1)]
        blocked |= (count > k) & intersects(*boxes.T)
    return blocked


def consensus(q, ring, times):
    """Check coherence within the exposure, then require a distinct nearby exposure.

    Neither test fills gaps. Every survivor keeps its own two measured edges.
    """
    flags = q["flags"]
    ids = np.flatnonzero(flags == 0)
    if not len(ids):
        return
    frame = q["frame"][ids]
    offset = (q["edges"][ids] - q["y"][ids]).mean(1)
    col = q["col"][ids]
    n = 3 if ring else 4
    start = np.r_[0, np.flatnonzero(frame[1:] != frame[:-1]) + 1, len(frame)]
    centre = np.full(len(times), np.nan)
    for l, h in zip(start[:-1], start[1:]):
        d = offset[l:h]
        ok = abs(d[:, None] - d) < 3.8
        take = ok[np.argmax(ok.sum(1))]
        if take.sum() < n or np.ptp(col[l:h][take]) < n - 1:
            flags[ids[l:h]] = 7
            continue
        v = np.median(d[take])
        centre[frame[l]] = v
        flags[ids[l:h][abs(d - v) > 4.2]] = 8
    valid = np.zeros(len(times), bool)
    for k in (1, 2, 3):
        good = (abs(centre[k:] - centre[:-k]) < 4.5) & (times[k:] != times[:-k])
        valid[k:] |= good
        valid[:-k] |= good
    flags[(flags == 0) & ~valid[q["frame"]]] = 9


def measure(z, f, c, cfg):
    require(np.array_equal(c.pts, z["pts"]) and np.array_equal(X, z["x"]), "luma address mismatch")
    lookup = {v["label"]: k for k, v in f.paths.items()}
    labels = cfg["stripes"] + cfg["rings"]
    pieces = []
    for pid, label in enumerate(labels):
        key = lookup[label]
        ring = label in cfg["rings"]
        require(f.paths[key]["kind"] == int(ring) and f.paths[key]["layer"] == "ice", "invalid grazing path")
        q = addresses(f, c, key, cfg["min_focal"])
        if q is None:
            continue
        rows = q["frame"]
        cuts = []
        for start in range(0, len(rows), 2048):
            s = slice(start, start + 2048)
            cuts.append(edges(z["raw"], rows[s], q["col"][s], q["y"][s], q["slope"][s], ring))
        q.update({k: np.concatenate([r[k] for r in cuts]) for k in cuts[0]})
        q["pid"] = np.full(len(rows), pid, int)
        q["flags"][occluded(z, q, cfg["hud"])] = 6
        consensus(q, ring, c.time)
        pieces.append(q)
    result = dict(pts=c.pts, source=z["source"], tb=z["tb"], labels=labels, stripes=len(cfg["stripes"]))
    if pieces:
        result.update({k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]})
    else:
        result.update(flags=np.array([], np.uint8), frame=np.array([], int))
    return result


def measure_bands(raw, f, c, old, cfg):
    """Supplement missing columns without replacing the original accepted measurements."""
    require(
        np.array_equal(raw["pts"], c.pts)
        and np.array_equal(raw["x"], X)
        and np.array_equal(old["pts"], c.pts)
        and str(old["source"]) == str(raw["source"]),
        "stripe input mismatch",
    )
    names = {v["label"]: h for h, v in f.paths.items()}
    labels = cfg["profile"]["bands"]
    pieces = []
    for pid, label in enumerate(labels):
        key = names[label]
        require(f.paths[key]["kind"] == 0 and f.paths[key]["layer"] == "ice", "expected straight ice band")
        q = addresses(f, c, key, cfg["min_focal"], max_slope=0.225)
        if q is None:
            continue
        # The centre line may also be narrow. For already covered stripes
        # keep this second pass to strongly oblique views.
        known = np.flatnonzero(old["labels"] == label)
        mask = abs(q["slope"][:, 0]) > 0.095 if len(known) else np.ones(len(q["frame"]), bool)
        if not mask.any():
            continue
        q = {k: v[mask] for k, v in q.items()}
        rows = q["frame"]
        cuts = []
        for start in range(0, len(rows), 2048):
            s = slice(start, start + 2048)
            cuts.append(wide_band(raw["raw"], rows[s], q["col"][s], q["y"][s], q["slope"][s]))
        q.update({k: np.concatenate([r[k] for r in cuts]) for k in cuts[0]})
        q["pid"] = np.full(len(rows), pid, int)
        q["flags"][occluded(raw, q, cfg["hud"])] = 6
        consensus(q, False, c.time)
        if len(known) and len(old["flags"]):
            used = (old["flags"] == 0) & (old["pid"] == known[0])
            prior = old["frame"][used] * len(X) + old["col"][used]
            duplicate = np.isin(rows * len(X) + q["col"], prior)
            q["flags"][duplicate & (q["flags"] == 0)] = 10
        pieces.append(q)
    result = dict(pts=c.pts, source=raw["source"], tb=raw["tb"], labels=labels, stripes=len(labels))
    if pieces:
        result.update({k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]})
    else:
        result.update(flags=np.array([], np.uint8), frame=np.array([], int))
    return result


def trial_path(out, cfg):
    trial = (out / "trials" / cfg["trial"]).resolve()
    require(
        trial.parent == (out / "trials").resolve() and cfg["schema"] == "rinkspace.grazing/1",
        "invalid grazing trial",
    )
    return trial


def extract(ctx, job, out, cfg, workers):
    files = collect(ctx, job, out, cfg, workers)
    source = out / "grazing" / "strips"
    root = out / "grazing" / "measurements"
    root.mkdir(parents=True, exist_ok=True)
    pf = trial_path(out, cfg) / "diags" / "parameters"
    key = dict(
        config={k: cfg[k] for k in ("schema", "trial", "mounts", "stripes", "rings", "hud", "min_focal")},
        version=1,
        parameters=digest(pf / "cameras.json"),
        strips=digest(source / "files.json"),
    )
    if (root / "inputs.json").exists():
        require(read(root / "inputs.json") == key, "changed grazing inputs")
    else:
        save_json(root / "inputs.json", key)
    book = root / "files.json"
    result = read(book) if book.exists() else {}

    def process(name, w):
        cam, tb, scene = la.open_camera(pf, name, full_scene=True)
        f = la.candidate_field(w, scene)
        z = arrays(source / name)
        require(np.array_equal(tb, z["tb"]) and str(z["source"]) == w["source_sha256"], "grazing timing")
        a = measure(z, f, cam, cfg)
        target = root / name
        target.parent.mkdir(exist_ok=True)
        save_arrays(target, **a)
        return dict(sha=digest(target), attempts=len(a["frame"]), accepted=int(np.sum(a["flags"] == 0)))

    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pg, k, m, _, w, *_ in cv.items(ctx, job):
            if m not in cfg["mounts"]:
                continue
            name = pg + "/" + k + ".npz"
            require(name in files, "missing source profile")
            if name in result:
                require(result[name]["sha"] == digest(root / name), "changed measurements")
            else:
                pending[name] = pool.submit(process, name, w)
        for name, future in pending.items():
            result[name] = future.result()
            save_json(book, result)
    return result


def readings(q):
    """Expand accepted columns into point-to-curve factors. A stripe contributes one centre."""
    i = np.flatnonzero(q["flags"] == 0)
    if not len(i):
        return None
    ring = q["pid"][i] >= int(q["stripes"])
    ix = np.r_[i, i[ring]]
    side = np.r_[np.zeros(len(i), int), np.ones(ring.sum(), int)]
    line = q["pid"][ix] < int(q["stripes"])
    y = q["edges"][ix, side]
    y[line] = q["edges"][ix[line]].mean(1)
    branch = np.where(line, 0, side + 1)
    return dict(
        frame=q["frame"][ix],
        # Use the actual sampling column before duplicate and material tests.
        x=(q["x"] if "x" in q else X)[q["col"][ix]],
        y=y,
        branch=branch,
        pid=q["pid"][ix],
        station=q["station"][ix, side],
        index=ix,
    )


def replay(f, c, q, r, *, seed=None):
    """Exact vertical error at measured x. Positive means that the projection is high."""
    lookup = {v["label"]: k for k, v in f.paths.items()}
    e = np.full(len(r["frame"]), np.nan)
    station = e.copy()
    slope = e.copy()
    for pid in np.unique(r["pid"]):
        j = np.flatnonzero(r["pid"] == pid)
        key = lookup[q["labels"][pid]]
        s, y, d, ok = at_x(
            f, c, key, r["frame"][j], r["x"][j], (r["station"] if seed is None else seed)[j], iterations=5
        )
        station[j], slope[j] = s, d
        e[j[ok]] = (r["y"][j] - y)[ok]
    return e, station, slope


def grouped(frame, values, n, minimum=3):
    """Per-exposure signed medians, never treating a missing material as zero."""
    count = np.bincount(frame, minlength=n)
    result = la.grouped_percentile(frame, values, n, 0.5)
    result[count < minimum] = np.nan
    return count, result


def rail_errors(f, c, q, metres):
    from .ptz_rail_profiles import rail_projection

    return rail_projection(f, c, q["rail_frame"], q["rail_pid"], q["rail_station"], q["rail_uv"], 0.0, metres)[-1]


def relative(name, mount, q, labels, epochs):
    """Native-column ice minus rail errors. Keep the two rails and both arcs distinct."""
    pg, k = name[:-4].split("/")
    n = len(q["pts"])
    rows = []
    frame = q["frame"][int(q["raw"]) :]
    rails = {}
    for side, band in enumerate(("top", "bottom")):
        take = q["rail_side"] == side
        for tag, (ice, rail) in epochs.items():
            count, bias = grouped(q["rail_frame"][take], rail[take], n)
            rails[band + "_count"] = count
            rails[tag + "_" + band] = bias
    for pid, part in np.unique(np.c_[q["material"], q["branch"]], axis=0):
        s = (q["material"] == pid) & (q["branch"] == part)
        values = {}
        for tag, (ice, rail) in epochs.items():
            count, bias = grouped(frame[s], ice[s], n)
            values[tag + "_ice"] = bias
            for h in ("top", "bottom"):
                values[tag + "_rel_" + h] = bias - rails[tag + "_" + h]
        for i in np.flatnonzero(count):
            rows.append(
                dict(
                    programme=pg,
                    shot=k,
                    mount=mount,
                    pts=q["pts"][i],
                    tb_num=q["tb"][0],
                    tb_den=q["tb"][1],
                    frame=i,
                    label=labels[pid],
                    branch=("centre", "far", "near")[part],
                    columns=count[i],
                    **{k: v[i] for k, v in {**rails, **values}.items()},
                )
            )
    return rows


ALERT_FIELDS = (
    "model",
    "programme",
    "shot",
    "mount",
    "label",
    "branch",
    "first",
    "last",
    "tb_num",
    "tb_den",
    "exposures",
    "relative",
    "peak_pts",
    "maximum",
)


def alerts(rows, tag, threshold=4.0, minimum=5):
    """Flag runs on the blue rail. A gap, cut, sign reversal or missing rail ends a run."""
    # Different stripes may be interleaved in an exposure-major ledger.
    series = {}
    for row in rows:
        key = tuple(row[k] for k in ("programme", "shot", "mount", "label", "branch"))
        series.setdefault(key, []).append(row)

    out = []
    for (pg, k, m, label, branch), block in series.items():
        block.sort(key=lambda row: row["frame"])
        run = []
        for row in [*block, None]:
            value = row[tag + "_rel_top"] if row is not None else np.nan
            good = np.isfinite(value) and abs(value) >= threshold
            if run and (
                not good or row["frame"] != run[-1]["frame"] + 1 or value * run[-1][tag + "_rel_top"] <= 0
            ):
                if len(run) >= minimum:
                    d = np.array([a[tag + "_rel_top"] for a in run])
                    out.append(
                        dict(
                            model=tag,
                            programme=pg,
                            shot=k,
                            mount=m,
                            label=label,
                            branch=branch,
                            first=run[0]["pts"],
                            last=run[-1]["pts"],
                            tb_num=run[0]["tb_num"],
                            tb_den=run[0]["tb_den"],
                            exposures=len(run),
                            relative=np.median(d),
                            peak_pts=run[np.argmax(abs(d))]["pts"],
                            maximum=np.max(abs(d)),
                        )
                    )
                run = []
            if good:
                run.append(row)
    return out


def working_grids(job, review):
    from .ptz_inputs import checked

    results = {}
    for name in review.get("working", []):
        path = (Path(job).parent / name).resolve()
        require(path.is_relative_to(Path(job).parent.resolve()), "grid outside event")
        w = read(path)
        require(w["schema"] == "rinkspace.ptz-grid/1" and w["held_out"] == 0, "incomplete working grid")
        pg = w["programme_id"]
        require(pg not in results, "duplicate comparison grid")
        results[pg] = (w, arrays(checked(w["camera"])))
    return results


def working(item, grids):
    from .ptz_geometry import field
    from .ptz_inputs import Camera

    pg, k, m, primary, w, f, c, _ = item
    if pg not in grids:
        require(not primary, "provide the working camera for each input programme")
        return f, c
    ref, z = grids[pg]
    require(
        ref["source"]["sha256"] == w["source_sha256"]
        and ref["geometry_binding"] == w["geometry"]
        and np.array_equal(ref["native_time_base"], w["tb"]),
        "changed comparison source or geometry",
    )
    camera = Camera(
        *[z[k + "_" + h] for h in ("pts", "rig", "controls", "times")], float(z[k + "_first"]), float(z[k + "_dt"])
    )
    require(np.array_equal(c.pts, camera.pts), "different working clock")
    return field(w), camera


def comparisons(item, grids, out, cfg, dest, alternatives, reference=None):
    from ..session import ptz_grazing_fit as gf

    pg, k, m, primary, w, _, _, _ = item
    name = pg + "/" + k + ".npz"
    if m not in cfg["mounts"]:
        return [], []
    folder = out / "grazing"
    obs = arrays(folder / "measurements" / name)
    r = readings(obs)
    if r is None:
        return [], []
    q = arrays(folder / "response" / name)
    z = arrays(dest / "replay" / name)
    f, c = working(item, grids)
    a, _, _ = replay(f, c, obs, r)
    require(np.isfinite(a).all(), "missing working branch")
    epochs = dict(
        working=(a, rail_errors(f, c, q, w["metres"])),
        parent=(q["err"][int(q["raw"]) :], z["rail0"]),
        candidate=(z["ice"], z["rail"]),
    )
    if reference:
        before = arrays(reference / "replay" / name)
        require(
            np.array_equal(before["pts"], c.pts) and np.array_equal(before["rail0"], z["rail0"]),
            "unpaired previous solution",
        )
        epochs["reference"] = (before["ice"], before["rail"])
    parent, tb, sc = la.open_camera(trial_path(out, cfg) / "diags" / "parameters", name, full_scene=True)
    field = la.candidate_field(w, sc)
    for tag, models in alternatives.items():
        cam, scene = gf.apply(parent, sc, models[name], cfg["fit"]["seconds"], cfg["grid"], cfg.get("profile"))
        g = gf.install(field, scene)
        y = replay(g, cam, obs, r)[0]
        require(np.isfinite(y).all(), "missing comparison address")
        epochs[tag] = y, rail_errors(g, cam, q, w["metres"])
    rows = relative(name, m, q, obs["labels"], epochs)
    scores = []
    for model, (errors, _) in epochs.items():
        scores.append(
            dict(
                programme=pg,
                shot=k,
                mount=m,
                model=model,
                n=len(errors),
                median=np.median(abs(errors)),
                p95=np.percentile(abs(errors), 95),
                over6=np.sum(abs(errors) > 6),
                signed=np.median(errors),
            )
        )
    return rows, scores


def statistics(values):
    a = abs(np.asarray(values))
    a = a[np.isfinite(a)]
    p = np.percentile(a, [50, 95, 99]) if len(a) else (np.nan,) * 3
    return dict(n=len(a), median=p[0], p95=p[1], p99=p[2], over6=np.sum(a > 6), over10=np.sum(a > 10))


def audit(out, dest, reference=None):
    """Use the same support on both sides, with one ledger row per original timestamp."""
    from collections import defaultdict
    from .ptz_report import csv_file

    source = out / "grazing" / "response"
    info = read(source / "files.json")
    verified = read(dest / "verified.json")
    old = read(reference / "verified.json") if reference else None
    changes = []
    require(set(info) == set(verified), "incomplete replay")
    summary = []
    exposure = []
    intervals = []
    programmes = defaultdict(list)
    for name in info:
        programmes[name.split("/")[0]].append(name)
    totals = defaultdict(list)
    for pg, names in programmes.items():
        parts = defaultdict(list)
        for name in names:
            k = Path(name).stem
            require(
                digest(dest / "replay" / name) == verified[name]["replay"]
                and digest(source / name) == info[name]["sha"],
                "changed verification rows",
            )
            z = arrays(dest / "replay" / name)
            if old:
                require(digest(reference / "replay" / name) == old[name]["replay"], "changed earlier shot")
                prev = arrays(reference / "replay" / name)
                require(
                    np.array_equal(prev["pts"], z["pts"])
                    and np.array_equal(prev["previous"], z["previous"])
                    and np.array_equal(prev["support"], z["support"]),
                    "changed reconstruction evidence",
                )
                changes.append(
                    dict(
                        name=name,
                        inkAC=verified[name]["p95_before"],
                        reference=old[name]["p95_after"],
                        candidate=verified[name]["p95_after"],
                        growth=verified[name]["p95_after"] - old[name]["p95_after"],
                    )
                )
            with np.load(source / name) as data:
                frame, family, primary, raw = (data[h] for h in ("frame", "family", "primary", "raw"))
                require(np.array_equal(data["pts"], z["pts"]), "audit input clock")
                prior = data["err"][int(raw) :]
            n = len(z["pts"])
            a = frame[:primary]
            kind = family[:primary]
            d = np.c_[z["previous"], z["err"], z["frozen"]]
            support = np.bincount(a[kind == 0], minlength=n)
            acquired = np.bincount(frame[int(raw) :], minlength=n)
            common = dict(programme=pg, shot=k, mount=info[name]["mount"], tb_num=z["tb"][0], tb_den=z["tb"][1])
            parts["all"].append(d[:primary])
            parts["auxiliary"].append(d[primary:])
            if len(prior):
                parts["new"].append(np.c_[prior, z["ice"]])
            if "band" in z:
                parts["band"].append(np.c_[z["band0"], z["band"]])
            if "word" in z and z["stable"].any():
                take = z["stable"]
                parts["words"].append(
                    np.column_stack([np.linalg.norm(z[key][take], axis=1) for key in ("word0", "word")])
                )
            for j, h in enumerate(("ice", "board", "advertisement")):
                parts[h].append(d[:primary][kind == j])
            for h in ("median", "change", "high", "angular", "midpoint", "error_bound", "reverse_bound"):
                parts[h].append(np.c_[z["before_" + h], z["after_" + h]])
            p95 = np.stack([la.grouped_percentile(a, abs(col), n, 0.95) for col in d[:primary, :2].T], axis=1)
            for j, stamp in enumerate(z["pts"]):
                exposure.append(
                    dict(
                        **common,
                        pts=stamp,
                        original_ice=support[j],
                        additional_ice=acquired[j],
                        parent_p95=p95[j, 0],
                        candidate_p95=p95[j, 1],
                        centre_delta_cm=z["centre_cm"][j, 0, 2],
                    )
                )
                if j + 1 < n:
                    fields = {key: z[key][j] for key in z if key.startswith(("before_", "after_"))}
                    intervals.append(
                        dict(**common, pts=stamp, next_pts=z["pts"][j + 1], tracks=z["support"][j], **fields)
                    )
        for key, blocks in parts.items():
            pair = np.concatenate(blocks)
            totals[key].append(pair)
            for h, y in zip(("parent", "candidate", "fixed_station"), pair.T):
                summary.append(dict(programme=pg, measure=key, model=h, **statistics(y)))
    for key, blocks in totals.items():
        for h, y in zip(("parent", "candidate", "fixed_station"), np.concatenate(blocks).T):
            summary.append(dict(programme="all", measure=key, model=h, **statistics(y)))
    csv_file(dest / "scores.csv", summary)
    csv_file(dest / "shots.csv", list(verified.values()))
    if old:
        csv_file(dest / "changes.csv", sorted(changes, key=lambda v: -v["growth"]))
    worse = sorted(
        [
            dict(r, growth=r["p95_after"] - r["p95_before"])
            for r in verified.values()
            if r["p95_after"] > r["p95_before"]
        ],
        key=lambda r: -r["growth"],
    )
    csv_file(
        dest / "regressions.csv",
        worse,
        [
            "name",
            "p95_before",
            "p95_after",
            "growth",
            "exposures",
            "original",
            "additional",
            *(["bands"] if "bands" in next(iter(verified.values())) else []),
            *(["arc_edges"] if "arc_edges" in next(iter(verified.values())) else []),
            "primary",
            "intervals",
            "margin",
            "parameters",
            "replay",
        ],
    )
    csv_file(dest / "exposures.csv", exposure)
    csv_file(dest / "intervals.csv", intervals)


def check_letters(ctx, job, out, gcfg, dest, workers, ms):
    """Replay measured displacements of the same printed word on fixed native PTS pairs."""
    from . import ptz_print_audit as ta
    from .ptz_parallax import rows
    from .ptz_report import csv_file

    source, _ = ta.local_source(out, ms)

    def one(item):
        name = item[0] + "/" + item[1] + ".npz"
        camera, _, scene = la.open_camera(dest / "parameters", name, full_scene=True)
        f = la.candidate_field(item[4], scene) if "print_indices" in scene else None
        return ta.motion_errors(item, camera, out, source, ms, field=f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        new = [r for batch in pool.map(one, cv.items(ctx, job)) for r in batch]
    previous = rows(trial_path(out, gcfg) / "diags" / (ta.track_folder(out, ms).name + "_displacement.csv"))
    for row, old in zip(new, previous, strict=True):
        require(
            all(
                str(row[h]) == old[h]
                for h in ("programme", "shot", "label", "word", "part", "previous", "pts", "good")
            ),
            "different word or lag",
        )
        row["parent"] = float(old["after"])
    csv_file(dest / f"stability{ms}.csv", new)


def material_tails(original, before, after, threshold=8.0):
    """Compare identical primary rows, pooling the many glyph paths of a single label."""
    n = int(original["primary"])
    pts = original["pts"]
    require(
        np.array_equal(pts, before["pts"])
        and np.array_equal(pts, after["pts"])
        and np.array_equal(original["err"], before["previous"])
        and np.array_equal(original["err"], after["previous"]),
        "different original material rows",
    )
    labels, ids = np.unique(original["labels"], return_inverse=True)
    pid = original["pid"][:n]
    frames = original["frame"][:n]
    group = ids[pid]
    order = np.argsort(group, kind="stable")
    for i in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if not len(i):
            continue
        d = np.abs(np.column_stack((before["err"][i], after["err"][i])))
        p95, p99 = np.percentile(d, [95, 99], axis=0)
        bad = d > threshold
        count = np.bincount(frames[i[bad[:, 1]]], minlength=len(pts))
        yield dict(
            label=labels[group[i[0]]],
            layer=original["layers"][pid[i[0]]],
            n=len(i),
            reference_p95=p95[0],
            candidate_p95=p95[1],
            reference_p99=p99[0],
            candidate_p99=p99[1],
            threshold=threshold,
            reference_over=bad[:, 0].sum(),
            candidate_over=bad[:, 1].sum(),
            entered=np.sum(~bad[:, 0] & bad[:, 1]),
            recovered=np.sum(bad[:, 0] & ~bad[:, 1]),
            exposures=np.count_nonzero(count),
            peak_count=count.max(),
            peak_pts=pts[np.argmax(count)] if count.any() else "",
        )


def material_review(out, dest, reference, workers):
    from .ptz_report import csv_file

    trial = trial_path(out, read(dest / "inputs.json")["config"])
    index = read(trial / "replay.json")["files"]
    new, old = (read(p / "verified.json") for p in (dest, reference))
    shots = set(read(out / "grazing" / "response" / "files.json"))
    require(set(old) == set(new) == shots and shots <= set(index), "different shot roster")

    def one(name):
        pg, shot = name[:-4].split("/")
        path = trial / "fit" / name
        require(digest(path) == index[name], "changed original material labels")
        a, b = reference / "replay" / name, dest / "replay" / name
        require(digest(a) == old[name]["replay"] and digest(b) == new[name]["replay"], "changed camera replay")
        with np.load(path) as raw, np.load(a) as left, np.load(b) as right:
            source = {k: raw[k] for k in ("primary", "pts", "tb", "pid", "labels", "layers", "frame", "err")}
            pair = [{k: z[k] for k in ("err", "previous", "pts")} for z in (left, right)]
        tb = source["tb"]
        rows = [
            dict(programme=pg, shot=shot, tb_num=tb[0], tb_den=tb[1], **r) for r in material_tails(source, *pair)
        ]
        require(sum(r["n"] for r in rows) == new[name]["primary"], "incomplete material audit")
        return rows

    with ThreadPoolExecutor(workers) as pool:
        data = [r for batch in pool.map(one, new) for r in batch]
    csv_file(dest / "materials.csv", sorted(data, key=lambda r: -int(r["candidate_over"])))


def profile_review(ctx, job, out, dest, reference, workers, alarm):
    """Compare new evidence on the exact same image columns and word anchors."""
    from .ptz_report import csv_file

    key = read(dest / "inputs.json")
    bands = out / "grazing" / "bands" / key["bands"]
    require(digest(bands / "files.json") == key["band_digest"], "changed band source")
    info = read(bands / "files.json")
    words = out / "grazing" / "words" / key["words"] if "words" in key else None
    if words:
        require(digest(words / "files.json") == key["word_digest"], "changed word source")
        proofs = read(words / "files.json")

    def one(item):
        pg, k, _, _, w = item[:5]
        name = pg + "/" + k + ".npz"
        c, tb, sc = la.open_camera(reference / "parameters", name, full_scene=True)
        z = arrays(dest / "replay" / name)
        require(np.array_equal(c.pts, z["pts"]) and np.array_equal(tb, w["tb"]), "unpaired supplemental evidence")
        base = dict(programme=pg, shot=k, tb_num=tb[0], tb_den=tb[1])
        values = []
        letters = []
        if "band" in z:
            require(digest(bands / name) == info[name]["sha"], "changed measurement")
            q = {h[7:]: v for h, v in arrays(bands / name).items() if h.startswith("sample_")}
            r = readings(q)
            require(
                np.array_equal(r["x"], z["band_x"])
                and np.array_equal(r["y"], z["band_y"])
                and np.array_equal(r["frame"], z["band_frame"]),
                "band order changed",
            )
            f = la.candidate_field(w, sc)
            before = replay(f, c, q, r)[0]
            require(np.isfinite(before).all(), "lost comparison column")
            src = arrays(out / "grazing" / "response" / name)
            old = arrays(reference / "replay" / name)
            require(
                np.array_equal(src["pts"], c.pts)
                and np.array_equal(old["pts"], c.pts)
                and np.array_equal(old["rail0"], z["rail0"]),
                "unpaired supplemental rails",
            )
            top = src["rail_side"] == 0
            frames = src["rail_frame"][top]
            rails = {
                tag: grouped(frames, data["rail"][top], len(c.pts))[1]
                for tag, data in (("reference", old), ("candidate", z))
            }
            for pid in np.unique(r["pid"]):
                take = r["pid"] == pid
                for i in np.unique(r["frame"][take]):
                    loc = take & (r["frame"] == i)
                    v = dict(
                        **base,
                        pts=c.pts[i],
                        label=q["labels"][pid],
                        columns=int(loc.sum()),
                        mount=item[2],
                        frame=i,
                        branch="centre",
                    )
                    for step, err in (("inkAC", z["band0"]), ("reference", before), ("candidate", z["band"])):
                        v[step] = np.median(err[loc])
                        v[step + "_p95"] = np.percentile(abs(err[loc]), 95)
                    for tag, rail in rails.items():
                        v[tag + "_rel_top"] = v[tag] - rail[i] if v["columns"] >= 3 else np.nan
                    values.append(v)
        if words and z["stable"].any():
            require(digest(words / name) == proofs[name], "changed word stations")
            a = arrays(words / name)
            take = np.flatnonzero(a["stable"])
            q = c.project(item[5].core, a["frame"][take], a["xyz"][take])
            require(not q["status"].any(), "word comparison projection")
            for j, d in zip(take, a["xy"][take] - q["uv"], strict=True):
                letters.append(
                    dict(
                        **base,
                        pts=c.pts[a["frame"][j]],
                        label=a["label"][j],
                        word=a["word"][j],
                        reference_x=d[0],
                        reference_y=d[1],
                        candidate_x=z["word"][j, 0],
                        candidate_y=z["word"][j, 1],
                    )
                )
        return values, letters

    with ThreadPoolExecutor(workers) as pool:
        batches = list(pool.map(one, cv.items(ctx, job)))
    rows = [v for batch, _ in batches for v in batch]
    require(sum(r["columns"] for r in rows) == sum(r["extra"] for r in info.values()), "missing stripe evidence")
    csv_file(dest / "bands.csv", rows)
    flags = [v for tag in ("reference", "candidate") for v in alerts(rows, tag, **alarm)]
    csv_file(dest / "band_alerts.csv", flags, ALERT_FIELDS)
    if words:
        csv_file(dest / "words.csv", [v for _, batch in batches for v in batch])


def report(ctx, job, out, gcfg, dest, system, review, workers, *, line_cfg=None):
    from .ptz_report import csv_file
    from ..session import ptz_grazing_fit as gf

    if "cap" in gcfg:
        gcfg = read(dest / "inputs.json")["config"]
    reference = None
    if "reference" in review:
        ref = review["reference"]
        reference = (out / "grazing" / ref["key"]).resolve()
        require(
            reference.parent == (out / "grazing").resolve()
            and reference != dest.resolve()
            and digest(reference / "verified.json") == ref["sha256"]
            and digest(reference / "parameters/cameras.json") == ref["cameras"],
            "invalid earlier solution",
        )
        for h in ("measurements", "response", "parameters"):
            require(
                read(reference / "inputs.json")[h] == read(dest / "inputs.json")[h],
                "incompatible earlier solution",
            )
    if "arcs" in gcfg.get("profile", {}):
        from . import ptz_relative_arcs

        require(reference is not None, "missing relative control")
        ptz_relative_arcs.report(ctx, out, dest, reference, system, workers)
    audit(out, dest, reference)
    variants = (
        ("ptz", ()),
        ("height", ("height",)),
        ("pupil", ("pupil1", "pupil2")),
        ("paint", gf.PLANE),
        ("joint", gf.RIG + gf.PLANE),
    )
    if "profile" in gcfg:
        base = gf.RIG + gf.PLANE + ("response",)
        variants = (("joint", base), ("carrier", base + ("carrier",)), ("surface", base + ("profile",)))
    alternatives = {tag: gf.solve(system, active=axes, prior=gcfg["prior"]) for tag, axes in variants}
    grids = working_grids(job, review)

    def compute(item):
        return comparisons(item, grids, out, gcfg, dest, alternatives, reference)

    rows = []
    scores = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for records, stats in pool.map(compute, cv.items(ctx, job)):
            rows.extend(records)
            scores.extend(stats)
    csv_file(dest / "relative.csv", rows)
    csv_file(dest / "models.csv", scores)
    flags = []
    for tag in ("working", "parent", "candidate", *(("reference",) if reference else ()), *alternatives):
        flags.extend(alerts(rows, tag, **gcfg["alerts"]))
    csv_file(dest / "alerts.csv", flags)
    csv_file(
        dest / "remaining.csv",
        [r for r in flags if r["model"] == "candidate"],
        ALERT_FIELDS,
    )
    if review.get("lag_ms"):
        check_letters(ctx, job, out, gcfg, dest, workers, review["lag_ms"])
    if reference and "profile" in gcfg:
        profile_review(ctx, job, out, dest, reference, workers, gcfg["alerts"])
        material_review(out, dest, reference, workers)
        if "cross" in gcfg["profile"]:
            from . import ptz_band_review as br

            br.report(ctx, out, dest, reference, workers)
            if "recheck" in gcfg["profile"]:
                from . import ptz_material_recheck as mr

                mr.report(ctx, out, dest, reference)
                mr.check_bottom(ctx, job, out, dest, line_cfg, workers, reference)
                if "confidence" in gcfg:
                    from ..session import ptz_observation_trust as ot

                    ot.report(ctx, out, dest, reference)
    if "crown" in gcfg.get("profile", {}):
        from . import ptz_cap_review as cr

        control = cr.fixed_installation(ctx, job, line_cfg, out, dest, system, workers)
        cr.report(ctx, out, dest, reference, control, workers)
    case_views(ctx, job, out, gcfg, dest, review, rows, reference, line_cfg)
    review_manifest(dest, review, grids)


def review_manifest(dest, review, grids):
    controls = {}
    if (dest / "screen.json").exists():
        from ..session.ptz_installation import control_input

        binding, token = control_input(read(dest / "inputs.json"))
        fixed = dest.parent / token / "crown_only"
        require(read(fixed / "inputs.json") == dict(binding, held_installation=True), "changed print control")
        controls["fixed_installation"] = dict(
            key=token,
            files={k: digest(fixed / k) for k in ("inputs.json", "verified.json", "parameters/cameras.json")},
        )
    save_json(
        dest / "review.json",
        dict(
            config=review,
            **controls,
            working={pg: w[0]["camera"]["sha256"] for pg, w in grids.items()},
            files={
                p.relative_to(dest).as_posix(): digest(p)
                for pattern in (
                    "*.csv",
                    "screen.json",
                    "inputs.json",
                    "index.html",
                    "stills/*.png",
                    "parameters/cameras.json",
                    "verified.json",
                    "cross/files.json",
                    "crown_only/verified.json",
                    "crown_only/parameters/cameras.json",
                )
                for p in sorted(dest.glob(pattern))
            },
        ),
    )


def recipe(path):
    """Bind each comparison to its previous event recipe and verified control."""
    cfg = read(path)
    if cfg.get("schema") not in (
        "rinkspace.grazing-confidence/1",
        "rinkspace.grazing-arcs/1",
        "rinkspace.grazing-cap/1",
    ):
        return cfg
    folder = Path(path).resolve().parent
    base = (folder / cfg["base"]).resolve()
    require(base.parent == folder and digest(base) == cfg["sha256"], "changed base recipe")
    original = read(base)
    if cfg["schema"] == "rinkspace.grazing-cap/1":
        require(original["schema"] == "rinkspace.grazing-arcs/1", "wrong crown control")
        control = recipe(base)
        review = control["review"]
        return dict(
            control,
            cap=dict(cfg["cap"], reference=cfg["reference"], installation=cfg["installation"]),
            review=dict(review, reference=cfg["reference"], cases=cfg.get("cases", []) + review.get("cases", [])),
        )
    if cfg["schema"] == "rinkspace.grazing-arcs/1":
        require(original["schema"] == "rinkspace.grazing-confidence/1", "wrong annulus control")
        control = recipe(base)
        review = control["review"]
        return dict(
            control,
            profile=dict(control["profile"], arcs=dict(cfg["arcs"], reference=cfg["reference"])),
            review=dict(review, reference=cfg["reference"], cases=cfg.get("cases", []) + review.get("cases", [])),
        )
    require(original["schema"] == "rinkspace.grazing/1" and "confidence" not in original, "wrong base recipe")
    return dict(
        original, confidence=cfg["confidence"], review=dict(original["review"], reference=cfg["reference"])
    )


def run(ctx, job, cfg, out, gcfg, workers):
    from ..session import ptz_grazing_fit as gf

    gcfg = dict(gcfg)
    review = gcfg.pop("review")
    if "profile" in gcfg:
        from ..session import ptz_marking_profile as mp
        from .ptz_inputs import checked

        w = next(iter(ctx[0].values()))
        spec = read(checked(w["geometry"]["structure"]))
        gcfg["profile"] = mp.design(gcfg["profile"], spec)
        if "arcs" in gcfg["profile"]:
            scene = arrays(trial_path(out, gcfg) / "diags/parameters/scene.npz")
            gcfg["profile"] = mp.ring_design(gcfg["profile"], spec, scene, la.candidate_field(w, scene))
    trial_path(out, gcfg)
    dest, system = gf.fit(ctx, job, cfg, out, gcfg, workers)
    report(ctx, job, out, gcfg, dest, system, review, workers, line_cfg=cfg)
    print("grazing results", dest, flush=True)


def case_views(ctx, job, out, cfg, dest, review, records, reference=None, line_cfg=None, *, gallery=None):
    """Small local original-frame comparisons. The overlay uses the actual saved camera."""
    import json
    from types import SimpleNamespace
    import cv2
    from .ptz_line_gallery import projected
    from .ptz_signals import source_time

    cases = review.get("cases", [])
    if not cases:
        return
    wanted = {(d["programme"], d["shot"]) for d in cases}
    items = {(i[0], i[1]): i for i in cv.items(ctx, job) if (i[0], i[1]) in wanted}
    grids = working_grids(job, review)
    gallery = dest if gallery is None else gallery
    folder = gallery / "stills"
    folder.mkdir(exist_ok=True, parents=True)
    views = []
    binding = read(dest / "inputs.json")
    if "confidence" in binding:
        trust_root = out / "grazing/confidence" / binding["confidence"]
        trust_book = read(trust_root / "files.json")
        from ..session import ptz_observation_trust as ot
    if any(case.get("labels") for case in cases):
        from ..session import ptz_grazing_fit as gf

        require(line_cfg is not None, "missing observation configuration")
        base, opts, trial, manifest = gf.setup(ctx, line_cfg, out, cfg)
    for case in cases:
        pg, k = case["programme"], case["shot"]
        item = items[pg, k]
        name = pg + "/" + k + ".npz"
        w = item[4]
        f, c = working(item, grids)
        models = dict(working=(f, c))
        for tag, p in (
            ("parent", (reference if reference else trial_path(out, cfg) / "diags") / "parameters"),
            ("candidate", dest / "parameters"),
        ):
            cam, tb, scene = la.open_camera(p, name, full_scene=True)
            require(np.array_equal(cam.pts, c.pts) and np.array_equal(tb, w["tb"]), "view time mismatch")
            models[tag] = la.candidate_field(w, scene), cam
        obs_path = out / "grazing" / "measurements" / name
        obs = arrays(obs_path) if obs_path.exists() else None
        require(obs is not None or "cross" in binding, "missing native readings")
        r = readings(obs) if obs is not None else None
        lo, mid, hi = np.searchsorted(c.pts, [case[h] for h in ("first", "pts", "last")])
        require(0 <= lo <= mid <= hi < len(c.pts) and c.pts[mid] == case["pts"], "invalid case anchor")
        selected = set(np.rint(np.linspace(lo, hi, review.get("samples", 7))).astype(int)) | {mid}
        labels = set(case.get("labels", []))
        caps = None
        if "crowns" in binding and "board.top" in labels:
            from . import ptz_cap_review as cr

            cap = binding["config"]["profile"]["crown"]
            path0 = out / "grazing/crowns" / binding["crowns"]
            require(digest(path0 / name) == read(path0 / "files.json")[name], "changed crown sample")
            z0 = arrays(path0 / name)
            caps = [cr.project(g, d, z0, w["metres"], cap["face_cm"]) for g, d in models.values()]
        paired = None
        if case.get("paired"):
            from . import ptz_relative_arcs as ar

            measurements = ar.inputs(out, binding, name)
            arc_data, paired, _, letters = measurements
            require(paired is not None and case.get("cross"), "missing paired view")
            labels.update(arc_data["labels"])
            nearby = letters["stable"] & (letters["frame"] >= lo) & (letters["frame"] <= hi)
            labels.update(letters["label"][nearby])
            signed = [ar.compare(g, d, *measurements)[0] for g, d in models.values()]
            require(all(np.isfinite(u[mid]).all() for u in signed), "missing paired anchor")
            columns = [ar.contrasts(u) for u in signed]
        affected = {}
        if "confidence" in binding:
            require(digest(trust_root / name) == trust_book[name], "wrong confidence overlay")
            ledger = arrays(trust_root / name)
            if len(ledger.get("index", [])):
                with np.load(out / "grazing/response" / name) as response:
                    factor = ot.precision(
                        response,
                        ledger,
                        cfg["confidence"],
                        guard=cfg["profile"]["guard"],
                        anchor=cfg["fit"]["anchor"],
                    )[ledger["index"]]
                for j in np.flatnonzero((factor != 1) & (ledger["frame"] >= lo) & (ledger["frame"] <= hi)):
                    labels.add(ledger["label"][j])
                    affected.setdefault(int(ledger["frame"][j]), []).append(
                        [*ledger["uv"][j].round(2).tolist(), str(ledger["reason"][j]), float(factor[j])]
                    )
        identity = None
        if "recheck" in binding and case.get("labels"):
            identity = arrays(out / "grazing" / "recheck" / binding["pixels"] / binding["recheck"] / name)
        if r is not None:
            labels.update(obs["labels"][r["pid"][(r["frame"] >= lo) & (r["frame"] <= hi)]])
        supplement = None
        extra_err = {}
        if case.get("cross"):
            q = arrays(out / "grazing" / "cross_view" / binding["cross"] / name)
            supplement = readings(q)
            labels.update(q["labels"])
            if supplement is not None:
                extra_err = {tag: replay(g, d, q, supplement)[0] for tag, (g, d) in models.items()}
        elif "bands" in binding:
            raw = arrays(out / "grazing" / "bands" / binding["bands"] / name)
            q = {h[7:]: v for h, v in raw.items() if h.startswith("sample_")}
            if q:
                supplement = readings(q)
            if supplement is not None:
                inside = (supplement["frame"] >= lo) & (supplement["frame"] <= hi)
                labels.update(q["labels"][supplement["pid"][inside]])
                extra_err = {tag: replay(g, d, q, supplement)[0] for tag, (g, d) in models.items()}
        if case.get("labels"):
            z, source_uv = gf.primary_view(item, base, opts, trial, manifest)
            original = np.isin(z["labels"][z["pid"][: len(source_uv)]], case["labels"])

        def layer(field, cam, i):
            paths = {h: p for h, p in field.paths.items() if p["label"] in labels | {"board.top", "board.bottom"}}
            slim = SimpleNamespace(paths=paths, core=field.core, table=field.table, exact=field.exact)
            return projected(slim, cam, i)

        for off, image, _ in frames(w, c.pts[lo : hi + 1], bgr=True):
            i = lo + off
            if i not in selected:
                continue
            stamp = int(c.pts[i])
            # Decode colour with the same source reader as the main gallery.
            path = folder / (pg + "_" + str(stamp) + ".png")
            require(path.resolve().parent == folder.resolve(), "view path")
            require(cv2.imwrite(str(path), image), "view write failed")
            dots = []
            if r is not None:
                j = r["frame"] == i
                dots = np.c_[r["x"][j], r["y"][j]].round(2).tolist()
            old = []
            confirmed, off_ice, assignments = [], [], []
            if case.get("labels"):
                old = source_uv[original & (z["frame"][: len(source_uv)] == i)].round(2).tolist()
                if identity is not None and "state" in identity:
                    use = (identity["frame"] == i) & np.isin(identity["names"][identity["path"]], case["labels"])
                    good = use & (identity["state"] == "stripe")
                    confirmed = identity["measured"][good].round(2).tolist()
                    off_ice = identity["uv"][use & (identity["state"] == "above_rail")].round(2).tolist()
                    pairs = np.c_[identity["path"][good], identity["rival"][good]]
                    for a, b in np.unique(pairs, axis=0):
                        count = int(np.sum((pairs[:, 0] == a) & (pairs[:, 1] == b)))
                        assignments.append([identity["names"][a], identity["names"][b], count])
            stats = [
                dict(
                    label=row["label"],
                    part=row["branch"],
                    values=[
                        round(float(row[("reference" if tag == "parent" and reference else tag) + "_ice"]), 2)
                        for tag in models
                    ],
                )
                for row in records
                if row["programme"] == pg and row["shot"] == k and row["pts"] == stamp
            ]
            more = []
            if supplement is not None:
                keep = supplement["frame"] == i
                more = np.c_[supplement["x"][keep], supplement["y"][keep]].round(2).tolist()
                for pid in np.unique(supplement["pid"][keep]):
                    take = keep & (supplement["pid"] == pid)
                    values = [float(np.median(err[take])) for err in extra_err.values()]
                    if take.sum() >= 3 and np.isfinite(values).all():
                        stats.append(dict(label=q["labels"][pid], part="band", values=values))
                        if case.get("cross"):
                            from .ptz_band_review import frame_values

                            sides = np.array(
                                [frame_values(supplement["x"][take], err[take]) for err in extra_err.values()]
                            )
                            if np.isfinite(sides).all():
                                for side, values in zip(("left", "right"), sides[:, 1:3].T, strict=True):
                                    stats.append(dict(label=q["labels"][pid], part=side, values=values.tolist()))
            far, near, words = [], [], []
            shoulder = []
            colour = []
            if caps is not None:
                take = (caps[1]["frame"] == i) & caps[1]["good"]
                j = np.flatnonzero(z0["found"])[take]
                shoulder = np.c_[z0["uv"][j, 0], z0["lower"][j]].round(2).tolist()
                colour = z0["uv"][j].round(2).tolist()
                steep = take & cr.grazing(caps[1], cap)
                if steep.any():
                    for side in ("sil", "front"):
                        stats.append(
                            dict(label="蓝条", part=side, values=[float(np.median(v[side][steep])) for v in caps])
                        )
            if paired is not None:
                for side, points in enumerate((far, near)):
                    use = (paired["frame"] == i) & (paired["side"] == side)
                    points.extend(np.c_[paired["x"][use], paired["y"][use]].round(2).tolist())
                take = nearby & (letters["frame"] == i)
                words = letters["xy"][take].round(2).tolist()
                for side in ("far", "near", "spread"):
                    v = [float(d[side][i]) for d in columns]
                    if np.isfinite(v).all():
                        stats.append(dict(label=arc_data["labels"][0], part="pair_" + side, values=v))
                if words:
                    text = "/".join(np.unique(letters["label"][take]))
                    stats.append(dict(label=text, part="words", values=[float(u[i, 6]) for u in signed]))
            views.append(
                dict(
                    source=path.relative_to(gallery).as_posix(),
                    time=source_time(stamp, w["tb"]),
                    pts=stamp,
                    programme=pg,
                    shot=k,
                    anchor=bool(i == mid),
                    dots=dots,
                    more=more,
                    far=far,
                    near=near,
                    words=words,
                    shoulder=shoulder,
                    colour=colour,
                    old=old,
                    confirmed=confirmed,
                    offIce=off_ice,
                    assignments=assignments,
                    attenuated=[p for p in affected.get(i, []) if p[3] < 1],
                    supported=[p for p in affected.get(i, []) if p[3] > 1],
                    stats=stats,
                    **{tag: layer(field, cam, i) for tag, (field, cam) in models.items()},
                )
            )
    encoded = json.dumps(views, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (gallery / "index.html").write_text(VIEWER.replace("__DATA__", encoded), encoding="utf-8")


VIEWER = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>冰线、围挡和广告复核 · 原片与同列读数</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101920;color:#edf3f4;font:15px/1.55 system-ui,sans-serif}
main{max-width:1700px;margin:auto;padding:18px 3vw 32px}h1{font-size:22px;margin:0 0 12px}
nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
button,select{background:#1c2d38;color:inherit;padding:7px 12px;font:inherit;border:1px solid #3e555f;border-radius:6px}
button{cursor:pointer}button[aria-pressed=true]{background:#8de0c2;color:#0b2526;border-color:#8de0c2}
label{margin-left:10px}input{accent-color:#8de0c2}b{color:#8de0c2}
figure{margin:0;position:relative;background:#13181b}canvas{display:block;width:100%}#marks{position:absolute;top:0}
section{display:flex;flex-wrap:wrap;gap:18px;align-items:center}p{color:#b9cdd6;max-width:650px}td,th{text-align:right;padding:4px 14px;font-variant-numeric:tabular-nums}
th{color:#b9cdd6;font-weight:normal}td:first-child,th:first-child{text-align:left}td:last-child{color:#8de0c2}
a{color:#a4deee}#info{font-variant-numeric:tabular-nums}select{max-width:100%}
</style><main>
<h1>同帧复核　<span id="info"></span></h1>
<nav><select id="pick" aria-label="原片时间"></select><button id="prev">上一张</button><button id="next">下一张</button>
<a id="file" target="_blank">查看原片单帧</a></nav>
<nav><button id="raw">原画</button><button id="working">工作版</button>
<button id="parent">上轮候选</button><button id="candidate">本轮候选</button>
<label><input type="checkbox" id="gain" checked>增强对比</label>
<label><input type="checkbox" id="points">显示实测点</label>
<label><input type="checkbox" id="full">整帧</label></nav>
<figure><canvas id="source"></canvas><canvas id="marks"></canvas></figure>
<section><table><thead><tr><th>标线</th><th>工作版</th><th>上轮候选</th><th>本轮候选</th></tr></thead><tbody id="readings"></tbody></table>
<p><b id="matches"></b><br>实测 y 减投影 y，单位为原片像素。正值表示网格偏高，负值表示偏低。红点为原低位测量，青点为补读带心，紫点为原读点，绿色为通过三帧复核的位置，橙色为高出围挡下沿的疑点。局部视图纵向放大，增强对比只作用于底图。<br>
按 1–4 切换版本，左右键切换样本。★ 标出各片段的对照时刻。</p></section>
</main><script>
const data=__DATA__, get=id=>document.getElementById(id), modes=['raw','working','parent','candidate'];
const selector=get('pick'),photo=get('source'),ink=get('marks');
let selected=0,mode='candidate',loaded=null;
data.forEach((d,i)=>selector.add(new Option((d.anchor?'★ ':'')+d.programme+' / '+d.shot.toUpperCase()+'　'+d.time,i)));
function choose(i){
 selected=(i+data.length)%data.length;selector.selectedIndex=selected;
 const d=data[selected],pic=new Image();loaded=null;
 if(d.shoulder.length)get('gain').checked=false;
 get('file').href=d.source;get('info').textContent=d.time+' · PTS '+d.pts;
 const short=name=>name.split(':')[0].replace('ice.','');
 const matches=d.assignments.map(([a,b,n])=>short(a)+' → '+short(b)+'　'+n+' 点');
 if(d.shoulder.length)matches.push('黄点为蓝色起点，白点为蓝白交界。蓝线表示立面前缘，斜视时按立面高度推算。表中两项均取斜视列。');
 if(d.far.length||d.near.length)matches.push('粉点为远弧，蓝点为近弧，绿点为整词中心。四项离散度越小，相对投影越准。');
 if(d.offIce.length)matches.push('高出下沿　'+d.offIce.length+' 点');
 const reasons={stripe:'材料冲突',flank:'偏离带心',rail:'靠近黄边'};
 if(d.supported.length)matches.push('蓝圈 靶圈双边　'+d.supported.length+' 点 × '+d.supported[0][3].toFixed(2));
 for(const [key,label] of Object.entries(reasons)){
  const a=d.attenuated.filter(p=>p[2]===key);
  if(a.length)matches.push('白圈 '+label+'　'+a.length+' 点 × '+a[0][3]);
 }
 get('matches').textContent=matches.length?matches.join('　·　')+'　勾选显示实测点查看':'';
 get('readings').replaceChildren();
 for(const s of d.stats){
  const tr=document.createElement('tr');
  const title=s.part==='pair_spread'?'四项离散度':short(s.label)+({centre:' 中线',far:' 远弧',near:' 近弧',band:' 补读',left:' 左侧',right:' 右侧',pair_far:' 远侧双边',pair_near:' 近侧双边',words:' 整词',sil:' 色沿',front:' 蓝白界'})[s.part];
  for(const field of [title,...s.values.map(x=>(x>0?'+':'')+x.toFixed(2))]){
   const td=document.createElement('td');td.textContent=field;tr.append(td)
  }get('readings').append(tr)
 }
 pic.onload=()=>{if(data[selected]===d){loaded=pic;draw()}};pic.src=d.source
}
function draw(){
 for(const m of modes)get(m).setAttribute('aria-pressed',String(mode===m));
 if(!loaded)return;
 const d=data[selected],ys=[...d.dots,...d.more,...d.old,...d.attenuated,...d.supported,...d.near,...d.far,...d.words,...d.shoulder,...d.colour].map(p=>p[1]);
 const full=get('full').checked||!ys.length, stretch=full?1:2.2;
 let y=full?0:Math.max(0,Math.floor(Math.min(...ys)-55));
 let stop=full?1080:Math.min(1080,Math.ceil(Math.max(...ys)+55));
 if(stop-y<250)y=Math.max(0,stop-250);
 const h=stop-y,scale=Math.round(h*stretch)/h;
 for(const canvas of [photo,ink]){canvas.width=1920;canvas.height=Math.round(h*stretch)}
 const ctx=photo.getContext('2d');ctx.imageSmoothingEnabled=false;
 ctx.drawImage(loaded,0,y,1920,h,0,0,1920,photo.height);
 photo.style.filter=get('gain').checked?'grayscale(1) brightness(.66) contrast(5)':'none';
 const pen=ink.getContext('2d'), py=v=>(v-y+.5)*scale;
 if(mode!=='raw')for(const [name,lines] of Object.entries(d[mode])){
  pen.strokeStyle=name.startsWith('board')?'#2b9efa':name.startsWith('ice.')?'#ffe24f':'#68ff7f';pen.lineWidth=1.6;
  for(const line of lines){
   pen.beginPath();pen.moveTo(line[0]+.5,py(line[1]));
   for(let j=2;j<line.length;j+=2)pen.lineTo(line[j]+.5,py(line[j+1]));pen.stroke()
  }
 }
 if(get('points').checked)for(const [color,points] of [['#ff392f',d.dots],['#00d4f2',d.more],['#bc22f6',d.old],['#69fa64',d.confirmed],['#ff9412',d.offIce],['#ff40bd',d.far],['#205cff',d.near],['#68ff7f',d.words],['#ffff00',d.colour],['#ffffff',d.shoulder]]){
  pen.fillStyle=color;for(const [x,v] of points){pen.beginPath();pen.arc(x+.5,py(v),3.1,0,Math.PI*2);pen.fill()}
 }
 if(get('points').checked)for(const [x,v,kind] of [...d.attenuated,...d.supported]){
  pen.beginPath();pen.arc(x+.5,py(v),6,0,Math.PI*2);
  pen.lineWidth=3;pen.strokeStyle='#182631';pen.stroke();
  pen.lineWidth=1.6;pen.strokeStyle=kind==='paired'?'#55baff':'white';pen.stroke()
 }
}
modes.forEach(m=>get(m).onclick=()=>{mode=m;draw()});
for(const k of ['gain','full','points'])get(k).onchange=draw;
selector.onchange=()=>choose(selector.selectedIndex);get('prev').onclick=()=>choose(selected-1);get('next').onclick=()=>choose(selected+1);
document.onkeydown=e=>{if(e.target===selector)return;if(e.key==='ArrowLeft'||e.key==='ArrowRight')choose(selected+(e.key==='ArrowLeft'?-1:1));
if('1234'.includes(e.key)&&e.key.length===1){mode=modes[Number(e.key)-1];draw()}};
const front=data.findIndex(d=>d.anchor&&d.stats.some(s=>s.part==='front'));
choose(front>=0?front:data.findIndex(d=>d.anchor));
</script></html>"""
