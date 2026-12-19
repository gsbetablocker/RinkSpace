"""Native-clock polar samples of concentric material transitions. No update to the field."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import cameras, digest, frames, read, require
from .ptz_pixels import blocked, people
from rinkspace.session.ptz_experiment import save_arrays


LAYERS = ("center", "inner", "middle", "outer")
ANGLES = np.arange(48)*np.pi/24
DIRECTIONS = np.c_[np.cos(ANGLES), np.sin(ANGLES), ANGLES*0]
OFFSETS = np.array([.625, 1., 1., 1.])[:, None]*np.arange(-24, 25)


def houses(f):
    lookup = {p["label"]: p for p in f.paths.values() if p["kind"] == 1}
    names = sorted(p.rsplit(":", 1)[0] for p in lookup if p.endswith(":inner"))
    layout = []
    for name in names:
        paths = np.array([lookup[name+":"+suffix]["parameters"] for suffix in LAYERS])
        require(np.allclose(paths[:, :3], paths[0, :3]) and np.all(np.diff(paths[:, 3]) > 0),
                "expected ordered concentric contours")
        layout.append(np.r_[paths[0, :3], paths[:, 3]])
    return names, np.array(layout)


def inventory(c, f, layout):
    """Screen only by image size and visibility, independently of the observed residual."""
    chosen = defaultdict(set)
    n = len(c.pts)
    for j, q in enumerate(layout):
        ring = q[:3]+q[4]*DIRECTIONS[::3]
        out = c.project(f.core, np.repeat(np.arange(n), len(ring)), np.tile(ring, (n, 1)))
        uv = out["uv"].reshape(n, len(ring), 2)
        ok = ~out["status"].reshape(n, len(ring)).any(axis=1)
        extent = np.ptp(uv, axis=1)
        visible = ((uv >= 4) & (uv < [1916, 1076])).all(axis=2).sum(axis=1)
        for i in np.flatnonzero(ok & (extent[:, 0] > 160) & (extent[:, 1] > 20) & (visible >= 4)):
            chosen[i].add(j)
    return chosen


def project_radii(c, f, idx, q, cm):
    r = q[3:, None]+OFFSETS/cm
    require(r.min() > 0, "radial scan crosses centre")
    xyz = q[:3]+DIRECTIONS[None, :, None, :]*r[:, None, :, None]
    a = c.project(f.core, np.full(xyz.size//3, idx), xyz.reshape(-1, 3))
    uv = a["uv"].reshape(*xyz.shape[:3], 2)
    return uv.astype(np.float32), a["status"].reshape(xyz.shape[:3])


def collect(planes, boxes, uv, status):
    """Preserve the source samples as well as the reasons for discarding a scan."""
    shape = uv.shape[:3]
    valid = ((uv >= 3) & (uv < [1917, 1077])).all(axis=(2, 3)) & ~(status != 0).any(axis=2)
    hidden = blocked(uv.reshape(-1, 2), boxes).reshape(shape).any(axis=2)
    size = np.linalg.norm(uv[:, :, -1]-uv[:, :, 0], axis=2)
    flags = (~valid).astype(np.uint8) + 2*hidden.astype(np.uint8) + 4*(size < 10).astype(np.uint8)
    grid = uv.reshape(-1, shape[2], 2)
    signal = np.stack([cv2.remap(p, grid if k == 0 else (grid-.5)/2, None, cv2.INTER_LINEAR)
                       for k, p in enumerate(planes)], axis=-1)
    return signal.reshape(*shape, 3).astype(np.float16), flags, size


def extract(item):
    w, src, trial, dest = item
    key = dict(code=digest(Path(__file__)), audit=digest(src/"pixels.json"), trial=digest(trial/"scores.npz"))
    record, samples = dest/"material.json", dest/"material.npz"
    if record.exists() and samples.exists():
        info = read(record)
        if info["key"] == key and info["sha256"] == digest(samples):
            return info["count"]
    cv2.setNumThreads(1)
    c = cameras(w)[0]
    f = field(w)
    names, layout = houses(f)
    todo = inventory(c, f, layout)
    with np.load(trial/"scores.npz") as z:
        require(np.array_equal(c.pts, z["pts"]), "wrong exposure order")
        for idx, pid in z["tip_rows"][:, :2].astype(int):
            name = f.paths[f.keys[pid]]["label"].rsplit(":", 1)[0]
            todo[idx].add(names.index(name))
    boxes, mask_pts = people(w, c.pts)
    n = sum(map(len, todo.values()))
    data = np.empty((n, len(LAYERS), len(ANGLES), OFFSETS.shape[1], 3), np.float16)
    flags = np.empty(data.shape[:3], np.uint8)
    sizes = np.empty(data.shape[:3], np.float32)
    pairs = np.empty((n, 2), int)
    cursor = 0
    if todo:
        first = min(todo)
        for index, planes, _ in frames(w, c.pts[first:max(todo)+1]):
            i = first+index
            if i not in todo:
                continue
            for j in sorted(todo[i]):
                uv, status = project_radii(c, f, i, layout[j], w["metres"]*100)
                data[cursor], flags[cursor], sizes[cursor] = collect(planes, boxes[i]+w["hud"], uv, status)
                pairs[cursor] = i, j
                cursor += 1
    require(cursor == n, "missing exposure")
    save_arrays(samples, pairs=pairs, names=names, layout=layout, pts=c.pts, mask_pts=mask_pts,
                yuv=data, flags=flags, pixels=sizes, offsets_cm=OFFSETS, directions=DIRECTIONS)
    save_json(record, dict(key=key, sha256=digest(samples), count=n, source=w["source_sha256"], tb=w["tb"]))
    return n



READERS = ("q25", "half", "q75", "gradient", "narrow", "chroma")
# Physical progression from the innermost patch outward for this four-layer material.
SIGN = np.array([-1., 1., -1., 1.])


def crossing_positions(curves, sign, step, min_contrast):
    """Read one rising or falling transition, flag multiple peaks and retain missing values."""
    from scipy.ndimage import gaussian_filter1d
    y = gaussian_filter1d(curves.astype(np.float32), 1., axis=1)*np.asarray(sign)[:, None]
    low, high = y[:, :6], y[:, -6:]
    a, b = np.median(low, axis=1), np.median(high, axis=1)
    contrast = b-a
    ok = (contrast >= min_contrast) & (contrast <= 60)
    ok &= (np.ptp(low, axis=1) < 8) & (np.ptp(high, axis=1) < 8)
    n, width = y.shape
    out = np.full((n, 4), np.nan)
    ix = np.flatnonzero(ok)
    if not len(ix):
        return out
    z = (y[ix]-a[ix, None])/contrast[ix, None]
    # The half-level must have a unique rising crossing. Quarter levels must flank it.
    rising = (z[:, :-1] < .5) & (z[:, 1:] >= .5)
    valid = rising.sum(axis=1) == 1
    middle = rising.argmax(axis=1)
    valid &= (middle >= 6) & (middle < width-7)
    cols = np.arange(width-1)
    ii = np.arange(len(ix))
    for j, level in enumerate((.25, .5, .75)):
        hit = (z[:, :-1] < level) & (z[:, 1:] >= level)
        if j == 0:
            hit &= cols <= middle[:, None]
        elif j == 2:
            hit &= cols >= middle[:, None]
        # Several re-crossings of a quarter level make the width ambiguous.
        live = valid & (hit.sum(axis=1) == 1)
        pos = hit.argmax(axis=1)
        v = z[ii, pos]
        t = (level-v)/np.maximum(z[ii, pos+1]-v, 1e-8)
        out[ix[live], j] = ((pos+t-width//2)*step[ix])[live]
    derivative = np.gradient(z, axis=1)
    peak = derivative.argmax(axis=1)
    live = valid & (peak >= 4) & (peak < width-4)
    j = peak.clip(1, width-2)
    l, m, r = (derivative[ii, j+d] for d in (-1, 0, 1))
    centre = j+.5*(r-l)/np.maximum(2*m-l-r, 1e-8)
    position = (centre-width//2)*step[ix]
    live &= (abs(centre-middle) <= width*.2)
    out[ix[live], 3] = position[live]
    return out


def readers(signal, flags):
    """Read raw level, derivative, narrower window and the higher-contrast chroma component."""
    shape = flags.shape
    k = np.broadcast_to(np.arange(len(LAYERS))[None, :, None], shape)
    use = flags == 0
    subset = signal[use].astype(np.float32)
    out = np.full((*shape, len(READERS)), np.nan, dtype=np.float32)
    if not len(subset):
        return out
    sign, step = SIGN[k[use]], OFFSETS[k[use], 25]
    level = crossing_positions(subset[:, :, 0], sign, step, 7.)
    narrow = crossing_positions(subset[:, 6:-6, 0], sign, step, 7.)[:, 1]
    chroma = subset[:, :, 1:]
    change = np.median(chroma[:, -6:], axis=1)-np.median(chroma[:, :6], axis=1)
    channel = abs(change).argmax(axis=1)
    ids = np.arange(len(channel))
    color = crossing_positions(chroma[ids, :, channel], np.sign(change[ids, channel]), step, 6.)[:, 1]
    out[use] = np.c_[level, narrow, color]
    return out


def fit_diameters(shifts, radius, directions):
    """Opposite radii give centre projections; a displaced centre shortens the chord."""
    import warnings
    half = len(directions)//2
    u = directions[:half, :2]
    left, right = shifts[:, :half], shifts[:, half:]
    delta, mean = .5*(left-right), radius[:, None]+.5*(left+right)
    ok = np.isfinite(delta)
    obs = np.where(ok, delta, 0.)
    w = ok.astype(float)
    support = ok.sum(axis=1)
    centre = np.zeros((len(shifts), 2))
    for _ in range(3):
        h = np.einsum("ni,ij,ik->njk", w, u, u)
        eigen = np.linalg.eigvalsh(h)
        good = (support >= 5) & (eigen[:, 0] >= .10*np.maximum(w.sum(axis=1), 1.))
        rhs = (w*obs)@u
        centre[good] = np.linalg.solve(h[good], rhs[good, :, None])[..., 0]
        fit = centre@u.T
        err = abs(fit-obs)
        w = ok*np.minimum(1., 1.25/np.maximum(err, 1e-8))
    r = np.sqrt(mean**2+np.sum(centre**2, axis=1)[:, None]-fit**2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        offset = np.nanmedian(r, axis=1)-radius
        deviation = np.nanmedian(np.where(ok, err, np.nan), axis=1)
    result = np.c_[centre, offset, deviation]
    result[~good] = np.nan
    return result, support


def match_source(src, f, names, pairs, layout, rays, cm):
    """Compare existing eligible UV measurements to the nearest azimuth on their own contour."""
    with np.load(src/"ice.npz") as g, np.load(src/"rows.npz") as z, np.load(src/"pixels.npz") as pix:
        labels = [p["label"] for p in f.paths.values()]
        ring_id = {labels.index(q+":"+layer):(j, k) for j, q in enumerate(names) for k, layer in enumerate(LAYERS)}
        ice = g["index"]
        ids = z["path"][ice]
        use = np.flatnonzero(np.isin(ids, list(ring_id)) & np.isfinite(g["xy"]).all(axis=1))
        rows = ice[use]
        xy = g["xy"][use]
        mats, mat = z["material"], z["mat"][rows]
        frame, hint = z["frame"][rows], pix["support"][rows]
        table = np.full((len(pix["pts"]), len(names)), -1, int)
    table[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
    lookup = np.full((len(labels), 2), -1, int)
    for pid, pair in ring_id.items():
        lookup[pid] = pair
    house, layer = lookup[ids[use]].T
    local = xy-layout[house, :2]
    theta = np.arctan2(local[:, 1], local[:, 0])
    angle = np.rint(theta*len(ANGLES)/(2*np.pi)).astype(int)%len(ANGLES)
    radius = (np.linalg.norm(local, axis=1)-layout[house, 3+layer])*cm
    index = table[frame, house]
    valid = index >= 0
    samples = np.full((len(index), len(READERS)), np.nan)
    samples[valid] = rays[index[valid], layer[valid], angle[valid]]
    return dict(rows=rows, mats=mats, mat=mat, frame=frame, hint=hint, radius=radius, samples=samples,
                group=index, layer=layer, angle=angle, house=house)


def measure(item):
    w, src, _, dest = item
    extract(item)
    key = digest(dest/"material.json")
    done = dest/"edges.json"
    if done.is_file():
        old = read(done)
        if (old["key"] == key and old.get("fit_layers") == list(LAYERS[1:]) and
                all((dest/k).exists() and digest(dest/k) == v for k, v in old["hashes"].items())):
            return "cached"
    with np.load(dest/"material.npz") as z:
        pairs, layout, names = z["pairs"], z["layout"], z["names"]
        flags, values = z["flags"], z["yuv"]
    n = len(pairs)
    rays = np.empty((*flags.shape, len(READERS)), np.float32)
    for start in range(0, n, 80):
        sl = slice(start, start+80)
        rays[sl] = readers(values[sl], flags[sl])
    cm = w["metres"]*100
    radius = layout[pairs[:, 1], 3:]*cm
    fitted = np.full((n, len(LAYERS), len(READERS), 4), np.nan)
    support = np.zeros(fitted.shape[:3], int)
    for j in range(len(READERS)):
        rr, ss = fit_diameters(rays[:, 1:, :, j].reshape(-1, len(ANGLES)), radius[:,1:].ravel(), DIRECTIONS)
        fitted[:, 1:, j] = rr.reshape(n, len(LAYERS)-1, 4)
        support[:, 1:, j] = ss.reshape(n, len(LAYERS)-1)
    save_arrays(dest/"edges.npz", pairs=pairs, labels=names, layers=LAYERS, readers=READERS,
                fits=fitted, support=support, rays=rays)
    save_arrays(dest/"matches.npz", **match_source(src, field(w), names, pairs, layout, rays, cm))
    save_json(done, dict(key=key, fit_layers=LAYERS[1:], observations=n,
                         hashes={k:digest(dest/k) for k in ("edges.npz", "matches.npz")}))
    return n, int(np.isfinite(fitted[:, :, 1, 0]).sum())
