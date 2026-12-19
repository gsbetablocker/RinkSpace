"""Local image constraints for a joint house position and continuous PTZ replay."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse

from ..review import ptz_house_aperture as ap, ptz_house_edges as edges, ptz_house_review as review
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, frames, read, require
from ..review.ptz_report import csv_file
from ..storage import AssetStore
from . import ptz_house_fit as house, ptz_opening_fit as opening

FAMILIES = ("opening", "red", "blue_in", "blue_out")


def paths(v, g):
    lookup = {p["label"]:i for i, p in enumerate(g.paths.values())}
    return [lookup[v.settings["house"]+":"+s] for s in ap.BODY]


def curves(v, g, c, idx):
    g.core.motion_projection_threads = 1
    ans = {j:np.array([ap.conic(row) for row in u]) for j, u in ap.projected(g, c, idx, paths(v, g))}
    require(len(ans) == len(idx), "lost projected marks")
    return np.array([ans[j] for j in idx])


def trial(v, root):
    return house.load_trial(v, root/"parameters"/(v.name+".npz"))


def native(v, c, idx):
    masks = edges.mask_data(v)
    take = np.isin(np.arange(len(c.pts)), idx)
    for first, last in edges.intervals(take):
        for i, planes, gate in frames(v.w, c.pts[first:last]):
            j = i+first
            if take[j]:
                yield j, planes[0], edges.occlusions(v, c, masks, j, gate)


def vertical_samples(v, parent, tips):
    """Restore the checked central cuts and separately read the inner and outer blue boundaries."""
    z, guard = ap.checked(v, v.out/"aperture")
    g, c = trial(v, parent/"control")
    g.core.motion_projection_threads = 1
    ids = paths(v, g)
    idx = tips["frame"]
    pos = np.searchsorted(z["clock"], idx)
    require(np.array_equal(z["clock"][pos], idx) and np.array_equal(z["pts"][pos], tips["pts"]),
            "different central measurements")
    x = z["cols"][pos]
    y = np.full((len(idx), 4, x.shape[1]), np.nan)
    for j, image, boxes in native(v, c, idx):
        if boxes is None:
            continue
        i = np.searchsorted(idx, j)
        q = edges.measure(g, c, j, ids[::-1], x[i], image, boxes)
        good = guard["use"][pos[i]]
        blue = good & q["pair"][:, [0, 7]].all(1) & (q["support"][:, [0, 1, 6, 7]] >= 4).all(1)
        for k in range(4):
            if k < 2:
                y[i, k, good] = z["reads"][pos[i], good, 2*k:2*k+2, 0].mean(1)
            else:
                y[i, k, blue] = q["peak"][:, [3-k, k+4]].mean(1)[blue]
    return dict(idx=idx, pts=c.pts[idx], x=x, y=y)


def midpoint(samples, projections):
    """Signed observed minus expected y at the SAME native x, including projected shear."""
    cx, cy, a, b, k = projections.transpose(2, 0, 1)[:, :, :, None]
    err = samples["y"]-cy-k*(samples["x"][:, None]-cx)/a
    n = np.isfinite(err).sum(2)
    valid = n >= 3
    result = np.full(n.shape, np.nan)
    result[valid] = np.nanmedian(err[valid], axis=1)
    return result

def bands(idx, before, after, size=16):
    """Overlapping windows. A missing measurement is never assigned a zero residual."""
    idx = np.asarray(idx, int)
    for start in sorted({int(j//(size//2)*(size//2)-i) for j in idx for i in (0, size//2)}):
        if start < 0:
            continue
        mask = (idx >= start) & (idx < start+size) & np.isfinite(before) & np.isfinite(after)
        if mask.sum() < 5:
            continue
        growth = np.median(abs(after[mask])-abs(before[mask]))
        yield start, mask, float(growth)


def readback(v, g, c, extra):
    s, caps = extra
    result = {}
    if s is not None:
        vals = midpoint(s, curves(v, g, c, s["idx"]))
        for i, name in enumerate(FAMILIES):
            result[name] = s["idx"], vals[:, i]
    if caps is not None:
        keep, dx, _ = cap_targets(caps)
        pred = cap_projection(v, g, c, caps)
        result["cap"] = caps["idx"][keep], (dx+caps["base"][:, 0]-pred[:, 0])[keep]
    return result


def windows(before, after):
    for k, (idx, y) in before.items():
        for start, mask, growth in bands(idx, y, after[k][1]):
            yield k, start, mask, growth


def affected(before, after):
    return {(k, start) for k, start, _, growth in windows(before, after)
            if k != "opening" and growth > (2. if k == "cap" else .50)}


def sensitivity(v, g, t, B, extra, targets):
    """Hold the shared position fixed while testing the remaining local camera freedom."""
    vertical = {k for k, _ in targets if k != "cap"}
    if vertical:
        J, y, _, _ = chord_design(v, g, t, extra[0], B)
        return J[:, :B.shape[1]], y, (900., 450., 1600.)
    J, y, _ = cap_design(v, g, t, extra[1], B)
    return J[:, :B.shape[1]], y, (180., 45., 12.)


def anchors(v, c, starts):
    """Keep the actual observations, including the sparse vertical panel edges, at their stations."""
    result = []
    for layer, sc, packet, station in house.packets(v, field(v.w), c):
        sc.core.motion_projection_threads = 1
        classes = np.array(["house" if p["label"].partition(":")[0] == v.settings["house"] else
                            "ice" if p["layer"] == "ice" else "print" if p["kind"] == 8 else "board"
                            for p in sc.paths.values()])
        where = np.isin(packet["frame"], [i for j in starts for i in range(j, j+16)])
        where &= classes[packet["path"]] != "house"
        if not where.any():
            continue
        raw = {k:packet[k][where] for k in ("frame", "path", "weight", "keep", "uv", "fixed", "station",
                                            "row", "radius")}
        family = classes[raw["path"]]
        pts, tangent, _ = house.support(sc, raw, station[where], v.settings["house"])
        base = review.support_error(c, sc, raw, pts, tangent)
        p = c.project(sc.core, raw["frame"], pts, jac=True)
        tau = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
        vert = (abs(tau[:, 1]) > abs(tau[:, 0])) | raw["fixed"]
        selections = []
        for start in sorted(starts):
            span = (raw["frame"] >= start) & (raw["frame"] < start+16)
            for tag in ("board", "print", "ice", "panel_x"):
                pick = (family != "ice") & vert if tag == "panel_x" else family == tag
                ids = np.flatnonzero(span & pick)
                if len(ids) >= 16:
                    selections.append((start, tag, ids))
        result.append((layer, sc, raw, pts, tangent, base, selections, np.flatnonzero(where)))
    return result


def assess(v, camera, support):
    rows = []
    for layer, sc, raw, pts, tangent, base, selections, _ in support:
        after = review.support_error(camera, sc, raw, pts, tangent)
        for start, tag, ids in selections:
            stats = np.percentile(np.c_[base[ids], after[ids]], [50, 95], axis=0)
            rows.append(dict(name=v.name, layer=layer, start=start, end=start+15, group=tag,
                             n=len(ids), p50=stats[0, 0], new50=stats[0, 1],
                             p95=stats[1, 0], new95=stats[1, 1]))
    return rows


def collateral(rows, reference):
    return max([0.] + [new["new"+q]-max(old["new"+q], old["p"+q])
                       for old, new in zip(reference, rows, strict=True) for q in ("50", "95")])


def cache_vertical(v, parent, tips, out):
    filename = out/(v.name+"_columns.npz")
    key = dict(method=source_key(vertical_samples, native, paths), readings=digest(parent/(v.name+"_cuts.npz")),
               control=digest(parent/"control"/"parameters"/(v.name+".npz")),
               guard=digest(v.out/"aperture"/(v.name+"_guard.npz")))
    if not filename.exists():
        house.save(filename, **key, **vertical_samples(v, parent, tips))
    else:
        ap.checked(v, v.out/"aperture")
    data = opening.arrays(filename)
    require(all(str(data[k]) == h for k, h in key.items())
            and np.array_equal(data["pts"], v.camera().pts[data["idx"]]), "different column samples")
    return data

def cap_targets(data):
    """Use the measured position only when shrinking the window and removing contrast slopes agree."""
    p = data["fits"]
    best, small, uniform = p[:, :, :, 0].mean(2).T
    ix, radius = data["idx"], data["base"][:, 2]
    tol = np.maximum(2., .008*radius)
    valid = ((data["status"] == 3) & (p[:, 2, :, -1] == 1.).all(1)
             & (abs(best-small) <= tol) & (abs(best-uniform) <= 1.5*tol)
             & (np.abs(p[:, 0, 1, 0]-p[:, 0, 0, 0]) < .07*radius))
    # A column pair from an isolated exposure cannot establish the sign of a correction.
    keep = np.zeros(len(ix), bool)
    for n in np.flatnonzero(valid):
        near = valid & (abs(ix-ix[n]) <= 6)
        keep[n] = near.sum() >= 4 and abs(best[n]-np.median(best[near])) <= 1.5*tol[n]
    sigma = np.maximum(2.5, .010*radius)
    # Use the less flexible model when its contrast gradient variant hits a bound.
    clipped = (np.abs(p[:, 0, :, 6:8]) >= np.array([21.9, 5.99])).any((1, 2))
    return keep, np.where(clipped, uniform, best), sigma


def cap_projection(v, g, c, data):
    g.core.motion_projection_threads = 1
    curves = [ap.conic(row[0]) for _, row in ap.projected(g, c, data["idx"], paths(v, g)[-1:])]
    require(len(curves) == len(data["idx"]) and all(q is not None for q in curves),
            "missing outer contour")
    return np.asarray(curves).reshape(-1, 5)


def cap_design(v, g, c, data, B):
    """Eliminate horizontal half-width, as the inferred ends can be displaced toward the center."""
    keep, dx, sigma = cap_targets(data)
    if not keep.any():
        return None
    q = data["base"]
    tips = dict(frame=data["idx"], use=keep, sigma=np.ones(len(keep)),
                inferred=q[:, :1]+dx[:, None]+q[:, 2:3]*np.array([-1., 1.]))
    J, y = opening.horizontal_rows(v, g, c, B, paths(v, g)[-1], tips)
    return .5*(J[::2]+J[1::2]), y.reshape(-1, 2).mean(1), sigma[keep]

def equations(v, block, samples, caps):
    """Add the same evidence for shared position and the local PTZ, in the original normal coordinates."""
    if samples is None and caps is None:
        return block
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    B = house.basis(c, v.settings["step_seconds"])
    factors = []
    if samples is not None and np.isfinite(samples["y"][:, 1:]).sum(2).max() >= 3:
        J, y, row, _ = chord_design(v, g, c, samples, B)
        # Correlated colors should contribute at most one extra y residual per exposure.
        w = 1./np.sqrt(np.bincount(row)[row])
        factors.append((sparse.diags(w)@J, w*y))
    if caps is not None:
        result = cap_design(v, g, c, caps, B)
        if result is not None:
            J, y, sigma = result
            factors.append((sparse.diags(1./sigma)@J, y/sigma))
    return opening.add_information(block, factors, np.zeros(B.shape[1]+7))


def collect(views, ref, pool):
    """Use identical verified openings, tip addresses, material ledgers and original PTS."""
    parent = ref/"opening_joint"
    prior = parent/"separation"
    out = prior/"local"
    for d in (parent, parent/"control", prior):
        meta = read(d/"summary.json")
        require(meta["held_out"] == 0 and all(digest(d/k) == sha for k, sha in meta["hashes"].items()),
                "different parent report")
    require(read(prior/"summary.json")["trials"]["control"] == digest(parent/"control"/"summary.json"),
            "different position reference")
    meta, index = read(parent/"summary.json"), read(parent/"inputs.json")
    require(meta["inputs"] == digest(parent/"inputs.json")
            and index["implementation"] == digest(Path(opening.__file__))
            and index["verified"] == digest(ref/"aperture"/"summary.json")
            and index["normals"] == {v.name:digest(house.normal_file(v)) for v in views},
            "changed observations or normals")
    manifest = read(parent/"control"/"fit.json")
    require(all(digest(parent/"control"/"parameters"/(v.name+".npz")) == manifest["shots"][v.name]["sha256"]
                for v in views), "changed reference cameras")
    bank = opening.inputs(views, ref)
    active = {v.name:(v, opening.packet(bank, i)) for i, v in enumerate(views) if (bank["shot_id"] == i).any()}
    vertical = defaultdict(list)
    for row in opening.calibrate([r for v, data in active.values() for r in opening.vertical(v, data)]):
        vertical[row["name"]].append(row)
    evidence = {}
    for name, (v, data) in active.items():
        path = parent/(name+"_cuts.npz")
        require(digest(path) == meta["horizontal"][name], "changed original tips")
        tips = opening.arrays(path)
        require(np.array_equal(tips["pts"], [r["pts"] for r in vertical[name]])
                and np.array_equal(tips["pts"], v.camera().pts[tips["frame"]]), "changed tip clock")
        evidence[name] = data, vertical[name], tips
    def acquire(v):
        cols = cache_vertical(v, parent, evidence[v.name][2], out) if v.name in evidence else None
        caps = cache_caps(v, out) if v.mount == "end" else None
        return cols, caps
    extra = dict(zip((v.name for v in views), pool.map(acquire, views), strict=True))
    return evidence, extra


def solve(views, ref, pool, evidence, extra):
    def build(v):
        return equations(v, house.equations(v), *extra[v.name])
    blocks = list(pool.map(build, views))
    initial = read(ref/"fit.json")["delta_cm"]
    result = opening.merged(views, blocks, evidence, initial, pool, scope="fixed")
    require(np.all(result[0][3:] == 0), "changed radius")
    return result


def source_key(*functions):
    import hashlib
    import inspect
    return hashlib.sha256("".join(map(inspect.getsource, functions)).encode()).hexdigest()

def midpoint_weights(trace, x):
    """Derivative of the conic chord midpoint at a fixed image column, including shear."""
    cx, cy, a, b, k = ap.conic(trace)
    u = (trace[:, 0]-cx)/a
    w = (trace[:, 1]-cy-k*u)/b
    normal = np.c_[(u-w*k/b)/a, w/b]
    dx, dy = normal.T
    M = np.c_[dx, dy, u*dx, w*dy, u*dy]
    h = (x-cx)/a
    return (np.array([-k/a, 1., -k*h/a, 0., h])@np.linalg.pinv(M))[:, None]*normal


def chord_design(v, g, c, samples, B):
    """One derivative per independent exposure and color, irrespective of the number of columns."""
    idx = samples["idx"]
    shape = curves(v, g, c, idx)
    residual = midpoint(samples, shape)
    # The central opening has its own calibrated factors. Do not tie its brightness to the paint.
    rows, cols = np.where(np.isfinite(residual[:, 1:]))
    cols = cols+1
    count = 48
    xyz = np.stack([g.exact(g.keys[pid], np.arange(count)/count) for pid in paths(v, g)])[cols]
    frame = np.repeat(idx[rows], count)
    q, t, ctrl, world, _ = house.response(c, g, frame, xyz.reshape(-1, 3), np.ones(len(frame)), v.w["metres"])
    design = house.local_design(c, np.repeat(t, 2), ctrl.reshape(-1, 3), B)
    J = sparse.hstack([design, world.reshape(-1, 3), sparse.csr_matrix((len(frame)*2, 4))], format="csr")
    weights = []
    for i, h, trace in zip(rows, cols, q.reshape(-1, count, 2), strict=True):
        x = samples["x"][i]
        cx, cy, a, b, k = shape[i, h]
        err = samples["y"][i, h]-cy-k*(x-cx)/a
        keep = np.argsort(err)[:np.isfinite(err).sum()]
        lo = (len(keep)-1)//2
        x0 = x[keep[lo:len(keep)//2+1]].mean()
        weights.append(midpoint_weights(trace, x0))
    W = sparse.bsr_matrix((np.array(weights).reshape(-1, 1, count*2), np.arange(len(rows)),
                           np.arange(len(rows)+1)), shape=(len(rows), len(frame)*2))
    return (W@J).tocsr(), residual[rows, cols], rows, cols


def camera_metric(v, block):
    opts = v.settings["options"][v.mount]
    A, R, C = block["H"]
    H = (1.+opts["anchor"])*A+opts["local"]*R+opts["strength"]*C
    n = block["P"].shape[0]
    return (H[:n, :n]+opts["smooth"]*block["P"]+sparse.eye(n)*.01).tocsc()


def move(c, B, x):
    shift = (B@x).reshape(-1, 3)
    t = c.first+np.arange(len(c.ctrl))*c.dt
    reach = 2*c.dt+.5*abs(c.rig[37])
    shift[(t < c.time[0]-reach) | (t > c.time[-1]+reach)] = 0.
    return replace(c, ctrl=c.ctrl+shift)

def cap_fit(image, boxes, curve, side, extent=.20, *, gradient=True):
    """Fit just one outer cap. Positive displacement is to the right in the original image."""
    from scipy.optimize import least_squares
    from scipy.special import ndtr
    cx, cy, a, b, k = curve
    end_x, end_y = cx+side*a, cy+side*k
    span = extent*a
    height = 1.45*b+abs(k)*extent+3.
    if (end_x-span < 1 or end_x+span > image.shape[1]-2 or
            end_y-height < 1 or end_y+height > image.shape[0]-2 or boxes is None):
        return None
    if edges.footprint(np.array([[end_x, end_y]]), np.array([span+2., height+2.]), boxes)[0]:
        return None
    x = np.arange(int(np.ceil(end_x-span)), int(end_x+span)+1, max(1, int(span/27)))
    y = np.arange(int(np.ceil(end_y-height)), int(end_y+height)+1, max(1, int(b/13)))
    data = image[y, x[:, None]].astype(float)
    if data.min() < 105. or data.max() >= 244.:
        return None
    u = side*(x[:, None]-end_x)/a
    v = (y-end_y-k*side*u)/b
    # Integrate the Gaussian over a truncated disk in the native pixel grid.
    # Midpoint quadrature steps <= 1/3 of the minimum horizontal blur.
    step = max(.35, a*.003)
    dist = (np.arange(int(.56*a/step))+.5)*step
    h = b*np.sqrt(1.-(1.-dist[:, None]/a)**2)
    mid = end_y-k*side*dist[:, None]/a-y
    inv = 1./np.sqrt(2.*np.pi)
    low, high = np.percentile(data, [10, 80])
    if high-low < 3.:
        return None
    # Outward and vertical shifts, relative height, blurs, background and contrast planes.
    lo = np.array([-.12*a, -10., .76, max(1.1, .01*a), .65, 105., -18., -10., 2., -22., -6.])
    hi = np.array([.12*a, 10., 1.24, .075*a, min(.62*b, 9.), 244., 18., 10., 65., 22., 6.])
    if not gradient:
        lo[9:], hi[9:] = -1.e-6, 1.e-6
    reg = np.diag([0., 0., 14., 0., 0., 0., .25, .35, 0., .35, .65])
    init = np.clip([0., 0., 1., .025*a, 1.8, high, 0., 0., high-low, 0., 0.], lo, hi)

    def evaluate(p, jac=False):
        dx = (a*u-p[0]+dist)/p[3]
        weight = (step*inv/p[3])*np.exp(-.5*dx*dx)
        top, bot = (mid+p[1]+h*p[2])/p[4], (mid+p[1]-h*p[2])/p[4]
        chord = ndtr(top)-ndtr(bot)
        ink = weight@chord
        amp = p[8]+p[9]*u+p[10]*v
        if not jac:
            return np.r_[(p[5]+p[6]*u+p[7]*v-amp*ink-data).ravel(), reg@(p-init)]
        gt, gb = [np.exp(-.5*q*q)*(inv/p[4]) for q in (top, bot)]
        partial = [(weight*dx/p[3])@chord, weight@(gt-gb), weight@((gt+gb)*h),
                   (weight*(dx*dx-1.)/p[3])@chord, weight@(bot*gb-top*gt)]
        jacob = np.stack([*(-amp*t for t in partial), np.ones_like(ink), np.broadcast_to(u, ink.shape),
                          v, -ink, -u*ink, -v*ink], axis=-1)
        return np.vstack((jacob.reshape(-1, len(p)), reg))

    fit = least_squares(evaluate, init, jac=lambda p:evaluate(p, True), bounds=(lo, hi),
                        loss="soft_l1", f_scale=1.2, x_scale="jac", max_nfev=30, ftol=1.e-5)
    mad = np.median(abs(fit.fun[:data.size]))
    p = fit.x
    ok = fit.success and p[8] > 5. and mad < .21*p[8] and abs(p[0]) < .10*a and p[4] < hi[4]-.01
    return np.r_[side*p[0], p[1:5], p[8:11], mad, float(ok)]

def cap_sources(v):
    """Screen all exposures, including ones the earlier band detector missed."""
    from ..review.ptz_ring_check import mirror_read
    c = v.camera()
    g = field(v.w)
    g.core.motion_projection_threads = 1
    selected = {}
    for j, (trace,) in ap.projected(g, c, np.arange(len(c.pts)), paths(v, g)[-1:]):
        if (trace.min(0) < [1., 1.]).any() or (trace.max(0) > [1918., 1078.]).any():
            continue
        curve = ap.conic(trace)
        if curve is None:
            continue
        cx, cy, a, b, k = curve
        if (a >= 125. and b >= 6. and b/a <= v.settings["edge_control"]["max_aspect"]
                and cx-1.20*a >= 1 and cx+1.20*a <= 1918):
            selected[j] = curve
    idx = np.array(list(selected), int)
    fits = np.full((len(idx), 3, 2, 10), np.nan)
    status = np.zeros(len(idx), np.int8)
    mirror = np.full((len(idx), 2), np.nan)
    for j, image, boxes in native(v, c, idx):
        i = np.searchsorted(idx, j)
        q = selected[j]
        cx, cy, a, b, k = q
        if boxes is None:
            continue
        status[i] = 1
        xy = np.array([[cx-a, cy-k], [cx+a, cy+k]])
        extent = np.array([.20*a+2., 1.45*b+abs(k)*.2+5.])
        if edges.footprint(xy, extent, boxes).any():
            continue
        status[i] = 2
        for row, (width, grad) in enumerate(((.20, True), (.14, True), (.20, False))):
            for col, side in enumerate((-1, 1)):
                result = cap_fit(image, boxes, q, side, width, gradient=grad)
                if result is not None:
                    fits[i, row, col] = result
        # Legacy estimate is a comparator only. Flag its wider mask separately.
        width = int(min(.153*a, 86))*2
        mv, _ = mirror_read(image, np.r_[np.zeros(7), q])
        wide = np.array([width+2., 1.3*b+abs(k)*width/a+2.])
        clear = not edges.footprint(xy, wide, boxes).any()
        mirror[i] = np.nan if mv is None else mv, float(clear)
        if (fits[i, :2, :, -1] == 1.).all():
            status[i] = 3
    return dict(idx=idx, pts=c.pts[idx], base=np.array(list(selected.values())).reshape(-1, 5),
                status=status, fits=fits, mirror=mirror)


def cache_caps(v, out):
    from ..review.ptz_ring_check import mirror_read
    path = out/(v.name+"_caps.npz")
    key = dict(method=source_key(native, paths, cap_sources, cap_fit, mirror_read, edges.occlusions),
               camera=v.camera_sha, mask=v.w["mask_sha256"], source=v.w["source_sha256"],
               aspect=v.settings["edge_control"]["max_aspect"], mark=v.settings["house"])
    if not path.exists():
        house.save(path, **key, **cap_sources(v))
    data = opening.arrays(path)
    require(all(str(data[k]) == str(h) for k, h in key.items())
            and np.array_equal(data["pts"], v.camera().pts[data["idx"]]), "different cap inputs")
    return data


def constraints(v, c, t, delta, B, support):
    """Linearize all layers at the guarded solution. Local constraints use original row indices."""
    local = {layer:(selections, where) for layer, *_, selections, where in support}
    def sources():
        files = house.packets(v, field(v.w), c)
        for (layer, *_), rows in zip(files, house.guard_rows(v, c, delta, B, trial=t), strict=True):
            yield layer, rows
        if not v.automatic:
            revised = opening.arrays(edges.edge_file(v))
            if "row" in revised:
                for rows in house.guard_rows(v, c, delta, B, trial=t, revised=revised):
                    yield "revised", rows

    for layer, (L, e, old, names) in sources():
        for group in (-1, 0, 1, 2, 3):
            ids = np.arange(len(e)) if group < 0 else np.flatnonzero(names == group)
            if len(ids) < 16 or (layer == "revised" and group != 0):
                continue
            for p in ((.5, .95) if group == 0 else (.95,)):
                level = np.quantile(old[ids], p)
                yield L[ids], e[ids], level-.021, p, .11, 1.e-7
        if layer in local:
            selections, where = local[layer]
            for _, tag, ix in selections:
                ids = where[ix]
                for p in (.5, .95):
                    level = max(np.quantile(old[ids], p), np.quantile(abs(e[ids]), p))
                    yield L[ids], e[ids], level+.22, p, .17, 2.e-6


def constrained_steps(metric, J, y, weight, limits, passes=14):
    """Minimize displacement in the full image metric with soft quantile inequalities in the dual."""
    from scipy.sparse.linalg import splu
    from scipy.special import expit
    from .ptz_limits import qp

    solver = splu((metric+weight*(J.T@J)).tocsc())
    free = solver.solve(weight*(J.T@y))
    x = np.zeros(len(free))
    for i in range(passes):
        slopes, cost, slack = [], [], []
        for L, z, bound, p, blur, soft in limits:
            err = z-L@x
            mag = abs(err)
            level = np.quantile(mag, p)
            if level < bound-1.5:
                continue
            w = expit((mag-level)/blur)
            mass = w*(1.-w)
            slopes.append(L.T@(-np.sign(err)*mass/max(mass.sum(), 1.e-8)))
            cost.append(level-bound)
            slack.append(soft)
        target = free
        if slopes:
            M = np.asarray(slopes)
            U = solver.solve(M.T.copy(order="F"))
            Q = M@U+np.diag(slack)
            h = np.asarray(cost)+M@(free-x)
            dual = qp(sparse.triu(sparse.csc_matrix((Q+Q.T)*.5)), -h,
                      -sparse.eye(len(h), format="csc"), np.zeros(len(h)))
            target = free-U@dual
        x = x+(.56 if i < 6 else .28)*(target-x)
        if i in (6, passes-1):
            yield x


def select(v, delta, block, extra):
    t, mode = opening.solve_camera(v, delta, block)
    if extra[0] is None and (extra[1] is None or not len(extra[1]["idx"])):
        return (t, mode), [], []
    f, c = field(v.w), v.camera()
    g = house.translated(f, v.settings["house"], delta, v.w["metres"])
    before = readback(v, f, c, extra)
    first = readback(v, g, t, extra)
    targets = affected(before, first)
    if not targets:
        return (t, mode), [], []
    B = house.basis(c, v.settings["step_seconds"])
    J, y, weights = sensitivity(v, g, t, B, extra, targets)
    support = anchors(v, c, {j for _, j in targets})
    initial = assess(v, t, support)
    limits = list(constraints(v, c, t, delta, B, support))
    metric = camera_metric(v, block)

    def loss(values):
        growth = []
        for k, j, _, d in windows(before, values):
            if (k, j) in targets:
                growth.append(max(0., d))
        return max(growth)+np.mean(growth)

    def motion(cam):
        m = review.movement(v, f, c, cam)
        return np.array([np.nanpercentile(m[k], 95) for k in ("flow", "mid")])

    original, _ = review.grouped(v, c, t, delta, detail=False)
    bound = np.maximum(0., house.increases(original))
    prior_motion = motion(t)
    costs = [dict(name=v.name, mode=mode, targets=len(targets), loss=loss(first), collateral=0.,
                  flow=prior_motion[0], mid=prior_motion[1], eligible=True)]
    best = 0
    answer, material = (t, mode), initial
    for weight in weights:
        for i, x in enumerate(constrained_steps(metric, J, y, weight, limits)):
            cam = move(t, B, x)
            label = "window_"+str(int(weight))+"_"+str(i)
            after = readback(v, g, cam, extra)
            rows = assess(v, cam, support)
            growth = collateral(rows, initial)
            score = loss(after)
            groups, _ = review.grouped(v, c, cam, delta, detail=False)
            peak = np.max(house.increases(groups)-bound, initial=0.)
            mv = motion(cam)
            ok = bool(peak < .001 and growth <= .35 and (mv <= prior_motion+[.02, .005]).all()
                      and not (affected(before, after)-targets))
            costs.append(dict(name=v.name, mode=label, targets=len(targets), loss=score,
                              collateral=growth, peak=peak, flow=mv[0], mid=mv[1], eligible=ok))
            if ok and score < costs[best]["loss"]:
                best = len(costs)-1
                answer, material = (cam, label), rows
        if best:
            break
    for i, row in enumerate(costs):
        row["chosen"] = i == best
    for a, z in zip(initial, material, strict=True):
        z.update(initial50=a["new50"], initial95=a["new95"], pts=c.pts[z["start"]])
    return answer, costs, material


def audit(v, extra, root):
    """Paired native source checks. Failed, obscured and ambiguous ends remain in the ledger."""
    s, caps = extra
    if s is None and (caps is None or not len(caps["idx"])):
        return (), (), ()
    models = [(field(v.w), v.camera()), trial(v, root.parent.parent/"control"), trial(v, root/"joint")]
    c = models[0][1]
    before, first, last = [readback(v, g, cam, extra) for g, cam in models]
    rows, report, across = [], [], []
    if s is not None:
        for k, name in enumerate(FAMILIES):
            for i, j in enumerate(s["idx"]):
                rows.append(dict(name=v.name, mount=v.mount, frame=j, pts=c.pts[j], family=name,
                                 n=int(np.isfinite(s["y"][i, k]).sum()),
                                 base=before[name][1][i], control=first[name][1][i], joint=last[name][1][i]))
    if caps is not None and len(caps["idx"]):
        keep, dx, sigma = cap_targets(caps)
        f = caps["fits"]
        shifts = [cap_projection(v, g, cam, caps)[:, 0]-caps["base"][:, 0] for g, cam in models[1:]]
        for i, j in enumerate(caps["idx"]):
            across.append(dict(name=v.name, frame=j, pts=c.pts[j], status=caps["status"][i],
                               rx=caps["base"][i, 2], ry=caps["base"][i, 3], use=int(keep[i]), sigma=sigma[i],
                               left=f[i, 0, 0, 0], right=f[i, 0, 1, 0], contrast_l=f[i, 0, 0, 5],
                               contrast_r=f[i, 0, 1, 5], gradient=f[i, 0, :, 0].mean(),
                               trim=f[i, 1, :, 0].mean(), uniform=f[i, 2, :, 0].mean(),
                               mirror=caps["mirror"][i, 0], clear=caps["mirror"][i, 1], base=dx[i],
                               control_shift=shifts[0][i], joint_shift=shifts[1][i],
                               control=dx[i]-shifts[0][i], joint=dx[i]-shifts[1][i]))
    for k, start, mask, growth in windows(before, last):
        pick = before[k][0][mask]
        old = before[k][1][mask]
        a, b = first[k][1][mask], last[k][1][mask]
        report.append(dict(name=v.name, family=k, start=start, first=c.pts[pick[0]], last=c.pts[pick[-1]],
                           n=len(pick), old=np.median(abs(old)), control=np.median(abs(a)),
                           joint=np.median(abs(b)), first_growth=np.median(abs(a)-abs(old)), growth=growth))
    return rows, across, report


def opening_scores(v, entry, out):
    from ..review.ptz_geometry import residuals
    data, table, tips = entry
    records = []
    for mode, (g, c) in zip(("base", "control", "joint"), ((field(v.w), v.camera()),
                             trial(v, out.parent.parent/"control"), trial(v, out/"joint")), strict=True):
        g.core.motion_projection_threads = 1
        for adjusted in (False, True):
            packet = opening.opening_rows(data, table, adjusted=adjusted)
            trace = residuals(g, packet, c, init=packet["station"], guard_ring=True)
            err = np.linalg.norm(trace["duv"], axis=1)
            require(len(err) == len(data["frame"]) and np.isfinite(err).all(), "opening replay")
            records.append((mode, "adjusted" if adjusted else "raw", err))
        use = tips["use"]
        if use.any():
            estimates = [ap.conic(u[0]) for _, u in ap.projected(g, c, tips["frame"][use], [int(data["pid"][0])])]
            q = np.asarray(estimates)
            pred = q[:, :1]+q[:, 2:3]*np.array([-1., 1.])
            for k in ("visible", "inferred"):
                diff = tips[k][use]-pred
                records.extend(((mode, k, abs(diff).ravel()), (mode, k+"_x", abs(diff.mean(1)))))
    return records


def report(views, extra, evidence, out, pool):
    results = list(pool.map(lambda v:audit(v, extra[v.name], out), views))
    for file, groups in zip(("columns", "caps", "windows"), zip(*results), strict=True):
        csv_file(out/(file+".csv"), [r for rows in groups for r in rows])
    tagged = defaultdict(list)
    def check(v):
        return opening_scores(v, evidence[v.name], out) if v.name in evidence else []
    for v, entries in zip(views, pool.map(check, views), strict=True):
        for mode, key, y in entries:
            for label in (v.name, v.pg, "all"):
                tagged[label, mode, key].append(y)
    scores = []
    for (name, mode, key), batches in tagged.items():
        y = np.concatenate(batches)
        scores.append(dict(name=name, mode=mode, kind=key, n=len(y), median=np.median(y),
                           p95=np.percentile(y, 95), ge8=(y >= 8.).sum()))
    csv_file(out/"opening.csv", scores)


def view_pool(args):
    """Resolve the same pool without changing the sealed position-control implementation."""
    require(args.resume and args.house_fit and not args.house_radius and args.workers > 0,
            "use --resume --house-fit with fixed radii")
    spec, cfg = read(args.spec), read(args.house_fit)
    root = args.spec.resolve().parent
    data = AssetStore(Path.cwd()).data
    qa = (data/"events"/root.name/"qa").resolve()
    ref = (data/args.out).resolve()
    require(ref.parent == qa and qa.is_relative_to(data) and cfg.get("edge_control")
            and cfg["registered"], "existing house experiment required")
    control = cfg["edge_control"]
    source = (qa/control["parent"]).resolve()
    require(source.parent == qa and source != ref and source.name == control["parent"]
            and digest(source/"fit.json") == control["fit_sha256"], "different edge reference")
    views = [replace(v, out=ref) for mode in (False, True)
             for v in house.views(root, spec, cfg, source, registered=mode)]
    require(read(ref/"inputs.json") == house.input_key(args.spec, args.house_fit, views),
            "changed house experiment")
    return views, ref


def bind(path, key):
    if path.exists():
        require(read(path) == key, "local trial inputs changed")
    else:
        save_json(path, key)


def execute(views, ref, out, pool, inputs, evidence, extra):
    dest = out/"joint"
    parameters = dest/"parameters"
    parameters.mkdir(parents=True, exist_ok=True)
    bind(dest/"inputs.json", inputs)
    if not (dest/"fit.json").exists():
        delta, blocks, _, history = solve(views, ref, pool, evidence, extra)
        print("fixed radii", delta, flush=True)
        csv_file(out/"iterations.csv", history)

        def write(v, block):
            choice, costs, anchors = select(v, delta, block, extra[v.name])
            shot = house.write_trial(v, delta, parameters, choice)
            print(v.name, shot["mode"], len(costs), flush=True)
            return shot, costs, anchors

        shots, proposals, materials = {}, [], []
        for v, (row, candidates, anchors) in zip(views, pool.map(write, views, blocks), strict=True):
            shots[v.name] = row
            proposals.extend(candidates)
            materials.extend(anchors)
        csv_file(out/"proposals.csv", proposals)
        csv_file(out/"anchors.csv", materials)
        notes = {k:digest(out/k) for k in ("iterations.csv", "proposals.csv", "anchors.csv")}
        save_json(dest/"fit.json", dict(inputs=digest(dest/"inputs.json"), delta_cm=delta.tolist(),
                                      shots=shots, notes=notes))
    fit = read(dest/"fit.json")
    require(fit["inputs"] == digest(dest/"inputs.json") and len(fit["shots"]) == len(views)
            and all(digest(out/k) == h for k, h in fit["notes"].items())
            and all(digest(parameters/(v.name+".npz")) == fit["shots"][v.name]["sha256"] for v in views),
            "changed local parameters")
    delta = np.array(fit["delta_cm"])
    require(delta.shape == (7,) and np.array_equal(delta[3:], np.zeros(4)), "unfixed radius")
    opening.replay(views, dest, delta, None, pool, inputs)
    meta = read(dest/"summary.json")
    prior = read(ref/"opening_joint"/"control"/"summary.json")
    require(meta["held_out"] == 0, "local validation must use every admitted row")
    for k in ("exposures", "shots", "intervals", "held_out"):
        require(meta[k] == prior[k], "incomplete local replay")
    for k, n in prior["counts"].items():
        if k.startswith(("current_", "archive_", "motion_", "revised_", "image_")):
            require(meta["counts"][k] == n, "changed validation sample")
    summary = out/"summary.json"
    if summary.exists():
        check = read(summary)
        require(check["inputs"] == digest(out/"inputs.json")
                and all(digest(out/k) == h for k, h in check["hashes"].items()), "changed local report")
        return
    report(views, extra, evidence, out, pool)
    files = ("columns.csv", "caps.csv", "windows.csv", "opening.csv", "joint/summary.json")
    save_json(summary, dict(inputs=digest(out/"inputs.json"), hashes={k:digest(out/k) for k in files},
                            programmes=len({v.pg for v in views}), shots=meta["shots"], held_out=0,
                            exposures=meta["exposures"], intervals=meta["intervals"], delta_cm=delta.tolist()))


def run(args):
    views, ref = view_pool(args)
    out = ref
    for part in ("opening_joint", "separation", "local"):
        sub = (out/part).resolve()
        require(sub.parent == out and sub.name == part, "invalid position subdirectory")
        out = sub
    require((out.parent/"summary.json").is_file(), "need house-separation first")
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        evidence, extra = collect(views, ref, pool)
        samples = [v.name+"_"+label+".npz" for v in views
                   for label, data in zip(("columns", "caps"), extra[v.name], strict=True) if data is not None]
        key = dict(code=digest(Path(__file__)), parent=digest(out.parent/"summary.json"),
                   measurements={k:digest(out/k) for k in samples})
        bind(out/"inputs.json", key)
        execute(views, ref, out, pool, key, evidence, extra)
    return 0
