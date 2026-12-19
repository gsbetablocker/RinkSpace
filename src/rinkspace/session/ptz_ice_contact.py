"""Compare independent goal, visible toe, depth and bilateral ring measurements."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import ptz_ring_scale as ring, ptz_panel_depth as base, ptz_exposure_clock as clock
from ..review import ptz_ice_contact as image
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_replay import arrays


def repeated(j, station_m, shift):
    """Confirm a local stripe in distinct adjacent exposures. Never average their readings."""
    n = np.zeros(len(j), int)
    if len(j):
        x = np.c_[j/4., station_m/.24, shift/2.5]
        for k, nb in enumerate(cKDTree(x).query_ball_point(x, 1., p=np.inf)):
            n[k] = len(np.unique(j[nb]))-1
    return n


def dark_line(w, station_m, near_goal):
    """Each half of an unoccluded strip must independently locate the same two-flank dip."""
    safe = w["safe"]
    count = safe.reshape(len(safe), 2, 4).sum(2)
    k = np.flatnonzero(count.min(1) >= 2)
    a = w["sums"][k].reshape(-1, 2, 4, len(image.OFF)).sum(2)/(len(image.TAPS)*count[k, :, None])
    light = gaussian_filter1d(a, 1.35)
    score = .5*(light[:, :, 14:]+light[:, :, :-14])-light[:, :, 7:-7]
    q = score.argmax(2)
    i = np.arange(len(k))[:, None]
    r = np.arange(2)
    u = q.clip(1, score.shape[-1]-2)
    left, centre, right = [score[i, r, u+t] for t in (-1, 0, 1)]
    shift = image.OFF[u+7]+np.clip(.5*(right-left)/np.maximum(2*centre-left-right, 1.e-8), -.5, .5)
    flank = np.minimum(light[i, r, u], light[i, r, u+14])-light[i, r, u+7]
    dy = shift.mean(1)
    agree = ((abs(q-25).max(1) < 24) & (np.ptp(shift, axis=1) <= 2.5)
             & (centre.min(1) >= .24) & (flank.min(1) > .10))
    radius = np.min(np.where(safe[k], w["rival"][k], np.inf), axis=1)
    # Projected other segments must clear the half-sector diagonal and the observed shift.
    clear = agree & near_goal[k] & (radius > 17.+abs(shift).max(1))
    n = np.zeros(len(k), int)
    t = k[clear]
    n[clear] = repeated(w["frame"][t], station_m[t], dy[clear])
    return NS(k=k, shift=shift, dy=dy, flank=flank, amp=centre, agree=agree, radius=radius,
              clear=clear, repeat=n, use=clear & (n >= 2))


def contact(w):
    """Estimate an optical transition. Retain luminance and local chroma separately."""
    b, a = w["rails"].transpose(1, 0, 2)
    light, u, v = (w["toe_raw"].astype(float)/9.).transpose(1, 0, 2)
    yellow = gaussian_filter1d(128.-u+.25*(v-128.), 1.)
    # Coordinates relative to the original absolute half-height detector.
    t = np.arange(-24, 25)
    peak = np.max(np.where((t >= -a[:, 3:4]) & (t <= 0), yellow, -np.inf), 1)
    bg = np.median(yellow[:, 33:41], axis=1)
    q = yellow-.5*(bg+peak)[:, None]
    cross = (q[:, :-1] >= 0.) & (q[:, 1:] < 0.) & (abs(t[:-1]) <= 6)
    ix = np.arange(len(a))
    k = np.argmax(cross, axis=1)
    frac = np.clip(q[ix, k]/np.maximum(q[ix, k]-q[ix, k+1], 1.e-8), 0., 1.)
    colour = t[k]+frac
    # Luma must brighten into the ice and darken from the board at the other flank.
    luma = a[:, 1]-a[:, 11]
    bright = np.median(light[:, 31:39], axis=1)
    outer = (a[:, 0] == 0) & (cross.sum(1) == 1) & (peak-bg >= 4.5)
    usable = (outer & (a[:, 12] >= 1.) & (a[:, 14] >= 1.) & (bright-a[:, 8] > 3.)
              & (abs(luma-colour) <= 2.5) & (a[:, 13]-a[:, 11] >= 4.))
    return NS(outer=outer, use=usable, top=(b[:, 0] == 0), blue=b[:, 1],
              luma=luma, colour=colour, shift=.5*(colour+luma), width=a[:, 13]-a[:, 11],
              reflected=bg, contrast=peak-bg)


def controls(v, g, c, z, w, cfg, spec):
    labels = [p["label"] for p in g.paths.values()]
    goal = g.keys[labels.index(cfg["goal"])]
    paint = g.keys[labels.index(cfg["paint"])]
    axis = np.argmax(np.ptp(g.exact(goal, np.array([0., 1.])), axis=0))
    extent = g.exact(paint, np.linspace(0., 1., 129))[:, axis]
    station = g.at(goal, w["station"])[0][:, axis]
    side = (station-.5*(extent.max()+extent.min()))*v.w["metres"]
    far = dark_line(w, side, abs(side) <= 1.5*np.ptp(extent)*v.w["metres"])
    toe = contact(w)
    d = ring.bands(z)
    ok = ring.accepted(z, d)
    frame, col = z["frame"], w["column"]
    require(np.array_equal(c.pts[frame], z["pts"]) and np.array_equal(c.pts[w["frame"]], w["pts"]),
            "different goal or ring PTS")
    by_col = np.full(len(frame), -1, int)
    i = np.flatnonzero(far.use & (col[far.k] >= 0))
    by_col[col[far.k[i]]] = i
    y = ring.contrasts(d["fit"])
    model = ring.contrasts(z["edge"].astype(float))
    use = np.flatnonzero(toe.use)
    ci = w["toe_col"][use]
    contact_y = np.full(len(frame), np.nan)
    contact_y[ci] = z["toe"][ci]+toe.shift[use]
    f = far.k[far.use]
    good = f[col[f] >= 0]
    support = dict(**ring.identity(v), attempted=len(w["frame"]), wide=int((col < 0).sum()),
                   sectors=len(far.k), agree=int(far.agree.sum()), clear=int(far.clear.sum()),
                   repeated=len(f), wide_repeated=int((col[f] < 0).sum()),
                   frames=len(np.unique(w["frame"][f])), same=len(good), ring=int(ok[col[good]].sum()),
                   toe=len(toe.use), colour=int(toe.outer.sum()), contact=len(ci), both=int(ok[ci].sum()))
    rows = []
    for kind, k in (("across", far.use & (col[far.k] < 0)), ("same", far.use & (col[far.k] >= 0))):
        if k.any():
            rows.append(dict(**ring.identity(v), kind=kind, **ring.summarise(w["frame"][far.k[k]],
                far=far.dy[k], contrast=far.amp[k].mean(1), disagreement=np.ptp(far.shift[k], axis=1))))
    b = w["toe_loc"]
    for kind, k in (("visible", toe.use), ("height", toe.use & toe.top), ("ring", toe.use & ok[w["toe_col"]])):
        if k.any():
            ix = w["toe_col"][k]
            proxy = contact_y[ix]
            cols = dict(old=z["toe"][ix], luma=toe.luma[k], local=toe.colour[k],
                        change=toe.shift[k], proxy=proxy, yellow_px=toe.width[k], ice_colour=toe.reflected[k])
            if kind == "height":
                cols.update(blue=toe.blue[k], height=proxy-toe.blue[k],
                            relative_pct=100.*(proxy-toe.blue[k])/(b[k, 6]-b[k, 3]))
            if kind == "ring":
                cols.update(mid=y[ix, 0], gap=y[ix, 0]-proxy, old_gap=y[ix, 0]-z["toe"][ix])
            rows.append(dict(**ring.identity(v), kind=kind, **ring.summarise(frame[ix], **cols)))
    near = ring.line_mask(z)[1] & (z["line_y"] > z["edge"][z["line"], 3])
    h = np.flatnonzero(near & ok[z["line"]] & (by_col[z["line"]] >= 0))
    ii = z["line"][h]
    use = by_col[ii]
    low = w["y"][far.k[use]]
    high = z["line_y"][h]
    guard = ((high-low >= spec["line_min_gap_px"]) &
             (low+far.dy[use] < z["edge"][ii, 0]+d["fit"][ii, 0]-5.) &
             (high+z["score"][h, 0] > z["edge"][ii, 3]+d["fit"][ii, 3]+5.))
    ii, use, h, low, high = [a[guard] for a in (ii, use, h, low, high)]
    support.update(bracket=len(h), bracket_frames=len(np.unique(frame[ii])))
    if len(h):
        off, scale, _ = ring.estimate(model[ii, 0], low, high, far.dy[use], z["score"][h, 0])
        for t in [-1, *np.unique(z["pid"][h])]:
            k = (z["pid"][h] == t) | (t < 0)
            rows.append(dict(**ring.identity(v), kind="bracket" if t < 0 else spec["lines"][t],
                **ring.summarise(frame[ii[k]], far=far.dy[use[k]], near=z["score"][h[k], 0],
                slope_pct=100.*scale[k], mid=y[ii[k], 0], predicted=off[k], mid_left=y[ii[k], 0]-off[k],
                span=y[ii[k], 1], span_left=y[ii[k], 1]-scale[k]*model[ii[k], 1])))
    return NS(support=support, rows=rows, far=far, side=side, toe=toe, contact=contact_y,
              readings=d["fit"], observed=y, ok=ok, near=near, bracket=(ii, use, h),
              pairs=ring.symmetric_columns(frame, z["fraction"], ok))


def address(g, c, j, x, ids, s):
    """Form the implicit fixed-column derivative, including the rolling sensor row."""
    xyz, tangent = np.empty((len(j), 3)), np.empty((len(j), 3))
    for pid in np.unique(ids):
        k = ids == pid
        xyz[k], tangent[k] = g.at(g.keys[pid], s[k])
    p = c.project(g.core, j, xyz, jac=True)
    d = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
    require(not p["status"].any() and (abs(d[:, 0]) > 1.e-4).all()
            and np.max(abs(p["uv"][:, 0]-x), initial=0.) < .01, "unstable fixed-column address")
    n = np.c_[-d[:, 1]/d[:, 0], np.ones(len(j))]
    return NS(j=j, x=x, pid=ids, station=s, xyz=xyz, n=n, y=p["uv"][:, 1],
              world=np.einsum("ni,nij->nj", n, p["jacobian_xyz"]))


def ring_address(job, z, a, spec):
    g, c = job.g, job.c
    labels = [p["label"] for p in g.paths.values()]
    rings = [labels.index(spec["ring"]+":"+k) for k in ("outer", "middle", "inner")]
    i = np.flatnonzero(a.ok)
    col = np.full(len(a.ok), -1, int)
    col[i] = np.arange(len(i))
    ids = np.tile(np.array(rings)[[0, 1, 1, 0]], len(i))
    if len(i):
        r = address(g, c, z["frame"][i].repeat(4), z["x"][i].repeat(4), ids, z["station"][i].astype(float).ravel())
        r.err = (z["edge"][i]+a.readings[i]).ravel()-r.y
        r.col = i
        r.pairs = col[a.pairs]
        return r


def readings(job, z, w, a, cfg, spec):
    g, c = job.g, job.c
    labels = [p["label"] for p in g.paths.values()]
    rings = [labels.index(spec["ring"]+":"+k) for k in ("outer", "middle", "inner")]
    lines = [labels.index(k) for k in spec["lines"]]
    out = {}
    r = ring_address(job, z, a, spec)
    if r is not None:
        out["ring"] = r
    k = np.flatnonzero(a.near & a.ok[z["line"]])
    if len(k):
        _, _, _, ns = ring.image.crossings(g, c, z["frame"], z["x"], rings, lines)
        h = z["line"][k]
        ids = np.array(lines)[z["pid"][k]]
        require(np.array_equal(ns[k, 0], h) and np.array_equal(ns[k, 1], ids), "changed ice address")
        y, _, t = ring.image.fixed(g, c, z["frame"][h], z["x"][h], ids, ns[k, 2], job.m)
        require(np.max(abs(y-z["line_y"][k])) < .01, "changed near prediction")
        r = address(g, c, z["frame"][h], z["x"][h], ids, t)
        r.err = z["score"][k, 0]+z["line_y"][k]-r.y
        r.col = h
        out["near"] = r
    h = a.far.k[a.far.use]
    if len(h):
        r = address(g, c, w["frame"][h], w["x"][h], np.full(len(h), labels.index(cfg["goal"])), w["station"][h])
        r.err = w["y"][h]+a.far.dy[a.far.use]-r.y
        r.col = w["column"][h]
        out["far"] = r
    idx = np.flatnonzero(a.toe.use)
    if len(idx):
        h = w["toe_col"][idx]
        key = image.tr.rails.rails(g)[1]
        b = ring.image.height.curve(g, c, g.keys[key], w["toe_loc"][idx, 1], z["frame"][h], z["x"][h], job.m)
        require(b.valid.all(), "lost board station")
        r = address(g, c, z["frame"][h], z["x"][h], np.full(len(h), key), b.s)
        r.col = h
        r.err = z["rail"][h]+a.contact[h]-r.y
        out["toe"] = r
    return out


def bilateral(x, pairs):
    """Half difference of right and left near-minus-far separations."""
    a, b = pairs.T
    span = .5*(x[2::4]+x[3::4]-x[0::4]-x[1::4])
    return .5*(span[b]-span[a])


def parity(job, r):
    """Odd component and how far a pure lateral image translation would have to move."""
    pairs = r.pairs
    if not len(pairs):
        return []
    actual = bilateral(r.err, pairs)
    response = bilateral(r.n[:, 0], pairs)
    mm = bilateral(r.world, pairs)/job.m/1000.
    frame = r.j[4*pairs[:, 0]]
    good = abs(response) > .002
    if not good.any():
        return []
    return [dict(**ring.identity(job.v), **ring.summarise(frame[good], odd=actual[good],
                 equivalent_x_px=actual[good]/response[good], dx_per_mm=mm[good, 0],
                 dy_per_mm=mm[good, 1], dz_per_mm=mm[good, 2]))]


def design(job, g, j, xyz, n):
    uv, t, jac = base.grazing.derivatives(g, job.c, j, xyz, n, np.zeros(len(j), bool), job.m)
    local = base.house.local_design(job.c, t, jac[:, :3], job.B)
    return uv, sparse.hstack((sparse.csr_matrix(jac[:, 3:6]), local), format="csr")


def reduced(job, evidence, end):
    """One guarded physical update. The three pivot columns use centimetres."""
    prior = clock.penalty(job.c, job.B, job.v.settings["motion_px"], anchor=2.)
    H = sparse.block_diag((np.diag([1., 1., 4.]), prior), format="csr")
    b = np.zeros(H.shape[0])

    def add(A, y, weight):
        nonlocal H
        M = A.T.multiply(weight).tocsr()
        H = H+M@A
        b[:] += M@y

    for row in job.data:
        for begin in range(0, len(row.j), base.house.ROW_BATCH):
            ix = np.arange(begin, min(begin+base.house.ROW_BATCH, len(row.j)))
            fixed = row.fixed[ix]
            n = row.n[ix].copy()
            n[fixed] = [1., 0.]
            n = np.vstack([n, np.tile([0., 1.], (fixed.sum(), 1))])
            ix = np.r_[ix, ix[fixed]]
            uv, A = design(job, row.g, row.j[ix], row.xyz[ix], n)
            err = ((row.uv[ix]-uv)*n).sum(1)
            add(A, *base.guard_loss(err, row.weight[ix], err))
    # Limit the information from correlated copies in a frame. Toe is an optical proxy.
    for key, sigma in (("near", 1.5), ("toe", 3.), ("ring", 1.)):
        if key not in evidence:
            continue
        r = evidence[key]
        _, A = design(job, job.g, r.j, r.xyz, r.n)
        count = np.bincount(r.j)[r.j]
        add(A, r.err, (4. if key == "ring" else 1.)/count/sigma**2/np.hypot(1., r.err/(2.*sigma)))
        if key == "ring" and end and len(r.pairs):
            odd = bilateral(r.err, r.pairs)
            j = r.j[4*r.pairs[:, 0]]
            add(bilateral(A, r.pairs), odd, 4./np.bincount(j)[j]/np.hypot(1., odd/2.))

    def solve():
        x = sparse.linalg.spsolve(H.tocsc(), b)
        require(np.isfinite(x).all(), "singular camera normal")
        return x
    result = {}
    if "far" in evidence:
        result["without_far"] = solve()
        r = evidence["far"]
        _, A = design(job, job.g, r.j, r.xyz, r.n)
        add(A, r.err, 1./np.bincount(r.j)[r.j]/9./np.hypot(1., r.err/6.))
    result["joint"] = solve()
    return result


def update(job, step):
    d = np.zeros(base.N)
    d[1:4] = step[:3]
    return base.moved(job.c, job.m, d, job.B, step[3:])


def probe(job, camera):
    require(np.array_equal(camera.pts, job.clock["pts"]) and np.array_equal(job.c.time, camera.time)
            and camera.pts.dtype.kind in "iu" and np.all(np.diff(camera.time) >= 0.), "changed clock")
    uv = clock.review.path_uv(job.g, camera, job.clock)
    p = camera.project(job.g.core, np.array([len(camera.pts)-1]), job.clock["xyz"][-1:])
    require(not p["status"].any() and np.isfinite(p["uv"]).all(), "lost last exposure")
    bounds = clock.curve.intervals(camera)
    return uv, float(bounds["sampled"].max()), float(bounds["reverse_bound"].max())


def setup(v, out, ctx):
    job = base.shot(v, out, ctx.cfg, ctx.spec, ctx.risks[v.name])
    job.c = ring.lens.selected_camera(v, out.parent/"lens_depth")
    job.B = base.house.basis(job.c, v.settings["step_seconds"])
    job.before, job.between, job.reverse = probe(job, job.c)
    return job


def quantify(job, evidence, cam, trial):
    """Re-find the same incidence of each measured material. Invalid trials cannot win."""
    result = dict(**ring.identity(job.v), trial=trial, lost=0)
    residual = {}
    for key, r in evidence.items():
        if key == "ring":
            y = ring.circle_intersections(job.g, cam, r.j, r.x, r.pid, r.station)
            invalid = ~np.isfinite(y.reshape(-1, 4)).all(1) | (np.diff(y.reshape(-1, 4), axis=1) <= 0.).any(1)
            result["lost"] += int(invalid.sum())
        elif key == "toe":
            curve = ring.image.height.curve(job.g, cam, job.g.keys[r.pid[0]], r.station.copy(), r.j, r.x, job.m)
            y = curve.y
            result["lost"] += int((~curve.valid).sum())
        else:
            y = ring.image.fixed(job.g, cam, r.j, r.x, r.pid, r.station, job.m)[0]
            result["lost"] += int((~np.isfinite(y)).sum())
        residual[key] = r.err+r.y-y
    if result["lost"]:
        return result
    for key, r in evidence.items():
        e = residual[key]
        if key != "ring":
            result.update({key+"_"+k:val for k, val in ring.summarise(r.j, err=e).items()})
            continue
        j = r.j[::4]
        mid, span, outer, middle, width = ring.contrasts(e.reshape(-1, 4)).T
        result.update(ring.summarise(j, mid=mid, span=span, outer=outer, middle=middle, width=width))
        if len(r.pairs):
            a, b = r.pairs.T
            data = ring.summarise(j[a], left=span[a], right=span[b],
                                  odd=.5*(span[b]-span[a]), even=.5*(span[b]+span[a]))
            result.update({"paired_"+k:v for k, v in data.items()})
        if "toe" in evidence:
            h = evidence["toe"].col
            k = np.isin(h, r.col)
            idx = r.col.searchsorted(h[k])
            if len(idx):
                data = ring.summarise(j[idx], gap=mid[idx]-residual["toe"][k])
                result.update({"wall_"+k:v for k, v in data.items()})
    return result


def population(job, cameras, spec, shifts):
    """Replay original and supplementary rows at their admitted stations for every camera."""
    rows = []
    count = affected = 0
    for d in job.data:
        names = [p["label"].partition(":")[0] for p in d.g.paths.values()]
        tags, index = np.unique(names, return_inverse=True)
        code = index[d.pid]
        ring_mask = (tags == spec["ring"])[code]
        affected += int(ring_mask.sum())
        count += len(d.j)
        groups = [("all", np.ones(len(d.j), bool)), ("ring", ring_mask)]
        groups.extend((key, d.group == i) for i, key in enumerate(("ice", "board", "print")))
        if len(cameras) > 1:
            for item in np.unique(code):
                mask = code == item
                if mask.sum() >= 20:
                    groups.append(("label/"+tags[item], mask))
            for pid in np.unique(d.pid[ring_mask]):
                groups.append((d.g.paths[d.g.keys[pid]]["label"], d.pid == pid))
        values = []
        for label, cam in cameras.items():
            if label in shifts:
                e = values[0].copy()
                active = (d.group == 0) if label.startswith("depth") else ring_mask
                if active.any():
                    xyz = d.xyz[active]+shifts[label][:3]*.001/job.m
                    if len(shifts[label]) == 4:
                        for pid in np.unique(d.pid[active]):
                            path = d.g.paths[d.g.keys[pid]]
                            if path["label"].partition(":")[2] in ("middle", "outer"):
                                m = d.pid[active] == pid
                                centre = np.array(path["parameters"][:2])
                                unit = (d.xyz[active][m, :2]-centre)/path["parameters"][3]
                                xyz[m, :2] += unit*(shifts[label][3]*.001/job.m)
                    p = cam.project(d.g.core, d.j[active], xyz)
                    require(not p["status"].any() and np.isfinite(p["uv"]).all(), "lost shifted ice")
                    diff = d.uv[active]-p["uv"]
                    e[active] = np.where(d.fixed[active], np.linalg.norm(diff, axis=1),
                                         (diff*d.n[active]).sum(1))
                values.append(e)
                continue
            p = cam.project(d.g.core, d.j, d.xyz)
            require(not p["status"].any() and np.isfinite(p["uv"]).all(), "lost native material")
            e = d.uv-p["uv"]
            values.append(np.where(d.fixed, np.linalg.norm(e, axis=1), (e*d.n).sum(1)))
        y = np.column_stack(values)
        for key, mask in groups:
            if mask.any():
                item = dict(name=job.v.name, source=d.name, target=key, n=int(mask.sum()))
                rows.append(base.score(item, y[mask], tuple(cameras)))
    return rows, count, affected


def flow(job, cams, folder):
    path = folder/"panel_sweep"/"steps"
    rows = [r for r in base.motion.base.corners.read_rows(path/"steps.csv") if r["name"] == job.v.name]
    m = clock.review.measure(job.v, folder/"exposure_clock", path, rows)
    return clock.review.motion(job.g, job.c, job.clock, m, cams)[0]


def growth(rows, mode, old, keys):
    return max([0.]+[r[mode+"_"+k]-r[old+"_"+k] for r in rows for k in keys
                    if r.get(mode+"_"+k) is not None and r.get(old+"_"+k) is not None])


def compare(job, evidence, steps, out, spec, shifts):
    cams = {"prior":job.c}
    for name, step in steps.items():
        cams[name] = update(job, step)
    data, count, affected = population(job, {**cams, **dict.fromkeys(shifts, job.c)}, spec, shifts)
    info = dict(**ring.identity(job.v), frames=len(job.c.pts), middle=len(job.c.pts)-1, **job.counts,
                evaluated=count, affected=affected, between=job.between, reverse=job.reverse)
    temporal = flow(job, cams, out.parent) if steps else []
    trials = []
    for name, c in cams.items():
        q = quantify(job, evidence, c, name)
        if name == "prior":
            require(not q["lost"], ("invalid reference", job.v.name))
        else:
            uv, between, reverse = probe(job, c)
            change = clock.review.differences(uv-job.before)
            dx, dy, dz = 10.*steps[name][:3]
            q.update(dx_mm=dx, dy_mm=dy, dz_mm=dz, between=between, reverse=reverse,
                     step=change[:, 0].max(), bend=change[:, 1].max(), motion=len(temporal),
                     flow_growth=growth(temporal, name, "prior", ("match", "nearby", "tail")),
                     material_growth=growth(data, name, "prior", ("p95",)))
            worst = max(data, key=lambda r:r[name+"_p95"]-r["prior_p95"])
            q["worst"] = worst["source"]+"/"+worst["target"]
            q["direct_growth"] = max([0.]+[q[k]-v for k, v in trials[0].items()
                                           if k.endswith("_p95") and k in q])
        trials.append(q)
    for mode, shift in shifts.items():
        if mode.startswith("depth"):
            moved = copy(job.g)
            moved.tables = {}
            current = job.g.marking_plane
            moved.marking_plane = (np.zeros(2) if current is None else current.copy())
            moved.marking_plane[0] += .001*shift[2]/job.m
        elif affected or "ring" in evidence:
            change = shift if len(shift) == 3 else np.r_[shift[:3], 0., 0., shift[3], shift[3]]
            moved = base.house.translated(job.g, spec["ring"], .1*change, job.m)
        else:
            continue
        changed = NS(**dict(vars(job), g=moved))
        q = quantify(changed, evidence, job.c, mode)
        worst = max(data, key=lambda r:r[mode+"_p95"]-r["prior_p95"])
        q.update(material_growth=growth(data, mode, "prior", ("p95",)),
                 worst=worst["source"]+"/"+worst["target"],
                 direct_growth=max([0.]+[q[k]-v for k,v in trials[0].items()
                                        if k.endswith("_p95") and k in q]))
        trials.append(q)
    return info, data, temporal, trials, cams


def contrast(job, r):
    """Equivalent depth and least-norm planar shift per bilateral pair, in mm."""
    j = r.j[::4]
    mm = r.world/(1000.*job.m)
    dz = mm[:, 2].reshape(-1, 4).mean(1)
    require(np.all(dz < -.001), "invalid depth response")
    err = r.err.reshape(-1, 4)
    row = dict(**ring.identity(job.v), **ring.summarise(j, z_mm=err.mean(1)/dz,
               far_z_mm=err[:, :2].mean(1)/dz, near_z_mm=err[:, 2:].mean(1)/dz))
    if len(r.pairs):
        a = bilateral(mm[:, :2], r.pairs)
        delta = minimum_shift(a, bilateral(r.err, r.pairs))
        t = ring.summarise(j[r.pairs[:, 0]], dx_mm=delta[:, 0], dy_mm=delta[:, 1])
        row.update({"pair_"+k:v for k, v in t.items()})
    radial = np.empty(len(mm))
    for pid in np.unique(r.pid):
        h = r.pid == pid
        p = job.g.paths[job.g.keys[pid]]["parameters"]
        radial[h] = (mm[h, :2]*(r.xyz[h, :2]-p[:2])).sum(1)/p[3]
    columns = np.c_[r.err, mm, radial]
    x = columns.reshape(-1, 4, 5)
    def summarise(k, j, a):
        u = ring.lens.audit.per_exposure(j, a)
        row.update({k+"_"+s:v for s,v in zip(("err", "x", "y", "z", "r"), np.median(u, axis=0))})
    summarise("mid", j, x.mean(1))
    summarise("span", j, x[:, 2:].mean(1)-x[:, :2].mean(1))
    if len(r.pairs):
        summarise("odd", j[r.pairs[:, 0]], bilateral(columns, r.pairs))
    return row


def minimum_shift(jac, error):
    norm2 = (jac*jac).sum(1)
    require(np.all(norm2 > 1.e-12), "undefined bilateral shift")
    return jac*(error/norm2)[:, None]


def joint_print(rows, limit):
    """Common centre, apparent height and band radius. No view-specific print parameters."""
    terms, weights = [], []
    for mount in sorted({r["mount"] for r in rows}):
        for metric in ("mid", "span", "odd"):
            group = [r for r in rows if r["mount"] == mount and metric+"_err" in r]
            for r in group:
                terms.append([r[metric+"_"+k] for k in ("err", "x", "y", "z", "r")])
                weights.append(1./len(group))
    data = np.array(terms)
    target, A = data[:, 0], data[:, 1:]
    W = np.array(weights)
    def objective(x):
        e = A@x-target
        return .5*(W@e**2), A.T@(W*e)
    unbounded = np.linalg.lstsq(A*np.sqrt(W[:, None]), target*np.sqrt(W), rcond=None)[0]
    # A linearized constraint is only a proposal. Recheck exact tails and original materials.
    G = np.vstack((A, -A))
    h = np.r_[abs(target)+limit+target, abs(target)+limit-target]
    result = minimize(objective, np.zeros(4), jac=True, method="SLSQP",
                      constraints=[dict(type="ineq", fun=lambda x:h-G@x, jac=lambda x:-G)],
                      options={"ftol":1.e-11, "maxiter":300})
    require(result.success and np.all(G@result.x <= h+1.e-6), "infeasible common print")
    return unbounded, result.x


def balanced_print(rows, depth_mount, limit):
    """Maximise the weakest relative improvement instead of pooling opposing views."""
    blocks, terms = [], []
    for mount in sorted({r["mount"] for r in rows}):
        for k in ("mid", "span", "odd"):
            group = [r for r in rows if r["mount"] == mount and k+"_err" in r]
            if not group:
                continue
            m = np.array([[r[k+"_"+s] for s in ("err", "x", "y", "z", "r")] for r in group])
            blocks.append((mount, k, np.arange(len(terms), len(terms)+len(m))))
            terms.extend(m)
    terms = np.array(terms)
    n = len(terms)
    e, A = terms[:, 0], terms[:, 1:]
    # Slack u_i bounds |e_i - A_i x| on BOTH sides of zero, also after overshoot.
    bounds = list(np.c_[np.vstack([A, -A]), np.zeros(2*n), -np.tile(np.eye(n), (2, 1))])
    rhs = list(np.r_[e, -e])
    for mount, metric, group in blocks:
        if metric == "odd" and mount != depth_mount:
            for i in group:
                row = np.zeros(5+n)
                row[4], row[5+i] = abs(e[i]), 1.
                bounds.append(row)
                rhs.append(abs(e[i]))
        elif metric != "odd":
            row = np.zeros(5+n)
            row[5+group] = 1.
            amount = abs(e[group]).sum()
            row[4] = amount if mount == depth_mount else 0.
            bounds.append(row)
            rhs.append(amount)
    opt = linprog(np.r_[np.zeros(4), -1., np.zeros(n)], A_ub=np.array(bounds), b_ub=np.array(rhs),
                  bounds=[(None, None)]*4+[(0., 1.)]+[(0., v+limit) for v in abs(e)])
    require(opt.success, "no common direction")
    return opt.x[:4]


def proposals(rows, cfg, limit):
    depth = [r["z_mm"] for r in rows if r["mount"] == cfg["depth_mount"]]
    lateral = [[r["pair_dx_mm"], r["pair_dy_mm"]] for r in rows
               if r["mount"] == cfg["parity_mount"] and "pair_dx_mm" in r]
    require(depth and lateral, "no independent depth or parity sample")
    # Single-mount hypotheses must still transfer to all other views, with no dropped rows.
    x = np.r_[np.median(lateral, axis=0), 0.]
    z = np.array([0., 0., np.median(depth)])
    free, guarded = joint_print(rows, limit)
    balanced = balanced_print(rows, cfg["depth_mount"], limit)
    return {"depth":z, "depth_8":z/8., "pooled":free,
            **{mode+("" if k == 1 else "_"+str(k)):delta/k
               for mode, delta in (("lateral", x), ("guarded", guarded), ("balanced", balanced))
               for k in (1, 2, 4, 8)}}


def competitors(v, g, c, z, w, a, cfg, spec):
    """Account for the missing near stripe. Keep the rival separate from the measured label."""
    i = w["column"][a.far.k[a.far.use]]
    i = i[i >= 0]
    i = i[a.ok[i]]
    if not len(i):
        return
    k = np.flatnonzero(np.isin(z["line"], i) & (z["pid"] == spec["lines"].index(cfg["near"])))
    labels = [p["label"] for p in g.paths.values()]
    pid = labels.index(cfg["near"])
    j = z["frame"][z["line"][k]]
    for frame, p, d, ids, *_ in ring.image.projected_paths(g, c, np.unique(j)):
        for q in k[j == frame]:
            h = z["line"][q]
            x, y = z["x"][h], z["line_y"][q]
            other = np.flatnonzero(((x >= p[:, 0]) != (x >= p[:, 0]+d[:, 0])) & (ids != pid))
            if not len(other):
                continue
            slope = d[other, 1]/d[other, 0]
            offset = p[other, 1]+(x-p[other, 0])*slope-y
            t = np.argmin(abs(offset)/np.hypot(1., slope))
            yield dict(name=v.name, pts=int(c.pts[frame]), column=h, x=x, predicted_y=y,
                       slope=z["line_dy"][q], rival=labels[ids[other[t]]], rival_dy=offset[t],
                       rival_slope=slope[t], separation=z["line_rival"][q], usable=int(a.near[q]))


def native(v, out, cfg, spec, parent):
    file = out.parent/"ring_scale"/"scans"/(v.name+".npz")
    z = arrays(file)
    c = ring.lens.selected_camera(v, out.parent/"lens_depth")
    w = image.survey(v, c, z, out/"scans", cfg, parent)
    g = ring.image.field(v.w)
    g.core.motion_projection_threads = 1
    a = controls(v, g, c, z, w, cfg, spec)
    a.rivals = list(competitors(v, g, c, z, w, a, cfg, spec))
    job = NS(v=v, g=g, c=c, m=v.w["metres"])
    r = ring_address(job, z, a, spec)
    return NS(a=a, parity=parity(job, r) if r else [], response=contrast(job, r) if r else None)


def process(v, out, ctx, cfg, spec, item, shifts):
    job = setup(v, out, ctx)
    steps, evidence = {}, {}
    if item is not None:
        z = arrays(out.parent/"ring_scale"/"scans"/(v.name+".npz"))
        w = arrays(out/"scans"/(v.name+".npz"))
        a = item.a
        evidence = readings(job, z, w, a, cfg, spec)
        if "ring" in evidence and v.mount in (cfg["depth_mount"], cfg["parity_mount"]):
            steps = reduced(job, evidence, v.mount == cfg["parity_mount"])
            for divisor in (2, 4, 8):
                steps["joint_"+str(divisor)] = steps["joint"]/divisor
    info, data, motion, trials, cams = compare(job, evidence, steps, out, spec, shifts)
    return NS(info=info, data=data, motion=motion, trials=trials, cams=cams if steps else {})


def run_all(views, out, root, cfg, spec, parent, workers, available):
    ctx = base.context(root, out, read(root/"ptz_panel_depth.json"))
    with ThreadPoolExecutor(workers) as pool:
        scans = [v for v in views if "scans/"+v.name+".npz" in available]
        native_rows = dict(zip([v.name for v in scans], pool.map(
            lambda v:native(v, out, cfg, spec, parent), scans)))
        responses = [t.response for t in native_rows.values() if t.response]
        shifts = proposals(responses, cfg, read(root/"ptz_exposure_clock.json")["limits"]["material_px"])
        print("ice contact trials (mm)", {k:x.round(2).tolist() for k,x in shifts.items()}, flush=True)
        order = sorted(views, key=lambda v:(v.name not in cfg["review"], v.name not in native_rows))
        def one(v):
            return process(v, out, ctx, cfg, spec, native_rows.get(v.name), shifts)
        results = {}
        for i, (v, row) in enumerate(zip(order, pool.map(one, order))):
            results[v.name] = row
            if i < len(cfg["review"]) or (i+1)%10 == 0:
                print("ice contact", i+1, v.name, row.info["evaluated"], flush=True)
    return native_rows, responses, shifts, results


def cases(a, mode):
    """Representative same-column brackets, wall-only controls or paired ring limbs."""
    if mode == "pair":
        if not len(a.pairs):
            return []
        x, y = a.pairs.T
        q = .5*(a.observed[y, 1]-a.observed[x, 1])
        return list(a.pairs[np.argmin(abs(q-np.median(q)))])
    if mode == "bracket":
        ii = a.bracket[0]
    else:
        ii = np.flatnonzero(a.ok & np.isfinite(a.contact))
    if not len(ii):
        return []
    vals = a.observed[ii, 0]
    return [ii[np.argmin(abs(vals-np.median(vals)))]]


def example(v, z, w, a, mode):
    indices = cases(a, mode)
    require(indices, ("empty optical check", v.name))
    pts = int(z["pts"][indices[0]])
    _, frame, _ = next(image.frames(v.w, [pts], bgr=True))
    panels = []
    for i in indices:
        require(pts == z["pts"][i], "unpaired optical example")
        x = int(np.rint(z["x"][i]))
        edge = z["edge"][i]
        bands = edge+a.readings[i]
        lines = list(zip(edge, bands))
        toe, d = z["rail"][i], a.contact[i]
        title = "x %.1f   F2 midpoint %+.2f   span %+.2f"%(z["x"][i], *a.observed[i, :2])
        if mode == "bracket":
            t = np.flatnonzero(a.bracket[0] == i)[0]
            b = a.bracket[1][t]
            y = w["y"][a.far.k[b]]
            lines.append((y, y+a.far.dy[b]))
            title += "   far %+.2f"%a.far.dy[b]
        if np.isfinite(d) and mode != "pair":
            lines.append((toe, toe+d))
            title += "   toe %+.2f"%d
        panel = np.full((340, 680, 3), (30, 26, 23), np.uint8)
        cv2.putText(panel, title, (9, 22), 0, .48, (240, 240, 240), 1, cv2.LINE_AA)
        yc = .5*(max(max(line) for line in lines)+min(min(line) for line in lines))
        y0 = int(np.clip(np.rint(yc)-150, 0, 780))
        x0 = int(np.clip(x-164, 0, 1592))
        crop = frame[y0:y0+300, x0:x0+328]
        panel[32:332, 8:336] = crop
        # Luma context with the low-frequency background removed. No resampling of y.
        light = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype("f")
        light = cv2.GaussianBlur(light, (11, 1), 3.)
        sharp = light-cv2.GaussianBlur(light, (1, 61), 0, sigmaY=9.)
        panel[32:332, 344:672] = np.clip(136.+15.*sharp[:, :, None], 0, 255).astype("uint8")
        u = 344+x-x0
        for predicted, observed in lines:
            for dx, value, colour in ((-1, observed, (80, 250, 99)), (1, predicted, (40, 67, 255))):
                y = int(round(value-y0))+32
                cv2.line(panel, (u+5*dx, y), (u+24*dx, y), colour, 1, cv2.LINE_AA)
        panels.append(panel)
    if len(panels) == 1:
        panels.append(np.full_like(panels[0], (30, 26, 23)))
        panel = panels[1]
        if mode == "bracket":
            b = a.bracket[1][t]
            lo = w["y"][a.far.k[b]]
            h = a.bracket[2][t]
            data = ["Far and near ice controls   /   same exposure, same column",
                    "Far candidate    %+.2f px    (two sides %+.2f and %+.2f)"%(
                        a.far.dy[b], *a.far.shift[b]),
                    "Near line           %+.2f px    at y %.1f"%(z["score"][h, 0], z["line_y"][h]),
                    "Far prediction   y %.1f"%lo]
        else:
            data = ["No accepted far line here. Only a board / ring comparison."]
        if np.isfinite(d):
            p = np.flatnonzero(w["toe_col"] == indices[0])[0]
            data.extend(["Yellow half level     %+.2f px"%z["toe"][indices[0]],
                         "Luma transition      %+.2f px"%(z["toe"][indices[0]]+a.toe.luma[p]),
                         "Local chroma         %+.2f px"%(z["toe"][indices[0]]+a.toe.colour[p])])
        for h, text in enumerate(data):
            cv2.putText(panel, text, (30, 58+34*h), 0, .57, (236, 236, 236), 1, cv2.LINE_AA)
    top = np.full((42, 1360, 3), (45, 40, 35), np.uint8)
    cv2.putText(top, v.name+"   PTS "+str(pts), (12, 27), 0, .65, (252, 244, 243), 1, cv2.LINE_AA)
    cv2.putText(top, "Native crop   /   enhanced    |    left green reading    right red prior", (630, 27),
                0, .57, (245, 240, 230), 1, cv2.LINE_AA)
    return np.vstack([top, np.hstack(panels)])


def far_table(v, w, a):
    f = a.far
    for s in np.flatnonzero(f.use):
        i = f.k[s]
        col = w["column"][i]
        yield dict(name=v.name, pts=int(w["pts"][i]), frame=int(w["frame"][i]), column=col,
                   x=w["x"][i], predicted_y=w["y"][i], observed_y=w["y"][i]+f.dy[s],
                   station=w["station"][i], side_m=a.side[i], left=f.shift[s, 0], right=f.shift[s, 1],
                   contrast=f.amp[s].min(), flank=f.flank[s].min(), other_px=f.radius[s],
                   distinct_neighbours=f.repeat[s], ring=int(col >= 0 and a.ok[col]),
                   bracket=int(col in a.bracket[0]))


def selection(v, trials, cfg, limits):
    """Screen camera proposals separately from shared geometry."""
    prior = trials[0]
    end = v.mount == cfg["parity_mount"]
    targets = ["paired_odd_abs", "span_abs"] if end else ["wall_gap_abs", "mid_abs", "span_abs"]
    for r in trials[1:]:
        if not r["trial"].startswith("joint"):
            continue
        reasons = []
        if r["lost"]:
            reasons.append("support")
        for key in ("material", "direct", "flow"):
            if r[key+"_growth"] > limits["flow_px" if key=="flow" else "material_px"]:
                reasons.append(key)
        if not all(k in r for k in targets):
            reasons.append("incomplete")
        elif not all(r[k] < prior[k] for k in targets):
            reasons.append("target")
        r["reason"] = ",".join(reasons)
    good = [r for r in trials if r.get("reason") == ""]
    if not good:
        return "prior"
    return min(good, key=lambda r:sum(r[k] for k in targets))["trial"]


def execute(args, views, ref):
    root = args.spec.resolve().parent
    folder = (ref/"opening_joint"/"separation").resolve()
    prior, out = folder/"ring_scale", folder/"ice_contact"
    report = out/"summary.json"
    require(all(p.resolve() == p for p in (prior, out, out/"scans", report)), "indirect contact folder")
    (out/"scans").mkdir(parents=True, exist_ok=True)
    spec = read(root/"ptz_ring_scale.json")
    cfg = read(root/"ptz_ice_contact.json")
    limits = read(root/"ptz_exposure_clock.json")["limits"]
    names = {v.name:v for v in views}
    require(cfg["schema"] == "rinkspace.ptz-ice-contact/1" and cfg["goal"] in spec["lines"]
            and cfg["near"] in spec["lines"] and cfg["near"] != cfg["goal"]
            and cfg["depth_mount"] != cfg["parity_mount"] and set(cfg["review"]) <= set(names)
            and all(n in names and k in ("bracket", "wall", "pair") for n,k in cfg["examples"]),
            "invalid contact experiment")
    parent = digest(prior/"summary.json")
    key = dict(parent=parent, config=cfg, limits=limits, review=digest(Path(image.__file__)),
               session=digest(Path(__file__)))
    if report.exists():
        previous = read(report)
        if previous["key"] == key:
            require(all(digest(out/k) == sha for k,sha in previous["files"].items()),
                    "changed contact evidence")
            print("ice contact", previous["totals"], flush=True)
            return 0
    baseline = read(prior/"summary.json")
    native_rows, responses, shifts, results = run_all(
        views, out, root, cfg, spec, parent, args.workers, baseline["files"])
    tables = dict(coverage=[], control=[], far=[], rivals=[], parity=[], response=responses,
                  clock=[], material=[], motion=[], trial=[], selection=[])
    files = []
    native = {}
    for n, item in native_rows.items():
        path = out/"scans"/(n+".npz")
        files.append(path)
        z = arrays(prior/"scans"/path.name)
        w = arrays(path)
        tables["coverage"].append(item.a.support)
        tables["control"].extend(item.a.rows)
        tables["rivals"].extend(item.a.rivals)
        tables["parity"].extend(item.parity)
        tables["far"].extend(far_table(names[n], w, item.a))
        for label, mode in cfg["examples"]:
            if n == label:
                native[n, mode] = example(names[n], z, w, item.a, mode)
    if native:
        path = out/"native.jpg"
        require(path.resolve() == path and cv2.imwrite(str(path), np.vstack(
                [native[n,k] for n,k in cfg["examples"]]), [cv2.IMWRITE_JPEG_QUALITY, 96]), "native check")
        files.append(path)
    for v in views:
        r = results[v.name]
        tables["clock"].append(r.info)
        tables["material"].extend(r.data)
        tables["motion"].extend(r.motion)
        chosen = selection(v, r.trials, cfg, limits)
        tables["trial"].extend(r.trials)
        tables["selection"].append(dict(**ring.identity(v), trial=chosen, solved=int(bool(r.cams))))
        if chosen != "prior":
            c = r.cams[chosen]
            path = clock.store_camera(v, out, "candidate", c, parent)
            replay = clock.restore(v, path, parent)
            require(all(np.array_equal(getattr(replay,k), getattr(c,k)) for k in ("time","ctrl","rig","pts")),
                    "camera roundtrip")
            files.append(path)
    totals = dict(shots=len(views), programmes=len({v.pg for v in views}), held_out=0)
    for k in ("frames", "middle", "rows", "added", "renew", "sampled", "zero", "affected", "evaluated"):
        totals[k] = sum(r[k] for r in tables["clock"])
    require(all(totals[k] == baseline["totals"][k] for k in totals if k != "evaluated"),
            "changed source population")
    require(totals["evaluated"] == sum(r["n"] for r in tables["material"] if r["target"] == "all"),
            "incomplete material replay")
    totals["scans"] = len(native_rows)
    totals["solved"] = sum(r["solved"] for r in tables["selection"])
    totals["candidates"] = sum(r["trial"] != "prior" for r in tables["selection"])
    totals["profiles"] = {k:sum(r[k] for r in tables["coverage"])
                          for k in tables["coverage"][0] if k not in ("name", "pg", "mount")}
    require(len(tables["far"]) == totals["profiles"]["repeated"], "lost far measurements")
    tables["decisions"] = []
    for mode in shifts:
        t = [r for r in tables["trial"] if r["trial"] == mode]
        tables["decisions"].append(dict(trial=mode, shots=len(t), lost=sum(r["lost"] for r in t),
            support_fail=sum(r["lost"]>0 for r in t),
            material_fail=sum(r["material_growth"] > limits["material_px"] for r in t),
            direct_fail=sum(r["direct_growth"] > limits["material_px"] for r in t)))
    for name, table in tables.items():
        path = out/(name+".csv")
        require(path.resolve() == path, "indirect table")
        csv_file(path, table)
        files.append(path)
    result = dict(key=key, totals=totals, registered=False, cameras="lens_depth/selected",
                  parameters_mm={k:y.tolist() for k,y in shifts.items()},
                  files={p.relative_to(out).as_posix():digest(p) for p in files})
    save_json(report, result)
    print("ice contact", totals, flush=True)
    return 0


def candidate_camera(v, out):
    """Explicitly requested camera-only comparison. Never mix in a common print trial."""
    summary = read(out/"summary.json")
    parent = summary["key"]["parent"]
    require(digest(out.parent/"ring_scale"/"summary.json") == parent
            and digest(out/"selection.csv") == summary["files"]["selection.csv"], "changed selection")
    records = base.motion.base.corners.read_rows(out/"selection.csv")
    rows = [r for r in records if r["name"] == v.name]
    require(len(rows) == 1, "missing or duplicate camera")
    if rows[0]["trial"] == "prior":
        return ring.lens.selected_camera(v, out.parent/"lens_depth")
    key = "solution/candidate/"+v.name+".npz"
    require(rows[0]["trial"] in ("joint", "joint_2", "joint_4", "joint_8") and
            digest(out/key) == summary["files"][key], "unverified contact solution")
    return clock.restore(v, out/key, parent)


def run(args):
    cv2.setNumThreads(1)
    ring.run(args)
    return execute(args, *ring.lens.review.local.view_pool(args))
