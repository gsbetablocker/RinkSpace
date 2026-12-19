"""Profile physical parameter bounds with the original pixels and continuous PTZ controls."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, lsmr

from . import ptz_focal_transfer as source, ptz_panel_depth as base
from ..review import ptz_house_print as paint, ptz_house_edges as edges
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def state(job, cam):
    delta = (cam.rig-job.c.rig)[base.SLOTS]/base.UNITS
    delta[1:6] *= job.m
    y = (cam.ctrl-job.c.ctrl).ravel()
    local = lsmr(job.B, y, atol=1.e-14, btol=1.e-14, maxiter=4*job.B.shape[1])[0]
    require(np.max(abs(job.B@local-y)) < 1.e-10, "wrong control basis")
    return delta, local


def projections(job, cam, j, xyz):
    n = np.tile(np.eye(2), (len(j), 1))
    uv, a, d = base.response(job.g, cam, np.repeat(j, 2), np.repeat(xyz, 2, axis=0), n, job.m, job.B)
    return uv[::2], a, d


def contours(job):
    """Rebuild the original conic-centre and linked tip measurements, including their physical response."""
    house = base.house
    v, g, c = job.v, job.g, job.c
    raw = house.readings(v, g, c)
    if not len(raw):
        return
    flat = arrays(edges.edge_file(v))
    optics = arrays(paint.calibration_path(v, house.optics_root(v)))
    linked = len(flat.get("links", ())) > 0
    width = 3 if linked else 2
    model = iter(house.contour_rows(c, g, raw, job.B, job.m, flat if "index_flat" in flat else None,
                                    optics, v.settings.get("fit_radii", False)))
    for pid in np.unique(raw[:, 1].astype(int)):
        ix = np.flatnonzero(raw[:, 1] == pid)
        j = np.repeat(raw[ix, 0].astype(int), 64)
        xyz = np.tile(g.exact(g.keys[pid], np.arange(64)/64.), (len(ix), 1))
        uv, a, _ = projections(job, c, j, xyz)
        w = np.stack([house.centre_response(x, with_radius=linked) for x in uv.reshape(-1, 64, 2)])
        op = sparse.bsr_matrix((w.reshape(len(ix), width, 128), np.arange(len(ix)), np.arange(len(ix)+1)),
                               shape=(width*len(ix), 128*len(ix))).tocsr()
        pieces = []
        if linked:
            pieces.extend(m for m, _, _ in house.link_rows(op, ix, flat["index_flat"], flat["links"]))
            op = op[np.arange(width*len(ix)) % 3 != 2]
        pieces.append(op)
        for matrix in pieces:
            full, target, precision = next(model)
            mismatch = (matrix@a-full[:, :job.B.shape[1]]).data
            require(np.max(abs(mismatch), initial=0.) < .003, "different contour derivative")
            yield SimpleNamespace(j=j, xyz=xyz, ref=uv, matrix=matrix, obs=target, weight=precision)
    require(next(model, None) is None, "missing contour measurements")


def probe_camera(cam, t, spatial):
    if not spatial:
        return replace(cam, time=t)
    rig = cam.rig.copy()
    rig[37] = 0.
    return replace(cam, time=t, rig=rig)


def ray_grid(job, spatial=False):
    """Invert a sensor grid at two fixed scene depths. These are regularisation probes only."""
    from scipy.sparse import diags, eye
    c, g = probe_camera(job.c, job.c.time, spatial), job.g
    raw = next(x for x in job.data if x.name == "current")
    depth = np.percentile(raw.depth, [25., 75.])/job.m
    require(np.min(depth) > 0., "non-positive probe depth")
    t = np.sort(np.r_[c.time, .5*(c.time[1:]+c.time[:-1])])
    pixels = np.array([[959.5, 539.5], [239.5, 179.5], [1679.5, 179.5], [239.5, 899.5], [1679.5, 899.5]])
    count = len(pixels)*len(depth)
    j = np.repeat(np.arange(len(t)), count)
    xy = np.tile(pixels, (len(t)*len(depth), 1))
    pose = c.pose(g.core, t[j]+c.rig[37]*(xy[:, 1]/1079.-.5))
    require(not pose["status"].any(), "missing ray halo")
    z = pose["zoom_log_ratio"]
    rig = c.rig
    cx = rig[26:28]+z[:, None]*rig[29:31]
    target = (xy-cx)/np.c_[pose["fx"], pose["fy"]]
    h = np.maximum(rig[38]-pose["log_f"], 0.)**2
    k1 = rig[31]+rig[32]*z+rig[39]*h
    k2 = rig[33]+rig[34]*z+rig[40]*h
    p1, p2 = rig[35]+rig[41]*h, rig[36]+rig[42]*h
    x, y = target.T.copy()
    for _ in range(9):
        r = x*x+y*y
        s = 1.+r*(k1+k2*r)
        a = 2.*k1+4.*k2*r
        ex = x*s+2.*p1*x*y+p2*(r+2.*x*x)-target[:, 0]
        ey = y*s+2.*p2*x*y+p1*(r+2.*y*y)-target[:, 1]
        xx = s+x*x*a+2.*p1*y+6.*p2*x
        yy = s+y*y*a+2.*p2*x+6.*p1*y
        cross = x*y*a+2.*p1*x+2.*p2*y
        det = xx*yy-cross**2
        require(np.all(det > 0.), "unsafe inverse ray")
        x -= (yy*ex-cross*ey)/det
        y -= (xx*ey-cross*ex)/det
    d = np.tile(np.repeat(depth, len(pixels)), len(t))
    xyz = pose["centre"]+np.einsum("nji,nj->ni", pose["rotation"], np.c_[x*d, y*d, d])
    q = c.project(g.core, j, xyz, times=t[j])
    require(not q["status"].any() and np.max(abs(q["uv"]-xy)) < .002, "grid projection mismatch")
    n = len(xy)*2
    step = 2*count
    change = diags([-np.ones(n-step), np.ones(n-step)], [0, step], shape=(n-step, n), format="csr")
    op = sparse.vstack([eye(n), change*np.sqrt(2.)/job.v.settings["motion_px"]], format="csr")/np.sqrt(count)
    return SimpleNamespace(j=j, t=t, xyz=xyz, ref=q["uv"], op=op, depth=depth*job.m, count=count)


def prepare(v, out, ctx, cfg):
    job = source.prepare(v, ctx, cfg, out)
    proof = None
    if v.name in cfg["focus"]:
        proof = source.evidence(job, cfg, out)
    job = source.weighted(job, proof)
    job.witness = proof
    job.ice = {}
    if v.name == cfg["focus"][1]:
        job.ice = source.companion(job, cfg, out)
        job = source.combine(job, job.ice)
    job.parent = source.restore(out.parent/"focal_transfer"/"solution"/"adaptive"/(v.name+".npz"), job)
    job.initial = state(job, job.parent)
    job.contours = list(contours(job))
    job.grid = ray_grid(job)
    job.spatial = ray_grid(job, spatial=True)
    job.anchor = base.house.equations(v)["P"].tocsr()
    return job


def materials(row):
    if row.name in ("archive", "bands", "arc", "renew", "scan", "exterior"):
        return np.full(len(row.j), row.name, dtype="U16")
    labels = np.array([p["label"].partition(":")[0] for p in row.g.paths.values()])[row.pid]
    return np.where(row.group == 0, np.where(np.isin(labels, ["ice.R3", "ice.F2", "ice.B1", "ice.B2"]),
                                              labels, "ice_other"),
                    np.where(row.group == 1, np.where(abs(row.n[:, 0]) > .5, "deck", labels), "print"))


def linearize(job, delta, local, policy, *, detail=False):
    """Profile every PTZ knot. Keep the signed pull from each material along the same profiled directions."""
    cam = base.moved(job.c, job.m, delta, job.B, local)
    old = policy == "legacy"
    rays = policy in ("rays", "spatial")
    size = len(local)
    h = np.zeros((base.N, base.N))
    cross = np.zeros((size, base.N))
    b = np.zeros(base.N)
    k = sparse.eye(size, format="csr")*.01
    rhs = -k@local
    if not rays:
        k = k+job.anchor
        rhs -= job.anchor@local
    pulls = {}
    if detail:
        pulls["PTZ_trust"] = np.r_[rhs, b]
    if old:
        extra = job.rhs-(job.prior-k)@local
        rhs += extra
        k = job.prior
        if detail:
            pulls["contour"] = np.r_[extra, b]

    def add(a, d, y, w, group):
        nonlocal k
        m = a.T.multiply(w).tocsr()
        k = k+m@a
        rhs[:] += m@y
        cross[:] += m@d
        h[:] += d.T@(d*w[:, None])
        b[:] += d.T@(w*y)
        if not detail:
            return
        if isinstance(group, str):
            pulls.setdefault(group, np.zeros(size+base.N))[:] += np.r_[m@y, d.T@(w*y)]
        else:
            keys, ix = np.unique(group, return_inverse=True)
            select = sparse.csr_matrix((w*y, (ix.ravel(), np.arange(len(y)))), shape=(len(keys), len(y)))
            raw = np.column_stack([(select@a).toarray(), select@d])
            for key, contribution in zip(keys, raw):
                pulls.setdefault(str(key), np.zeros(size+base.N))[:] += contribution

    for row in job.data:
        group = materials(row) if detail else None
        for first in range(0, len(row.j), base.house.ROW_BATCH):
            ii = np.arange(first, min(first+base.house.ROW_BATCH, len(row.j)))
            fixed = row.fixed[ii]
            n = row.n[ii].copy()
            n[fixed] = [1., 0.]
            n = np.vstack([n, np.tile([0., 1.], (fixed.sum(), 1))])
            ii = np.r_[ii, ii[fixed]]
            uv, a, d = base.response(row.g, cam, row.j[ii], row.xyz[ii], n, job.m, job.B)
            y = np.sum((row.uv[ii]-uv)*n, axis=1)
            y, w = base.guard_loss(y, row.weight[ii], None)
            add(a, d, y, w, group[ii] if detail else None)
    for row, op, observed, sigma, tag in job.aux:
        uv, a, d = base.response(row.g, cam, row.j, row.xyz, row.n, job.m, job.B)
        y = observed-op@np.sum(row.n*(uv-row.uv), axis=1)
        add(op@a, op@d, y, 1./(sigma**2*np.hypot(1., y/(2.*sigma))), tag)
    if not old:
        for r in job.contours:
            uv, a, d = projections(job, cam, r.j, r.xyz)
            y = r.obs-r.matrix@(uv-r.ref).ravel()
            add(r.matrix@a, r.matrix@d, y, r.weight, "contour")
    if rays:
        spatial = policy == "spatial"
        r = job.spatial if spatial else job.grid
        uv, a, d = projections(job, probe_camera(cam, r.t, spatial), r.j, r.xyz)
        if spatial:
            d[:, 0] = 0.
        y = r.op@(r.ref-uv).ravel()
        add(r.op@a, r.op@d, y, np.ones(len(y)), "ray_trust")
    sol = splu(k.tocsc()).solve(np.c_[rhs, -cross])
    h += cross.T@sol[:, 1:]
    b -= cross.T@sol[:, 0]
    require(np.isfinite(h).all() and np.isfinite(sol).all(), "invalid profile")
    if detail:
        pull = {name:p[size:]+sol[:, 1:].T@p[:size] for name,p in pulls.items()}
        require(np.allclose(sum(pull.values()), b, atol=2.e-5, rtol=1.e-8), "lost material pull")
        return h, b, sol, pull
    return h, b, sol


def objective(job, cam, local, policy):
    """Nonlinear robust objective using the same weights as the profiled system."""
    if policy == "legacy":
        cost = .5*local@(job.prior@local)-job.rhs@local
    else:
        cost = .005*(local@local)
        if policy in ("rays", "spatial"):
            spatial = policy == "spatial"
            r = job.spatial if spatial else job.grid
            p = probe_camera(cam, r.t, spatial).project(job.g.core, r.j, r.xyz)
            require(not p["status"].any(), "invalid grid")
            diff = r.op@(p["uv"]-r.ref).ravel()
            cost += .5*(diff@diff)
        else:
            cost += .5*local@(job.anchor@local)
        for r in job.contours:
            p = cam.project(job.g.core, r.j, r.xyz)
            require(not p["status"].any(), "invalid contour")
            y = r.obs-r.matrix@(p["uv"]-r.ref).ravel()
            cost += .5*(r.weight@y**2)
    for row in job.data:
        p = cam.project(row.g.core, row.j, row.xyz)
        require(not p["status"].any(), "invalid projection")
        diff = row.uv-p["uv"]
        y = np.sum(row.n*diff, axis=1)
        i = row.fixed
        y[i] = diff[i, 0]
        cost += 9.*np.sum(np.hypot(1., row.weight*y/3.)-1.)
        cost += 9.*np.sum(np.hypot(1., row.weight[i]*diff[i, 1]/3.)-1.)
    for row, op, obs, sigma, _ in job.aux:
        p = cam.project(row.g.core, row.j, row.xyz)
        require(not p["status"].any(), "invalid relative term")
        y = obs-op@np.sum(row.n*(p["uv"]-row.uv), axis=1)
        cost += 4.*np.sum(np.hypot(1., y/(2.*sigma))-1.)
    return cost


def start(jobs, cfg, shared):
    maps, ref, precision = source.system(jobs, cfg, "adaptive")
    offset = np.zeros((len(jobs), base.N))
    offset[:, 0] = [j.c.rig[37]*1000. for j in jobs]
    x = ref.copy()
    x[:base.N] = shared
    for j, m, anchor in zip(jobs, maps, offset):
        x[base.N:] += m[:, base.N:].T@(j.initial[0]+anchor-shared)
    for j, m, anchor in zip(jobs, maps, offset):
        require(np.allclose(m@x-anchor, j.initial[0], atol=1.e-9), "unmatched physical start")
    return maps, ref, precision, offset, x, [j.initial[1] for j in jobs]


def optimize(jobs, pool, cfg, shared, mode, inflation):
    """Re-profile from exactly the saved continuous solution. Keep every original three-sigma limit."""
    maps, ref, precision, offsets, x, local = start(jobs, cfg, shared)
    policy = {"cluster":"spatial", "scaled":"contour"}.get(mode, mode)
    require((inflation is not None) == (mode in ("cluster", "scaled")), "inconsistent precision")
    factors = 1./inflation if inflation is not None else np.ones(len(jobs))
    history = []
    indices = range(len(jobs))

    def camera(i):
        j = jobs[i]
        return base.moved(j.c, j.m, maps[i]@x-offsets[i], j.B, local[i])

    def system(i):
        h, b, s = linearize(jobs[i], maps[i]@x-offsets[i], local[i], policy)
        return h*factors[i], b*factors[i], s

    def score(i):
        return objective(jobs[i], cameras[i], local[i], policy)*factors[i]

    def total():
        return sum(pool.map(score, indices))+.5*precision@(x-ref)**2

    cameras = list(map(camera, indices))
    cost = total()
    for k in range(cfg["iterations"]):
        parts = list(pool.map(system, indices))
        dx = base.step(parts, maps, x, ref, precision, cfg["readout_interval_ms"])
        dl = [sol@np.r_[1., m@dx] for (_,_,sol),m in zip(parts, maps)]
        prev, saved = x, local
        start_cost = cost
        for fraction in (1., .5, .25, .125, .0625, .03125, .015625, 0.):
            x = prev+fraction*dx
            local = [a+fraction*b for a,b in zip(saved, dl)]
            cameras = list(map(camera, indices))
            margin = min(base.optics.disk_margin(c.rig, base.optics.zoom_interval(c), steps=128)[0] for c in cameras)
            if margin > 0.:
                new = total()
                if new <= cost:
                    cost = new
                    break
        require(margin > 0. and np.isfinite(cost) and cost <= start_cost, "invalid physical step")
        hits = abs(x-ref)*np.sqrt(precision) >= 2.99999
        history.append(dict(mode=mode, iteration=k+1, fraction=fraction, margin=margin, before=start_cost, after=cost,
                            common=int(hits[1:base.N].sum()), local=int(hits[base.N:].sum()),
                            **dict(zip(base.PARAMS, x))))
        print(mode, k+1, "ms", round(x[0], 4), "hits", history[-1]["local"], "step", fraction,
              "reduction", round(start_cost-cost, 3), flush=True)
        if not fraction:
            break
    return cameras, history


def checkpoint(jobs, pool, out, cfg, mode, inflation=None):
    folder = out/"solution"/mode
    require(folder.resolve() == folder, "invalid candidate path")
    folder.mkdir(exist_ok=True, parents=True)
    parent = out.parent/"focal_transfer"
    path = parent/"solution"/"adaptive"/"fit.json"
    shared = np.array([read(path)["history"][-1][k] for k in base.PARAMS])
    code = base.motion.local.source_key(state, projections, contours, probe_camera, ray_grid, prepare, materials,
                                        linearize, objective, start, optimize)
    key = dict(parent=digest(parent/"summary.json"), solver=code, mode=mode,
               inflation=None if inflation is None else inflation.tolist())
    receipt = folder/"fit.json"
    paths = [folder/(j.v.name+".npz") for j in jobs]
    if receipt.exists():
        z = read(receipt)
        require(z["key"] == key and z["hashes"] == {p.name:digest(p) for p in paths}, "different rig trial")
        cameras = [source.restore(p, j) for p,j in zip(paths,jobs)]
        history = z["history"]
    else:
        cameras, history = optimize(jobs, pool, cfg, shared, mode, inflation)
        for job, cam in zip(jobs, cameras):
            base.save_candidate(job, out, cam, mode)
        save_json(receipt, dict(key=key, hashes={p.name:digest(p) for p in paths}, history=history))
    return cameras, history, paths+[receipt]


def score_inflation(job, response, seconds):
    """Compare independent row scores with scores summed over a material in one PTZ correction interval.

    Use the same profiled physical directions on the two sides. This is a sensitivity estimate, with
    a single scalar per shot. The original pixels, robust weights and sub-frame controls are unchanged.
    """
    from collections import defaultdict

    cam = job.parent
    total = np.zeros(base.N)
    combined = defaultdict(lambda:np.zeros(base.N))
    count = 0
    for row in job.data:
        labels, material = np.unique([p["label"].partition(":")[0] for p in row.g.paths.values()],
                                     return_inverse=True)
        material = material.ravel()[row.pid]
        for first in range(0, len(row.j), base.house.ROW_BATCH):
            ii = np.arange(first, min(first+base.house.ROW_BATCH, len(row.j)))
            fixed = row.fixed[ii]
            n = row.n[ii].copy()
            n[fixed] = [1., 0.]
            n = np.vstack([n, np.tile([0., 1.], (fixed.sum(), 1))])
            ii = np.r_[ii, ii[fixed]]
            j = row.j[ii]
            uv, a, d = base.response(row.g, cam, j, row.xyz[ii], n, job.m, job.B)
            y = np.sum(n*(row.uv[ii]-uv), axis=1)
            _, w = base.guard_loss(y, row.weight[ii], None)
            derivative = d+a@response
            score = derivative*(w*y)[:, None]
            total += np.sum(score**2, axis=0)
            ticks = cam.pts[j]-cam.pts[0]
            num, den = job.v.w["tb"]
            interval = np.floor(ticks*num/(seconds*den)+1.e-9).astype(np.int64)
            codes, inv = np.unique(interval*len(labels)+material[ii], return_inverse=True)
            m = sparse.csr_matrix((np.ones(len(j)), (inv.ravel(), np.arange(len(j)))), shape=(len(codes), len(j)))
            for k, value in zip(codes, m@score):
                t, label = divmod(int(k), len(labels))
                combined[t, str(labels[label])] += value
            count += len(j)
    pooled = np.sum(np.square(list(combined.values())), axis=0)
    ratio = np.divide(pooled, total, out=np.zeros_like(total), where=total>1.e-10)
    active = total > 1.e-10
    require(active.any() and np.isfinite(ratio).all(), "missing score groups")
    return max(1., float(np.median(ratio[active]))), len(combined), count, ratio


def profile(job):
    blocks = {}
    for mode in ("legacy", "contour", "rays", "spatial"):
        h, b, sol, pull = linearize(job, *job.initial, mode, detail=True)
        blocks[mode] = (h, b, pull)
        if mode == "legacy":
            original = base.normals(job, *job.initial)
            require(all(np.allclose(a, b0, rtol=1.e-8, atol=1.e-6) for a,b0 in zip((h,b,sol), original)),
                    "legacy Schur mismatch")
    scores = score_inflation(job, sol[:, 1:], job.v.settings["step_seconds"])
    return blocks, scores


def profiles(jobs, pool, out):
    """Small reproducible snapshot of the Schur blocks and material forces at the saved reference."""
    path = out/"profiles.npz"
    code = base.motion.local.source_key(profile, score_inflation, state, projections, contours, probe_camera, ray_grid, prepare,
                                        materials, linearize)
    key = dict(parent=digest(out.parent/"focal_transfer"/"summary.json"), code=code,
               names=[j.v.name for j in jobs])
    receipt = out/"profiles.json"
    if receipt.exists():
        z = read(receipt)
        require(z["key"] == key and z["sha256"] == digest(path), "different profile evidence")
    else:
        blocks, scores = zip(*pool.map(profile, jobs))
        modes = list(blocks[0])
        labels = sorted(set().union(*(v[2] for block in blocks for v in block.values())))
        h = np.array([[b[m][0] for m in modes] for b in blocks])
        rhs = np.array([[b[m][1] for m in modes] for b in blocks])
        forces = np.array([[[b[m][2].get(k, np.zeros(base.N)) for k in labels] for m in modes] for b in blocks])
        kappa, groups, counts, ratios = zip(*scores)
        base.house.save(path, names=np.array(key["names"]), modes=np.array(modes), labels=np.array(labels),
                        H=h, rhs=rhs, forces=forces, inflation=np.array(kappa), groups=np.array(groups),
                        counts=np.array(counts), ratios=np.array(ratios), order=np.array(base.PARAMS))
        save_json(receipt, dict(key=key, sha256=digest(path)))
    return arrays(path), [path, receipt]


FAMILIES = dict(readout=[0], pivot=[1, 2, 3], forward=[4], pupil=[5], aspect=[6],
                wide=[7, 8, 9, 10], radial=[11], radial_zoom=[12], tangential=[13, 14])


def decompose(job, camera, trial):
    """Integrate the row-time Jacobian from the working camera, holding each actual UV and station fixed."""
    delta, local = state(job, camera)
    row = next(r for r in job.data if r.name == "current")
    labels = np.array([p["label"] for p in row.g.paths.values()])[row.pid]
    raw = np.isin(labels, ["ice.R3:outer", "ice.F2:outer", "ice.B1:segment0", "ice.B2:segment0",
                           "board.top", "board.bottom"]) | (row.group == 2)
    use = raw & ~row.fixed
    target = np.where(row.group == 2, "print", labels)
    target[(labels == "board.top") & (abs(row.n[:, 0]) > .5)] = "deck"
    target = target[use]
    r = source.subset(row, use)
    nodes, weights = np.polynomial.legendre.leggauss(3)
    shift = np.zeros((len(r.j), base.N+1))
    for node, weight in zip(nodes, weights):
        t = .5*(1.+node)
        cam = base.moved(job.c, job.m, t*delta, job.B, t*local)
        for first in range(0, len(r.j), base.house.ROW_BATCH):
            s = slice(first, first+base.house.ROW_BATCH)
            _, a, d = base.response(r.g, cam, r.j[s], r.xyz[s], r.n[s], job.m, job.B)
            shift[s, :-1] += .5*weight*d*delta
            shift[s, -1] += .5*weight*(a@local)
    y = base.residuals(r, [job.c, camera])
    error = abs(shift.sum(1)-(y[:, 0]-y[:, 1]))
    contributions = {k:shift[:, ix].sum(1) for k,ix in FAMILIES.items()}
    contributions["ptz"] = shift[:, -1]
    for label in np.unique(target):
        take = target == label
        drift = np.column_stack([v[take] for v in contributions.values()])
        before, after = y[take].T
        size = np.sqrt(np.mean(drift**2, axis=0))
        total = np.sqrt(np.mean((before-after)**2))
        info = dict(name=job.v.name, mode=trial, material=label, n=int(take.sum()),
                    all_rms=total, sum_rms=size.sum(), max_closure=float(error[take].max()),
                    before=np.percentile(abs(before), 95), after=np.percentile(abs(after), 95))
        # Exact change in mean squared normal error, up to the reported quadrature closure.
        gain = np.mean(drift*(before+after)[:, None], axis=0)
        for k, mag, credit in zip(contributions, size, gain):
            yield dict(info, component=k, shift_rms=mag, mse_reduction=credit)


def pressure(jobs, z, cfg, shared):
    """Profiled scores and curvature in prior-standardised coordinates, with original limits unchanged."""
    scale = np.r_[cfg["shared_sigma"][0], cfg["programme_sigma"]]
    for i, job in enumerate(jobs):
        d = job.initial[0].copy()
        d[0] = shared[0]
        prior = (d-shared)/scale
        for p, mode in enumerate(z["modes"]):
            h = z["H"][i, p]*scale[:, None]*scale
            h = .5*(h+h.T)
            info = np.maximum(np.diag(h), 0.)
            corr = h/np.sqrt(np.maximum(info[:, None]*info, 1.e-24))
            np.fill_diagonal(corr, 0.)
            cond = 1./np.diag(np.linalg.inv(h+np.eye(len(h))))-1.
            scores = z["forces"][i, p]*scale
            for k in range(1, base.N):
                near = np.argmax(abs(corr[k]))
                pull = scores[:, k]
                a, b = pull.argmax(), pull.argmin()
                yield dict(name=job.v.name, mode=mode, parameter=base.PARAMS[k], sigma=prior[k],
                           hit=int(abs(prior[k]) >= 2.99999), outward=np.sign(prior[k])*(sum(pull)-prior[k]),
                           information=info[k], conditional=cond[k], coupled=base.PARAMS[near],
                           correlation=corr[k, near], forward_pupil=corr[4,5], radial_zoom=corr[11,12],
                           most_positive=z["labels"][a], positive=pull[a],
                           most_negative=z["labels"][b], negative=pull[b],
                           **{"score_"+name:val for name,val in zip(z["labels"], pull)})


def bound_rows(jobs, cams, cfg, log, mode):
    shared = np.array([log[-1][k] for k in base.PARAMS])
    for job, cam in zip(jobs, cams):
        r = base.rig_report(job, cam, mode)
        inc = (np.array([r[k] for k in base.PARAMS[1:]])-shared[1:])/cfg["programme_sigma"]
        require(np.max(abs(inc)) < 3.00001, "bounds violated")
        r["hits"] = int((abs(inc) >= 2.99999).sum())
        r["terms"] = " ".join(k for k,v in zip(base.PARAMS[1:], inc) if abs(v) >= 2.99999)
        yield r


MODES = ("legacy", "contour", "rays", "spatial", "scaled", "cluster")
EVAL = ("working", "adaptive", *MODES)
REPLAY = ("working", "control", "previous", "adaptive", "cluster", "spatial", "scaled")


def rename(records):
    modes = dict(zip(base.COLUMNS, REPLAY))

    def column(key):
        prefix, sep, rest = key.partition("_")
        return modes.get(prefix, prefix)+sep+rest
    return [{column(k):v for k,v in r.items()} for r in records]


def direct(job, cameras):
    d = next(r for r in job.data if r.name == "current")
    z = base.residuals(d, cameras).astype(np.float32)
    groups = {k:z[d.group == i] for i,k in enumerate(("ice", "rail", "print")) if np.any(d.group == i)}
    labels = np.array([p["label"] for p in d.g.paths.values()])[d.pid]
    for label in ("ice.R3:outer", "ice.F2:outer", "ice.B1:segment0", "ice.B2:segment0"):
        if (labels == label).any():
            groups[label] = z[labels == label]
    pairs = list(base.matched_depth(d, z))
    for a, key in enumerate(("depth_x", "depth_y")):
        p = [value for axis, _, _, value in pairs if axis == a]
        if p:
            groups[key] = np.vstack(p)
    return groups


def aggregate(jobs, samples):
    for field in ("all", "pg", "name"):
        groups = [getattr(j.v, field, "all") for j in jobs]
        for group in sorted(set(groups)):
            subset = [s for s,k in zip(samples, groups) if k == group]
            for target in sorted(set().union(*subset)):
                arr = np.vstack([s[target] for s in subset if target in s])
                yield base.score(dict(group=group, target=target), arr, EVAL)


def focus(job, cams):
    name = job.v.name
    proof = job.witness
    targets = dict(job.ice)
    if proof is not None:
        for k in np.unique(proof.code):
            targets[source.FACETS[k]] = proof
        if "outer" in targets:
            targets.update(outer_oblique=proof, outer_flat=proof)
    cache = {}
    for target, sample in targets.items():
        row = sample.row
        if id(row) not in cache:
            cache[id(row)] = base.residuals(row, cams)
        err = cache[id(row)]
        if target in source.FACETS:
            group = sample.code == source.FACETS.index(target)
        elif target.startswith("outer_"):
            group = (abs(row.n[:, 0]) > .13) == (target == "outer_oblique")
        else:
            group = np.ones(len(err), bool)
        for domain, mask in (("raw", group), ("verified", group & sample.verified)):
            if mask.any():
                info = dict(name=name, target=target, domain=domain, exposures=len(np.unique(row.j[mask])))
                yield base.score(info, err[mask], EVAL)
                if domain == "verified" and sample is proof:
                    yield base.score(dict(info, domain="gradient_peak"), err[mask]+sample.signal[mask, 2, None], EVAL)
    for feature, readings, values in base.outlines(job, cams):
        yield base.score(dict(name=name, target=feature, domain="outside",
                              exposures=len({r["frame"] for r in readings})), values, EVAL)


def comparison(records, old, keys):
    by_key = {tuple(r[k] for k in keys):r for r in records}
    require(len(by_key) == len(records) == len(old), "trial population mismatch")
    for prior in old:
        key = tuple(prior[k] for k in keys)
        r = by_key[key]
        require(r["n"] == int(prior["n"]) and all(
            abs(r["adaptive_"+s]-float(prior["adaptive_"+s])) < 3.e-5 for s in ("median","p95")),
                ("different reference", key))
    return len(old)


def effects(jobs, z):
    for i,job in enumerate(jobs):
        yield dict(name=job.v.name, groups=int(z["groups"][i]), rows=int(z["counts"][i]),
                   inflation=z["inflation"][i], step_seconds=job.v.settings["step_seconds"],
                   **dict(zip(base.PARAMS, z["ratios"][i])))


def summary_counts(table, rigs, z):
    result = {}
    for i, mode in enumerate(z["modes"]):
        bound = [r for r in table if r["mode"] == mode and r["hit"]]
        unique = {r["name"]:r for r in table if r["mode"] == mode}.values()
        pull = z["forces"][:, i, :, 0].sum(0)
        result[str(mode)] = dict(outward=sum(int(r["outward"] > 0.) for r in bound),
                                 weak=sum(int(r["conditional"] < 1.) for r in bound),
                                 coupled={k:sum(int(abs(r[k]) > .95) for r in unique)
                                          for k in ("radial_zoom","forward_pupil")},
                                 timing_score=float(pull.sum()), timing_terms=dict(zip(z["labels"], pull)))
    return dict(profile=result, local_bounds={m:sum(r["hits"] for r in rigs if r["mode"] == m)
                                               for m in ("adaptive", *MODES)})


def execute(views, root, out, workers):
    parent = out.parent/"focal_transfer"
    prior = read(parent/"summary.json")
    cfg = read(root/"ptz_focal_transfer.json")
    ctx = base.context(root, out, read(root/"ptz_panel_depth.json"))
    before = read(out.parent/"panel_blur"/"summary.json")
    load = base.motion.base.corners.read_rows
    ctx.reference = load(out.parent/"panel_blur"/"metrics.csv")
    selected = [v for v in views if v.mount == ctx.cfg["mount"]]
    names = [v.name for v in selected]
    focus_names = [cfg["review"]["shot"], *cfg["focus"]]
    require(set(focus_names) <= set(names) and len(set(names)) == len(names) and
            {v.pg for v in views} == {v.pg for v in selected}, "incomplete rig cohort")
    files = [out/"identities.csv", out/"source.npz"]
    ref = read(parent/"solution"/"adaptive"/"fit.json")["history"]
    shared = np.array([ref[-1][k] for k in base.PARAMS])
    history, rigs = [], []
    cameras = {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = list(pool.map(lambda v:prepare(v, out, ctx, cfg), selected))
        by_name = dict(zip(names, jobs))
        for j in jobs:
            if j.witness is not None:
                files.append(j.witness.path)
            files.extend(p.path for p in j.ice.values())
        require(all(digest(p) == digest(parent/p.name) for p in files), "different source measurements")
        require(by_name[focus_names[0]].review == prior["identities"], "different identity decisions")
        z, data = profiles(jobs, pool, out)
        files.extend(data)
        forces = list(pressure(jobs, z, ctx.cfg, shared))
        rigs.extend(bound_rows(jobs, [j.parent for j in jobs], ctx.cfg, ref, "adaptive"))
        for j in jobs:
            cameras[j.v.name] = dict(working=j.c, adaptive=j.parent)
        for mode in MODES:
            factors = z["inflation"] if mode in ("scaled", "cluster") else None
            cams, log, data = checkpoint(jobs, pool, out, ctx.cfg, mode, factors)
            history.extend(log)
            files.extend(data)
            rigs.extend(bound_rows(jobs, cams, ctx.cfg, log, mode))
            for j,cam in zip(jobs, cams):
                cameras[j.v.name][mode] = cam
            print("trial", mode, log[-1]["readout_ms"], log[-1]["local"], flush=True)

        def ordered(job, modes):
            return [cameras[job.v.name][m] for m in modes]

        def evaluate(job):
            return direct(job, ordered(job, EVAL))

        def replay(v):
            j = by_name.get(v.name)
            test = ordered(j, REPLAY[3:]) if j is not None else None
            return base.audit(v, out, j, test, ctx)

        direct_rows = list(aggregate(jobs, list(pool.map(evaluate, jobs))))
        targets = [by_name[n] for n in focus_names]
        detail = [r for j in targets for r in focus(j, ordered(j, EVAL))]
        focus_checks = comparison(detail, load(parent/"focus.csv"), ("name", "target", "domain"))
        jac = [base.physical_check(j, cameras[j.v.name]["cluster"]) for j in targets]
        require(max(x for r in jac for k,x in r.items() if k != "name") < .001, "physical derivative mismatch")

        def split(j):
            return [r for m in REPLAY[3:] for r in decompose(j, cameras[j.v.name][m], m)]

        shifts = [row for part in pool.map(split, targets) for row in part]
        tables = dict(direct=direct_rows, focus=detail, jacobian=jac, history=history, rig=rigs, pressure=forces,
                      precision=list(effects(jobs, z)), displacement=shifts)
        for k, records in tables.items():
            path = out/(k+".csv")
            csv_file(path, records)
            files.append(path)
        print("replay source and midpoints", len(views), flush=True)
        tested = list(pool.map(replay, views))
    metrics = list(base.metrics(tested))
    totals = base.validate(tested, before, ctx, metrics, by_name)
    totals["prior_checks"] = comparison(rename(metrics), load(parent/"metrics.csv"), ("group", "target"))
    totals["focus_checks"] = focus_checks
    totals["zero_precision"] = totals.pop("upstream_zero")
    totals["upstream_zero"] = prior["totals"]["upstream_zero"]
    require(all(v == prior["totals"][k] for k,v in totals.items() if k not in ("prior_checks", "focus_checks")),
            "incomplete ledger")
    totals.update(contour_rows=sum(len(r.obs) for j in jobs for r in j.contours),
                  contour_shots=sum(bool(j.contours) for j in jobs))
    tables = dict(metrics=metrics, secondary=source.batch_metrics(tested, by_name), clock=[r for r, _, _ in tested],
                  outside=[r for _,_,(rows,_) in tested for r in rows], drift=[r for _,_,(_,rows) in tested for r in rows])
    for k, rows in tables.items():
        path = out/(k+".csv")
        csv_file(path, rename(rows))
        files.append(path)
    return dict(totals=totals, field_fixed=True, registered=False, replay=REPLAY, diagnostic_only=["rays"],
                readout_ms=dict(adaptive=shared[0], **{r["mode"]:r["readout_ms"] for r in history}),
                max_closure=max(r["max_closure"] for r in shifts), **summary_counts(forces, rigs, z)), files


def run(args):
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    source.run(args)
    views, ref = base.motion.local.view_pool(args)
    out = (ref/"opening_joint"/"separation").resolve()/"rig_balance"
    require(out.resolve() == out and (out/"solution").resolve() == out/"solution", "invalid rig trial path")
    out.mkdir(exist_ok=True)
    stamp = dict(parent=digest(out.parent/"focal_transfer"/"summary.json"), session=digest(Path(__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        report = read(receipt)
        require(report["key"] == stamp and all(digest(out/k) == h for k,h in report["hashes"].items()),
                "different rig evidence")
    else:
        report, files = execute(views, root, out, args.workers)
        save_json(receipt, dict(key=stamp, hashes={p.relative_to(out).as_posix():digest(p) for p in files}, **report))
    print("rig validation", report["totals"], report["readout_ms"], report["local_bounds"], flush=True)
    return 0
