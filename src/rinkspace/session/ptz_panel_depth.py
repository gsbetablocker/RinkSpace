"""Profile a physical camera through all observations and continuous, native-clock spline increments."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import ptz_panel_blur as previous, ptz_panel_motion as motion, ptz_panel_join as panel
from . import ptz_house_fit as house, ptz_grazing_fit as grazing
from ..review import ptz_panel_depth as image, ptz_optics_limits as optics
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


# The first variable is an absolute shared row readout. Others are increments on each surveyed rig.
PARAMS = ("readout_ms", "pivot_x_cm", "pivot_y_cm", "height_cm", "forward_cm", "pupil_cm",
          "aspect_milli", "wide_k1", "wide_k2", "wide_p1", "wide_p2", "k1", "k1_zoom", "p1", "p2")
UNITS = np.array([.001, .01, .01, .01, .01, .01, .001, .01, .02, .001, .001, .025, .025, .001, .001])
SLOTS = [37, 15, 16, 17, 20, 22, 28, 39, 40, 41, 42, 31, 32, 35, 36]
N = len(PARAMS)


def moved(c, metres, delta, B, local):
    rig = c.rig.copy()
    change = delta*UNITS
    change[1:6] /= metres
    rig[SLOTS] += change
    return replace(c, rig=rig, ctrl=c.ctrl+(B@local).reshape(c.ctrl.shape))


def response(g, c, j, xyz, normal, metres, B):
    """Derivatives evaluated at the implicit source row. Lens terms include the row-time feedback."""
    uv, times, partial = grazing.derivatives(g, c, j, xyz, normal, np.zeros(len(j), bool), metres)
    local = house.local_design(c, times, partial[:, :3], B)
    pose = c.pose(g.core, times)
    camera = np.einsum("nij,nj->ni", pose["rotation"], xyz-pose["centre"])
    x, y = camera[:, 0]/camera[:, 2], camera[:, 1]/camera[:, 2]
    r = x*x+y*y
    # Differentiate exposure time on this shot only. A shift in the vertical coordinate
    # induces an additional tau/1079 seconds of row time per pixel.
    t = c.time[j]
    t1 = np.where(t+1.e-6 <= c.time[-1], t+1.e-6, t-1.e-6)
    q = c.project(g.core, j, xyz, times=t1)
    require(not q["status"].any(), "invalid row derivative")
    speed = np.sum(normal*(q["uv"]-uv), axis=1)/(t1-t)
    nx = normal[:, 0]*pose["fx"]
    ny = (normal[:, 1]+speed*c.rig[37]/1079.)*pose["fy"]
    u, v = nx*x, ny*y
    hinge = np.maximum(0., c.rig[38]-pose["log_f"])**2
    radial = (u+v)*r
    z = pose["zoom_log_ratio"]
    # Aspect multiplies the already distorted image coordinates.
    x0, y0 = uv[:, 0]-c.rig[26]-z*c.rig[29], uv[:, 1]-c.rig[27]-z*c.rig[30]
    aspect = .5*(normal[:, 0]*x0-ny*y0/pose["fy"])
    p1 = nx*2*x*y+ny*(r+2*y*y)
    p2 = nx*(r+2*x*x)+ny*2*x*y
    lens = np.c_[aspect, radial*hinge, radial*r*hinge, p1*hinge, p2*hinge, radial, radial*z, p1, p2]
    D = np.c_[speed*(uv[:, 1]/1079.-.5)*UNITS[0], partial[:, 3:8], lens*UNITS[6:]]
    require(np.isfinite(D).all(), "invalid physical derivatives")
    return uv, local, D


def sample(g, c, a, st, name, metres, house_label):
    xyz, tangent, _ = house.support(g, a, st, house_label)
    j = a["frame"]
    point = c.project(g.core, j, xyz, jac=True)
    require(not point["status"].any(), "invalid material projection")
    direction = np.einsum("nij,nj->ni", point["jacobian_xyz"], tangent)
    normal = panel.base.depth.anchors.normalize(direction)
    pose = c.pose(g.core, c.time[j])
    depth = np.sum((xyz-pose["centre"])*pose["rotation"][:, 2], axis=1)*metres
    pid = a["path"].astype(int)
    kind = np.array([p["kind"] for p in g.paths.values()])[pid]
    group = np.where(kind < 7, 0, kind-6)
    return SimpleNamespace(g=g, name=name, j=j, xyz=xyz, uv=a["uv"], n=normal, start=point["uv"],
                           weight=a["weight"], fixed=a["fixed"], depth=depth, group=group, pid=pid)


def sites(v, g, c, out, cfg, spec, risk, block):
    """Rebuild all original material decisions, respecting the upstream zero precision ledger."""
    choices = panel.arc.decisions(v, out.parent/"identity", risk)
    work, scans, conflicts, bands = [], [], [], {}

    def add(key, sites):
        if sites:
            j, pid, x, y, s, weight = np.asarray(sites).T
            extra = dict(frame=j.astype(int), path=pid.astype(int), uv=np.c_[x, y], weight=weight,
                         fixed=np.zeros(len(s), bool), keep=np.ones(len(s), bool))
            work.append((key, g, extra, s))
    total = zero = fresh = renew = sampled = 0
    for batch, gf, a, st in panel.material.packets(v, g, c):
        total += len(st)
        if batch == "current":
            if v.name in cfg["outlines"]:
                scans = image.collect(v, g, c, cfg, a)
                a, st, _ = image.correct(v, g, c, a, st, scans, cfg)
                add("exterior", image.extra_sites(g, c, scans, a, st, cfg))
            if v.name in cfg["stripes"]:
                lines, conflicts, z, good = image.stripes(v, g, c, a, cfg["stripes"][v.name])
                bands = dict(scans=z, valid=good, pts=c.pts[z[:, 0].astype(int)])
                add("bands", lines)
            if block["new_count"]:
                supplement = image.edges.supplement(arrays(image.edges.edge_file(v)), a)
                renew = len(supplement["frame"])
                work.append(("renew", g, supplement, supplement["station"]))
            if block["scan_count"]:
                cache = arrays(image.edges.scan_file(v))
                direct = {k[7:]:val for k, val in cache.items() if k.startswith("direct_")}
                sampled = len(direct["frame"])
                work.append(("scan", g, direct, direct["station"]))
        if batch in choices:
            ii, revised, station, _ = panel.material.revised(a, st, c, choices[batch])
            zero += len(ii)-len(station)
            if len(station):
                work.append(("rebound", gf, revised, station))
            mask = np.ones(len(st), bool)
            mask[ii] = False
            a, st = panel.base.depth.subset(a, mask), st[mask]
        work.append((batch, gf, a, st))
    parent = out.parent/"arc_scale"
    path = parent/"native"/(v.name+".npz")
    if path.exists():
        a, s = panel.arc.fresh_packet(g, spec, arrays(parent/"rays"/path.name), arrays(path))
        work.append(("arc", g, a, s))
        fresh = len(s)
    require(total == int(block["count"][0]) and renew == block["new_count"]
            and sampled == block["scan_count"], "different native packet population")
    groups = [sample(gf, c, a, s, name, v.w["metres"], v.settings["house"]) for name,gf,a,s in work if len(s)]
    require(sum(len(d.j) for d in groups if d.name not in ("exterior", "bands"))+zero == total+fresh+renew+sampled,
            "material precision accounting")
    return groups, scans, dict(rows=total, zero=zero, added=fresh, renew=renew, sampled=sampled), conflicts, bands


def shot(v, out, cfg, spec, risk):
    g, c, cm, b = panel.setup(v, out)
    block = house.equations(v)
    B = house.basis(c, v.settings["step_seconds"])
    n = B.shape[1]
    data, scans, counts, conflicts, bands = sites(v, g, c, out, cfg, spec, risk, block)
    require(counts["rows"] == int(b["rows"]) and counts["added"] == int(b["added"]), "wrong source counts")
    # Keep the established contour normals and temporal priors. Raw rows are relinearized at each trial.
    prior = block["P"]+block["H"][2][:n, :n]+sparse.eye(n)*.01
    rhs = -block["g"][2, :n]
    job = SimpleNamespace(v=v, g=g, c=c, cm=cm, m=v.w["metres"], B=B, prior=prior.tocsr(), rhs=rhs,
                          data=data, scans=scans, counts=counts, clock=b, bands=bands, conflicts=conflicts)
    job.aux = []
    return job


def guard_loss(y, w, baseline):
    """Add a one-sided cost on deteriorating measurements, saturating unresolved conflicts."""
    weight = w*w/np.hypot(1., w*y/3.)
    if baseline is None:
        return y, weight
    limit = np.maximum(1.5, .95*abs(baseline))
    excess = y-np.clip(y, -limit, limit)
    guard = 4.*w*w*(excess != 0.)/(1.+(abs(baseline)/12.)**4)/np.hypot(1., w*excess/2.)
    return (weight*y+guard*excess)/(weight+guard), weight+guard


def normals(job, delta, local, *, guarded=False):
    """IRLS and sparse elimination of the continuous pan, tilt and log-focal increments."""
    cam = moved(job.c, job.m, delta, job.B, local)
    K = job.prior
    rhs = job.rhs-K@local
    cross = np.zeros((len(local), N))
    H, b = np.zeros((N, N)), np.zeros(N)

    def add(A, D, y, w):
        nonlocal K
        M = A.T.multiply(w).tocsr()
        K = K+M@A
        rhs[:] += M@y
        cross[:] += M@D
        H[:] += D.T@(D*w[:, None])
        b[:] += D.T@(y*w)

    for d in job.data:
        for first in range(0, len(d.j), house.ROW_BATCH):
            ii = np.arange(first, min(first+house.ROW_BATCH, len(d.j)))
            fix = d.fixed[ii]
            n = d.n[ii].copy()
            n[fix] = [1., 0.]
            n = np.vstack([n, np.tile([0., 1.], (fix.sum(), 1))])
            ii = np.r_[ii, ii[fix]]
            uv, A, D = response(d.g, cam, d.j[ii], d.xyz[ii], n, job.m, job.B)
            y = np.sum(n*(d.uv[ii]-uv), axis=1)
            w = d.weight[ii]
            baseline = np.sum(n*(d.uv[ii]-d.start[ii]), axis=1) if guarded else None
            add(A, D, *guard_loss(y, w, baseline))
    for row, op, obs, sigma, _ in job.aux:
        uv, A, D = response(row.g, cam, row.j, row.xyz, row.n, job.m, job.B)
        y = obs-op@np.sum(row.n*(uv-row.uv), axis=1)
        add(op@A, op@D, y, 1./(sigma**2*np.hypot(1., y/(2.*sigma))))
    sol = splu(K.tocsc()).solve(np.c_[rhs, -cross])
    H += cross.T@sol[:, 1:]
    b -= cross.T@sol[:, 0]
    require(np.isfinite(H).all() and np.isfinite(sol).all(), "singular camera trial")
    return H, b, sol


def upright_motion(job, out, label):
    """Remove each shared slow reference at its own scale, retaining the slope response to row time."""
    v, g, c = job.v, job.g, job.c
    d = arrays(out.parent/"panel_motion"/"sides"/(v.name+".npz"))
    eligible = ((d["reason"] == "accepted") & (d["panel"] != label) &
                (d["fractional_ok"] == 1) & (d["fractional"] <= 1.))
    ix = np.flatnonzero(eligible)
    if not len(ix):
        return
    _, group, count = np.unique(np.c_[d["reference"][ix], d["pid"][ix]], axis=0, return_inverse=True,
                                return_counts=True)
    group = group.ravel()
    ok = count[group] >= 4
    if not ok.any():
        return
    group, ix = group[ok], ix[ok]
    paths, xyz, *_ = motion.image.sweep.inventory(g)
    lookup = {pid:k for k,pid in enumerate(paths)}
    world = xyz[[lookup[p] for p in d["pid"][ix]], ::-1][:, [3, 13]].reshape(-1, 3)
    j = np.repeat(d["frame"][ix], 2)
    q = c.project(g.core, j, world)
    require(not q["status"].any() and np.array_equal(c.pts[j[::2]], d["pts"][ix]), "invalid motion row")
    span = q["uv"][1::2]-q["uv"][::2]
    normal = np.repeat(np.c_[np.ones(len(ix)), -span[:, 0]/span[:, 1]], 2, axis=0)
    ratio = d["ratio"][ix].astype(float)
    # A single rank-one component for each reference is unobservable. Project it out.
    G = sparse.csr_matrix((ratio/np.sqrt(np.bincount(group, weights=ratio**2)[group]),
                           (np.arange(len(group)), group)), shape=(len(group), len(count)))
    centre = sparse.eye(len(ix))-G@G.T
    op = centre@sparse.kron(sparse.eye(len(ix)), [[-1., 1.]], format="csr")
    row = SimpleNamespace(g=g, xyz=world, n=normal, j=j, uv=q["uv"])
    return row, op, centre@(d["lower"][ix].astype(float)-d["upper"][ix]), .5, "uprights"


def constraints(job, out, plan, config):
    """Restore the same auxiliary votes as the previous time trial and add non-target motion."""
    v, g, c = job.v, job.g, job.c
    current = next(r for r in job.data if r.name == "current")
    pair = depth_terms(current, c)
    if pair is not None:
        yield pair
    witness = upright_motion(job, out, plan["instance"])
    if witness is not None:
        yield witness
    path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
    if not path.exists():
        return
    _, target = motion.pairs(v, out, plan)
    cuts = panel.transects(v, g, c, job.cm, arrays(path), plan, config)
    scale = config["contrast_sigma_px"]
    seen = set()
    if cuts is not None:
        M = panel.incidence(cuts)
        ids = M.indices[M.indptr[:-1]]
        keys = list(zip(cuts.part[ids], cuts.j[ids]))
        seen = set(keys)
        relative = {(link.part, link.frame) for link in target[1]} if target else set()
        op = sparse.diags([1./np.sqrt(3. if key in relative else 1.) for key in keys])@M
        obs = cuts.error+motion.displacement(cuts, job.cm, np.zeros(len(panel.PARAMS)))
        yield cuts, op, op@obs, scale, "slope"
    if target:
        sites = motion.paired_sites(g, c, job.m, plan, config, target)
        M, W = motion.relative_matrix(target[1])
        weight = [1./np.sqrt(3. if (k.part, k.frame) in seen else 2.) for k in target[1]]
        L = sparse.diags(np.repeat(weight, 2))@W
        yield sites, L@M, L@np.concatenate([k.shift for k in target[1]]), scale, "relative"


def mapping(groups, cfg, partial):
    """A common readout and physical increments tied across shots of the same programme."""
    labels = sorted(set(groups))
    std = np.asarray(cfg["shared_sigma"]+cfg["programme_sigma"]*(len(labels) if partial else 0), float)
    require(len(std) == N+(N-1)*(len(labels) if partial else 0) and (std > 0.).all(), "physical priors")
    selectors = {}
    for i, pg in enumerate(labels):
        P = np.eye(N, len(std))
        if partial:
            j = N+(N-1)*i
            P[1:, j:j+N-1] = np.eye(N-1)
        selectors[pg] = P
    origin = np.zeros(len(std))
    origin[0] = cfg["readout_seed_ms"]
    return selectors, origin, 1./std**2


def step(parts, maps, x, reference, precision, limits):
    H = np.diag(precision)
    y = precision*(reference-x)
    for (A, b, _), M in zip(parts, maps):
        H += M.T@A@M
        y += M.T@b
    from scipy.optimize import lsq_linear
    # Refit the remaining variables after applying any active physical bounds.
    lower, upper = reference-3./np.sqrt(precision), reference+3./np.sqrt(precision)
    lower[0], upper[0] = limits
    change = np.zeros_like(x)
    free = np.flatnonzero(upper > lower)
    change[upper == lower] = (lower-x)[upper == lower]
    L = np.linalg.cholesky(H[np.ix_(free, free)])
    bound = ((lower-x)[free], (upper-x)[free])
    fit = lsq_linear(L.T, np.linalg.solve(L, (y-H@change)[free]), bounds=bound, method="bvls")
    require(fit.success, "bounded camera step")
    change[free] = fit.x
    return change


def solve(jobs, pool, cfg, mode, iterations, *, fixed_ms=None):
    """Relinearize the robust individual measurements after every joint clock/rig/PTZ step."""
    groups = [job.v.pg for job in jobs]
    P, reference, precision = mapping(groups, cfg, mode in ("pooled", "guarded"))
    maps = [P[pg].copy() for pg in groups]
    offsets = []
    for job, M in zip(jobs, maps):
        base = np.zeros(N)
        base[0] = job.c.rig[37]*1.e3
        if mode in ("ptz", "wide"):
            M[:N if mode == "ptz" else 7] = 0.
            base[0] = 0.
        offsets.append(base)
    local = [np.zeros(job.B.shape[1]) for job in jobs]
    x = reference.copy()
    limits = cfg["readout_interval_ms"]
    if fixed_ms is not None:
        limits = [fixed_ms, fixed_ms]
        x[0] = fixed_ms
    history = []

    def result(i):
        return moved(jobs[i].c, jobs[i].m, maps[i]@x-offsets[i], jobs[i].B, local[i])

    def compute(i):
        return normals(jobs[i], maps[i]@x-offsets[i], local[i], guarded=mode == "guarded")

    for iteration in range(iterations):
        parts = list(pool.map(compute, range(len(jobs))))
        dx = step(parts, maps, x, reference, precision, limits)
        da = [part[2]@np.r_[1., M@dx] for part,M in zip(parts, maps)]
        old, before = x, local
        for fraction in (1., .5, .25, .125, .0625, .03125):
            x = old+fraction*dx
            local = [a+fraction*b for a,b in zip(before, da)]
            margins = [optics.disk_margin(cam.rig, optics.zoom_interval(cam), steps=128)[0]
                       for cam in map(result, range(len(jobs)))]
            if min(margins) > 0.:
                break
        require(min(margins) > 0., "physical trial exceeds the ray disk")
        history.append(dict(mode=mode, iteration=iteration+1, fraction=fraction, margin=min(margins),
                            max_change=float(np.max(abs(dx))), **dict(zip(PARAMS, x))))
        if mode in ("ptz", "wide"):
            print(mode, iteration+1, "unchanged readout", "step", fraction, flush=True)
        else:
            print(mode, iteration+1, "readout ms", round(x[0], 4), "step", fraction, flush=True)
    return [result(i) for i in range(len(jobs))], history, x


def residuals(d, cameras):
    values = []
    for cam in cameras:
        pt = cam.project(d.g.core, d.j, d.xyz)
        require(not pt["status"].any(), "lost source measurement")
        diff = d.uv-pt["uv"]
        values.append(np.where(d.fixed, np.linalg.norm(diff, axis=1), np.sum(d.n*diff, axis=1)))
    return np.column_stack(values)


def depth_groups(d, *, gap=5., minimum=4):
    """Signed ice minus wall offsets along a common image axis, one comparison per exposure and axis."""
    for axis in (0, 1):
        n = d.n[:, axis]
        use = np.flatnonzero((abs(n) >= .94) & ~d.fixed)
        if not len(use):
            continue
        order = use[np.argsort(d.j[use])]
        for ii in np.split(order, np.flatnonzero(np.diff(d.j[order]))+1):
            ice = ii[d.group[ii] == 0]
            wall = ii[d.group[ii] != 0]
            if len(wall) < minimum or len(ice) < minimum:
                continue
            far = np.median(d.depth[wall])
            ice = ice[d.depth[ice] <= far-gap]
            if len(ice) < minimum:
                continue
            yield axis, int(d.j[ii[0]]), far-np.median(d.depth[ice]), ice, wall


def matched_depth(d, err):
    for axis, j, gap, ice, wall in depth_groups(d):
        def offset(indices):
            return np.median(err[indices]/d.n[indices, axis, None], axis=0)
        yield axis, j, gap, offset(ice)-offset(wall)


def depth_terms(d, c):
    """Reweight the relative component of two layers. Limit leverage of repeated pixels."""
    err = residuals(d, [c])[:, 0]
    indices, weight, ptr = [], [], [0]
    for axis, _, _, ice, wall in depth_groups(d):
        for ix, sign in ((ice, 1.), (wall, -1.)):
            n = d.n[ix, axis]
            y = err[ix]/n
            # Approximate a median over each finite depth group while keeping the
            # original pixel, ray, station and observation normal for each term.
            mid = np.argsort(abs(y-np.median(y)))[:min(10, (len(ix)+1)//2)]
            indices.extend(ix[mid])
            weight.extend(sign/(len(mid)*n[mid]))
        ptr.append(len(indices))
    if not indices:
        return
    ii = np.array(indices)
    op = sparse.csr_matrix((weight, np.arange(len(ii)), ptr), shape=(len(ptr)-1, len(ii)))
    row = SimpleNamespace(g=d.g, xyz=d.xyz[ii], n=d.n[ii], j=d.j[ii], uv=d.uv[ii])
    return row, op, np.zeros(len(ptr)-1), .5, "depth"


def outlines(job, cameras):
    """Compare at the actual sensor row, eliminating the surface station again at each trial."""
    g = job.g
    groups = {}
    for r in job.scans:
        if r["valid"]:
            groups.setdefault(r["feature"], []).append(r)
    for feature, rows in groups.items():
        _, world, _ = image.vertical(g, feature)
        j = np.array([r["frame"] for r in rows])
        y = np.array([r["y"] for r in rows])
        x = np.array([r["x"] for r in rows])
        diffs = []
        for cam in cameras:
            station = np.full(len(y), .5)
            for _ in range(4):
                p = cam.project(g.core, j, world[0]+station[:, None]*(world[1]-world[0]), jac=True)
                require(not p["status"].any(), "lost finite outline")
                station += (y-p["uv"][:, 1])/(p["jacobian_xyz"][:, 1]@(world[1]-world[0]))
            require(np.max(abs(y-p["uv"][:, 1])) < .001, "outline inversion")
            diffs.append(x-p["uv"][:, 0])
        yield feature, rows, np.column_stack(diffs)


COLUMNS = ("working", "control", "previous", "shared", "pooled", "fixed", "guarded")


def fields(n):
    return {mode:np.zeros(len(panel.PARAMS)) for mode in panel.MODES[:n]}


def named(row):
    keys = {}
    for key, value in row.items():
        for src, dest in zip(panel.MODES, COLUMNS):
            if key == src or key.startswith(src+"_"):
                key = dest+key[len(src):]
                break
        keys[key] = value
    return keys


def score(row, values, cols=COLUMNS):
    require(np.isfinite(values).all() and values.shape[1] == len(cols), ("bad residuals", row))
    row["n"] = len(values)
    for key, med, tail in zip(cols, *np.percentile(abs(values), [50, 95], axis=0)):
        row[key+"_median"], row[key+"_p95"] = med, tail
    return row


def metrics(results):
    for attr in ("all", "mount", "pg", "name"):
        for group in sorted({r.get(attr, "all") for r, _, _ in results}):
            seq = [s for r, s, _ in results if r.get(attr, "all") == group]
            for key in sorted(set().union(*seq)):
                yield score(dict(group=group, target=key), np.vstack([s[key] for s in seq if key in s]))


def secondary_checks(job, out, cameras, checks, plan, cfg):
    """Keep corrected rows, independent outside readings, and frozen original scores separate."""
    for feature, rows, err in outlines(job, cameras):
        checks["outside_"+feature] = err
        for r, line in zip(rows, err):
            r.update(zip(COLUMNS, line))
    current = next(r for r in job.data if r.name == "current")
    values = residuals(current, cameras)
    pairs = list(matched_depth(current, values))
    for axis, tag in enumerate(("depth_x", "depth_y")):
        part = [d for a, _, _, d in pairs if a == axis]
        if part:
            checks[tag] = np.vstack(part)
    labels = np.array([p["label"].partition(":")[0] for p in current.g.paths.values()])[current.pid]
    for material in [plan["instance"], *cfg["probe_lines"]]:
        mask = labels == material
        if mask.any():
            checks["fit_"+material] = values[mask]
    for material in cfg["probe_contours"]:
        mask = np.array([p["label"] == material for p in current.g.paths.values()])[current.pid]
        if mask.any():
            checks["fit_"+material] = values[mask]
    edge = abs(current.uv[:, 0]-959.5) >= 750.
    for i, name in enumerate(("ice", "rail", "print")):
        mask = edge & (current.group == i)
        if mask.any():
            checks["border_"+name] = values[mask]
    if job.bands:
        b, good = job.bands["scans"], job.bands["valid"]
        t = b[good]
        a = dict(frame=t[:, 0].astype(int), path=t[:, 1].astype(int), uv=t[:, [3, 5]], weight=np.ones(len(t)),
                 fixed=np.zeros(len(t), bool), keep=np.ones(len(t), bool))
        direct = sample(job.g, job.c, a, t[:, 2], "bands", job.m, job.v.settings["house"])
        err = residuals(direct, cameras)
        for pid in np.unique(direct.pid):
            checks["stripe_"+job.g.paths[job.g.keys[pid]]["label"]] = err[direct.pid == pid]
        job.bands.update(errors=err, columns=np.array(COLUMNS))
    ledger = arrays(out.parent/"panel_motion"/"sides"/(job.v.name+".npz"))
    outside = list(previous.witnesses(job.v, job.g, job.c, ledger, plan["instance"], dict(zip(COLUMNS[1:], cameras[1:]))))
    return outside


def audit(v, out, job, trials, ctx):
    g, c, cm, b = panel.setup(v, out) if job is None else (job.g, job.c, job.cm, job.clock)
    plan, config, label = ctx.plan, ctx.config, ctx.plan["instance"]
    active = job is not None or v.name in ctx.used or v.prior or (out.parent/"panel"/"native"/(v.name+"_"+label+".npz")).exists()
    baseline, links = cm, None
    restored = 0
    if active:
        systems, links, restored = previous.build(v, out, ctx.root, ctx.spec, ctx.risks[v.name], plan, config,
                                                  [], None, ctx.profiles, ctx.affected)
        baseline = replace(cm, ctrl=cm.ctrl+systems["previous"]["response"][:, :, 0])
    cameras = [c, cm, baseline]+list(trials or [baseline]*(len(COLUMNS)-3))
    zero = fields(len(cameras))
    info = dict(name=v.name, pg=v.pg, mount=v.mount)
    timeline = named(panel.clock(info, g, b, cameras, v.w["metres"], plan, config, zero))
    timeline.update(recovered=restored, rig_ms=c.rig[37]*1.e3, trial_ms=cameras[COLUMNS.index("pooled")].rig[37]*1.e3,
                    links=len(links[1]) if links else 0)
    checks, outside, samples = {}, [], []
    # Replay the original full packet, including every conflict, regardless of its fit weight.
    count = 0
    for batch, gf, a, st in house.packets(v, g, c):
        gf.core.motion_projection_threads = 1
        count += len(st)
        d = sample(gf, c, a, st, batch, v.w["metres"], v.settings["house"])
        direct = residuals(d, cameras if job is not None else cameras[:3]).astype(np.float32)
        if job is None:
            direct = direct[:, [0, 1, 2]+[2]*(len(COLUMNS)-3)]
        ix = panel.select(gf, a, label)
        if len(ix):
            row = panel.original(v, gf, c, a, st, ix, plan, config, batch)
            checks.update(panel.audit_source(row, cameras, zero))
        if batch == "current":
            keep = np.ones(len(st), bool)
            keep[ix] = False
            if job is not None:
                for target in ctx.cfg["probe_contours"]:
                    mark = np.array([p["label"] == target for p in gf.paths.values()])[d.pid]
                    if mark.any():
                        checks["raw_"+target] = direct[mark]
            for i, key in enumerate(("ice", "rail", "other_print")):
                use = keep & (d.group == i)
                if use.any():
                    checks[key] = direct[use]
        else:
            checks["archive_all"] = direct
    require(count == timeline["rows"], "raw population changed")
    path = out.parent/"panel"/"native"/(v.name+"_"+label+".npz")
    if path.exists():
        row = panel.transects(v, g, c, cm, arrays(path), plan, config)
        if row is not None:
            scores, samples = panel.audit_cuts(row, cameras, zero, info)
            checks.update(scores)
    if links:
        checks.update(previous.relative(v, g, c, cameras, zero, links, plan, config))
    if job is not None:
        outside = secondary_checks(job, out, cameras, checks, plan, ctx.cfg)
    old = ctx.clocks[v.name]
    for key in ("px", "mid", "panel", "panel_mid"):
        if old.get("previous_ptz_"+key):
            require(abs(timeline["previous_"+key]-float(old["previous_ptz_"+key])) < 1.e-6,
                    ("previous curve mismatch", v.name, key))
    return timeline, checks, (outside, [named(r) for r in samples])


def context(root, out, cfg):
    parent = out.parent/"panel_blur"
    records = motion.base.corners.read_rows
    return SimpleNamespace(root=root, cfg=cfg, plan=read(root/"ptz_panel_shape.json"),
                           config=read(root/"ptz_panel_join.json"), spec=read(root/"ptz_arc_scale.json"),
                           profiles=read(root/"ptz_panel_motion.json")["archive_profiles"],
                           risks=motion.base.risks_by_shot(out.parent/"identity"),
                           clocks={r["name"]:r for r in records(parent/"clock.csv")},
                           used={r["group"] for r in records(parent/"metrics.csv") if r["target"] == "source"},
                           affected={r["name"] for r in records(out.parent/"panel_recovery"/"recovery.csv")})


def motion_guard(job, cam):
    """Track a fixed field point from exposure to midpoint to the next exposure."""
    j = np.arange(len(cam.time)-1)
    t = (cam.time[:-1]+cam.time[1:])*.5
    frame = np.repeat(j, 3)
    times = np.c_[cam.time[:-1], t, cam.time[1:]].ravel()
    xyz = job.clock["xyz"][frame]
    def uv(c):
        p = c.project(job.g.core, frame, xyz, times=times)
        require(not p["status"].any(), "lost inter-exposure probe")
        return p["uv"].reshape(-1, 3, 2)
    change = uv(cam)-uv(job.c)
    step = np.linalg.norm(change[:, 2]-change[:, 0], axis=1)
    bend = np.linalg.norm(change[:, 1]-.5*(change[:, 2]+change[:, 0]), axis=1)
    return np.c_[step, bend]


def physical_check(job, cam):
    """Validate the actual rig units, implicit sensor row and continuous spline Jacobian by replay."""
    data = next(d for d in job.data if d.name == "current")
    ii = np.linspace(0, len(data.j)-1, 256, dtype=int)
    frame, xyz, n = data.j[ii], data.xyz[ii], data.n[ii]
    uv, A, M = response(job.g, cam, frame, xyz, n, job.m, job.B)
    def project(delta, local):
        c = moved(cam, job.m, delta, job.B, local)
        p = c.project(job.g.core, frame, xyz)
        require(not p["status"].any(), "invalid physical variation")
        return np.sum((p["uv"]-uv)*n, axis=1)
    zero = np.zeros(A.shape[1])
    probe = np.sin(np.arange(len(zero)))*1.e-4
    err = np.column_stack([project(d, zero) for d in np.eye(N)*1.e-4])*1.e4-M
    control = project(np.zeros(N), probe*1.e-4)*1.e4-A@probe
    return dict(name=job.v.name, ptz=float(abs(control).max()), **dict(zip(PARAMS, abs(err).max(0))))


def save_candidate(job, out, cam, mode):
    v = job.v
    require(np.array_equal(cam.pts, job.c.pts) and np.issubdtype(cam.pts.dtype, np.integer), "candidate clock")
    file = out/"solution"/mode/(v.name+".npz")
    house.save(file, pts=cam.pts, time=cam.time, ctrl=cam.ctrl, rig=cam.rig, first=cam.first, dt=cam.dt,
               tb=v.w["tb"], field=v.w["field"], camera=v.camera_sha, source=v.w["source_sha256"],
               trial=mode, mount=v.mount, programme=v.pg, shot=v.shot)
    saved = arrays(file)
    for key in ("ctrl", "pts", "time", "rig", "first", "dt"):
        require(np.array_equal(saved[key], getattr(cam, key)), "candidate write mismatch")
    return file


def rig_report(job, cam, mode):
    rig = cam.rig
    v = job.v
    change = (rig-job.c.rig)[SLOTS]/UNITS
    change[0] = rig[37]*1000.
    change[1:6] *= job.m
    z = optics.zoom_interval(cam)
    margin = optics.disk_margin(rig, z)[0]
    require(margin > 0., ("insufficient optical support", v.name))
    guard = motion_guard(job, cam)
    return dict(name=v.name, pg=v.pg, mode=mode, margin=margin, min_f=np.exp(z[0]), max_f=np.exp(z[1]),
                step_p95=np.percentile(guard[:, 0], 95), bend_p95=np.percentile(guard[:, 1], 95),
                max_step=guard[:, 0].max(), max_bend=guard[:, 1].max(), **dict(zip(PARAMS, change)))


def validate(tested, before, ctx, metrics0, jobs):
    clocks = [r for r, _, _ in tested]
    totals = {k:sum(r[k] for r in clocks) for k in ("frames", "middle", "rows", "added", "visible", "visible_mid", "links")}
    totals.update(shots=len(tested), programmes=len({r["pg"] for r in clocks}),
                  archive=sum(len(z.get("archive", [])) for _,z,_ in tested),
                  source=sum(len(z.get("source", [])) for _,z,_ in tested),
                  contrasts=sum(len(drifts) for _,_,(_,drifts) in tested))
    require(all(val == before["totals"][key] for key,val in totals.items())
            and sum(r["recovered"] for r in clocks) == before["added"], "lost evidence in replay")
    require(set(ctx.clocks) == {r["name"] for r in clocks}, "incomplete view set")
    by_key = {(r["group"],r["target"]):r for r in metrics0}
    for key in ("source", "archive", "ice", "rail", "other_print"):
        require(key in {r["target"] for r in metrics0}, "missing source material")
    for r in ctx.reference:
        if r["target"] in ("ice", "rail", "other_print") and r["group"] not in jobs:
            continue
        new = by_key[r["group"],r["target"]]
        require(new["n"] == int(r["n"]) and abs(new["previous_p95"]-float(r["previous_ptz_p95"])) < 2.e-5,
                ("prior score mismatch", r["group"], r["target"]))
    totals.update(secondary=len(jobs), secondary_rows=sum(j.counts["rows"] for j in jobs.values()),
                  secondary_programmes=len({j.v.pg for j in jobs.values()}), held_out=0,
                  upstream_zero=sum(j.counts["zero"] for j in jobs.values()),
                  secondary_fit=sum(len(d.j) for j in jobs.values() for d in j.data),
                  depth_pairs=sum(len(y) for j in jobs.values() for _,_,y,_,k in j.aux if k == "depth"),
                  conflicts=sum(len(j.conflicts) for j in jobs.values()),
                  reread=sum(r.get("action") == "reread" for j in jobs.values() for r in j.scans))
    return totals


def models(jobs, out, pool, cfg, key):
    """Checkpoint compact cameras separately from the full native replay, never copy the packet."""
    trials, files, history, reports = [], [], [], []
    for name in COLUMNS[3:]:
        folder = out/"solution"/name
        require(folder.resolve() == folder, "invalid solution folder")
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder/"fit.json"
        fixed = cfg["readout_seed_ms"] if name == "fixed" else None
        mode = "pooled" if name == "fixed" else name
        if receipt.exists():
            meta = read(receipt)
            require(meta["key"] == key and set(meta["hashes"]) == {j.v.name+".npz" for j in jobs},
                    "changed physical trial")
            cameras = []
            for job in jobs:
                path = folder/(job.v.name+".npz")
                require(digest(path) == meta["hashes"][path.name], "changed solution")
                a = arrays(path)
                require(str(a["camera"]) == job.v.camera_sha and np.array_equal(a["pts"], job.c.pts),
                        "changed parent camera")
                cameras.append(replace(job.c, ctrl=a["ctrl"], rig=a["rig"]))
                files.append(path)
            log = meta["history"]
        else:
            cameras, log, x = solve(jobs, pool, cfg, mode, cfg["iterations"], fixed_ms=fixed)
            paths = [save_candidate(j, out, c, name) for j,c in zip(jobs, cameras)]
            files.extend(paths)
            save_json(receipt, dict(key=key, hashes={p.name:digest(p) for p in paths}, history=log,
                                    parameter_order=PARAMS, units=UNITS.tolist(), slots=SLOTS,
                                    programmes=sorted({j.v.pg for j in jobs}), values=x.tolist()))
        files.append(receipt)
        history.extend(dict(r, mode=name) for r in log)
        trials.append(cameras)
        reports.extend(rig_report(job, cam, name) for job,cam in zip(jobs, cameras))
    return dict(zip([j.v.name for j in jobs], zip(*trials))), files, history, reports


def execute(views, root, out, cfg, workers, key):
    ctx = context(root, out, cfg)
    reference = out.parent/"panel_blur"
    before = read(reference/"summary.json")
    ctx.reference = motion.base.corners.read_rows(reference/"metrics.csv")
    selected = [v for v in views if v.mount == cfg["mount"]]
    groups = [v.name for v in selected]
    require(set(cfg["focus"]) <= set(groups) and not set(groups).intersection(ctx.affected),
            "incompatible secondary recovery")
    require(before["readout_ms"][cfg["mount"]] == cfg["readout_seed_ms"], "changed timing reference")
    require({v.pg for v in selected} == {v.pg for v in views}, "missing secondary programme")

    def prepare(v):
        job = shot(v, out, cfg, ctx.spec, ctx.risks[v.name])
        job.aux = list(constraints(job, out, ctx.plan, ctx.config))
        return job

    with ThreadPoolExecutor(workers) as pool:
        first = cfg["focus"][0]
        main = prepare(next(v for v in selected if v.name == first))
        require(any(r.get("action") == "reread" for r in main.scans), "expected source conflict not reproduced")
        one = [main.c, main.cm]
        for mode in ("ptz", "wide", "local"):
            one.extend(solve([main], pool, cfg, mode, cfg["iterations"])[0])
        diagnostics = [score(dict(group=first, target=k), z, ("working", "control", "ptz", "wide", "local"))
                       for k, _, z in outlines(main, one)]
        jobs = dict(zip(groups, pool.map(lambda v:main if v.name == first else prepare(v), selected)))
        print("secondary jobs", len(jobs), "source rows", sum(j.counts["rows"] for j in jobs.values()), flush=True)
        trials, files, history, rig = models(list(jobs.values()), out, pool, cfg, key)
        jac = [physical_check(jobs[k], trials[k][1]) for k in cfg["focus"]]
        require(max(x for r in jac for k,x in r.items() if k != "name") < .001, "inaccurate physical derivative")
        print("replaying native packets", len(views), flush=True)
        tested = list(pool.map(lambda v:audit(v, out, jobs.get(v.name), trials.get(v.name), ctx), views))
    metrics0 = list(metrics(tested))
    totals = validate(tested, before, ctx, metrics0, jobs)
    for job in jobs.values():
        if job.bands:
            path = out/(job.v.name+"_bands.npz")
            house.save(path, **job.bands)
            files.append(path)
    readings = [r for j in jobs.values() for r in j.scans]
    tables = dict(measurements=readings, conflicts=[r for j in jobs.values() for r in j.conflicts],
                  corrections=[r for r in readings if r.get("action")], isolated=diagnostics, rig=rig, history=history,
                  jacobian=jac, metrics=metrics0, clock=[r for r, _, _ in tested],
                  outside=[r for _,_,(rows,_) in tested for r in rows],
                  drift=[r for _,_,(_,rows) in tested for r in rows])
    for key0, data in tables.items():
        path = out/(key0+".csv")
        csv_file(path, data)
        files.append(path)
    return dict(totals=totals, readout_ms={r["mode"]:r["readout_ms"] for r in history},
                field_fixed=True, registered=False), files


def run(args):
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    previous.run(args)
    views, ref = motion.local.view_pool(args)
    parent = (ref/"opening_joint"/"separation").resolve()
    out = parent/"panel_depth"
    require(out.resolve() == out and (out/"solution").resolve() == out/"solution", "invalid depth folder")
    out.mkdir(exist_ok=True)
    config = root/"ptz_panel_depth.json"
    cfg = read(config)
    require(cfg["schema"] == "rinkspace.ptz-panel-depth/1", "invalid depth settings")
    key = dict(previous=digest(parent/"panel_blur"/"summary.json"), review=digest(Path(image.__file__)),
               config=digest(config), session=digest(Path(__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        report = read(receipt)
        require(report["key"] == key and all(digest(out/k) == h for k,h in report["hashes"].items()),
                "changed depth evidence")
        print("verified panel depth", report["totals"], report["readout_ms"], flush=True)
        return 0
    fit_key = dict(key, session=motion.local.source_key(moved, response, sample, sites, shot, normals, guard_loss,
                                                       constraints, upright_motion, mapping, step, solve, depth_groups,
                                                       depth_terms, models, save_candidate),
                   schedule=[PARAMS, SLOTS, UNITS.tolist(), COLUMNS[3:]])
    fit_key["schedule"] = [list(z) for z in fit_key["schedule"]]
    report, files = execute(views, root, out, cfg, args.workers, fit_key)
    save_json(receipt, dict(key=key, hashes={p.relative_to(out).as_posix():digest(p) for p in files}, **report))
    print("panel depth", report["totals"], report["readout_ms"], flush=True)
    return 0
