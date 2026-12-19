"""Relative depth constraints on full physical PTZ systems, in native pixel coordinates."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse

from . import ptz_balance as bs, ptz_joint as pj, ptz_shift as ps, ptz_parallax as pa, ptz_bundle as ba
from .ptz_experiment import eliminate, save_arrays
from ..review import ptz_balance as pb, ptz_parallax as pp, ptz_shift as sr
from ..review.ptz_inputs import digest, require, read
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..storage import AssetStore


def setup(args):
    data = AssetStore(Path.cwd()).data.resolve()
    out = (data / args.out).resolve()
    parent = (data / args.depth_from).resolve()
    borders = (data / args.shift_from).resolve()
    old = Namespace(**{**vars(args), "out": args.balance_from, "resume": True, "stage": "compare"})
    tasks, groups, tie, spec, ref, src = pj.prepare(old)
    require(
        out.is_relative_to(data)
        and parent.is_relative_to(data)
        and borders.is_relative_to(data)
        and all(
            not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (parent, borders, ref, src, *[w["out"] for w in tasks.values()])
        ),
        "separate data paths",
    )
    require(
        read(parent / "inputs.json") == ps.parent_inputs(tasks, groups, tie, ref, src, borders),
        "different shift source",
    )
    meta = read(parent / "result.json")
    for name, h in meta["hashes"].items():
        require(digest(parent / name) == h, "changed lateral source " + name)
    require(read(parent / "fit.json")["files"] == ps.files(groups, parent / "fit"), "shift source parameters")
    require(all(digest(parent / p) == h for p, h in read(parent / "evidence.json").items()), "source readings")
    replay = read(parent / "replay.json")
    require(
        replay["fit"] == digest(parent / "fit.json")
        and all(digest(parent / p) == h for p, h in replay["files"].items()),
        "shift replay",
    )
    key = dict(
        schema="rinkspace.ptz-depth-fit/1", parent=digest(parent / "result.json"), experiment=digest(args.spec)
    )
    if out.exists() and any(out.iterdir()):
        require(args.resume and read(out / "inputs.json") == key, "input or resume mismatch")
    else:
        require(args.stage in ("normals", "all"), "prepare physical response first")
        out.mkdir(exist_ok=True, parents=True)
        for pg in tasks:
            require((out / pg).resolve().parent == out, "programme path")
            (out / pg).mkdir(exist_ok=True)
        save_json(out / "inputs.json", key)
    side = {g for g, h in groups.items() if h[1] in tie}
    return tasks, groups, side, spec, ref, src, borders, parent, out


def restore(w, k, spec, src, borders, parent, side):
    pg = w["scope"]["programme_id"]
    p = pj.Piece(w, k, src / pg, spec, 0.0)
    b = p.b
    a = arrays(borders / pg / (k + "_border.npz"))
    require(str(a["grid"]) == w["grid_hash"] and np.array_equal(a["clock"], b.c.pts), "border clock")
    if side:
        with np.load(parent / "fit" / pg / (k + ".npz")) as z:
            rig = b.c.rig.copy()
            rig[37] = z["rig"][37]
            b.c = replace(b.c, rig=rig)
        bs.extend(b, bs.edge_rows(a, 3.0))
    p.resume(parent / "fit")
    p.set_scene(p.delta)
    c = p.camera(p.controls, p.delta)
    bs.motion_refresh(b, c, p.controls)
    return p, c, a


def regional(p, c):
    """Linearise one real median contributor per region, never an invented image point."""
    b = p.b
    n = b.n_current
    a = b.a
    with np.load(p.root / (p.k + "_packet.npz")) as packet:
        ids = packet["ids"]
        original = packet["corrected"][:n]
    good = ~a["fixed"][:n]
    good[ids] = False
    axis = np.argmax(abs(a["normal"][:n]), axis=1)
    code = (a["frame"][:n].astype(np.int64) * len(b.f.keys) + a["path"][:n]) * 2 + axis
    ix = np.flatnonzero(good)
    ix = ix[np.lexsort((abs(original[ix]), code[ix]))]
    starts = np.flatnonzero(np.r_[True, np.diff(code[ix]) != 0]) if len(ix) else np.empty(0, int)
    size = np.diff(np.r_[starts, len(ix)])
    j = size >= 4
    middle = ix[starts[j] + size[j] // 2]
    median = (abs(original[middle]) + abs(original[ix[starts[j] + (size[j] - 1) // 2]])) * 0.5
    frame = a["frame"][middle]
    path = a["path"][middle]
    station = b.station[middle]
    layers = np.array(p.layers)[path]
    by_path = {i: np.flatnonzero(path == i) for i in np.unique(path)}

    def world(f):
        xyz = np.empty((len(path), 3))
        for i, u in by_path.items():
            xyz[u] = f.exact(f.keys[i], station[u])
        return xyz

    return middle, median, layers, axis[middle], frame, world


def field_offsets(p):
    obj = Namespace(f=p.ref, core=p.b.core)
    v = p.delta[pj.NC :]
    return [p.scene.shifted(obj, v + d) for d in np.eye(len(v)) * 0.001]


def column(matrix, base, fun, fields):
    if len(base):
        extra = np.column_stack([(fun(f) - base) * 1000 for f in fields])
        require(np.isfinite(extra).all(), "nonfinite scene derivative")
        extra[abs(extra) < 1e-8] = 0.0
    else:
        extra = np.zeros((0, len(fields)))
    return sparse.hstack((matrix, extra), format="csr")


def build(ctx, pg, k):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    selected = (pg, k) in side
    p, c, raw = restore(tasks[pg], k, spec, src, borders, parent, selected)
    b = p.b
    sc = p.set_scene(p.delta)
    (H, g), cost = b.linearize(p.controls, c.rig, p.delta[: pj.NC], scene=sc, reduce=False)
    require(np.isfinite(g).all() and np.isfinite(H.data).all(), "invalid native normal")
    fields = field_offsets(p)
    nc = len(fields)
    nv = c.ctrl.size
    # A change of the common scene propagates through the native generators of all dependent lines.
    ii, median, layers, axis, frame, world = regional(p, c)
    xyz = world(b.f)

    def reg(cam, points=xyz):
        q = cam.project(b.f.core, frame, points)
        require(not q["status"].any(), "local projection")
        return np.einsum("ij,ij->i", b.a["uv"][ii] - q["uv"], b.normal[ii])

    e, D = ps.local_jacobian(b, c, p.delta[: pj.NC], frame, reg)
    D = column(D, e, lambda f: reg(c, world(f)), fields)

    xy, B, pairs = ps.ring_rows(p, c)
    if p.obs:
        cache = pp.extrema(p.obs, b.f, c)
    B = column(B, xy.ravel(), lambda f: pp.discrepancy(cache, f, c)[:, :2].ravel(), fields)
    clock = np.array([int(r["i"]) for r in p.obs], int)
    label = np.array([r["label"] for r in p.obs], str)
    accepted = raw["accepted"]
    vf = raw["frame"][accepted]
    z, E = ps.local_jacobian(b, c, p.delta[: pj.NC], vf, lambda cam: pb.edge_error(b.f, cam, raw, raw))
    E = sparse.hstack((E, sparse.csr_matrix((len(z), nc))), format="csr")
    line = parent / pg / (k + "_line_x.npz")
    r = np.empty(0)
    where = np.empty(0, int)
    L = sparse.csr_matrix((0, len(g)))
    failed_crossings = np.empty(0, int)
    if selected and line.exists():
        stripe = arrays(line)
        use = stripe["used"] & np.isfinite(stripe["prior"])
        a = {h: stripe[h][use] for h in ("path", "station", "radius", "frame")}
        uv = stripe["uv"][use]
        where = a["frame"]

        def intersect(cam, field=b.f):
            return sr.horizontal_offset(field, cam, a, uv)

        # The branch can turn away from this row after a new physical solve.
        # Only the derived x constraint depends on the crossing. The native
        # normal above still contains the underlying image observation.
        valid = np.isfinite(intersect(c))
        failed_crossings = stripe["index"][use][~valid]
        if not valid.all():
            a = {h: v[valid] for h, v in a.items()}
            uv, where = uv[valid], where[valid]
        r, L = ps.local_jacobian(b, c, p.delta[: pj.NC], where, intersect)
        L = column(L, r, lambda f: intersect(c, f), fields)
    F = b.L[3 * nv - 9 :]
    f0 = F @ p.controls + b.offset[3 * nv - 9 :]
    # Save sparse blocks in one atomic packet, alongside the parent camera chart.
    values = {}
    for h, M in dict(H=H, D=D, B=B, E=E, L=L, F=F).items():
        M = M.tocsr()
        M.eliminate_zeros()
        for key in ("data", "indices", "indptr", "shape"):
            values[h + key] = getattr(M, key)
    path = out / pg / (k + "_normal.npz")
    save_arrays(
        path,
        **values,
        cost=cost,
        nv=nv,
        nc=nc,
        frame=frame,
        index=ii,
        median=median,
        layer=layers,
        pid=b.a["path"][ii],
        axis=axis,
        e=e,
        g=g,
        r=r,
        where=where,
        failed_crossings=failed_crossings,
        xy=xy,
        pairs=pairs,
        clock=clock,
        label=label,
        z=z,
        vf=vf,
        edge_id=raw["path"][accepted],
        blur=raw["blur"][accepted] if len(vf) else np.empty(0),
        speed=raw["speed"][vf],
        f0=f0,
        delta=p.delta,
        units=b.units,
        rig=c.rig,
        pts=c.pts,
        side=selected,
        primary=b.n_current,
        total=len(b.a["row"]),
        source=digest(parent / "fit" / pg / (k + ".npz")),
    )
    print(
        "depth response",
        pg,
        k,
        "rows",
        len(b.a["row"]),
        "regions",
        len(e),
        "contours",
        len(xy),
        "edges",
        len(z),
        flush=True,
    )
    return digest(path)


def normals(ctx):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    path = out / "normals.json"
    keys = read(path) if path.exists() else {}
    for pg, k in sorted(groups, key=lambda g: g not in side):
        name = pg + "/" + k + "_normal.npz"
        if name in keys:
            require(digest(out / name) == keys[name], "changed normal block " + name)
            continue
        keys[name] = build(ctx, pg, k)
        save_json(path, keys)


def load(path):
    z = arrays(path)
    for name in ("H", "D", "B", "E", "L", "F"):
        z[name] = sparse.csr_matrix(
            tuple(z.pop(name + h) for h in ("data", "indices", "indptr")), shape=tuple(z.pop(name + "shape"))
        )
    return Namespace(**z)


def overlap(clock, vf):
    """Match an observation to every visible border on precisely that exposure."""
    order = np.argsort(vf)
    a = np.searchsorted(vf[order], clock, side="left")
    b = np.searchsorted(vf[order], clock, side="right")
    i = np.repeat(np.arange(len(clock)), b - a)
    j = order[np.arange(len(i)) + np.repeat(b - (b - a).cumsum(), b - a)]
    return i, j


def add_rows(H, g, M, r, w):
    T = M.T.multiply(w)
    return H + T @ M, g + T @ r


def terms(q):
    """Use signed near/far-to-board discrepancies. Multiple edges do not multiply a frame's mass."""
    lo, hi = q.pairs.T
    frame = q.clock[lo]
    cx = q.B[::2]
    pair = 0.5 * (cx[lo] + cx[hi])
    common = q.xy[q.pairs, 0].mean(1)
    i, j = overlap(frame, q.vf)
    coverage = ps.pair_support(frame)
    density = np.bincount(i)[i]
    return Namespace(
        lo=lo,
        hi=hi,
        support=coverage,
        gap=cx[lo] - cx[hi],
        gap0=q.xy[lo, 0] - q.xy[hi, 0],
        common=pair,
        common0=common,
        i=i,
        j=j,
        A=pair[i] - q.E[j],
        disparity=common[i] - q.z[j],
        weights=coverage[i] / density,
    )


def regularize(q):
    nv = int(q.nv)
    diff = ba.difference(nv // 3)
    q.rough = diff.T @ diff
    q.flow = q.F.T @ q.F
    q.fg = q.F.T @ q.f0
    del q.F, q.f0


def system(
    q,
    *,
    delta=120.0,
    separation=480.0,
    grav=12.0,
    common=50.0,
    edge=28.0,
    trust=1.0,
    data=1.0,
    grad=0.3,
    pull=0.22,
    main=1.0,
    flow=5.0,
    smooth=700.0,
    guard=0.0,
):
    if not q.side:
        pull = 0.2
        grad = 0.14
    H = q.H * data
    g = q.g * grad
    stable = np.where(q.median <= 3.0, 1.0, 0.12)
    scale = np.where((q.layer == "advertisement") & (q.axis == 0), 240.0, np.where(q.layer == "ice", 52.0, 58.0))
    mult = 1.0 if q.side else main
    w = scale * stable * trust * mult
    if not q.side:
        # Extra stability on other views of the two solved targets.
        w[q.targets] *= 1.0 + guard
    H, g = add_rows(H, g, q.D, pull * np.clip(q.e, -4, 4), w)
    H, g = add_rows(H, g, q.E, 0.45 * q.z, edge + 130.0 * np.clip(1.0 - abs(q.z) / 3.0, 0.0, 1.0))
    if len(q.xy):
        w = np.tile([grav, 180.0], len(q.xy)) if q.side else np.tile([8.0, 42.0], len(q.xy))
        H, g = add_rows(H, g, q.B, q.xy.ravel() * (1.0 if q.side else 0.25), w)
    if q.side:
        t = terms(q)
        H, g = add_rows(H, g, t.common, t.common0, t.support * common)
        H, g = add_rows(H, g, t.gap, t.gap0, t.support * separation)
        H, g = add_rows(H, g, t.A, t.disparity, t.weights * delta)
        if len(q.r):
            H, g = add_rows(H, g, q.L, q.r, 140.0 / np.maximum(2, np.bincount(q.where)[q.where]))
    H += sparse.block_diag(
        (smooth * q.rough + flow * q.flow, sparse.csr_matrix((len(g) - int(q.nv),) * 2)), format='csr'
    )
    g[: int(q.nv)] += flow * grad * q.fg
    return H, g


def joint(
    blocks,
    reduced,
    groups,
    *,
    field=0.0,
    lateral=0.5,
    other=0.15,
    ridge=6000.0,
    fieldridge=25000.0,
    selection=None,
):
    from scipy.optimize import lsq_linear

    keys = list(dict.fromkeys(groups[key] for key in blocks))
    ne = pj.NC
    ns = int(next(iter(blocks.values())).nc)
    nv = len(keys) * ne + ns
    H = np.zeros((nv, nv))
    g = np.zeros(nv)
    cap = np.zeros(nv)
    release = np.array([h != "readout" and (selection is None or h in selection) for h in pa.CAMERA])
    for i, a in enumerate(keys):
        part = slice(i * ne, (i + 1) * ne)
        side = any(q.side for key, q in blocks.items() if groups[key] == a)
        H[part, part] += np.eye(ne) * ridge * (1.0 if side else 6.0)
        cap[part] = release * (lateral if side else other)
    H[-ns:, -ns:] += np.eye(ns) * fieldridge
    cap[-ns:] = field
    locations = {}
    for key, q in blocks.items():
        i = keys.index(groups[key])
        pos = np.r_[i * ne : (i + 1) * ne, nv - ns : nv]
        locations[key] = pos
        H[np.ix_(pos, pos)] += reduced[key]["H"]
        g[pos] += reduced[key]["g"]
    use = cap > 0
    x = np.zeros(len(cap))
    if use.any():
        R = np.linalg.cholesky(H[use][:, use]).T
        sol = lsq_linear(
            R, np.linalg.solve(R.T, -g[use]), bounds=(-cap[use], cap[use]), method="bvls", max_iter=500
        )
        require(sol.success and np.isfinite(sol.x).all(), "bounded depth step")
        x[use] = sol.x
    result = {}
    for key, ids in locations.items():
        d = x[ids]
        move = reduced[key]["conditional"] @ np.r_[1.0, d]
        result[key] = np.r_[move, d]
    return result


SIDE_PROTECTION = dict(ice=16000.0, edge=8000.0, ice_margin=0.9, edge_margin=0.85)


def limit_change(H, g, D, e, d, weight, margin):
    """Bound worsening relative to the parent even for regions already outside the good range."""
    prediction = e + D @ d
    limit = abs(e) + margin
    ix = abs(prediction) > limit
    offset = e[ix] - np.sign(prediction[ix]) * limit[ix]
    return add_rows(H, g, D[ix], offset, weight if np.ndim(weight) == 0 else weight[ix])


def hinge(q, M, g, d, protect, margin):
    r = q.e + q.D @ d
    limit = np.maximum(q.median + margin, abs(q.e) - 0.28)
    selected = (abs(r) > limit) & (q.median <= 3.0)
    offset = q.e[selected] - np.sign(r[selected]) * limit[selected]
    M, g = add_rows(M, g, q.D[selected], offset, protect)
    if q.side:
        cfg = SIDE_PROTECTION
        ice = q.layer == "ice"
        M, g = limit_change(M, g, q.D[ice], q.e[ice], d, cfg["ice"], cfg["ice_margin"])
        M, g = limit_change(M, g, q.E, q.z, d, cfg["edge"], cfg["edge_margin"])
    return M, g


def solve_blocks(blocks, groups, opts, cfg, protect=2000.0, margin=1.15, cycles=8):
    data = {k: system(q, **opts) for k, q in blocks.items()}
    result = {}
    for step in range(cycles):
        parts = {}
        for key, q in blocks.items():
            h, g = data[key]
            if step:
                h, g = hinge(q, h, g, result[key], protect, margin)
            parts[key] = eliminate(h, g, int(q.nv))
        step1 = joint(blocks, parts, groups, **cfg)
        for key, d in step1.items():
            if step:
                result[key] += (d - result[key]) * (0.55 if step < 3 else 0.35)
            else:
                result[key] = d
    return result


def settings():
    # Limits are increments from the preceding shared solution. Two houses, in cm, then the two lanes.
    opts = dict(guard=20.0, delta=2600.0, common=90.0, separation=3060.0, edge=50.0, grav=12.0)
    limits = dict(
        field=[1.2, 0.5, 0.4, 0.4, 0.4, 2.6, 1.45, 0.4, 0.4, 0.4, 0.6, 0.6],
        fieldridge=4500.0,
        lateral=0.85,
        other=0.35,
        ridge=3700.0,
    )
    return opts, limits, 25000.0, 1.25


def load_all(ctx):
    from ..review.ptz_geometry import field

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    manifest = read(out / "normals.json")
    blocks = {}
    for key in groups:
        pg, k = key
        path = out / pg / (k + "_normal.npz")
        require(digest(path) == manifest[path.relative_to(out).as_posix()], "normal checksum")
        q = blocks[key] = load(path)
        require(
            str(q.source) == digest(parent / "fit" / pg / (k + ".npz")) and q.side == (key in side),
            "linearisation changed",
        )
        f = field(tasks[pg])
        target = [i for i, r in enumerate(f.paths.values()) if r["label"].split(":")[0] in spec["targets"]]
        q.targets = np.isin(q.pid, target)
        regularize(q)
    return blocks


def contrast_rows(blocks, steps, mode):
    """Predict per-exposure contrast, using the identical set of accepted physical edges in all modes."""
    rows = []
    for key, q in blocks.items():
        if not q.side or not len(q.pairs):
            continue
        t = terms(q)
        d = steps[key]
        xy = q.xy + (q.B @ d).reshape(-1, 2)
        edge = q.z + q.E @ d
        for i, (lo, hi) in enumerate(q.pairs):
            j = t.j[t.i == i]
            if not len(j):
                continue
            common = 0.5 * (xy[lo, 0] + xy[hi, 0])
            border = np.median(edge[j])
            rows.append(
                dict(
                    programme=key[0],
                    shot=key[1],
                    pts=q.pts[q.clock[lo]],
                    model=mode,
                    first=q.label[lo],
                    second=q.label[hi],
                    first_dx=xy[lo, 0],
                    second_dx=xy[hi, 0],
                    common=common,
                    gap=xy[lo, 0] - xy[hi, 0],
                    edge=border,
                    difference=common - border,
                    edges=len(j),
                )
            )
    return rows


def compare_families(blocks, groups, opts, cfg):
    """Profile identical PTZ nuisance variables for each physical hypothesis before local protection."""
    responses = {key: eliminate(*system(q, **opts), int(q.nv)) for key, q in blocks.items()}
    rows = contrast_rows(blocks, {k: np.zeros_like(q.g) for k, q in blocks.items()}, "parent")
    tests = {
        "motion": (),
        "pivot": pa.GROUPS["pivot"],
        "pupil": pa.GROUPS["pupil"],
        "lever": ("arm_x", "arm_y", "arm_z", "spacing"),
        "lens": pa.GROUPS["lens"],
        "all_head": None,
        "surface": (),
        "joint": None,
    }
    for label, names in tests.items():
        setting = dict(cfg, selection=names)
        if label not in ("surface", "joint"):
            setting["field"] = 0.0
        value = joint(blocks, responses, groups, **setting)
        rows.extend(contrast_rows(blocks, value, label))
    return rows


def apply_step(ctx, pg, k, dest, d):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    p, c, raw = restore(tasks[pg], k, spec, src, borders, parent, (pg, k) in side)
    nv = len(p.controls)
    require(
        d.shape == (nv + len(p.delta),) and np.isfinite(d).all() and d[nv + pa.CAMERA.index("readout")] == 0.0,
        "depth step shape or shutter",
    )
    r = p.trial(d[nv:], d[:nv], 1.0)
    require(np.isfinite(r["data"]) and np.isfinite(r["err"]).all(), "invalid nonlinear depth replay")
    p.accept(r, dest)
    print("physical trial", pg, k, len(r["err"]), flush=True)
    return dict(
        programme=pg,
        shot=k,
        rows=len(r["err"]),
        primary=p.b.n_current,
        objective=r["data"],
        control_max=float(abs(d[:nv]).max()),
        head_step=d[nv : nv + pj.NC].tolist(),
        field_step_cm=d[nv + pj.NC :].tolist(),
    )


def solve(ctx, workers):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    opts, limits, weight, margin = settings()
    blocks = load_all(ctx)
    contrasts = compare_families(blocks, groups, opts, limits)
    update = solve_blocks(blocks, groups, opts, limits, weight, margin)
    contrasts += contrast_rows(blocks, update, "protected")
    csv_file(out / "models.csv", contrasts)
    del blocks
    commit_trials(ctx, workers, update, dict(response=digest(out / "normals.json"), options=opts, limits=limits,
        protection=weight, side_protection=SIDE_PROTECTION, margin=margin))


def commit_trials(ctx, workers, update, metadata):
    from concurrent.futures import ThreadPoolExecutor

    tasks, groups, *_, out = ctx
    require(set(update) == set(groups), "incomplete trial set")
    path = out / "fit"
    path.mkdir(exist_ok=True)
    for pg in tasks:
        (path / pg).mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(apply_step, ctx, pg, k, path, d) for (pg, k), d in update.items()]
        log = [job.result() for job in jobs]
    save_json(
        out / "fit.json",
        dict(
            normal=log,
            files=ps.files(groups, path),
            **metadata,
            models=digest(out / "models.csv"),
        ),
    )


def replay(ctx, workers):
    from concurrent.futures import ThreadPoolExecutor

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    readout = read(borders / "readout.json")
    with ThreadPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(
                pb.evaluation,
                tasks[pg],
                k,
                spec,
                src,
                out,
                dict(joint="fit"),
                readout.get(head),
                (pg, k) in side,
                evidence=borders,
            )
            for (pg, k), (_, head) in groups.items()
        ]
        files = {name: value for job in jobs for name, value in job.result().items()}
    save_json(out / "replay.json", dict(fit=digest(out / "fit.json"), files=files))


def run(args):
    ctx = setup(args)
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    if args.stage in ("all", "normals"):
        normals(ctx)
    if args.stage == "normals":
        return 0
    if args.stage in ("all", "fit") and not (out / "fit.json").exists():
        solve(ctx, args.workers)
    fit = read(out / "fit.json")
    require(
        fit["files"] == ps.files(groups, out / "fit")
        and fit["response"] == digest(out / "normals.json")
        and fit["models"] == digest(out / "models.csv"),
        "changed fit",
    )
    if args.stage == "fit":
        return 0
    if args.stage in ("all", "replay"):
        replay(ctx, args.workers)
    if args.stage in ("all", "compare"):
        from ..review import ptz_depth_fit as review

        review.report(ctx, args)
    return 0


def change_materials(b, c, events):
    from ..review.ptz_geometry import residuals

    a = b.a
    ids = np.array([r["row"] for r in events], int)
    require(
        len(np.unique(ids)) == len(ids)
        and ((0 <= ids) & (ids < b.n_current)).all()
        and not a["fixed"][ids].any()
        and np.array_equal(c.pts[a["frame"][ids]], [r["pts"] for r in events])
        and np.array_equal(a["path"][ids], [r["original"] for r in events])
        and np.array_equal(a["uv"][ids], [[r["x"], r["y"]] for r in events]),
        "material identity or clock",
    )
    factor = np.array([r["factor"] for r in events], float)
    require(((factor > 0.0) & (factor <= 1.0)).all(), "nonpositive material weight")
    target = np.array([r["destination"] for r in events], int)
    use = target >= 0
    ix = ids[use]
    data = dict(
        material_ids=ix,
        material_before=a["path"][ix],
        material_after=target[use],
        material_initial=b.station[ix],
        reweighted=ids,
        weight_factor=factor,
        weight_before=a["weight"][ids],
    )
    a["weight"][ids] *= factor
    require((a["weight"][ids] > 0.0).all(), "lost readings")
    if len(ix):
        a["path"][ix] = target[use]
        a["station"][ix] = np.array([r["station"] for r in events])[use]
        a["radius"][ix] = 0.025
        sub = {h: a[h][ix] for h in pj.MATERIAL}
        r = residuals(b.f, sub, c, init=sub["station"])
        require(np.isfinite(r["err"]).all(), "material projection")
        b.station[ix] = r["s"]
        b.normal[ix] = r["normal"]
    return data


def response_step(H, dg, prior, cap=0.25):
    """Resolve the change in image forces, preserving the balanced field solution as a stationary point."""
    from scipy.sparse.linalg import spsolve

    n = len(dg)
    D = ba.difference(n // 3)
    A = H[:n, :n] + 4.0 * prior + 700.0 * (D.T @ D) + sparse.eye(n) * 110.0
    dx = spsolve(A.tocsc(), -dg)
    require(np.isfinite(dx).all(), "invalid material step")
    return dx * min(1.0, cap / max(1.0e-12, abs(dx).max()))


def update_shot(ctx, pg, k, events, folder, refine=None):
    from shutil import copyfile

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    key = (pg, k)
    if not events and refine is None:
        copyfile(out / "fit" / pg / (k + ".npz"), folder / pg / (k + ".npz"))
        return dict(programme=pg, shot=k, changes=0, control_max=0.0)
    p, c, _ = restore(tasks[pg], k, spec, src, borders, out, key in side)
    b = p.b
    nv = len(p.controls)

    def system():
        return b.linearize(p.controls, c.rig, p.delta[: pj.NC], reduce=False)[0]

    g0 = system()[1][:nv] if events else None
    audit = change_materials(b, c, events) if events else {}
    H, g = system()
    change = g[:nv] - g0 if events else np.zeros(nv)
    if refine is None:
        move = response_step(H, change, b.prior)
    else:
        move = refine(ctx, p, c, events, audit, H[:nv, :nv], change)
    trial = p.trial(np.zeros_like(p.delta), move, 1.0)
    require(np.isfinite(trial["err"]).all() and np.isfinite(trial["data"]), "failed material replay")
    p.accept(trial, folder, evidence=audit)
    print("resolved", pg, k, len(events), float(abs(move).max()), flush=True)
    return dict(
        programme=pg,
        shot=k,
        changes=len(events),
        control_max=float(abs(move).max()),
        rebind=len(audit.get("material_ids", [])),
        foreign=sum(r["action"]=="foreign" for r in events),
        paint=sum(r["action"]=="paint" for r in events),
        rows=len(trial["err"]),
    )


def material_fit(ctx, events, workers, *, refine=None):
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    dest = out / "resolved"
    folder = dest / "fit"
    folder.mkdir(exist_ok=True, parents=True)
    for pg in tasks:
        (dest / pg).mkdir(exist_ok=True)
        (folder / pg).mkdir(exist_ok=True)
    rows = defaultdict(list)
    for r in events:
        rows[r["programme"], r["shot"]].append(r)
    require(set(rows) <= set(groups), "unknown shot")
    save_json(
        dest / "inputs.json",
        dict(
            source=digest(out / "fit.json"),
            parent=digest(parent / "result.json"),
            programme=digest(out / "inputs.json"),
            decisions=digest(out / "decisions.csv"),
        ),
    )
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(update_shot, ctx, pg, k, rows[pg, k], folder, refine) for pg, k in groups]
        log = [job.result() for job in jobs]
    save_json(
        dest / "fit.json", dict(normal=log, files=ps.files(groups, folder), inputs=digest(dest / "inputs.json"))
    )
    replay((*ctx[:-1], dest), workers)
    return dest
