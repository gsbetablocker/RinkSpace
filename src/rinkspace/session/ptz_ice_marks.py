"""Joint depth experiment with full main-view arc support and repeated off-line marks."""

from __future__ import annotations

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

from . import ptz_depth_fit as depth, ptz_joint as pj, ptz_shift as ps, ptz_parallax as pa
from .ptz_experiment import save_arrays
from ..review import ptz_shift as sr, ptz_depth_fit as dr
from ..review.ptz_inputs import require, read, digest
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..storage import AssetStore


def setup(args):
    store = AssetStore(Path.cwd()).data.resolve()
    source = (store / args.reconcile_from).resolve()
    out = (store / args.out).resolve()
    require(
        source.is_relative_to(store) and not out.is_relative_to(source) and not source.is_relative_to(out),
        "separate depth inputs and outputs",
    )
    src = depth.setup(Namespace(**{**vars(args), "out": source, "resume": True, "stage": "compare"}))
    parent = source / "resolved"
    for directory in (source, parent):
        check = read(directory / "result.json")
        require(all(digest(directory / p) == h for p, h in check["hashes"].items()), "source depth results")
        require(read(directory / "fit.json")["files"] == ps.files(src[1], directory / "fit"), "source depth fit")
        replay = read(directory / "replay.json")
        require(
            replay["fit"] == digest(directory / "fit.json")
            and all(digest(directory / p) == h for p, h in replay["files"].items()),
            "source depth replay",
        )
    ctx = depth.setup(args)
    ref = dict(
        depth=digest(source / "result.json"),
        solution=digest(parent / "result.json"),
        inputs=digest(source / "inputs.json"),
        normals=digest(source / "normals.json"),
    )
    if (out / "ancestor.json").exists():
        require(read(out / "ancestor.json") == ref, "changed source")
    else:
        require(
            not (out / "fit.json").exists() and args.stage in ("normals", "all"), "new experiment output required"
        )
        save_json(out / "ancestor.json", ref)
    return ctx, source


def main_rows(w, k, src, spec):
    pg = w["scope"]["programme_id"]
    with np.load(src / pg / (k + "_packet.npz")) as z:
        n = int(z["primary"])
        mask = ~z["fixed"][:n]
        mask[z["ids"]] = False
        obj, _ = pa.context(w, spec["targets"])
        labels = np.array([obj.f.paths[key]["label"] for key in obj.f.keys])
        paths = z["path"][:n]
        names = [s + ":" + part for s in spec["targets"] for part in ("inner", "middle", "outer")]
        return np.flatnonzero(mask & np.isin(paths, np.flatnonzero(np.isin(labels, names))))


def split_samples(ctx, source, pg, k):
    """Build a row for each original arc sample. Support and polarity are measured before solving."""
    tasks, groups, side, spec, ref, src, borders, anchor, out = ctx
    w = tasks[pg]
    ix = main_rows(w, k, src, spec)
    if not len(ix):
        return {}
    p, c, _ = depth.restore(w, k, spec, src, borders, anchor, False)
    b = p.b
    a = {h: b.a[h][ix] for h in pj.MATERIAL}
    family, profile, ambiguous, width, scales, raw, trials, supported, used, measure = sr.ice_samples(
        w, k, c, a, ix
    )
    station = b.station[ix]
    normal = b.normal[ix]
    frame = a["frame"]
    keymap = {v: np.flatnonzero(a["path"] == v) for v in np.unique(a["path"])}

    def world(f):
        xyz = np.empty((len(ix), 3))
        for i, j in keymap.items():
            xyz[j] = f.at(f.keys[i], station[j])[0]
        return xyz

    def project(camera, xyz=world(b.f)):
        q = camera.project(b.f.core, frame, xyz)
        require(not q["status"].any(), "ring projection")
        return np.einsum("ij,ij->i", normal, a["uv"] - q["uv"])

    e, D = ps.local_jacobian(b, c, p.delta[: pj.NC], frame, project)
    D = depth.column(D, e, lambda f: project(c, world(f)), depth.field_offsets(p))
    path = out / pg / (k + "_arc.npz")
    with np.load(source / "resolved" / "fit" / pg / (k + ".npz")) as z:
        d = z["delta"]
        p.set_scene(d)
        current = p.camera(z["x"], d)
        before = z["err"][ix]
        step = np.r_[z["x"] - p.controls, d - p.delta]
        require(np.array_equal(current.pts, c.pts) and np.array_equal(current.ctrl, z["ctrl"]), "arc clock")
    with np.load(anchor / "fit" / pg / (k + ".npz")) as z:
        require(np.allclose(e, z["err"][ix], atol=1.0e-5), "arc projection")
    shift = measure[:, :, 0] * np.sum(normal * a["normal"], axis=1)
    save_arrays(
        path,
        index=ix,
        pid=a["path"],
        frame=frame,
        pts=c.pts[frame],
        uv=a["uv"],
        normal=a["normal"],
        measured=measure,
        profile=profile,
        raw=raw,
        scales=scales,
        family=family,
        supported=supported,
        used=used,
        flags=np.array([v[1:] for v in trials]),
        station=station,
        e=e,
        before=before,
        step=step,
        shift=shift,
        labels=p.labels,
        source=w["source_sha256"],
        grid=w["grid_hash"],
        data=D.data,
        indices=D.indices,
        indptr=D.indptr,
        shape=D.shape,
    )
    print("main-view arcs", pg, k, len(ix), int(used.sum()), flush=True)
    return {path.relative_to(out).as_posix(): digest(path)}


def normal_packets(ctx, source, workers):
    tasks, groups, _, spec, ref, src, borders, anchor, out = ctx
    path = out / "arc_index.json"
    index = read(path) if path.exists() else {}
    for name, h in index.items():
        require(digest(out / name) == h, "altered arc support")
    keys = [
        (pg, k)
        for pg, k in groups
        if tasks[pg]["shots"][k]["mount"] == "main" and pg + "/" + k + "_arc.npz" not in index
    ]
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(split_samples, ctx, source, *key) for key in keys]
        for job in jobs:
            index.update(job.result())
            save_json(path, index)


def arc_packet(path):
    a = arrays(path)
    a["A"] = sparse.csr_matrix(tuple(a.pop(h) for h in ("data", "indices", "indptr")), shape=tuple(a.pop("shape")))
    return Namespace(**a)


def arc_objective(a, focus, magnitude, outer=1.0):
    # The original and two rereads share the same measurement budget.
    # An unconfirmed point retains its native factor and only a small supplemental weight.
    labels = a.labels[a.pid]
    priority = np.where(labels == focus + ":outer", outer, np.where(np.char.endswith(labels, ":outer"), 0.6, 0.45))
    peak = abs(a.start)
    guard = np.clip(peak, 1.0, 3.0) * np.minimum(1.0, 4.0 / np.maximum(0.01, peak)) ** 2
    w = magnitude * priority * guard * np.where(a.used, 1.0, 0.08)
    r = a.start + np.where(a.used, a.shift.mean(0) * 0.5, 0.0)
    require(np.isfinite(r + w).all() and (w > 0).all(), "invalid main-view factors")
    return r, w


def reload(ctx, source):
    tasks, groups, side, spec, ref, src, borders, anchor, out = ctx
    blocks = depth.load_all((*ctx[:-1], source))
    manifest = read(out / "arc_index.json")
    arcs = {}
    for key, q in blocks.items():
        pg, k = key
        # Use the unmodified image bindings here. Apply material changes exactly once, after depth.
        with (
            np.load(anchor / "fit" / pg / (k + ".npz")) as initial,
            np.load(source / "fit" / pg / (k + ".npz")) as z,
        ):
            q.x = np.r_[z["x"] - initial["x"], z["delta"] - initial["delta"]]
            name = pg + "/" + k + "_arc.npz"
            if name in manifest:
                require(digest(out / name) == manifest[name], "main arc digest")
                a = arcs[key] = arc_packet(out / name)
                require(
                    str(a.grid) == tasks[pg]["grid_hash"]
                    and str(a.source) == tasks[pg]["source_sha256"]
                    and np.array_equal(a.pts, q.pts[a.frame])
                    and a.A.shape == (len(a.index), len(q.x)),
                    "arc alignment",
                )
                a.start = z["err"][a.index]
        q.baseline = q.e + q.D @ q.x
        q.ed = q.z + q.E @ q.x
        q.s0 = depth.system(q, **depth.settings()[0])[0]
    require(len(arcs) == len(manifest) and {key[0] for key in arcs} == set(tasks), "incomplete main-view support")
    return blocks, arcs


def active_limits(q, d, matrix, g, cfg):
    # Bound deterioration against both the registered geometry and the preceding depth fit.
    v = q.baseline + q.D @ d
    ice = q.layer == "ice"
    delta = np.where(ice, 0.95 if q.side else 1.14, cfg["margin"])
    limit = np.minimum(np.maximum(q.median + 1.25, abs(q.baseline) - 0.12), abs(q.baseline) + delta)
    limit = np.where(q.median <= 3.0, limit, abs(q.baseline) + np.where(ice, 1.1, cfg["margin"]))
    u = abs(v) > limit
    w = cfg["protect"]
    matrix, g = depth.add_rows(matrix, g, q.D[u], q.baseline[u] - limit[u] * np.sign(v[u]), w)
    if q.side:
        # Also limit cumulative losses across two successive depth refinements.
        for D, x, init in ((q.D[ice], q.baseline[ice], q.e[ice]), (q.E, q.ed, q.z)):
            bound = np.maximum(abs(init) + 1.05, abs(x) - 0.55)
            r = x + D @ d
            ix = abs(r) > bound
            matrix, g = depth.add_rows(matrix, g, D[ix], x[ix] - np.sign(r[ix]) * bound[ix], cfg["cumulative"])
    matrix, g = depth.limit_change(matrix, g, q.E, q.ed, d, w * 0.4, 0.45)
    # Keep both axes of the printed material and the boards in the solve. Sparse
    # vertical-edge readings alone miss losses elsewhere on the same panel.
    for A, y in ((q.D[~ice], q.baseline[~ice]), (q.E, q.ed)):
        matrix, g = depth.limit_change(matrix, g, A, y, d, cfg["border_limit"], cfg["border_margin"])
        weight = cfg["border_pull"] * np.minimum(1.0, 3.0 / np.maximum(abs(y), 0.1)) ** 2
        matrix, g = depth.add_rows(matrix, g, A, y * 0.45, weight)
    # Protect the rest of the ice against a shift driven by a few very dense contours.
    other = ice & ~q.targets
    A, y = q.D[other], q.baseline[other]
    matrix, g = depth.limit_change(matrix, g, A, y, d, cfg["ice_limit"], cfg["ice_margin"])
    weight = cfg["ice_pull"] * np.minimum(1.0, 4.0 / np.maximum(abs(y), 0.1)) ** 2
    return depth.add_rows(matrix, g, A, 0.25 * y, weight)


def reconcile(blocks, arcs, groups, cfg):
    from .ptz_experiment import eliminate

    active_heads = {groups[key] for key, block in blocks.items() if key in arcs or block.side}
    data = {}
    for key, q in blocks.items():
        H = q.s0
        g = np.zeros_like(q.g)
        if key in arcs:
            a = arcs[key]
            H, g = depth.add_rows(H, g, a.A, *arc_objective(a, cfg["target"], cfg["ring"], cfg["outer"]))
        if q.side:
            t = depth.terms(q)
            for M, e, w in (
                (t.A, t.disparity, cfg["contrast"] * t.weights),
                (t.gap, t.gap0, cfg["gap"] * t.support),
                (t.common, t.common0, cfg["common"] * t.support),
            ):
                H, g = depth.add_rows(H, g, M, (e + M @ q.x) * cfg["gain"], w)
            H, g = depth.add_rows(H, g, q.B[::2], 0.6 * (q.xy[:, 0] + q.B[::2] @ q.x), cfg['single'])
            if len(q.r):
                H, g = depth.add_rows(
                    H, g, q.L, 0.5 * (q.r + q.L @ q.x), cfg["line"] / np.maximum(2, np.bincount(q.where)[q.where])
                )
            H, g = depth.add_rows(H, g, q.E, 0.33 * q.ed, 400.0 + 1600.0 * (abs(q.ed) < 2.0))
        guard = cfg["guard"]
        H, g = depth.add_rows(H, g, q.D, np.zeros(len(q.e)), np.where(q.layer == "ice", guard * 0.15, guard))
        nv = int(q.nv)
        H += sparse.block_diag(
            (cfg["smooth"] * q.rough + q.flow * 42.0 + sparse.eye(nv), sparse.csr_matrix((len(g) - nv,) * 2)),
            format="csr",
        )
        data[key] = H, g
    sol = {}
    for it in range(cfg["cycles"]):
        parts = {}
        for key, q in blocks.items():
            H, g = data[key]
            # A head without main-view arcs or side observations has no depth conflict to solve.
            if it and groups[key] in active_heads:
                H, g = active_limits(q, sol[key], H, g, cfg)
            parts[key] = eliminate(H, g, int(q.nv))
        update = depth.joint(
            blocks,
            parts,
            groups,
            field=cfg["scene"],
            lateral=cfg["head"],
            other=cfg["head"],
            ridge=3000.0,
            fieldridge=5000.0,
        )
        for key, d in update.items():
            if not it:
                sol[key] = d
            else:
                sol[key] += (d - sol[key]) * (0.55 if it < 3 else 0.35)
    return {key: q.x + sol[key] for key, q in blocks.items()}


def config(spec):
    return dict(
        target=spec["targets"][1],
        scene=0.0,
        head=0.85,
        ring=155.0,
        outer=1.6,
        contrast=41000.0,
        gap=51500.0,
        common=4400.0,
        gain=0.67,
        margin=0.76,
        protect=56000.0,
        smooth=13000.0,
        guard=235.0,
        cycles=10,
        border_margin=0.16,
        border_limit=10000.0,
        border_pull=1600.0,
        ice_margin=0.18,
        ice_limit=4500.0,
        ice_pull=1900.0,
        cumulative=200000.0,
        single=2400.0,
        line=4000.0,
    )


def solve(ctx, source, workers):
    tasks, groups, side, spec, ref, src, borders, anchor, out = ctx
    blocks, arcs = reload(ctx, source)
    cfg = config(spec)
    step = reconcile(blocks, arcs, groups, cfg)
    for key, q in blocks.items():
        require(np.array_equal(step[key][-int(q.nc) :], q.x[-int(q.nc) :]), "unexpected scene change")
    rows = depth.contrast_rows(blocks, {k: q.x for k, q in blocks.items()}, "depth")
    rows += depth.contrast_rows(blocks, step, "fixed_field")
    csv_file(out / "models.csv", rows)
    del blocks, arcs
    depth.commit_trials(
        ctx,
        workers,
        step,
        dict(ancestor=digest(out / "ancestor.json"), response=digest(out / "arc_index.json"), options=cfg),
    )


def run(args):
    ctx, source = setup(args)
    out = ctx[-1]
    if args.stage in ("normals", "all"):
        normal_packets(ctx, source, args.workers)
    if args.stage == "normals":
        return 0
    if args.stage in ("fit", "all") and not (out / "fit.json").exists():
        solve(ctx, source, args.workers)
    meta = read(out / "fit.json")
    require(
        meta["ancestor"] == digest(out / "ancestor.json")
        and meta["response"] == digest(out / "arc_index.json")
        and meta["options"] == config(ctx[3])
        and meta["models"] == digest(out / "models.csv")
        and meta["files"] == ps.files(ctx[1], out / "fit"),
        "different ring fit",
    )
    if args.stage in ("replay", "all"):
        depth.replay(ctx, args.workers)
    if args.stage in ("compare", "all"):
        from ..review import ptz_ice_marks as marks

        dr.report((*ctx[:-2], source / "resolved", out), args, marks=marks)
    return 0


def median_support(code, eligible, registered, current, *, growth=1.2):
    """Use the two centre ranks of each *current* region. Its registered median can come from different pixels."""
    ix = np.flatnonzero(eligible)
    if not len(ix):
        return np.empty((0, 2), int), np.empty(0)
    order = ix[np.lexsort((abs(current[ix]), code[ix]))]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(code[order]))]
    size = np.diff(np.r_[start, len(ix)])
    middle = start[:, None] + (size[:, None] - np.array([1, 0])) // 2
    ids = order[middle]
    reference = ix[np.lexsort((abs(registered[ix]), code[ix]))]
    med = np.mean(abs(registered[reference[middle]]), axis=1)
    selected = (size >= 4) & (med <= 3.0) & (np.mean(abs(current[ids]), axis=1) > med + growth)
    return ids[selected], med[selected]


def local_response(ctx, p, c, events, *, include_head=False, exclude_path=None, growth=1.2):
    b = p.b
    pg = p.root.name
    n = b.n_current
    with np.load(p.root / (p.k + "_packet.npz")) as z:
        valid = ~z["fixed"][:n]
        valid[z["ids"]] = False
        valid[[r["row"] for r in events]] = False
        if exclude_path is not None:
            valid &= z["path"][:n] != exclude_path
        code = (z["frame"][:n].astype(np.int64) * len(b.f.keys) + z["path"][:n]) * 2 + np.argmax(
            abs(z["normal"][:n]), axis=1
        )
        with np.load(ctx[-1] / "fit" / pg / (p.k + ".npz")) as state:
            err = state["err"][:n]
        ids, med = median_support(code, valid, z["corrected"][:n], err, growth=growth)
    ix = ids.ravel()
    points = np.empty((len(ix), 3))
    paths = b.a["path"][ix]
    for h in np.unique(paths):
        j = np.flatnonzero(paths == h)
        points[j] = b.f.at(b.f.keys[h], b.station[ix[j]])[0]
    frame = b.a["frame"][ix]
    direction = b.normal[ix] * np.sign(err[ix, None])

    def project(cam):
        if not len(ix):
            return np.empty(0)
        v = cam.project(b.f.core, frame, points)
        require(not v["status"].any(), "invalid median support")
        return np.einsum("ij,ij->i", b.a["uv"][ix] - v["uv"], direction)

    r, A = ps.local_jacobian(b, c, p.delta[: pj.NC], frame, project)
    require(np.allclose(r, abs(err[ix]), atol=1.0e-5), "source median mismatch")
    stop = len(p.controls) + (pj.NC if include_head else 0)
    return 0.5 * (A[::2, :stop] + A[1::2, :stop]), r.reshape(-1, 2).mean(1) - med


def mark_response(p, c, events, audit, H, g):
    """Keep the raw factor at weak positive weight. The observed dark ridge has its own normal coordinate."""
    b = p.b
    select = np.array([i for i, r in enumerate(events) if r.get("mark")], int)
    if not len(select):
        return H, g
    items = [events[i] for i in select]
    ids = np.array([r["row"] for r in items], int)
    frame = b.a["frame"][ids]
    xyz = np.array([[r["ground_x"], r["ground_y"], 0.0] for r in items]) / b.w["metres"]
    norm = np.array([[r["nx"], r["ny"]] for r in items])
    require(np.allclose(np.linalg.norm(norm, axis=1), 1.0), "invalid ridge direction")

    def project(cam):
        v = cam.project(b.f.core, frame, xyz)
        require(not v["status"].any(), "ridge projection")
        return np.einsum("ij,ij->i", b.a["uv"][ids] - v["uv"], norm)

    e, A = ps.local_jacobian(b, c, p.delta[: pj.NC], frame, project)
    # Limit influence of a long run of near-identical samples from a single image.
    weights = audit["weight_before"][select] * 0.35 / np.sqrt(np.maximum(1.0, np.bincount(frame)[frame] / 6.0))
    require(np.isfinite(e).all() and (weights > 0).all(), "invalid dark ridge")
    audit.update(mark_ids=ids, mark_xyz=xyz, mark_n=norm, mark_weight=weights, mark_start=e)
    return depth.add_rows(H, g, A[:, : len(g)], e, weights**2)


def polish(ctx, p, c, events, audit, H, g, *, responses=None, motion_step=None, gap_weight=16000.0):
    from .ptz_bundle import difference
    from scipy.sparse.linalg import spsolve

    pg, k = p.root.name, p.k
    nv = len(g)
    D = difference(nv // 3)
    H = H + 16.0 * p.b.prior + 5600.0 * (D.T @ D) + sparse.eye(nv) * 140.0
    H, g = mark_response(p, c, events, audit, H, g)
    if (pg, k) in ctx[2]:
        # The head, field, knot chart and observation order are shared with the depth solve.
        source = ctx[-2].parent if responses is None else responses
        q = depth.load(source / pg / (k + "_normal.npz"))
        t = depth.terms(q)
        for M, w in ((t.A, 18000.0 * t.weights), (t.gap, gap_weight * t.support), (q.E, 6000.0), (q.L, 2000.0)):
            if M.shape[0]:
                H, g = depth.add_rows(H, g, M[:, :nv], np.zeros(M.shape[0]), w)
    arcs = ctx[-1] / pg / (k + "_arc.npz")
    if arcs.exists():
        a = arc_packet(arcs)
        H, g = depth.add_rows(H, g, a.A[:, :nv], np.zeros(len(a.index)), 35.0)
    A, e = local_response(ctx, p, c, events)
    if motion_step is None:
        x = np.zeros(nv)
        for it in range(5):
            u = e + A @ x > 1.55
            M, v = depth.add_rows(H, g, A[u], e[u] - 1.55, 12000.0)
            step = spsolve(M.tocsc(), -v)
            require(np.isfinite(step).all(), "invalid regional correction")
            x += (step - x) * (0.7 if not it else 0.45)
        x *= min(1.0, 0.68 / max(1.0e-10, abs(x).max()))
    else:
        x = motion_step(p, H, g, A, e)
    audit.update(local_before=e, local_prediction=e + A @ x)
    if "mark_ids" in audit:
        after = p.camera(p.controls + x, p.delta)
        q = after.project(p.b.f.core, p.b.a["frame"][audit["mark_ids"]], audit["mark_xyz"])
        require(not q["status"].any(), "failed mark projection")
        audit["mark_end"] = np.einsum("ij,ij->i", p.b.a["uv"][audit["mark_ids"]] - q["uv"], audit["mark_n"])
    return x
