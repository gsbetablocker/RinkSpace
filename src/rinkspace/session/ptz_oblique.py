"""A bounded side-head update, followed by native paint and contour evidence."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from shutil import copyfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse

from . import ptz_depth_fit as df, ptz_ice_marks as im, ptz_shift as ps, ptz_parallax as pa
from .ptz_experiment import eliminate, save_arrays
from ..review.ptz_inputs import require, read, digest
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..storage import AssetStore


def setup(args):
    data = AssetStore(Path.cwd()).data.resolve()
    parent = (data / args.oblique_from).resolve()
    out = (data / args.out).resolve()
    ctx, ancestor = im.setup(Namespace(**{**vars(args), "out": parent, "resume": True, "stage": "compare"}))
    tasks, groups, side, _, ref, src, borders, anchor, _ = ctx
    require(
        out.is_relative_to(data)
        and all(
            not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (ref, src, borders, anchor, ancestor, parent, *[w["out"] for w in tasks.values()])
        ),
        "separate oblique output required",
    )
    for folder in (parent, parent / "resolved"):
        result = read(folder / "result.json")
        require(all(digest(folder / p) == h for p, h in result["hashes"].items()), "reconciled artifacts changed")
        require(read(folder / "fit.json")["files"] == ps.files(groups, folder / "fit"), "reconciled fit changed")
        replay = read(folder / "replay.json")
        require(
            replay["fit"] == digest(folder / "fit.json")
            and all(digest(folder / p) == h for p, h in replay["files"].items()),
            "reconciled replay changed",
        )
    key = dict(
        schema="rinkspace.ptz-oblique/1",
        parent=digest(parent / "result.json"),
        resolved=digest(parent / "resolved/result.json"),
        experiment=digest(args.spec),
    )
    if out.exists() and any(out.iterdir()):
        require(args.resume and read(out / "inputs.json") == key, "input or resume mismatch")
    else:
        require(args.stage in ("all", "normals"), "start with normals")
        out.mkdir(exist_ok=True, parents=True)
        for pg in tasks:
            require((out / pg).resolve().parent == out, "programme path")
            (out / pg).mkdir(exist_ok=True)
        save_json(out / "inputs.json", key)
    return (*ctx[:-2], parent, out)


def normals(ctx, workers):
    from ..review.ptz_oblique import capture

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    end = end_keys(ctx)
    capture(ctx, workers)
    # Reuse native strips and their Jacobians for comparison. The preceding
    # parameter vector changes, but neither input pixels nor the camera chart do.
    manifest = {}
    for name, h in read(parent / "arc_index.json").items():
        require(digest(parent / name) == h, "changed main-view arc")
        pg, filename = name.split("/")
        k = filename.removesuffix("_arc.npz")
        a = arrays(parent / name)
        with np.load(parent / "resolved/fit" / pg / (k + ".npz")) as z:
            require(np.array_equal(z["pts"][a["frame"]], a["pts"]), "arc clock")
            a["before"] = z["err"][a["index"]]
        save_arrays(out / name, **a)
        manifest[name] = digest(out / name)
    save_json(out / "arc_index.json", manifest)
    save_json(
        out / "ancestor.json",
        dict(arc=digest(parent / "arc_index.json"), solution=digest(parent / "resolved/result.json")),
    )
    path = out / "normals.json"
    index = read(path) if path.exists() else {}
    with ThreadPoolExecutor(workers) as pool:
        pending = {}
        for pg, k in sorted(side | end):
            name = pg + "/" + k + "_normal.npz"
            if name in index:
                require(digest(out / name) == index[name], "response block changed")
            else:
                pending[name] = pool.submit(df.build, ctx, pg, k)
        for name, job in pending.items():
            index[name] = job.result()
            save_json(path, index)
        jobs = {pg + "/" + k + "_shallow.npz": pool.submit(end_rows, ctx, pg, k) for pg, k in sorted(end)}
        save_json(out / "shallow.json", {name: job.result() for name, job in jobs.items()})


def end_keys(ctx):
    return {(pg, k) for pg, k in ctx[1] if ctx[0][pg]["shots"][k]["mount"] == "end"}


def end_config():
    return dict(
        weight=3450.0, guard=15500.0, head=0.35, cost=380000.0, margin=0.12, line=1.3, cycles=16, ink=5400.0
    )


def config():
    return dict(
        head=0.42,
        delta=64000.0,
        gap=28000.0,
        common=5000.0,
        ice=21000.0,
        guard=18000.0,
        edge=5100.0,
        cycles=18,
        corridor=2450000.0,
        step=0.60,
        cost=680000.0,
        lat=120000.0,
        motion=18000.0,
    )


def guard_pairs(H, g, t, d, corridor, step):
    """A small improvement on each axis before trading one error for another.
    Never drive through zero. Give multiple edges on a frame one common budget.
    """
    multiplicity = np.bincount(t.i)[t.i]
    for D, r, w, margin in (
        (t.gap, t.gap0, corridor, -step),
        (t.A, t.disparity, corridor / multiplicity, -2.0 * step),
        (t.common, t.common0, corridor * 0.2, 0.1),
    ):
        H, g = df.limit_change(H, g, D, r, d, w, np.maximum(-abs(r) * 0.46, margin))
    return H, g


def trial(
    blocks,
    groups,
    *,
    sel=None,
    head,
    delta,
    gap,
    common,
    edge,
    guard,
    ice,
    motion,
    cycles,
    lat,
    cost,
    corridor,
    step,
):
    """Minimize the increment to the accepted fit, keeping all physical field coordinates fixed."""
    terms = {}
    for k, q in blocks.items():
        t = df.terms(q)
        n = int(q.nv)
        H = q.H + sparse.block_diag(
            (motion * q.rough + 42 * q.flow + sparse.eye(n), sparse.csr_matrix((len(q.g) - n,) * 2)), format="csr"
        )
        g = np.zeros_like(q.g)
        for D, r, w in (
            (t.A, t.disparity, t.weights * delta),
            (t.gap, t.gap0, t.support * gap),
            (t.common, t.common0, t.support * common),
            (q.B[::2], q.xy[:, 0] * 0.5, 1800.0),
            (q.L, q.r * 0.5, lat / np.maximum(2, np.bincount(q.where)[q.where])),
            (q.E, q.z * 0.55, edge),
            (q.D, q.e * 0.24, 2400 * np.minimum(1.0, 3 / np.maximum(0.1, abs(q.e))) ** 2),
        ):
            H, g = df.add_rows(H, g, D, r, w)
        terms[k] = H, g, t
    sol = {}
    for it in range(cycles):
        parts = {}
        for k, q in blocks.items():
            H, g, t = terms[k]
            if it:
                d = sol[k]
                H, g = guard_pairs(H, g, t, d, corridor, step)
                ii = q.layer == "ice"
                for D, r, w, margin in (
                    (q.D[ii], q.e[ii], ice, 0.16),
                    (q.D[~ii], q.e[~ii], guard, 0.18),
                    (q.E, q.z, guard * 3, 0.10),
                    (q.L, q.r, lat, 0.16),
                ):
                    H, g = df.limit_change(H, g, D, r, d, w, margin)
                v = q.e + q.D @ d
                limit = np.maximum(q.median + 1.27, abs(q.e) - 0.20)
                u = (abs(v) > limit) & (q.median <= 3.0)
                H, g = df.add_rows(H, g, q.D[u], q.e[u] - np.sign(v[u]) * limit[u], cost)
            parts[k] = eliminate(H, g, int(q.nv))
        upd = df.joint(blocks, parts, groups, lateral=head, ridge=3000.0, selection=sel)
        for k, d in upd.items():
            if not it:
                sol[k] = d
            else:
                sol[k] += (d - sol[k]) * (0.42 if it < 3 else 0.22)
    return sol


def fit(ctx, workers):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    path = out / "fit"
    for pg in tasks:
        (path / pg).mkdir(exist_ok=True, parents=True)
    blocks = {}
    end = end_keys(ctx)
    shallow = {}
    manifest = read(out / "shallow.json")
    files = read(out / "normals.json")
    for pg, k in groups:
        name = pg + "/" + k + ".npz"
        if (pg, k) not in side | end:
            copyfile(parent / "fit" / name, path / name)
            continue
        block = pg + "/" + k + "_normal.npz"
        require(digest(out / block) == files[block], "changed side normal")
        q = df.load(out / block)
        require(str(q.source) == digest(parent / "fit" / name), "camera chart changed")
        df.regularize(q)
        if (pg, k) in end:
            name = pg + "/" + k + "_shallow.npz"
            require(digest(out / name) == manifest[name], "changed end response")
            a = q.shallow = im.arc_packet(out / name)
            survey = out / pg / (k + "_paint.npz")
            require(
                str(a.parent) == str(q.source)
                and str(a.source) == (digest(survey) if survey.exists() else "")
                and np.array_equal(a.pts, q.pts[a.frame]),
                "end samples",
            )
            shallow[pg, k] = q
        else:
            blocks[pg, k] = q
    cfg = config()
    rows = df.contrast_rows(blocks, {k: q.g * 0 for k, q in blocks.items()}, "parent")
    for tag in ("fixed", "pivot", "pupil", "lens", "fixed_readout"):
        move = trial(blocks, groups, sel=pa.GROUPS[tag], **cfg)
        rows += df.contrast_rows(blocks, move, tag)
    csv_file(out / "models.csv", rows)
    if shallow:
        move.update(end_trial(shallow, groups, **end_config()))
        blocks.update(shallow)
    log = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {}
        for key, q in blocks.items():
            require(not move[key][-int(q.nc) :].any(), "field must be shared and fixed")
            jobs[key] = pool.submit(df.apply_step, ctx, *key, path, move[key])
        for key, job in jobs.items():
            log.append(dict(job.result(), invalid_x=blocks[key].failed_crossings.tolist()))
    save_json(
        out / "fit.json",
        dict(
            normal=log,
            files=ps.files(groups, path),
            models=digest(out / "models.csv"),
            options=cfg,
            response=digest(out / "normals.json"),
            arcs=digest(out / "arc_index.json"),
            shallow=digest(out / "shallow.json"),
            paint=digest(out / "paint_index.json"),
            end=end_config(),
        ),
    )


def run(args):
    ctx = setup(args)
    parent, out = ctx[-2:]
    if args.stage in ("normals", "all") and not (out / "fit.json").exists():
        normals(ctx, args.workers)
    if args.stage == "normals":
        return 0
    if args.stage in ("fit", "all") and not (out / "fit.json").exists():
        fit(ctx, args.workers)
    info = read(out / "fit.json")
    require(
        info["options"] == config()
        and info["files"] == ps.files(ctx[1], out / "fit")
        and info["models"] == digest(out / "models.csv")
        and info["response"] == digest(out / "normals.json")
        and info["arcs"] == digest(out / "arc_index.json"),
        "oblique trial changed",
    )
    require(
        info["shallow"] == digest(out / "shallow.json")
        and info["end"] == end_config()
        and info["paint"] == digest(out / "paint_index.json"),
        "changed end trial",
    )
    for index in ("normals.json", "arc_index.json", "shallow.json"):
        require(all(digest(out / p) == h for p, h in read(out / index).items()), "changed response")
    if args.stage in ("replay", "all"):
        df.replay(ctx, args.workers)
    if args.stage in ("compare", "all"):
        from ..review import ptz_oblique

        ptz_oblique.compare((*ctx[:-2], parent / "resolved", out), args)
    return 0


def representatives(a, errors, projection_normals):
    """Keep the median signed sample of each coherent section, including both shallow flanks."""
    ii = np.flatnonzero(a["used"] & (a["goal"] != 2))
    ids = a["index"][ii]
    normal = projection_normals[ids]
    # The image scan can run against the direction of the current projected
    # normal. Convert its offset before grouping or picking a median sample.
    shift = a["measured"][:, ii, 0].mean(0) * np.sum(a["normal"][ii] * normal, axis=1)
    signed = (errors[ids] + shift) * np.sign(normal[:, 1])
    cells = np.column_stack([a["frame"][ii], a["pid"][ii], (a["uv"][ii] // [256, 64]).astype(int)])
    _, code = np.unique(cells, axis=0, return_inverse=True)
    order = np.lexsort((signed, code))
    begin = np.flatnonzero(np.r_[True, np.diff(code[order]) != 0]) if len(ii) else np.empty(0, int)
    count = np.diff(np.r_[begin, len(ii)])
    mid = order[begin + count // 2]
    mad = np.abs(signed[order] - np.repeat(signed[mid], count))
    agree = np.add.reduceat((mad < 2.5).astype(int), begin)
    ok = (count >= 3) & (agree >= 0.70 * count)
    return ii[mid[ok]], agree[ok]


def end_rows(ctx, pg, k):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    p, c, _ = df.restore(tasks[pg], k, spec, src, borders, parent, False)
    survey = out / pg / (k + "_paint.npz")
    if not survey.is_file():
        # A cut without visible transverse paint still shares its head and
        # contributes every original row to the physical normal equations.
        empty = np.empty(0, int)
        a = dict(
            used=np.empty(0, bool),
            goal=empty,
            index=empty,
            pid=empty,
            frame=empty,
            measured=np.empty((2, 0, 6)),
            normal=np.empty((0, 2)),
            uv=np.empty((0, 2)),
            family=empty,
        )
    else:
        a = arrays(survey)
    b = p.b
    with np.load(parent / "fit" / pg / (k + ".npz")) as z:
        ix, support = representatives(a, z["err"], b.normal)
        ids = a["index"][ix]
        measured = z["err"][ids]
    # Preserve the original station and signed normal of the native factor.
    xyz = np.empty((len(ids), 3))
    frame = a["frame"][ix]
    for h in np.unique(a["pid"][ix]):
        take = a["pid"][ix] == h
        xyz[take] = b.f.at(b.f.keys[h], b.station[ids[take]])[0]
    normal = b.normal[ids]
    uv = a["uv"][ix]

    def project(cam):
        if not len(ids):
            return np.empty(0)
        v = cam.project(b.f.core, frame, xyz)
        require(not v["status"].any(), "invalid end perspective")
        return np.einsum("ij,ij->i", normal, uv - v["uv"])

    e, A = ps.local_jacobian(b, c, p.delta[: len(pa.CAMERA)], frame, project)
    require(np.allclose(e, measured, atol=1.0e-5), "changed end support")
    A = sparse.hstack((A, sparse.csr_matrix((len(e), len(p.delta) - len(pa.CAMERA)))), format="csr")
    offset = a["measured"][:, ix, 0].mean(0) * np.sum(normal * a["normal"][ix], 1)
    path = out / pg / (k + "_shallow.npz")
    save_arrays(
        path,
        index=ids,
        support=support,
        frame=frame,
        pid=a["pid"][ix],
        pts=c.pts[frame],
        e=e,
        offset=offset,
        uv=uv,
        family=a["family"][ix],
        data=A.data,
        indices=A.indices,
        indptr=A.indptr,
        shape=A.shape,
        parent=digest(parent / "fit" / pg / (k + ".npz")),
        source=digest(survey) if survey.exists() else "",
    )
    print("shallow sections", pg, k, len(ids), flush=True)
    return digest(path)


def end_trial(
    blocks,
    groups,
    *,
    head=0.45,
    weight=3000.0,
    cost=120000.0,
    guard=8000.0,
    ink=5000.0,
    line=1.25,
    cycles=11,
    margin=0.22,
):
    systems = {}
    for key, q in blocks.items():
        a = q.shallow
        nv = int(q.nv)
        H = q.H + sparse.block_diag(
            (16000.0 * q.rough + q.flow * 40.0 + sparse.eye(nv), sparse.csr_matrix((len(q.g) - nv,) * 2)),
            format="csr",
        )
        err = a.e + a.offset * 0.5
        # Saturate each segment's contribution. A noisy, highly elongated arc
        # must not receive a larger vote just because it spans more pixels.
        density = np.unique(np.c_[a.frame, a.pid], axis=0, return_inverse=True, return_counts=True)
        mass = weight * np.minimum(1.0, a.support / 6.0) / np.sqrt(density[2][density[1]])
        mass *= np.where(a.family == 0, line, 1.0) * np.minimum(1.0, 7.0 / np.maximum(0.1, abs(err))) ** 3
        H, g = df.add_rows(H, np.zeros_like(q.g), a.A, err, mass)
        H, g = df.add_rows(H, g, q.D, 0.18 * q.e, 1200.0 * np.minimum(1.0, 3.0 / np.maximum(0.1, abs(q.e))) ** 2)
        H, g = df.add_rows(H, g, q.E, 0.48 * q.z, 3200.0)
        mask = q.layer != "ice"
        H, g = df.add_rows(
            H, g, q.D[mask], 0.55 * q.e[mask], ink * np.minimum(1.0, 3.0 / np.maximum(0.1, abs(q.e[mask]))) ** 2
        )
        systems[key] = H, g
    sol = {}
    for it in range(cycles):
        parts = {}
        for key, q in blocks.items():
            H, g = systems[key]
            if it:
                d = sol[key]
                r = q.e + q.D @ d
                limit = np.maximum(q.median + 1.25, abs(q.e) - 0.10)
                ix = (abs(r) > limit) & (q.median <= 3.0)
                H, g = df.add_rows(H, g, q.D[ix], q.e[ix] - np.sign(r[ix]) * limit[ix], cost)
                H, g = df.limit_change(H, g, q.D, q.e, d, np.where(q.layer == "ice", guard, guard * 3.0), margin)
                H, g = df.limit_change(H, g, q.E, q.z, d, guard * 3.0, 0.12)
                a = q.shallow
                H, g = df.limit_change(H, g, a.A, a.e + 0.5 * a.offset, d, guard * 0.3, 0.42)
            parts[key] = eliminate(H, g, int(q.nv))
        update = df.joint(blocks, parts, groups, other=head, ridge=4600.0)
        for key, d in update.items():
            if it:
                sol[key] += (d - sol[key]) * (0.45 if it < 3 else 0.18)
            else:
                sol[key] = d
    return sol


def boundary_data(events, b):
    """A second image coordinate, distinct from the retained native stripe/contour."""
    select = np.array([i for i, r in enumerate(events) if r.get("paint")], int)
    items = [events[i] for i in select]
    ids = np.array([r["row"] for r in items], int)
    station = np.array([r["paint_station"] for r in items])
    a = dict(
        path=np.array([r["paint_pid"] for r in items], int),
        frame=b.a["frame"][ids],
        station=station,
        uv=np.array([[r["paint_x"], r["paint_y"]] for r in items]),
        radius=np.full(len(ids), 0.02),
        fixed=np.zeros(len(ids), bool),
        keep=np.ones(len(ids), bool),
        row=np.arange(len(ids)),
    )
    return select, ids, a


REFINEMENT = dict(
    schema="rinkspace.ptz-oblique-polish/2",
    background=68.0,
    local=1.49,
    soft_bound=0.78,
    max_step=1.20,
    gap_weight=196000.0,
    retained_colour_weight=0.15,
    steps=12,
)


def polish(ctx, p, c, events, audit, H, g):
    from ..review.ptz_geometry import residuals

    b = p.b
    select, ids, a = boundary_data(events, b)
    if len(ids):
        v = residuals(b.f, a, c, init=a["station"])

        def project(cam):
            q = cam.project(b.f.core, a["frame"], v["xyz"])
            require(not q["status"].any(), "colour edge projection")
            return np.einsum("ij,ij->i", a["uv"] - q["uv"], v["normal"])

        e, A = ps.local_jacobian(b, c, p.delta[: len(pa.CAMERA)], a["frame"], project)
        require(np.isfinite(e).all() and np.allclose(e, v["err"], atol=1.0e-4), "colour residual")
        count = np.bincount(a["frame"])[a["frame"]]
        w = (
            0.5
            * audit["weight_before"][select]
            * np.minimum(1.0, 4.0 / np.maximum(abs(e), 0.1))
            / np.sqrt(np.maximum(1.0, count / 5.0))
        )
        require((w > 0).all(), "invalid contour weight")
        H, g = df.add_rows(H, g, A[:, : len(g)], e, w**2)
        audit.update(
            blue_ids=ids,
            blue_station=a["station"],
            blue_uv=a["uv"],
            blue_path=a["path"],
            blue_weight=w,
            blue_before=e,
        )
    changed = (p.root.name, p.k) in (ctx[2] | end_keys(ctx))
    step = im.polish(
        ctx,
        p,
        c,
        events,
        audit,
        H,
        g,
        responses=ctx[-1],
        motion_step=stabilize if changed else None,
        gap_weight=REFINEMENT["gap_weight"],
    )
    if len(ids):
        current = p.camera(p.controls + step, p.delta)
        after = residuals(b.f, a, current, init=a["station"])
        require(np.isfinite(after["err"]).all(), "unresolved arc reading")
        audit.update(blue_after=after["err"])
    return step


def stabilize(p, H, g, A, e):
    """Follow measured motion at knot times, sharing an interval budget among background sectors.

    Use the signed residual at the current position. Penalising just the
    magnitude of a correction would also suppress genuine short camera moves.
    """
    from scipy.sparse.linalg import spsolve

    b = p.b
    n = len(g)
    start = 3 * n - 9
    F = b.L[start:]
    r = F @ p.controls + b.offset[start:]
    cfg = REFINEMENT
    H, g = df.add_rows(H, g, F, r, cfg["background"])
    # Keep a local outlier from scaling the correction of a complete shot.
    # The final box is loose enough to allow short, matched changes of speed.
    x = np.zeros(n)
    for it in range(cfg["steps"]):
        ix = e + A @ x > cfg["local"]
        M, v = df.add_rows(H, g, A[ix], e[ix] - cfg["local"], 29000.0)
        active = abs(x) > cfg["soft_bound"]
        M = M + sparse.diags(110000.0 * active)
        v = v - 110000.0 * active * np.sign(x) * cfg["soft_bound"]
        update = spsolve(M.tocsc(), -v)
        require(np.isfinite(update).all(), "invalid motion correction")
        x += (np.clip(update, -cfg["max_step"], cfg["max_step"]) - x) * (0.55 if it < 3 else 0.30)
    return x
