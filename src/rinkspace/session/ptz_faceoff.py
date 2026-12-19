"""Joint incremental solve for a measured faceoff stripe, physical heads and continuous PTZ."""

from __future__ import annotations

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse

from . import ptz_depth_fit as df, ptz_joint as pj, ptz_oblique as ob, ptz_parallax as pa, ptz_shift as ps
from .ptz_experiment import eliminate, save_arrays
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import residuals
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_parallax import rows
from ..review.ptz_shift import ice_samples
from ..storage import AssetStore


def checked_solution(folder, groups):
    result, fit, replay = (read(folder / name) for name in ("result.json", "fit.json", "replay.json"))
    require(
        all(digest(folder / p) == h for p, h in result["hashes"].items())
        and fit["files"] == ps.files(groups, folder / "fit")
        and replay["fit"] == digest(folder / "fit.json")
        and all(digest(folder / p) == h for p, h in replay["files"].items()),
        "parent solution changed",
    )


def setup(args):
    data = AssetStore(Path.cwd()).data.resolve()
    folder = (data / args.faceoff_from).resolve()
    out = (data / args.out).resolve()
    ctx = ob.setup(Namespace(**{**vars(args), "out": folder, "resume": True, "stage": "compare"}))
    tasks, groups, side, spec, ref, src, borders, ancestor, _ = ctx
    parent = folder / "resolved"
    require(
        out.is_relative_to(data)
        and all(
            not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (ref, src, borders, ancestor, folder, *[w["out"] for w in tasks.values()])
        ),
        "separate faceoff output required",
    )
    for d in (folder, parent):
        checked_solution(d, groups)
    require(read(parent / "inputs.json")["source"] == digest(folder / "fit.json"), "different parent fit")
    tasks = {pg: dict(w, faceoff=args.faceoff) for pg, w in tasks.items()}
    for w in tasks.values():
        pa.context(w, spec["targets"])
    key = dict(
        schema="rinkspace.ptz-faceoff/2",
        parent=digest(parent / "result.json"),
        inputs=digest(folder / "inputs.json"),
        experiment=digest(args.spec),
        label=args.faceoff,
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
    return tasks, groups, side, spec, ref, src, borders, parent, out


def restore(ctx, pg, k):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    w = tasks[pg]
    previous = dict(w, circle_labels=()) if w.get("circle_labels") else dict(w, faceoff=None)
    p, c, _ = df.restore(previous, k, spec, src, borders, parent, (pg, k) in side)
    b = p.b
    b.w = w
    p.scene = pa.ring_directions(b, spec["targets"])
    p.delta = np.r_[p.delta, np.zeros(7 if p.scene.circles else 3)]
    p.set_scene(p.delta)
    z = arrays(parent / "fit" / pg / (k + ".npz"))
    # Restore the last identity ledger exactly, including the original search windows.
    audit = {
        h: v for h, v in z.items() if h.startswith(("material_", "weight_", "blue_", "mark_")) or h == "reweighted"
    }
    events = [
        r
        for r in rows(w.get("material_ledger", parent / "materials.csv"))
        if r["programme"] == pg and r["shot"] == k
    ]
    if events or "reweighted" in audit:
        ids = audit["reweighted"]
        sub = audit["material_ids"]
        require(
            np.array_equal(ids, [int(r["row"]) for r in events])
            and np.array_equal(c.pts[b.a["frame"][ids]], [int(r["pts"]) for r in events])
            and np.array_equal(b.a["path"][sub], audit["material_before"])
            and np.array_equal(b.a["weight"][ids], audit["weight_before"]),
            "material ledger",
        )
        b.a["weight"][ids] *= audit["weight_factor"]
        require((b.a["weight"][ids] > 0).all(), "lost material readings")
        b.a["path"][sub] = audit["material_after"]
        stations = {int(r["row"]): float(r["station"]) for r in events if int(r["destination"]) >= 0}
        require(set(sub) == set(stations), "missing material seed")
        b.a["station"][sub] = [stations[i] for i in sub]
        b.a["radius"][sub] = 0.025
    return p, c, z, audit


def supplemental(p, c, audit, *, derivative):
    b = p.b
    for key in ("blue", "mark"):
        if key + "_ids" not in audit:
            continue
        ids = audit[key + "_ids"]
        frame = b.a["frame"][ids]
        if key == "blue":
            a = dict(
                frame=frame,
                path=audit["blue_path"],
                uv=audit["blue_uv"],
                station=audit["blue_station"],
                fixed=np.zeros(len(ids), bool),
                radius=np.full(len(ids), 0.02),
                keep=np.ones(len(ids), bool),
                row=np.arange(len(ids)),
            )
            r = residuals(b.f, a, c, init=a["station"])
            xyz, n, uv = r["xyz"], r["normal"], a["uv"]
        else:
            xyz, n, uv = audit["mark_xyz"], audit["mark_n"], b.a["uv"][ids]
            if getattr(b.f, "marking_plane", None) is not None:
                from ..review.ptz_geometry import marking_surface
                xyz = marking_surface(xyz, b.f.marking_plane)

        def project(cam):
            v = cam.project(b.f.core, frame, xyz)
            require(not v["status"].any(), "supplemental projection")
            return np.einsum("ij,ij->i", uv - v["uv"], n)

        name = "blue_after" if key == "blue" else "mark_end"
        if derivative:
            e, A = ps.local_jacobian(b, c, p.delta[: pj.NC], frame, project)
            require(np.allclose(e, audit[name], atol=1.0e-4), "parent auxiliary residual")
            yield A, audit[key + "_weight"] ** 2
        else:
            audit[name] = project(c)
            require(np.isfinite(audit[name]).all(), "auxiliary residual")


def reread(p, c, z):
    b = p.b
    n = b.n_current
    paths = [p.labels.index(h) for h in (p.scene.circles[:3] or [p.scene.faceoff])]
    mask = np.isin(b.a["path"][:n], paths) & ~b.a["fixed"][:n]
    with np.load(p.root / (p.k + "_packet.npz")) as s:
        mask[s["ids"]] = False
    if "reweighted" in z:
        mask[z["reweighted"]] = False
    ix = np.flatnonzero(mask)
    a = {h: b.a[h][ix] for h in pj.MATERIAL}
    sample = dict(
        index=ix, frame=a["frame"], pts=c.pts[a["frame"]], before=z["err"][ix], used=np.zeros(len(ix), bool)
    )
    if len(ix):
        family, profile, ambiguous, width, scales, raw, trials, supported, used, m = ice_samples(
            b.w, p.k, c, a, ix
        )
        sample.update(
            family=family,
            profile=profile,
            ambiguous=ambiguous,
            width=width,
            scales=scales,
            raw=raw,
            flags=np.array([t[1:] for t in trials]),
            supported=supported,
            used=used,
            measurements=m,
            normal=a["normal"],
            original=a["uv"],
        )
    if p.scene.circles:
        from .ptz_circle_fit import qualify

        qualify(p, c, sample, paths)
    return sample


def response(p, c, sample):
    b = p.b
    ix = sample["index"][sample["used"]]
    if not len(ix):
        return np.empty(0), sparse.csr_matrix((0, len(p.controls) + pj.NC + (7 if p.scene.circles else 3)))
    a = {h: b.a[h][ix] for h in pj.MATERIAL}
    a["uv"] = a["uv"] + sample["measurements"][:, sample["used"], 0].mean(0)[:, None] * a["normal"]
    r = residuals(b.f, a, c, init=b.station[ix])
    xyz, n = r["xyz"], r["normal"]
    frame = a["frame"]

    def project(cam):
        v = cam.project(b.f.core, frame, xyz)
        require(not v["status"].any(), "faceoff projection")
        return np.einsum("ij,ij->i", a["uv"] - v["uv"], n)

    e, A = ps.local_jacobian(b, c, p.delta[: pj.NC], frame, project)
    u = c.project(b.f.core, frame, xyz, jac=True)
    require(np.allclose(e, r["err"], atol=1.0e-5) and not u["status"].any(), "invalid stripe derivative")
    xy = -np.einsum("ij,ijk->ik", n, u["jacobian_xyz"])[:, :2] / (100 * b.w["metres"])
    if p.scene.circles:
        from .ptz_circle_fit import columns

        return e, sparse.hstack((A, columns(p, a["path"], xyz, xy)), format="csr")
    key = b.f.keys[a["path"][0]]
    par = b.f.paths[key]["parameters"]
    unit = (xyz[:, :2] - par[:2]) / par[3]
    return e, sparse.hstack((A, np.c_[xy, np.sum(xy * unit, axis=1)]), format="csr")


def build(ctx, pg, k):
    from .ptz_ice_marks import local_response

    p, c, z, audit = restore(ctx, pg, k)
    b = p.b
    parent, out = ctx[-2:]
    sample = reread(p, c, z)
    e, R = response(p, c, sample)
    nc = 7 if p.scene.circles else 3
    regional, local = local_response(
        (*ctx[:-1], parent),
        p,
        c,
        [dict(row=i) for i in audit.get("reweighted", [])],
        include_head=True,
        exclude_path=None if p.scene.circles else p.labels.index(p.scene.faceoff),
        growth=0.65,
    )
    sc = p.set_scene(p.delta)
    # Only the new directions are free. The full native normal matrix
    # includes every primary, archive, crossing, side edge and motion row.
    sc = replace(sc, directions=sc.directions[:, -nc:])
    (H, g), cost = b.linearize(p.controls, c.rig, p.delta[: pj.NC], scene=sc, reduce=False)
    for A, weights in supplemental(p, c, audit, derivative=True):
        M = sparse.hstack((A, sparse.csr_matrix((len(weights), nc))), format="csr")
        H = H + M.T.multiply(weights) @ M
    nv = len(p.controls)
    values = {}
    require(regional.shape == (len(local), nv + pj.NC), "regional guard shape")
    for h, M in dict(H=H, R=R, P=b.prior, A=regional).items():
        M = M.tocsr()
        M.eliminate_zeros()
        for attr in ("data", "indices", "indptr", "shape"):
            values[h + attr] = getattr(M, attr)
    path = out / pg / (k + "_normal.npz")
    save_arrays(
        path,
        **values,
        **sample,
        nv=nv,
        nc=nc,
        side=(pg, k) in ctx[2],
        g=g,
        cost=cost,
        e=e,
        local=local,
        source=digest(parent / "fit" / pg / (k + ".npz")),
        clock=c.pts,
        delta=p.delta,
        primary=b.n_current,
        total=len(b.a["row"]),
        source_sha256=b.w["source_sha256"],
    )
    print(pg, k, len(e), "/", len(sample["index"]), "stripe", len(b.a["row"]), "total", flush=True)
    return digest(path)


def normals(ctx, workers):
    out = ctx[-1]
    path = out / "normals.json"
    index = read(path) if path.exists() else {}
    with ThreadPoolExecutor(workers) as pool:
        pending = {}
        for pg, k in sorted(ctx[1]):
            name = pg + "/" + k + "_normal.npz"
            if name in index:
                require(digest(out / name) == index[name], "changed joint matrix")
            elif workers == 1:
                index[name] = build(ctx, pg, k)
                save_json(path, index)
            else:
                pending[name] = pool.submit(build, ctx, pg, k)
        for name, job in pending.items():
            index[name] = job.result()
            save_json(path, index)


def run(args):
    ctx = setup(args)
    if args.stage in ("normals", "all"):
        normals(ctx, args.workers)
    if args.stage == "normals":
        return 0
    return solve(ctx, args)


def load_blocks(ctx):
    tasks, groups, *_, parent, out = ctx
    manifest = read(out / "normals.json")
    blocks = {}
    for pg, k in groups:
        name = pg + "/" + k + "_normal.npz"
        require(digest(out / name) == manifest[name], "changed faceoff block")
        z = arrays(out / name)
        require(
            str(z["source"]) == digest(parent / "fit" / pg / (k + ".npz"))
            and str(z["source_sha256"]) == tasks[pg]["source_sha256"]
            and np.array_equal(z["clock"][z["frame"]], z["pts"]),
            "wrong source for faceoff block",
        )
        for h in ("H", "R", "P", "A"):
            z[h] = sparse.csr_matrix(
                tuple(z.pop(h + key) for key in ("data", "indices", "indptr")), shape=tuple(z.pop(h + "shape"))
            )
        require(z["A"].shape == (len(z["local"]), int(z["nv"]) + pj.NC), "regional guard binding")
        z.pop("raw", None)
        blocks[pg, k] = Namespace(**z)
    # The preceding side response is a stability prior on camera motion only.
    # Use its knot chart, never its oblique-stage residual as a new measurement.
    guard_root = next(iter(tasks.values())).get("guard_root", parent.parent)
    guards = read(guard_root / "normals.json")
    require(digest(guard_root / "normals.json") == read(guard_root / "fit.json")["response"], "side guards")
    for pg, k in ctx[2]:
        q = blocks[pg, k]
        name = pg + "/" + k + "_normal.npz"
        require(digest(guard_root / name) == guards[name], "changed side guard")
        aux = df.load(guard_root / name)
        require(aux.nv == q.nv and np.array_equal(aux.pts, q.clock), "side control chart")
        t = df.terms(aux)
        for M, w in [
            (t.A, 20000 * t.weights),
            (t.gap, 50000 * t.support),
            (t.common, 5000 * t.support),
            (aux.E, 35.0),
            (aux.D, 12.0),
        ]:
            B = M[:, : int(q.nv) + pj.NC]
            q.H += sparse.block_diag((B.T.multiply(w) @ B, sparse.csr_matrix((int(q.nc), int(q.nc)))))
    return blocks


def options():
    return dict(
        mass=60.0,
        scale=1.5,
        control=90.0,
        motion=1.0,
        mount=580000.0,
        cap=0.022,
        field=40.0,
        limits=[5.0, 5.0, 2.5],
        iterations=30,
        margin=0.25,
        protect=275.0,
        regional=1150.0,
        aligned=10.0,
        camera_gain=0.12,
    )


def weighted_readings(q, d, cfg):
    # Two scans of one stripe share a single budget. Cap each exposure,
    # so a short visible arc and a long front-facing arc can both contribute.
    frame = q.frame[q.used]
    u = q.e + q.R @ d
    # Keep a bounded preference for repeatable pixels already close to the
    # parent. This prevents a better tail from displacing most of a short arc.
    anchor = 1.0 + cfg["aligned"] / (1.0 + (q.e / 1.25) ** 2)
    if "transverse" in cfg:
        part = q.part[q.used]
        frame = frame * 3 + part
        anchor *= np.where(part == 0, 1.0, 1.0 - cfg["transverse"] * q.sight[q.used])
    return cfg["mass"] * anchor / np.maximum(8, np.bincount(frame)[frame]) / np.hypot(1.0, u / cfg["scale"])


def joint(blocks, groups, cfg):
    """Incremental bundle with the preceding camera solution as the reference.

    Keep full curvature and all mixed terms of the original Huber objective.
    Damp the camera gradient at the preceding solution, retaining an explicit
    contribution from all native rows on installations with stripe evidence.
    The new field gradient is untouched. Rescore the extra stripe observations
    with a smooth robust loss, then back-substitute every PTZ spline.
    """
    base = {}
    update = {}
    nc = len(cfg["limits"])
    require(all(q.nc == nc for q in blocks.values()), "different field coordinates")
    coupled = {groups[k] for k, q in blocks.items() if np.any(q.H[-nc:].data) or len(q.e)}
    for key, q in blocks.items():
        nv = int(q.nv)
        D = cfg["motion"] * q.P + cfg["control"] * sparse.eye(nv)
        H = q.H + sparse.block_diag((D, sparse.csr_matrix((pj.NC + nc, pj.NC + nc))))
        # Stabilise both middle ranks of fragile neighbouring regions. The
        # observed displacement is relative to the previous camera and head.
        guard = cfg["regional"] * np.clip((q.local - 0.75) / 0.45, 0.0, 1.0) / np.maximum(0.20, 2.0 - q.local) ** 2
        H += sparse.block_diag((q.A.T.multiply(guard) @ q.A, sparse.csr_matrix((nc, nc))))
        g = q.g.copy()
        g[:-nc] *= cfg["camera_gain"] if groups[key] in coupled else 0.0
        base[key] = H, g
        update[key] = np.zeros_like(g)
    log = []
    for _ in range(cfg["iterations"]):
        reduced = {}
        for key, q in blocks.items():
            H, g = base[key]
            if len(q.e):
                w = weighted_readings(q, update[key], cfg)
                H, g = df.add_rows(H, g, q.R, q.e, w)
                # Soft one-sided loss on absolute regressions at identical source locations.
                frame = q.frame[q.used]
                if "transverse" in cfg:
                    frame = frame * 3 + q.part[q.used]
                y = q.e + q.R @ update[key]
                limit = abs(q.e) + cfg["margin"]
                active = abs(y) > limit
                if active.any():
                    v = q.e - np.sign(y) * limit
                    weights = cfg["protect"] / np.maximum(8, np.bincount(frame)[frame])
                    H, g = df.add_rows(H, g, q.R[active], v[active], weights[active])
            reduced[key] = eliminate(H, g, int(q.nv))
        step = df.joint(
            blocks,
            reduced,
            groups,
            field=cfg["limits"],
            fieldridge=cfg["field"],
            lateral=cfg["cap"],
            other=cfg["cap"],
            ridge=cfg["mount"],
        )
        diff = max(float(abs(step[k] - d).max()) for k, d in update.items())
        update = {key: 0.35 * update[key] + 0.65 * d for key, d in step.items()}
        field = next(iter(update.values()))[-nc:]
        require(
            all(np.array_equal(v[-nc:], field) and np.isfinite(v).all() for v in update.values()),
            "multiple fields or invalid step",
        )
        log.append(dict(field_cm=field.tolist(), change=diff))
        if diff < 1.0e-5:
            break
    for key, d in update.items():
        if groups[key] not in coupled:
            # Dense bounded least squares can leave sub-ulp displacements.
            d[:-nc] = 0.0
    return update, log


def apply_step(ctx, key, q, d):
    pg, k = key
    parent, out = ctx[-2:]
    p, c, z, audit = restore(ctx, pg, k)
    nv = int(q.nv)
    require(np.array_equal(p.delta, q.delta) and np.array_equal(c.pts, q.clock), "stale linearization")
    step = np.zeros_like(p.delta)
    nc = int(q.nc)
    step[: pj.NC] = d[nv:-nc]
    step[-nc:] = d[-nc:]
    before = p.b.f
    active = bool(np.any(d[:-nc]) or np.any(q.H[-nc:].data))
    if active:
        trial = p.trial(step, d[:nv], 1.0)
    else:
        # No affected row or camera change. Preserve the previous closest points
        # exactly and check them in the independent nonlinear replay.
        trial = {h: z[h] for h in ("normal", "station", "err", "x", "data", "shape")}
        trial["delta"] = p.delta + step
        p.set_scene(trial["delta"])
    after = p.b.f
    if p.scene.circles:
        from .ptz_circle_fit import verify

        verify(before, after, p.scene.circles, d[-nc:], p.b.w["metres"])
    else:
        changed = [
            h
            for h in after.keys
            if not np.array_equal(before.paths[h]["parameters"], after.paths[h]["parameters"])
        ]
        key_id = next(h for h in after.keys if after.paths[h]["label"] == p.scene.faceoff)
        require(set(changed) <= {key_id}, "unexpected path movement")
        actual = (np.asarray(after.paths[key_id]["parameters"]) - before.paths[key_id]["parameters"])[[0, 1, 3]]
        require(np.allclose(actual * p.b.w["metres"] * 100, d[-3:], atol=1.0e-8), "wrong field units")
    cam = p.camera(trial["x"], trial["delta"])
    require(
        np.isfinite(trial["data"]) and np.isfinite(trial["err"]).all() and cam.rig[37] == c.rig[37],
        "invalid candidate",
    )
    list(supplemental(p, cam, audit, derivative=False))
    p.accept(trial, out / "fit", evidence=audit)
    return dict(
        programme=pg,
        shot=k,
        total=int(q.total),
        primary=int(q.primary),
        cost_before=float(q.cost if active else z["data"]),
        cost_after=float(trial["data"]),
        readings=len(q.index),
        confirmed=len(q.e),
        control_max=float(abs(d[:nv]).max()),
        head_max=float(abs(step[: pj.NC]).max()),
    )


def fit_options(ctx):
    if next(iter(ctx[0].values())).get("circle_labels"):
        from .ptz_circle_fit import options as circle_options

        return circle_options(next(iter(ctx[0].values())).get("circle_prior", "standard"))
    return options()


def fit(ctx, workers):
    tasks, groups, *_, out = ctx
    blocks = load_blocks(ctx)
    require(
        all(any(len(q.e) for (name, _), q in blocks.items() if name == pg) for pg in tasks),
        "no confirmed stripe in a programme",
    )
    cfg = fit_options(ctx)
    delta, log = joint(blocks, groups, cfg)
    print("joint faceoff", log[-1], flush=True)
    for pg in tasks:
        (out / "fit" / pg).mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(apply_step, ctx, k, blocks[k], d) for k, d in delta.items()]
        shots = [job.result() for job in jobs]
    save_json(
        out / "fit.json",
        dict(
            options=cfg,
            iterations=log,
            normal=shots,
            files=ps.files(groups, out / "fit"),
            response=digest(out / "normals.json"),
            inputs=digest(out / "inputs.json"),
        ),
    )


def solve(ctx, args):
    out = ctx[-1]
    if args.stage in ("all", "fit") and not (out / "fit.json").exists():
        fit(ctx, args.workers)
    info = read(out / "fit.json")
    require(
        info["files"] == ps.files(ctx[1], out / "fit")
        and info["options"] == fit_options(ctx)
        and info["inputs"] == digest(out / "inputs.json")
        and info["response"] == digest(out / "normals.json")
        and all(digest(out / p) == h for p, h in read(out / "normals.json").items()),
        "changed joint fit",
    )
    if args.stage in ("all", "replay"):
        df.replay(ctx, args.workers)
    if args.stage in ("all", "compare"):
        from ..review import ptz_faceoff

        ptz_faceoff.report(ctx, args)
    if args.stage == "circles":
        from ..review import ptz_circle_views

        checked_solution(out, ctx[1])
        ptz_circle_views.report(ctx, args)
    if args.stage == "scale":
        from ..review import ptz_circle_scale

        checked_solution(out, ctx[1])
        ptz_circle_scale.run(ctx, args)
    if args.stage == "metric":
        from ..review import ptz_circle_metric

        checked_solution(out, ctx[1])
        ptz_circle_metric.run(ctx, args)
    return 0
