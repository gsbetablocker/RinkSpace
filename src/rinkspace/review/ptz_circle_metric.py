"""Local ice-plane scale from straight paint, independent of the arcs being evaluated."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import ptz_circle_scale as cs, ptz_circle_views as cv
from .ptz_inputs import digest, read, require
from .ptz_audit import save_json
from .ptz_geometry import rows, residuals, on_ice
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session.ptz_experiment import save_arrays

REACH = 19.0


def archived(ctx, pg, k, primary, w, f, c):
    if primary:
        with np.load(ctx[5] / pg / (k + "_packet.npz")) as p, np.load(ctx[-1] / "fit" / pg / (k + ".npz")) as s:
            n = int(p["primary"])
            a = {h: p[h][:n] for h in ("frame", "path", "fixed", "uv", "keep", "radius")}
            a["station"] = s["station"][:n]
            a["row"] = np.arange(n)
        return a
    return rows(w["packet"], w, w["roles"], f, c.pts)


def wall_evidence(ctx, pg, k, primary, w, f, c, frames, path):
    """Keep archived fixed points separate from fresh line centres and sliding board contacts."""
    a = archived(ctx, pg, k, primary, w, f, c)
    labels = np.array([f.paths[h]["label"] for h in f.keys])
    kinds = np.array([f.paths[h]["kind"] for h in f.keys])
    pid = a["path"]
    used = a["keep"] & np.isin(a["frame"], frames) & (pid >= 0)
    bottom = (kinds[pid] == 7) & (labels[pid] == "board.bottom")
    ix = used & (bottom | (a["fixed"] & np.isin(kinds[pid], [0, 7, 8])))
    sub = {h: a[h][ix] for h in ("frame", "path", "fixed", "uv", "keep", "station", "row", "radius")}
    r = residuals(f, sub, c)
    u = sub["path"]
    foot = bottom[ix]
    normal = np.zeros_like(sub["uv"])
    cm = np.full(len(foot), np.nan)
    gain = np.zeros(len(foot))
    for j in np.unique(u[foot]):
        mask = (u == j) & np.isfinite(r["err"])
        if not mask.any():
            continue
        xyz, deriv = f.at(f.keys[j], r["s"][mask])
        require(np.max(abs(xyz[:, 2])) < 1e-7, "board foot above ice")
        n = deriv[:, :2][:, ::-1] * [1.0, -1.0]
        n /= np.linalg.norm(n, axis=1)[:, None]
        fr = sub["frame"][mask]
        world, _ = on_ice(f.core, c, fr, sub["uv"][mask])
        normal[mask] = n
        cm[mask] = np.sum(n * (world - xyz[:, :2]), axis=1) * w["metres"] * 100
        J = c.project(f.core, fr, xyz, jac=True)["jacobian_xyz"][:, :, :2]
        gain[mask] = abs(np.einsum("ij,ijk,ik->i", r["normal"][mask], J, n)) / (w["metres"] * 100)
    save_arrays(
        path,
        **sub,
        label=labels[u],
        kind=kinds[u],
        pts=c.pts[sub["frame"]],
        xyz=r["xyz"],
        duv=r["duv"],
        err=r["err"],
        foot=foot,
        normal=normal,
        gain=gain,
        cm=cm,
    )
    return digest(path)


def directories(parent, control):
    survey = parent / "circles"
    labels = read(survey / "inputs.json")["labels"]
    tag, other = next(iter(cv.control_labels(labels, [control]).items()))
    return survey, survey / "controls" / tag, parent / "metric" / tag, labels, other


def collect(ctx, job, control, workers, *, stride=cv.STRIDE):
    parent = ctx[-1]
    survey, neighbour, root, labels, other = directories(parent, control)
    require(stride > 0 and cv.STRIDE % stride == 0, "metric stride must divide the original stride")
    if stride != cv.STRIDE:
        base = parent / "metric" / f"step{stride}"
        require(base.resolve().is_relative_to(parent.resolve()), "invalid sampling output")
        survey = base / "circles"
        neighbour = survey / "controls" / root.name
        root = base / "metric" / root.name
        for folder, names in [(survey, labels), (neighbour, other)]:
            require(folder.resolve().is_relative_to(base.resolve()), "invalid dense survey path")
            cv.collect(ctx, job, names, folder, workers, stride=stride)
            done = folder / "result.json"
            if not done.exists():
                cv.read_all(folder)
                cv.verify(ctx, job, folder, workers)
                save_json(
                    done,
                    dict(
                        hashes={
                            name: digest(folder / name)
                            for name in ("inputs.json", "sources.json", "readings.json", "verified.json")
                        }
                    ),
                )
    require(root.resolve().is_relative_to(parent.resolve()), "metric output path")
    manifest = {}
    sources = []
    for folder, names in [(survey, labels), (neighbour, other)]:
        info = read(folder / "inputs.json")
        require(
            info["job"] == digest(job)
            and info["fit"] == digest(parent / "fit.json")
            and info["labels"] == names
            and info["angles"] == cv.ANGLES
            and info["stride"] == stride,
            "stale source registration",
        )
        require(
            all(digest(folder / p) == sha for p, sha in read(folder / "result.json")["hashes"].items()),
            "survey index changed",
        )
        manifest[folder.name] = digest(folder / "result.json")
        sources.append(read(folder / "sources.json"))
    require(sources[0].keys() == sources[1].keys(), "different shot inventory")
    root.mkdir(parents=True, exist_ok=True)
    key = dict(
        schema="rinkspace.ptz-circle-metric/1",
        parents=manifest,
        fit=digest(parent / "fit.json"),
        sources=[digest(folder / "sources.json") for folder in (survey, neighbour)],
        labels=labels,
        control=other,
        reach=REACH,
    )
    if (root / "inputs.json").exists():
        require(read(root / "inputs.json") == key, "different metric inputs")
    else:
        save_json(root / "inputs.json", key)
    index = root / "scans.json"
    saved = read(index) if index.exists() else {}

    def take(pg, k, m, primary, w, f, c, source):
        name = pg + "/" + k + ".npz"
        target = root / name
        require(target.resolve().parent.parent == root.resolve(), "invalid metric path")
        masks = []
        for src, folder in zip(sources, (survey, neighbour)):
            item = src[name]
            require(
                item["camera"] == source
                and item["mask"] == digest(w["mask"])
                and item["source"] == w["source_sha256"]
                and item["mount"] == m
                and digest(folder / name) == item["sha256"],
                "changed source, camera or mask",
            )
            with np.load(folder / name) as z:
                require(np.array_equal(z["clock"], c.pts), "different exposure timestamps")
                # Only predicted visibility and original occlusion masks determine which frames to scan.
                masks.append(np.unique(z["frame"][z["flags"] == 3]))
        frames = np.union1d(*masks)
        if name in saved:
            item = saved[name]
            require(
                item["frames"] == len(frames) and all(digest(root / p) == h for p, h in item["files"].items()),
                "changed metric scan",
            )
            return item
        result = dict(frames=len(frames), files={})
        if not len(frames):
            return result
        paths = result["files"]
        target.parent.mkdir(exist_ok=True)
        origin = (cv.layout(f, labels)[1, :2] + cv.layout(f, other)[1, :2]) / 2
        lines, ab, grid = cs.line_grid(f, c, w["metres"], origin, frames, reach=REACH)
        grid.update(
            pivot=c.rig[15:18],
            metres=w["metres"],
            anchors=cv.layout(f, labels + other),
            scan_frames=frames,
            focal=c.pose(f.core, c.time)["fx"],
        )
        paths[name] = cv.capture_grid(w, c, grid, lines, ab, target, source)
        path = target.with_name(k + "_read.npz")
        paths[path.relative_to(root).as_posix()] = cs.line_readings(w, f, c, target, path)
        path = target.with_name(k + "_wall.npz")
        paths[path.relative_to(root).as_posix()] = wall_evidence(ctx, pg, k, primary, w, f, c, frames, path)
        return result

    jobs = {}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx, job):
            name = item[0] + "/" + item[1] + ".npz"
            jobs[name] = pool.submit(take, *item)
        for name, job_result in jobs.items():
            record = job_result.result()
            if name not in saved:
                saved[name] = record
                save_json(index, saved)
                if record["frames"]:
                    print("independent lines", len(saved), name, record["frames"], flush=True)
    require(saved.keys() == sources[0].keys(), "incomplete metric inventory")
    return root


def stacked(parts):
    data = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    result = np.recarray(len(data["pts"]), dtype=[(k, v.dtype, v.shape[1:]) for k, v in data.items()])
    for k, v in data.items():
        result[k] = v
    return result


def line_data(root):
    survey = root.parents[1] / "circles"
    src = read(survey / "sources.json")
    index = read(root / "scans.json")
    require(index.keys() == src.keys(), "incomplete metric profile set")
    parts = []
    frames = {}
    levels = {}
    centres = None
    for name, r in index.items():
        if not r["frames"]:
            continue
        require(all(digest(root / p) == h for p, h in r["files"].items()), "changed metric evidence")
        h = src[name]
        w = arrays(root / name.replace(".npz", "_wall.npz"))
        q = arrays(root / name.replace(".npz", "_read.npz"))
        pg, k, m = h["programme"], h["shot"], h["mount"]
        with np.load(root / name) as z:
            metres = float(z["metres"])
            if centres is None:
                centres = z["anchors"] * metres
            require(np.allclose(centres, z["anchors"] * metres, rtol=0, atol=1e-7), "inconsistent target layout")
            pivot = z["pivot"][:2] * metres
            for i in z["scan_frames"]:
                frames[pg, k, int(z["clock"][i])] = (m, pivot, float(z["focal"][i]))

            def append(pts, label, xy, n, cm, uv, gain, wall, idx):
                count = len(pts)
                if not count:
                    return
                parts.append(
                    dict(
                        pts=pts,
                        pg=np.full(count, pg),
                        shot=np.full(count, k),
                        mount=np.full(count, m),
                        label=label,
                        xy=xy,
                        n=n,
                        cm=cm,
                        uv=uv,
                        gain=gain,
                        wall=np.full(count, wall),
                        idx=idx,
                    )
                )

            if "clean" in q:
                keep = q["clean"]
                ix = q["index"][q["used"]][keep]
                n = z["normal"][ix]
                labels = z["labels"][z["label"][ix]]
                levels[pg, k] = (z["params"][:, :, :2] * metres, z["labels"])
                append(
                    z["pts"][ix],
                    labels,
                    q["ice"][keep] * metres,
                    n,
                    q["cm"][keep],
                    q["xy"][keep],
                    z["gain"][ix],
                    False,
                    ix,
                )
            use = w["foot"] & (w["gain"] >= 0.16) & np.isfinite(w["cm"])
            n = w["normal"][use]
            xy = w["xyz"][use, :2] * metres + n * w["cm"][use, None] / 100
            append(
                w["pts"][use],
                w["label"][use],
                xy,
                n,
                w["cm"][use],
                w["uv"][use],
                w["gain"][use],
                True,
                np.flatnonzero(use),
            )
    return stacked(parts), centres, frames, levels


def clear_lines(data, centres):
    # Avoid depending on the location of a house via its centre-to-centre line.
    masks = [abs(np.sum(data.n * (data.xy - c[:2]), axis=1) - data.cm / 100) > 0.20 for c in centres]
    return (~data.wall) & (np.min(abs(data.n), axis=1) < 0.035) & np.all(masks, axis=0)


def filter_lines(a):
    # Each contributing stripe needs multiple distinct centres; a single point gives no line direction.
    keep = np.zeros(len(a), bool)
    key = np.rec.fromarrays([a.pg, a.shot, a.pts, a.label, np.arange(len(a))], names="pg,shot,pts,label,idx")
    for _, v in cv.grouped(key, "pg", "shot", "pts", "label"):
        if len(v) >= 3 and np.max(np.ptp(a.xy[v.idx], axis=0)) >= 0.35:
            keep[v.idx] = True
    return a[keep]


def sight_axes(ray):
    u = ray / np.linalg.norm(ray)
    return np.stack((u, u[::-1] * [-1, 1]))


def ratio(D, axes):
    # D predicts observed minus nominal in cm at observed metre coordinates.
    F = np.linalg.inv(np.eye(2) - D / 100)
    return (np.linalg.norm(axes @ F.T, axis=1) - 1) * 100


def fit_lines(v, origin, axes, mode):
    """Robust normal distances; eliminate one unconstrained 2D translation per supported exposure."""
    keys = np.rec.fromarrays([v.shot, v.pts], names="k,t")
    _, g = np.unique(keys, return_inverse=True)
    order = g.argsort(kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(g[order])) + 1]

    def total(x):
        return np.add.reduceat(x[order], cuts, axis=0)

    _, key, count = np.unique(
        np.rec.fromarrays([g, v.label], names="g,l"), return_inverse=True, return_counts=True
    )
    # Cap each stripe independently, accounting for weak normal magnification.
    noise = np.hypot(1.5, 0.85 / v.gain)
    precision = 1 / (np.maximum(6, count[key]) * noise**2)
    xx = v.xy - origin
    A = v.n
    basis = {
        "shift": np.zeros((0, 2, 2)),
        "uniform": np.eye(2)[None],
        "axes": np.array([np.outer(u, u) for u in axes]),
        "affine": np.eye(4).reshape(4, 2, 2),
    }[mode]
    B = np.einsum("ni,kij,nj->nk", A, basis, xx)
    error = np.zeros(len(A))
    for it in range(10):
        w = precision / np.hypot(1.0, error / noise)
        N = A * w[:, None]
        H = total(N[:, :, None] * A[:, None, :])
        alpha = np.linalg.solve(H, total(N[:, :, None] * np.c_[v.cm, B][:, None, :]))
        sub = np.c_[v.cm, B] - np.einsum("ni,nij->nj", A, alpha[g])
        beta, _, rank, s = np.linalg.lstsq(sub[:, 1:] * np.sqrt(w[:, None]), sub[:, 0] * np.sqrt(w), rcond=1.0e-8)
        if rank != len(basis):
            support = np.zeros(len(basis))
        error = sub[:, 0] - sub[:, 1:] @ beta
        if it == 0 and rank == len(basis):
            support = s / np.sqrt(w.sum())
    translation = alpha[:, :, 0] - alpha[:, :, 1:] @ beta
    D = np.einsum("i,ijk->jk", beta, basis)
    return D, translation[g], error, support


def supported(v):
    return np.all(np.sum(np.abs(v.n) > 0.95, axis=0) >= 3)


def complete(v):
    # Require separated parallel controls along both axes even if a slanted line gives algebraic rank.
    for j in (0, 1):
        use = abs(v.n[:, j]) > 0.95
        if not use.any() or np.ptp(v.xy[use, j]) < 3.0 or len(np.unique(v.label[use])) < 2:
            return False
    return True


def basis_of(v, origin, frames):
    pivots = np.array([frames[p, k, t][1] for p, k, t in sorted(set(zip(v.pg, v.shot, v.pts)))])
    return sight_axes(origin - pivots.mean(0))


def keysof(v):
    return list(zip(v.pg, v.shot, v.pts))


MODES = ("shift", "uniform", "axes", "affine", "direct")
MIN_SPAN = 0.45


def record_fit(v, origin, frames, mode, *, axes=None):
    if axes is None:
        axes = basis_of(v, origin, frames)
    D, t, e, s = fit_lines(v, origin, axes, "axes" if mode == "direct" else mode)
    span = s[-1] if len(s) else None
    keep = span is None or span >= MIN_SPAN
    first = {}
    for j, key in enumerate(keysof(v)):
        first.setdefault(key, j)
    info = dict(
        programme=v.pg[0],
        mount=v.mount[0],
        mode=mode,
        rows=len(v),
        frames=len(first),
        span_m=span,
        valid=int(keep),
        p50_cm=np.median(abs(e)),
        p95_cm=np.percentile(abs(e), 95),
    )
    if mode == "direct":
        info.update(shot=v.shot[0], pts=int(v.pts[0]))
    if not keep:
        return info, {}
    u, w = ratio(D, axes)
    x, y = ratio(D, np.eye(2))
    info.update(
        sight_pct=u,
        across_pct=w,
        ratio_pct=(u - w) / (1 + w / 100),
        x_pct=x,
        y_pct=y,
        xx=D[0, 0],
        xy=D[0, 1],
        yx=D[1, 0],
        yy=D[1, 1],
    )
    return info, {key: (D, t[j]) for key, j in first.items()}


def models(clean, origin, frames):
    aggregate = []
    inventory = {
        key: dict(
            programme=key[0],
            shot=key[1],
            mount=x[0],
            pts=int(key[2]),
            focal=x[2],
            points=0,
            both_normals=0,
            direct=0,
        )
        for key, x in frames.items()
    }
    out = {m: {} for m in MODES}
    summaries = []
    for key, v in cv.grouped(clean, "pg", "shot", "pts"):
        item = inventory[key]
        item.update(points=len(v), lines=len(np.unique(v.label)))
        if not supported(v):
            continue
        item["both_normals"] = 1
        aggregate.append(v)
        if not complete(v):
            continue
        # Use the unrestricted design to reject degeneracy before fitting the two direct scales.
        joint = fit_lines(v, origin, basis_of(v, origin, frames), "affine")
        if joint[-1][-1] < MIN_SPAN:
            continue
        info, values = record_fit(v, origin, frames, "direct")
        if values:
            item["direct"] = 1
            item.update(sight_pct=info["sight_pct"], across_pct=info["across_pct"], ratio_pct=info["ratio_pct"])
            out["direct"].update(values)
    require(aggregate, "no exposures with two line normals")
    pool = np.concatenate(aggregate).view(np.recarray)
    for _, v in cv.grouped(pool, "pg", "mount"):
        for mode in MODES[:-1]:
            info, values = record_fit(v, origin, frames, mode)
            summaries.append(info)
            out[mode].update(values)
    return out, summaries, list(inventory.values())


def transforms(root):
    a, centres, frames, levels = line_data(root)
    origin = centres[[1, len(centres) // 2 + 1], :2].mean(0)
    clean = filter_lines(a[clear_lines(a, centres)])
    out, table, coverage = models(clean, origin, frames)
    csv_file(root / "scales.csv", table)
    csv_file(root / "coverage.csv", coverage)
    csv_file(
        root / "transforms.csv",
        [
            dict(
                programme=pg,
                shot=k,
                pts=int(t),
                mode=mode,
                origin_x=origin[0],
                origin_y=origin[1],
                tx_cm=b[0],
                ty_cm=b[1],
                xx=D[0, 0],
                xy=D[0, 1],
                yx=D[1, 0],
                yy=D[1, 1],
            )
            for mode, items in out.items()
            for (pg, k, t), (D, b) in sorted(items.items())
        ],
    )
    save_json(
        root / "measured.json",
        dict(
            inputs=digest(root / "inputs.json"),
            scans=digest(root / "scans.json"),
            counts=dict(
                profiles=int((~a.wall).sum()),
                floor=int(a.wall.sum()),
                lines=len(clean),
                frames=len(frames),
                supported=len(out["axes"]),
                direct=len(out["direct"]),
            ),
            hashes={p: digest(root / p) for p in ("coverage.csv", "scales.csv", "transforms.csv")},
        ),
    )
    return a, centres, frames, levels, origin, clean, out, table, coverage


def target_data(root):
    survey = root.parents[1] / "circles"
    fields = read(root / "inputs.json")
    parts = []
    for h, folder in enumerate((survey, survey / "controls" / root.name)):
        for path, sha in read(folder / "readings.json").items():
            require(digest(folder / path) == sha, "changed validation scan")
        names = np.asarray(read(folder / "inputs.json")["labels"])
        require(names.tolist() == fields["control" if h else "labels"], "different validation labels")
        a = cv.observations(folder)
        a = a[a.clean & a.stable & (a.label >= h)]
        turn = 2 * np.pi * a.sector / cv.ANGLES
        theta = turn + np.deg2rad(a.turn)
        parts.append(
            dict(
                pg=a.pg,
                shot=a.shot,
                mount=a.mount,
                pts=a.pts,
                label=names[a.label],
                number=h * len(names) + a.label,
                sector=a.sector,
                ring=a.label,
                cm=a.cm,
                px=a.px,
                nxy=np.c_[np.cos(turn), np.sin(turn)],
                unit=np.c_[np.cos(theta), np.sin(theta)],
            )
        )
    return stacked(parts)


def radial(a, centres, models, origin):
    params = centres[a.number]
    world = params[:, :2] + (params[:, 3] + a.cm / 100)[:, None] * a.unit
    err = np.full((len(a), 1 + len(MODES)), np.nan)
    err[:, 0] = a.cm
    keys = keysof(a)
    for j, mode in enumerate(MODES, 1):
        steps = models[mode]
        ix = np.array([i for i, key in enumerate(keys) if key in steps], int)
        if not len(ix):
            continue
        D, t = map(np.asarray, zip(*(steps[keys[i]] for i in ix)))
        move = t + np.einsum("nij,nj->ni", D, world[ix] - origin)
        corrected = world[ix] - move / 100
        err[ix, j] = (np.linalg.norm(corrected - params[ix, :2], axis=1) - params[ix, 3]) * 100
    return err


def packets(a, diameter):
    # Use a single radial coordinate for the stripe; both points of a diameter must be from one exposure.
    index = defaultdict(dict)
    for j in range(len(a)):
        index[a.pg[j], a.shot[j], a.mount[j], a.pts[j], a.label[j]][a.sector[j]] = j
    groups = defaultdict(lambda: defaultdict(list))
    for (pg, k, m, t, label), samples in index.items():
        for s, j in samples.items():
            ids = [j]
            if diameter and a.ring[j]:
                opposite = s + cv.ANGLES // 2
                if opposite not in samples:
                    continue
                ids.append(samples[opposite])
            groups[pg, label, s][m].append(ids)
    return groups


def contrasts(a, errors, diameter=True, *, scopes=None, reference="main", other="end"):
    matched = []
    modes = ("base",) + MODES
    for (pg, label, s), views in sorted(packets(a, diameter).items()):
        if min(len(views[other]), len(views[reference])) < 2:
            continue
        main, end = (errors[views[m]].sum(axis=1) for m in (reference, other))
        for scope, cols in scopes or (
            ("all", [0]),
            ("pool", [0, 1, 2, 3]),
            ("affine", [0, 1, 2, 3, 4]),
            ("direct", [0, 1, 2, 3, 5]),
        ):
            x, y = (v[np.isfinite(v[:, cols]).all(axis=1)][:, cols] for v in (main, end))
            if min(len(x), len(y)) < 2:
                continue
            d = np.median(y, axis=0) - np.median(x, axis=0)
            matched.append(
                dict(
                    programme=pg,
                    label=label,
                    degrees=s * 360.0 / cv.ANGLES,
                    scope=scope,
                    **{reference: len(x), other: len(y)},
                    **{modes[j]: v for j, v in zip(cols, d)},
                )
            )
    return matched


def summary(records):
    result = []
    groups = defaultdict(list)
    for row in records:
        for pg in (row["programme"], "all"):
            groups[pg, row["scope"], row["label"]].append(row)
    for (pg, scope, label), part in sorted(groups.items()):
        v = dict(
            programme=pg,
            scope=scope,
            label=label,
            programmes=len({r["programme"] for r in part}),
            groups=len(part),
        )
        baseline = np.array([r["base"] for r in part])
        for k in ("base",) + MODES:
            if k not in part[0]:
                continue
            y = np.array([r[k] for r in part])
            v[k] = np.median(abs(y))
            v[k + "_signed"] = np.median(y)
            if k != "base":
                v[k + "_better"] = int((abs(y) < abs(baseline)).sum())
                if k != "shift":
                    v[k + "_vs_shift"] = int((abs(y) < abs(np.array([r["shift"] for r in part]))).sum())
        result.append(v)
    return result


def correction(x, model, origin):
    D, t = model
    return x - ((x - origin) @ D.T + t) / 100


def intersection(arms, lines):
    # Infer the junction from the two measured line pieces. Do not use the inferred point as another fit row.
    tangent = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(tangent, axis=1)
    tangent /= lengths[:, None]
    normals = tangent[:, ::-1] * [-1, 1]
    if abs(np.linalg.det(normals)) < 0.95:
        return
    p = np.linalg.solve(normals, np.sum(normals * lines[:, 0], axis=1))
    along = np.sum(tangent * (p - lines[:, 0]), axis=1)
    if np.any((along < -0.05) | (along > lengths + 0.05)):
        return
    system = []
    for a, n, t in zip(arms, normals, tangent):
        u = (a.xy - p) @ t
        v = (a.xy - p) @ n
        mask = abs(u) <= 3.0
        u, v = u[mask], v[mask]
        if len(u) < 3 or np.ptp(u) < 0.55 or u.min() > 1.5 or u.max() < -1.5:
            return
        design = np.c_[np.ones(len(u)), u]
        b, e = cv.robust_fit(design, v * 100)
        if abs(b[1]) > 10 or np.median(abs(e)) > 4:
            return
        system.append((n - b[1] * t / 100, b[0] / 100))
    A, y = map(np.asarray, zip(*system))
    return p, p + np.linalg.solve(A, y)


def crossings(clean, levels, origin, out):
    from itertools import combinations

    corners = []
    lengths = []
    for (pg, k, t), v in cv.grouped(clean, "pg", "shot", "pts"):
        if (pg, k, t) not in out["axes"]:
            continue
        ab, names = levels[pg, k]
        paths = dict(zip(names, ab))
        by_line = {h: v[v.label == h] for h in np.unique(v.label)}
        loc = {}
        base = dict(programme=pg, shot=k, mount=v.mount[0], pts=int(t))
        for labels in combinations(by_line, 2):
            pair = np.stack([paths[h] for h in labels])
            result = intersection([by_line[h] for h in labels], pair)
            if result is None:
                continue
            p, x = result
            loc[labels] = (p, x)
            values = {
                mode: correction(x, items[pg, k, t], origin) for mode, items in out.items() if (pg, k, t) in items
            }
            corners.append(
                dict(
                    **base,
                    first=labels[0],
                    second=labels[1],
                    x=p[0],
                    y=p[1],
                    read_x=x[0],
                    read_y=x[1],
                    raw_cm=np.linalg.norm(x - p) * 100,
                    **{m + "_cm": np.linalg.norm(y - p) * 100 for m, y in values.items()},
                )
            )
        for l, r in combinations(loc, 2):
            if not set(l).intersection(r):
                continue
            delta = loc[r][0] - loc[l][0]
            distance = np.linalg.norm(delta)
            if distance < 3:
                continue
            d = loc[r][1] - loc[l][1]
            direction = "X" if abs(delta[0]) > abs(delta[1]) else "Y"
            values = {
                mode: np.linalg.norm(d - D @ d / 100)
                for mode, items in out.items()
                if (pg, k, t) in items
                for D, _ in [items[pg, k, t]]
            }
            lengths.append(
                dict(
                    **base,
                    axis=direction,
                    from_lines="|".join(l),
                    to_lines="|".join(r),
                    nominal_m=distance,
                    raw_pct=(np.linalg.norm(d) / distance - 1) * 100,
                    **{k + "_pct": (z / distance - 1) * 100 for k, z in values.items()},
                )
            )
    return corners, lengths


def corner_grid(f, c, frames):
    """Search independently along both arms of physical panel corners at their actual heights."""
    endpoints = defaultdict(list)
    for key in f.keys:
        path = f.paths[key]
        if path["kind"] != 8 or not any(h in key for h in ("_vertical", "top_edge", "bottom_edge")):
            continue
        for s, d in ((0.0, 1.0), (1.0, -1.0)):
            xyz = f.exact(key, np.array([s, s + d * 0.01, s + d]))
            corner = tuple(np.rint(xyz[0] * 1e6).astype(int))
            endpoints[path["label"], corner].append(xyz)
    selected = [
        (key[0], np.vstack([values[0][0], values[0][1:], values[1][1:]]))
        for key, values in sorted(endpoints.items())
        if len(values) == 2
    ]
    if not selected:
        return
    labels, params = map(np.asarray, zip(*selected))
    fr = np.repeat(frames, len(params))
    corner = np.tile(np.arange(len(params)), len(frames))
    proj = c.project(f.core, np.repeat(fr, 5), params[corner].reshape(-1, 3))
    uv = proj["uv"].reshape(-1, 5, 2)
    start = uv[:, 0]
    step = uv[:, [1, 3]] - start[:, None]
    step /= np.maximum(1.0e-9, np.linalg.norm(step, axis=2)[:, :, None])
    length = np.linalg.norm(uv[:, [2, 4]] - start[:, None], axis=2)
    good = (proj["status"].reshape(-1, 5) == 0).all(1) & ((start > 4) & (start < [1915, 1075])).all(1)
    with np.errstate(invalid="ignore"):
        good &= (length.min(1) >= 44) & (abs(np.linalg.det(step)) > 0.55)
    distance = np.arange(14.0, 55.0, 8.0)
    ix, arm, pos = np.nonzero(good[:, None, None] & (distance[None, None, :] < 0.7 * length[:, :, None]))
    normal = step[ix, arm, ::-1] * [1.0, -1.0]
    normal *= np.sign(np.sum(normal * step[ix, 1 - arm], axis=1))[:, None]
    return (
        labels,
        params,
        dict(
            uv=start[ix] + step[ix, arm] * distance[pos, None],
            frame=fr[ix],
            pts=c.pts[fr[ix]],
            label=corner[ix],
            arm=arm,
            corner=start[ix],
            norm=normal,
            distance=distance[pos],
        ),
    )


def panel_readings(z):
    """Require a white-to-darker transition on each parallel strip and both search windows."""
    from scipy.ndimage import gaussian_filter1d

    locs = []
    use = z["flags"] == 3
    t = np.arange(len(use))
    for j, (offset, step) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        axis = cv.pq.GRID * step + offset
        y = gaussian_filter1d(z["raw"][:, j, :3].astype(float), 1.0, axis=2)
        take = abs(axis) <= 10
        y = y[:, :, take]
        d = axis[take]
        l = np.median(y[:, :, :3], 2)
        r = np.median(y[:, :, -3:], 2)
        p = (l + r)[:, :, None] * 0.5 - y
        edge = (p[:, :, :-1] < 0) & (p[:, :, 1:] >= 0)
        idx = edge.argmax(2)
        x = t[:, None]
        h = np.arange(3)
        u = p[x, h, idx]
        v = p[x, h, idx + 1]
        shift = d[idx] - step * u / np.maximum(0.01, v - u)
        use &= ((l - r >= 24) & (edge.sum(2) == 1)).all(1) & (np.ptp(shift, 1) <= 2.5)
        locs.append(np.median(shift, 1))
    use &= abs(locs[1] - locs[0]) <= 1.0
    return use, np.mean(locs, axis=0)


def panel_corners(z):
    use, shift = panel_readings(z)
    items = []
    for fr, corner in np.unique(np.c_[z["frame"], z["label"]], axis=0):
        masks = (z["frame"] == fr) & (z["label"] == corner)
        row = np.flatnonzero(masks)[0]
        arms = []
        for side in (0, 1):
            ii = np.flatnonzero(masks & use & (z["arm"] == side))
            if len(ii) < 3:
                break
            d = z["distance"][ii]
            b, e = cv.robust_fit(np.c_[np.ones(len(d)), d], shift[ii])
            if abs(b[1]) > 0.15 or np.max(abs(e)) > 1.2:
                break
            n = z["norm"][ii[0]]
            tangent = (z["uv"][ii[0]] - z["corner"][ii[0]]) / d[0]
            arms.append((n - b[1] * tangent, b[0]))
        if len(arms) == 2:
            A, y = map(np.asarray, zip(*arms))
            if abs(np.linalg.det(A)) > 0.45:
                items.append((row, np.linalg.solve(A, y)))
    return items


def panels(ctx, job, root, workers):
    info = read(root.parents[1] / "circles" / "sources.json")
    save = root / "panels"
    save.mkdir(exist_ok=True)
    index = save / "scans.json"
    saved = read(index) if index.exists() else {}

    def one(name, w, f, c, sha):
        require(sha == info[name]["camera"] and digest(w["mask"]) == info[name]["mask"], "different panel source")
        dest = save / name
        if name in saved:
            require(digest(dest) == saved[name], "changed panel profiles")
            return saved[name]
        with np.load(root / name) as z:
            require(np.array_equal(z["clock"], c.pts), "panel clock")
            result = corner_grid(f, c, z["scan_frames"])
        dest.parent.mkdir(exist_ok=True)
        if result is None:
            save_arrays(dest, pts=np.array([], dtype=np.int64))
            return digest(dest)
        labels, params, grid = result
        return cv.capture_grid(w, c, grid, labels, params, dest, sha)

    jobs = {}
    scans = read(root / "scans.json")
    with ThreadPoolExecutor(workers) as pool:
        for pg, k, m, primary, w, f, c, sha in cv.items(ctx, job):
            name = pg + "/" + k + ".npz"
            if scans[name]["frames"]:
                jobs[name] = pool.submit(one, name, w, f, c, sha)
        for name, t in jobs.items():
            saved[name] = t.result()
            save_json(index, saved)
    require(set(jobs) == set(saved), "wrong panel shot set")


def orientation(a, errors, centres, frames):
    rows = []
    size = len(centres) // 2
    for p in (0, size):
        mask = (a.number > p) & (a.number < p + size)
        v = a[mask]
        if not len(v):
            continue
        sight = centres[p + 1, :2] - np.array([frames[key][1] for key in keysof(v)])
        sight /= np.linalg.norm(sight, axis=1)[:, None]
        parts = cs.rotational_response(v, errors[mask, :4], centres[p : p + size, 3], sight)
        for d in parts:
            rows.append(
                dict(
                    **{h: x for h, x in d.items() if isinstance(h, str)},
                    **{h: d[j]["sight_pct"] for j, h in enumerate(("base", *MODES[:3]))},
                )
            )
    return rows


def same_angles(records, labels, control):
    # One row per programme, pair of homologous boundaries, and world direction, not per pixel.
    result = []
    for a, b in zip(labels[1:], control[1:]):
        selected = {(x["programme"], x["degrees"], x["label"]): x for x in records if x["scope"] == "pool"}
        for (pg, ang, h), r in sorted(selected.items()):
            if h != a or (pg, ang, b) not in selected:
                continue
            t = selected[pg, ang, b]
            result.append(
                dict(
                    programme=pg,
                    degrees=ang,
                    target=a,
                    control=b,
                    **{
                        f"{name}_{model}": row[model]
                        for name, row in (("target", r), ("control", t))
                        for model in ("base", "shift", "uniform", "axes")
                    },
                )
            )
    return result


def validate(root, centres, frames, origin, out):
    # No arc observations are passed to the line estimator. Freeze its manifest before opening them.
    report = read(root / "measured.json")
    require(
        report["inputs"] == digest(root / "inputs.json")
        and report["scans"] == digest(root / "scans.json")
        and all(digest(root / k) == v for k, v in report["hashes"].items()),
        "different independent line solve",
    )
    a = target_data(root)
    err = radial(a, centres, out, origin)
    labels = read(root / "inputs.json")
    secondary = []
    for diameter, h in ((True, "pairs"), (False, "single")):
        records = contrasts(a, err, diameter)
        csv_file(root / (h + ".csv"), records)
        csv_file(root / (h + "_summary.csv"), summary(records))
        if diameter:
            csv_file(root / "same_angles.csv", same_angles(records, labels["labels"], labels["control"]))
        for reference in ("main", "end"):
            comparisons = contrasts(a, err, diameter, reference=reference, other="secondary")
            for row in summary(comparisons):
                secondary.append(dict(reference=reference, measure=h, **row))
    csv_file(root / "secondary.csv", secondary)
    csv_file(root / "orientation.csv", orientation(a, err, centres, frames))
    return a, err


def forward(x, origin, D, t):
    """Invert the planar correction without assuming that an elevated corner was measured on the ice."""
    inverse = np.eye(2) - D / 100
    return origin + np.linalg.solve(inverse, (x - origin + t / 100)[..., None])[..., 0]


def reprojection(f, c, metres, frames, xyz, key, model, origin):
    D, t = map(np.asarray, zip(*(model[k] for k in key)))
    world = xyz.copy()
    world[:, :2] = forward(world[:, :2] * metres, origin, D, t) / metres
    q = c.project(f.core, frames, world)
    require((q["status"] == 0).all() and np.isfinite(q["uv"]).all(), "invalid counterfactual ray")
    return q["uv"]


def check_panels(root, name, pg, k, m, f, c, metres, origin, out):
    sha = read(root / "panels" / "scans.json")[name]
    src = root / "panels" / name
    require(digest(src) == sha, "changed corner measurements")
    z = arrays(src)
    if not len(z["pts"]):
        return []
    pairs = panel_corners(z)
    if not pairs:
        return []
    ix, y = map(np.asarray, zip(*pairs))
    fr = z["frame"][ix]
    pts = z["pts"][ix]
    require(np.array_equal(c.pts[fr], pts), "different corner clock")
    keys = [(pg, k, t) for t in pts]
    uv = z["corner"][ix]
    xyz = z["params"][z["label"][ix], 0, :]
    require(np.allclose(c.project(f.core, fr, xyz)["uv"], uv, atol=1.0e-4, rtol=0), "different board layout")
    rows = [
        dict(
            programme=pg,
            shot=k,
            mount=m,
            pts=int(t),
            label=z["labels"][z["label"][ix[i]]],
            corner=int(z["label"][ix[i]]),
            u=uv[i, 0],
            v=uv[i, 1],
            dx=y[i, 0],
            dy=y[i, 1],
            height_m=xyz[i, 2] * metres,
            distance_m=np.linalg.norm(xyz[i, :2] * metres - origin),
            base=np.linalg.norm(y[i]),
        )
        for i, t in enumerate(pts)
    ]
    for mode in MODES[:3]:
        ids = np.array([j for j, key in enumerate(keys) if key in out[mode]], int)
        if not len(ids):
            continue
        move = reprojection(f, c, metres, fr[ids], xyz[ids], [keys[j] for j in ids], out[mode], origin)
        e = np.linalg.norm(uv[ids] + y[ids] - move, axis=1)
        for j, val in zip(ids, e):
            rows[j][mode] = val
    return rows


def project_arcs(v, centres, f, c, metres, origin, out):
    params = centres[v.number] / metres
    xyz = params[:, :3].copy()
    xyz[:, :2] += params[:, 3, None] * v.nxy
    fr = np.searchsorted(c.pts, v.pts)
    require(np.array_equal(c.pts[fr], v.pts), "different validation exposure")
    p = c.project(f.core, fr, xyz, jac=True)
    J = p["jacobian_xyz"][:, :, :2]
    tangent = np.einsum("nij,nj->ni", J, v.nxy[:, ::-1] * [-1.0, 1.0])
    n = tangent[:, ::-1] * [1.0, -1.0]
    n /= np.linalg.norm(n, axis=1)[:, None]
    n *= np.sign(np.einsum("ni,nij,nj->n", n, J, v.nxy))[:, None]
    uv = p["uv"] + n * v.px[:, None]
    xy, _ = on_ice(f.core, c, fr, uv)
    expected = centres[v.number, :2] + v.unit * (centres[v.number, 3] + v.cm / 100)[:, None]
    require(np.allclose(xy * metres, expected, atol=1.0e-5, rtol=0), "different validation pixel")
    keys = keysof(v)
    errors = np.full((len(v), 1 + len(MODES)), np.nan)
    errors[:, 0] = v.px
    for i, mode in enumerate(MODES, 1):
        ii = np.array([j for j, key in enumerate(keys) if key in out[mode]], int)
        if len(ii):
            q = reprojection(f, c, metres, fr[ii], xyz[ii], [keys[j] for j in ii], out[mode], origin)
            errors[ii, i] = np.sum((uv[ii] - q) * n[ii], axis=1)
    return uv, n, errors


def image_scores(ctx, job, root, test, cm, centres, origin, out):
    px = np.full_like(cm, np.nan)
    uv = np.empty((len(test), 2))
    normal = np.empty_like(uv)
    panels = []
    originals = []
    fields = read(root / "inputs.json")
    checked = fields["labels"] + fields["control"][1:]
    scanned = read(root / "scans.json")
    sources = read(root.parents[1] / "circles" / "sources.json")
    for pg, k, m, primary, w, f, c, sha in cv.items(ctx, job):
        name = f"{pg}/{k}.npz"
        if not scanned[name]["frames"]:
            continue
        require(
            sha == sources[name]["camera"] and w["source_sha256"] == sources[name]["source"], "wrong image source"
        )
        panels.extend(check_panels(root, name, pg, k, m, f, c, w["metres"], origin, out))
        original = archive_scores(ctx, pg, k, m, primary, w, f, c, checked, origin, out)
        if original is not None:
            originals.append(original)
        ids = np.flatnonzero((test.pg == pg) & (test.shot == k))
        if len(ids):
            uv[ids], normal[ids], px[ids] = project_arcs(test[ids], centres, f, c, w["metres"], origin, out)
    require(np.array_equal(np.isfinite(px), np.isfinite(cm)), "projection coverage changed")
    save_arrays(
        root / "predictions.npz",
        pg=test.pg,
        shot=test.shot,
        pts=test.pts,
        label=test.label,
        sector=test.sector,
        uv=uv,
        normal=normal,
        cm=cm,
        px=px,
        modes=["base", *MODES],
        measured=digest(root / "measured.json"),
    )
    csv_file(root / "corners.csv", panels)
    if originals:
        a = stacked(originals)
        save_arrays(root / "archive.npz", **{h: a[h] for h in a.dtype.names})
        csv_file(
            root / "archive.csv",
            [
                dict(
                    programme=p,
                    shot=k,
                    mount=v.mount[0],
                    pts=int(t),
                    label=h,
                    n=len(v),
                    base=np.median(abs(v["base"])),
                    axes=np.median(abs(v.axes)),
                    p95_base=np.percentile(abs(v["base"]), 95),
                    p95_axes=np.percentile(abs(v.axes), 95),
                )
                for (p, k, t, h), v in cv.grouped(a, "pg", "shot", "pts", "label")
            ],
        )
    summary = []
    valid = np.isfinite(px[:, 3])
    for pg in ["all", *np.unique(test.pg)]:
        for m in ["all", *np.unique(test.mount)]:
            for label in np.unique(test.label):
                sel = (
                    valid
                    & (test.label == label)
                    & ((pg == "all") | (test.pg == pg))
                    & ((m == "all") | (test.mount == m))
                )
                if not sel.any():
                    continue
                scores = abs(px[sel, :4])
                row = dict(
                    programme=pg,
                    mount=m,
                    label=label,
                    n=len(scores),
                    frames=len(set(zip(test.pg[sel], test.pts[sel]))),
                )
                for j, h in enumerate(("base", *MODES[:3])):
                    row[h + "_p50"], row[h + "_p95"] = np.percentile(scores[:, j], [50, 95])
                summary.append(row)
    csv_file(root / "pixels.csv", summary)
    return uv, normal, px, panels


def local_models(clean, centres, frames, origin):
    # A different basis tests whether we merely chose the wrong orientation.
    fit = {}
    summary = []
    zones = []
    for j in (0, 1, len(centres) // 2 + 1):
        x = centres[j, :2]
        v = filter_lines(clean[np.linalg.norm(clean.xy - x, axis=1) <= 9.0])
        zones.append((j, x, v))
    for j, x, lines in [(-1, origin, clean), *zones]:
        pieces = [v for _, v in cv.grouped(lines, "pg", "shot", "pts") if supported(v)]
        maps = {}
        if pieces:
            for _, v in cv.grouped(np.concatenate(pieces).view(np.recarray), "pg", "mount"):
                axes = np.eye(2) if j == -1 else basis_of(v, x, frames)
                info, items = record_fit(v, x, frames, "axes", axes=axes)
                summary.append(dict(zone=j, **info))
                maps.update(items)
        fit[j] = maps
    return fit, summary


def sensitivity(root, clean, centres, frames, origin, test, err):
    models, table = local_models(clean, centres, frames, origin)
    csv_file(root / "local_scales.csv", table)

    def calc(v, x, t):
        return radial(v, centres, {m: t if m == "axes" else {} for m in MODES}, x)[:, 3]

    world = calc(test, origin, models[-1])
    near = np.full(len(test), np.nan)
    zone = np.where(test.number == 0, 0, 1 + (test.number // (len(centres) // 2)) * (len(centres) // 2))
    for j in np.unique(zone):
        sel = zone == j
        near[sel] = calc(test[sel], centres[j, :2], models[j])
    # Compare only identical observations, with and without the second model's coverage restrictions.
    output = []
    for model, y in (("rink", world), ("near", near)):
        for r in contrasts(test, np.c_[err[:, :4], y], scopes=[(model, [0, 1, 2, 3, 4])]):
            r["alternative"] = r.pop("affine")
            output.append(r)
    csv_file(root / "sensitivity.csv", output)
    shifts = read(root / "inputs.json")
    for model in ("rink", "near"):
        csv_file(
            root / ("same_" + model + ".csv"),
            same_angles(
                [dict(r, scope="pool", axes=r["alternative"]) for r in output if r["scope"] == model],
                shifts["labels"],
                shifts["control"],
            ),
        )


def foot_scores(root, walls, origin, out):
    rows = []
    for (pg, k, t), v in cv.grouped(walls, "pg", "shot", "pts"):
        key = pg, k, t
        if key not in out["axes"]:
            continue
        errors = {}
        for mode in MODES[:3]:
            y = correction(v.xy, out[mode][key], origin)
            errors[mode] = v.cm + 100 * np.sum((y - v.xy) * v.n, axis=1)
        for j, x in enumerate(v):
            rows.append(
                dict(
                    programme=pg,
                    shot=k,
                    mount=x.mount,
                    pts=int(t),
                    idx=x.idx,
                    distance_m=np.linalg.norm(x.xy - origin),
                    base=x.cm,
                    **{m: e[j] for m, e in errors.items()},
                )
            )
    csv_file(root / "foot.csv", rows)
    return rows


def examples(test, px, out, requested):
    """Prefer co-visible outer edges, then single-frame scale support. Include requested PTS verbatim."""
    choices = {}
    by_time = {}
    groups = defaultdict(list)
    for i, key in enumerate(keysof(test)):
        if key in out["axes"]:
            groups[key].append(i)
    for (pg, k, t), ii in sorted(groups.items()):
        v = test[ii]
        outer = v.ring == 1
        counts = np.unique(v.label[outer], return_counts=True)[1]
        score = (min(counts) if len(counts) == 2 else 0, (pg, k, t) in out["direct"], int(outer.sum()), len(ii))
        by_time[f"{pg}/{t}"] = pg, k, t
        key = pg, v.mount[0]
        if key not in choices or score > choices[key][0]:
            choices[key] = (score, (pg, k, t))
    selected = {key: "coverage" for _, key in choices.values()}
    for h in requested:
        require(h in by_time, "no matched line and target observations at " + h)
        selected[by_time[h]] = "requested"
    # Include a substantial regression even when the best covered view is benign.
    risk = {}
    for key, ii in groups.items():
        if len(ii) < 10:
            continue
        diff = np.median(abs(px[ii, 3])) - np.median(abs(px[ii, 0]))
        m = test.mount[ii[0]]
        if diff > 0 and (m not in risk or diff > risk[m][0]):
            risk[m] = (diff, key)
    for _, key in risk.values():
        selected.setdefault(key, "regression")
    return selected


def gallery(ctx, job, root, clean, test, uv, normal, px, out, panels, requested):
    import cv2
    from fractions import Fraction
    from .ptz_arc_report import pictures

    selected = examples(test, px, out, requested)
    fields = read(root / "inputs.json")
    names = fields["labels"] + fields["control"][1:]
    old = arrays(root / "archive.npz") if (root / "archive.npz").exists() else None
    photos = []
    for pg, k, m, _, w, f, c, _ in cv.items(ctx, job):
        pick = [t for p, h, t in selected if (pg, k) == (p, h)]
        if not pick:
            continue
        for i, pic in pictures(w, c.pts, np.isin(c.pts, pick)):
            t = int(c.pts[i])
            stem = f"frame_{len(photos):02}"
            raw = root / (stem + "_raw.png")
            require(cv2.imwrite(str(raw), pic), "save native exposure")
            mask = (test.pg == pg) & (test.shot == k) & (test.pts == t)
            controls = clean[(clean.pg == pg) & (clean.shot == k) & (clean.pts == t)]
            corners = [r for r in panels if (r["programme"], r["shot"], r["pts"]) == (pg, k, t)]
            v = test[mask]
            readings = uv[mask]

            def point(x):
                return tuple(np.rint(x).astype(int))

            past = old["uv"][(old["pg"] == pg) & (old["shot"] == k) & (old["pts"] == t)] if old is not None else []
            for col, name in ((0, "base"), (3, "axes")):
                view = pic.copy()
                curves(view, f, c, i, w["metres"], names, out["axes"][pg, k, t] if col else None)
                for x in past:
                    cv2.drawMarker(view, point(x), (27, 145, 65), cv2.MARKER_TILTED_CROSS, 6, 1, cv2.LINE_AA)
                for z in controls.uv:
                    cv2.circle(view, point(z), 2, (183, 111, 2), -1, cv2.LINE_AA)
                for r in corners:
                    corner = point([r["u"] + r["dx"], r["v"] + r["dy"]])
                    cv2.drawMarker(view, corner, (142, 13, 134), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
                projected = readings - normal[mask] * px[mask, col, None]
                for u, b in zip(readings, projected):
                    cv2.line(view, point(u), point(b), (80, 76, 80), 1, cv2.LINE_AA)
                    cv2.circle(view, point(b), 4, (0, 108, 243), 2, cv2.LINE_AA)
                    cv2.circle(view, point(u), 1, (34, 25, 13), -1, cv2.LINE_AA)
                require(cv2.imwrite(str(root / (stem + "_" + name + ".png")), view), "save metric overlay")
            sec = float(t * Fraction(*w["tb"]))
            row = dict(
                programme=pg,
                shot=k,
                mount=m,
                pts=t,
                time=f"{int(sec//60):02}:{sec%60:06.3f}",
                stem=stem,
                reason=selected[pg, k, t],
                direct=int((pg, k, t) in out["direct"]),
                lines=len(controls),
                corners=len(corners),
                archive=len(past),
                sha256=digest(raw),
            )
            for label in np.unique(v.label):
                e = abs(px[mask][v.label == label])
                row[label + "_n"] = len(e)
                for j, h in ((0, "base"), (1, "shift"), (3, "axes")):
                    row[label + "_" + h] = np.median(e[:, j])
            photos.append(row)
    require(len(photos) == len(selected), "missing exposure in gallery")
    crops(root, photos, old, uv, test, px)
    csv_file(root / "photos.csv", photos)
    return photos


def archive_scores(ctx, pg, k, m, primary, w, f, c, names, origin, out):
    """Revisit historical pixels even where the regular angular scan found no edge."""
    a = archived(ctx, pg, k, primary, w, f, c)
    labels = np.array([f.paths[h]["label"] for h in f.keys])
    fr = [i for i, t in enumerate(c.pts) if (pg, k, t) in out["axes"]]
    idx = a["keep"] & ~a["fixed"] & (a["path"] >= 0) & np.isin(labels[a["path"]], names) & np.isin(a["frame"], fr)
    if not idx.any():
        return
    b = {h: a[h][idx] for h in ("frame", "path", "fixed", "uv", "keep", "station", "row", "radius")}
    result = residuals(f, b, c)
    ok = np.isfinite(result["err"])
    if not ok.any():
        return
    frame = b["frame"][ok]
    pts = c.pts[frame]
    xyz = result["xyz"][ok]
    uv = b["uv"][ok]
    q = reprojection(f, c, w["metres"], frame, xyz, [(pg, k, t) for t in pts], out["axes"], origin)
    axes = np.sum((uv - q) * result["normal"][ok], axis=1)
    return dict(
        pg=np.full(len(pts), pg),
        shot=np.full(len(pts), k),
        mount=np.full(len(pts), m),
        pts=pts,
        row=b["row"][ok],
        label=labels[b["path"][ok]],
        uv=uv,
        base=result["err"][ok],
        axes=axes,
    )


def curves(view, f, c, i, metres, names, model):
    """Show extrapolated portions of a circle too, including gaps and occlusions."""
    import cv2

    params = cv.layout(f, names) * metres
    origin = params[[1, 1 + len(names) // 2], :2].mean(0)
    a = np.linspace(0.0, 2 * np.pi, 721)
    for x, y, z, r in params:
        xyz = np.c_[x + r * np.cos(a), y + r * np.sin(a), np.full(len(a), z)]
        if model is not None:
            xyz[:, :2] = forward(xyz[:, :2], origin, *model)
        projected = c.project(f.core, np.full(len(a), i), xyz / metres)
        uv = projected["uv"]
        visible = (projected["status"] == 0) & (abs(uv) < 4000).all(1)
        segments = np.flatnonzero(visible[1:] & visible[:-1])
        for section in np.split(segments, np.flatnonzero(np.diff(segments) > 1) + 1):
            if len(section):
                path = uv[section[0] : section[-1] + 2]
                cv2.polylines(view, [np.rint(path * 16).astype(np.int32)], False, (30, 95, 205), 1, cv2.LINE_AA, 4)


def crops(root, photos, old, uv, test, px):
    """Native scale crops, using the largest patch of residual error for each photograph."""
    import cv2

    tiles = []
    for r in photos:
        pg, k, t = r["programme"], r["shot"], int(r["pts"])
        mask = (test.pg == pg) & (test.shot == k) & (test.pts == t)
        points = uv[mask]
        weights = abs(px[mask][:, [0, 3]]).max(axis=1)
        if old is not None:
            sel = (old["pg"] == pg) & (old["shot"] == k) & (old["pts"] == t)
            points = np.vstack([points, old["uv"][sel]])
            weights = np.r_[weights, np.maximum(abs(old["base"][sel]), abs(old["axes"][sel]))]
        # Pick a neighbourhood, so one isolated bad reading cannot monopolize the crop.
        dist = abs(points[:, None] - points[None, :])
        near = (dist[:, :, 0] < 185) & (dist[:, :, 1] < 65)
        score = (near @ weights.clip(max=25)) / np.maximum(4, near.sum(1))
        x, y = np.clip(points[score.argmax()], [208, 80], [1712, 1000]).astype(int)
        r.update(crop_x=x, crop_y=y)
        tile = []
        for key in ("raw", "base", "axes"):
            image = cv2.imread(str(root / (r["stem"] + "_" + key + ".png")))
            tile.append(image[y - 80 : y + 80, x - 208 : x + 208])
        band = np.full((26, 1248, 3), 35, np.uint8)
        for j, name in enumerate(("raw", "baseline", "axes")):
            caption = f"{pg}   {k}  {r['time']}" if j == 0 else name
            cv2.putText(
                band, caption, (j * 416 + 7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (238, 238, 238), 1, cv2.LINE_AA
            )
        tiles.append(np.vstack([band, np.hstack(tile)]))
    for j in range(0, len(tiles), 5):
        require(cv2.imwrite(str(root / f"crops_{j//5}.png"), np.vstack(tiles[j : j + 5])), "save metric crops")


def coincident(a, cm, px, labels):
    """Triple per-frame pixel changes and matched pairs that use exactly the same frame on each side."""
    from itertools import combinations

    items = defaultdict(lambda: defaultdict(dict))
    for i, key in enumerate(keysof(a)):
        if a.label[i] in labels and np.isfinite(px[i, 3]):
            items[key][a.label[i]][a.sector[i]] = i
    triples = []
    records = defaultdict(lambda: defaultdict(list))
    for (pg, k, t), sample in sorted(items.items()):
        if min(len(sample[h]) for h in labels) >= 3:
            row = dict(programme=pg, shot=k, pts=int(t))
            for h in labels:
                ix = list(sample[h].values())
                row.update(mount=a.mount[ix[0]])
                row[h + "_n"] = len(ix)
                for j, mode in enumerate(("base", *MODES[:3])):
                    row[h + "_" + mode] = np.median(abs(px[ix, j]))
            row["improved"] = sum(row[h + "_axes"] < row[h + "_base"] for h in labels)
            triples.append(row)
        for left, right in combinations(labels, 2):
            u, v = sample[left], sample[right]
            for s in u.keys() & v.keys():
                mode = a.mount[u[s]]
                values = cm[[u[s], v[s]], :4]
                records[pg, left, right, s, "single"][mode].append(values)
                other = s + cv.ANGLES // 2
                if left != labels[0] and other in u and other in v:
                    records[pg, left, right, s, "pairs"][mode].append(values + cm[[u[other], v[other]], :4])
    matches = []
    for (pg, left, right, s, measure), views in sorted(records.items()):
        if min(len(views["main"]), len(views["end"])) < 2:
            continue

        def value(m):
            y = np.array(views[m])
            return np.median(np.concatenate([y, np.diff(y, axis=1)], axis=1), 0)

        d = value("end") - value("main")
        row = dict(
            programme=pg,
            first=left,
            second=right,
            degrees=s * 360.0 / cv.ANGLES,
            measure=measure,
            main=len(views["main"]),
            end=len(views["end"]),
        )
        for i, h in enumerate(("first", "second", "difference")):
            for j, col in enumerate(("base", *MODES[:3])):
                row[h + "_" + col] = d[i, j]
        matches.append(row)
    return triples, matches


def publish(root, table, photos, triples, names):
    import csv
    from html import escape

    def read_csv(stem):
        with (root / (stem + ".csv")).open(encoding="utf-8-sig") as src:
            return list(csv.DictReader(src))

    def grid(head, body):
        def row(v):
            return "<tr>" + "".join("<td>" + escape(str(x)) + "</td>" for x in v) + "</tr>"

        return (
            '<div class="scroll"><table><thead>'
            + row(head)
            + "</thead><tbody>"
            + "".join(row(r) for r in body)
            + "</tbody></table></div>"
        )

    def med(v, h):
        return f"{np.median([abs(float(r[h])) for r in v]):.2f}"

    def change(v, first="base", last="axes"):
        return med(v, first) + " → " + med(v, last) if v else "—"

    counts = read(root / "measured.json")["counts"]
    absolute = read_csv("plane")
    measured = []
    for m in sorted({r["mount"] for r in absolute}):
        pool = [r for r in absolute if r["mount"] == m]
        subset = [r for r in pool if int(r["stable"])]

        def number(name, fmt):
            samples = [float(r[name]) for r in subset if r[name]]
            return format(np.median(samples), fmt) if samples else "—"

        measured.append(
            [
                m,
                len(pool),
                len(subset),
                len({r["programme"] for r in subset}),
                number("sight_px_m", ".2f"),
                number("across_px_m", ".2f"),
                number("ratio", ".4f"),
                number("camera_ratio", ".4f"),
                number("ratio_pct", "+.2f"),
                number("synthetic_pct", "+.2f"),
            ]
        )
    direct = grid(
        ["机位", "可解", "稳定", "节目", "纵 px/m", "横 px/m", "实测纵横比", "相机纵横比", "逐帧差 %", "模拟差 %"],
        measured,
    )
    pairs = [r for r in read_csv("pairs_summary") if r["scope"] == "pool"]
    axes = {(r["programme"], r["mount"]): r for r in table if r["mode"] == "axes" and r["valid"]}
    head = ["材料", "节目", "方向组", "基线", "仅平移", "平移与等比", "平移与双轴"]
    overall = grid(
        head,
        [
            [
                r["label"],
                r["programmes"],
                r["groups"],
                *[f"{float(r[k]):.2f}" for k in ("base", "shift", "uniform", "axes")],
            ]
            for r in pairs
            if r["programme"] == "all"
        ],
    )
    per = []
    for pg in sorted({r["programme"] for r in table}):

        def ratio_for(m):
            return f'{axes[pg,m]["ratio_pct"]:+.2f}%' if (pg, m) in axes else "—"

        t = [r for r in triples if r["programme"] == pg]
        per.append(
            [
                pg,
                *map(ratio_for, ("main", "end", "secondary")),
                *[change([r for r in pairs if r["programme"] == pg and r["label"] == h]) for h in names],
                f'{sum(r["improved"]==3 for r in t)} / {len(t)}' if t else "—",
            ]
        )
    by_programme = grid(["节目", "主机纵横比", "端机纵横比", "副机纵横比", *names, "三处改善 / 共现"], per)
    trial = []
    for h, title in (("angles", "共同区域"), ("near", "各自 9 米"), ("rink", "冰场长短轴")):
        comparisons = read_csv("same_" + h)
        for l in sorted({r["target"] for r in comparisons}):
            v = [r for r in comparisons if r["target"] == l]
            trial.append(
                [
                    title,
                    l,
                    v[0]["control"],
                    len({r["programme"] for r in v}),
                    len(v),
                    change(v, "target_base", "target_axes"),
                    change(v, "control_base", "control_axes"),
                ]
            )
    common = grid(["范围与方向", "甲", "乙", "节目", "方向组", "甲的直径差", "乙的直径差"], trial)
    tail = grid(
        ["轮廓", "新读点数", "中位数", "P95"],
        [
            [r["label"], r["n"], change([r], "base_p50", "axes_p50"), change([r], "base_p95", "axes_p95")]
            for r in read_csv("pixels")
            if r["mount"] == r["programme"] == "all"
        ],
    )
    guard = []
    for h, unit in (("corners", "广告角点 · px"), ("foot", "围挡下沿 · cm")):
        obs = read_csv(h)
        for mount in ("main", "end", "secondary"):
            v = [r for r in obs if r["mount"] == mount and r["axes"]]
            near = [r for r in v if float(r["distance_m"]) <= REACH]
            guard.append([unit, mount, len(v), change(v), len(near), change(near)])
    walls = grid(["材料", "机位", "全距", "基线 → 试算", "范围内", "基线 → 试算"], guard)
    archived_rows = read_csv("archive") if (root / "archive.csv").is_file() else []
    same = sum(r["improved"] == 3 for r in triples)
    changes = np.array([[r[h + "_axes"] - r[h + "_base"] for h in names] for r in triples]).reshape(-1, 3)
    conflicts = int(((changes.max(1) > 0.5) & (changes.min(1) < -0.5)).sum())
    gallery = []
    opts = []
    reasons = {"coverage": "共现样本", "requested": "指定曝光", "regression": "退步样本"}
    for i, r in enumerate(photos):
        p = r["stem"]
        title = escape(f'{r["programme"]} · {r["shot"]} · {r["mount"]} · {r["time"]} · PTS {r["pts"]}')
        opts.append(f'<option value="{i}">{title}</option>')
        data = []
        for h in sorted(k[:-2] for k in r if k.endswith("_n")):
            data.append([h, r[h + "_n"], "%.2f → %.2f" % (r[h + "_base"], r[h + "_axes"])])
        fresh = grid(["新扫描", "点数", "中位数 px"], data)
        old = grid(
            ["历史读点", "点数", "中位数 px"],
            [
                [q["label"], q["n"], change([q])]
                for q in archived_rows
                if q["programme"] == r["programme"] and q["shot"] == r["shot"] and int(q["pts"]) == r["pts"]
            ],
        )
        files = "".join(
            f'<a href="{p}_{k}.png">{v}</a>' for k, v in (("raw", "原画"), ("base", "基线"), ("axes", "双轴"))
        )
        gallery.append(f"""<article data-stem="{p}" hidden><b>{title}</b>
          <p>{reasons[r['reason']]}　直线 {r['lines']} 点　角点 {r['corners']} 个　{files}　<a href="crops_{i//5}.png">原尺寸局部三列</a></p>
          <a class="full"><img alt="原片曝光与投影" width="1920" height="1080"></a>
          <div class="columns">{fresh}{old}</div></article>""")
    links = " ".join(f'<a href="{x.name}">{x.stem}</a>' for x in sorted(root.glob("*.csv")))
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>冰面双轴尺度与跨机位偏差</title>
<style>
body{{margin:0 auto;padding:2vw 3vw 5vw;max-width:1440px;color:#183548;background:#f6f8fa;font:16px/1.62 system-ui,sans-serif}}
h2{{margin:1.65em 0 .3em}}h1{{margin:.35em 0}}p{{max-width:88ch}}small{{color:#42617a}}
a{{color:#06697a;margin-right:.85em}} .scroll{{overflow:auto}}table{{font-size:14px;background:white;border-collapse:collapse;min-width:65%;font-variant-numeric:tabular-nums}}
td{{border-bottom:1px solid #dde4e8;padding:.45em .85em;text-align:right;white-space:nowrap}}td:first-child{{text-align:left}}
thead{{background:#123a4e;color:white}}.columns{{display:flex;gap:1em;flex-wrap:wrap}}
nav{{padding:.6em 0;position:sticky;top:0;background:#f6f8fa}}select,button{{max-width:100%;border-radius:5px;font:inherit;padding:.35em;border:1px solid #afc7cb;background:white;margin:3px}}
button[aria-pressed=true]{{color:white;background:#036572}}img{{display:block;width:100%;height:auto;margin:1em 0}}.full{{margin:0}}
</style>
<small>同源曝光 · 局部尺度诊断　　<a href="#review">原画对照</a><a href="#checks">补充检验</a><a href="#data">逐项数据</a></small>
<h1>冰面直线能解释多少圆弧偏差？</h1>
<p>只用原片直线估计平移和尺度。保持相机与场地参数不变，再把同一映射用于不同轮廓。{counts['frames']:,} 个采样曝光中，{counts['supported']:,} 个有双向约束，{counts['direct']:,} 个具备单帧独立测量两个尺度的条件。</p>
<h2>从直线像素单独测量比例</h2>
<p>沿地面视线为纵，垂直方向为横。每帧只用直线像素和场地线位求单应矩阵，在读点重心附近量每米投影。各列单独取稳定曝光的中位数。逐帧差以相机预测为分母，模拟差用同一相机投出的理想直线复测。</p>{direct}
<p>点击 <a href="plane.csv">逐帧数据</a> 可核实具体节目。单帧结果受能看清的直线范围和焦距影响。下表使用覆盖更广的跨曝光估计，每个节目、每个机位单独求解。</p>
<h2>主机与端机的绝对差 · 厘米</h2>
<p>按同节目、同场地方向统计，每个机位至少两次有效曝光。争球线用单侧径向差，靶圈用同一帧的对径和。各组先取端机与主机中位数之差，再取绝对值的中位数。每行各列共用样本。</p>{overall}
<h2>逐节目检查</h2>
<p>以两靶中点为参照，纵向沿地面视线，横向与之垂直。表中百分比为独立反投的纵横比例相对既有模型的变化。每个节目按机位合并直线估计两轴，每帧单独估计平移。箭头从基线指向双轴试算，横线表示缺少合格配对。</p>{by_programme}
<p>三处各有至少三个新读点的 {len(triples)} 帧中，{same} 帧三处的像素偏差中位数都下降，{conflicts} 帧同时出现超过 0.5 像素的改善和退步。</p>
<h2 id="review">原画与投影</h2>
<p>橙线为模型完整投影，穿过遮挡和未读区域。橙圈为法向上的预测位置，黑点为新读数，绿叉为历史读点，蓝点为直线读数，紫色十字为广告两边推算的角点。点击画面可看原尺寸。</p>
<nav><button id="prev">上一帧</button><select id="pick" aria-label="曝光">{''.join(opts)}</select><button id="next">下一帧</button>
<button data-view="raw">原画</button><button data-view="base">基线</button><button data-view="axes">双轴试算</button></nav>
{''.join(gallery)}
<h2 id="checks">两靶同节目同方向 · 厘米</h2>
<p>两靶各自的对径在一帧内测量，靶与靶之间可以来自不同帧。各自 9 米的试算为每个区域分别估计比例。不同范围的有效方向数会变化。严格同帧的跨靶比较见 coincident。</p>{common}
<h2>原片法向误差 · 像素</h2>{tail}
<h2>外推到围挡</h2>
<p>广告角点保持实际高度，仅把冰面水平位移外推到同一平面坐标。围挡下沿用历史读点的法向偏差。另列距两靶中点 {REACH:g} 米以内的结果。各值均为绝对误差中位数。</p>{walls}
<h2 id="data">原始明细与汇总</h2>{links}
<script>
const pick=document.querySelector('#pick'), cards=[...document.querySelectorAll('article')],buttons=[...document.querySelectorAll('[data-view]')];
let mode='raw';
function show(i){{i=(i+cards.length)%cards.length;pick.selectedIndex=i;
cards.forEach((card,j)=>{{card.hidden=j!==i}});
const a=cards[i].querySelector('a.full'),src=cards[i].dataset.stem+'_'+mode+'.png';
a.href=src;a.querySelector('img').src=src;
buttons.forEach(b=>b.setAttribute('aria-pressed',String(mode===b.dataset.view)))}}
pick.onchange=()=>show(pick.selectedIndex);
document.querySelector('#prev').onclick=()=>show(pick.selectedIndex-1);
document.querySelector('#next').onclick=()=>show(pick.selectedIndex+1);
buttons.forEach(b=>b.onclick=()=>{{mode=b.dataset.view;show(pick.selectedIndex)}});
if(cards.length)show(0);
</script></html>"""
    (root / "index.html").write_text(page, encoding="utf-8")


def run(ctx, args):
    job = Path(args.spec).parent / ctx[3]["job"]
    root = collect(ctx, job, args.circle_control[0], args.workers, stride=4)
    a, centres, frames, levels, origin, clean, out, table, coverage = transforms(root)
    planes = pixel_measurements(ctx, job, root, clean, levels)
    measured = read(root / "measured.json")
    for filename in ("plane.csv", "plane_support.csv"):
        measured["hashes"][filename] = digest(root / filename)
    measured["counts"]["stable_planes"] = len(planes)
    save_json(root / "measured.json", measured)
    print("independent measurements", read(root / "measured.json")["counts"], flush=True)
    panels(ctx, job, root, args.workers)
    test, err = validate(root, centres, frames, origin, out)
    corners, lengths = crossings(clean, levels, origin, out)
    csv_file(root / "junctions.csv", corners)
    csv_file(root / "segments.csv", lengths)
    sensitivity(root, clean, centres, frames, origin, test, err)
    foot_scores(root, a[a.wall], origin, out)
    uv, normal, px, marks = image_scores(ctx, job, root, test, err, centres, origin, out)
    plane_checks(root, planes, test, centres, uv, normal, px)
    fields = read(root / "inputs.json")
    names = [*fields["labels"][:2], fields["control"][1]]
    triples, matches = coincident(test, err, px, names)
    csv_file(root / "triples.csv", triples)
    csv_file(root / "coincident.csv", matches)
    photos = gallery(ctx, job, root, clean, test, uv, normal, px, out, marks, args.view or [])
    publish(root, table, photos, triples, names)
    files = [
        root / h
        for h in (
            "inputs.json",
            "scans.json",
            "measured.json",
            "panels/scans.json",
            "predictions.npz",
            "index.html",
        )
    ]
    files.extend(root.glob("*.csv"))
    files.extend(root.glob("*.png"))
    if (root / "archive.npz").is_file():
        files.append(root / "archive.npz")
    save_json(
        root / "result.json",
        dict(
            schema="rinkspace.ptz-circle-metric-result/1",
            stride=4,
            labels=names,
            frames=len(coverage),
            triples=len(triples),
            targets=len(test),
            supported=int(np.isfinite(err[:, 3]).sum()),
            photos=len(photos),
            hashes={p.relative_to(root).as_posix(): digest(p) for p in sorted(files)},
        ),
    )
    print("metric", len(photos), root / "index.html", flush=True)


def pixel_plane(uv, arms, label):
    """Fit pixel -> plane by incidence only. No camera, stations or circle coordinates."""
    tangent = arms[:, 1] - arms[:, 0]
    normals = tangent[:, ::-1] * [1.0, -1.0]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    level = (normals * arms[:, 0]).sum(1)
    loc = []
    for j in range(2):
        use = abs(normals[:, j]) > 0.95
        if not use.any():
            return
        c = level[use] / normals[use, j]
        if np.ptp(c) < 3 or len(np.unique(label[use])) < 2:
            return
        loc.append((np.min(c) + np.max(c)) * 0.5)
    mid = uv.mean(0)
    pn = np.c_[(uv - mid) / 500, np.ones(len(uv))]
    lines = np.c_[normals, (normals @ loc - level) / 5]
    a = (lines[:, :, None] * pn[:, None, :]).reshape(len(uv), 9)
    _, index, count = np.unique(label, return_inverse=True, return_counts=True)
    weight = 1 / np.sqrt(count[index])
    w = weight
    for _ in range(8):
        x, _, rank, s = np.linalg.lstsq(a[:, :8] * w[:, None], -a[:, 8] * w, rcond=1.0e-9)
        if rank < 8:
            return
        H = np.r_[x, 1.0].reshape(3, 3)
        L = lines @ H
        den = np.maximum(np.linalg.norm(L[:, :2], axis=1), 1.0e-9)
        err = (pn * L).sum(1) * 500 / den
        w = weight / den / np.sqrt(np.hypot(1.0, err / 1.5))
    if np.linalg.cond(H) > 1.0e9 or (pn @ H[2]).min() <= 0:
        return
    T = np.array([[500, 0, mid[0]], [0, 500, mid[1]], [0, 0, 1.0]])
    S = np.array([[0.2, 0, -0.2 * loc[0]], [0, 0.2, -0.2 * loc[1]], [0, 0, 1.0]])
    return T @ np.linalg.solve(H, S), np.asarray(loc) + H[:2, 2] * 5, err


def plane_basis(h, x):
    p = h @ np.r_[x, 1.0]
    return (h[:2, :2] - np.outer(p[:2] / p[2], h[2, :2])) / p[2]


def plane_trials(clean, levels):
    for (pg, k, t), v in cv.grouped(clean, "pg", "shot", "pts"):
        if len(np.unique(v.label)) < 4:
            continue
        ab, names = levels[pg, k]
        paths = dict(zip(names, ab))
        arms = np.array([paths[h] for h in v.label])
        r = pixel_plane(v.uv, arms, v.label)
        if r is None:
            continue
        H, x, e = r
        half = np.zeros(len(v), bool)
        min_points = len(v)
        for name in np.unique(v.label):
            ii = np.flatnonzero(v.label == name)
            min_points = min(min_points, len(ii))
            d = v.uv[ii]
            half[ii[np.argsort(d[:, np.ptp(d, axis=0).argmax()])[::2]]] = True
        parts = [pixel_plane(v.uv[s], arms[s], v.label[s]) for s in (half, ~half)]
        J = plane_basis(H, x)
        spread = None
        if all(p is not None for p in parts):
            d = [plane_basis(h[0], x) for h in parts]
            spread = 100 * np.linalg.norm((d[0] - d[1]) @ np.linalg.inv(J), ord=2)
        yield (pg, k, t), x, H, J, spread, np.median(abs(e)), min_points, v, arms


def line_influence(v, arms, loc, axes, expected):
    """Check dependence on each marking at a fixed location. Keep the all-line fit as the measurement."""
    for name in np.unique(v.label):
        keep = v.label != name
        trial = pixel_plane(v.uv[keep], arms[keep], v.label[keep])
        row = dict(line=name, points=int((~keep).sum()), solvable=int(trial is not None))
        if trial is not None:
            H = trial[0]
            r = np.linalg.norm(plane_basis(H, loc) @ axes.T, axis=0) / expected
            p, q = arms[~keep][0]
            image_line = np.cross(np.r_[p, 1.0], np.r_[q, 1.0]) @ np.linalg.inv(H)
            d = np.c_[v.uv[~keep], np.ones(row["points"])] @ image_line
            row.update(
                without_pct=100 * (r[0] / r[1] - 1), line_px=np.median(abs(d)) / np.linalg.norm(image_line[:2])
            )
        yield row


def pixel_measurements(ctx, job, root, clean, levels):
    """Freeze absolute pixel Jacobians from point-to-line incidence before scoring the targets."""
    import cv2

    frames = defaultdict(list)
    for (pg, k, t), *values in plane_trials(clean, levels):
        frames[pg, k].append((t, *values))
    stats = []
    support = []
    valid = {}
    for pg, k, m, _, w, f, c, _ in cv.items(ctx, job):
        group = frames.get((pg, k))
        if not group:
            continue
        fr = np.searchsorted(c.pts, [v[0] for v in group])
        x = np.array([v[1] for v in group])
        q = c.project(f.core, fr, np.c_[x, np.zeros(len(x))] / w["metres"], jac=True)
        with np.load(root / pg / (k + ".npz")) as z:
            synthetic = z["uv"]
        for i, (t, loc, H, J, spread, med, n, v, arms) in enumerate(group):
            uv = v.uv
            require(c.pts[fr[i]] == t, "pixel plane exposure")
            if q["status"][i] != 0:
                continue
            axes = sight_axes(loc - c.rig[15:17] * w["metres"])
            observed = np.linalg.norm(J @ axes.T, axis=0)
            expected = np.linalg.norm(q["jacobian_xyz"][i, :, :2] @ axes.T, axis=0) / w["metres"]
            ratio = observed / expected
            # Same short arms and point inventory on a perfect rolling, distorted camera.
            # Measure the discrepancy from approximating those rays by a homography.
            control = pixel_plane(synthetic[v.idx], arms, v.label)
            apparent = None
            if control is not None:
                predicted = np.linalg.norm(plane_basis(control[0], loc) @ axes.T, axis=0) / expected
                apparent = 100 * (predicted[0] / predicted[1] - 1)
            ok = spread is not None and spread <= 2.0 and med <= 2.0 and n >= 4
            lines = "|".join(np.unique(v.label))
            if ok:
                valid[pg, k, t] = (H, cv2.convexHull(uv.astype("f")))
                for row in line_influence(v, arms, loc, axes, expected):
                    support.append(dict(programme=pg, shot=k, mount=m, pts=int(t), lines=lines, **row))
            stats.append(
                dict(
                    programme=pg,
                    shot=k,
                    mount=m,
                    pts=int(t),
                    x=loc[0],
                    y=loc[1],
                    rows=len(uv),
                    lines=lines,
                    min_points=n,
                    p50_px=med,
                    split_pct=spread,
                    stable=int(ok),
                    sight_px_m=observed[0],
                    across_px_m=observed[1],
                    camera_sight_px_m=expected[0],
                    camera_across_px_m=expected[1],
                    ratio=observed[0] / observed[1],
                    camera_ratio=expected[0] / expected[1],
                    ratio_pct=100 * (ratio[0] / ratio[1] - 1),
                    synthetic_pct=apparent,
                    **{f"h{j}": u for j, u in enumerate(H.ravel())},
                )
            )
    csv_file(root / "plane.csv", stats)
    csv_file(root / "plane_support.csv", support)
    return valid


def plane_checks(root, planes, test, centres, uv, normal, px):
    """Test the independent pinhole approximation inside the convex hull of measured controls only."""
    import cv2

    grouped = defaultdict(list)
    for j, key in enumerate(keysof(test)):
        if key in planes:
            grouped[key].append(j)
    rows = []
    for (pg, k, t), ii in grouped.items():
        H, hull = planes[pg, k, t]
        sel = np.array([i for i in ii if cv2.pointPolygonTest(hull, tuple(uv[i]), False) >= 0], int)
        if not len(sel):
            continue
        params = centres[test.number[sel]]
        xy = params[:, :2] + params[:, 3, None] * test.nxy[sel]
        u = np.c_[xy, np.ones(len(sel))] @ H.T
        err = ((uv[sel] - u[:, :2] / u[:, 2:]) * normal[sel]).sum(1)
        for i, e in zip(sel, err):
            rows.append(
                dict(
                    programme=pg,
                    shot=k,
                    mount=test.mount[i],
                    pts=int(t),
                    label=test.label[i],
                    sector=test.sector[i],
                    base=px[i, 0],
                    axes=px[i, 3],
                    plane=e,
                )
            )
    csv_file(root / "plane_pixels.csv", rows)
