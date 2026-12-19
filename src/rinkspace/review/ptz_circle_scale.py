"""Same-exposure line and coloured ring measurements on native camera rays."""

from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

import numpy as np

from . import ptz_circle_views as cv
from .ptz_audit import save_json
from .ptz_geometry import on_ice
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_replay import arrays
from ..session.ptz_experiment import save_arrays


def line_grid(f, c, metres, origin, frames, *, reach=16.0, labels=None):
    """Use regular physical stations on all neighbouring straight markings."""
    paths = [f.paths[h] for h in f.keys if f.paths[h]["kind"] == 0 and f.paths[h]["layer"] == "ice"]
    if labels is not None:
        paths = [p for p in paths if p["label"] in labels]
        require(len(paths) == len(labels), "missing or duplicate straight marking")
    params = np.array([p["parameters"][:6] for p in paths]).reshape(-1, 2, 3)
    xyz = []
    ids = []
    stations = []
    for j, (p, q) in enumerate(params):
        n = int(np.ceil(np.linalg.norm(p - q) * metres / 0.20))
        t = (np.arange(n) + 0.5) / n
        sample = p + t[:, None] * (q - p)
        use = np.linalg.norm(sample[:, :2] - origin, axis=1) * metres <= reach
        ids.extend([j] * use.sum())
        stations.extend(t[use])
        xyz.extend(sample[use])
    fr = np.repeat(frames, len(ids))
    pid = np.tile(ids, len(frames))
    s = np.tile(stations, len(frames))
    world = np.tile(np.array(xyz), (len(frames), 1))
    v = c.project(f.core, fr, world, jac=True)
    valid = (v["status"] == 0) & ((v["uv"] > 4) & (v["uv"] < [1916, 1076])).all(1)
    fr, pid, s, world = (a[valid] for a in (fr, pid, s, world))
    tangent = params[pid, 1, :2] - params[pid, 0, :2]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1.0e-12)
    normal = tangent[:, ::-1] * [1, -1]
    normal *= np.where(normal[np.arange(len(normal)), abs(normal).argmax(1)] < 0, -1.0, 1.0)[:, None]
    J = v["jacobian_xyz"][valid] / (metres * 100.0)
    t = np.einsum("nij,nj->ni", J[:, :, :2], tangent)
    n = t[:, ::-1] * [1, -1]
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1.0e-12)
    gain = np.einsum("ni,nij,nj->n", n, J[:, :, :2], normal)
    n *= np.sign(gain)[:, None]
    return (
        [p["label"] for p in paths],
        params,
        dict(
            frame=fr,
            pts=c.pts[fr],
            station=s,
            label=pid,
            uv=v["uv"][valid],
            norm=n,
            world=world,
            normal=normal,
            gain=abs(gain),
        ),
    )


def line_readings(w, f, c, path, dest):
    z = arrays(path)
    require(np.array_equal(c.pts, z["clock"]), "different straight-line exposures")
    save_arrays(dest, **line_evidence(w,f,c,z))
    return digest(dest)


def line_evidence(w,f,c,z):
    if not (z["flags"] == 3).any():
        return dict(index=np.array([], int))
    q = cv.readout(z, all_lines=True)
    ix = q["index"][q["used"]]
    if not len(ix):
        return q
    xy = z["uv"][ix] + z["norm"][ix] * q["centre"][q["used"], None]
    frame = z["frame"][ix]
    labels = z["labels"][z["label"][ix]]
    nearest, rival = cv.competitors(f, c, labels, frame, xy)
    world, _ = on_ice(f.core, c, frame, xy)
    cm = w["metres"] * 100.0
    error = ((world - z["world"][ix, :2]) * z["normal"][ix]).sum(1) * cm
    covered = np.zeros(len(ix), bool)
    for h in f.keys:
        p = f.paths[h]
        if p["kind"] == 1 and p["layer"] == "ice" and p["label"].endswith(":outer"):
            x, y, _, r = p["parameters"][:4]
            covered |= np.linalg.norm(world - [x, y], axis=1) < r
    width = q["measurements"][q["used"], :, 2].mean(1)
    ok = (~covered) & (nearest >= width * 0.5 + 4.0) & np.isfinite(error) & (z["gain"][ix] >= 0.16)
    return dict(**q, xy=xy, ice=world, nearest=nearest, rival=rival, covered=covered, cm=error, clean=ok)


def scan(ctx, job, workers):
    parent = ctx[-1] / "circles"
    dest = ctx[-1] / "scale"
    dest.mkdir(exist_ok=True)
    source = read(parent / "sources.json")
    keys = read(parent / "readings.json")
    verified = read(parent / "result.json")
    require(
        all(digest(parent / name) == sha for name, sha in verified["hashes"].items()),
        "changed contour verification",
    )
    ref = dict(
        schema="rinkspace.circle-scale/1",
        contours=digest(parent / "result.json"),
        fit=digest(ctx[-1] / "fit.json"),
    )
    require(read(parent / "inputs.json")["fit"] == ref["fit"], "stale contour cameras")
    if (dest / "inputs.json").exists():
        require(read(dest / "inputs.json") == ref, "different scale inputs")
    else:
        save_json(dest / "inputs.json", ref)
    manifest = dest / "sources.json"
    index = read(manifest) if manifest.exists() else {}

    def take(name, w, f, c, sha):
        item = source[name]
        require(
            item["camera"] == sha
            and item["source"] == w["source_sha256"]
            and item["mask"] == digest(w["mask"])
            and digest(parent / name) == item["sha256"],
            "different source or camera",
        )
        path = dest / name
        path.parent.mkdir(exist_ok=True)
        cleaned = path.with_name(path.stem + "_read.npz")
        if name in index:
            require(
                digest(path) == index[name]["raw"] and digest(cleaned) == index[name]["picked"],
                "changed line readings",
            )
            return index[name]
        with np.load(parent / name) as z:
            require(np.array_equal(z["clock"], c.pts), "different source clock")
            frames = np.unique(z["frame"][z["flags"] == 3])
            labels, params, grid = line_grid(f, c, w["metres"], z["params"][1, :2], frames)
        raw = cv.capture_grid(w, c, grid, labels, params, path, sha)
        picked = line_readings(w, f, c, path, cleaned)
        return dict(raw=raw, picked=picked)

    tasks = {}
    with ThreadPoolExecutor(workers) as pool:
        for pg, k, m, primary, w, f, c, sha in cv.items(ctx, job):
            name = pg + "/" + k + ".npz"
            if name.replace(".npz", "_read.npz") in keys:
                tasks[name] = pool.submit(take, name, w, f, c, sha)
        for name, t in tasks.items():
            val = t.result()
            if name not in index:
                index[name] = val
                save_json(manifest, index)
                print("scale profiles", len(index), name, flush=True)
    require(set(tasks) == set(index) and len(index) == len(keys), "incomplete scale exposures")
    return dest


def level_offsets(raw, sign):
    """Signed luminance crossing on local shoulders. Vary the dark-to-light fraction."""
    shifts = []
    for j, (offset, size) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        y = cv.pq.blur(raw[:, j, :3].astype("f")).mean(1)
        grad = (y[:, 6:] - y[:, :-6]) * sign[:, None]
        peak = grad[:, 5:-5].argmax(1) + 8
        idx = np.arange(len(y))
        s = y[idx[:, None], peak[:, None] + np.arange(-7, 8)]
        lo, hi = s[:, :3].mean(1), s[:, -3:].mean(1)
        out = []
        for frac in (0.35, 0.50, 0.65):
            level = np.where(sign > 0, lo + (hi - lo) * frac, hi + (lo - hi) * frac)
            q = (s - level[:, None]) * sign[:, None]
            rises = (q[:, :-1] < 0) & (q[:, 1:] >= 0)
            k = rises.argmax(1)
            pos = k - q[idx, k] / np.maximum(0.01, q[idx, k + 1] - q[idx, k])
            out.append(np.where(rises.sum(1) == 1, offset + size * (peak - 7 + pos - cv.pq.RADIUS), np.nan))
        shifts.append(np.stack(out, axis=1))
    return np.mean(shifts, axis=0)


def selected(parent, name, *, lines):
    src = parent / ("scale" if lines else "circles")
    z = arrays(src / name)
    q = arrays(src / name.replace(".npz", "_read.npz"))
    if not len(q["index"]) or not q["used"].any():
        return
    take = np.flatnonzero(q["used"])
    ix = q["index"][take]
    if lines:
        ok = q["clean"]
    else:
        v = arrays(src / name.replace(".npz", "_check.npz"))
        width = q["measurements"][take, :, 2].mean(1)
        ok = (
            ~v["inside"]
            & (v["nearest"] >= np.where(z["label"][ix] == 0, width * 0.5 + 4, 7))
            & (z["radial"][ix] >= 0.16)
            & np.isfinite(v["cm"])
        )
    take, ix = take[ok], ix[ok]
    if not len(ix):
        return
    a = z["label"][ix]
    e = q["centre"][take]
    px = np.repeat(e[:, None], 4, axis=1)
    if lines:
        world = z["world"][ix]
        g = z["gain"][ix]
        normal = z["normal"][ix]
        sector = np.full(len(ix), -1)
        cm = q["cm"][ok]
    else:
        sector = z["sector"][ix]
        t = 2 * np.pi * sector / cv.ANGLES
        normal = np.c_[np.cos(t), np.sin(t)]
        par = z["params"][a]
        world = par[:, :3] + par[:, 3:4] * np.c_[normal, np.zeros(len(ix))]
        g = z["radial"][ix]
        cm = v["cm"][ok]
        ring = a > 0
        if ring.any():
            sign = np.where(a[ring] == 2, -1.0, 1.0)
            raw = z["raw"][ix[ring]]
            px[ring, :3] = level_offsets(raw, sign)
            px[ring, 3] = cv.gradient_peak(raw, sign)
            require(np.allclose(px[ring, 1], e[ring], atol=2.0e-4), "inconsistent edge crossing")
            px[:, 1] = e
    return dict(
        frame=z["frame"][ix],
        pts=z["pts"][ix],
        label=z["labels"][a],
        xyz=world,
        uv=z["uv"][ix],
        n=z["norm"][ix],
        g=g,
        nxy=normal,
        idx=ix,
        sector=sector,
        cm=cm,
        px=px,
        level=q["colour"][take],
        width=q["measurements"][take, :, 2].mean(1),
        kind=np.full(len(ix), 0 if lines else 1),
    )


def packet(ctx, pg, k, primary, w, f, c, frames):
    """Non-ice constraints from the original sources. No candidate-based outlier rejection."""
    from .ptz_geometry import rows

    if primary:
        with np.load(ctx[5] / pg / (k + "_packet.npz")) as p, np.load(ctx[-1] / "fit" / pg / (k + ".npz")) as z:
            n = int(p["primary"])
            a = {h: p[h][:n] for h in ("frame", "path", "fixed", "uv", "keep", "radius")}
            a["station"] = z["station"][:n]
            a["row"] = np.arange(n)
    else:
        a = rows(w["packet"], w, w["roles"], f, c.pts)
    layers = np.array([f.paths[h]["layer"] for h in f.keys])
    keep = a["keep"] & ~a["fixed"] & np.isin(a["frame"], frames) & (a["path"] >= 0) & (layers[a["path"]] != "ice")
    # Spread anchors over the full field of view. Keep each layer and tangent direction.
    ix = np.flatnonzero(keep)
    if not len(ix):
        return
    from .ptz_geometry import residuals

    sample = {h: a[h][ix] for h in ("frame", "path", "fixed", "uv", "station", "row", "keep")}
    # A legacy station of 0.5 with infinite search is a request to seed
    # from the image. Replacing its radius would silently fix the wrong path segment.
    sample["radius"] = a["radius"][ix]
    sample["normal"] = np.zeros_like(sample["uv"])
    r = residuals(f, sample, c)
    valid = np.isfinite(r["err"]) & np.isfinite(r["normal"]).all(1)
    j = np.flatnonzero(valid)
    if not len(j):
        return
    t = ix[j]
    cells = np.c_[
        a["frame"][t],
        layers[a["path"][t]] == "board",
        abs(r["normal"][j, 0]) > 0.707,
        (a["uv"][t] // [85, 56]).astype(int),
    ]
    first = np.unique(cells, axis=0, return_index=True)[1]
    j = j[first]
    t = ix[j]
    m = len(t)
    label = np.array([f.paths[h]["label"] for h in f.keys])[a["path"][t]]
    return dict(
        frame=a["frame"][t],
        pts=c.pts[a["frame"][t]],
        label=label,
        xyz=r["xyz"][j],
        uv=a["uv"][t] - r["duv"][j],
        n=r["normal"][j],
        g=np.zeros(m),
        nxy=np.zeros((m, 2)),
        idx=t,
        sector=np.full(m, -1),
        cm=np.zeros(m),
        px=np.repeat(r["err"][j, None], 4, 1),
        level=np.zeros(m),
        width=np.zeros(m),
        kind=np.where(layers[a["path"][t]] == "board", 2, 3),
    )


def jacobian(c, core, metres, obs):
    """A free local pan, tilt and log focal response, then the fixed-readout physical head."""
    from ..session import ptz_bundle as ba
    from dataclasses import replace

    frame = obs["frame"]

    def sample(cam):
        p = cam.project(core, frame, obs["xyz"])
        require(not p["status"].any(), "head response behind camera")
        return np.einsum("ij,ij->i", p["uv"] - obs["uv"], obs["n"])

    e = sample(c)
    require(np.max(abs(e)) < 0.002, "native position mismatch")
    columns = []
    eps = 0.0001
    units = ba.head_scales(metres)
    for j in range(3):
        ctrl = c.ctrl.copy()
        ctrl[:, j] += eps / 1000.0
        columns.append((sample(replace(c, ctrl=ctrl)) - e) / eps)
    for i in range(len(units)):
        step = np.zeros_like(units)
        step[i] = eps * units[i]
        columns.append(
            (sample(replace(c, rig=ba.mount(c.rig, step))) - e) / eps
            if i != ba.PARAMS.index("readout")
            else np.zeros(len(e))
        )
    return np.stack(columns, axis=1)


def responses(ctx, job, workers):
    parent = ctx[-1]
    root = parent / "scale"
    index = read(root / "sources.json")
    path = root / "rays.json"
    result = read(path) if path.exists() else {}

    def one(pg, k, primary, w, f, c, name):
        records = [a for flag in (True, False) if (a := selected(parent, name, lines=flag)) is not None]
        dest = root / name.replace(".npz", "_rays.npz")
        if not records:
            save_arrays(dest, pts=np.array([], dtype=np.int64))
            return digest(dest)
        frames = np.unique(np.concatenate([v["frame"] for v in records]))
        board = packet(ctx, pg, k, primary, w, f, c, frames)
        if board:
            records.append(board)
        a = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
        require(np.array_equal(a["pts"], c.pts[a["frame"]]), "wrong PTS in calibration")
        J = jacobian(c, f.core, w["metres"], a)
        n = a["sector"] >= 0
        from .ptz_circle_views import layout

        params = layout(f, read(parent / "circles" / "inputs.json")["labels"])
        cm = np.repeat(a["cm"][:, None], 4, axis=1)
        selector = {h: j for j, h in enumerate(read(parent / "circles" / "inputs.json")["labels"])}
        ids = np.array([selector[h] for h in a["label"][n]], int)
        for h in (0, 2, 3):
            ok = np.isfinite(a["px"][:, h]) & n
            if not ok.any():
                continue
            world, _ = on_ice(f.core, c, a["frame"][ok], a["uv"][ok] + a["n"][ok] * a["px"][ok, h, None])
            circ = params[ids[ok[n]]]
            cm[ok, h] = (np.linalg.norm(world - circ[:, :2], axis=1) - circ[:, 3]) * w["metres"] * 100.0
            cm[n & ~ok, h] = np.nan
        focal = c.pose(f.core, c.time)["fx"]
        save_arrays(dest, **a, J=J, alt_cm=cm, params=params, metres=w["metres"], focal=focal, rig=c.rig)
        return digest(dest)

    pending = {}
    with ThreadPoolExecutor(workers) as pool:
        for pg, k, m, primary, w, f, c, sha in cv.items(ctx, job):
            name = pg + "/" + k + ".npz"
            if name not in index:
                continue
            if name in result:
                require(
                    digest(root / name.replace(".npz", "_rays.npz")) == result[name], "changed physical matrix"
                )
                continue
            pending[name] = pool.submit(one, pg, k, primary, w, f, c, name)
        for name, p in pending.items():
            result[name] = p.result()
            save_json(path, result)
            print("scale response", len(result), name, flush=True)
    require(set(index) == set(result), "missing response")


def samples(root):
    sources = read(root.parent / "circles" / "sources.json")
    labels = read(root.parent / "circles" / "inputs.json")["labels"]
    parts = []
    for name, sha in read(root / "rays.json").items():
        path = root / name.replace(".npz", "_rays.npz")
        require(digest(path) == sha, "changed camera derivative")
        z = arrays(path)
        if not len(z["pts"]):
            continue
        meta = sources[name]
        v = {
            k: z[k]
            for k in (
                "frame",
                "pts",
                "kind",
                "label",
                "sector",
                "nxy",
                "cm",
                "g",
                "level",
                "width",
                "idx",
                "uv",
                "n",
                "xyz",
                "px",
                "alt_cm",
                "J",
            )
        }
        v["ring"] = np.select([z["label"] == l for l in labels], np.arange(len(labels)), -1)
        v["offset"] = (z["xyz"][:, :2] - z["params"][1, :2]) * z["metres"]
        v["focal"] = z["focal"][v["frame"]]
        v.update(
            {
                h: np.full(len(z["pts"]), meta[k])
                for h, k in (("pg", "programme"), ("mount", "mount"), ("shot", "shot"), ("primary", "primary"))
            }
        )
        parts.append(v)
    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    a = np.recarray(len(cols["pts"]), dtype=[(k, v.dtype, v.shape[1:]) for k, v in cols.items()])
    for k, v in cols.items():
        a[k] = v
    return a


def pairs(a, diameter):
    """Match single rays or simultaneous opposite rays using their original addresses."""
    ix = np.flatnonzero(np.isin(a.ring, [1, 2]) if diameter else a.ring == 0)
    packets = defaultdict(dict)
    for j in ix:
        packets[a.pg[j], a.mount[j], a.shot[j], a.pts[j], a.ring[j]][a.sector[j]] = j
    groups = defaultdict(lambda: defaultdict(list))
    for (pg, m, k, t, h), values in packets.items():
        for s, j in values.items():
            opposite = s + cv.ANGLES // 2
            if diameter and opposite not in values:
                continue
            groups[pg, h, s][m].append([j, values[opposite]] if diameter else [j])
    return [
        (key, np.asarray(v["main"]), np.asarray(v["end"]))
        for key, v in sorted(groups.items())
        if min(len(v["main"]), len(v["end"])) >= 2
    ]


def paired_differences(index, values):
    output = []
    for (pg, i, s), main, end in index:
        x, y = [values[rows].sum(1) for rows in (main, end)]
        if values.ndim > 1:
            x = x[np.isfinite(x).all(1)]
            y = y[np.isfinite(y).all(1)]
        if min(len(x), len(y)) >= 2:
            output.append((pg, i, s, len(x), len(y), np.median(y, axis=0) - np.median(x, axis=0)))
    return output


def modes():
    from ..session.ptz_parallax import CAMERA

    lens = {"k1", "k1_zoom", "k2", "k2_zoom", "p1", "p2", "wide_k1", "wide_k2", "wide_p1", "wide_p2"}
    centre = {"cx", "cy", "eta", "cx_zoom", "cy_zoom"}
    pupil = {"pupil1", "pupil2"}
    pose = set(CAMERA) - lens - centre - pupil - {"readout"}
    return {
        key: [i for i, h in enumerate(CAMERA) if h in group]
        for key, group in dict(
            ptz=set(),
            distortion=lens,
            pupil=pupil,
            pose=pose,
            centre=centre,
            optics=lens | pupil | centre,
            combined=pose | pupil | lens | centre,
        ).items()
    }


def fit_response(v, columns, *, circles=False, ridge=120.0, iters=7, guard=0.075):
    """Eliminate a local PTZ perturbation per original exposure; tie the physical response."""
    from scipy.optimize import lsq_linear

    # Densely sampled surfaces share a per-material budget in each frame.
    keys = np.rec.fromarrays([v.pg, v.shot, v.pts], names="pg,k,pts")
    _, group = np.unique(keys, return_inverse=True)
    order = group.argsort(kind="stable")
    group = group[order]
    start = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    k = v.kind[order]
    which = np.where(k == 1, 4 + v.ring[order], k)
    bin_id = group * 8 + which
    count = np.bincount(bin_id)[bin_id]
    mass = np.array([18.0, 0.0, 14.0, 10.0, 12.0, 10.0, 10.0, 5.0])
    w = mass[which] / np.maximum(count, 10)
    stability = w * guard
    if not circles:
        w[k == 1] = 0.0
    A = v.J[order, :3].copy()
    B = v.J[order][:, np.array(columns, dtype=int) + 3]
    y = v.px[order, 1]

    def reduce(x):
        return np.add.reduceat(x, start, axis=0)

    move = np.zeros_like(y)
    for _ in range(iters):
        weights = w / np.hypot(1.0, (y - move) / 1.75)
        D = A * (weights + stability)[:, None]
        local = reduce(D[:, :, None] * A[:, None, :]) + np.diag([0.001, 0.001, 0.005])
        rhs = reduce(A * (weights * y)[:, None])
        inverse = np.linalg.inv(local)
        q = inverse @ rhs[:, :, None]
        if len(columns):
            cross = np.stack([reduce(B * D[:, i, None]) for i in range(3)], axis=1)
            schur = inverse @ cross
            H = (
                B.T @ (B * (weights + stability)[:, None])
                - np.einsum("ijk,ijl->kl", cross, schur, optimize=True)
                + np.eye(len(columns)) * ridge
            )
            g = B.T @ (weights * y) - np.einsum("ijk,ij->k", cross, q[:, :, 0])
            R = np.linalg.cholesky(H).T
            solution = lsq_linear(R, np.linalg.solve(R.T, g), bounds=(-1.0, 1.0), method="bvls")
            require(solution.success, "camera diagnostic solve")
            beta = solution.x
            q = q[:, :, 0] - schur @ beta
        else:
            q = q[:, :, 0]
            beta = np.empty(0)
        move = np.einsum("ij,ij->i", A, q[group]) + B @ beta
    step = np.zeros(29)
    step[columns] = beta
    order = np.argsort(order)
    return move[order], step, q[group[order]], (reduce(w) > 0)[group[order]]


def screen(a, name, *, per_programme=False, **kwargs):
    keys = np.rec.fromarrays([a.mount, a.pg if per_programme else np.zeros(len(a), int)], names="mount,group")
    shift = np.zeros(len(a))
    local = np.zeros((len(a), 3))
    active = np.zeros(len(a), bool)
    heads = {}
    for key in np.unique(keys):
        ix = np.flatnonzero(keys == key)
        m, b, u, support = fit_response(a[ix], modes()[name], **kwargs)
        shift[ix], local[ix], active[ix] = m, u, support
        for pg in np.unique(a.pg[ix]):
            heads[pg, key.mount] = b
    return shift, heads, local, active


def perturbed(c, frames, step, rig):
    """Copy the exact spline support for each probe, applying its own local PTZ offset.

    This diagnostic can change the offset between nonconsecutive samples.
    Never export this as a continuous shot.
    """
    from dataclasses import replace

    ix, first, inv = np.unique(frames, return_index=True, return_inverse=True)
    require(np.allclose(step, step[first][inv]), "inconsistent per-exposure diagnostic")
    x = (c.time[ix] - c.first) / c.dt
    margin = 2 + int(np.ceil(abs(rig[37]) * 0.5 / c.dt))
    width = 2 * margin + 2
    knots = np.floor(x).astype(int) - margin
    idx = knots[:, None] + np.arange(width)
    ctrl = c.ctrl[idx.clip(0, len(c.ctrl) - 1)] + step[first, None, :] * 0.001
    t = c.dt * (x - knots + np.arange(len(ix)) * width)
    return replace(c, ctrl=ctrl.reshape(-1, 3), rig=rig, pts=c.pts[ix], time=t, first=0.0), inv


def exact(c, f, scale, v, step, head, linear):
    from ..session import ptz_bundle as ba

    cam = ba.mount(c.rig, head * ba.head_scales(scale))
    offsets = step.copy()
    _, r, order = np.unique(v.frame, return_index=True, return_inverse=True)
    go = np.argsort(order)
    start = np.flatnonzero(np.r_[True, np.diff(order[go]) != 0])

    def reduce(x):
        return np.add.reduceat(x[go], start, axis=0)

    def project(offsets, rig):
        q, fr = perturbed(c, v.frame, offsets, rig)
        proj = q.project(f.core, fr, v.xyz)
        require(not proj["status"].any(), "nonlinear projection failed")
        return q, fr, np.einsum("ij,ij->i", proj["uv"] - v.uv, v.n)

    require(np.max(abs(project(offsets * 0, c.rig)[2])) < 0.001, "different shutter trajectory")
    # Re-centre the chosen step on its predicted pixel displacements. No new image data in this step.
    A = v.J[:, :3]
    B = reduce(A[:, :, None] * A[:, None, :]) + np.diag([0.001, 0.001, 0.005])
    for _ in range(2):
        move = project(offsets, cam)[2]
        offsets += np.linalg.solve(B, reduce(A * (linear - move)[:, None])[:, :, None])[order, :, 0]
    q, fr, move = project(offsets, cam)
    e = v.px[:, 1] - move
    ice = v.kind <= 1
    xyz, _ = on_ice(f.core, q, fr[ice], v.uv[ice] + v.n[ice] * v.px[ice, 1, None])
    cm = np.zeros(len(v))
    cm[ice] = np.einsum("ij,ij->i", xyz - v.xyz[ice, :2], v.nxy[ice]) * scale * 100
    ring = v.ring[ice] >= 0
    if ring.any():
        params = {p["label"]: p["parameters"][:4] for p in f.paths.values() if p["kind"] == 1}
        p = np.asarray([params[h] for h in v.label[v.ring >= 0]])
        cm[v.ring >= 0] = (np.linalg.norm(xyz[ring] - p[:, :2], axis=1) - p[:, 3]) * scale * 100.0
    require(np.isfinite(cm).all() and np.isfinite(e).all(), "invalid new ray")
    return cm, e, offsets


def physical(ctx, job, root, workers):
    from ..session.ptz_parallax import CAMERA

    a = samples(root)
    tests = {key: dict(name=key) for key in modes()}
    tests.update(
        separate=dict(name="combined", per_programme=True),
        relaxed=dict(name="combined", guard=0.01, ridge=30.0),
        with_circles=dict(name="combined", circles=True),
    )
    experiments = {}
    heads = []
    for key, cfg in tests.items():
        y, beta, u, active = screen(a, **cfg)
        for (pg, m), b in sorted(beta.items()):
            heads.append(dict(model=key, programme=pg, mount=m, **dict(zip(CAMERA, b))))
        experiments[key] = (y, beta, u)
        print("camera trial", key, flush=True)
    csv_file(root / "heads.csv", heads)

    def one(pg, k, m, w, f, c, ii):
        v = a[ii]
        records = {}
        for name, (y, beta, u) in experiments.items():
            records[name] = exact(c, f, w["metres"], v, u[ii], beta[pg, m], y[ii])
        return ii, records

    jobs = []
    with ThreadPoolExecutor(workers) as pool:
        for pg, k, m, primary, w, f, c, sha in cv.items(ctx, job):
            ii = np.flatnonzero((a.pg == pg) & (a.shot == k))
            if len(ii):
                jobs.append(pool.submit(one, pg, k, m, w, f, c, ii))
        result = {name: np.full((len(a), 5), np.nan) for name in tests}
        for task in jobs:
            ii, rec = task.result()
            for name, (cm, e, u) in rec.items():
                result[name][ii] = np.column_stack((cm, e, u))
    require(all(np.isfinite(v).all() for v in result.values()), "incomplete camera trial")
    save_arrays(root / "trials.npz", **result, rays=digest(root / "rays.json"))
    save_json(
        root / "models.json",
        dict(tests=tests, sha256=digest(root / "trials.npz"), heads=digest(root / "heads.csv")),
    )


def rotational_response(a, values, radius, sight, *, labels=None):
    """Diameter error = intercept_cm + true diameter (m) * sight_change_pct * cos²(theta)."""
    if labels is None:
        ring, normal = a.ring, a.nxy
    else:
        ring = a.label
        theta = a.sector * (2 * np.pi / cv.ANGLES)
        normal = np.c_[np.cos(theta), np.sin(theta)]
    packets = defaultdict(dict)
    for j in np.flatnonzero(np.isin(ring, [1, 2])):
        packets[a.pg[j], a.shot[j], a.mount[j], a.pts[j], ring[j]][a.sector[j]] = j
    records = []
    half = cv.ANGLES // 2
    for (pg, k, m, t, h), sector in sorted(packets.items()):
        left = [s for s in sector if s + half in sector]
        if len(left) < 5:
            continue
        ix = np.array([sector[s] for s in left])
        other = np.array([sector[s + half] for s in left])
        cosine = (np.sum(sight[ix] * normal[ix], axis=1)) ** 2
        y = values[ix] + values[other]
        valid = np.isfinite(y).all(1)
        if valid.sum() < 5 or np.ptp(cosine[valid]) < 0.2:
            continue
        cosine = cosine[valid]
        A = np.c_[np.ones(len(cosine)), 2 * radius[h] * cosine]
        r = dict(
            programme=pg,
            shot=k,
            mount=m,
            pts=int(t),
            label=a.label[ix[0]] if labels is None else labels[h],
            pairs=len(cosine),
            span=float(np.ptp(cosine)),
        )
        for col, v in enumerate(y[valid].T):
            b, e = cv.robust_fit(A, v)
            r[col] = dict(transverse_cm=b[0], sight_pct=b[1], residual_cm=np.median(abs(e)))
        records.append(r)
    return records


def parallel(a, values, lanes, radius):
    """Same exposure, neighbouring stations and diameters within 45 degrees of the lane normal."""
    groups = defaultdict(list)
    for i in np.flatnonzero((a.ring == 1) | np.isin(a.label, lanes)):
        groups[a.pg[i], a.shot[i], a.mount[i], a.pts[i]].append(i)
    output = []
    for (pg, k, m, t), ix in sorted(groups.items()):
        v = a[ix]
        ix = np.asarray(ix)
        near = abs(v.offset[:, 0]) <= 2.0
        lo, hi = [ix[near & (v.label == h)] for h in lanes]
        if not len(lo) or not len(hi):
            continue
        left, right = np.nonzero(abs(a.offset[lo, 0, None] - a.offset[hi, 0]) < 0.5)
        if not len(left):
            continue
        normal = np.median(a.nxy[lo], axis=0)
        require(normal[1] > 0.95 and np.all(a.nxy[hi, 1] > 0.95), "expected adjacent longitudinal stripes")
        width = np.median(a.offset[hi[right], 1] - a.offset[lo[left], 1])
        require(width > 0, "supply lower then upper stripe")
        ends = {a.sector[i]: i for i in ix[v.ring == 1]}
        half = cv.ANGLES // 2
        first = [s for s, j in ends.items() if s + half in ends and abs(a.nxy[j, 1]) >= np.sqrt(0.5) - 1.0e-10]
        if not first:
            continue
        d = values[[ends[s] for s in first]] + values[[ends[s + half] for s in first]]
        gap = np.median(values[hi[right]] - values[lo[left]], axis=0)
        row = dict(
            programme=pg, shot=k, mount=m, pts=int(t), pairs=len(first), line_pairs=len(left), spacing_m=width
        )
        for col, r in enumerate(np.median(d, axis=0)):
            row[col] = dict(diameter_cm=r, lane_cm=gap[col], scaled_cm=r - gap[col] * 2 * radius / width)
        output.append(row)
    return output


def diagnostics(root, lanes):
    a = samples(root)
    src = root / "trials.npz"
    model = read(root / "models.json")
    require(model["sha256"] == digest(src) and model["heads"] == digest(root / "heads.csv"), "changed scale trial")
    tests = arrays(src)
    require(str(tests.pop("rays")) == digest(root / "rays.json"), "changed calibration rays")
    tests = dict(
        base=np.c_[a.cm, a.px[:, 1]],
        dark=np.c_[a.alt_cm[:, 0], a.px[:, 0]],
        light=np.c_[a.alt_cm[:, 2], a.px[:, 2]],
        peak=np.c_[a.alt_cm[:, 3], a.px[:, 3]],
        **tests,
    )
    labels = read(root.parent / "circles" / "inputs.json")["labels"]
    idx = pairs(a, False) + pairs(a, True)
    values = np.stack([v[:, 0] for v in tests.values()], axis=1)
    differences = paired_differences(idx, values)
    table = []
    directional = []
    for j, (key, v) in enumerate(tests.items()):
        row = dict(model=key)
        for h, label in enumerate(labels[:3]):
            results = []
            for pg, i, s, n, m, diff in differences:
                if h == i:
                    results.append(diff[j])
                    directional.append(
                        dict(
                            model=key,
                            programme=pg,
                            label=label,
                            degrees=s * 360.0 / cv.ANGLES,
                            main_frames=n,
                            end_frames=m,
                            delta_cm=diff[j],
                        )
                    )
            if results:
                row[label + "_cm"] = np.median(results)
                row[label + "_positive"] = int((np.array(results) > 0).sum())
        for name, mask in [(label, a.ring == i) for i, label in enumerate(labels)] + [
            ("lines", a.kind == 0),
            ("boards", a.kind == 2),
            ("print", a.kind == 3),
        ]:
            if mask.any():
                row[name + "_p95"] = np.nanpercentile(abs(v[mask, 1]), 95)
        table.append(row)
    csv_file(root / "comparison.csv", table)
    csv_file(root / "direction.csv", directional)
    sight = np.zeros((len(a), 2))
    for name in read(root / "rays.json"):
        pg, k = name.split("/")
        ii = (a.pg == pg) & (a.shot == k[:-4])
        if not ii.any():
            continue
        with np.load(root / name.replace(".npz", "_rays.npz")) as z:
            vector = z["params"][1, :2] - z["rig"][15:17]
            sight[ii] = vector / np.linalg.norm(vector)
            radius = z["params"][:, 3] * z["metres"]
    records = rotational_response(a, values, radius, sight)
    matched = parallel(a, values, lanes, radius[1])
    require(matched and records, "no same-frame diameter support")
    for filename, data in [("orientation", records), ("parallel", matched)]:
        entries = []
        for row in data:
            base = {k: v for k, v in row.items() if isinstance(k, str)}
            for i, key in enumerate(tests):
                entries.append(dict(**base, model=key, **row[i]))
        csv_file(root / (filename + ".csv"), entries)
    return a, labels, table, records, matched


def gallery(ctx, job, root, a, labels, records, matched):
    import cv2
    from .ptz_arc_report import pictures
    from fractions import Fraction

    grouped = defaultdict(list)
    for r in records:
        if r["label"] == labels[1] and r["mount"] in ("main", "end"):
            grouped[r["programme"], r["mount"]].append(r)
    parallel_frames = {(r["programme"], r["pts"]) for r in matched}
    selected = {}
    for (pg, m), items in grouped.items():
        best = max(items, key=lambda r: ((pg, r["pts"]) in parallel_frames, r["span"] * np.sqrt(r["pairs"])))
        selected[pg, best["shot"]] = best
    photos = []
    for pg, k, m, primary, w, f, c, source in cv.items(ctx, job):
        if (pg, k) not in selected:
            continue
        ref = selected[pg, k]
        t = ref["pts"]
        i, pic = next(pictures(w, c.pts, c.pts == t))
        stem = f"anchor_{len(photos):02d}"
        require(cv2.imwrite(str(root / (stem + "_raw.png")), pic), "scale source")
        v = a[(a.pg == pg) & (a.shot == k) & (a.pts == t)]
        for r in v:
            u = tuple(np.rint(r.uv).astype(int))
            b = tuple(np.rint(r.uv + r.n * r.px[1]).astype(int))
            colour = [(0, 135, 215), (180, 93, 0), (120, 79, 125), (120, 79, 125)][r.kind]
            cv2.line(pic, u, b, (70, 60, 55), 1, cv2.LINE_AA)
            cv2.circle(pic, u, 3, colour, 1, cv2.LINE_AA)
            cv2.circle(pic, b, 1, (12, 22, 25), -1, cv2.LINE_AA)
        require(cv2.imwrite(str(root / (stem + "_measured.png")), pic), "scale display")
        s = float(Fraction(*w["tb"]) * t)
        photos.append(
            dict(
                stem=stem,
                programme=pg,
                shot=k,
                mount=m,
                pts=t,
                time=f"{int(s//60):02d}:{s%60:06.3f}",
                pairs=ref["pairs"],
                sight_pct=ref[0]["sight_pct"],
            )
        )
    csv_file(root / "photos.csv", photos)
    return photos


def publish(root, lanes, diag, photos):
    from html import escape

    a, labels, table, records, matched = diag

    def tab(headers, rows):
        tr = lambda v: "<tr>" + "".join("<td>" + escape(str(x)) + "</td>" for x in v) + "</tr>"
        return '<div class="view"><table>' + tr(headers) + "".join(map(tr, rows)) + "</table></div>"

    names = [
        "已有相机",
        "35% 亮度",
        "65% 亮度",
        "梯度峰",
        "仅 PTZ",
        "畸变",
        "入瞳",
        "机位与转轴",
        "主点与宽高比",
        "光学参数",
        "全部机头",
        "各节目单独估计",
        "放松先验",
        "加入圆弧读数",
    ]
    comparison = []
    summary = []
    for i, r in enumerate(table):
        comparison.append(
            [
                names[i],
                *[f"{r[h+'_cm']:+.2f}" for h in labels[:3]],
                *[f"{r[h+'_p95']:.2f}" for h in ("lines", "boards", "print", *labels[:3])],
            ]
        )
        for m in ("main", "end"):
            for h in labels[1:3]:
                rows = [s for s in records if s["mount"] == m and s["label"] == h]
                if not rows:
                    continue
                v = np.array([s[i]["sight_pct"] for s in rows])
                summary.append(
                    dict(
                        model=r["model"],
                        mount=m,
                        label=h,
                        frames=len(v),
                        programmes=len({s["programme"] for s in rows}),
                        negative=int((v < 0).sum()),
                        sight_pct=np.median(v),
                    )
                )
    csv_file(root / "orientation_summary.csv", summary)
    gaps = []
    for m, title in (("main", "主机"), ("end", "端机")):
        for i in (0, 10, 13):
            v = [r for r in matched if r["mount"] == m]
            if v:
                gaps.append(
                    [
                        title,
                        names[i],
                        len(v),
                        *[
                            f"{np.median([r[i][h] for r in v]):+.2f}"
                            for h in ("lane_cm", "diameter_cm", "scaled_cm")
                        ],
                    ]
                )
    slopes = [
        [r["mount"], r["label"], r["frames"], r["programmes"], r["negative"], f"{r['sight_pct']:+.2f}"]
        for r in summary
        if r["model"] == "base"
    ]
    options = "".join(
        f'<option value="{r["stem"]}">{escape(r["programme"])}　{r["mount"]}　{r["shot"]}　{r["time"]}　PTS {r["pts"]}</option>'
        for r in photos
    )
    names_csv = {
        "comparison": "分模型",
        "direction": "分节目方向",
        "orientation": "逐曝光方向性",
        "orientation_summary": "分机位",
        "parallel": "同曝光线距",
        "heads": "机头试算",
        "photos": "画面索引",
    }
    links = "".join(f'<a href="{k}.csv">{s}</a>　' for k, s in names_csv.items())
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>圈边、尺度与机位</title><style>body{{background:#111b24;color:#e6ecec;max-width:1180px;margin:2em auto;padding:0 18px;font:16px/1.6 system-ui}}a,small{{color:#76dcca}}
h1,h2{{font-weight:550;line-height:1.25}}p{{color:#c2cfda}}button,select{{font:inherit;background:#1f3442;color:white;border:1px solid #72929f;padding:6px;max-width:100%;margin-bottom:6px}}
.view{{overflow:auto}}img{{width:100%;cursor:zoom-in}}img.big{{width:1920px;cursor:zoom-out}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}td{{text-align:right;padding:6px 11px;border-bottom:1px solid #344654}}td:first-child{{text-align:left}}tr:first-child{{background:#243645}}tr:hover{{color:#85e3d6}}</style>
<small>共同场地　/　原片采样与相机试算</small>
<h1>{escape(labels[0])} 与 {escape(labels[1].split(':')[0])} 的尺度差异</h1>
<p>橙圈表示直线投影，蓝圈表示圆弧投影，紫圈表示已有围挡和广告约束。黑点为对应读数。优先展示同帧有两条冰线、对径覆盖较宽的曝光。点击图像查看原始分辨率。</p>
<select id="pick">{options}</select> <button id="toggle">切换原画</button><div class="view"><img id="photo" alt="原片与同帧测量"></div>
<h2>同一帧里，直径是否沿视线缩短</h2>
<p>对径方向至少五组，方向余弦平方的跨度至少 0.2。以机位支点至靶心的地面方向为视线，每帧拟合一个公共直径偏移和一个随方向变化的比例。负值表示沿视线量得更短。比例是由该帧可见方向估计的斜率，某些帧只看到一部分弧。</p>
{tab(["机位","轮廓","曝光","节目","负值曝光","中位数 %"],slopes)}
<h2>原片取边与相机响应</h2>
<p>前三列是端机减主机的反投差，单位为厘米。争球线比较半径，靶圈比较直径。后六列为相同读数的法向绝对偏差 P95，单位为像素。各机位至少两次曝光才比较同一节目和方向。亮度比例按由暗到亮计，中外圈极性相反。</p>
{tab(["试算","径向差","外圈差","中圈差","直线","围挡","广告","争球线","外圈","中圈"],comparison)}
<p>相机试算均允许局部 PTZ。除最后一行外，校准用直线、围挡和广告，圆弧只提供投影位移的保护项。对各节目原有机头施加同机位共享的参数增量，另比较每节目独立估计。回到实际滚动快门模型重投观测射线。局部 PTZ 仅用于识别相机响应，不写入连续轨迹。</p>
<h2>同一帧的邻线和圈径</h2>
<p>在靶心前后两米内取两条纵线，站位相差小于半米。用与线法线相差不超过 45° 的外圈对径。每帧用线距偏差按标称直径和线距之比折算，再从圈径偏差中扣除。分别报告每列的中位数，单位为厘米。</p>
{tab(["机位","试算","曝光","线距差","外圈差","扣除后"],gaps)}
<p>{links}</p><script>const pick=document.getElementById('pick'),im=document.getElementById('photo'),btn=document.getElementById('toggle')
let raw=false
function show(){{im.src=pick.value+(raw?'_raw.png':'_measured.png')
btn.textContent=raw?'查看测量':'切换原画'}}
btn.onclick=()=>{{raw=!raw
show()}}
im.onclick=()=>im.classList.toggle('big')
pick.onchange=show
if(pick.value)show()</script></html>"""
    (root / "index.html").write_text(page, encoding="utf8")
    files = [root / (name + ".csv") for name in names_csv]
    files.extend(
        root / name
        for name in ("index.html", "inputs.json", "models.json", "rays.json", "sources.json", "trials.npz")
    )
    files.extend(root / (r["stem"] + suffix) for r in photos for suffix in ("_raw.png", "_measured.png"))
    save_json(
        root / "result.json",
        dict(
            lanes=list(lanes),
            labels=labels,
            programmes=len(set(a.pg)),
            shots=len(read(root / "rays.json")),
            counts=np.bincount(a.kind).tolist(),
            photos=len(photos),
            hashes={p.name: digest(p) for p in sorted(files)},
        ),
    )


def band_pairs(a):
    """Only complete four-edge measurements. Keep temporal and angular support fixed."""
    half = cv.ANGLES // 2
    fields = [f"{part}_{q}_cm" for part in ("diameter", "width") for q in ("35", "50", "65", "peak")]
    frames = []
    groups = defaultdict(lambda: defaultdict(list))
    for (pg, k, t, m), v in cv.grouped(a[np.isin(a.ring, [1, 2])], "pg", "shot", "pts", "mount"):
        edges = {(h, s): x for h, s, x in zip(v.ring, v.sector, v.alt_cm)}
        for i in range(half):
            if not all((h, s) in edges for h in (1, 2) for s in (i, i + half)):
                continue
            outer = edges[1, i] + edges[1, i + half]
            middle = edges[2, i] + edges[2, i + half]
            vals = np.r_[outer + middle, outer - middle] / 2
            if np.isfinite(vals).all():
                degrees = i * 360.0 / cv.ANGLES
                groups[pg, degrees][m].append(vals)
                frames.append(
                    dict(programme=pg, shot=k, mount=m, pts=t, degrees=degrees, **dict(zip(fields, vals)))
                )
    contrasts = []
    for (pg, degrees), views in sorted(groups.items()):
        x, y = views["main"], views["end"]
        if min(len(x), len(y)) >= 2:
            diff = np.median(y, axis=0) - np.median(x, axis=0)
            contrasts.append(
                dict(programme=pg, degrees=degrees, main=len(x), end=len(y), **dict(zip(fields, diff)))
            )
    return frames, contrasts


def neighbouring_houses(root, records):
    """Use the same cameras and units. Separate co-visible from independently observable diameters."""
    parent = root.parent / "circles"
    if not (parent / "controls.csv").exists():
        return []
    base = {(r["programme"], r["shot"], r["pts"], r["label"].split(":")[-1]): r[0]["sight_pct"] for r in records}
    src = read(parent / "sources.json")
    result = []
    for sub, sha in sorted({(r["folder"], r["result_sha256"]) for r in cv.rows(parent / "controls.csv")}):
        folder = parent / sub
        require(
            folder.resolve().is_relative_to(parent.resolve()) and digest(folder / "result.json") == sha,
            "changed control group",
        )
        paths = read(folder / "inputs.json")["labels"]
        source = read(folder / "sources.json")
        metres = read(folder / "scale.json")["metres"]
        a = cv.observations(folder)
        a = a[a.clean & a.stable & np.isin(a.label, [1, 2])]
        for (pg, k), v in cv.grouped(a, "pg", "shot"):
            name = f"{pg}/{k}.npz"
            if name not in src or not (root / pg / (k + "_rays.npz")).exists():
                continue
            require(
                source[name]["camera"] == src[name]["camera"] and source[name]["source"] == src[name]["source"],
                "different control camera",
            )
            with np.load(root / pg / (k + "_rays.npz")) as z, np.load(folder / name) as q:
                if "rig" not in z:
                    continue
                p = q["params"]
                ray = p[1, :2] - z["rig"][15:17]
            sight = np.broadcast_to(ray / np.linalg.norm(ray), (len(v), 2))
            for r in rotational_response(v, np.c_[v.cm, v.peak], p[:, 3] * metres, sight, labels=paths):
                ref = base.get((pg, k, r["pts"], r["label"].split(":")[-1]))
                result.append(
                    dict(
                        programme=pg,
                        shot=k,
                        mount=r["mount"],
                        pts=r["pts"],
                        label=r["label"],
                        pairs=r["pairs"],
                        sight_pct=r[0]["sight_pct"],
                        peak_pct=r[1]["sight_pct"],
                        target_same_pts_pct=ref,
                    )
                )
    return result


def neighbouring_lines(a, degrees, distance, values):
    """Match a circle normal to the exact same stripe station on both installations."""
    fields = ("pg", "shot", "pts", "kind", "ring")
    data = np.rec.fromarrays([*(a[k] for k in fields), np.arange(len(a))], names=[*fields, "idx"])
    groups = defaultdict(lambda: defaultdict(list))
    for (pg, _, _), v in cv.grouped(data, "pg", "shot", "pts"):
        rays = v.idx[np.isin(v.ring, [0, 1, 2])]
        lines = v.idx[v.kind == 0]
        if not len(rays) or not len(lines):
            continue
        m = a.mount[rays[0]]
        if m not in ("main", "end"):
            continue
        dot = a.nxy[rays] @ a.nxy[lines].T
        d = np.linalg.norm(a.offset[rays, None] - a.offset[lines], axis=2)
        for i, j in zip(*np.nonzero((d <= distance) & (abs(dot) >= np.cos(np.deg2rad(degrees))))):
            u, t = rays[i], lines[j]
            match = (pg, a.label[u], a.sector[u], a.label[t])
            station = tuple(np.rint(1000 * a.offset[t]).astype(int))
            groups[match, station][m].append((u, t, np.sign(dot[i, j])))
    parts = defaultdict(list)
    for (k, _), views in groups.items():
        if min(len(views["main"]), len(views["end"])) < 2:
            continue
        scores = []
        for m in ("main", "end"):
            u, t, sign = map(np.asarray, zip(*views[m]))
            arc = values[u]
            line = values[t] * sign[:, None]
            scores.append(np.median(np.stack([arc, line, arc - line], axis=1), axis=0))
        parts[k].append(scores[1] - scores[0])
    return {k: (len(x), np.median(x, axis=0)) for k, x in parts.items() if len(x) >= 3}


def line_contrasts(root, a):
    path = root / "trials.npz"
    require(read(root / "models.json")["sha256"] == digest(path), "changed camera trial")
    with np.load(path) as z:
        require(str(z["rays"]) == digest(root / "rays.json"), "changed trial addresses")
        values = np.c_[a.cm, z["combined"][:, 0]]
    rows = []
    for metres in (2.0, 4.0):
        for (pg, arc, sector, line), (n, v) in sorted(neighbouring_lines(a, 15.0, metres, values).items()):
            for j, model in enumerate(("base", "combined")):
                rows.append(
                    dict(
                        programme=pg,
                        arc=arc,
                        degrees=sector * 360.0 / cv.ANGLES,
                        line=line,
                        max_distance_m=metres,
                        stations=n,
                        model=model,
                        arc_cm=v[0, j],
                        line_cm=v[1, j],
                        relative_cm=v[2, j],
                    )
                )
    return rows


def band_check(root, a, records):
    """Supplementary tests on frozen detections, not used to weight the cameras."""
    out = root / "band"
    out.mkdir(exist_ok=True)
    frames, contrasts = band_pairs(a)
    reports = {
        "frames": frames,
        "pairs": contrasts,
        "controls": neighbouring_houses(root, records),
        "lines": line_contrasts(root, a),
    }
    for name, rows in reports.items():
        csv_file(out / (name + ".csv"), rows)
    save_json(
        out / "result.json",
        dict(
            parent=digest(root / "result.json"), hashes={k + ".csv": digest(out / (k + ".csv")) for k in reports}
        ),
    )


def run(ctx, args):
    job = Path(args.spec).parent / ctx[3]["job"]
    root = scan(ctx, job, args.workers)
    responses(ctx, job, args.workers)
    physical(ctx, job, root, args.workers)
    diag = diagnostics(root, args.lane_pair)
    photos = gallery(ctx, job, root, *diag[:2], *diag[3:])
    publish(root, args.lane_pair, diag, photos)
    band_check(root, diag[0], diag[3])


def transfer(parent, out, job):
    """Apply only the fitted circles to all other programmes, retaining the original sampling normals."""
    from .ptz_inputs import cameras, plan
    from .ptz_geometry import field
    from .ptz_report import summary

    root = parent / "scale"
    survey = parent / "circles"
    sources = read(survey / "sources.json")
    info = read(out / "candidate.json")
    require(
        read(survey / "inputs.json")["job"] == digest(job)
        and read(out / "inputs.json")["scale"] == digest(root / "result.json"),
        "different transfer inputs",
    )
    require(digest(out / "candidate.npz") == info["sha256"], "changed parameter export")
    names = info["circle_labels"]
    delta = np.asarray(info["circle_cm"])
    require(names == read(root / "result.json")["labels"] and delta.shape == (7,), "unexpected transfer controls")
    a = samples(root)
    a = a[(a.kind == 1) & ~a.primary]
    scores = np.full((len(a), 2), np.nan)
    for w in plan(job):
        pg, k = w["programme"], w["shot"]
        ix = np.flatnonzero((a.pg == pg) & (a.shot == k))
        if not len(ix):
            continue
        v = a[ix]
        meta = sources[f"{pg}/{k}.npz"]
        require(
            meta["camera"] == w["camera_sha256"]
            and meta["source"] == w["source_sha256"]
            and digest(w["camera"]) == meta["camera"],
            "different transfer camera",
        )
        c = cameras(w)[0]
        f = field(w)
        f.core.motion_projection_threads = 2
        require(np.array_equal(v.pts, c.pts[v.frame]), "different transfer timestamps")
        require(np.isin(v.ring, np.arange(len(names))).all(), "unknown ring in transfer")
        params = cv.layout(f, names)[v.ring]
        start = params[:, :3].copy()
        start[:, :2] += params[:, 3, None] * v.nxy
        require(np.allclose(start, v.xyz, rtol=0, atol=1e-9), "different initial markings")
        xy = np.where((v.ring == 0)[:, None], delta[:2], delta[3:5])
        radius = np.choose(v.ring, [delta[2], delta[5], delta[6], 0.0])
        moved = start.copy()
        moved[:, :2] += (xy + radius[:, None] * v.nxy) / (100 * w["metres"])
        for j, xyz in enumerate((start, moved)):
            proj = c.project(f.core, v.frame, xyz)
            require(not proj["status"].any(), "invalid transfer projection")
            dn = np.einsum("ij,ij->i", proj["uv"] - v.uv, v.n)
            if j == 0:
                require(np.max(abs(dn)) < 0.001, "different original transfer projection")
            scores[ix, j] = v.px[:, 1] - dn
    require(np.isfinite(scores).all(), "missing transfer results")
    table = []
    for pg in [*sorted(set(a.pg)), "all"]:
        for mount in [*sorted(set(a.mount)), "all"]:
            for label in names:
                sel = (a.label == label) & ((pg == "all") | (a.pg == pg)) & ((mount == "all") | (a.mount == mount))
                if not sel.any():
                    continue
                u = abs(scores[sel])
                for j, name in enumerate(("prior", "field")):
                    table.append(dict(programme=pg, mount=mount, label=label, variant=name, **summary(u[:, j])))
    dest = out / "transfer"
    dest.mkdir(exist_ok=True)
    csv_file(dest / "fixed_camera.csv", table)
    save_arrays(dest / "scores.npz", pg=a.pg, shot=a.shot, pts=a.pts, idx=a.idx, label=a.label, errors=scores)
    save_json(
        dest / "result.json",
        dict(
            candidate=digest(out / "candidate.json"),
            scale=digest(root / "result.json"),
            programmes=len(set(a.pg)),
            points=len(a),
            hashes={k: digest(dest / k) for k in ("fixed_camera.csv", "scores.npz")},
        ),
    )
    return table


def compare_candidate(ctx):
    """Revisit the exact original scan addresses using the continuous candidate cameras only."""
    from .ptz_ice_marks import camera

    tasks, groups, _, spec, *_, parent, out = ctx
    support = read(parent / "scale" / "result.json")
    labels = support["labels"]
    a = samples(parent / "scale")
    a = a[a.primary & (a.kind <= 1)]
    value = np.full(len(a), np.nan)
    sight = np.zeros_like(a.nxy)
    for pg, k in groups:
        ix = np.flatnonzero((a.pg == pg) & (a.shot == k))
        if not len(ix):
            continue
        v = a[ix]
        f, c = camera(tasks[pg], k, out, spec)
        require(np.array_equal(c.pts[v.frame], v.pts), "different comparison clock")
        metres = tasks[pg]["metres"]
        points, _ = on_ice(f.core, c, v.frame, v.uv + v.n * v.px[:, 1, None])
        params = cv.layout(f, labels)
        # Hold the reference diameter and direction fixed. Otherwise prior scores
        # would change across candidates when a pivot or radius moves.
        with np.load(parent / "scale" / pg / (k + "_rays.npz")) as raw:
            radius = raw["params"][:, 3] * raw["metres"]
            ray = raw["params"][1, :2] - raw["rig"][15:17]
        sight[ix] = ray / np.linalg.norm(ray)
        for label in np.unique(v.label):
            take = v.label == label
            if label in labels:
                x, y, _, r = params[labels.index(label)]
                delta = np.linalg.norm(points[take] - [x, y], axis=1) - r
            else:
                line = next(p for p in f.paths.values() if p["label"] == label)
                origin, end = np.asarray(line["parameters"][:6]).reshape(2, 3)[:, :2]
                n = (end - origin)[::-1] * [1, -1]
                n *= np.sign(n @ v.nxy[take][0]) / np.linalg.norm(n)
                delta = (points[take] - origin) @ n
            value[ix[take]] = delta * metres * 100
    require(np.isfinite(value).all(), "invalid candidate ray")
    measurements = np.c_[a.cm, value]
    pair = pairs(a, False) + pairs(a, True)
    d = paired_differences(pair, measurements)
    rows = [
        dict(
            programme=pg,
            label=labels[i],
            degrees=s * 360.0 / cv.ANGLES,
            main=n,
            end=m,
            prior_cm=diff[0],
            joint_cm=diff[1],
        )
        for pg, i, s, n, m, diff in d
    ]
    csv_file(out / "paired.csv", rows)
    for key, results in [
        ("orientation", rotational_response(a, measurements, radius, sight)),
        ("parallel", parallel(a, measurements, support["lanes"], radius[1])),
    ]:
        csv_file(
            out / (key + ".csv"),
            [
                dict(**{h: y for h, y in r.items() if isinstance(h, str)}, variant=v, **r[j])
                for r in results
                for j, v in enumerate(("prior", "joint"))
            ],
        )
    result = []
    for pg in [*tasks, "all"]:
        for label in labels[:3]:
            rec = [r for r in rows if (pg == "all" or r["programme"] == pg) and r["label"] == label]
            if rec:
                result.append(
                    dict(
                        programme=pg,
                        label=label,
                        n=len(rec),
                        **{v: float(np.median([abs(r[v + "_cm"]) for r in rec])) for v in ("prior", "joint")},
                    )
                )
    csv_file(out / "paired_summary.csv", result)
    return result
