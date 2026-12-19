"""Compare visible sectors and concentric spacing using native exposures from multiple installations."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ptz_ice_marks as marks, ptz_quality as pq, ptz_shift as sr
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import cameras, digest, frames, plan, read, require
from .ptz_parallax import rows
from .ptz_pixels import people
from .ptz_profiles import footprint, strips
from .ptz_replay import arrays
from .ptz_report import csv_file, summary
from ..session.ptz_experiment import save_arrays

ANGLES = 120
STRIDE = 12


def layout(f, labels):
    table = {p["label"]: p for p in f.paths.values()}
    require(all(h in table and table[h]["kind"] == 1 for h in labels), "expected circular ice markings")
    require(
        all(h.endswith((":centreline", ":inner", ":middle", ":outer", ":center")) for h in labels),
        "unknown circular paint role",
    )
    return np.array([table[h]["parameters"][:4] for h in labels])


def circle_grid(f, c, params, scale, *, stride=STRIDE, clock=None):
    """Positive normal always points out of the circle, including on its far side."""
    t = np.arange(ANGLES) * 2.0 * np.pi / ANGLES
    radial = np.c_[np.cos(t), np.sin(t)]
    xyz = params[:, None, :3] + params[:, None, 3:4] * np.c_[radial, np.zeros(len(t))]
    require(stride > 0, "positive circle sample stride")
    if clock is None:
        clock = np.arange(0, len(c.pts), stride)
    frame = np.repeat(clock, ANGLES * len(params))
    sector = np.tile(np.arange(ANGLES), len(clock) * len(params))
    label = np.tile(np.repeat(np.arange(len(params)), ANGLES), len(clock))
    q = c.project(f.core, frame, np.tile(xyz.reshape(-1, 3), (len(clock), 1)), jac=True)
    uv = q["uv"]
    valid = (q["status"] == 0) & ((uv > 4) & (uv < [1916, 1076])).all(1)
    frame, sector, label, uv = (v[valid] for v in (frame, sector, label, uv))
    J = q["jacobian_xyz"][valid] / (scale * 100)
    r = radial[sector]
    tangent = np.einsum("nij,nj->ni", J[:, :, :2], r[:, ::-1] * [-1, 1])
    norm = tangent[:, ::-1] * [1, -1]
    norm /= np.maximum(1.0e-9, np.linalg.norm(norm, axis=1)[:, None])
    g = np.einsum("ni,nij->nj", norm, J)
    outward = np.sign(np.sum(g[:, :2] * r, axis=1))[:, None]
    norm *= outward
    g *= outward
    require(np.isfinite(g).all(), "nonfinite circle derivative")
    return dict(
        frame=frame,
        sector=sector,
        label=label,
        uv=uv,
        norm=norm,
        g=g,
        radial=np.sum(g[:, :2] * r, axis=1),
        pts=c.pts[frame],
    )


def capture(w, f, c, labels, path, source, *, stride=STRIDE):
    """Pick a regular grid on the physical circle, independent of all historical feature detections."""
    params = layout(f, labels)
    a = circle_grid(f, c, params, w["metres"], stride=stride)
    return capture_grid(w, c, a, labels, params, path, source)


def window(planes, uv, n, boxes):
    """Two offsets with a common visibility footprint."""
    span = abs(n) * 32 + abs(n[:, ::-1]) * 7 + 2
    valid = ((uv - span > 0) & (uv + span < [1919, 1079])).all(1)
    valid &= ~footprint(uv, span, boxes)
    raw = np.zeros((len(uv), 2, 5, pq.W), np.uint8)
    if valid.any():
        for h, (offset, size) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
            origin = uv[valid] + offset * n[valid]
            raw[valid, h] = strips(planes, origin.astype("f"), (n[valid] * size).astype("f"))
    return raw, np.where(valid, 3, 2)


def capture_grid(w, c, a, labels, params, path, source):
    """Decode native exposures once for all projected profiles on a sorted grid."""
    stamps = a["frame"]
    flags = np.zeros(len(stamps), np.uint8)
    raw = np.zeros((len(stamps), 2, 5, pq.W), np.uint8)
    boxes, mask_pts = people(w, c.pts)
    if len(stamps):
        lo, hi = int(stamps[0]), int(stamps[-1]) + 1
        for j, planes, _ in frames(w, c.pts[lo:hi]):
            i = j + lo
            start, stop = np.searchsorted(stamps, [i, i + 1])
            if start == stop:
                continue
            sel = np.arange(start, stop)
            flags[sel] = 1
            if mask_pts[i] != c.pts[i] or not boxes[i]:
                continue
            raw[sel], flags[sel] = window(planes,a["uv"][sel],a["norm"][sel],boxes[i]+w["hud"])
    require((flags != 0).all(), "incomplete source scan")
    save_arrays(
        path,
        **a,
        params=params,
        raw=raw,
        flags=flags,
        labels=labels,
        source=source,
        source_sha256=w["source_sha256"],
        clock=c.pts,
        tb=w["tb"],
        mask_pts=mask_pts,
    )
    return digest(path)


def items(ctx, job):
    tasks, groups, side, spec, *_, out = ctx
    for pg, k in groups:
        w = tasks[pg]
        mount = w["shots"][k]["mount"]
        f, c = marks.camera(w, k, out, spec)
        yield (pg, k, mount, True, w, f, c, digest(out / "fit" / pg / (k + ".npz")))
    for w in plan(job):
        pg, k = w["programme"], w["shot"]
        if pg in tasks:
            continue
        f = field(w)
        f.core.motion_projection_threads = 2
        yield (pg, k, w["mount"], False, w, f, cameras(w)[0], w["camera_sha256"])


def collect(ctx, job, labels, root, workers, *, stride=STRIDE):
    out = ctx[-1]
    key = dict(
        schema="rinkspace.ptz-circle-views/1",
        job=digest(job),
        fit=digest(out / "fit.json"),
        labels=labels,
        angles=ANGLES,
        stride=stride,
    )
    require(len(labels) == len(set(labels)) and len(labels) > 0, "distinct circle paths required")
    root.mkdir(exist_ok=True, parents=True)
    inp = root / "inputs.json"
    if inp.exists():
        require(read(inp) == key, "different circle scan")
    else:
        save_json(inp, key)
    path = root / "sources.json"
    index = read(path) if path.exists() else {}
    stamp = None
    pending = {}
    with ThreadPoolExecutor(workers) as pool:
        for pg, k, mount, primary, w, f, c, source in items(ctx, job):
            dest = root / pg / (k + ".npz")
            require(dest.resolve().parent.parent == root.resolve() and dest.parent.name == pg, "invalid shot")
            dest.parent.mkdir(exist_ok=True)
            # Compare only markings whose actual field definitions match.
            params = layout(f, labels) * w["metres"]
            if stamp is None:
                stamp = params
            require(np.allclose(stamp, params, atol=1.0e-7, rtol=0), "different circle geometry")
            name = dest.relative_to(root).as_posix()
            meta = dict(
                programme=pg,
                shot=k,
                mount=mount,
                primary=primary,
                camera=source,
                source=w["source_sha256"],
                tb=w["tb"],
                mask=digest(w["mask"]),
            )
            if name in index:
                require(index[name] == dict(meta, sha256=digest(dest)), "changed circle scans")
            else:
                pending[name] = (meta, pool.submit(capture, w, f, c, labels, dest, source, stride=stride))
        for name, (meta, job) in pending.items():
            index[name] = dict(meta, sha256=job.result())
            save_json(path, index)
            print("circle scan", len(index), name, flush=True)
    return index


def readout(z, *, all_lines=False):
    sel = np.flatnonzero(z["flags"] == 3)
    labels = z["labels"][z["label"][sel]]
    line = np.ones(len(sel), bool) if all_lines else np.char.endswith(labels, ":centreline")
    sign = np.select(
        [line, np.char.endswith(labels, ":outer") | np.char.endswith(labels, ":inner")],
        [pq.LINE, pq.RISE],
        pq.FALL,
    )
    scans = []
    for j, (offset, size) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        m = sr.strip_reading(z["raw"][sel, j, :3], sign, size)
        m[0][:, 0] += offset
        scans.append(m)
    supported, used = sr.agree_strips(*scans, line)
    y = np.column_stack([q[0][:, 0] for q in scans])
    center = y.mean(1)
    # Independent chroma check only. A centreline has two flanks and an
    # outline one. Keep failed checks so colour selection can be audited.
    chroma = z["raw"][sel, 0, 4].astype(float) - z["raw"][sel, 0, 3]

    def at(distance):
        i = (pq.RADIUS + np.rint(center + distance)).astype(int).clip(1, pq.W - 2)
        return chroma[np.arange(len(sel))[:, None], i[:, None] + [-1, 0, 1]].mean(1)

    halfwidth = (scans[0][0][:, 2] + scans[1][0][:, 2]) * 0.25
    extent = np.where(line, np.clip(halfwidth + 3.0, 5.0, 14.0), 6.0)
    left, right = at(-extent), at(extent)
    colour = np.where(line, at(0) - 0.5 * (left + right), np.where(sign == pq.RISE, left - right, right - left))
    return dict(
        index=sel,
        supported=supported,
        used=used,
        centre=center,
        colour=colour,
        measurements=np.stack([t[0] for t in scans], axis=1),
        checks=np.stack([t[1:] for t in scans], axis=1),
    )


def read_all(root):
    index = read(root / "sources.json")
    groups = defaultdict(list)
    output = {}
    for name, item in index.items():
        require(digest(root / name) == item["sha256"], "changed circle sample")
        z = arrays(root / name)
        if not (z["flags"] == 3).any():
            continue
        q = readout(z)
        path = root / name.replace(".npz", "_read.npz")
        save_arrays(path, **q)
        output[path.relative_to(root).as_posix()] = digest(path)
        groups[item["programme"], item["mount"]].append((item["shot"], name))
    save_json(root / "readings.json", output)
    return groups


def competitors(f, c, target, frame, xy):
    """Distance to other projected ice markings, including different paint operators."""
    from .ptz_depth_fit import projected_paths

    keys = np.array([f.paths[h]["label"] for h in f.keys])
    nearest = np.full(len(frame), np.inf)
    rival = np.full(len(frame), -1)
    for i, start, step, pid, *_ in projected_paths(f, c, np.unique(frame)):
        loc = np.flatnonzero(frame == i)
        if not len(pid):
            continue
        v = xy[loc, None] - start
        s = np.einsum("ijk,jk->ij", v, step) / np.maximum(1.0e-12, np.sum(step**2, axis=1))
        dist = np.linalg.norm(v - step * s.clip(0.0, 1.0)[:, :, None], axis=2)
        dist[target[loc, None] == keys[pid]] = np.inf
        idx = dist.argmin(1)
        nearest[loc] = dist[np.arange(len(loc)), idx]
        rival[loc] = pid[idx]
    return nearest, np.where(np.isfinite(nearest), keys[rival], "")


def branch_distance(ice, inverse, centre, normal):
    """Signed pixels from tangency along the outward search direction.

    The inverse image normal can pass through the projected oval and hit
    its other branch. Adjacent concentric boundaries can then have the
    same image polarity. Only use the local inverse scale for clearance.
    """
    step = np.einsum("nij,nj->ni", inverse, normal)
    den = np.einsum("ni,ni->n", step, step)
    dot = np.einsum("ni,ni->n", ice - centre, step)
    return np.divide(dot, den, out=np.full(len(dot), np.nan), where=den > 0)


def clearance(f, c, z, q):
    from .ptz_geometry import on_ice

    ii = q["index"][q["used"]]
    target = z["labels"][z["label"][ii]]
    frame = z["frame"][ii]
    xy = z["uv"][ii] + z["norm"][ii] * q["centre"][q["used"], None]
    nearest, rival = competitors(f, c, target, frame, xy)
    world, inv = on_ice(f.core, c, frame, xy)
    p = z["params"][z["label"][ii]]
    radius = np.linalg.norm(world - p[:, :2], axis=1) - p[:, 3]
    # Keep the masks and correspondence fixed when the half-contrast edge
    # is replaced by a subpixel maximum of the signed gradient.
    phase = np.arctan2(world[:, 1] - p[:, 1], world[:, 0] - p[:, 0])
    turn = np.degrees(phase) - 360.0 * z["sector"][ii] / ANGLES
    peak_radius = radius.copy()
    edge = ~np.char.endswith(target, ":centreline")
    if edge.any():
        j = ii[edge]
        sign = np.where(
            np.char.endswith(target[edge], ":inner") | np.char.endswith(target[edge], ":outer"), 1.0, -1.0
        )
        peak = gradient_peak(z["raw"][j], sign)
        loc = z["uv"][j] + peak[:, None] * z["norm"][j]
        world_peak, _ = on_ice(f.core, c, frame[edge], loc)
        peak_radius[edge] = np.linalg.norm(world_peak - p[edge, :2], axis=1) - p[edge, 3]
    # A painted house may cover a faceoff stripe even well inside its outer edge.
    houses = np.array(
        [
            path["parameters"][:4]
            for path in f.paths.values()
            if path["kind"] == 1 and path["layer"] == "ice" and path["label"].endswith(":outer")
        ]
    )
    inside = np.zeros(len(ii), bool)
    for h in houses:
        inside |= np.linalg.norm(world - h[:2], axis=1) < h[3]
    inside &= np.char.endswith(target, ":centreline")
    return dict(
        index=ii,
        xy=xy,
        nearest=nearest,
        rival=rival,
        radius=radius,
        inside=inside,
        peak_radius=peak_radius,
        branch_px=branch_distance(world, inv, p[:, :2], z["norm"][ii]),
        turn=(turn + 180.0) % 360.0 - 180.0,
    )


def gradient_peak(raw, sign):
    values = []
    for j, (offset, size) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        y = pq.blur(raw[:, j, :3].astype("f")).mean(1)
        gradient = (y[:, 6:] - y[:, :-6]) * sign[:, None]
        index = gradient[:, 5:-5].argmax(1) + 5
        values.append(offset + size * (pq.subpixel(gradient, index) + 3.0 - pq.RADIUS))
    return np.mean(values, axis=0)


def verify(ctx, job, root, workers):
    reads = read(root / "readings.json")
    index = read(root / "sources.json")

    def one(w, f, c, name):
        z = arrays(root / name)
        require(
            np.array_equal(z["clock"], c.pts) and np.array_equal(z["params"], layout(f, z["labels"])),
            "different projection for verification",
        )
        target = name.replace(".npz", "_read.npz")
        require(digest(root / target) == reads[target], "circle pick changed")
        q = arrays(root / target)
        path = root / name.replace(".npz", "_check.npz")
        v = clearance(f, c, z, q)
        save_arrays(
            path, **v, cm=v["radius"] * w["metres"] * 100.0, peak_cm=v["peak_radius"] * w["metres"] * 100.0
        )
        return path.relative_to(root).as_posix(), digest(path)

    jobs = []
    with ThreadPoolExecutor(workers) as pool:
        for pg, k, mount, primary, w, f, c, source in items(ctx, job):
            name = pg + "/" + k + ".npz"
            require(
                index[name]["camera"] == source and index[name]["source"] == w["source_sha256"],
                "circle clock or source",
            )
            if name.replace(".npz", "_read.npz") in reads:
                jobs.append(pool.submit(one, w, f, c, name))
        out = dict(j.result() for j in jobs)
    save_json(root / "verified.json", out)


def observations(root):
    """Matched normal errors and the exact back-projected radial displacement in cm."""
    source = read(root / "sources.json")
    packets = []
    for path, sha in read(root / "verified.json").items():
        require(digest(root / path) == sha, "verification changed")
        name = path.replace("_check.npz", ".npz")
        base = source[name]
        v = arrays(root / path)
        q = arrays(root / path.replace("_check.npz", "_read.npz"))
        with np.load(root / name) as z:
            ix = v["index"]
            use = q["used"]
            require(np.array_equal(q["index"][use], ix), "different contour sample")
            width = q["measurements"][use, :, 2].mean(axis=1)
            line = z["label"][ix] == 0
            clean = (~v["inside"]) & (v["nearest"] >= np.where(line, width * 0.5 + 4.0, 7.0))
            good = np.isfinite(v["cm"]) & (z["radial"][ix] >= 0.16)
            if "branch_px" in v:
                good &= v["branch_px"] > 1.25
            n = len(ix)
            series = dict(
                pg=np.full(n, base["programme"]),
                shot=np.full(n, base["shot"]),
                mount=np.full(n, base["mount"]),
                primary=np.full(n, base["primary"]),
                pts=z["pts"][ix],
                sector=z["sector"][ix],
                label=z["label"][ix],
                px=q["centre"][use],
                cm=v["cm"],
                gain=z["radial"][ix],
                peak=v["peak_cm"],
                turn=v["turn"],
                z=z["g"][ix, 2],
                inside=v["inside"],
                clean=clean,
                stable=good,
                colour=q["colour"][use],
                near=v["nearest"],
                rival=v["rival"],
            )
            packets.append(np.rec.fromarrays(list(series.values()), names=list(series)))
    require(packets, "no visible sampled circles")
    return np.concatenate(packets).view(np.recarray)


def grouped(data, *keys):
    key = np.rec.fromarrays([data[h] for h in keys], names=list(keys))
    order = np.argsort(key)
    if len(order):
        starts = np.r_[0, 1 + np.flatnonzero(key[order[1:]] != key[order[:-1]])]
        for a, b in zip(starts, np.r_[starts[1:], len(order)]):
            yield tuple(key[order[a]]), data[order[a:b]]


def co_visible(data):
    batches = [
        r
        for _, r in grouped(data, "pg", "mount", "shot", "pts")
        if (r.label == 0).sum() >= 2 and (r.label == 1).sum() >= 6
    ]
    return np.concatenate(batches).view(np.recarray) if batches else data[:0]


def correspond(data, labels, selection):
    """One pair per programme and world angle. Avoid treating adjacent exposures as independent votes."""
    pairs = []
    for (pg, i, s), v in grouped(data, "pg", "label", "sector"):
        a = v[v.mount == "end"]
        b = v[v.mount == "main"]
        if min(len(a), len(b)) < 2:
            continue
        values = dict(
            selection=selection,
            programme=pg,
            label=labels[i],
            degrees=360.0 * s / ANGLES,
            end_n=len(a),
            main_n=len(b),
            end_cm=np.median(a.cm),
            main_cm=np.median(b.cm),
            end_px=np.median(a.px),
            main_px=np.median(b.px),
            dz=np.median(a.z / a.gain) - np.median(b.z / b.gain),
        )
        pairs.append(dict(**values, diff=values["end_cm"] - values["main_cm"]))
    return pairs


def robust_fit(A, b):
    """Fit only an explanatory differential. No world point or camera is moved."""
    x = np.zeros(A.shape[1])
    for _ in range(30):
        w = 1.0 / np.sqrt(np.hypot(1.0, (A @ x - b) / 2.0))
        x = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
    return x, b - A @ x


def compare_models(pairs, labels, params):
    # A global translation and a height shift have different view-dependent
    # signatures. Compare both with a local spatial derivative of the error.
    rows = [r for r in pairs if r["label"] in labels[:3]]
    if not rows:
        return []
    idx = np.array([labels.index(r["label"]) for r in rows])
    angle = np.radians([r["degrees"] for r in rows])
    unit = np.c_[np.cos(angle), np.sin(angle)]
    u, v = unit.T
    x, y = (params[idx, :2] - params[1, :2] + params[idx, 3:4] * unit).T
    z = np.array([r["dz"] for r in rows])
    d = np.array([r["diff"] for r in rows])
    models = dict(
        zero=unit[:, :0],
        translation=unit,
        height=z[:, None],
        translation_height=np.c_[unit, z],
        scale=np.c_[unit, x * u + y * v],
        affine=np.c_[unit, x * u, y * u, x * v, y * v],
    )
    table = []
    for name, A in models.items():
        coef, error = robust_fit(A, d)
        for h in np.unique(idx):
            ix = idx == h
            table.append(
                dict(
                    selection=rows[0]["selection"],
                    model=name,
                    label=labels[h],
                    n=int(ix.sum()),
                    positive=int((d[ix] > 0).sum()),
                    signed=float(np.median(d[ix])),
                    median_abs_cm=float(np.median(abs(error[ix]))),
                    rank=int(np.linalg.matrix_rank(A)) if A.size else 0,
                    coefficients=" ".join(f"{x:.6f}" for x in coef),
                )
            )
    return table


def distances(data, labels):
    """At fixed PTS, sum opposite radial errors or subtract co-oriented ring errors."""
    values = []
    for (pg, mount, k, t), x in grouped(data, "pg", "mount", "shot", "pts"):
        for i, j, mode in ((1, 1, "diameter"), (2, 2, "diameter"), (1, 2, "width")):
            a, b = x[x.label == i], x[x.label == j]
            if i == j:
                a, b = a[a.sector < ANGLES // 2], b[b.sector >= ANGLES // 2]
            angle, lo, hi = np.intersect1d(
                a.sector, b.sector - (ANGLES // 2 if i == j else 0), return_indices=True
            )
            if not len(angle):
                continue
            diff = a.cm[lo] + b.cm[hi] if i == j else a.cm[lo] - b.cm[hi]
            values.append(
                dict(
                    programme=pg,
                    shot=k,
                    mount=mount,
                    pts=int(t),
                    label=labels[i],
                    metric=mode,
                    pairs=len(angle),
                    change_cm=float(np.median(diff)),
                )
            )
    return values


def diameter_controls(opposite, labels, other, reference):
    """Match neighbouring houses by programme and world diameter, never by a cross-cut time."""

    def lookup(records, label):
        return {
            (r["programme"], float(r["degrees"])): float(r["difference_cm"])
            for r in records
            if r["method"] == "half" and r["label"] == label
        }

    for target, control in zip(labels[1:3], other[1:3]):
        t = lookup(opposite, target)
        c = lookup(reference, control)
        common = sorted(t.keys() & c.keys())
        yield dict(
            target=target,
            control=control,
            sectors=len(c),
            positive=sum(x > 0 for x in c.values()),
            median_cm=float(np.median(list(c.values()))) if c else None,
            matched=len(common),
            programmes=len({pg for pg, _ in common}),
            target_cm=float(np.median([t[key] for key in common])) if common else None,
            control_cm=float(np.median([c[key] for key in common])) if common else None,
        )


def summarize(root, controls=()):
    data = observations(root)
    labels = read(root / "inputs.json")["labels"]
    index = read(root / "sources.json")
    with np.load(root / next(iter(index))) as z:
        params = z["params"] * read(root / "scale.json")["metres"]
    groups = []
    for (pg, m, i), v in grouped(data, "pg", "mount", "label"):
        for tag, ok in (("repeat", np.ones(len(v), bool)), ("clear", v.clean), ("stable", v.clean & v.stable)):
            x = v[ok]
            if not len(x):
                continue
            groups.append(
                dict(
                    programme=pg,
                    mount=m,
                    label=labels[i],
                    selection=tag,
                    frames=len(np.unique(x.pts)),
                    inside=int(x.inside.sum()),
                    signed_px=float(np.median(x.px)),
                    **summary(abs(x.px)),
                )
            )
    csv_file(root / "groups.csv", groups)
    stable = data[data.clean & data.stable]
    opposite = []
    require(np.isfinite(stable.peak).all(), "invalid alternative edge")
    alternative = stable.copy()
    alternative.cm = stable.peak
    for name, v in (("half", stable), ("peak", alternative), ("angle", stable[abs(stable.turn) <= 3.0])):
        opposite.extend(dict(method=name, **r) for r in opposite_sectors(v, labels))
    csv_file(root / "opposite.csv", opposite)
    pairs = []
    fits = []
    for selection, values in (
        ("stable", stable),
        ("co_visible", co_visible(stable)),
        ("colour", stable[stable.colour >= 1.0]),
        ("sensitivity", stable[stable.gain >= 0.2]),
        ("primary", stable[stable.primary]),
        ("additional", stable[~stable.primary]),
        ("angle", stable[abs(stable.turn) <= 3.0]),
    ):
        current = correspond(values, labels, selection)
        pairs.extend(current)
        fits.extend(compare_models(current, labels, params))
    require(pairs and fits, "no comparable sectors")
    csv_file(root / "angles.csv", pairs)
    csv_file(root / "models.csv", fits)
    by_frame = distances(stable, labels)
    csv_file(root / "distances.csv", by_frame)
    output = []
    buckets = defaultdict(list)
    for item in by_frame:
        key = tuple(item[k] for k in ("programme", "mount", "label", "metric"))
        buckets[key].append(item)
    for (pg, m, l, h), items in sorted(buckets.items()):
        output.append(
            dict(
                programme=pg,
                mount=m,
                label=l,
                metric=h,
                frames=len(items),
                pairs=sum(r["pairs"] for r in items),
                median_cm=float(np.median([r["change_cm"] for r in items])),
            )
        )
    csv_file(root / "spacing.csv", output)
    if (root / "photos.csv").exists():
        contrasts = []
        for dest in controls:
            other = read(dest / "inputs.json")["labels"]
            stamp = digest(dest / "result.json")
            for r in diameter_controls(opposite, labels, other, rows(dest / "opposite.csv")):
                contrasts.append(dict(**r, folder=dest.relative_to(root).as_posix(), result_sha256=stamp))
        csv_file(
            root / "controls.csv",
            contrasts,
            fields=[
                "target",
                "control",
                "sectors",
                "positive",
                "median_cm",
                "matched",
                "programmes",
                "target_cm",
                "control_cm",
                "folder",
                "result_sha256",
            ],
        )
        page(root, labels, rows(root / "photos.csv"), contrasts)
    report = dict(
        programmes=len(set(r["programme"] for r in index.values())),
        shots=len(index),
        measured_shots=len(read(root / "readings.json")),
        repeat=len(data),
        clear=int(data.clean.sum()),
        stable=len(stable),
        sampled_pts=len(set(zip(data.pg, data.pts))),
        primary_shots=sum(s["primary"] for s in index.values()),
        hashes={
            p.name: digest(p)
            for p in sorted(root.iterdir())
            if p.is_file() and p.suffix in (".csv", ".json", ".html", ".png") and p.name != "result.json"
        },
    )
    save_json(root / "result.json", report)
    print("circle comparison", report["programmes"], "programmes", len(pairs), "matched sectors", flush=True)


def control_labels(labels, names):
    require(
        len(labels) in (3, 4)
        and labels[0].endswith(":centreline")
        and labels[1:]
        == [labels[1].rsplit(":", 1)[0] + ":" + h for h in ("outer", "middle", "inner")[: len(labels) - 1]],
        "use a stripe and one house in outer, middle, optional inner order",
    )
    seen = {labels[1].split(":")[0].split(".")[-1].casefold()}
    controls = {}
    for name in names:
        slug = name.split(".")[-1]
        require(
            all(part.isidentifier() for part in name.split("."))
            and slug.casefold() not in seen
            and not Path(slug).is_reserved(),
            "expected distinct house names",
        )
        seen.add(slug.casefold())
        controls[slug] = [labels[0]] + [name + ":" + h.split(":")[-1] for h in labels[1:]]
    return controls


def report(ctx, args):
    labels = args.circle_view
    controls = control_labels(labels, getattr(args, "circle_control", None) or [])
    job = Path(args.spec).parent / ctx[3]["job"]
    root = ctx[-1] / "circles"

    def scan(selected, dest):
        collect(ctx, job, selected, dest, args.workers)
        save_json(dest / "scale.json", dict(metres=next(iter(ctx[0].values()))["metres"]))
        read_all(dest)
        verify(ctx, job, dest, args.workers)

    scan(labels, root)
    witnesses(ctx, job, root)
    destinations = []
    for slug, other in controls.items():
        dest = root / "controls" / slug
        require(dest.resolve().parent.parent == root.resolve(), "invalid control path")
        scan(other, dest)
        summarize(dest)
        destinations.append(dest)
    summarize(root, destinations)


def opposite_sectors(data, labels):
    """Compare identical unoriented diameters, requiring repeats on both cameras."""
    rows = []
    samples = defaultdict(lambda: defaultdict(list))
    for (pg, mount, k, t, i), x in grouped(data, "pg", "mount", "shot", "pts", "label"):
        if i not in (1, 2):
            continue
        vals = dict(zip(x.sector, x.cm))
        for s in vals:
            if s + ANGLES // 2 in vals:
                samples[pg, i, s][mount].append(vals[s] + vals[s + ANGLES // 2])
    for (pg, i, s), marks in sorted(samples.items()):
        a, b = marks["end"], marks["main"]
        if min(len(a), len(b)) >= 2:
            rows.append(
                dict(
                    programme=pg,
                    label=labels[i],
                    degrees=s * 360.0 / ANGLES,
                    end_frames=len(a),
                    main_frames=len(b),
                    end_cm=np.median(a),
                    main_cm=np.median(b),
                    difference_cm=np.median(a) - np.median(b),
                )
            )
    return rows


def witnesses(ctx, job, root):
    """Show native pixels as well as the measured short strips, never synthesized circles as evidence."""
    from .ptz_arc_report import pictures
    from fractions import Fraction

    data = observations(root)
    scores = {}
    for (pg, mount, k, t), x in grouped(data, "pg", "mount", "shot", "pts"):
        good = x.clean & x.stable
        counts = np.bincount(x.label[good], minlength=3)
        if counts[0] < 2 or counts[1] < 6:
            continue
        key = pg, mount
        score = (min(counts[0], counts[1]), counts[1] + counts[2])
        if key not in scores or score > scores[key][0]:
            scores[key] = (score, k, t)
    records = []
    for pg, k, mount, primary, w, f, c, source in items(ctx, job):
        if (pg, mount) not in scores or scores[pg, mount][1] != k:
            continue
        t = scores[pg, mount][2]
        i, pic = next(pictures(w, c.pts, c.pts == t))
        stem = f"photo_{len(records):02d}"
        require(cv2.imwrite(str(root / (stem + "_raw.png")), pic), "native image")
        z = arrays(root / pg / (k + ".npz"))
        v = arrays(root / pg / (k + "_check.npz"))
        q = arrays(root / pg / (k + "_read.npz"))
        ix = v["index"]
        take = z["frame"][ix] == i
        line = z["label"][ix] == 0
        width = q["measurements"][q["used"], :, 2].mean(axis=1)
        good = (
            (~v["inside"]) & (v["nearest"] >= np.where(line, width * 0.5 + 4.0, 7.0)) & (z["radial"][ix] >= 0.16)
        )
        for j in np.flatnonzero(take):
            a = tuple(np.rint(z["uv"][ix[j]]).astype(int))
            b = tuple(np.rint(v["xy"][j]).astype(int))
            if not good[j]:
                cv2.drawMarker(pic, b, (116, 110, 110), cv2.MARKER_TILTED_CROSS, 6, 1, cv2.LINE_AA)
                continue
            cv2.line(pic, a, b, (60, 60, 50), 1, cv2.LINE_AA)
            cv2.circle(pic, a, 3, (0, 135, 245), 1, cv2.LINE_AA)
            cv2.circle(pic, b, 1, (165, 105, 0), -1, cv2.LINE_AA)
        require(cv2.imwrite(str(root / (stem + "_measured.png")), pic), "strip display")
        sec = float(Fraction(*w["tb"]) * int(t))
        records.append(
            dict(
                stem=stem,
                programme=pg,
                mount=mount,
                shot=k,
                pts=int(t),
                time=f"{int(sec//60):02d}:{sec%60:06.3f}",
                samples=int((take & good).sum()),
            )
        )
    csv_file(root / "photos.csv", records)
    return records


def page(root, labels, photos, contrasts):
    from html import escape

    def table(headers, values):
        def tr(tag, items):
            return "<tr>" + "".join(f"<{tag}>{escape(str(s))}</{tag}>" for s in items) + "</tr>"

        return (
            '<div class="scroll"><table>'
            + tr("th", headers)
            + "".join(tr("td", v) for v in values)
            + "</table></div>"
        )

    pairs = rows(root / "angles.csv")
    models = rows(root / "models.csv")
    opposite = rows(root / "opposite.csv")
    names = {
        "stable": "全部",
        "co_visible": "同曝光可见",
        "primary": "本轮两套",
        "additional": "额外节目",
        "colour": "加强色度",
        "angle": "角度偏移 ≤ 3°",
        "sensitivity": "提高投影灵敏度",
    }
    stripe = []
    for key, title in names.items():
        v = [float(r["diff"]) for r in pairs if r["selection"] == key and r["label"] == labels[0]]
        if v:
            stripe.append([title, len(v), sum(x > 0 for x in v), f"{np.median(v):+.2f}"])
    diameters = []
    for h in labels[1:3]:
        for method, title in (("half", "半对比度"), ("peak", "梯度峰"), ("angle", "角度偏移 ≤ 3°")):
            v = [float(r["difference_cm"]) for r in opposite if r["method"] == method and r["label"] == h]
            if v:
                diameters.append([h, title, len(v), sum(x > 0 for x in v), f"{np.median(v):+.2f}"])
    controls = ""
    if contrasts:

        def signed(x):
            return "—" if x is None else f"{x:+.2f}"

        controls = "<h2>邻圈对照</h2><p>左侧是对照圈全部可用方向，右侧只取目标圈和对照圈在同一节目、同一直径方向都有读数的交集。两圈可以来自不同曝光。差值为端机减主机，单位为厘米。横线表示没有足够样本。</p>"
        controls += table(
            ["对照圈", "方向组", "正差", "全部中位数", "交集组", "节目数", "交集目标圈", "交集对照圈"],
            [
                [
                    r["control"],
                    r["sectors"],
                    r["positive"],
                    signed(r["median_cm"]),
                    r["matched"],
                    r["programmes"],
                    signed(r["target_cm"]),
                    signed(r["control_cm"]),
                ]
                for r in contrasts
            ],
        )
    fit = []
    for mode, title in (
        ("zero", "原始差异"),
        ("translation", "统一平移"),
        ("height", "统一高度"),
        ("scale", "平移与等比缩放"),
        ("affine", "平移与局部线性变化"),
    ):
        values = {
            q["label"]: float(q["median_abs_cm"])
            for q in models
            if q["selection"] == "stable" and q["model"] == mode
        }
        fit.append([title, *[f"{values[h]:.2f}" if h in values else "—" for h in labels[:3]]])
    choices = "".join(
        f'<option value="{r["stem"]}">'
        + escape(f'{r["programme"]}　{r["mount"]}　{r["shot"]}　{r["time"]}　PTS {r["pts"]}')
        + '</option>'
        for r in photos
    )
    links = "".join(
        f'<a href="{f}.csv">{name}</a>'
        for f, name in (
            ("groups", "分机位"),
            ("angles", "对应角度"),
            ("opposite", "对径"),
            ("controls", "邻圈对照"),
            ("spacing", "圈距"),
            ("distances", "逐曝光直径与宽度"),
            ("models", "模型对照"),
            ("photos", "画面索引"),
        )
    )
    text = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同一冰面 · 跨机位复读</title>
<style>body{{max-width:1120px;margin:auto;padding:2em;background:#111921;color:#ebf1f3;font:16px/1.65 system-ui,sans-serif}}
h1,h2{{font-weight:600;line-height:1.3}}small,a{{color:#7ed5cb;margin-right:1em}}p{{color:#bfccd4}}h2{{margin-top:1.6em}}
select,button{{font:inherit;max-width:100%;padding:6px 12px;margin:0 6px 8px 0;background:#203342;color:white;border:1px solid #567083;cursor:pointer}}
.scroll{{overflow:auto}}img{{width:100%;vertical-align:top;cursor:zoom-in}}img.large{{width:1920px;cursor:zoom-out}}
table{{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap}}
th,td{{text-align:right;padding:6px 14px;border-bottom:1px solid #304454}}th{{background:#233645}}td:first-child,th:first-child{{text-align:left}}
td:last-child{{color:#7ed5cb}}</style>
<small>共同场地　/　原生曝光复核</small><h1>{escape(labels[0])} 与 {escape(labels[1].split(':')[0])}</h1>
<p>橙圈为在原片上预定的投影位置，蓝点为两次读数一致的位置，灰叉为可能混读或投影灵敏度不足的读数。点击画面查看原尺寸。</p>
<select id="pick">{choices}</select><button id="toggle">切换原画</button>
<div class="scroll"><img id="photo" alt="同一原生曝光的标线读数"></div>
<p>各镜头每 {STRIDE} 个曝光抽取一帧，每 {360//ANGLES}° 一条剖面。原画与测量来自同一曝光。筛掉遮挡、靶圈内部的争球线候选、临近竞争标线及每厘米投影不足 0.16 像素的点。选择器优先展示两种材料都清楚的时刻。</p>
<h2>争球线沿半径的偏差</h2><p>下列差值均为端机减主机。按节目和场地圆周方向配对，每台相机至少两次曝光。各机位先取中位数再相减，正数表示端机反投的半径较大。各筛选条件之间有重叠。</p>
{table(["范围","方向组","正差","差值中位数 cm"],stripe)}
<h2>靶圈直径</h2><p>在同一帧内相加相反方向的半径偏差，再跨机位对比相同直径方向。这样能减少整圈平移的影响。梯度峰复用同一批原片和方向。</p>
{table(["轮廓","取边","方向组","正差","直径差中位数 cm"],diameters)}
{controls}
<h2>哪些误差随位置变化</h2><p>三条轮廓共用一组参数，比较同一批方向上的径向差绝对值中位数，单位为厘米。局部线性模型检验误差随位置变化的程度。拟合系数仅用于诊断，场地与相机均保持原值。</p>
{table(["差异模型",*labels[:3]],fit)}<p>{links}</p>
<script>const sel=document.getElementById('pick'), photo=document.getElementById('photo'), btn=document.getElementById('toggle')
let raw=false
function show(){{photo.src=sel.value+(raw?'_raw.png':'_measured.png')
btn.textContent=raw?'查看读数':'切换原画'}}
sel.onchange=show
btn.onclick=()=>{{raw=!raw
show()}}
photo.onclick=()=>photo.classList.toggle('large')
if(sel.value) show()</script></html>"""
    (root / "index.html").write_text(text, encoding="utf-8")



def bearing_samples(frame, label, sector, degrees, *, limit=8.0):
    """Bracket physical directions from adjacent observed rays of a single exposure.

    No extrapolation, no bridge over a missing sector, no blend between labels.
    Freeze the interpolation weights when comparing or linearizing cameras.
    The returned addresses are derived quantities, never extra observations.
    """
    require(len(frame)==len(label)==len(sector)==len(degrees)
            and np.isfinite(degrees).all() and np.all((sector>=0)&(sector<ANGLES))
            and np.all(frame>=0) and np.all(label>=0) and 0.<limit<90., "invalid ray grid")
    group=frame.astype(np.int64)*(label.max(initial=0)+1)+label
    key=group*ANGLES+sector
    order=np.argsort(key)
    require((np.diff(key[order])>0).all(),"duplicate ray address")
    following=group*ANGLES+(sector+1)%ANGLES
    j=order[np.minimum(len(frame)-1,np.searchsorted(key[order],following))]
    offset=degrees*(ANGLES/360.)
    x=sector+offset
    span=1.+offset[j]-offset
    id0=np.flatnonzero((key[j]==following)&(span>.25)&(span<1.85)&(abs(degrees)<limit)&(abs(degrees[j])<limit))
    # Half-open intervals avoid double membership at an exact grid direction.
    start=np.ceil(x[id0]).astype(np.int64)
    i=np.tile(id0,2)
    target=np.r_[start,start+1]
    take=(target-x[i])<span[i]
    i,target=i[take],target[take]
    weight=(target-x[i])/span[i]
    target%=ANGLES
    _,index,count=np.unique(group[i]*ANGLES+target,return_index=True,return_counts=True)
    # Non-local overlap after a fold cannot identify a unique side.
    k=index[count==1]
    left=i[k]
    require(np.all((weight[k]>=0)&(weight[k]<1.)),"extrapolated observation")
    return left,j[left],weight[k],target[k]
