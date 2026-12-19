"""Cross-programme ice markings observed outside the field model. Native pixels remain immutable."""

from __future__ import annotations

from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import cv2
from scipy.spatial import cKDTree

from . import ptz_depth_fit as dr, ptz_shift as sr, ptz_balance as pb, ptz_parallax as pp, ptz_quality as pq
from .ptz_geometry import residuals
from .ptz_inputs import require, digest, read, frames
from .ptz_report import csv_file, summary
from .ptz_audit import save_json
from .ptz_replay import arrays
from ..session import ptz_ice_marks as im, ptz_joint as pj, ptz_parallax as pa
from ..session.ptz_experiment import save_arrays


def ridge_knots(pool, minimum=6, spacing=0.055, reach=0.12):
    """Fit a local dark ridge only where independent exposures in both programmes can locate it."""
    if len(pool) < 2:
        return []
    xy = np.vstack([p[0] for p in pool.values()])
    if not len(xy) or not np.isfinite(xy).all():
        return []
    axis = int(np.argmax(np.ptp(xy, axis=0)))
    lo, hi = xy[:, axis].min(), xy[:, axis].max()
    knots = []
    for pos in np.arange(lo, hi + spacing * 0.5, spacing):
        estimates = {}
        for pg, (p, t) in pool.items():
            j = np.flatnonzero(abs(p[:, axis] - pos) <= reach)
            stamps = np.unique(t[j])
            if len(stamps) < minimum:
                continue
            medians = np.array([np.median(p[j[t[j] == v], 1 - axis]) for v in stamps])
            centre = np.median(medians)
            spread = np.median(abs(medians - centre))
            if spread <= 0.105:
                estimates[pg] = dict(value=centre, mad=spread, frames=len(stamps))
        if len(estimates) != len(pool):
            continue
        values = [v["value"] for v in estimates.values()]
        if np.ptp(values) > 0.18:
            continue
        knots.append(dict(axis=axis, pos=pos, value=np.median(values), observations=estimates))
    segments = []
    for knot in knots:
        if (
            not segments
            or knot["pos"] - segments[-1][-1]["pos"] > spacing * 1.5
            or abs(knot["value"] - segments[-1][-1]["value"]) > 0.09
        ):
            segments.append([])
        segments[-1].append(knot)
    return [s for s in segments if len(s) >= 4]


def templates(ctx):
    source = ctx[-2]
    data = defaultdict(lambda: defaultdict(list))
    for r in pp.rows(source / "materials.csv"):
        if r["action"] == "foreign":
            data[r["label"]][r["programme"]].append((float(r["world_x"]), float(r["world_y"]), int(r["pts"])))
    models = {}
    for label, records in data.items():
        if len(records) < 2:
            continue
        pool = {pg: (np.array(v)[:, :2], np.array(v)[:, 2].astype(np.int64)) for pg, v in records.items()}
        components = ridge_knots(pool)
        if components:
            models[label] = components
    return models


def knots(segment, exclude=None):
    def value(k):
        if exclude is None:
            return k["value"]
        return np.median([v["value"] for pg, v in k["observations"].items() if pg != exclude])

    result = np.array([[k["pos"], value(k)] for k in segment])
    return result if segment[0]["axis"] == 0 else result[:, ::-1]


def camera(w, k, directory, spec):
    pg = w["scope"]["programme_id"]
    obj, scene = pa.context(w, spec["targets"])
    with np.load(directory / "fit" / pg / (k + ".npz")) as z:
        f = scene.shifted(obj, z["delta"][pj.NC :])
        c = replace(pb.load_camera(w, k, pb.seed_camera(w, k), "solution"), rig=z["rig"], ctrl=z["ctrl"])
        require(np.array_equal(c.pts, z["pts"]) and str(z["grid"]) == w["grid_hash"], "mark clock")
        f.core.motion_projection_threads = 2
    return f, c


def scan_mark(ctx, models, pg, k):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    w = tasks[pg]
    f, c = camera(w, k, out, spec)
    labels = np.array([f.paths[key]["label"] for key in f.keys])
    with np.load(src / pg / (k + "_packet.npz")) as z:
        n = int(z["primary"])
        paths = z["path"][:n]
        use = ~z["fixed"][:n] & np.isin(paths, np.flatnonzero(np.isin(labels, list(models))))
        use[z["ids"]] = False
        ix = np.flatnonzero(use)
        if not len(ix):
            return {}
        a = {h: z[h][ix] for h in pj.MATERIAL}
    world = dr.coordinates(f, c, a["frame"], a["uv"], w["metres"])
    mask = np.zeros(len(ix), bool)
    for label, components in models.items():
        nodes = np.vstack([knots(s) for s in components])
        j = np.flatnonzero((labels[a["path"]] == label) & np.isfinite(world).all(1))
        mask[j] = cKDTree(nodes).query(world[j])[0] < 0.32
    if not mask.any():
        return {}
    ix = ix[mask]
    a = {h: v[mask] for h, v in a.items()}
    family, profile, ambiguous, width, scales, raw, trials, supported, used, measure = sr.ice_samples(
        w, k, c, a, ix
    )
    require((family == pq.LINE).all(), "unexpected non-line material")
    line = residuals(f, a, c)
    near = a["uv"] - line["duv"]
    # Search independently for a second dark line at the same cross-section as the original reading.
    span = np.arange(-9, 9.01, 0.5)
    scan = np.zeros((len(ix), 6, len(span)), np.uint8)
    boxes, _ = pb.occluders(w, c.pts)
    first = int(a["frame"].min())
    for ii, planes, _ in frames(w, c.pts[first : int(a["frame"].max()) + 1]):
        i = ii + first
        j = np.flatnonzero(a["frame"] == i)
        if not len(j):
            continue
        v = line["normal"][j, None, None]
        tangent = v[..., ::-1] * [1.0, -1.0]
        uv = (
            near[j, None, None]
            + v * span[None, None, :, None]
            + tangent * np.array([-19.0, -10.0, -4.0, 4.0, 10.0, 19.0])[None, :, None, None]
        )
        scan[j] = sr.sample(planes[0], np.nan_to_num(uv, nan=-3.0), boxes[i] + w["hud"])
    file = out / pg / (k + "_mark.npz")
    save_arrays(
        file,
        index=ix,
        pid=a["path"],
        frame=a["frame"],
        pts=c.pts[a["frame"]],
        uv=a["uv"],
        normal=a["normal"],
        station=line["s"],
        line_error=line["err"],
        line_uv=near,
        line_normal=line["normal"],
        world=world[mask],
        raw=raw,
        flags=np.array([t[1:] for t in trials]),
        used=used,
        supported=supported,
        measure=measure,
        scan=scan,
        span=span,
        labels=labels,
        profile=profile,
        scales=scales,
        source=w["source_sha256"],
        fit=digest(out / "fit" / pg / (k + ".npz")),
    )
    print("shared marks", pg, k, len(ix), int(used.sum()), flush=True)
    return {file.relative_to(out).as_posix(): digest(file)}


def capture(ctx, workers, *, reuse=False):
    out = ctx[-1]
    model = read(ctx[-2] / "ridges.json") if reuse else templates(ctx)
    save_json(out / "ridges.json", model)
    key = dict(
        fit=digest(out / "fit.json"), seed=digest(ctx[-2] / "materials.csv"), ridge=digest(out / "ridges.json")
    )
    manifest = out / "mark_index.json"
    if manifest.is_file():
        info = read(manifest)
        require(
            info["inputs"] == key and all(digest(out / p) == h for p, h in info["files"].items()), "mark inputs"
        )
        return model, info["files"]
    files = {}
    if model:
        with ThreadPoolExecutor(workers) as pool:
            jobs = [pool.submit(scan_mark, ctx, model, *item) for item in ctx[1]]
            files = {p: h for job in jobs for p, h in job.result().items()}
    save_json(manifest, dict(inputs=key, files=files))
    return model, files


def branch(f, c, w, frame, uv, normal, segments, omit=None):
    """Nearest point on a finite observed ridge. Never interpolate across a gap or outside either end."""
    polylines = [knots(s, omit) for s in segments]
    begin = np.vstack([p[:-1] for p in polylines])
    stop = np.vstack([p[1:] for p in polylines])
    xy = np.vstack((begin, stop)) / w["metres"]
    xyz = np.c_[xy, np.zeros(len(xy))]
    times, back = np.unique(frame, return_inverse=True)
    q = c.project(f.core, np.repeat(times, len(xyz)), np.tile(xyz, (len(times), 1)))
    image = q["uv"].reshape(len(times), len(xyz), 2)
    image[q["status"].reshape(len(times), len(xyz)) != 0] = np.nan
    left, right = np.split(image[back], 2, axis=1)
    delta = right - left
    norm = np.sum(delta**2, axis=2)
    along = np.einsum("ijk,ijk->ij", uv[:, None] - left, delta) / np.maximum(1.0e-12, norm)
    err = np.linalg.norm(uv[:, None] - left - delta * along.clip(0.0, 1.0)[:, :, None], axis=2)
    valid = (
        (norm > 1.0e-4) & (abs(np.einsum("ijk,ik->ij", delta, normal)) < 0.55 * np.sqrt(norm)) & np.isfinite(err)
    )
    err[~valid] = np.inf
    i = np.arange(len(frame))
    j = err.argmin(1)
    t = along[i, j].clip(0.0, 1.0)
    world = begin[j] + (stop[j] - begin[j]) * t[:, None]
    tangent = delta[i, j]
    n = tangent[:, ::-1] * [-1.0, 1.0] / np.maximum(1.0e-12, np.sqrt(norm[i, j]))[:, None]
    return world, n, err[i, j]


def second_stripe(scan, span, dark, width):
    """Search both sides separately. Require an intervening bright shoulder and a repeated local dip."""
    raw = scan.astype('f')
    safe = ((scan > 96) & (scan < 235)).all((1, 2))

    def peak(v, gap):
        v = (v[:, 2:] + 2.0 * v[:, 1:-1] + v[:, :-2]) * 0.25
        m = np.arange(gap, len(span) - 2 - gap)
        dip = np.minimum(v[:, m - gap], v[:, m + gap]) - v[:, m]
        j = m[np.argmax(dip, 1)]
        i = np.arange(len(v))
        depth = np.max(dip, 1)
        separation = abs(dark - span[j + 1])
        return span[j + 1], (depth >= 2.5) & (separation > np.maximum(6.0, 0.5 * width + gap * 0.5 + 1.0))

    u, a = peak(np.median(raw[:, :3], 1), 6)
    v, b = peak(np.median(raw[:, 3:], 1), 7)
    return 0.5 * (u + v), safe & a & b & (abs(u - v) <= 1.0) & (abs(u + v) < 7.0)


def classify(ctx, pg, k, model, a):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    w = tasks[pg]
    f, c = camera(w, k, out, spec)
    require(
        str(a["source"]) == w["source_sha256"]
        and np.array_equal(c.pts[a["frame"]], a["pts"])
        and str(a["fit"]) == digest(out / "fit" / pg / (k + ".npz")),
        "mark support",
    )
    n = len(a["index"])
    world = np.full((n, 2), np.nan)
    norm = np.full((n, 2), np.nan)
    cross, consensus, metres = np.full((3, n), np.inf)
    accepted = np.zeros(n, bool)
    for h in np.unique(a["pid"]):
        label = a["labels"][h]
        ix = np.flatnonzero(a["pid"] == h)
        args = (f, c, w, a["frame"][ix], a["uv"][ix], a["normal"][ix], model[label])
        world[ix], norm[ix], consensus[ix] = branch(*args)
        other, _, cross[ix] = branch(*args, omit=pg)
        metres[ix] = np.linalg.norm(a["world"][ix] - other, axis=1)
        move = np.max(abs(a["measure"][:, ix, 0]), axis=0)
        # The original point and both scan windows must be closer to the other programme's ridge.
        pred = np.maximum(cross[ix], consensus[ix])
        use = (
            a["used"][ix]
            & (move <= 1.75)
            & (metres[ix] <= 0.25)
            & (pred + move <= 3.75)
            & (abs(a["line_error"][ix]) - move > pred + move + 2.5)
        )
        accepted[ix] = dr.recurring(a["frame"][ix], use)
    offset, found = second_stripe(a["scan"], a["span"], a["line_error"], a["measure"][:, :, 2].mean(0))
    found &= accepted
    # Count distinct exposures, not the number of neighbouring points on a single profile.
    found = dr.recurring(a["frame"], found)
    return dict(
        ground=world,
        normal=norm,
        cross=cross,
        consensus=consensus,
        metres=metres,
        accepted=accepted,
        offset=offset,
        found=found,
    )


def decisions(ctx, model, files, events):
    out = ctx[-1]
    review = []
    table = {(e["programme"], e["shot"], int(e["row"])): e for e in events}
    for name in sorted(files):
        file = out / name
        pg, k = file.parent.name, file.name.split("_mark.npz")[0]
        a = arrays(file)
        m = classify(ctx, pg, k, model, a)
        for i, h in enumerate(a["index"]):
            key = (pg, k, int(h))
            entry = table.get(key)
            active = m["accepted"][i] and (entry is None or entry["action"] == "foreign")
            review.append(
                dict(
                    programme=pg,
                    shot=k,
                    pts=a["pts"][i],
                    row=h,
                    label=a["labels"][a["pid"][i]],
                    available=int(a["used"][i]),
                    original=abs(a["line_error"][i]),
                    opposite=m["cross"][i],
                    pooled=m["consensus"][i],
                    distance_m=m["metres"][i],
                    accepted=int(active),
                    additional=int(active and entry is None),
                    second=int(active and m["found"][i]),
                    offset=m["offset"][i] if active and m["found"][i] else "",
                )
            )
            if not active:
                continue
            if entry is None:
                entry = dict(
                    programme=pg,
                    shot=k,
                    pts=a["pts"][i],
                    row=h,
                    original=a["pid"][i],
                    axis="xy"[np.argmax(abs(a["normal"][i]))],
                    label=a["labels"][a["pid"][i]],
                    action="foreign",
                    destination=-1,
                    material="unknown",
                    source_error=abs(a["line_error"][i]),
                    x=a["uv"][i, 0],
                    y=a["uv"][i, 1],
                    world_x=a["world"][i, 0],
                    world_y=a["world"][i, 1],
                    support=0,
                    margin=0.0,
                    station=0.0,
                    factor=0.05,
                    additional=1,
                )
                events.append(entry)
                table[key] = entry
            entry.update(
                mark=1,
                mark_index=i,
                ground_x=m["ground"][i, 0],
                ground_y=m["ground"][i, 1],
                nx=m["normal"][i, 0],
                ny=m["normal"][i, 1],
                cross=m["cross"][i],
                consensus=m["consensus"][i],
                second=int(m["found"][i]),
                second_offset=m["offset"][i] if m["found"][i] else "",
            )
    csv_file(out / "mark_checks.csv", review)
    return review


def verify(ctx, events, dest):
    """Check the camera and every empirical constraint against both programmes separately."""
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    models = read(out / "ridges.json")
    entries = {(e["programme"], e["shot"], int(e["row"])): e for e in events if e.get("mark")}
    table = pp.rows(out / "mark_checks.csv")
    seen = set()
    for pg, k in groups:
        path = out / pg / (k + "_mark.npz")
        items = [e for (name, key, h), e in entries.items() if (name, key) == (pg, k)]
        if not items:
            continue
        a = arrays(path)
        f, c = camera(tasks[pg], k, dest, spec)
        ix = np.array([e["mark_index"] for e in items], int)
        with np.load(dest / "fit" / pg / (k + ".npz")) as z:
            require(
                np.array_equal(z["mark_ids"], a["index"][ix]) and (z["mark_weight"] > 0).all(),
                "changed mark associations",
            )
            projected = c.project(f.core, a["frame"][ix], z["mark_xyz"])
            err = np.einsum("ij,ij->i", a["uv"][ix] - projected["uv"], z["mark_n"])
            require(not projected["status"].any() and np.allclose(err, z["mark_end"], atol=1.0e-6), "mark replay")
            actual = np.linalg.norm(a["uv"][ix] - projected["uv"], axis=1)
        for pid in np.unique(a["pid"][ix]):
            j = np.flatnonzero(a["pid"][ix] == pid)
            ii = ix[j]
            label = a["labels"][pid]

            def distance(uv):
                return branch(f, c, tasks[pg], a["frame"][ii], uv, a["normal"][ii], models[label], omit=pg)[2]

            other = distance(a["uv"][ii])
            both = [distance(a["uv"][ii] + m[ii, 0, None] * a["normal"][ii]) for m in a["measure"]]
            require(np.isfinite(other + both[0] + both[1]).all(), "nonfinite mark projection")
            for l, b in enumerate(j):
                r = items[b]
                r.update(
                    independent=other[l],
                    independent_repeat=max(both[0][l], both[1][l]),
                    ridge_error=actual[b],
                    ridge_signed=err[b],
                )
    for row in table:
        key = (row["programme"], row["shot"], int(row["row"]))
        if key not in entries:
            continue
        require(key not in seen and int(row["accepted"]), "duplicate ridge support")
        seen.add(key)
        for h in ("independent", "independent_repeat", "ridge_error", "ridge_signed"):
            row[h] = entries[key][h]
    require(len(seen) == len(entries), "missing mark score")
    csv_file(dest / "marks.csv", table)
    from shutil import copyfile

    copyfile(out / "ridges.json", dest / "ridges.json")
    info = {}
    for pg in tasks:
        all_rows = [r for r in table if r["programme"] == pg]
        use = [r for r in all_rows if int(r["accepted"])]
        match = [r for r in use if int(r["second"])]
        info[pg] = dict(
            candidates=len(all_rows),
            used=len(use),
            additional=sum(int(r["additional"]) for r in use),
            frames=len(set(r["pts"] for r in use)),
            second=len(match),
            second_frames=len(set(r["pts"] for r in match)),
            second_offset=summary([abs(float(r["offset"])) for r in match]),
            **{
                h: summary([float(r[h]) for r in use])
                for h in ("original", "independent", "independent_repeat", "ridge_error")
            },
        )
    return info


def rollback(delta, step):
    for variant, part in (
        ("undo_centres", (0, 1, 5, 6)),
        ("undo_radii", (2, 3, 4, 7, 8, 9)),
        ("undo_surface", range(len(delta))),
    ):
        d = delta.copy()
        d[list(part)] -= step[-len(delta) :][list(part)]
        yield variant, d


def side_effects(ctx, step):
    """Change only field coordinates at the previous camera. The board path is unaffected."""
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    table = [r for r in pp.rows(parent / 'synchronous.csv') if r["variant"] == "joint" and r["edge"]]
    result = []
    targets = [h + ":inner" for h in spec["targets"]]
    for pg, k in sorted(side):
        rows = [r for r in table if r["programme"] == pg and r["shot"] == k]
        if not rows:
            continue
        w = tasks[pg]
        with np.load(parent / "fit" / pg / (k + ".npz")) as z:
            delta = z["delta"][pj.NC :]
        obj, scene = pa.context(w, spec["targets"])
        _, c = camera(w, k, parent, spec)
        obs = pp.selected(src / pg / "shape.csv", k, spec["targets"])
        for variant, d in [("prior", delta), *rollback(delta, step)]:
            f = scene.shifted(obj, d)
            coordinates = pp.discrepancy(pp.extrema(obs, f, c), f, c)
            offsets = {(o["pts"], o["label"]): v[0] for o, v in zip(obs, coordinates)}
            for r in rows:
                x, y = (offsets[r["pts"], h] for h in targets)
                mean = 0.5 * (x + y)
                gap = y - x
                if variant == "prior":
                    require(
                        np.allclose([mean, gap], [float(r["common"]), float(r["gap"])], atol=1e-5),
                        "counterfactual alignment",
                    )
                result.append(
                    dict(
                        programme=pg,
                        shot=k,
                        pts=int(r["pts"]),
                        variant=variant,
                        common=mean,
                        gap=gap,
                        edge=float(r["edge"]),
                        minus_edge=mean - float(r["edge"]),
                    )
                )
    return result


def arc_review(ctx, dest):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    carry = read(out / "arc_index.json")
    field_step = None
    scores = defaultdict(list)
    points = []
    for pg, k in groups:
        name = pg + "/" + k + "_arc.npz"
        if name not in carry:
            continue
        require(digest(out / name) == carry[name], "changed main-view samples")
        w = tasks[pg]
        a = im.arc_packet(out / name)
        with np.load(src / pg / (k + "_packet.npz")) as z:
            data = {h: z[h][a.index] for h in pj.MATERIAL}
        columns = dict(anchor=abs(a.e), depth=abs(a.before))
        for tag, where in (("prior", parent), ("ring", out), ("joint", dest)):
            f, c = camera(w, k, where, spec)
            require(np.array_equal(c.pts[a.frame], a.pts), "replay arc sample times")
            with np.load(where / "fit" / pg / (k + ".npz")) as z:
                station = z["station"][a.index]
                columns[tag] = abs(z["err"][a.index])
            readings = []
            for signal in a.measured:
                uv = a.uv + a.normal * signal[:, 0, None]
                r = residuals(f, dict(data, uv=uv), c, init=station)
                readings.append(r["err"])
            columns[tag + "_reread"] = abs(np.mean(readings, axis=0))
        require(np.array_equal(columns["depth"], columns["prior"]), "changed prior observations")
        del columns["depth"]
        # Counterfactuals at the same row times. Use a full rolling projection with the earlier camera.
        f, c = camera(w, k, parent, spec)
        z = arrays(parent / "fit" / pg / (k + ".npz"))
        obj, scene = pa.context(w, spec["targets"])
        delta = z["delta"][pj.NC :]
        diff = a.step[-len(delta) :]
        require(field_step is None or np.array_equal(diff, field_step), "different common field")
        field_step = diff
        for h, revert in rollback(delta, diff):
            alt = scene.shifted(obj, revert)
            columns[h] = abs(residuals(alt, data, c, init=z["station"][a.index])["err"])
        for pid in np.unique(a.pid):
            label = a.labels[pid]
            j = np.flatnonzero(a.pid == pid)
            for tag, val in columns.items():
                take = j[a.used[j]] if tag.endswith("_reread") else j
                require(np.isfinite(val[take]).all(), "missing arc point")
                for shot in (k, "all"):
                    scores[pg, shot, label, tag].append(val[take])
            if label != spec["targets"][1] + ":outer":
                continue
            for i in np.unique(a.frame[j]):
                ix = j[(a.frame[j] == i) & a.used[j]]
                if not len(ix):
                    continue
                points.append(
                    dict(
                        programme=pg,
                        shot=k,
                        pts=int(c.pts[i]),
                        label=label,
                        n=len(ix),
                        x=np.median(a.uv[ix, 0]),
                        y=np.median(a.uv[ix, 1]),
                        **{h: np.percentile(value[ix], 95) for h, value in columns.items()},
                    )
                )
    result = [
        dict(programme=pg, shot=k, label=label, variant=tag, **summary(np.concatenate(pool)))
        for (pg, k, label, tag), pool in scores.items()
    ]
    csv_file(dest / "arc_scores.csv", result)
    require(field_step is not None, "empty arc comparison")
    csv_file(dest / "side_rollback.csv", side_effects(ctx, field_step))
    csv_file(dest / "arc_frames.csv", points)
    return [r for r in result if r["shot"] == "all"], points


def cases(tasks, events, points):
    focus = []
    for pg in tasks:
        arcs = [r for r in points if r["programme"] == pg and r["n"] >= 8]
        if arcs:
            for pick, title in ((min, "主机外圈复读改善最大"), (max, "主机外圈复读增量最大")):
                r = pick(arcs, key=lambda s: s["joint_reread"] - s["prior_reread"])
                focus.append(dict(programme=pg, shot=r["shot"], pts=r["pts"], label=r["label"], reason=title))
        support = Counter(
            (e["shot"], int(e["pts"]), e["label"])
            for e in events
            if e["programme"] == pg and e.get("mark") and e.get("second")
        )
        if not support:
            support = Counter(
                (e["shot"], int(e["pts"]), e["label"]) for e in events if e["programme"] == pg and e.get("mark")
            )
        for (k, t, label), n in support.most_common(1):
            focus.append(dict(programme=pg, shot=k, pts=t, label=label, reason="跨节目暗纹与邻线"))
    return focus


def mark_example(ctx, dest, pg, w, key, items, lookup, models, files, examples):
    from html import escape

    k, t, label = key
    row = lookup[pg, t]
    a = arrays(ctx[-1] / pg / (k + "_mark.npz"))
    f, c = camera(w, k, dest, ctx[3])
    raw = cv2.imread(str(dest / (row["key"] + "_raw.png")))
    uv = np.array([[r["x"], r["y"]] for r in items])
    origin = np.rint(np.median(uv, axis=0) - [320, 80]).clip(0, [1280, 920]).astype(int)
    x, y = origin
    crop = raw[y : y + 160, x : x + 640].copy()
    z = crop.astype("f")
    overlay = np.clip(145.0 + 7.0 * (z - cv2.GaussianBlur(z, (0, 0), 2.0, sigmaY=8.0)), 0.0, 255.0).astype("uint8")
    xyz = f.exact(f.keys[items[0]["original"]], np.linspace(0.0, 1.0, 1200))
    dr.draw_path(overlay, f, c, t, xyz, origin, (0, 150, 250))
    for s in models[label]:
        line = knots(s, exclude=pg) / w["metres"]
        dr.draw_path(overlay, f, c, t, np.c_[line, np.zeros(len(line))], origin, (55, 212, 10))
    for pt, e in zip(uv, items):
        cv2.circle(overlay, tuple(np.rint(pt - origin).astype(int)), 2, (5, 5, 235), -1, cv2.LINE_AA)
        if e["second"]:
            i = e["mark_index"]
            second = a["line_uv"][i] + e["second_offset"] * a["line_normal"][i]
            cv2.circle(overlay, tuple(np.rint(second - origin).astype(int)), 2, (255, 245, 0), -1, cv2.LINE_AA)
    file = dest / f"mark_{len(files):02d}.png"
    require(cv2.imwrite(str(file), np.hstack((crop, overlay))), "mark crop")
    files.append(file)
    title = escape(f'{pg}　{k}　{row["time"]}　PTS {t}　{label}')
    examples.append(
        f'<button data-revisit="{row["key"]}">{title}</button>'
        f'<img style="width:100%" src="{file.name}" alt="{title}">'
    )


def panel(ctx, dest, result, photos, events):
    from html import escape

    def fmt(value):
        return "—" if value is None else f"{value:.2f}"

    models = read(dest / "ridges.json")
    target = ctx[3]["targets"][1] + ":outer"
    trials = pp.rows(dest / "side_rollback.csv")
    fixed = pp.rows(dest / "previous_runs.csv")
    lookup = {(r["programme"], int(r["pts"])): r for r in photos}
    files = []
    examples = []
    rows = []
    rollbacks = []
    details = []
    for pg, w in ctx[0].items():
        name = escape(pg)
        values = {
            r["variant"]: r["p95"] for r in result["main_arcs"] if r["programme"] == pg and r["label"] == target
        }
        tags = ("anchor", "prior", "joint", "prior_reread", "joint_reread")
        rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{fmt(values.get(h))}</td>" for h in tags) + "</tr>")
        m = result["mark_scores"][pg]
        h = result["material"][pg]
        undo = [
            abs(float(r["minus_edge"])) for r in trials if r["programme"] == pg and r["variant"] == "undo_centres"
        ]
        if undo:
            rollbacks.append(
                f'<p>{name}　固定上轮相机，单独撤销两圈圆心改动时，主机外圈 P95 为 '
                f'{fmt(values.get("undo_centres"))} 像素，副机双圈与竖边相对偏差中位数为 '
                f'{fmt(np.median(undo))} 像素。</p>'
            )
        earlier = [r for r in fixed if r["programme"] == pg and int(r["high"]) >= 6]
        before = sum(int(r.get("prior_with_ridge",r["prior_reassigned"])) >= 6 for r in earlier)
        after = sum(int(r["with_ridge_high"]) >= 6 for r in earlier)
        details.append(
            f'<p>{name}　{m["used"]} / {m["candidates"]} 点符合暗纹条件，分布在 {m["frames"]} 次曝光。'
            f'相同读点到原线的中位距离 {fmt(m["original"]["p50"])} 像素，到另一节目暗纹的中位距离 '
            f'{fmt(m["independent"]["p50"])} 像素。双窗分别复读，取较大距离的 P95 为 '
            f'{fmt(m["independent_repeat"]["p95"])} 像素。另见邻线 {m["second"]} 点。'
            f'按上轮固定的 {len(earlier)} 段逐一复核，上轮改绑后仍有 {before} 段超标，本轮剩 {after} 段。'
            f'按本轮圈边解检出的片段，原标签、常规改绑、加入暗纹后仍有至少六次曝光达到 6 像素的片段依次为 '
            f'{h["same_label_high"]}、{h["reassigned_high"]}、{h["with_ridge_high"]} 段。</p>'
        )
        bucket = defaultdict(list)
        for e in events:
            if e["programme"] == pg and e.get("mark") and (pg, e["pts"]) in lookup:
                bucket[e["shot"], e["pts"], e["label"]].append(e)
        if not bucket:
            continue
        most = max(bucket, key=lambda key: (sum(e["second"] for e in bucket[key]), len(bucket[key])))
        mark_example(ctx, dest, pg, w, most, bucket[most], lookup, models, files, examples)
        # Show the peak of the longest original failure as well as the clearest double stripe.
        for item in sorted(earlier, key=lambda r: -int(r["high"])):
            key = (item["shot"], int(item["pts"]), item["label"])
            if key in bucket:
                if key != most:
                    mark_example(ctx, dest, pg, w, key, bucket[key], lookup, models, files, examples)
                break
    return (
        "<h2>主机 "
        + escape(target)
        + " 与副机景深</h2><p>固定上一轮的共同场地。各列为同批原画点的绝对误差 P95，单位为像素。"
        "末两列只比较两窗都能稳定读出的子集。</p>"
        '<div class="scroll"><table><thead><tr><th>节目</th><th>景深修正前</th><th>上轮</th><th>本轮</th>'
        '<th>上轮复读</th><th>本轮复读</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
        + "".join(rollbacks)
        + '<p><a href="side_rollback.csv">逐帧对照圆心、半径与整套场地回退结果</a></p>'
        "<h2>跨节目重复的暗纹</h2><p>只在各节目都有足够原片支持的位置建模，缺口保留。原读点保留 5% 权重，"
        "另按两节目合并得到的暗纹补充弱约束。以另一节目单独估计的横向位置复核，邻线只用于检查。</p>"
        + "".join(details)
        + "<p>左为原画，右为增强对比度后的同一区域。橙线为原冰线，绿色为另一节目估计的暗纹，"
        "红点为原始读数，青点为另行读出的邻线。点击标题可定位整帧。</p>" + "".join(examples)
    ), files
