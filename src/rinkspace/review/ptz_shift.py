"""Repeat native ice measurements at different image scales and replay identical readings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np

from . import ptz_balance as pb, ptz_parallax as pp, ptz_joint as ji, ptz_quality as pq
from .ptz_inputs import require, digest, frames, read
from .ptz_geometry import field, residuals
from .ptz_report import csv_file
from .ptz_replay import arrays
from .ptz_audit import save_json
from ..session.ptz_experiment import save_arrays


def sample(y, xy, masks):
    """Do not interpolate through masked pixels, pad out-of-frame samples with an invalid value."""
    u, v = xy[..., 0], xy[..., 1]
    require(xy.shape[-1] == 2, "pixel coordinates")
    a = cv2.remap(y, xy.reshape(-1, xy.shape[-2], 2).astype("f"), None, cv2.INTER_LINEAR).reshape(u.shape)
    a[(u < 1) | (v < 1) | (u > 1918) | (v > 1078)] = 0
    for x0, y0, x1, y1 in masks:
        a[(u >= x0 - 1) & (v >= y0 - 1) & (u <= x1 + 1) & (v <= y1 + 1)] = 0
    return a


def repeat_shapes(w, k, src, out, spec):
    """Test both tips and the full ellipse on two resampled windows, centred on the registration."""
    pg = w["scope"]["programme_id"]
    obs = pp.selected(src / pg / "shape.csv", k, spec["targets"] + spec["controls"])
    if not obs:
        return []
    c = pb.load_camera(w, k, pb.seed_camera(w, k), "solution")
    boxes, _ = pb.occluders(w, c.pts)
    idx = np.array([int(r["i"]) for r in obs])
    require(np.array_equal(c.pts[idx], [int(r["pts"]) for r in obs]), "contour clock")
    scales = (0.92, 1.10)
    raw = np.empty((len(obs), len(scales), 47, 201), np.uint8)
    gx, gy = np.meshgrid(np.linspace(-1.58, 1.58, 201), np.linspace(-1.6, 1.6, 47))
    results = []
    first = idx.min()
    for j, planes, _ in frames(w, c.pts[first : idx.max() + 1]):
        i = j + first
        for m in np.flatnonzero(idx == i):
            r = obs[m]
            x, y, rx, ry, slope = (float(r[h]) for h in ("x", "y", "rx", "ry", "slope"))
            row = dict(
                programme=pg,
                shot=k,
                pts=c.pts[i],
                label=r["label"],
                i=i,
                x=x,
                y=y,
                rx=rx,
                ry=ry,
                slope=slope,
                original_dx=float(r["dx"]),
            )
            valid = True
            for z, (h, s) in enumerate(zip(("small", "large"), scales)):
                xx = x + s * rx * gx
                yy = y + s * ry * gy + slope * (xx - x)
                pixels = sample(planes[0], np.stack([xx, yy], axis=-1), boxes[i] + w["hud"])
                raw[m, z] = pixels
                fit = pp.fit_shape(pixels.astype("f"), dict(rx=rx * s, ry=ry * s, slope=slope))
                if fit is None:
                    valid = False
                    continue
                valid &= (
                    fit["amp"] >= 10
                    and fit["rel_noise"] < 0.115
                    and fit["visible"] >= 0.8
                    and fit["min_side"] >= 0.75
                    and abs(fit["shear"]) < 0.35 * ry
                    and 0.031 < fit["blur_y"] / (ry * s) < 0.38
                    and fit["blur_x"] / (rx * s) < 0.22
                )
                for key in ("dx", "dy", "amp", "noise", "min_side", "blur_x"):
                    row[h + "_" + key] = fit[key]
                row[h + "_dw"] = fit["dw"] + 2 * (s - 1) * rx
                row[h + "_dh"] = fit["dh"] + 2 * (s - 1) * ry
            row["status"] = "insufficient"
            if valid:
                diff = np.array([row["small_" + key] - row["large_" + key] for key in ("dx", "dy", "dw", "dh")])
                row["status"] = "consistent" if (abs(diff) <= [2.0, 0.6, 4.0, 1.2]).all() else "disagree"
                for key in ("dx", "dy", "dw", "dh"):
                    row[key] = 0.5 * (row["small_" + key] + row["large_" + key])
            results.append(row)
    save_arrays(
        out / pg / (k + "_contours.npz"),
        source=w["source_sha256"],
        pts=c.pts[idx],
        frame=idx,
        label=[r["label"] for r in obs],
        raw=raw,
        scales=scales,
        grid=w["grid_hash"],
    )
    return results


def ice_groups(previous, local, older=(), persistent=()):
    """Union of warnings. Keep the full source membership even for regions that stopped triggering."""
    records = defaultdict(dict)
    for key, table in (("earlier", older), ("previous", previous), ("current", local), ("persistent", persistent)):
        for r in table:
            if r["layer"] != "ice":
                continue
            group = records[r["programme"], r["shot"]]
            item = group.setdefault(
                (int(r["pts"]), int(r["path"]), r["axis"]),
                dict(label=r["label"], n=int(r["n"]), earlier=0, previous=0, current=0, persistent=0),
            )
            require(item["label"] == r["label"] and item["n"] == int(r["n"]), "region mapping changed")
            item[key] = 1
    return records


def region_indices(a, pts, keys, groups, ids):
    n = int(a["primary"])
    valid = ~a["fixed"][:n]
    valid[ids] = False
    axis = np.argmax(abs(a["normal"][:n]), axis=1)
    frame = a["frame"][:n]
    path = a["path"][:n]
    stride = int(path.max()) + 1
    index = (frame.astype(np.int64) * stride + path) * 2 + axis
    order = np.argsort(index, kind="stable")
    code = index[order]
    indices = []
    for t, p, h in keys:
        i = np.searchsorted(pts, t)
        require(i < len(pts) and pts[i] == t and 0 <= p < stride, "invalid source address")
        key = (i * stride + p) * 2 + "xy".index(h)
        ix = order[np.searchsorted(code, key) : np.searchsorted(code, key, "right")]
        ix = ix[valid[ix]]
        require(len(ix) == groups[t, p, h]["n"] and len(ix) > 0, "source group membership")
        indices.append(ix)
    return np.concatenate(indices), np.repeat(np.arange(len(keys)), list(map(len, indices)))


def strip_reading(raw, family, scale):
    """Read three adjacent strips per window. Lines require two flanks, circles a signed transition."""
    line = family == pq.LINE
    require(np.isin(family, [pq.LINE, pq.RISE, pq.FALL, pq.CONTOUR]).all(), "ice reading family")
    v = pq.blur(raw.astype("f"))
    result = np.zeros((len(v), 6))
    strong = np.zeros(len(v), bool)
    clear = strong.copy()
    if line.any():
        result[line], strong[line], clear[line] = pq.line_readings(v[line])
        # On a low-contrast thin stripe additionally require an isolated two-sided dip.
        ix = np.flatnonzero(line & ~strong)
        if len(ix):
            from .ptz_ice import dark_stripes

            pos, width, amp, ok = dark_stripes(v[ix].reshape(-1, pq.W))
            m = pos.reshape(-1, 3)
            agree = ok.reshape(-1, 3).all(1) & (np.ptp(m, axis=1) <= 1.5) & (abs(np.median(m, axis=1)) < 8)
            result[ix, 0] = np.median(m, axis=1)
            result[ix, 1] = np.median(amp.reshape(-1, 3), axis=1)
            result[ix, 2] = np.median(width.reshape(-1, 3), axis=1)
            clear[ix] = strong[ix] = agree
    edge = ~line
    if edge.any():
        result[edge], strong[edge], clear[edge] = pq.edge_readings(v[edge], family[edge], None, None)
    # Never use a partial shoulder contrast across a mask boundary.
    safe = (raw > 96).all((1, 2)) & (raw < 235).all((1, 2))
    result[:, [0, 2]] *= np.broadcast_to(scale, (len(v),))[:, None]
    return result, safe, strong, clear


def agree_strips(short, long, line):
    a, b = short[0], long[0]
    supported = np.logical_and.reduce([*short[1:], *long[1:]])
    repeat = abs(a[:, 0] - b[:, 0]) <= 1.25
    repeat &= ~line | (abs(a[:, 2] - b[:, 2]) <= np.maximum(2.0, 0.25 * (a[:, 2] + b[:, 2]) * 0.5))
    return supported, supported & repeat


def ice_samples(w, k, c, a, ix):
    """Measure two native cross-sections without selecting a peak from a candidate projection."""
    with np.load(w["out"] / (k + "_final_data.npz")) as z:
        require(
            str(z["source_sha256"]) == w["source_sha256"]
            and all(np.array_equal(z[h][ix], a[h]) for h in ("path", "frame", "uv", "normal")),
            "source pixels changed",
        )
        family = z["family"][ix]
        profile = z["profile_index"][ix]
        ambiguous = z["ring_ambiguous"][ix].astype(bool)
    boxes, _ = pb.occluders(w, c.pts)
    # Offset both tangential grids from the original centre strip. Change the normal search extent too.
    width = np.zeros(len(ix))
    direct = (family == pq.LINE) & (profile >= 0)
    with np.load(w["out"] / (k + "_source.npz")) as z:
        require(np.array_equal(z["frame"][profile[direct]], a["frame"][direct]), "profile time")
        width[direct] = z["stats"][profile[direct], 2]
    # The registered width is a search scale only. Both shoulders must be measured afresh.
    require(np.isfinite(width).all(), "invalid ice width")
    scales = np.maximum(np.array([0.70, 1.05])[:, None], width[None, :] / np.array([17.0, 12.0])[:, None])
    raw = np.zeros((2, len(ix), 3, pq.W), np.uint8)
    first = int(a["frame"].min())
    for j, planes, _ in frames(w, c.pts[first : int(a["frame"].max()) + 1]):
        i = first + j
        use = np.flatnonzero(a["frame"] == i)
        if not len(use):
            continue
        v = a["normal"][use, None, None, :]
        t = v[..., ::-1] * [1, -1]
        for z, (scale, offsets) in enumerate(zip(scales, ((-3.0, -1.0, 2.0), (-5.0, 1.0, 4.0)))):
            xy = (
                a["uv"][use, None, None, :]
                + v * scale[use, None, None, None] * pq.GRID[None, None, :, None]
                + t * np.array(offsets)[None, :, None, None]
            )
            raw[z, use] = sample(planes[0], xy, boxes[i] + w["hud"])
    trials = [strip_reading(r, family, s) for r, s in zip(raw, scales)]
    line = family == pq.LINE
    supported, used = agree_strips(*trials, line)
    # The two windows may see the very same stripe of ring paint. Never certify a disputed line this way.
    ambiguous &= line
    used &= ~ambiguous
    supported &= ~ambiguous
    measurements = np.stack([t[0] for t in trials])
    return family, profile, ambiguous, width, scales, raw, trials, supported, used, measurements


def ice_windows(w, k, src, parent, out, groups, *, horizontal=False):
    """Review registered ice alerts against native luminance. Candidate motion never selects a peak."""
    from ..session.ptz_parallax import context
    from ..session.ptz_joint import NC

    pg = w["scope"]["programme_id"]
    c = pb.load_camera(w, k, pb.seed_camera(w, k), "solution")
    keys = sorted(groups)
    with np.load(src / pg / (k + "_packet.npz")) as z:
        ids = z["ids"]
        ix, gid = region_indices(z, c.pts, keys, groups, ids)
        a = {h: z[h][ix] for h in ("frame", "uv", "normal", "path", "station", "radius", "fixed")}
    family, profile, ambiguous, width, scales, raw, trials, supported, used, measurements = ice_samples(w, k, c, a, ix)
    line = family == pq.LINE
    observed = a["uv"].copy()
    # Both windows corroborate the same profile and share a single information budget.
    a["row"] = np.arange(len(ix))
    a["keep"] = np.ones(len(ix), bool)
    targets = read(parent / "candidate.json")["targets"]
    obj, scene = context(w, targets)
    models = {"base": (obj.f, c)}
    for variant, path in (("prior", parent), ("joint", out)):
        if horizontal and variant == "joint":
            continue
        with np.load(path / pg / (k + "_replay_joint.npz")) as z:
            require(str(z["grid"]) == w["grid_hash"] and np.array_equal(z["pts"], c.pts), "ice review clock")
            models[variant] = (scene.shifted(obj, z["delta"][NC:]), replace(c, rig=z["rig"], ctrl=z["ctrl"]))
    if horizontal:
        require(line.all(), "unexpected contour in horizontal line review")
        uv = observed + measurements[:, :, 0].mean(0)[:, None] * a["normal"]
        offsets = {v: horizontal_offset(f, cam, a, uv) for v, (f, cam) in models.items()}
        save_arrays(
            out / pg / (k + "_line_x.npz"),
            source=w["source_sha256"],
            grid=w["grid_hash"],
            pts=c.pts[a["frame"]],
            path=a["path"],
            index=ix,
            profile=profile,
            normal=a["normal"],
            frame=a["frame"],
            station=a["station"],
            radius=a["radius"],
            original=observed,
            uv=uv,
            scales=scales,
            measurements=measurements,
            raw=raw,
            flags=np.array([r[1:] for r in trials]),
            ambiguous=ambiguous,
            supported=supported,
            used=used,
            **offsets,
        )
        return
    errors = {}
    for tag, m in zip(("short", "long"), measurements):
        a["uv"] = observed + m[:, 0:1] * a["normal"]
        for v, (f, cam) in models.items():
            f.core.motion_projection_threads = 2
            err = residuals(f, a, cam)["err"]
            require(np.isfinite(err[used]).all(), "invalid reread")
            errors[tag + "_" + v] = err
    save_arrays(
        out / pg / (k + "_icecheck.npz"),
        grid=w["grid_hash"],
        source=w["source_sha256"],
        pts=c.pts[a["frame"]],
        index=ix,
        group=gid,
        frame=a["frame"],
        path=a["path"],
        family=family,
        profile=profile,
        uv=observed,
        width=width,
        normal=a["normal"],
        scales=scales,
        raw=raw,
        measurements=measurements,
        flags=np.array([r[1:] for r in trials]),
        ambiguous=ambiguous,
        supported=supported,
        used=used,
        **errors,
    )
    result = []
    for j, key in enumerate(keys):
        t, p, h = key
        members = gid == j
        accept = members & used
        n = accept.sum()
        enough = max(3, int(np.ceil(0.5 * members.sum())))
        material = "line" if line[members].all() else ("arc" if (family[members] == pq.CONTOUR).all() else "ring")
        require(np.unique(family[members]).size == 1, "mixed ice identity")
        status = (
            "consistent"
            if n >= enough
            else ("disagree" if (supported & members).sum() >= enough else "insufficient")
        )
        entry = dict(
            programme=pg,
            shot=k,
            pts=t,
            path=p,
            axis=h,
            material=material,
            **groups[key],
            status=status,
            usable=int(n),
            supported=int((supported & members).sum()),
            ambiguous=int(ambiguous[members].sum()),
            x=observed[members, 0].mean(),
            y=observed[members, 1].mean(),
        )
        if status == "consistent":
            entry["movement"] = np.median(abs(measurements[:, accept, 0].mean(0)))
            for name, err in errors.items():
                entry[name] = np.median(abs(err[accept]))
            for name in models:
                entry[name] = np.median(
                    abs((errors["short_" + name][accept] + errors["long_" + name][accept]) * 0.5)
                )
            entry["change"] = entry["joint"] - entry["prior"]
            entry["vs_registered"] = entry["joint"] - entry["base"]
        result.append(entry)
    return result


def confirmed_contours(tasks, spec, out, cameras, proposals):
    """Reproject both-window consensus in absolute pixels. Preserve all original observations separately."""
    from ..session.ptz_parallax import context
    from ..session.ptz_joint import NC

    results = []
    active = defaultdict(list)
    for r in pp.rows(out / "contours.csv"):
        if r["status"] == "consistent":
            active[r["programme"], r["shot"]].append(r)
    for (pg, k), obs in active.items():
        w = tasks[pg]
        obj, scene = context(w, spec["targets"])
        for name in ("base", "prior", "joint"):
            if name == "base":
                f = obj.f
                c = pb.load_camera(w, k, pb.seed_camera(w, k), "solution")
            else:
                f = scene.shifted(obj, proposals[name][pg, k][NC:])
                c = cameras[pg, k, name]
            err = pp.discrepancy(pp.extrema(obs, f, c), f, c)
            for r, d in zip(obs, err):
                role = "target" if r["label"].split(":")[0] in spec["targets"] else "control"
                results.append(
                    dict(
                        programme=pg,
                        shot=k,
                        mount=w["shots"][k]["mount"],
                        pts=int(r["pts"]),
                        label=r["label"],
                        variant=name,
                        method="repeat",
                        role=role,
                        **dict(zip(("dx", "dy", "dw", "dh"), d)),
                    )
                )
    csv_file(out / "repeat.csv", results)
    return results


def lateral(records, targets, side):
    """Report translation of simultaneous circles separately from the distribution of single centres."""
    from .ptz_report import summary

    projected = defaultdict(list)
    rows = []
    for r in records:
        if (r["programme"], r["shot"]) not in side or r["role"] != "target":
            continue
        key = r["programme"], r["method"], r["variant"]
        for h in ("dx", "dy", "dw"):
            if r.get(h, "") != "":
                projected[(*key, h)].append(float(r[h]))
        projected[(*key, r["label"])].append(float(r["dx"]))
        rows.append(dict(r, dx=float(r["dx"]), dw=float(r["dw"]), pts=int(r["pts"])))
    for r in pp.pairs(rows, targets):
        key = r["programme"], r["method"], r["variant"]
        projected[(*key, "common")].append(0.5 * (r["first_dx"] + r["second_dx"]))
        projected[(*key, "gap")].append(r["gap"])
    return [
        dict(programme=pg, method=m, variant=v, metric=h, signed=np.median(vals), **summary(np.abs(vals)))
        for (pg, m, v, h), vals in projected.items()
    ]


def synchronous(pairs, edges, lines, side):
    """Compare signed horizontal offsets only on the same camera and native exposure."""

    def key(r):
        return r["programme"], r["shot"], int(r["pts"])

    borders, stripes = defaultdict(list), defaultdict(list)
    for r in edges:
        borders[key(r)].append(r)
    for r in lines:
        if r["status"] == "consistent":
            stripes[key(r)].append(r)
    records, groups = [], defaultdict(list)
    seen = set()
    for r in pairs:
        pg, k, t = pos = key(r)
        if (pg, k) not in side or r["method"] != "shape":
            continue
        v = r["variant"]
        require((pos, v) not in seen, "duplicate simultaneous pair")
        seen.add((pos, v))
        common = 0.5 * (float(r["first_dx"]) + float(r["second_dx"]))
        row = dict(programme=pg, shot=k, pts=t, variant=v, common=common, gap=float(r["gap"]))
        for title, source in (("edge", borders[pos]), ("line", stripes[pos])):
            row[title + "_n"] = len(source)
            row[title + "_labels"] = " / ".join(sorted({s["label"] for s in source}))
            if source:
                offset = np.median([float(s[v]) for s in source])
                row[title] = offset
                row["minus_" + title] = common - offset
        records.append(row)
        groups[pg, k, v].append(row)
    summary = []
    for (pg, k, v), rows in sorted(groups.items()):
        paired = [r for r in rows if "edge" in r]
        item = dict(
            programme=pg,
            shot=k,
            variant=v,
            pairs=len(rows),
            edges=len(paired),
            lines=sum("line" in r for r in rows),
        )
        if paired:
            for h in ("common", "edge", "minus_edge"):
                item[h] = np.median([r[h] for r in paired])
            item["opposite"] = sum(int(r["common"] * r["edge"] < 0) for r in paired)
        summary.append(item)
    return records, summary


def check_ice(tasks, src, parent, out, previous, local, workers, persistent):
    from concurrent.futures import ThreadPoolExecutor

    groups = ice_groups(previous, local, pp.rows(src / "regressions.csv"), persistent)
    with ThreadPoolExecutor(min(workers, 2)) as pool:
        jobs = [
            pool.submit(ice_windows, tasks[pg], k, src, parent, out, items) for (pg, k), items in groups.items()
        ]
        rows = [v for job in jobs for v in job.result()]
    csv_file(out / "icecheck.csv", rows)
    return rows


def stats_for(rows):
    consistent = [r for r in rows if r["status"] == "consistent"]
    return dict(
        total=len(rows),
        consistent=len(consistent),
        insufficient=sum(r["status"] == "insufficient" for r in rows),
        disagree=sum(r["status"] == "disagree" for r in rows),
        better=sum(int(r["change"] <= -2.0) for r in consistent),
        worse=sum(int(r["change"] >= 2.0) for r in consistent),
        vs_registered=sum(int(r["vs_registered"] >= 2.0) for r in consistent),
    )


def collect(tasks, groups, tie, spec, ref, src, parent, out, workers, *, border_source=None, earlier_runs=()):
    from shutil import copyfile
    from ..session import ptz_parallax as pa

    qs, _, files = pa.system(tasks, spec["targets"], ref)
    require(files == read(ref / "normals.json"), "comparison input")
    shapes = []
    for pg in tasks:
        copyfile(src / pg / "shape.csv", out / pg / "shape.csv")
        shapes += pp.rows(out / pg / "shape.csv")
    persistent = []

    def inspect(pg, k, z, packet, states):
        for variant in ("prior", "joint"):
            for item in persistent_rows(pg, k, z, packet, states[variant]["err"]):
                persistent.append(dict(variant=variant, **item))

    parts = pb.read_trials(
        tasks, groups, tie, spec, ref, src, out, qs, dict(joint="fit"), parent=parent, inspect=inspect,
        border_source=border_source, joint_field=border_source is not None
    )
    csv_file(out / "persistent.csv", persistent)
    counts, replay, proposals, cameras, edges, previous, local, motion, coincident, alerts = parts
    print("replayed", len(counts), "shots", "regional alerts", len(previous), len(local), flush=True)
    ji.export_candidate(tasks, spec, out, proposals, cameras, history="fit")
    pp.screen(tasks, spec, qs, proposals, out, cameras=cameras)
    side = {g for g, h in groups.items() if h[1] in tie}
    repeated = confirmed_contours(tasks, spec, out, cameras, proposals)
    metrics = lateral(pp.rows(out / "measurements.csv") + repeated, spec["targets"], side)
    csv_file(out / "lateral.csv", metrics)
    scores = pp.view_scores(out)
    ice = check_ice(tasks, src, parent, out, previous, local, workers, [*persistent, *earlier_runs])
    runs = persistent_review(persistent, ice)
    csv_file(out / "runs.csv", runs)
    borders = pb.check_alerts(tasks, parent, out, previous, local, prior_suffix="_replay_joint.npz")
    summary = {name: stats_for([r for r in ice if r["material"] == name]) for name in ("line", "ring", "arc")}
    summary["vertical"] = stats_for(borders)
    alerts_only = [r for r in ice if r["earlier"] or r["previous"] or r["current"]]
    stats = {h: sum(v[h] for v in counts) for h in ("primary", "archive", "exposures", "intervals")}
    stats.update(sampled=len(shapes), accepted=sum(int(r["accepted"]) for r in shapes), held_out=0)
    valid = sum(
        r["n"]
        for r in replay
        if r["variant"] == "joint" and r["part"] == "flow" and r["mount"] == "all" and r["shot"] == "all"
    )
    flow = sum((r["programme"], r["shot"]) in side for r in edges)
    result = dict(
        counts=stats,
        flow=valid,
        secondary_shots=len(side),
        verticals=len(edges),
        added_scans=flow * 5,
        previous=len(previous),
        flagged=len(local),
        flagged_exposures=len({(r["programme"], int(r["pts"])) for r in local}),
        controls_and_targets=len(pp.rows(out / "contours.csv")),
        repeated_targets_and_controls=len(repeated) // 3,
        checks=summary,
        regional_ice=stats_for(alerts_only),
        persistent_ice=stats_for([r for r in ice if r["persistent"]]),
        runs=len(runs),
        sustained=sum(r["high"] >= 6 for r in runs),
        parameters="candidate.json",
        parent=digest(parent / "result.json"),
    )
    print("source review", result, flush=True)
    focus = pb.focus_rows(tasks, tie, groups, local, previous, edges)
    seen = set()
    for r in runs:
        pg = r["programme"]
        mount = tasks[pg]["shots"][r["shot"]]["mount"]
        if r["high"] >= 6 and (pg, mount) not in seen:
            focus.append(dict(r, reason="持续偏差较长"))
            seen.add((pg, mount))
    for pg in tasks:
        for name in ("ring", "line"):
            available = [
                r
                for r in ice
                if r["programme"] == pg
                and r["status"] == "consistent"
                and r["material"] == name
                and (r["programme"], r["shot"]) in side
            ]
            if available:
                for key, title in ((min, "复读改善最大"), (max, "复读变化另一端")):
                    focus.append(dict(key(available, key=lambda v: v["change"]), reason=title))
    result["line_x"] = [
        row for row in line_checks(tasks, side, spec, cameras, proposals, out,
                                   update_prior=border_source is not None) if row["label"] == "all"
    ]
    paired, result["synchronous"] = synchronous(
        pp.rows(out / "pairs.csv"), edges, pp.rows(out / "line_x.csv"), side
    )
    csv_file(out / "synchronous.csv", paired)
    for pg, k in sorted(side):
        concurrent = [
            r for r in paired if (r["programme"], r["shot"], r["variant"]) == (pg, k, "joint") and "edge" in r
        ]
        if concurrent:
            peak = max(concurrent, key=lambda r: abs(r["minus_edge"]))
            focus.append(dict(peak, label=peak["edge_labels"], reason="同帧双圈与竖边横偏分歧最大"))
    return qs, proposals, cameras, focus, result, scores, replay, metrics, side, alerts, motion


def persistent_rows(pg, k, z, packet, error):
    """Detect runs of large offsets, even where there is no relative regression."""
    n = int(z["primary"])
    axis = np.argmax(abs(packet["normal"]), axis=1)
    path = z["path"][:n]
    frame = z["frame"][:n].astype(np.int64)
    use = (z["layers"][path] == "ice") & ~packet["fixed"] & ~z["rebound"]
    ii = np.flatnonzero(use)
    if not len(ii):
        return []
    length = len(z["pts"])
    code = (2 * path[ii] + axis[ii]) * (length + 1) + frame[ii]
    keys, size = np.unique(code, return_counts=True)
    order = ii[np.argsort(code, kind="stable")]
    start = np.r_[0, size.cumsum()[:-1]]
    ids = np.flatnonzero(size >= 4)
    # The existing replay convention is six consecutive exposures with a median of at least six pixels.
    med = np.zeros(len(keys))
    for count in np.unique(size[ids]):
        j = ids[size[ids] == count]
        rows = order[start[j, None] + np.arange(count)]
        med[j] = np.median(abs(error[rows]), axis=1)
    select = np.flatnonzero(med >= 6.0)
    result = []
    for seq in np.split(select, np.flatnonzero(np.diff(keys[select]) != 1) + 1):
        if len(seq) < 6:
            continue
        for idx in seq:
            j = order[start[idx]]
            result.append(
                dict(
                    programme=pg,
                    shot=k,
                    layer="ice",
                    path=path[j],
                    axis="xy"[axis[j]],
                    label=z["labels"][path[j]],
                    pts=z["pts"][frame[j]],
                    n=size[idx],
                    p50=med[idx],
                    first=z["pts"][frame[order[start[seq[0]]]]],
                    last=z["pts"][frame[order[start[seq[-1]]]]],
                )
            )
    return result


def panel(tasks, photos, focus, result, metrics, side, alerts, motion):
    from html import escape

    def table(header, rows):
        def line(tag, items):
            return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in items) + "</tr>"

        return (
            '<div class="scroll"><table><thead>'
            + line("th", header)
            + "</thead><tbody>"
            + "".join(line("td", r) for r in rows)
            + "</tbody></table></div>"
        )

    values = []
    motion_rows = []
    for pg, w in tasks.items():
        mounts = {w["shots"][k]["mount"] for name, k in side if name == pg}
        for h, label in (("dx", "单圈横偏"), ("common", "两圈共同横移"), ("gap", "两圈间距"), ("dy", "单圈纵偏")):
            for method, title in (("shape", "原测量"), ("repeat", "双窗复读")):
                rows = {
                    v["variant"]: v
                    for v in metrics
                    if (v["programme"], v["method"], v["metric"]) == (pg, method, h)
                }
                if not rows:
                    continue
                values.append(
                    [
                        pg,
                        label,
                        title,
                        rows["joint"]["n"],
                        *[f"{rows[key][metric]:.2f}" for metric in ("p50", "p95") for key in ("prior", "joint")],
                    ]
                )
        for mt in sorted(mounts):
            for h, label in (("vertical", "快速横摇竖边"), ("ice", "快速横摇冰面"), ("flow", "快速横摇背景运动")):
                rows = {
                    r["variant"]: r
                    for r in motion
                    if (r["programme"], r["mount"], r["part"], r["regime"]) == (pg, mt, h, "fast")
                }
                if rows and all(rows[v]["n"] for v in ("prior", "joint")):
                    motion_rows.append(
                        [pg, mt, label, "P95", *[f'{rows[v]["p95"]:.2f}' for v in ("prior", "joint")]]
                    )
            motion_rows.append(
                [
                    pg,
                    mt,
                    "局部退步",
                    "组数",
                    *[
                        sum(
                            r["groups"]
                            for r in alerts
                            if (r["programme"], r["mount"], r["variant"]) == (pg, mt, v)
                        )
                        for v in ("prior", "joint")
                    ],
                ]
            )
    checks = []
    for name, title in (
        ("line", "冰线中线"),
        ("ring", "靶圈轮廓"),
        ("arc", "球门区弧线"),
        ("vertical", "广告直竖边"),
    ):
        row = result["checks"][name]
        checks.append(
            [
                title,
                *[
                    row[h]
                    for h in (
                        "total",
                        "consistent",
                        "disagree",
                        "insufficient",
                        "better",
                        "worse",
                        "vs_registered",
                    )
                ],
            ]
        )
    for pg in tasks:
        x = {r["variant"]: r for r in result["line_x"] if r["programme"] == pg}
        if x and x["joint"]["n"]:
            values.append(
                [
                    pg,
                    "冰线横偏",
                    "双窗复读",
                    x["joint"]["n"],
                    *[f"{x[key][metric]:.2f}" for metric in ("p50", "p95") for key in ("prior", "joint")],
                ]
            )
    support = "　".join(
        f"{escape(pg)} 覆盖 {r['frames']} 帧，采用 {r['n']} / {r['total']} 条"
        for pg in tasks
        for r in result["line_x"]
        if r["programme"] == pg and r["variant"] == "joint"
    )
    simultaneous = []
    for r in result["synchronous"]:
        version = {"base": "登记", "prior": "上轮", "joint": "本轮"}[r["variant"]]
        simultaneous.append(
            [
                r["programme"],
                r["shot"],
                version,
                r["pairs"],
                r["edges"],
                r["lines"],
                *[f"{r[h]:+.2f}" if h in r else "—" for h in ("common", "edge", "minus_edge")],
                r.get("opposite", "—"),
            ]
        )
    by_key = {(r["programme"], r["pts"]): r for r in photos}
    buttons = []
    for item in focus:
        p = by_key[item["programme"], int(item["pts"])]
        title = (
            p["programme"] + " / " + p["shot"] + "　" + p["time"] + "　" + item["label"] + "　" + item["reason"]
        )
        buttons.append(f'<button data-revisit="{p["key"]}">{escape(title)}</button>')
    return (
        "<h2>副机横移与圈距</h2>"
        "<p>单圈横偏按每个圈分别统计。两圈共同横移取同一曝光两个有符号横偏的平均值，间距误差取它们的差。"
        "冰线横偏取法向以水平方向为主的线宽中点，在其所在图像行求同一条线的投影交点。"
        "先算每次的值，再取绝对值统计。两种窗口共用原片，样本数分开列。单位为原画像素。</p>"
        + table(["节目", "项目", "来源", "数量", "上轮中位数", "本轮中位数", "上轮 P95", "本轮 P95"], values)
        + f"<p>冰线原画复读　{support}</p>"
        + "<h3>双圈同框时，各材料是否要求往同一方向移</h3>"
        "<p>竖边和冰线列分别列出与双圈同帧的曝光数。后四列只取同时看到双圈和竖边的帧，每帧多条竖边先取中位数。"
        "横偏按原画减投影，正数表示网格偏左。差值先按帧相减，再取中位数。方向相反时，整体平移会顾此失彼。</p>"
        + table(
            [
                "节目",
                "镜头",
                "版本",
                "双圈帧",
                "有竖边",
                "有冰线横偏",
                "双圈横偏",
                "竖边横偏",
                "双圈减竖边",
                "反向帧",
            ],
            simultaneous,
        )
        + table(["节目", "机位", "检查", "统计量", "上轮", "本轮"], motion_rows)
        + "<h2>原画双窗口复核</h2>"
        "<p>复查近三轮的冰面退步告警，并核对上轮或本轮连续至少六帧的高残差。"
        "每组对应同一曝光、同一路径和同一主法向。竖边合并上轮和本轮告警。变化列仅计两次读数一致且绝对误差变化至少 2 像素的组。</p>"
        + table(["材料", "合计", "一致", "分歧", "证据不足", "较上轮改善", "较上轮变差", "较登记变差"], checks)
        + f"<p>本轮有 {result['runs']} 段原读数持续偏差。其中 {result['sustained']} 段有至少 6 个曝光通过复读，且误差仍达 6 像素。"
        "重复读到同一明暗变化后，仍要核对它对应的实物。下方可查看各机位持续时间较长的例子。</p>"
        + "<details><summary>查看原片中的重点位置</summary><nav>"
        + "".join(buttons)
        + "</nav></details>"
    )


def report(tasks, groups, tie, spec, ref, src, parent, out, views, workers):
    parts = collect(tasks, groups, tie, spec, ref, src, parent, out, workers)
    qs, proposals, cameras, focus, result, scores, replay, metrics, side, alerts, motion = parts
    photos = pp.gallery(tasks, spec["targets"], qs, proposals, out, views, cameras=cameras, focus=focus)
    section = panel(tasks, photos, focus, result, metrics, side, alerts, motion)
    pp.html(out, spec, tasks, result["counts"], scores, replay, photos, multi=section, balance=True, shift=True)
    result["views"] = len(photos)
    outputs = [
        out / name
        for name in ("inputs.json", "fit.json", "replay.json", "candidate.json", "index.html", "evidence.json")
    ]
    outputs += list(out.glob("*.csv"))
    for pg in tasks:
        for suffix in ("_icecheck.npz", "_edgecheck.npz", "_line_x.npz"):
            outputs += list((out / pg).glob("*" + suffix))
    result["hashes"] = {p.relative_to(out).as_posix(): digest(p) for p in sorted(outputs)}
    save_json(out / "result.json", result)


def horizontal_offset(f, c, a, uv):
    """Intersect the original physical branch with a fixed image row at its native exposure time."""
    error = np.full(len(uv), np.nan)
    for p in np.unique(a["path"]):
        ii = np.flatnonzero(a["path"] == p)
        key = f.keys[p]
        cyclic = f.paths[key]["kind"] == 1
        start = a["station"][ii]
        radius = a["radius"][ii]
        st = start.copy()
        valid = np.isfinite(st)
        for _ in range(7):
            u = st % 1 if cyclic else np.clip(st, 0.0, 1.0)
            xyz, tangent = f.at(key, u)
            q = c.project(f.core, a["frame"][ii], xyz, jac=True)
            d = np.einsum("ijk,ik->ij", q["jacobian_xyz"], tangent)
            delta = uv[ii] - q["uv"]
            valid &= (
                (q["status"] == 0) & (abs(d[:, 1]) >= 0.5 * np.linalg.norm(d, axis=1)) & (abs(d[:, 1]) > 1.0e-6)
            )
            step = np.divide(delta[:, 1], d[:, 1], out=np.zeros(len(ii)), where=valid)
            st = np.clip(st + np.clip(step, -0.05, 0.05), start - radius, start + radius)
        ok = valid & (abs(delta[:, 1]) < 0.01) & np.isfinite(delta[:, 0])
        error[ii[ok]] = delta[ok, 0]
    return error


def capture_lines(tasks, side, src, parent, out):
    """All native, horizontal-sensitive stripe samples. Include sparse and previously well aligned frames."""
    for pg, k in sorted(side):
        w = tasks[pg]
        with np.load(w["out"] / (k + "_final_data.npz")) as a, np.load(src / pg / (k + "_packet.npz")) as z:
            active = (a["family"] == pq.LINE) & ~a["fixed"] & (np.argmax(abs(a["normal"]), axis=1) == 0)
            active[z["ids"]] = False
            entries = np.column_stack([a["pts"][active], a["path"][active]])
        if not len(entries):
            continue
        keys, size = np.unique(entries, axis=0, return_counts=True)
        f = field(w)
        groups = {(t, p, "x"): dict(label=f.paths[f.keys[p]]["label"], n=n) for (t, p), n in zip(keys, size)}
        ice_windows(w, k, src, parent, out, groups, horizontal=True)


def line_checks(tasks, side, spec, cameras, proposals, out, *, update_prior=False):
    """Use identical samples for each comparison, report any failed intersection explicitly."""
    from .ptz_report import summary
    from ..session.ptz_parallax import context
    from ..session.ptz_joint import NC

    records = []
    table = []
    for pg, k in sorted(side):
        path = out / pg / (k + "_line_x.npz")
        if not path.exists():
            continue
        z = arrays(path)
        obj, scene = context(tasks[pg], spec["targets"])
        f = scene.shifted(obj, proposals["joint"][pg, k][NC:])
        c = cameras[pg, k, "joint"]
        require(np.array_equal(c.pts[z["frame"]], z["pts"]), "stripe replay clock")
        if update_prior:
            prior = scene.shifted(obj, proposals["prior"][pg, k][NC:])
            z["prior"] = horizontal_offset(prior, cameras[pg, k, "prior"], z, z["uv"])
        z["joint"] = horizontal_offset(f, c, z, z["uv"])
        for j, index in enumerate(z["index"]):
            errors = {v: z[v][j] for v in ("base", "prior", "joint")}
            good = np.isfinite(list(errors.values())).all()
            state = "consistent" if good else "no_intersection"
            if not z["used"][j]:
                state = "disagree" if z["supported"][j] else "insufficient"
            records.append(
                dict(
                    programme=pg,
                    shot=k,
                    pts=z["pts"][j],
                    index=index,
                    label=f.paths[f.keys[z["path"][j]]]["label"],
                    status=state,
                    x=z["uv"][j, 0],
                    y=z["uv"][j, 1],
                    **(errors if state == "consistent" else {}),
                )
            )
    for pg in tasks:
        rows = [r for r in records if r["programme"] == pg]
        for name in ["all", *sorted({r["label"] for r in rows})]:
            selected = [r for r in rows if name == "all" or r["label"] == name]
            ok = [r for r in selected if r["status"] == "consistent"]
            for v in ("base", "prior", "joint"):
                vals = np.array([r[v] for r in ok])
                table.append(
                    dict(
                        programme=pg,
                        label=name,
                        variant=v,
                        total=len(selected),
                        frames=len({r["pts"] for r in ok}),
                        signed=np.median(vals) if len(vals) else "",
                        **summary(abs(vals)),
                    )
                )
    csv_file(out / "line_x.csv", records)
    csv_file(out / "line_x_summary.csv", table)
    return table


def persistent_review(rows, ice):
    """Summarise each continuous run on identical old/new support, with jumps to the strongest source reading."""

    def key(r):
        return tuple(r[h] for h in ("programme", "shot", "path", "axis"))

    lookup = {(key(r), r["pts"]): r for r in ice}
    by_run = defaultdict(list)
    for r in rows:
        if r["variant"] == "joint":
            by_run[(key(r), r["first"], r["last"])].append(lookup[key(r), r["pts"]])
    items = []
    for ((pg, k, path, axis), first, last), members in by_run.items():
        reliable = [h for h in members if h["status"] == "consistent"]
        high = [h for h in reliable if h["joint"] >= 6.0]
        entry = dict(
            programme=pg,
            shot=k,
            path=path,
            axis=axis,
            first=first,
            last=last,
            label=members[0]["label"],
            exposures=len(members),
            usable=len(reliable),
            high=len(high),
        )
        if reliable:
            peak = max(reliable, key=lambda h: h["joint"])
            entry.update(
                pts=peak["pts"],
                x=peak["x"],
                y=peak["y"],
                peak=peak["joint"],
                prior=np.median([h["prior"] for h in reliable]),
                joint=np.median([h["joint"] for h in reliable]),
            )
        items.append(entry)
    return sorted(items, key=lambda r: (-r["high"], -r["exposures"], r["first"]))
