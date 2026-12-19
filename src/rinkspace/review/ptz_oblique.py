"""Retain independent shallow-angle rereads and the colour of both sides of goal-area paint."""

from __future__ import annotations

from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from . import (
    ptz_balance as pb,
    ptz_depth_fit as dr,
    ptz_ice_marks as marks,
    ptz_parallax as pp,
    ptz_quality as pq,
    ptz_shift as sr,
)
from .ptz_inputs import digest, read, require, frames
from .ptz_geometry import residuals
from .ptz_audit import save_json
from .ptz_replay import arrays
from .ptz_report import summary, csv_file
from ..session import ptz_joint as pj
from ..session.ptz_oblique import REFINEMENT, polish
from ..session.ptz_experiment import save_arrays


def goal_kind(labels):
    return np.select(
        [np.char.startswith(labels, "ice.goal_line_"), np.char.startswith(labels, "ice.goal_crease_")], [1, 2], 0
    )


def paint_scans(w, c, a, goal):
    """Three tangential strips about the original pixel. Keep Y, Cb and Cr, including rejected scans."""
    ix = np.flatnonzero(goal)
    raw = np.zeros((len(ix), 3, 89, 3), np.uint8)
    if not len(ix):
        return raw
    boxes, _ = pb.occluders(w, c.pts)
    clock = a["frame"][ix]
    first = int(clock.min())
    for n, planes, _ in frames(w, c.pts[first : int(clock.max()) + 1]):
        i = n + first
        j = np.flatnonzero(clock == i)
        if not len(j):
            continue
        ids = ix[j]
        normal = a["normal"][ids, None, None]
        tangent = normal[..., ::-1] * [1.0, -1.0]
        xy = (
            a["uv"][ids, None, None]
            + normal * np.arange(-44, 45)[None, None, :, None]
            + tangent * np.array([-8, 0, 8])[None, :, None, None]
        )
        raw[j, :, :, 0] = sr.sample(planes[0], xy, boxes[i] + w["hud"])
        grid = ((xy - 0.5) * 0.5).reshape(-1, 89, 2).astype("f")
        for h in (1, 2):
            raw[j, :, :, h] = cv2.remap(planes[h], grid, None, cv2.INTER_LINEAR).reshape(len(j), 3, 89)
    return raw


def capture_one(ctx, pg, k):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    w = tasks[pg]
    f, c = marks.camera(w, k, parent, spec)
    labels = np.array([f.paths[key]["label"] for key in f.keys])
    kind = goal_kind(labels)
    end = w["shots"][k]["mount"] == "end"
    layer = np.array([f.paths[key]["layer"] == "ice" for key in f.keys])
    with np.load(src / pg / (k + "_packet.npz")) as z:
        n = int(z["primary"])
        path = z["path"][:n]
        use = (kind[path] > 0) | (end & layer[path] & (abs(z["normal"][:n, 1]) >= np.sqrt(0.5)))
        use &= ~z["fixed"][:n]
        use[z["ids"]] = False
        ix = np.flatnonzero(use)
        if not len(ix):
            return {}
        a = {h: z[h][ix] for h in pj.MATERIAL}
    family, profile, ambiguous, width, scales, raw, trials, supported, used, measure = sr.ice_samples(
        w, k, c, a, ix
    )
    goal = kind[a["path"]]
    colour = paint_scans(w, c, a, goal)
    target = out / pg / (k + "_paint.npz")
    save_arrays(
        target,
        index=ix,
        pid=a["path"],
        frame=a["frame"],
        pts=c.pts[a["frame"]],
        uv=a["uv"],
        normal=a["normal"],
        labels=labels,
        goal=goal,
        end=end,
        colour=colour,
        measured=measure,
        profile=profile,
        raw=raw,
        scales=scales,
        family=family,
        ambiguous=ambiguous,
        supported=supported,
        used=used,
        flags=np.array([v[1:] for v in trials]),
        source=w["source_sha256"],
        grid=w["grid_hash"],
    )
    print("oblique scans", pg, k, len(ix), int(used.sum()), len(colour), flush=True)
    return {target.relative_to(out).as_posix(): digest(target)}


def capture(ctx, workers):
    out = ctx[-1]
    path = out / "paint_index.json"
    if path.is_file():
        meta = read(path)
        require(
            meta["inputs"] == digest(out / "inputs.json")
            and all(digest(out / n) == h for n, h in meta["files"].items()),
            "paint support changed",
        )
        return meta["files"]
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(capture_one, ctx, *key) for key in ctx[1]]
        files = {n: h for job in jobs for n, h in job.result().items()}
    save_json(path, dict(inputs=digest(out / "inputs.json"), files=files))
    return files


def paint_edges(colour):
    """Find both directions of a blue-to-ice transition before consulting a camera.

    An edge must brighten and lose its blue tint *in the same direction*.
    A dip in luminance alone is not the boundary of a filled area.
    """
    y = colour[:, :, :, 0].astype('f')
    chroma = colour[:, :, :, 1].astype('f') - colour[:, :, :, 2]

    def blur(v):
        return cv2.GaussianBlur(v.reshape(-1, 89), (9, 1), 1.6).reshape(v.shape)

    v, blue = blur(y), blur(chroma)
    safe = (y > 96) & (y < 235) & (colour[:, :, :, 1] > 0) & (colour[:, :, :, 2] > 0)
    valid = np.lib.stride_tricks.sliding_window_view(safe, 21, axis=2).all(-1)
    dy = v[:, :, 14:-6] - v[:, :, 6:-14]
    dc = blue[:, :, 4:-16] - blue[:, :, 16:-4]
    # Require the outer ice to be brighter than the inner paint even away from the peak.
    dy2 = v[:, :, 18:-2] - v[:, :, 2:-18]
    results = []
    for pol in (1, -1):
        q = pol * (dy + 0.85 * dc + 0.22 * dy2)
        score = np.where(valid & (pol * dy >= 3.0) & (pol * dc >= 1.0) & (pol * dy2 >= 3.0), q, 0.0)
        pooled = score.mean(1)
        best = pooled.argmax(1)
        rows = np.arange(len(v))
        amp = pooled[rows, best]
        axis = np.arange(pooled.shape[1])[None, :] - best[:, None]
        other = np.where(abs(axis) >= 10, pooled, 0.0).max(1)
        loc = np.where(abs(axis[:, None]) <= 4, score, 0.0)
        peak = loc.max(2)
        agree = np.ptp(loc.argmax(2), axis=1)
        w = np.where(abs(axis) <= 3, pooled**2, 0.0)
        offset = best - 34 + (w * axis).sum(1) / np.maximum(1.0, w.sum(1))
        blue_step = pol * dc.mean(1)[rows, best]
        ok = (
            (amp >= 8.5)
            & (peak.min(1) >= 5.0)
            & (blue_step >= 1.8)
            & (agree <= 5)
            & (other < 0.78 * amp)
            & (abs(offset) < 31.0)
        )
        results.append(np.column_stack([offset, amp, blue_step, ok]))
    return np.stack(results, axis=1)


def crease_candidates(f, c, frame, uv, normal, pid, labels):
    """Intersect a normal scan with the actual half ellipse. No closing segment.
    The projected inside determines whether the ice is on the positive or negative side.
    """
    station = np.full((len(uv), 2), np.nan)
    dist = np.full_like(station, np.inf)
    paths = np.full(len(uv), -1, int)
    for h in np.flatnonzero(goal_kind(labels) == 2):
        suffix = labels[h].split("goal_crease_")[1]
        selected = np.flatnonzero(
            np.isin(pid, [h, *np.flatnonzero(np.char.startswith(labels, "ice.goal_line_" + suffix + ":"))])
        )
        if not len(selected):
            continue
        paths[selected] = h
        steps = 128
        xyz = f.at(f.keys[h], np.linspace(0.0, 1.0, steps + 1))[0]
        cloud = np.vstack([xyz, xyz.mean(0)])
        clocks, inverse = np.unique(frame[selected], return_inverse=True)
        q = c.project(f.core, np.repeat(clocks, len(cloud)), np.tile(cloud, (len(clocks), 1)))
        p = q["uv"].reshape(len(clocks), len(cloud), 2)
        p[q["status"].reshape(p.shape[:2]) != 0] = np.nan
        for start in range(0, len(selected), 1500):
            take = selected[start : start + 1500]
            v = p[inverse[start : start + len(take)]] - uv[take, None]
            a = v[:, :-2]
            delta = v[:, 1:-1] - a
            norm = normal[take, None]
            tangent = norm[..., ::-1] * [1.0, -1.0]
            dt = np.sum(delta * tangent, 2)
            s = -np.sum(a * tangent, 2) / np.where(abs(dt) > 1.0e-8, dt, np.nan)
            offset = np.sum((a + s[:, :, None] * delta) * norm, 2)
            # Signed distance of a point strictly inside the painted area from this branch.
            grad = np.sum(delta * norm, 2) / np.where(abs(dt) > 1.0e-8, dt, np.nan)
            inward = np.sum(v[:, [-1]] * norm, 2) - offset - grad * np.sum(v[:, [-1]] * tangent, 2)
            st = (np.arange(steps) + s) / steps
            ok = (s >= 0.0) & (s <= 1.0) & (abs(grad) < 0.42) & (st > 0.015) & (st < 0.985)
            for j, sign in enumerate((1, -1)):
                ix, b = np.where(ok & (inward * sign < 0))
                dist[take[ix], j] = offset[ix, b]
                station[take[ix], j] = st[ix, b]
    return paths, station, dist


def goal_evidence(ctx, pg, k, a):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    j = np.flatnonzero(a["goal"] > 0)
    edges = paint_edges(a["colour"])
    offset, amp, blue, valid = np.moveaxis(edges, 2, 0)
    frame = a["frame"][j]
    uv = a["uv"][j]
    norm = a["normal"][j]
    pid = a["pid"][j]
    line = a["goal"][j] == 1
    w = tasks[pg]
    candidates = []
    for folder in (parent, out):
        f, c = marks.camera(w, k, folder, spec)
        target, st, expected = crease_candidates(f, c, frame, uv, norm, pid, a["labels"])
        candidates.append(expected)
    good = valid.astype(bool)
    # A blue interior near a claimed stripe midpoint cannot establish two red flanks.
    # For a contour, a well-supported *opposite* polarity indicates an interior/exterior swap.
    near = good & (abs(offset) <= 4.0)
    pair = good.all(1) & (offset[:, 0] - offset[:, 1] >= 6.0) & (offset[:, 0] - offset[:, 1] <= 52.0)
    filled = pair & (offset[:, 1] <= 1.0) & (offset[:, 0] >= -1.0)
    # If the scan crosses the open end of the crease, one polarity may
    # have no arc at all. It cannot be relabelled as a second arc.
    opposite = expected[:, ::-1]
    other = (
        near
        & (abs(expected) >= 6.0)
        & (abs(opposite) <= 36.0)
        & (abs(opposite) >= 6.0)
        & (opposite * np.array([-1, 1]) > 0)
    )

    enter = (
        good
        & (abs(offset) <= 11.0)
        & (abs(opposite - offset) >= 8.0)
        & (abs(opposite) <= 39.0)
        & ((opposite - offset) * np.array([-1, 1]) > 0)
    ).any(1)
    conflict = np.where(line, filled | enter | (near & (abs(expected) <= 5.0)).any(1), other.any(1))

    def repeated(mask):
        keep = np.zeros(len(mask), bool)
        for h in np.unique(pid):
            keep |= dr.recurring(frame, mask & (pid == h))
        return keep

    conflict = repeated(conflict & a["used"][j])
    # Both estimates use a single measured displacement, with independent camera projections.
    delta = np.maximum.reduce([abs(offset - v) for v in candidates])
    eligible = good & (delta <= 13.0) & np.isfinite(st) & (target[:, None] >= 0)
    # A stripe is not a crease even where their axes cross. Only sample a
    # new arc from a stripe scan if repeated colour evidence shows the blue fill.
    eligible &= conflict[:, None]
    eligible &= np.where(line[:, None], filled[:, None] | (abs(offset) > 3.0), True)
    for h in range(2):
        eligible[:, h] = repeated(eligible[:, h])
    return dict(
        index=j,
        edges=edges,
        station=st,
        expected=expected,
        previous=candidates[0],
        target=target,
        eligible=eligible,
        filled=filled,
        conflict=conflict,
        other=other,
        near=near,
    )


def decisions(ctx, workers, events):
    out = ctx[-1]
    recipe = REFINEMENT
    recipe_path = out / "polish.json"
    if recipe_path.exists():
        require(read(recipe_path) == recipe, "different oblique refinement")
    else:
        require(not (out / "resolved" / "fit.json").exists(), "missing refinement provenance")
        save_json(recipe_path, recipe)
    existing = {(e["programme"], e["shot"], int(e["row"])) for e in events}
    files = capture(ctx, workers)
    records = list(files) + [
        "polish.json",
        "paint_index.json",
        "normals.json",
        "shallow.json",
        *read(out / "normals.json"),
        *read(out / "shallow.json"),
    ]
    for name in sorted(files):
        a = arrays(out / name)
        if not len(a["colour"]):
            continue
        pg, filename = name.split("/")
        k = filename.removesuffix("_paint.npz")
        v = goal_evidence(ctx, pg, k, a)
        j = v["index"]
        f, c = marks.camera(ctx[0][pg], k, out, ctx[3])
        require(np.array_equal(c.pts[a["frame"]], a["pts"]), "changed paint exposure")
        with np.load(out / "fit" / pg / (k + ".npz")) as z:
            original = abs(z["err"][a["index"]])
        active = v["conflict"] & np.array([(pg, k, int(a["index"][i])) not in existing for i in j])
        # Where both sides belong to the arc retain the stronger transition only.
        winner = np.argmax(v["edges"][:, :, 1] * v["eligible"], axis=1)
        found = active & v["eligible"].any(1)
        v.update(active=active, winner=winner, found=found)
        file = pg + "/" + k + "_blue.npz"
        save_arrays(out / file, **v, parent=digest(out / name))
        records.append(file)
        for m in np.flatnonzero(active):
            i = j[m]
            pid = a["pid"][i]
            h = winner[m]
            target = v["target"][m]
            entry = dict(
                programme=pg,
                shot=k,
                pts=a["pts"][i],
                row=a["index"][i],
                original=pid,
                label=a["labels"][pid],
                axis="xy"[np.argmax(abs(a["normal"][i]))],
                x=a["uv"][i, 0],
                y=a["uv"][i, 1],
                factor=recipe["retained_colour_weight"],
                additional=1,
                action="paint",
                destination=-1,
                material="blue_fill" if a["goal"][i] == 1 else "opposite_edge",
                source_error=original[i],
                station=0.0,
                paint=int(found[m]),
            )
            if found[m]:
                offset = v["edges"][m, h, 0]
                xy = a["uv"][i] + offset * a["normal"][i]
                entry.update(
                    paint_pid=target,
                    paint_station=v["station"][m, h],
                    paint_offset=offset,
                    paint_sign=1 - 2 * h,
                    paint_x=xy[0],
                    paint_y=xy[1],
                    paint_label=a["labels"][target],
                )
            events.append(entry)
        print("blue fill", pg, k, int(active.sum()), int(found.sum()), flush=True)
    return records


def compare(ctx, args):
    import sys

    dr.report(ctx, args, marks=marks, paint=sys.modules[__name__])


def audit_edges(ctx, dest, events):
    """New blue-arc coordinates are never substituted into the old-label replay."""
    items = []
    for pg, k in ctx[1]:
        group = [e for e in events if e["programme"] == pg and e["shot"] == k and e["action"] == "paint"]
        if not group:
            continue
        with np.load(dest / "fit" / pg / (k + ".npz")) as z:
            found = [e for e in group if e["paint"]]
            blue = {}
            if found:
                require(
                    np.array_equal(z["blue_ids"], [r["row"] for r in found])
                    and np.array_equal(z["blue_uv"], [[r["paint_x"], r["paint_y"]] for r in found]),
                    "boundary addresses",
                )
                blue = {
                    int(row): (abs(start), abs(stop), w)
                    for row, start, stop, w in zip(
                        z["blue_ids"], z["blue_before"], z["blue_after"], z["blue_weight"]
                    )
                }
        for r in group:
            before, after, weight = blue.get(r["row"], ("", "", ""))
            result = {
                h: r[h]
                for h in (
                    "programme",
                    "shot",
                    "pts",
                    "row",
                    "label",
                    "material",
                    "x",
                    "y",
                    "source_error",
                    "same_label",
                    "factor",
                    "paint",
                )
            }
            for h in ("paint_x", "paint_y", "paint_label", "paint_offset", "paint_sign"):
                result[h] = r.get(h, "")
            items.append(dict(result, arc_before=before, arc_after=after, arc_weight=weight))
    csv_file(dest / "goal_edges.csv", items)
    return items


def sections(ctx, dest, items):
    """Compute the same normal distance on both new and old cameras, including failed classifications."""
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    frames_out = []
    all_data = defaultdict(list)
    for name in read(out / "paint_index.json")["files"]:
        pg, filename = name.split("/")
        k = filename.removesuffix("_paint.npz")
        a = arrays(out / name)
        ix = np.flatnonzero(a["used"])
        if not len(ix):
            continue
        ids = a["index"][ix]
        with np.load(src / pg / (k + "_packet.npz")) as packet:
            base = {h: packet[h][ids] for h in pj.MATERIAL}
        require(
            np.array_equal(base["uv"], a["uv"][ix]) and np.array_equal(base["path"], a["pid"][ix]),
            "changed paint rows",
        )
        uv = base["uv"] + base["normal"] * a["measured"][:, ix, 0].mean(0)[:, None]
        err = []
        for folder in (parent, dest):
            f, c = marks.camera(tasks[pg], k, folder, spec)
            require(np.array_equal(a["pts"], c.pts[a["frame"]]), "paint clock")
            r = residuals(f, dict(base, uv=uv), c)
            require(np.isfinite(r["err"]).all(), "invalid fixed paint projection")
            err.append(abs(r["err"]))
        old, new = err
        conflict = np.isin(ids, [r["row"] for r in items if r["programme"] == pg and r["shot"] == k])
        goal = a["goal"][ix]
        masks = {"goal_line": goal == 1, "crease": goal == 2, "conflict": conflict}
        if a["end"]:
            masks.update(stripe=a["family"][ix] == pq.LINE, ring=np.isin(a["family"][ix], [pq.RISE, pq.FALL]))
        for key, take in masks.items():
            if take.any():
                for variant, e in (("prior", old), ("joint", new)):
                    all_data[pg, "all", key, variant].append(e[take])
                    all_data[pg, k, key, variant].append(e[take])
        code = np.column_stack((a["pts"][ix], a["pid"][ix]))
        keys, inv, count = np.unique(code, axis=0, return_inverse=True, return_counts=True)
        for (pts, pid), b in zip(keys, np.split(np.argsort(inv), np.cumsum(count[:-1]))):
            frames_out.append(
                dict(
                    programme=pg,
                    shot=k,
                    pts=pts,
                    label=a["labels"][pid],
                    n=len(b),
                    conflict=int(conflict[b].sum()),
                    x=np.median(uv[b, 0]),
                    y=np.median(uv[b, 1]),
                    prior=np.median(old[b]),
                    joint=np.median(new[b]),
                )
            )
    csv_file(dest / "paint_frames.csv", frames_out)
    scores = [
        dict(programme=pg, shot=k, part=h, variant=tag, **summary(np.concatenate(pool)))
        for (pg, k, h, tag), pool in all_data.items()
    ]
    csv_file(dest / "paint_scores.csv", scores)
    return [r for r in scores if r["shot"] == "all"], frames_out


def fixed_paint(ctx, dest, items):
    """Freeze complete episodes from the preceding experiment, retaining conflicts in both raw scores."""
    by_label = defaultdict(list)
    for r in items:
        by_label[r["programme"], r["shot"], r["label"]].append(r)
    selected = []
    for r in pp.rows(dest / "previous_runs.csv"):
        pg, k = r["programme"], r["shot"]
        if ctx[0][pg]["shots"][k]["mount"] != "end" and not r["label"].startswith("ice.goal_"):
            continue
        subset = [e for e in by_label[pg, k, r["label"]] if int(r["first"]) <= int(e["pts"]) <= int(r["last"])]
        blue = [e["arc_after"] for e in subset if e["paint"]]
        selected.append(
            dict(r, conflicts=len(subset), new_arcs=len(blue), arc_p50=np.median(blue) if blue else "")
        )
    csv_file(dest / "fixed_paint.csv", selected)
    return selected


def details(ctx, dest, photos, items, frames_out):
    from html import escape

    table = {(r["programme"], r["shot"], int(r["pts"])): r for r in photos}
    files = []
    examples = []
    choices = defaultdict(list)
    for e in items:
        if e["paint"]:
            choices[e["programme"], e["shot"], e["pts"], e["label"]].append(e)
    for e in frames_out:
        if ctx[0][e["programme"]]["shots"][e["shot"]]["mount"] == "end" and e["n"] >= 4:
            choices[e["programme"], e["shot"], e["pts"], e["label"]].append(e)
    done = Counter()
    for (pg, k, t, label), group in sorted(
        choices.items(), key=lambda z: -len(z[1]) if "paint" in z[1][0] else -z[1][0]["prior"] * 0.5
    ):
        key = (pg, k, t)
        if key not in table or done[pg, k] >= 1:
            continue
        r = table[key]
        raw = cv2.imread(str(dest / (r["key"] + "_raw.png")))
        centre = np.median([[a["x"], a["y"]] for a in group], 0)
        x, y = np.rint(centre - [308, 86]).clip(0, [1304, 908]).astype(int)
        crop = raw[y : y + 172, x : x + 616].copy()
        overlay = np.clip(142.0 + (crop.astype("f") - np.median(crop, axis=(0, 1))) * 5.0, 0.0, 255.0).astype(
            "uint8"
        )
        target = group[0].get("paint_label", label)
        for folder, name, colour in ((ctx[-2], label, (0, 165, 245)), (dest, target, (45, 225, 40))):
            f, c = marks.camera(ctx[0][pg], k, folder, ctx[3])
            path = next(h for h in f.keys if f.paths[h]["label"] == name)
            dr.draw_path(overlay, f, c, t, f.exact(path, np.linspace(0.0, 1.0, 1200)), [x, y], colour)
        for a in group:
            if "paint" in a:
                for prefix, col in (("", (10, 10, 250)), ("paint_", (250, 225, 0))):
                    pt = np.rint([a[prefix + "x"] - x, a[prefix + "y"] - y]).astype(int)
                    cv2.circle(overlay, tuple(pt), 2, col, -1, cv2.LINE_AA)
        file = dest / f"paint_{len(files):02d}.png"
        require(cv2.imwrite(str(file), np.hstack((crop, overlay))), "paint detail")
        done[pg, k] += 1
        files.append(file)
        title = escape(f'{pg}　{k}　{r["time"]}　PTS {t}　{label} → {target}')
        examples.append(
            f'<button data-revisit="{r["key"]}">{title}</button><img loading="lazy" style="width:100%" src="{file.name}" alt="{title}">'
        )
    return "".join(examples), files


def panel(ctx, dest, result, photos, events):
    from html import escape

    items = audit_edges(ctx, dest, events)
    scores, per_frame = sections(ctx, dest, items)
    fixed = fixed_paint(ctx, dest, items)
    result["paint"] = scores
    lines = []
    for pg in ctx[0]:

        def change(part):
            a = {r["variant"]: r for r in scores if r["programme"] == pg and r["part"] == part}
            if not a:
                return "—"
            return f'{a["prior"]["p95"]:.2f} → {a["joint"]["p95"]:.2f}（{a["joint"]["n"]} 点）'

        group = [r for r in items if r["programme"] == pg]
        new = [r["arc_after"] for r in group if r["paint"]]
        arc = f'中位数 {np.median(new):.2f} 像素，P95 {np.percentile(new,95):.2f} 像素' if new else "无稳定补测"
        lines.append(
            f'<h3>{escape(pg)}</h3><p>端机浅角度宽线中线 P95 {change("stripe")}，圈边 {change("ring")}。'
            f'全部机位原标签的球门线 {change("goal_line")}，球门区弧 {change("crease")}。</p>'
            f'<p>颜色或方向冲突 {len(group)} 点，原权重保留 15%。其中 {len(new)} 点有独立的圆弧坐标，补测{arc}。'
            f'其余 {len(group)-len(new)} 点保留为疑点。</p>'
        )
    crops, files = details(ctx, dest, photos, items, per_frame)
    return (
        '<h2>端机冰线与球门区</h2><p>中线和轮廓按原始读点复读两次，按相同样本比较上轮和本轮。单位为原画像素。'
        '蓝色填充内部的暗谷可能偏离红线中线，进入蓝区与离开蓝区的边缘也可能混淆。新读点只取半椭圆弧。</p>'
        + "".join(lines)
        + '<details><summary>查看原片与增强局部</summary><p>左侧为原片。右侧橙线为旧投影，绿线为本轮投影。'
        '球门区红点为冲突读数，青点为复读的蓝区圆弧。标题可跳到原帧。</p>' + crops + '</details>'
    ), files
