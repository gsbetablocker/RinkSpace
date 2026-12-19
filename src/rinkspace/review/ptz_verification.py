"""Multi-frame adjudication of image alarms without censoring the original detector."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ptz_observations as obs, ptz_batch as batch
from .ptz_geometry import field
from .ptz_inputs import require, frames, digest
from .ptz_audit import save_json
from .ptz_acceptance import table
from .ptz_report import csv_file
from .ptz_replay import packet
from ..session import ptz_autofit as auto


def address(row):
    return (row["reason"], row["material"], int(row["first_pts"]), int(row["last_pts"]))


def print_parts(material):
    s = material.split("/")
    if len(s) == 3 and s[1].isdigit():
        return s[0], int(s[1]), s[2]
    return s[0], -1, s[-1]


def reasons(rows):
    """Bound an auxiliary read by the source exposure, shot and actual identity."""
    requests = defaultdict(set)
    for row in rows:
        reason, material, lo, hi = address(row)
        if reason not in ("print", "fit") or row["level"] != "check":
            continue
        name = material.rsplit("/", 1)[0] if reason == "fit" else material.split("/")[0]
        requests[name].add((lo, hi))
    return requests


def resample(f, w, phase=0.43):
    """Shift each interrogation along the contour into a new interstitial station."""
    inv = obs.inventory(f, w)
    labels = np.array([p["label"] for p in f.paths.values()])
    ids = inv["path"]
    for code in np.unique(ids):
        use = np.flatnonzero(ids == code)
        if len(use) < 2:
            continue
        t = inv["station"][use]
        gap = np.diff(t)
        close = np.minimum(np.r_[gap[0], gap], np.r_[gap, gap[-1]])
        # Displace to the interior between adjacent samples. Avoid a new
        # station across a gap or a corner of a printed contour.
        st = t + phase * close * np.where(np.arange(len(t)) == len(t) - 1, -1.0, 1.0)
        xyz, v = f.at(f.keys[code], st)
        inv["radial"][use] += xyz - inv["xyz"][use]
        inv["station"][use], inv["xyz"][use], inv["tangent"][use] = st, xyz, v
    return inv, labels


def robust(value, xy):
    """Disjoint spatial support and a robust dispersion instead of point count alone."""
    if len(value) < 3:
        return None
    median = float(np.median(value))
    inliers = abs(value - median) <= 2.25
    if inliers.sum() < max(3, 0.66 * len(value)) or np.ptp(xy[inliers], axis=0).max() < 22.0:
        return None
    return float(np.median(value[inliers]))


def read_intervals(w, k, c, f, windows, lookback, *, fragments=False, panel=None):
    requests = reasons(windows)
    active = defaultdict(set)
    for name, intervals in requests.items():
        for lo, hi in intervals:
            start, stop = np.searchsorted(c.pts, [lo, hi])
            for i in range(max(0, start - lookback - 1), min(len(c.pts), stop + 3)):
                active[i].add(name)
    if not active:
        return {}, Counter()
    tracks = {}
    layers = {row["material"].rsplit("/",1)[0] for row in windows if row["reason"]=="fit"}
    zones = defaultdict(set)
    named = named_templates(f, w, windows)
    titles = defaultdict(set)
    for row in windows:
        if row["reason"] != "print":
            continue
        _, material, lo, hi = address(row)
        name, zone, _ = print_parts(material)
        start, stop = np.searchsorted(c.pts, [lo, hi])
        if zone < 0:
            key = material.rsplit("/", 1)[0]
            if key in named:
                for j in range(max(0, start - lookback - 1), min(len(c.pts), stop + 3)):
                    titles[j].add(key)
            continue
        for j in range(max(0, start - lookback - 1), min(len(c.pts), stop + 3)):
            zones[j, name].add(zone)
    templates = artwork(f, requests)
    inv, labels = resample(f, w)
    second, labels2 = resample(f, w, phase=.81)
    require(np.array_equal(labels, labels2), "profile identity change")
    boxes, missing = obs.occluders(w, c.pts)
    pose = c.pose(f.core, c.time)
    records = {}
    summary = Counter()
    for i, planes, _ in frames(w, c.pts):
        if i not in active:
            continue
        summary["frames"] += 1
        tracks = {k:v for k,v in tracks.items() if k[0]>=i-2}
        if missing[i]:
            summary["missing_mask"] += 1
            continue
        site = obs.sites(f, c, i, inv, pose)
        # Competitors at a crossing remain present even if the rival did not raise an alarm.
        hide = w["hud"] + boxes[i]
        if panel is not None and i in panel[0]:
            panel_reads(f,c,i,planes,hide,panel[0][i],panel[1],records)
        for key in sorted(titles[i]):
            named_read(f, c, i, planes[0], hide, named[key], records, key)
        if site is not None:
            ids, uv, normal, rate = site
            flags, stats = obs.profile(planes, ids, uv, normal, inv, hide)
            obs.wide_profiles(planes, ids, uv, normal, inv, hide, flags, stats)
            obs.corroborate(flags, stats, ids, uv, normal, inv)
            names = labels[inv["path"][ids]]
        else:
            ids, uv = np.empty(0, int), np.empty((0, 2))
            flags, stats, names = np.empty(0, int), np.empty((0, 1)), labels[:0]
        for name in sorted(active[i]):
            mask = names == name
            paths = []
            if name in templates and (i, name) in zones:
                paths = visible_shapes(f, c, i, templates[name])
                if fragments:
                    for zone in [-1, *sorted(zones[i, name])]:
                        ink = register_fragments(paths, planes[0], hide, zone)
                        ink.update(edge_pattern(paths, planes[0], hide, zone))
                        for field, evidence in ink.items():
                            records[i, name, zone, field] = evidence
                            summary[field] += 1
                for zone in sorted(zones[i, name]):
                    match = pattern(f, c, i, planes[0], templates[name], zone, hide)
                    if match is None:
                        match = match_visible(paths, planes[0], hide, zone)
                        summary["separate_patterns"] += int(match is not None)
                    if match is None:
                        match = partial_artwork(paths, planes[0], hide, zone)
                        summary["clipped_matches"] += int(match is not None)
                    if match is not None:
                        summary["pattern_matches"] += 1
                        for j, axis in enumerate(("dx", "dy")):
                            records[i, name, zone, "template_" + axis] = (float(match[j]), 1, 0, 0)
            ok = mask & (flags == 0)
            masked = int(np.sum(mask & (flags == 1)))
            rival = int(np.sum(mask & (flags == 5)))
            summary["masked_sites"] += masked
            summary["competing_sites"] += rival
            summary["reread_sites"] += int(ok.sum())
            shift = stats[:, 0]

            def store(zone, axis, sel, v):
                stat = robust(v, uv[sel])
                records[i, name, zone, axis] = (stat, int(sel.sum()), masked, rival)

            store(-1, "normal", ok, abs(shift[ok]))
            if fragments and name in layers and ok.sum()>=3:
                add_tracks(tracks,i,name,ids[ok],uv[ok],shift[ok],records,summary)
            if paths:
                for zone in [-1, *sorted(zones[i, name])]:
                    for j, axis in enumerate(("dx", "dy")):
                        v = stroke_samples(paths, planes[0], hide, zone, j)
                        if v is not None:
                            records[i, name, zone, "dense_" + axis] = (*v, masked, rival)
                            summary["dense_agreements"] += 1
            if not ok.any() or not np.any(inv["family"][ids[ok]] == 5):
                continue
            for zone in [-1, *np.unique((uv[ok, 0] // 480).astype(int))]:
                for j, component in enumerate(["dx", "dy"]):
                    take = ok & (abs(normal[:, j]) > 0.85)
                    if zone >= 0:
                        take &= uv[:, 0] // 480 == zone
                    store(int(zone), component, take, shift[take] / normal[take, j])
        targets = []
        for name in sorted(active[i]):
            for zone in (-1, *sorted(zones[i, name])):
                axes = (["normal"] if zone < 0 else []) + (["dx", "dy"] if zones[i, name] else [])
                for axis in axes:
                    if records.get((i, name, zone, axis), (None,))[0] is None:
                        targets.append((name, zone, axis))
        secondary_profiles(f, c, i, second, labels, pose, planes, hide, targets, records, summary)
    return records, summary


def complementary(first, dense):
    if dense is None:
        return first
    if first is None:
        return dense
    return first if abs(first - dense) <= 2.0 else None


def direct_reads(records, words, regions, pts, lookback, *, fragments=False, temporal=False):
    """Local stroke, whole pattern and word-template displacements in native image coordinates."""
    templates = defaultdict(list)
    local = {}
    for v in words:
        if v["status"] == "ok":
            key = "/".join((v["label"], v["word"], v["part"]))
            for comp in ("dx", "dy"):
                if np.isfinite(v[comp]):
                    local[int(v["frame"]), key, -1, comp] = float(v[comp])
        if v["status"] != "ok" or not v["selected"] or v["ncc"] < 0.72 or v["gap"] < 0.10:
            continue
        for comp in ("dx", "dy"):
            templates[int(v["frame"]), str(v["label"]), int(v["x"] // 480), comp].append(float(v[comp]))
            templates[int(v["frame"]), str(v["label"]), -1, comp].append(float(v[comp]))
    for v in regions:
        for comp in ("dx", "dy"):
            if np.isfinite(v[comp]):
                local[int(v["frame"]), str(v["label"]), int(v["zone"]), comp] = float(v[comp])

    def value(i, name, zone, axis):
        if i < 0 or i >= len(pts):
            return None, None, None

        def read(j):
            key = j, name, zone, axis.removeprefix("change_")
            z = records.get(key, (None,))[0]
            if z is None:
                z = records.get((j, name, zone, "retry_" + key[-1]), (None,))[0]
            if zone < 0 and "/" in name and axis != "normal":
                word = records.get((j, name, -1, "whole_" + key[-1]), (None,))[0]
                part = records.get((j, name, -1, "partial_" + key[-1]), (None,))[0]
                return z, part, word
            base = records.get((j, name, -1, key[-1]), (None,))[0]
            if base is None:
                base = records.get((j, name, -1, "retry_" + key[-1]), (None,))[0]
            if temporal and axis=="normal" and z is None:
                z = temporal_support(records,j,name,zone,"wide_normal")
            if axis != "normal":
                # Conflicting dense and sparse contours cannot vote as two materials.
                dense = records.get((j, name, zone, "dense_" + key[-1]), (None,))[0]
                broad = records.get((j, name, -1, "dense_" + key[-1]), (None,))[0]
                if fragments:
                    # A new profile cannot break a pre-existing conflict between the two grids.
                    if z is None and dense is None:
                        z = records.get((j, name, zone, "comb_" + key[-1]), (None,))[0]
                    if base is None and broad is None:
                        base = records.get((j, name, -1, "comb_" + key[-1]), (None,))[0]
                if temporal:
                    if z is None and dense is None:
                        z = temporal_support(records,j,name,zone,"trace_"+key[-1])
                    if base is None and broad is None:
                        base = temporal_support(records,j,name,-1,"trace_"+key[-1])
                z, base = complementary(z, dense), complementary(base, broad)
            shape = records.get((j, name, zone, "template_" + key[-1]), (None,))[0]
            group = list(templates.get(key, ()))
            if fragments and shape is None and not group:
                shape = records.get((j, name, zone, "visible_" + key[-1]), (None,))[0]
            if temporal and shape is None and not group:
                shape = temporal_support(records,j,name,zone,"pattern_"+key[-1])
            if shape is not None:
                group.append(shape)
            whole = float(np.median(group)) if group and np.ptp(group) <= 2.0 else None
            return z, base, whole

        current = read(i)
        if not axis.startswith("change_"):
            return current
        # A different history length measures a different quantity. If the original
        # sequence broke, require the identical earlier endpoint and all intervening reads.
        if zone < 0 and "/" not in name:
            return (None,) * 3
        j = i
        while j > max(i - lookback, 0) and (j - 1, name, zone, axis[7:]) in local:
            j -= 1
        if j == i:
            return (None,) * 3
        span = [read(t) for t in range(j, i + 1)]
        return tuple(None if None in cells else cells[-1] - cells[0] for cells in zip(*span))

    return value


def adjudicate(row, pts, value, limits):
    """A short, occluded or unmatched trace is never proof of a false alarm."""
    kind, material, lo, hi = address(row)
    start, end = np.searchsorted(pts, [lo, hi])
    require(pts[start] == lo and pts[end] == hi, "reread tick")
    if kind == "print":
        name, zone, axis = print_parts(material)
        if zone < 0 and len(material.split("/")) == 4:
            name = material.rsplit("/", 1)[0]
        threshold = limits["jump_px" if axis.startswith("change_") else "alarm_px"]
    else:
        name, flag = material.rsplit("/", 1)
        zone, axis = -1, "normal"
        threshold = 6.0 if flag == "persistent" else 4.0
    recovered = 0
    same = 0
    clear = 0
    opposed = 0
    paired = 0
    confirmed_pts = []
    quiet_pts = []
    # Test the same material through the alarm plus one frame on either side.
    for i in range(start, end + 1):
        dx, group, word = value(i, name, zone, axis)
        if dx is None:
            continue
        recovered += 1
        adjacent = [value(i + t, name, zone, axis)[0] for t in (-1, 1)]
        if any(x is None for x in adjacent):
            continue
        stable = max(abs(x - dx) for x in adjacent) < 2.0
        if not stable:
            continue
        if kind == "fit":
            if dx >= threshold:
                same += 1
                confirmed_pts.append(i)
            continue
        if (zone < 0 and "/" not in name) or word is None or group is None:
            continue
        paired += 1
        if dx * word < 0 and min(abs(dx), abs(word)) >= threshold and abs(group - dx) < 1.5:
            opposed += 1
        if max(abs(dx), abs(group), abs(word), *map(abs, adjacent)) <= min(2.0, threshold * 0.5):
            clear += 1
            quiet_pts.append(i)
        if dx * word > 0 and min(abs(dx), abs(word)) >= threshold:
            same += 1
            confirmed_pts.append(i)

    def coverage(indices):
        # Partial evidence stays in the denominator as pending. Keep its independent subintervals.
        return "|".join(
            str(int(pts[a[0]])) + "-" + str(int(pts[a[-1]]))
            for a in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
            if len(a)
        )

    count = end - start + 1
    verdict = "pending"
    if opposed == count and count >= 3:
        verdict = "conflict"
    elif clear == count:
        verdict = "false_alarm"
    elif same == count:
        verdict = "confirmed_open"
    return dict(
        state=verdict,
        read=int(recovered),
        corroborated=paired,
        confirmed=same,
        quiet=clear,
        opposed=opposed,
        expected=int(count),
        confirmed_spans=coverage(np.asarray(confirmed_pts, int)),
        quiet_spans=coverage(np.asarray(quiet_pts, int)),
    )


def consistent_extension(first, other):
    """Do not reverse directly witnessed subintervals by switching measurement source."""
    if first["state"] != "pending" or other["expected"] != first["expected"]:
        return False
    if other["state"] == "false_alarm":
        return not (first["confirmed"] or first["opposed"])
    if other["state"] == "confirmed_open":
        return not (first["quiet"] or first["opposed"])
    if other["state"] == "conflict":
        return not (first["quiet"] or first["confirmed"])
    return all(other[h] >= first[h] for h in ("read","confirmed","quiet","opposed","corroborated"))


def verify_shot(w, k, item, fixed, folder):
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    path = w["out"] / "automatic" / item["selected"]
    a, _, c = packet(w, k)
    require(digest(auto.camera_path(w,k))==item["final"]["camera"],"reread camera changed")
    if fixed:
        require(item["initial"]["camera"]==item["final"]["camera"],"false alarm needs unchanged camera")
    current = [] if fixed else table(path / (k + ".windows.csv"))
    lookback = max(1, round(0.2 * w["tb"][1] / (w["step"] * w["tb"][0])))
    file = path / (k + ".pixels.npz")
    require(digest(file) == item["final"]["ledger"], "adjudication ledger")
    with np.load(file) as z:
        regions = z.get("regions",())
        ids = panel_identity(f,a,regions)
        plan = panel_requests(f,ids,c.pts,current+fixed,lookback)
        records,summary = read_intervals(w,k,c,f,current+fixed,lookback,fragments=True,panel=plan)
        value = direct_reads(records, z.get("words", ()), z.get("regions", ()), c.pts, lookback)
        reread = direct_reads(records, z.get("words", ()), z.get("regions", ()), c.pts, lookback, fragments=True)
        robust_read = direct_reads(records, z.get("words", ()), z.get("regions", ()), c.pts, lookback, fragments=True,temporal=True)
    outcomes = []
    for source, rows in [("baseline", fixed), ("final", current)]:
        for row in rows:
            if row["reason"] not in ("fit", "print") or row["level"] != "check":
                continue
            result = adjudicate(row, c.pts, value, w["print_groups"])
            if result["state"] == "pending" and row["reason"] == "print":
                retry = adjudicate(row, c.pts, reread, w["print_groups"])
                if retry["state"] != "pending":
                    summary["extra_" + retry["state"]] += 1
                result = retry
            method = "profiles"
            if result["state"]=="pending":
                extra = adjudicate(row,c.pts,robust_read,w["print_groups"])
                if consistent_extension(result,extra):
                    if extra["state"]!="pending":
                        summary["temporal_"+extra["state"]] += 1
                        method = "temporal_profile"
                    result = extra
            if result["state"]=="pending" and row["reason"]=="print":
                panel = panel_verdict(row,c.pts,records,ids,regions,lookback,w["print_groups"])
                if panel and panel["state"]!="pending" and consistent_extension(result,panel):
                    summary["panel_"+panel["state"]] += 1
                    method = "panel"
                    result = panel
            if result["state"]=="pending" and row["reason"]=="fit":
                result=confirmed_tracks(row,c.pts,records,result)
                if result["state"]=="confirmed_open":
                    method="station_triplets"
                    summary["track_confirmed"]+=1
            result["method"] = method
            kind, material, lo, hi = address(row)
            name, zone, axis = (
                print_parts(material) if kind == "print" else (material.rsplit("/", 1)[0], -1, "normal")
            )
            if kind == "print" and zone < 0:
                blockage = "word_or_part_incomplete"
            elif result["read"] < result["expected"]:
                samples = [
                    records.get((i, name, zone, axis.removeprefix("change_")))
                    for i in range(np.searchsorted(c.pts, lo), np.searchsorted(c.pts, hi) + 1)
                ]
                absent = [s for s in samples if s and s[0] is None]
                blockage = (
                    "occlusion"
                    if any(s[2] for s in absent)
                    else ("competitor" if any(s[3] for s in absent) else "interrupted_profile")
                )
            elif kind == "print" and result["corroborated"] < result["expected"]:
                blockage = "missing_pattern_or_time"
            else:
                blockage = "mixed_or_marginal"
            result["blocker"] = blockage if result["state"] == "pending" else ""
            outcomes.append(
                dict(
                    programme=w["scope"]["programme_id"],
                    source=source,
                    **{
                        h: row[h]
                        for h in (
                            "shot",
                            "mount",
                            "reason",
                            "material",
                            "first_pts",
                            "last_pts",
                            "peak_pts",
                            "exposures",
                            "peak_px",
                        )
                    },
                    **result,
                )
            )
    # Aggregated pixel evidence including rejected reads. No image stacks.
    if records:
        import gzip, csv

        with gzip.open(folder / (k + ".csv.gz"), "wt", encoding="utf8", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["pts", "material", "zone", "axis", "offset", "support", "masked", "rivals"])
            for (i, name, zone, axis), v in sorted(records.items()):
                out.writerow([int(c.pts[i]), name, zone, axis, *v])
    print(w["scope"]["programme_id"], k, "secondary reads", len(outcomes), flush=True)
    return outcomes, dict(summary)


def artwork(f, requested):
    """Closed physical contours, preserving holes. No fitted point IDs are used."""
    display = defaultdict(list)
    for key, p in f.paths.items():
        name = p["label"]
        if p["kind"] != 8 or name not in requested:
            continue
        v = np.asarray(p["vertices"])
        if len(v) < 4 or np.linalg.norm(v[0] - v[-1]) > 1.0e-5:
            continue
        poly = cv2.approxPolyDP(v.astype("f"), 0.000024, True)[:, 0].astype(float)
        if len(poly) < 3:
            continue
        display[name].append(np.asarray(f.core.board_points(f.board, poly[:, 0], poly[:, 1])))
    return {
        label: (np.vstack(groups), np.cumsum(list(map(len, groups)))[:-1]) for label, groups in display.items()
    }


def pattern(f, c, i, luma, template, zone, hide):
    """Independent raster match of visible closed print regions, testing both polarities."""
    from .ptz_short_side import locate
    from .ptz_profiles import footprint

    xyz, boundaries = template
    p = c.project(f.core, np.full(len(xyz), i), xyz)
    xy = np.where(p["status"][:, None] == 0, p["uv"], np.nan)
    loops = []
    for group in np.split(xy, boundaries):
        if not np.isfinite(group).all():
            continue
        lo, hi = group.min(0), group.max(0)
        if (
            lo[0] < max(10.0, 480 * zone - 10.0)
            or hi[0] > min(1909.0, 480 * (zone + 1) + 10.0)
            or lo[1] < 10.0
            or hi[1] > 1069.0
        ):
            continue
        if footprint(((lo + hi) / 2)[None], (hi - lo) / 2 + 4, hide)[0]:
            continue
        loops.append(group)
    if len(loops) < 2:
        return None
    uv = np.vstack(loops)
    if np.ptp(uv[:, 0]) < 28.0 or np.ptp(uv[:, 1]) < 14.0:
        return None
    borders = np.cumsum(list(map(len, loops)))[:-1]
    scores = [locate(luma, uv, borders, hide, 20, light=s) for s in (True, False)]
    matches = [s for s in scores if s and s[-1] and s[2] >= 0.74 and s[3] >= 0.12]
    if len(matches) != 1:
        return None
    return matches[0]


def verify_programmes(jobs, root, workers, *, fixed=False):
    """Run on original frozen alarms OR the final selection. Never pool the two."""
    folder = root / ("controls" if fixed else "verification")
    folder.mkdir(exist_ok=True)
    tasks = []
    outcomes = []
    counts = Counter()
    for name, (w, info, archive, entry) in jobs.items():
        sub = folder / name
        sub.mkdir(exist_ok=True)
        for k, item in info["shots"].items():
            initial = w["out"] / "automatic/initial"
            if fixed:
                item = dict(item, selected="initial", final=item["initial"])
                view = dict(w, solution=initial)
                windows = [r for r in table(initial / (k + ".windows.csv")) if r["level"] == "check"]
                from .ptz_batch import raw_values, resolved_windows

                vals = raw_values(initial.parent, k, "initial", item["initial"], w["print_groups"]["alarm_px"])
                targets = [
                    r for r in resolved_windows(windows, vals, vals, w["step"]) if r["status"] == "unscored"
                ]
            else:
                view = w
                targets = []
            tasks.append((view, k, item, targets, sub))
    with ProcessPoolExecutor(workers) as pool:
        todo = [
            pool.submit(verify_shot, *args)
            for args in sorted(tasks, key=lambda v: -len(v[0]["shots"][v[1]]["pts"]))
        ]
        for task in todo:
            rows, stats = task.result()
            outcomes.extend(rows)
            counts.update(stats)
    csv_file(folder / "verdicts.csv", outcomes, fields=None if outcomes else ["programme", "source", "state"])
    checks = [r for r in outcomes if r["source"] == ("baseline" if fixed else "final")]
    visits = merge_visits(checks, next(iter(jobs.values()))[0]["step"])
    csv_file(
        folder / "visits.csv", visits, fields=None if visits else ["programme", "shot", "first_pts", "last_pts"]
    )
    results = dict(
        counts=dict(counts),
        pending_reasons=dict(Counter(r["blocker"] for r in checks if r.get("blocker"))),
        visits=len(visits),
        windows=len(checks),
        verdicts={
            kind: dict(Counter(r["state"] for r in checks if r["reason"] == kind)) for kind in ("print", "fit")
        },
        digest=digest(folder / "verdicts.csv"),
    )
    save_json(folder / "summary.json", results)
    return results


def merge_visits(checks, step):
    """Deduplicate template and edge symptoms acquired on the same material. No crossing cuts."""
    by_source = defaultdict(list)
    for r in checks:
        component = r["material"].split("/")[0]
        by_source[r["programme"], r["shot"], component, r["state"]].append(
            dict(r, severity=abs(float(r["peak_px"])))
        )
    return [
        dict(row, physical=key[2], state=key[3])
        for key, grp in sorted(by_source.items())
        for row in auto.review_queue(grp, step)
    ]


def stroke_samples(loops, luma, hide, zone, axis):
    """Probe unsampled sections of printed outlines with local one-dimensional gradients.

    No displacement from a template or fitted row is used to centre or select
    a peak. Keep both polarities. A rival of comparable contrast vetoes the site.
    """
    if not loops:
        return None
    lines = np.vstack([np.c_[p[:-1], p[1:]] for p in loops if len(p) > 1])
    a, b = lines[:, :2], lines[:, 2:]
    length = np.linalg.norm(b - a, axis=1)
    use = (length >= 5.0) & (abs(b[:, 1 - axis] - a[:, 1 - axis]) > 0.92 * length)
    if not use.any():
        return None
    a, b, length = a[use], b[use], length[use]
    n = np.minimum(80, np.floor(length / 5.0).astype(int))
    u = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(u)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[u]
    p = a[u] + (b - a)[u] * t[:, None]
    v = (b - a)[u] / length[u, None]
    normal = np.c_[-v[:, 1], v[:, 0]]
    # A full +/- 20 px search footprint must be visible in this exposure.
    from .ptz_profiles import footprint

    ext = 22.0 * abs(normal) + 3.0
    keep = ((p - ext >= 0) & (p + ext < [1920.0, 1080.0])).all(1) & ~footprint(p, ext, hide)
    if zone >= 0:
        keep &= p[:, 0] // 480 == zone
    if keep.sum() < 6:
        return None
    p, v, normal = p[keep], v[keep], normal[keep]
    site = p[:, None] + normal[:, None] * np.arange(-21, 22)[None, :, None]

    def sample(h):
        grid = (site + h * v[:, None]).astype("f")
        return cv2.remap(luma, grid, None, cv2.INTER_LINEAR).astype(float)

    raw = (sample(-1.0) + sample(0.0) + sample(1.0)) / 3.0
    grad = abs(raw[:, 2:] - raw[:, :-2])
    j = np.argmax(grad, axis=1)
    i = np.arange(len(j))
    peak = grad[i, j]
    rest = np.where(abs(np.arange(41)[None, :] - j[:, None]) > 4, grad, 0.0).max(1)
    good = (peak >= 12.0) & (peak > 1.35 * rest) & (j > 0) & (j < 40)
    if good.sum() < 6:
        return signed_edges(loops, p, normal, raw, axis)
    i, j = i[good], j[good]
    low, high = grad[i, j - 1], grad[i, j + 1]
    dx = 0.5 * (high - low) / np.maximum(1.0e-6, 2.0 * grad[i, j] - low - high)
    values = (j + dx - 20.0) / normal[i, axis]
    if len(np.unique((p[i] // 18).astype(int), axis=0)) < 3:
        return None
    offset = robust(values, p[i])
    return None if offset is None else (offset, len(i))


def visible_shapes(f, c, i, template):
    xyz, boundaries = template
    projection = c.project(f.core, np.full(len(xyz), i), xyz)
    xy = np.where(projection["status"][:, None] == 0, projection["uv"], np.nan)
    shapes = []
    for loop in np.split(xy, boundaries):
        if len(loop) < 3 or not np.isfinite(loop).all():
            continue
        if (loop.max(0) < 0).any() or (loop.min(0) >= [1920, 1080]).any():
            continue
        shapes.append(np.vstack((loop, loop[0])))
    return shapes


def match_visible(loops, luma, hide, zone):
    """Match closed groups in separate visible blocks, avoiding hulls that span occlusions."""
    from .ptz_short_side import locate
    from .ptz_profiles import footprint

    blocks = defaultdict(list)
    for p in loops:
        lo, hi = p.min(0), p.max(0)
        if (lo < 10).any() or (hi > [1909, 1069]).any() or (hi - lo).max() > 360:
            continue
        centre = (lo + hi) * 0.5
        if int(centre[0] // 480) != zone or footprint(centre[None], (hi - lo) * 0.5 + 5, hide)[0]:
            continue
        blocks[int(centre[0] // 160)].append(p)
    results = []
    for group in blocks.values():
        uv = np.vstack(group)
        if len(group) < 2 or min(np.ptp(uv, axis=0)) < 14.0 or np.ptp(uv[:, 0]) < 28.0:
            continue
        edges = np.cumsum(list(map(len, group)))[:-1]
        matches = [locate(luma, uv, edges, hide, 20, light=value) for value in (True, False)]
        good = [r for r in matches if r and r[-1] and r[2] >= 0.74 and r[3] >= 0.12]
        if len(good) == 1:
            results.append(good[0][:2])
    if len(results) >= 2 and np.ptp(results, axis=0).max() <= 2.0:
        return np.median(results, axis=0)
    return None


def compare_fixed(previous, current, dest):
    """Compare exactly the same weak alarms at unchanged cameras, not two selected queues."""

    def key(row):
        return (row["programme"], row["shot"], *address(row), int(row["peak_pts"]), float(row["peak_px"]))

    left = sorted(table(previous / "controls/verdicts.csv"), key=key)
    right = sorted(table(current / "controls/verdicts.csv"), key=key)
    require(
        len(left) == len(right) and all(key(x) == key(y) for x, y in zip(left, right)),
        "changed weak-control scope",
    )
    changes = []
    for a, b in zip(left, right):
        if a["state"] != b["state"]:
            changes.append(dict(b, prior=a["state"]))
    csv_file(dest / "verification_changes.csv", changes, fields=None if changes else ["shot", "state"])
    return dict(
        windows=len(left),
        changed=len(changes),
        transitions=dict(Counter(r["prior"] + " -> " + r["state"] for r in changes)),
        pending_before=sum(r["state"] == "pending" for r in left),
        pending_after=sum(r["state"] == "pending" for r in right),
    )


def named_templates(f, w, windows):
    """Bind exact letter runs to physical contours. Never confuse a word with a screen zone."""
    requested = set()
    for r in windows:
        parts = r["material"].split("/")
        if r["reason"] == "print" and len(parts) == 4:
            requested.add(tuple(parts[:3]))
    if not requested:
        return {}
    from .ptz_print_groups import templates

    words, xyz = templates(f, w["print_groups"])
    bound = {}
    for label, light, word, units in words:
        for key in requested:
            if (label, word["name"]) != key[:2]:
                continue
            runs = list(units)
            matches = [
                runs[i:j]
                for i in range(len(runs))
                for j in range(i + 1, len(runs) + 1)
                if "".join(runs[i:j]) == key[2]
            ]
            if len(matches) != 1:
                continue

            def shape(seq):
                xs = [xyz[entry[3]] for x in seq for entry in units[x]]
                return np.vstack(xs), np.cumsum(list(map(len, xs)))[:-1]

            bound["/".join(key)] = (shape(matches[0]), shape(runs), light)
    return bound


def named_read(f, c, i, y, hide, template, records, name):
    """Retain original word and part identities, all intervening samples and both polarities."""
    from .ptz_short_side import locate

    part, word, light = template
    loops = visible_shapes(f, c, i, part)
    if not loops:
        return
    for j, axis in enumerate(("dx", "dy")):
        offset = stroke_samples(loops, y, hide, -1, j)
        if offset:
            records[i, name, -1, axis] = (*offset, 0, 0)
    for source, label in ((word, "whole_"), (part, "partial_")):
        p = c.project(f.core, np.full(len(source[0]), i), source[0])
        match = None if p["status"].any() else locate(y, p["uv"], source[1], hide, 20, light=light)
        if match and match[-1] and match[2] >= 0.74 and match[3] >= 0.12:
            for j, axis in enumerate(("dx", "dy")):
                records[i, name, -1, label + axis] = (float(match[j]), 1, 0, 0)
        else:
            blocks = partial_artwork(visible_shapes(f, c, i, source), y, hide, -1)
            if blocks is not None:
                for j, axis in enumerate(("dx", "dy")):
                    records[i, name, -1, label + axis] = (float(blocks[j]), 2, 0, 0)


def signed_edges(loops, p, normal, raw, axis):
    """Disambiguate the two sides of a stroke by the projected inside/outside polarity.

    Two separated portions of the visible print must support the same
    displacement. The test uses no chosen match from the global template.
    """
    if len(p) < 10 or np.ptp(p, axis=0).max() < 44.0:
        return None
    lo = np.maximum(0, np.floor(p.min(0) - 5).astype(int))
    hi = np.ceil(p.max(0) + 6).astype(int)
    mask = np.zeros(tuple((hi - lo)[::-1]), np.uint8)
    poly = [np.rint(4 * (xy - lo)).astype(np.int32) for xy in loops if np.max(abs(xy)) < 1.0e6]
    if not poly:
        return None
    cv2.fillPoly(mask, poly, 1, shift=2)

    def region(t):
        u, v = np.rint(p - lo + t * normal).astype(int).T
        return mask[v, u].astype(float)

    side = region(1.6) - region(-1.6)
    visible = np.flatnonzero(side != 0.0)
    if len(visible) < 10:
        return None
    # Reverse the normal when necessary so the trial displacement is always in image coordinates.
    sign = np.where(normal[:, axis] < 0.0, -1.0, 1.0)
    strength = (raw[:, 2:] - raw[:, :-2]) * side[:, None]
    strength[sign < 0.0] = strength[sign < 0.0, ::-1]
    sort = np.argmax(np.ptp(p[visible], axis=0))
    votes = []
    polarity = []
    for ids in np.array_split(visible[np.argsort(p[visible, sort])], 2):
        if np.ptp(p[ids], axis=0).max() < 14.0:
            return None
        trace = strength[ids]
        scale = np.max(abs(trace), axis=1)
        votes_at = trace / np.maximum(scale[:, None], 12.0)
        score = np.abs(np.mean(votes_at, axis=0))
        j = int(np.argmax(score))
        if j <= 0 or j >= len(score) - 1 or score[j] < 0.74 or np.median(abs(trace[:, j])) < 12.0:
            return None
        if score[j] - np.max(score[abs(np.arange(len(score)) - j) > 4]) < 0.12:
            return None
        polarity.append(np.sign(np.mean(trace[:, j])))
        sub = 0.5 * (score[j + 1] - score[j - 1]) / max(1.0e-6, 2.0 * score[j] - score[j - 1] - score[j + 1])
        votes.append((j + sub - 20.0) / np.median(abs(normal[ids, axis])))
    if polarity[0] != polarity[1] or abs(votes[0] - votes[1]) > 1.25:
        return None
    return float(np.mean(votes)), len(visible)


def partial_artwork(loops, luma, hide, zone):
    """Read separate fully visible portions of *clipped* glyphs in the original image.

    A search rectangle includes the entire motion allowance. Split around occluders
    before matching. Both pieces must give one high-margin peak of the same polarity.
    """
    if not loops:
        return None
    x0, x1 = (24, 1896) if zone < 0 else (max(24, 480*zone), min(1896, 480*(zone+1)))
    shapes = [p for p in loops if p[:, 0].max() >= x0 and p[:, 0].min() < x1
              and np.ptp(p, axis=0).max() < 640 and np.ptp(p, axis=0).min() >= 2.]
    if not shapes:
        return None
    uv = np.vstack(shapes)
    lo = np.maximum([x0, 24], np.floor(uv.min(0)-6).astype(int))
    hi = np.minimum([x1, 1056], np.ceil(uv.max(0)+7).astype(int))
    width, height = hi-lo
    if width < 52 or height < 14:
        return None
    cover = np.ones(width, bool)
    for xa, ya, xb, yb in hide:
        if yb >= lo[1]-23 and ya < hi[1]+23:
            left = max(0, int(xa)-lo[0]-23)
            right = min(width, int(xb)-lo[0]+24)
            if left < right:
                cover[left:right] = False
    if cover.sum() < 52:
        return None
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.rint((p-lo)*8).astype(np.int32) for p in shapes], 255, shift=3)
    template = cv2.GaussianBlur(mask, (7, 7), 1.25)
    peaks = []
    visible = np.flatnonzero(cover)
    for chunk in np.split(visible, 1 + np.flatnonzero(np.diff(visible) > 1)):
        if len(chunk) < 26:
            continue
        for sub in np.array_split(chunk, max(1, int(np.ceil(len(chunk)/106)))):
            a, b = sub[0], sub[-1]+1
            use = np.flatnonzero(np.any(mask[:, a:b] != 0, axis=1))
            if not len(use):
                continue
            top, bottom = max(0, use.min()-5), min(height, use.max()+6)
            model = template[top:bottom, a:b]
            if model.std() < 12 or bottom-top < 14:
                continue
            # Avoid a featureless edge. Require structure along both image axes.
            if min(np.mean(abs(np.diff(model.astype(float), axis=j))) for j in (0, 1)) < 2.0:
                continue
            x, y = lo+[a, top]
            patch = luma[y-20:y+bottom-top+20, x-20:x+b-a+20]
            surface = cv2.matchTemplate(patch, model, cv2.TM_CCOEFF_NORMED)
            strength = abs(surface)
            j, i = np.unravel_index(strength.argmax(), strength.shape)
            if min(i, j, 40-i, 40-j) < 1 or strength[j, i] < .74:
                continue
            rest = strength.copy()
            rest[max(j-6, 0):j+7, max(i-6, 0):i+7] = 0.
            if strength[j, i] - rest.max() < .12 or patch[j:j+bottom-top, i:i+b-a].std() < 12:
                continue
            def fine(left, right):
                return np.clip(.5*(right-left)/max(1.e-8, 2*strength[j, i]-left-right), -.5, .5)
            peaks.append([i-20+fine(strength[j,i-1], strength[j,i+1]),
                          j-20+fine(strength[j-1,i], strength[j+1,i]), np.sign(surface[j,i])])
    if len(peaks) < 2 or np.ptp(np.asarray(peaks)[:, 2]) or np.ptp(np.asarray(peaks)[:, :2], axis=0).max() > 2.:
        return None
    return np.median(peaks, axis=0)[:2]


def secondary_profiles(f, c, i, inv, labels, pose, planes, hide, targets, records, summary):
    """Fill holes with different physical stations; no interpolation through a missing exposure."""
    if not targets:
        return
    site = obs.sites(f, c, i, inv, pose)
    if site is None:
        return
    ids, uv, normal, _ = site
    flags, stats = obs.profile(planes, ids, uv, normal, inv, hide)
    obs.wide_profiles(planes, ids, uv, normal, inv, hide, flags, stats)
    obs.corroborate(flags, stats, ids, uv, normal, inv)
    names = labels[inv["path"][ids]]
    for name, zone, axis in targets:
        relevant = names == name
        sel = relevant & (flags == 0)
        if axis != "normal":
            j = int(axis == "dy")
            sel &= (abs(normal[:, j]) > .85) & (inv["family"][ids] == 5)
            if zone >= 0:
                sel &= uv[:, 0] // 480 == zone
            delta = stats[sel, 0] / normal[sel, j]
        else:
            delta = abs(stats[sel, 0])
        offset = robust(delta, uv[sel])
        ref = (offset, int(sel.sum()), int((relevant & (flags == 1)).sum()), int((relevant & (flags == 5)).sum()))
        records[i, name, zone, "retry_"+axis] = ref
        if offset is not None:
            summary["alternate_offsets"] += 1
    fallback = {name for name,zone,axis in targets if axis=="normal" and
                records.get((i,name,zone,"retry_normal"),(None,))[0] is None}
    if fallback:
        # Extend only inconclusive stations. Never promote an occlusion or
        # an already identified competitor, and recheck all rival paths.
        valid = flags.copy()
        obs.long_profiles(planes,ids,uv,normal,inv,hide,valid,stats)
        obs.corroborate(valid,stats,ids,uv,normal,inv)
        for name in sorted(fallback):
            m = names==name
            sel = m & (valid==0)
            offset = robust(abs(stats[sel,0]),uv[sel])
            if offset is not None:
                records[i,name,-1,"wide_normal"]=(offset,int(sel.sum()),int((m&(valid==1)).sum()),
                                                   int((m&(valid==5)).sum()))
                summary["wide_offsets"] += 1


def register_fragments(loops,luma,hide,zone):
    """Two independent absolute reads: a 2D silhouette and a signed edge comb.

    Search every offset inside the original 20 px allowance. A pixel hidden at
    *any* tested translation cannot contribute to either peak.
    """
    if not loops:
        return {}
    left,right=(24,1896) if zone<0 else (max(24,480*zone),min(1896,480*(zone+1)))
    shapes=[p for p in loops if p[:,0].max()>=left and p[:,0].min()<right and np.ptp(p,axis=0).min()>=2.]
    if not shapes:
        return {}
    xy=np.vstack(shapes)
    lo=np.maximum([left,24],np.floor(xy.min(0)-6).astype(int))
    hi=np.minimum([right,1056],np.ceil(xy.max(0)+7).astype(int))
    w,h=hi-lo
    if w<28 or h<14:
        return {}
    raw=np.zeros((h,w),np.uint8)
    cv2.fillPoly(raw,[np.rint((p-lo)*8).astype(np.int32) for p in shapes],255,shift=3)
    mask=np.ones((h,w),np.uint8)
    for x,y,u,v in hide:
        a,b=np.maximum([0,0],np.floor([x,y]).astype(int)-lo-23)
        e,d=np.minimum([w,h],np.ceil([u,v]).astype(int)-lo+24)
        if e>a and d>b:
            mask[b:d,a:e]=0
    mask[:3]=mask[-3:]=0
    mask[:,:3]=mask[:,-3:]=0
    model=cv2.GaussianBlur(raw,(7,7),1.25)
    gx=cv2.Sobel(model,cv2.CV_32F,1,0)
    gy=cv2.Sobel(model,cv2.CV_32F,0,1)
    edge=(np.maximum(abs(gx),abs(gy))>125)&(mask!=0)
    if edge.sum()<24:
        return {}
    out={}
    x,y=lo
    for axis,key in enumerate(("dx","dy")):
        g=(gx,gy)[axis]
        sel=(abs(g)>205)&(abs((gy,gx)[axis])<.35*abs(g))&edge
        yy,xx=np.nonzero(sel)
        if len(xx)<12:
            continue
        order=np.arange(0,len(xx),max(1,len(xx)//640))
        yy,xx=yy[order],xx[order]
        if np.maximum(np.ptp(xx),np.ptp(yy))<22:
            continue
        s=np.sign(g[yy,xx])
        if min((s<0).sum(),(s>0).sum())<4:
            continue
        u=np.arange(-22,23)
        a=x+xx[:,None]+u*(axis==0)
        b=y+yy[:,None]+u*(axis==1)
        z=luma[b,a].astype(np.float32)
        grad=z[:,4:]-z[:,:-4]
        den=abs(grad).max(1)
        good=den>=15.
        if good.sum()<12:
            continue
        grad=grad[good]/den[good,None]*s[good,None]
        curve=abs(grad.mean(0))
        j=curve.argmax()
        if j==0 or j==40 or curve[j]<.60 or curve[j]-curve[abs(np.arange(41)-j)>5].max()<.12:
            continue
        agree=(grad[:,j]*np.sign(grad[:,j].mean()))>.48
        coords=np.c_[xx[good],yy[good]][agree]
        if agree.mean()<.72 or len(coords)<12 or np.ptp(coords,axis=0).max()<22 or len(np.unique(coords//12,axis=0))<3:
            continue
        offset=.5*(curve[j+1]-curve[j-1])/max(1.e-7,2*curve[j]-curve[j-1]-curve[j+1])
        out["comb_"+key]=(float(j-20+np.clip(offset,-.5,.5)),int(agree.sum()),0,0)
    if zone<0:
        return out
    # Full visible ink, including all clipped loops and holes. A whole occluder
    # is removed before correlation; do not place an artificial edge at its rim.
    yy,xx=np.nonzero(edge)
    a,b=max(0,xx.min()-5),min(w,xx.max()+6)
    t,d=max(0,yy.min()-5),min(h,yy.max()+6)
    if b-a<28 or d-t<14:
        return out
    ink=model[t:d,a:b]
    cover=mask[t:d,a:b]
    if ink[cover!=0].std()<18 or (cover!=0).sum()<380:
        return out
    patch=luma[y+t-20:y+d+20,x+a-20:x+b+20]
    match=cv2.matchTemplate(patch,ink,cv2.TM_CCOEFF_NORMED,mask=cover if not cover.all() else None)
    score=abs(np.nan_to_num(match,nan=0.,posinf=0.,neginf=0.))
    j,i=np.unravel_index(score.argmax(),score.shape)
    peak=score[j,i]
    other=score.copy()
    other[max(0,j-6):j+7,max(0,i-6):i+7]=0
    if min(i,j,40-i,40-j)<1 or peak<.74 or peak>1.001 or peak-other.max()<.12:
        return out
    if patch[j:j+d-t,i:i+b-a][cover!=0].std()<12:
        return out
    for axis,key in enumerate(("dx","dy")):
        line,u=(score[j,:],i) if axis==0 else (score[:,i],j)
        offset=.5*(line[u+1]-line[u-1])/max(1.e-7,2*peak-line[u-1]-line[u+1])
        out["visible_"+key]=(float(u-20+np.clip(offset,-.5,.5)),int(edge.sum()),0,0)
    return out



def edge_pattern(loops, image, hide, zone):
    """Match the oriented gradient of a visible 2-D fragment and disjoint strokes.

    Occlusion is dilated by the full search radius. No neighbouring translation
    supplies a missing sample, a search centre, or a tie-break for two peaks.
    """
    if not loops:
        return {}
    left,right = (24,1896) if zone<0 else (max(24,480*zone),min(1896,480*(zone+1)))
    parts = [p for p in loops if np.ptp(p,axis=0).min()>=2 and
             p[:,0].max()>=left and p[:,0].min()<right and np.max(abs(p))<1.e6]
    if not parts:
        return {}
    xy=np.vstack(parts)
    lo=np.maximum((left,24),np.floor(xy.min(0)-6).astype(int))
    high=np.minimum((right,1056),np.ceil(xy.max(0)+7).astype(int))
    w,h=high-lo
    if w<28 or h<14:
        return {}
    raw=np.zeros((h,w),np.uint8)
    cv2.fillPoly(raw,[np.rint((p-lo)*8).astype(np.int32) for p in parts],255,shift=3)
    mask=np.zeros_like(raw,bool)
    mask[4:-4,4:-4]=True
    for x,y,u,v in hide:
        a,b=np.maximum((0,0),np.floor([x,y]).astype(int)-lo-24)
        e,d=np.minimum((w,h),np.ceil([u,v]).astype(int)-lo+25)
        if e>a and d>b:
            mask[b:d,a:e]=False
    def gradients(photo):
        img=cv2.GaussianBlur(photo,(7,7),1.25)
        return [cv2.Sobel(img,cv2.CV_32F,*delta) for delta in ((1,0),(0,1))]
    x,y=lo
    dx,dy=gradients(raw)
    edge=mask&(np.hypot(dx,dy)>160.)
    if edge.sum()<48:
        return {}
    photo=gradients(image[y-20:y+h+20,x-20:x+w+20])
    out={}
    def peak(line,j):
        d=2*line[j]-line[j-1]-line[j+1]
        return float(j-20+np.clip(.5*(line[j+1]-line[j-1])/max(1.e-7,d),-.5,.5))
    for axis,key in enumerate(("dx","dy")):
        g=(dx,dy)[axis]
        # Read the two stroke polarities separately on the original luma.
        # The raster match below has no role in choosing a stroke displacement.
        yy,xx=np.nonzero(edge&(abs(g)>275.)&(abs((dy,dx)[axis])<.30*abs(g)))
        if len(xx)<20:
            continue
        sel=np.lexsort((yy,xx))
        sel=sel[np.r_[True,(np.diff(xx[sel]//4)!=0)|(np.diff(yy[sel]//4)!=0)]]
        if len(sel)<12:
            continue
        xx,yy=xx[sel],yy[sel]
        pos=np.c_[xx,yy]
        if np.ptp(pos,axis=0).max()<24:
            continue
        sign=np.sign(g[yy,xx])
        u=np.arange(-20,21)
        values=photo[axis][yy[:,None]+20+u*(axis==1),xx[:,None]+20+u*(axis==0)]
        scale=np.max(abs(values),axis=1)
        ok=scale>=45.
        if ok.sum()<12 or min((sign[ok]>0).sum(),(sign[ok]<0).sum())<4:
            continue
        v=sign[ok,None]*values[ok]/scale[ok,None]
        # Correlation with the measured signed stroke shape suppresses
        # accidental registration to the neighbouring flank of a glyph.
        model=g[np.clip(yy[:,None]+u*(axis==1),0,h-1),np.clip(xx[:,None]+u*(axis==0),0,w-1)]
        a=np.abs(model[ok])
        mid=np.argmax(a[:,17:24],axis=1)+17
        j=np.arange(len(mid))
        below,top,above=a[j,mid-1],a[j,mid],a[j,mid+1]
        loc=mid-20+np.clip(.5*(above-below)/np.maximum(1.e-7,2*top-below-above),-.5,.5)
        at=np.clip(np.arange(41)+loc[:,None],0,40)
        left=at.astype(int)
        trace=np.take_along_axis(v,left,axis=1)*(1.-(at-left))
        trace+=np.take_along_axis(v,np.minimum(40,left+1),axis=1)*(at-left)
        curve=abs(np.mean(trace,axis=0))
        j=int(np.argmax(curve))
        if j in (0,40) or curve[j]<.70 or curve[j]-curve[abs(np.arange(41)-j)>5].max()<.12:
            continue
        hit=trace[:,j]*np.sign(trace[:,j].mean())>.48
        support=pos[ok][hit]
        if hit.mean()<.74 or len(support)<10 or np.ptp(support,axis=0).max()<22 or len(np.unique(support//12,axis=0))<3:
            continue
        out["trace_"+key]=(peak(curve,j),len(support),0,0)
    if zone<0:
        return out
    # Normalized directional correlation on visible ink. Ignore the dark/light
    # polarity globally, never independently at each sample.
    yy,xx=np.nonzero(edge)
    if min(np.ptp(yy),np.ptp(xx))<12 or np.ptp(xx)<26:
        return out
    x1,x2=xx.min(),xx.max()+1
    y1,y2=yy.min(),yy.max()+1
    near=(cv2.dilate(edge.astype("uint8"),np.ones((5,5),np.uint8))>0)&mask
    weights=near[y1:y2,x1:x2].astype(np.float32)
    if weights.sum()<320:
        return out
    num=power=energy=0.
    for g,v in zip((dx,dy),photo):
        pat=g[y1:y2,x1:x2]*weights
        if np.sum(pat**2)<180.**2*24:
            return out
        patch=v[y1:y2+40,x1:x2+40]
        num+=cv2.matchTemplate(patch,pat,cv2.TM_CCORR)
        power+=cv2.matchTemplate(patch*patch,weights,cv2.TM_CCORR)
        energy+=np.sum(pat*pat)
    quality=abs(num)/np.sqrt(energy*np.maximum(power,1.))
    j,i=np.unravel_index(quality.argmax(),quality.shape)
    score=quality[j,i]
    rest=quality.copy()
    rest[max(0,j-6):j+7,max(0,i-6):i+7]=0.
    if (min(j,i,40-j,40-i)<1 or not .74<=score<=1.001 or score-rest.max()<.12
            or power[j,i]<weights.sum()*32.**2):
        return out
    for axis,key in enumerate(("dx","dy")):
        line,index=(quality[j,:],i) if axis==0 else (quality[:,i],j)
        out["pattern_"+key]=(peak(line,index),len(xx),0,0)
    return out


def temporal_support(records, index, name, zone, key):
    """Only a direct, unique measurement may complete a neighbouring trace."""
    value=records.get((index,name,zone,key),(None,))[0]
    if value is None:
        return None
    adjacent=[records.get((index+t,name,zone,key),(None,))[0] for t in (-1,1)]
    if not any(v is not None and abs(v-value)<2. for v in adjacent):
        return None
    return value

def panel_identity(f, raw, regions):
    """Identify the feature behind the original region median, before measuring any replacement."""
    a = raw
    ids = np.flatnonzero((a["family"]==5)&~a["fixed"]&(abs(a["normal"][:,0])>.76))
    names = np.asarray([p["label"] for p in f.paths.values()])
    codes = a["path"][ids]
    x = np.clip(a["uv"][ids,0]//480,0,3).astype(int)
    labels = names[codes]
    group = a["frame"][ids]
    order = np.lexsort((codes,x,labels,group))
    cuts = np.flatnonzero((np.diff(group[order])!=0)|(np.diff(x[order])!=0)|
                          (labels[order[1:]]!=labels[order[:-1]]))+1
    side = {}
    good = {(int(r["frame"]),str(r["label"]),int(r["zone"])):int(r["nx"]) for r in regions
            if np.isfinite(r["dx"])}
    for seq in np.split(order,cuts):
        if len(seq)<3:
            continue
        start=seq[0]
        key=int(group[start]),str(labels[start]),int(x[start])
        if good.get(key)!=len(seq):
            continue
        paths,counts=np.unique(codes[seq],return_counts=True)
        m=counts.argmax()
        pid=int(paths[m])
        if counts[m]>=3 and counts[m]*2>len(seq) and "_vertical" in f.keys[pid]:
            side[key]=pid
    return side


def panel_colour(raw, sign):
    """Independent white/ink registration on the other set of scan lines.

    A full search on the chroma channel, with a signed step into neutral
    substrate. Neither the luma peak nor a previous exposure selects the peak.
    """
    from .ptz_sweep_panels import RADIUS,peak
    # True 4:2:0 samples, remapped into source-pixel coordinates by panel_reads.
    u,v=raw[:,1:].astype(np.float32).transpose(1,0,2)-128.
    chroma=np.hypot(u,v)
    profile=-sign*cv2.GaussianBlur(chroma,(5,1),.86)
    median=np.median(profile,axis=0)
    loc,rival=peak(median,36)
    if abs(loc)>=18. or rival>=.65 or abs(loc-peak(median,20)[0])>.5:
        return None
    mid=RADIUS+int(round(float(loc)))
    bright=mid+sign*np.arange(5,11)
    ink=mid-sign*np.arange(5,11)
    outside=np.median(chroma[:,bright],axis=1)
    inside=np.median(chroma[:,ink],axis=1)
    contrast=raw[:,0,bright].mean(1)-raw[:,0,ink].mean(1)
    neutral=(outside<10.)&(inside-outside>7.)&(contrast>=15.)
    if neutral.sum()<max(9,.70*len(raw)):
        return None
    pos=peak(profile[neutral],36)[0]
    if np.percentile(abs(pos-loc),75)>1.5 or abs(np.median(pos[::2])-np.median(pos[1::2]))>1.:
        return None
    return float(loc)



def panel_transition(raw,sign):
    """Centres of a motion-blurred material boundary at three disjoint height sets.

    Fit the entire ramp and both shoulders. A diffuse edge can have many equal
    gradient peaks. Neither a previous frame nor the camera selects the width.
    """
    if len(raw)<27:
        return None
    from .ptz_sweep_panels import RADIUS
    # Order from coloured ink to the light substrate for either side.
    a=raw[:,:,::sign].astype(float)
    y=a[:,0]
    outside=np.median(a[:,:,-8:],axis=2)
    inside=np.median(a[:,:,:8],axis=2)
    good=((outside[:,0]-inside[:,0]>=20.)&(outside[:,0]>=144.)&
          (np.hypot(*(outside[:,1:]-128.).T)<11.))
    if good.sum()<max(27,.75*len(raw)):
        return None
    x=np.arange(-RADIUS,RADIUS+1)
    def fit(series,minimum):
        start=np.median(series[:8])
        end=np.median(series[-8:])
        if end-start<minimum:
            return None
        z=(series-start)/(end-start)
        if np.max(abs(z[:8]))>.16 or np.max(abs(z[-8:]-1.))>.16:
            return None
        # Contiguous 20--80 percent transition, no competing step on either plateau.
        u=np.flatnonzero((z[:-1]<=.5)&(z[1:]>.5))
        if len(u)!=1:
            return None
        j=u[0]
        midpoint=x[j]+(.5-z[j])/(z[j+1]-z[j])
        if abs(midpoint)>=18:
            return None
        widths=np.arange(2,51,2)
        centres=midpoint+np.arange(-4,5)*.5
        ramps=np.clip((x[None,None,:]-centres[None,:,None])/widths[:,None,None]+.5,0.,1.)
        err=(ramps-z)**2
        cost=err.mean(-1)
        h,k=np.unravel_index(cost.argmin(),cost.shape)
        if (cost[h,k]>.0049 or abs(centres[k]-midpoint)>1.5 or
                max(abs(centres[k])+widths[h]/2.,1.)>RADIUS-6 or
                np.max(err[h,k])>.24**2):
            return None
        return float(sign*centres[k])
    groups=np.array_split(np.flatnonzero(good),3)
    # Luma independently on the upper and lower third. The middle uses
    # the colour vector of the actual ink, with both chroma channels.
    dy=outside[:,0]-inside[:,0]
    mid=(y-inside[:,:1])/np.maximum(1.,dy[:,None])
    centres=[fit(np.median(y[g],axis=0),20.) for g in (groups[0],groups[2])]
    if None in centres or abs(centres[0]-centres[1])>1.:
        return None
    g=groups[1]
    colour=a[g,1:,:]
    direction=np.median(outside[g,1:]-inside[g,1:],axis=0)
    norm=np.linalg.norm(direction)
    if norm<7.:
        return None
    colour_edge=fit(np.median(np.einsum("c,ncu->nu",direction/norm,colour),axis=0),7.)
    if colour_edge is None or max(abs(colour_edge-p) for p in centres)>1.5:
        return None
    # Check each height against its own shoulder midpoint independently.
    # The collective template cannot legitimize an occluded or repeated edge.
    crossing=(mid[:,:-1]<=.5)&(mid[:,1:]>.5)
    row=np.arange(len(y))
    idx=crossing.argmax(1)
    individual=sign*(x[idx]+(.5-mid[row,idx])/np.maximum(.001,mid[row,idx+1]-mid[row,idx]))
    fitted=good&(crossing.sum(1)==1)&(abs(individual-np.mean(centres))<=1.5)
    if fitted.sum()<max(18,.75*good.sum()):
        return None
    return centres[0],centres[1],colour_edge,individual,fitted


def panel_reads(f,c,i,planes,hide,requests,inventory,records):
    """Direct luma and colour on disjoint heights of a single physical panel side."""
    if not requests:
        return
    from . import ptz_sweep_panels as panels, ptz_profiles
    codes = sorted(requests)
    xyz = np.stack([inventory[p] for p in codes])
    data = c.project(f.core,np.full(xyz.size//3,i),xyz.reshape(-1,3))
    points=data["uv"].reshape(len(codes),-1,2)
    status=data["status"].reshape(len(codes),-1)
    margin=np.array([panels.RADIUS+3.,3.])
    steps=np.arange(-panels.RADIUS,panels.RADIUS+1,dtype="f")
    for j,p in enumerate(codes):
        xy=points[j]
        good=(status[j]==0)&(xy>=margin).all(1)&(xy+margin<[1920,1080]).all(1)
        good&=~ptz_profiles.footprint(xy,margin,hide)
        # Adjacent halves must not reuse the same native chroma scan line.
        if good.sum()<18:
            continue
        span=np.ptp(xy[good],axis=0)
        if span[0]>.25*span[1] or span[1]<36.:
            continue
        heights=np.flatnonzero(good)
        pos=xy[heights]
        pos=pos[np.argsort(pos[:,1])]
        keep=[0]
        for q in range(1,len(pos)):
            if pos[q,1]-pos[keep[-1],1]>=2.:
                keep.append(q)
        pos=pos[keep]
        if len(pos)<18:
            continue
        grid=pos[:,None,:].astype("f")+np.c_[steps,steps*0]
        raw=np.stack([cv2.remap(v,grid if k==0 else (grid-.5)*.5,None,cv2.INTER_LINEAR)
                      for k,v in enumerate(planes)],axis=1)
        sign=1 if "right_vertical" in f.keys[p] else -1
        even=raw[::2]
        odd=raw[1::2]
        if np.ptp(pos[1::2,1])<32:
            continue
        test=panels.measure(even,sign,np.ptp(pos[::2,1]))
        name=f.paths[f.keys[p]]["label"]
        records[i,name,p,"panel_attempt"]=(float(test[0]) if test[-1] else None,len(pos),int((~good).sum()),0)
        ramp=panel_transition(raw,sign)
        if ramp is not None:
            upper,lower,colour,shifts,valid=ramp
            for zone in requests[p]:
                used=((pos[:,0]+shifts)//480==zone)&valid
                if used.sum()<18 or np.ptp(pos[used,1])<32 or not np.all(used[valid]):
                    continue
                for h,v in [("local",upper),("edge",lower),("colour",colour)]:
                    records[i,name,zone,"side_"+str(p)+"_"+h]=(v,int(used.sum()),0,0)
                records[i,name,p,"ramp"]=(colour,int(used.sum()),0,0)
        if not test[-1]:
            continue
        chroma=panel_colour(odd,sign)
        if chroma is None or abs(chroma-test[0])>1.5:
            continue
        signal=even[:,0].astype(float)*sign
        loc=panels.peak(signal,36)[0]
        measured=pos[::2,0]+loc
        for zone in requests[p]:
            use=(measured//480==zone)&(abs(loc-test[0])<=1.5)
            if use.sum()<5 or np.ptp(pos[::2,1][use])<22.:
                continue
            # The local subset, full-height edge and independent chroma trace
            # are stored separately even if their displacements coincide.
            for label,x in [("local",float(np.median(loc[use]))),("edge",float(test[0])),("colour",chroma)]:
                records.setdefault((i,name,zone,"side_"+str(p)+"_"+label),(x,int(use.sum()),0,0))


def panel_requests(f,identity,pts,windows,lookback):
    plan=defaultdict(lambda:defaultdict(set))
    for row in windows:
        if row["reason"]!="print" or row["level"]!="check":
            continue
        name,zone,axis=print_parts(row["material"])
        if zone<0 or axis not in ("dx","change_dx"):
            continue
        a,b=np.searchsorted(pts,[int(row["first_pts"]),int(row["last_pts"])])
        lo=max(a-(lookback if axis=="change_dx" else 0)-1,0)
        for pid in {identity.get((i,name,zone)) for i in range(a,b+1)}-{None}:
            for t in range(lo,min(b+2,len(pts))):
                plan[t][pid].add(zone)
    inventory={p:f.exact(f.keys[p],np.linspace(.12,.88,51)) for p in {p for v in plan.values() for p in v}}
    return plan,inventory


def panel_verdict(row,pts,records,identity,regions,lookback,limits):
    """A changing zone or switch from a glyph to a side terminates the temporal check."""
    name,zone,axis=print_parts(row["material"])
    if zone<0 or axis not in ("dx","change_dx"):
        return None
    start,end=np.searchsorted(pts,[int(row["first_pts"]),int(row["last_pts"])])
    pid=identity.get((start,name,zone))
    if pid is None or any(identity.get((i,name,zone))!=pid for i in range(start,end+1)):
        return None
    prefix="side_"+str(pid)+"_"
    history={int(v["frame"]) for v in regions if str(v["label"])==name and int(v["zone"])==zone
             and np.isfinite(v["dx"])}
    def read(i):
        if i in history and identity.get((i,name,zone))!=pid:
            return (None,)*3
        return tuple(records.get((i,name,zone,prefix+s),(None,))[0] for s in ("local","edge","colour"))
    def value(i,label,z,h):
        if h=="dx":
            return read(i)
        j=i
        while j>max(0,i-lookback) and j-1 in history:
            j-=1
        if i not in history or j==i:
            return (None,)*3
        span=[read(t) for t in range(j,i+1)]
        return tuple(None if None in v else v[-1]-v[0] for v in zip(*span))
    return adjudicate(row,pts,value,limits)

def same_stations(samples):
    """Intersect physical station IDs, never screen cells or nearest image locations."""
    if len(samples)!=3 or any(len(ids)<3 for ids,_,_ in samples):
        return None
    ids=np.intersect1d(samples[1][0],samples[0][0],assume_unique=True)
    ids=np.intersect1d(ids,samples[2][0],assume_unique=True)
    if len(ids)<3:
        return None
    values=[]
    for index,xy,shift in samples:
        j=np.searchsorted(index,ids)
        v=robust(shift[j],xy[j])
        if v is None:
            return None
        values.append(v)
    if max(abs(values[j]-values[1]) for j in (0,2))>=2.:
        return None
    return values,len(ids)


def add_tracks(buffer,i,name,ids,uv,shift,records,summary):
    """Track the same measured arc or edge through three exposures, without interpolation."""
    order=np.argsort(ids)
    buffer[i,name]=(ids[order],uv[order],shift[order])
    if (i-2,name) not in buffer or (i-1,name) not in buffer:
        return
    match=same_stations([buffer[j,name] for j in range(i-2,i+1)])
    if match is None:
        return
    values,count=match
    for r,v in zip(("previous","centre","next"),values):
        records[i-1,name,-1,"track_"+r]=(v,count,0,0)
    summary["station_triplets"]+=1


def confirmed_tracks(row,pts,records,answer):
    """Only supplement a failed continuity check. A quiet central reading remains a veto."""
    _,material,lo,hi=address(row)
    name,case=material.rsplit("/",1)
    threshold=6. if case=="persistent" else 4.
    begin,end=np.searchsorted(pts,[lo,hi])
    old={int(t) for r in answer["confirmed_spans"].split("|") if r
         for a,b in [map(int,r.split("-"))] for t in pts[begin:end+1] if a<=t<=b}
    hits=[]
    for i in range(begin,end+1):
        if pts[i] in old:
            hits.append(i)
            continue
        measured=records.get((i,name,-1,"normal"),(None,))[0]
        if measured is None:
            measured=records.get((i,name,-1,"retry_normal"),(None,))[0]
        trace=[records.get((i,name,-1,"track_"+r),(None,))[0] for r in ("previous","centre","next")]
        if None in trace or abs(trace[1])<threshold or measured is None or measured<threshold:
            continue
        if abs(abs(trace[1])-measured)<2. and max(abs(trace[j]-trace[1]) for j in (0,2))<2.:
            hits.append(i)
    if len(hits)==len(old):
        return answer
    spans="|".join(str(pts[q[0]])+"-"+str(pts[q[-1]]) for q in
                   np.split(hits,1+np.flatnonzero(np.diff(hits)>1)) if len(q))
    return dict(answer,confirmed=len(hits),confirmed_spans=spans,
                state="confirmed_open" if len(hits)==answer["expected"] else "pending")
