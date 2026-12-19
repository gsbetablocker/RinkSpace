"""Source-pixel checks, grouped warnings and original-frame review for ptz-quality."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .ptz_audit import check, save_json
from .ptz_inputs import digest, read, require
from .ptz_profiles import FOOTPRINT, sample_key, valid
from .ptz_quality import CONFLICT, MATCH, OFFSET, STATES, SUSPECT, classify_key
from .ptz_report import csv_file
from .ptz_signals import RULES, finite, intervals, source_time


def at(w, pts):
    return dict(programme=w["programme"], shot=w["shot"], pts=int(pts), time=source_time(pts, w["tb"]))


def runs(indices):
    if len(indices):
        yield from np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)


def counts(states):
    return dict(zip(STATES, np.bincount(states, minlength=len(STATES)).tolist()))


def peers(uv, normal, shift, measures, index, supported):
    """Test a proposed reread against interpolated flanking image evidence.

    Use only the same path, exposure and tangent branch. Neither projection
    residuals nor the shape of the model between the two neighbours are used.
    """
    result = np.full((len(index), 3), np.nan)
    if not len(index) or len(supported) < 2:
        return result
    n = normal[index]
    d = uv[supported][None, :, :]-uv[index][:, None, :]
    long = np.einsum("ijk,ik->ij", d, n[:, ::-1]*[-1, 1])
    side = np.einsum("ijk,ik->ij", d, n)
    ok = ((n @ normal[supported].T > .98) & (abs(side) <= 16) &
          (abs(long) >= 10) & (abs(long) <= 105))
    distance = np.where(ok, abs(long), np.inf)
    a, b = [np.argmin(np.where(sign*long > 0, distance, np.inf), axis=1) for sign in (-1, 1)]
    i = np.arange(len(index))
    good = ok[i, a] & ok[i, b] & (long[i, a] < 0) & (long[i, b] > 0)
    i, a, b = i[good], a[good], b[good]
    if len(i):
        u = -long[i, a]/(long[i, b]-long[i, a])
        def edge(k):
            return side[i, k]+shift[supported[k]]*np.sum(normal[supported[k]]*n[i], axis=1)
        predicted = (1-u)*edge(a)+u*edge(b)
        result[i] = np.c_[supported[a], supported[b], predicted]
    strength, spread, rival = measures[index][:, [1, 3, 5]].T
    dist = abs(result[:, 2]-shift[index])
    good &= ((dist <= 2.5) & (abs(result[:, 2])-dist >= 3.5) & (strength >= 12) &
             (spread <= 2.) & (rival <= .55))
    result[~good] = np.nan
    return result


def path_events(w, z, uv, normal, labels, material, tag, tables):
    pts, frame, pid, state = (z[k] for k in ("pts", "frame", "path", "state"))
    measures, signed, rows = (z[k] for k in ("measurements", "signed", "row"))
    shift = measures[:, 0]
    active = (rows >= 0) & ~z["fixed"] & ~z["secondary"] & (pid >= 0)
    support = (state == MATCH) | (state == OFFSET)
    group = frame.astype(np.int64)*len(labels)+pid
    interested = np.unique(group[active & ((state == OFFSET) | (state == SUSPECT))])
    valid_rows = np.flatnonzero(active & np.isin(group, interested) & (support | (state == SUSPECT)))
    seq = valid_rows[np.argsort(group[valid_rows], kind="stable")]
    splits = np.searchsorted(group[seq], interested)
    drifts = defaultdict(dict)
    peer_count = np.zeros(len(pts), int)
    for ii in np.split(seq, splits[1:]):
        if not len(ii):
            continue
        f, path = frame[ii[0]], pid[ii[0]]
        desc = dict(**at(w, pts[f]), pid=int(path), label=labels[path][1])
        candidates, ok = ii[state[ii] == SUSPECT], ii[support[ii]]
        if len(candidates):
            flanks = peers(uv, normal, shift, measures, candidates, ok)
            for i, (left, right, prediction) in zip(candidates, flanks):
                a, b = uv[i]+shift[i]*normal[i]
                corroborated = np.isfinite(prediction)
                peer_count[f] += int(corroborated)
                tables["rereads"].append(dict(**desc, row=int(rows[i]), material=material[tag[i]],
                    x=finite(uv[i, 0]), y=finite(uv[i, 1]), proposed_x=finite(a), proposed_y=finite(b),
                    shift=finite(shift[i]), packet_error=finite(signed[i]), strength=finite(measures[i, 1]),
                    spread=finite(measures[i, 3]), rival=finite(measures[i, 5]), flanked=int(corroborated),
                    left=int(rows[int(left)]) if corroborated else None,
                    right=int(rows[int(right)]) if corroborated else None, interpolated=finite(prediction)))
        if len(ok) < 3 or (state[ok] == OFFSET).sum() < 3:
            continue
        error = signed[ok]+shift[ok]
        med = np.median(error)
        agreeing = (np.sign(error) == np.sign(med)) & (state[ok] == OFFSET)
        aligned = ok[agreeing]
        if (abs(med) < 4 or agreeing.mean() < .65 or
                np.ptp(uv[aligned], axis=0).max() < 30):
            continue
        j = aligned[np.argmin(abs(error[agreeing]-med))]
        drifts[path][f] = dict(**desc, points=len(ok), agreeing=len(aligned), row=int(rows[j]),
                                packet_px=finite(np.median(signed[ok])), image_px=finite(med))
    for path, frames in drifts.items():
        signal = np.full(len(pts), np.nan)
        for f, v in frames.items():
            signal[f] = v["image_px"]
        for seq in intervals(signal, (4, 3, 1)):
            best = seq[np.argmax(abs(signal[seq]))]
            event = dict(frames[best], start=int(pts[seq[0]]), end=int(pts[seq[-1]]),
                         exposures=len(seq), median_px=finite(np.median(signal[seq])))
            tables["events"].append(event)
            tables["drift"].extend(frames[k] for k in seq)
    return peer_count


def tip_provenance(tips, z, uv):
    """Nearest same-frame, same-path original to each level crossing."""
    obs = (z["row"] >= 0) & ~z["secondary"]
    support = np.isin(z["state"], [MATCH, OFFSET])
    frame, pid = z["frame"], z["path"]
    count = np.zeros(len(tips), int)
    distance = np.full((len(tips), 2), np.nan)
    axis, f = tips[:, 2].astype(int), tips[:, 0].astype(int)
    ii = np.arange(len(f))
    point = tips[:, 4:6].copy()
    point[ii, axis] += tips[:, 6]
    point[ii, 1-axis] = np.rint(point[ii, 1-axis])+tips[:, 11]
    for path in np.unique(tips[:, 1]).astype(int):
        hits = tips[:, 1] == path
        original = obs & (pid == path)
        count[hits] = np.bincount(frame[original], minlength=len(z["pts"]))[f[hits]]
        ask = hits & np.isfinite(point).all(axis=1)
        if not ask.any():
            continue
        for j, keep in enumerate((original, original & support)):
            if keep.any():
                tree = cKDTree(np.c_[frame[keep]*10000., uv[keep]])
                d, _ = tree.query(np.c_[f[ask]*10000., point[ask]], distance_upper_bound=2500)
                distance[ask, j] = np.where(np.isfinite(d), d, np.nan)
    return count, distance


def ring_checks(w, spec, z, uv, labels, tips, flags, tables):
    n, pts = len(z["pts"]), z["pts"]
    count, distance = tip_provenance(tips, z, uv)
    valid_scan = ((tips[:, 12] < 5) & (abs(tips[:, 11]) <= 10) &
                  np.isfinite(tips[:, 7]) & (abs(tips[:, 6]-tips[:, 7]) <= 18))
    sharp = (valid_scan & (flags == 0) & (tips[:, 8] <= 20) &
             (abs(tips[:, 6]-tips[:, 7]) <= 5) & (tips[:, 12] <= 3))
    for i, t in enumerate(tips):
        tables["tips"].append(dict(**at(w, pts[int(t[0])]), index=i, label=labels[int(t[1])][1],
            axis=int(t[2]), side=int(t[3]), x=finite(t[4]), y=finite(t[5]), level=finite(t[6]),
            gradient=finite(t[7]), width=finite(t[8]), flags=int(flags[i]), usable=int(sharp[i]),
            original=int(count[i]), closest=finite(distance[i, 0]), supported=finite(distance[i, 1])))
    if not spec.get("rings"):
        return
    paths = np.array([entry[1] for entry in labels])
    for axis, sign, suffix in [(0, 1, "right"), (0, -1, "left"), (1, 1, "bottom"), (1, -1, "top")]:
        good = valid_scan & (tips[:, 2] == axis) & (tips[:, 3] == sign)
        refs = []
        for label in spec["rings"]:
            ids = np.flatnonzero(good & (paths[tips[:, 1].astype(int)] == label))
            index = np.full(n, -1, int)
            require(len(np.unique(tips[ids, 0])) == len(ids), "duplicate ring tip")
            index[tips[ids, 0].astype(int)] = ids
            refs.append(index)
        a, b = refs
        matched = np.flatnonzero((a >= 0) & (b >= 0))
        u, v = tips[a[matched]], tips[b[matched]]
        d = u[:, 4+axis]-v[:, 4+axis]
        delta, gradient = [abs(d+u[:, k]-v[:, k])-abs(d) for k in (6, 7)]
        signal = np.full(n, np.nan)
        signal[matched] = np.where((delta*gradient > 0) & (abs(gradient) >= 7), delta, np.nan)
        sizes = np.zeros(n, int)
        for seq in intervals(signal, RULES["span"]):
            sizes[seq] = len(seq)
        for f, level, grad in zip(matched, delta, gradient):
            i, j = a[f], b[f]
            tables["pairs"].append(dict(**at(w, pts[f]), side=suffix, first=int(i), second=int(j),
                level=finite(level), gradient=finite(grad), hits=int(sizes[f]), priority=int(sizes[f] >= 10),
                original_paths=int(count[i] > 0)+int(count[j] > 0),
                both_30=int((distance[[i, j], 0] <= 30).all()),
                both_supported_30=int((distance[[i, j], 1] <= 30).all()),
                hud=int(bool((flags[i] | flags[j]) & FOOTPRINT)),
                both_clear=int(sharp[i] and sharp[j])))

def regression(w, z, tables, test, windows):
    require(w["packet_sha256"] == test["packet_sha256"] and w["source_sha256"] == test["source_sha256"]
            and w["tb"] == test["tb"], "regression source changed")
    start = test["pts"]
    end = test.get("end", start)
    f = z["pts"]
    require(start in f and end in f and start <= end, "case PTS")
    key = dict(**at(w, start), name=test["name"])
    def record(criterion, value, expected):
        tables["checks"].append(dict(**key, criterion=criterion, value=value,
                                     expected=expected, passed=int(expected == value)))
    for row, expected in test.get("rows", {}).items():
        ids = np.flatnonzero((z["row"] == int(row)) & ~z["secondary"] & (f[z["frame"]] == start))
        value = STATES[z["state"][ids[0]]] if len(ids) == 1 else "absent"
        record(row, value, expected)
    for metric, expected in test.get("metrics", {}).items():
        def subset(name):
            return (v for v in tables[name][windows[name]:] if start <= v["pts"] <= end)
        if metric == "drift":
            value = sum(v["label"] == test["label"] and np.sign(v["image_px"]) == test["sign"]
                        for v in subset("drift"))
        elif metric == "hud":
            value = sum(v["hud"] for v in subset("pairs") if v["side"] == test["side"] and v["priority"])
        elif metric == "empty":
            value = sum(v["original"] == 0 for v in subset("frames"))
        elif metric == "flanked":
            value = sum(v["flanked"] for v in subset("rereads") if v["row"] == test["row"])
        elif metric == "short":
            value = sum(v["hits"] == test["hits"] for v in subset("pairs") if v["side"] == test["side"])
        elif metric == "missing":
            value = sum(v["original_paths"] == 0 for v in subset("pairs") if v["priority"])
        elif metric == "crossing":
            value = int(np.sum((z["row"] == test["row"]) & z["secondary"] & (f[z["frame"]] == start)))
        else:
            raise ValueError(metric)
        record(metric, int(value), expected)


def review_shot(item, tables, tests):
    w, src, dest, spec = item
    for stage in ("geometry", "pixels"):
        check(w, src, stage)
    require(valid(dest, "profiles", sample_key(src, spec)) and valid(dest, "scores", classify_key(dest, spec)),
            f"missing or stale quality scores {dest}")
    start = {k: len(v) for k, v in tables.items()}
    labels = read(src/"paths.json")
    with np.load(dest/"scores.npz") as data, np.load(dest/"profiles.npz") as raw, \
            np.load(src/"pixels.npz") as pix, np.load(src/"rows.npz") as packet:
        z = {k: data[k] for k in data.files}
        pts = z["pts"]
        require(np.array_equal(pts, pix["pts"]) and np.array_equal(pts, raw["pts"]) and
                np.all(np.diff(pts) == w["step"]), "clock discontinuity")
        uv, normal = raw["uv"], raw["normal"]
        tips, flags = pix["tips"], raw["tip_flags"]
        midpoint, invalid, fx = pix["midpoint_px"], pix["invalid"], pix["fx"]
        clock, mask_pts = raw["timer_on"], raw["mask_pts"]
        names, mat = packet["material"], packet["mat"]
    state, frame, origin = z["state"], z["frame"], z["origin"]
    obs = (origin >= 0) & ~z["secondary"]
    probe = origin < 0
    feature = np.isin(state, [MATCH, OFFSET])
    n = len(pts)
    require(n == w["scope"]["native_frame_count"] and obs.sum() == read(dest/"scores.json")["rows"],
            "incomplete classified shot")
    # Map observations only. Negative origins are coverage pointers.
    tag = np.full(len(frame), -1, int)
    tag[obs] = mat[origin[obs]]
    key = dict(programme=w["programme"], shot=w["shot"])
    for i in np.flatnonzero(obs & (state == CONFLICT)):
        tables["conflicts"].append(dict(**at(w, pts[frame[i]]), pid=int(z["path"][i]),
            label=labels[z["path"][i]][1], row=int(z["row"][i]), competing=labels[z["competing"][i]][1],
            x=finite(uv[i, 0]), y=finite(uv[i, 1]), measured_width=finite(z["measurements"][i, 2]),
            ring_width=finite(z["band_width"][i]), packet_error=finite(z["signed"][i]),
            before=STATES[z["lateral"][i]]))
    for i in np.unique(tag[obs]):
        use = tag == i
        for near in (False, True):
            ids = np.flatnonzero(use & (z["near"] == near))
            if len(ids):
                tables["materials"].append(dict(**key, material=names[i], near=int(near), rows=len(ids),
                                                 **counts(state[ids])))
    ring_checks(w, spec, z, uv, labels, tips, flags, tables)
    flanked = path_events(w, z, uv, normal, labels, names, tag, tables)
    def bins(mask):
        return np.bincount(frame[mask], minlength=n)
    by_state = {s: bins(obs & (state == i)) for i, s in enumerate(STATES)}
    rows, seen, tried = bins(obs), bins(probe & feature), bins(probe)
    fixed = bins(obs & z["fixed"])
    clear = bins(obs & feature)
    for k, t in enumerate(pts):
        tables["frames"].append(dict(**at(w, t), original=int(rows[k]), fixed=int(fixed[k]),
            **{s: int(v[k]) for s, v in by_state.items()}, flanked=int(flanked[k]),
            probes=int(tried[k]), probe_signal=int(seen[k]), timer=int(clock[k]),
            mask_pts=int(mask_pts[k]), fx=finite(fx[k]), invalid=int(invalid[k].any()),
            next_pts=int(pts[k+1]) if k < n-1 else None,
            midpoint_px=finite(midpoint[k]) if k < n-1 else None))
    for seq in runs(np.flatnonzero(rows == 0)):
        tables["gaps"].append(dict(**at(w, pts[seq[0]]), end=int(pts[seq[-1]]),
            end_time=source_time(pts[seq[-1]], w["tb"]), exposures=len(seq),
            with_signal=int(np.count_nonzero(seen[seq])), probes=int(tried[seq].sum()),
            probe_signal=int(seen[seq].sum())))
    tables["shots"].append(dict(**key, exposures=n, original=int(rows.sum()), **counts(state[obs]),
        crossings=int(z["secondary"].sum()), fixed=int(fixed.sum()), flanked=int(flanked.sum()),
        empty=int((rows == 0).sum()), no_support=int((clear == 0).sum()),
        probes=int(tried.sum()), probe_signal=int(seen.sum()), probe_offset=int(bins(probe & (state == OFFSET)).sum()),
        midpoints=int(np.isfinite(midpoint[:-1]).sum()), invalid=int(invalid.any(axis=1).sum()),
        timer=int(clock.sum()), events=len(tables["events"])-start["events"], tips=len(tips)))
    for test in tests:
        regression(w, z, tables, test, start)


def totals(tables):
    keys = list(tables["shots"][0])[2:]
    summary = {k: sum(row[k] for row in tables["shots"]) for k in keys}
    priority = [v for v in tables["pairs"] if v["priority"]]
    summary.update(shots=len(tables["shots"]), programmes=len({v["programme"] for v in tables["shots"]}),
        drift_frames=len(tables["drift"]), gaps=len(tables["gaps"]), priority=len(priority),
        unique_priority=len({(v["programme"], v["shot"], v["pts"]) for v in priority}),
        original_paths=[sum(v["original_paths"] == j for v in priority) for j in range(3)],
        priority_counts={k:sum(v[k] for v in priority) for k in ("both_30", "both_supported_30", "hud", "both_clear")},
        checks=len(tables["checks"]), failed=sum(1-v["passed"] for v in tables["checks"]))
    require(summary["original"] == sum(summary[k] for k in STATES), "row balance")
    return summary

def conflict_runs(items, tables):
    clocks = {(w["programme"], w["shot"]): w for w, *_ in items}
    blocked = defaultdict(Counter)
    for r in tables["conflicts"]:
        k = (r["programme"], r["shot"], r["pid"], r["label"], r["competing"])
        blocked[k][r["pts"]] += 1
    tables["identity"] = []
    for (a, b, pid, label, other), counts in blocked.items():
        w = clocks[a, b]
        t = np.asarray(sorted(counts))
        for seq in np.split(t, np.flatnonzero(np.diff(t) != w["step"])+1):
            if len(seq) < 3:
                continue
            # Show a representative frame with many conflicting readings.
            peak = min(seq, key=lambda k: (-counts[k], abs(k-seq[len(seq)//2])))
            tables["identity"].append(dict(**at(w, peak), pid=pid, label=label, competing=other,
                start=int(seq[0]), end=int(seq[-1]), exposures=len(seq), points=sum(counts[k] for k in seq)))
    tables["identity"].sort(key=lambda v: -v["exposures"])


def continuity(shift, adjacent, visible):
    """Symmetric check at the original pixel. Do not fill either missing side."""
    change = adjacent-shift[:, None]
    return (visible.all(1) & (np.max(abs(change), axis=1) <= 7.) &
            (abs(np.mean(change, axis=1)) <= 1.75))


def neighbours(args):
    (w, src, dest, spec), selected = args
    if not selected:
        return []
    from .ptz_inputs import frames
    from .ptz_pixels import people
    from .ptz_profiles import RADIUS, footprint, strips
    from .ptz_quality import measure

    rows = np.asarray(selected, np.int64)
    with np.load(dest/"scores.npz") as z, np.load(dest/"profiles.npz") as p:
        obs = np.flatnonzero((z["row"] >= 0) & ~z["secondary"])
        packet = z["row"][obs]
        order = packet.argsort()
        ids = obs[order[np.searchsorted(packet[order], rows)]]
        require(np.array_equal(z["row"][ids], rows), "missing neighbour pointer")
        uv, n, kinds = p["uv"][ids], p["normal"][ids], z["family"][ids]
        f, pts, timer = z["frame"][ids], z["pts"], p["timer_on"]
        now = z["measurements"][ids]
    targets = f[:, None]+[-1, 1]
    inside = (targets >= 0) & (targets < len(pts))
    good = np.zeros_like(inside)
    flags = np.zeros_like(targets, dtype=np.uint8)
    flags[~inside] = 1
    measured = np.full((len(ids), 2, now.shape[1]), np.nan, np.float32)
    boxes, _ = people(w, pts)
    requests = {}
    for i, j in zip(*np.nonzero(inside)):
        requests.setdefault(targets[i, j], []).append((i, j))
    for k, planes, gate in frames(w, pts):
        if k not in requests:
            continue
        i, j = np.asarray(requests[k]).T
        span = abs(n[i])*RADIUS+abs(n[i, ::-1])*6+1
        hud = w["hud"]+([spec["timer_xyxy"]] if timer[k] else [])
        flags[i, j] |= 2*footprint(uv[i], span, boxes[k]).astype(np.uint8)
        flags[i, j] |= 4*footprint(uv[i], span, hud).astype(np.uint8)
        if gate:
            flags[i, j] |= 8*footprint(uv[i], span, [gate["xy_bounds"]]).astype(np.uint8)
        raw = strips(planes, uv[i], n[i])
        m, strong, clear = measure(raw, kinds[i], n[i, 1])
        measured[i, j] = m
        good[i, j] = strong & clear & (flags[i, j] == 0) & (abs(m[:, 2]-now[i, 2]) <= 5)
    verified = continuity(now[:, 0], measured[:, :, 0], good)
    result = []
    for i, row in enumerate(rows):
        record = dict(continuous=int(verified[i]))
        for j, prefix in enumerate(("prev", "next")):
            record[prefix+"_pts"] = int(pts[targets[i, j]]) if inside[i, j] else None
            record[prefix+"_shift"] = finite(measured[i, j, 0])
            record[prefix+"_flags"] = int(flags[i, j])
            record[prefix+"_clear"] = int(good[i, j])
        result.append(record)
    return result


def recheck(items, workers, tables, summary):
    from concurrent.futures import ProcessPoolExecutor
    groups = defaultdict(list)
    for r in tables["peers"]:
        groups[r["programme"], r["shot"]].append(r)
    work = [(item, groups[item[0]["programme"], item[0]["shot"]]) for item in items]
    tasks = [(item, [v["row"] for v in rows]) for item, rows in work]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (_, rows), results in zip(work, pool.map(neighbours, tasks)):
            require(len(rows) == len(results), "missing sequence checks")
            for row, extra in zip(rows, results):
                row.update(extra)
    tables["continuous"] = [r for r in tables["peers"] if r["continuous"]]
    summary["continuous"] = len(tables["continuous"])


def width_checks(tables, summary):
    """One-to-one, near-vertical sections. The original packet has no pairing ID."""
    groups, locations = defaultdict(list), defaultdict(list)
    for r in tables["continuous"]:
        key = r["programme"], r["shot"]
        locations[key+(r["pid"],)].append(r)
        if r["label"].endswith((":outer", ":middle")):
            groups[key+(r["pts"], r["label"].rsplit(":", 1)[0])].append(r)
    tables["locations"] = []
    for rows in locations.values():
        med = np.median([abs(v["shift"]) for v in rows])
        r = min(rows, key=lambda v: abs(abs(v["shift"])-med))
        tables["locations"].append(dict(programme=r["programme"], shot=r["shot"], pid=r["pid"], label=r["label"],
            rows=len(rows), exposures=len({v["pts"] for v in rows}), median_abs_px=finite(med),
            sample_pts=r["pts"], sample_time=r["time"], sample_row=r["row"]))
    tables["locations"].sort(key=lambda v: -v["rows"])
    tables["widths"] = []
    for (a, b, pts, label), rows in groups.items():
        candidates = []
        for u in rows:
            if not u["label"].endswith(":outer"):
                continue
            for v in rows:
                if not v["label"].endswith(":middle") or abs(u["x"]-v["x"]) > 3:
                    continue
                # Both estimated normals should face out through this side.
                before, after = u["y"]-v["y"], u["proposed_y"]-v["proposed_y"]
                if not (6 <= abs(before) <= 100 and before*after > 0 and abs(after) >= 6):
                    continue
                if all((r["proposed_y"]-r["y"])/r["shift"]*np.sign(before) >= .90 for r in (u, v)):
                    candidates.append((u, v, abs(before), abs(after)))
        count = Counter(r["row"] for u, v, _, _ in candidates for r in (u, v))
        for u, v, before, after in candidates:
            if count[u["row"]] == count[v["row"]] == 1:
                tables["widths"].append(dict(programme=a, shot=b, pts=pts, time=u["time"], label=label,
                    outer=u["row"], middle=v["row"], original=finite(before), measured=finite(after),
                    delta=finite(after-before)))
    summary["locations"] = len(tables["locations"])
    summary["width_pairs"] = len(tables["widths"])
    summary["narrower"] = sum(v["delta"] <= -4 for v in tables["widths"])
    summary["wider"] = sum(v["delta"] >= 4 for v in tables["widths"])


def check_sequences(tests, tables, summary):
    tables["anchors"] = []
    for r in tables["shots"]:
        for test in tests[r["programme"], r["shot"]]:
            if not test.get("check_sequence"):
                continue
            hits = [v for v in tables["continuous"] if v["programme"] == r["programme"] and
                    v["shot"] == r["shot"] and v["pts"] == test["pts"] and v["row"] == test["row"]]
            value = len(hits)
            tables["anchors"].extend(hits)
            tables["checks"].append(dict(programme=r["programme"], shot=r["shot"], pts=test["pts"],
                time=source_time(test["pts"], test["tb"]), name=test["name"], criterion="sequence",
                value=value, expected=1, passed=int(value == 1)))
            summary["checks"] += 1
            summary["failed"] += int(value != 1)


def report(items, out, cases, compare, workers, subset):
    from .ptz_quality_page import publish
    tests = defaultdict(list)
    if cases:
        spec = read(cases)
        require(spec["schema"] == "rinkspace.ptz-quality-cases/1" and spec["cases"], "cases")
        for v in spec["cases"]:
            tests[v["programme"], v["shot"]].append(v)
        if not subset:
            require(set(tests) <= {(w["programme"], w["shot"]) for w, *_ in items}, "missing case shot")
    names = ("shots", "materials", "frames", "rereads", "conflicts", "gaps", "drift", "events",
             "tips", "pairs", "checks")
    tables = {k: [] for k in names}
    manifest = {}
    for w, src, dest, spec in items:
        key = w["programme"], w["shot"]
        review_shot((w, src, dest, spec), tables, tests[key])
        manifest["/".join(key)] = dict(tb=w["tb"], source=w["source"], source_sha256=w["source_sha256"],
            registration=w["registration_sha256"], camera=w["camera_sha256"], packet=w["packet_sha256"],
            scores=digest(dest/"scores.json"), references=str(src), directory=str(dest))
    summary = totals(tables)
    conflict_runs(items, tables)
    if compare:
        from .ptz_quality_replay import compare_cameras
        compare_cameras(items, compare, workers, tests, tables, summary)
    tables["peers"] = [v.copy() for v in tables["rereads"] if v["flanked"]]
    recheck(items, workers, tables, summary)
    width_checks(tables, summary)
    check_sequences(tests, tables, summary)
    tables["events"].sort(key=lambda v: (-v["exposures"], -abs(v["median_px"])))
    tables["gaps"].sort(key=lambda v: -v["exposures"])
    for k, rows in tables.items():
        csv_file(out/(k+".csv"), rows, list(rows[0]) if rows else ["programme", "shot"])
    save_json(out/"bindings.json", dict(report=digest(Path(__file__)), cases=digest(cases) if cases else None,
                                        compare=digest(compare) if compare else None,
                                        shots=manifest))
    save_json(out/"summary.json", summary)
    print(summary, flush=True)
    publish(items, tables, summary, out)
    require(summary["failed"] == 0, "failed source checks, see checks.csv")
