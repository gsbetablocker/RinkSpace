"""Programme-level regression, remaining work and inter-camera evidence on a frozen scene."""

from __future__ import annotations

from argparse import Namespace
from collections import Counter, defaultdict, deque
from pathlib import Path
import traceback

import numpy as np

from .. import ptz_storage
from ..session import ptz_autofit as auto
from .ptz_acceptance import benchmark, coverage, table
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import checked, digest, read, require
from .ptz_report import csv_file
from .ptz_reconstruction import seed_camera
from .ptz_admission import load_camera
from .ptz_ring_check import contour_signals


def group_issues(rows, step):
    """Rank causes across programmes. Keep missing support distinct from measured offsets."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["mount"], row["reason"], row["material"]].append(row)
    out = []
    for (mount, reason, material), group in groups.items():
        shots = {(r["programme"], r["shot"]) for r in group}
        breadth = len({p for p, k in shots})
        intervals = auto.review_queue(group, step)
        length = sum((r["last_pts"] - r["first_pts"]) // step + 1 for r in intervals)
        worst = max(group, key=lambda r: r["priority"])
        severity = max(r["severity"] for r in group)
        if worst["evidence"] == "gap":
            route = "coverage"
        elif worst["evidence"] in ("fit", "stroke"):
            route = "verify_identity"
        elif reason in ("flow", "drift", "reversal"):
            route = "motion"
        elif breadth > 1:
            route = "shared_pattern"
        else:
            route = "local_measurement"
        impact = breadth * np.log1p(len(shots)) * np.log1p(length)
        # Frequency of the same task is the number of distinct review visits it could save.
        gain = len(intervals)
        rank = (1.0 + min(severity, 5.0)) * impact * np.log1p(gain)
        out.append(
            dict(
                mount=mount,
                reason=reason,
                material=material,
                action=route,
                score=round(rank, 3),
                severity=round(severity, 3),
                programmes=breadth,
                shots=len(shots),
                exposures=length,
                visits=gain,
                windows=len(group),
                example_programme=worst["programme"],
                shot=worst["shot"],
                pts=int(worst["peak_pts"]),
                peak_px=worst["peak_px"],
            )
        )
    return sorted(out, key=lambda r: (-r["score"], -r["severity"], r["reason"], r["material"]))


def ring_screen(w, k, item, f):
    """Conditional first-order response of the centre of a visible diameter to ice XY translation."""
    info = item["final"]
    p = w["out"] / "automatic" / item["selected"] / (k + ".pixels.npz")
    require(digest(p) == info["ledger"] and digest(auto.camera_path(w, k)) == info["camera"], "changed selection")
    c = load_camera(w, k, seed_camera(w, k), w["solution"])
    with np.load(p) as z:
        require(
            str(z["camera_sha256"]) == info["camera"] and np.array_equal(c.pts, z["pts"]),
            "changed accepted ledger clock",
        )
        if "tip_pairs" not in z:
            return [], []
        labels, tips, pairs, side = z["band_labels"], z["tips"], z["tip_pairs"], z["tip_reason"]
        bands = contour_signals(z["bands"], labels, len(c.pts))
    lookup = {(int(row[0]), int(row[9]), int(row[1])): row[2] for row in tips[side == "direct"]}
    samples, disagreements = [], []
    windows = table(p.with_name(k + ".windows.csv"))
    contour_hits = coverage(windows, w["step"], ("ring_contour",))
    tip_hits = coverage(windows, w["step"], ("ring_tips",))
    for pid in np.unique(pairs[:, 1].astype(int)):
        label = str(labels[pid])
        selected = pairs[pairs[:, 1] == pid]
        frame = selected[:, 0].astype(int)
        ids = np.repeat(frame, 2)
        s = np.array([lookup[i, pid, h] for i in frame for h in (-1, 1)])
        u = c.project(f.core, ids, f.exact(f.keys[pid], s), jac=True)
        require(not u["status"].any(), "invalid paired extremum")
        J = u["jacobian_xyz"][:, 0, :2].reshape(-1, 2, 2).mean(1) / (1000.0 * w["metres"])
        for j, i in enumerate(frame):
            a, b, l, r = selected[j, 2:]
            x = 0.5 * (a + b)
            chord = 0.5 * (l + r)
            band = bands[label][i] if label in bands else np.nan
            row = dict(
                programme=w["scope"]["programme_id"],
                shot=k,
                mount=item["mount"],
                pts=int(c.pts[i]),
                material=label,
                dx=x,
                chord=chord,
                band=band if np.isfinite(band) else None,
                width=b - a,
                x_px=float(np.mean(u["uv"][2 * j : 2 * j + 2, 0])),
                jx=J[j, 0],
                jy=J[j, 1],
            )
            consistent = np.isfinite(band) and max(abs(x - band), abs(chord - band)) <= 5.0
            row["corroborated"] = int(consistent)
            key = k, label, int(c.pts[i])
            row["tip_alarm"] = key in tip_hits
            row["contour_alarm"] = key in contour_hits
            row["quiet_pair"] = max(abs(x), abs(chord)) < 4.0
            row["scale_disagreement"] = bool(
                np.isfinite(band)
                and ((row["tip_alarm"] and abs(band) < 4.0) or (row["quiet_pair"] and abs(band) >= 8.0))
            )
            samples.append(row)
            if np.isfinite(band) and x * band < 0 and x * chord > 0 and min(abs(x), abs(chord), abs(band)) >= 8.0:
                disagreements.append(row)
    return samples, disagreements


def cross_readings(rows):
    """Agreement on the batch itself. No trajectory inherits historical labels."""
    result = Counter()
    for r in rows:
        result["pairs"] += 1
        if r["tip_alarm"]:
            result["strong_pairs"] += 1
            result["strong_pairs_read"] += int(r["band"] is not None)
            result["strong_pairs_alarmed"] += int(r["contour_alarm"] and r["band"] is not None)
        if r["quiet_pair"]:
            result["quiet_pairs"] += 1
            result["quiet_pairs_read"] += int(r["band"] is not None)
            result["quiet_pairs_alarmed"] += int(r["contour_alarm"] and r["band"] is not None)
        result["scale_disagreements"] += int(r["scale_disagreement"])
    return dict(result)


def geometry_screen(rows, count):
    """Each programme/mount gets one vote. Require every represented mount to improve."""
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["material"]].append(r)
    result = []
    for label, items in sorted(by_label.items()):
        cells = defaultdict(list)
        for r in items:
            if r["corroborated"]:
                cells[r["programme"], r["mount"]].append(r)
        valid = {key: v for key, v in cells.items() if len(v) >= 3}
        programmes = len({p for p, m in valid})
        mounts = sorted({m for p, m in valid})
        row = dict(
            material=label,
            pairs=len(items),
            supported=sum(map(len, valid.values())),
            programmes=programmes,
            mounts=len(mounts),
            verdict="insufficient",
        )
        result.append(row)
        if not valid:
            continue
        # Equalise influence of dense slow-motion sequences first by shot, then by programme/installation.
        obs, keys = [], []
        for key, values in valid.items():
            groups = defaultdict(list)
            for r in values:
                groups[r["shot"]].append([r["jx"], r["jy"], r["dx"]])
            obs.append(np.median([np.median(g, axis=0) for g in groups.values()], axis=0))
            keys.append(key)
        obs = np.array(obs)
        A, y = obs[:, :2], obs[:, 2]
        row["before_px"] = float(np.median(abs(y)))
        for m in mounts:
            use = np.array([a == m for p, a in keys])
            row[m + "_signed_px"] = float(np.median(y[use]))
        if len(mounts) < 2 or len(y) < 3 or np.linalg.matrix_rank(A) < 2 or np.linalg.cond(A) > 20:
            continue
        xy = np.linalg.lstsq(A, y, rcond=None)[0]
        error = y - A @ xy
        row.update(dx_mm=xy[0], dy_mm=xy[1], after_px=float(np.median(abs(error))))
        improved = []
        for m in mounts:
            use = np.array([a == m for p, a in keys])
            delta = np.median(abs(y[use])) - np.median(abs(error[use]))
            row[m + "_gain_px"] = delta
            improved.append(delta > 0 and np.percentile(abs(error[use]), 95) <= np.percentile(abs(y[use]), 95))
        if programmes < count:
            row["verdict"] = "partial_coverage"
        elif all(improved) and row["after_px"] < row["before_px"]:
            row["verdict"] = "joint_test_needed"
        else:
            row["verdict"] = "conflict"
    return result


def shared_centres(rows, count):
    """Test a common ice displacement across all observed bands of the same house.

    First reduce each shot, then each programme, installation and band to a single
    observation. Test every band and installation separately after the joint step.
    """
    sets = defaultdict(list)
    for r in rows:
        if r["corroborated"]:
            house, _, band = r["material"].rpartition(":")
            if house and band in ("inner", "outer"):
                sets[house].append(r)
    result = []
    for house, group in sorted(sets.items()):
        cells = defaultdict(list)
        for r in group:
            cells[r["programme"], r["mount"], r["material"]].append(r)
        samples, keys = [], []
        for key, values in sorted(cells.items()):
            if len(values) < 3:
                continue
            parts = defaultdict(list)
            for r in values:
                parts[r["shot"]].append([r["jx"], r["jy"], r["dx"]])
            samples.append(np.median([np.median(g, axis=0) for g in parts.values()], axis=0))
            keys.append(key)
        if len({label for _, _, label in keys}) < 2 or len({m for _, m, _ in keys}) < 2:
            continue
        obs = np.array(samples)
        A, y = obs[:, :2], obs[:, 2]
        if np.linalg.matrix_rank(A) < 2 or np.linalg.cond(A) > 20:
            continue
        # One vote per programme and mount even when both bands are readable.
        counts = Counter((p, m) for p, m, label in keys)
        weight = np.array([1.0 / np.sqrt(counts[p, m]) for p, m, label in keys])
        delta = np.linalg.lstsq(A * weight[:, None], y * weight, rcond=None)[0]
        residual = y - A @ delta
        complete = all(len({p for p, m, l in keys if l == label}) == count for label in {l for p, m, l in keys})
        for mount, label in sorted({(m, l) for p, m, l in keys}):
            idx = np.array([m == mount and l == label for p, m, l in keys])
            pre, post = abs(y[idx]), abs(residual[idx])
            gain = float(np.median(pre) - np.median(post))
            p95 = float(np.percentile(pre, 95) - np.percentile(post, 95))
            result.append(
                dict(
                    house=house,
                    material=label,
                    mount=mount,
                    programmes=int(idx.sum()),
                    complete=complete,
                    dx_mm=float(delta[0]),
                    dy_mm=float(delta[1]),
                    before_px=float(np.median(pre)),
                    after_px=float(np.median(post)),
                    gain_px=gain,
                    p95_gain_px=p95,
                    passed=bool(gain > 0.0 and p95 >= 0.0),
                )
            )
    return result


def read_programme(w):
    from ..session.ptz_reconstruct import navigation_consensus
    from ..session import ptz_reconstruct

    root = w["out"] / "automatic"
    info = read(root / "summary.json")
    require(
        info["binding"] == auto.signatures(w)
        and info["held_out"] == 0
        and list(info["shots"]) == list(w["shots"])
        and info["programme"] == w["scope"]["programme_id"],
        "foreign batch result",
    )
    export = checked(info["camera"])
    require(export == (w["out"] / "export" / "camera.npz").resolve(), "foreign camera export")
    with np.load(export) as batch:
        require(
            str(batch["geometry_sha256"]) == w["field"]
            and str(batch["source_sha256"]) == w["source_sha256"]
            and np.array_equal(batch["native_time_base"], w["tb"])
            and list(batch["shot_ids"]) == list(w["shots"]),
            "export header",
        )
        for k, item in info["shots"].items():
            require(item == read(root / (k + ".json")), "incomplete shot journal " + k)
            if "guarded" in item["trials"]:
                require(
                    item["trials"]["guarded"]["policy_sha256"] == digest(Path(ptz_reconstruct.__file__)),
                    "guard policy changed",
                )
            with np.load(auto.camera_path(w, k)) as selected:
                for target, src in (
                    ("pts", "pts"),
                    ("times", "time"),
                    ("controls", "ctrl"),
                    ("rig", "rig"),
                    ("first", "first"),
                    ("dt", "dt"),
                ):
                    require(
                        np.array_equal(batch[k + "_" + target], selected[src]),
                        "export mismatch " + k + "/" + target,
                    )
    views = read(w["out"] / "references" / "index.json")["views"]
    require(
        views
        and all(v["programme"] != info["programme"] and v["source_sha256"] != w["source_sha256"] for v in views),
        "target leakage",
    )
    corrected = []
    for k, shot in w["shots"].items():
        # Certify that a previously built anchor set gives exactly the current automatic decision.
        with np.load(w["out"] / (k + "_seed.npz")) as z, np.load(w["out"] / (k + "_matches.npz")) as m:
            require(
                np.array_equal(z["pts"], shot["pts"])
                and np.array_equal(z["live"], shot["live"])
                and str(z["field_sha256"]) == w["field"]
                and str(z["config_sha256"]) == w["config_sha256"]
                and str(z["matches_sha256"]) == digest(w["out"] / (k + "_matches.npz")),
                "stale navigation",
            )
            x, ids, y, changes, propagated = navigation_consensus(
                m["rows"][:, 0].astype(int),
                z["votes"],
                z["weight"],
                z["background_travel"],
            )
            require(
                np.array_equal(z["anchors"], ids)
                and np.array_equal(z.get("propagated_pts", []), z["pts"][propagated])
                and np.array_equal(z["anchor_ptz"], y)
                and np.array_equal(x, z["context_initial"]),
                "needs navigation replay " + k,
            )
            corrected.extend((k, int(z["pts"][j]), "vote") for j in changes)
            corrected.extend((k, int(z["pts"][j]), "flow") for j in propagated)
    return info, corrected


def problem_workload(rows, step):
    """Separate observed errors from identity conflicts, checks of old fit rows, and missing coverage."""
    full, queue = auto.workload(rows, step)
    sources = [r for r in rows if r["evidence"] == "measured"]
    addressed, _ = auto.workload(sources, step)
    full.update(direct_visits=addressed["review_intervals"], direct_exposures=addressed["review_exposures"])
    return full, queue


def print_evidence(k, z, step, lookback):
    """Adapt compact ledgers to the existing same-zone template/stroke check."""
    words, zones = defaultdict(list), defaultdict(list)
    pts = z["pts"]
    history = defaultdict(lambda: deque(maxlen=lookback))
    for name, ledger in (("words", words), ("regions", zones)):
        template = name == "words"
        for row in z.get(name, ()):
            if template and (not row["selected"] or row["status"] != "ok"):
                continue
            t = int(pts[int(row["frame"])])
            label = str(row["label"])
            zone = int(row["x"] // 480) if template else int(row["zone"])
            identity = (row["word"], row["part"]) if template else (zone,)
            for axis in ("x", "y"):
                signal = "d" + axis
                x = float(row[signal])
                if not np.isfinite(x) or (not template and row["n" + axis] < 5):
                    continue
                seq = history[label, identity, axis]
                if seq and seq[-1][0] + step != t:
                    seq.clear()
                ledger[k, t, label, signal].append((zone, x))
                if seq:
                    ledger[k, t, label, "change_" + signal].append((zone, x - seq[0][1]))
                seq.append((t, x))
    return words, zones


def classify(w, info, issues, samples, conflicts):
    """Assign evidence, never waive an alarm. Only opposing direct readings need arbitration."""
    from .ptz_visual_check import print_verdict

    step = w["step"]
    lookback = max(1, round(0.2 * w["tb"][1] / (step * w["tb"][0])))
    dual = {
        (r["shot"], r["material"], r["pts"])
        for r in samples
        if r["corroborated"] and min(abs(r["dx"]), abs(r["chord"]), abs(r["band"])) >= 8.0
    }
    ambiguous = {(r["shot"], r["material"], r["pts"]) for r in conflicts}
    for k, item in info["shots"].items():
        p = w["out"] / "automatic" / item["selected"] / (k + ".pixels.npz")
        with np.load(p) as z:
            support = print_evidence(k, z, step, lookback)
        for row in issues:
            if row["shot"] != k:
                continue
            reason, material = row["reason"], row["material"]
            basis = row["evidence"]
            if reason == "print":
                parts = material.split("/")
                record = dict(row, exposures=int(row["exposures"]))
                if len(parts) == 3 and not parts[1].isdigit():
                    record["material"] = "/".join([parts[0], parts[1], "", parts[2]])
                    row["evidence"] = "measured"
                basis = print_verdict(record, step, *support)
            if reason in ("ring_contour", "ring_tips"):
                keys = {(k, material, t) for t in range(int(row["first_pts"]), int(row["last_pts"]) + 1, step)}
                basis = "opposed" if keys & ambiguous else "paired" if keys & dual else "single"
            row["basis"] = basis
            row["route"] = (
                "conflict"
                if basis == "opposed"
                else (
                    "coverage"
                    if basis == "gap"
                    else (
                        "remeasure"
                        if basis
                        in (
                            "brief_stroke",
                            "stroke_only",
                            "word_disagrees",
                            "fit",
                            "unresolved",
                            "brief_word",
                            "two_zones",
                        )
                        else "repair"
                    )
                )
            )


def raw_values(root, k, variant, expected, alarm_px, *, restore=False):
    """Reconstruct the selector's address space from the saved independent measurements."""
    stem = root / variant / k
    path = stem.with_suffix(".pixels.npz")
    require(digest(path) == expected["ledger"], "modified source ledger")
    with np.load(path) as z:
        q = {name: z[name] for name in ("pts", "tip_pairs", "band_labels") if name in z}
        r = {name: z[name] for name in ("pts", "reversal_delta", "reversal_alarm")}
        extra = {"words": z["words"]} if "words" in z else {}

    def numeric(name, keys):
        rows = table(stem.with_suffix("." + name + ".csv"))
        for row in rows:
            for key in keys:
                row[key] = float(row[key] or "nan")
        return rows

    tables = (
        numeric("exposures", ["blue_px", "yellow_px", "p95_px"]),
        numeric("intervals", ["flow_px", "drift_px", "weak"]),
        (),
        numeric("materials", ["ice_px", "relative_px"]),
        numeric("contours", ["dx_px"]),
    )
    require(np.array_equal([int(t["pts"]) for t in tables[0]], r["pts"]), "measurement clock")
    state = dict(q=q, r=r, extra=extra, tables=tables, alarm_px=alarm_px)
    if restore:
        windows = numeric("windows", ["peak_px"])
        for row in windows:
            for key in ("first_pts", "last_pts", "peak_pts", "exposures"):
                row[key] = int(row[key])
        state.update(info=expected, tables=(*tables[:2], windows, *tables[3:]))
        return state
    return auto.signals(state)


def resolved_windows(windows, before, after, step):
    """Require a fresh comparable read below the limit at EVERY originally bad address.

    A motion alarm spans the two end exposures but is measured at its original start.
    Unscored classes and losses stay in the denominator of the workload report.
    """
    result = []
    for r in windows:
        if r["level"] != "check":
            continue
        reason, label = r["reason"], r["material"]
        first, last = int(r["first_pts"]), int(r["last_pts"])
        if reason in ("flow", "drift"):
            first = last = int(r["peak_pts"])
        if reason == "print":
            parts = label.split("/")
            # In windows empty word subdivisions are omitted. Never match zone numbers to words.
            if len(parts) == 3 and not parts[1].isdigit():
                label = "/".join([parts[0], parts[1], "", parts[2]])
        keys = [(reason, label, pts) for pts in range(first, last + step, step)]
        active = [key for key in keys if key in before and abs(before[key][0]) >= before[key][1]]
        missing = sum(key not in after for key in active)
        fixed = sum(key in after and abs(after[key][0]) < before[key][1] for key in active)
        if not active or len(active) != len(keys) or reason in ("fit", "row_p95"):
            # In particular, change-of-stroke alerts and template displacement are not interchangeable.
            status = "unscored"
        elif missing:
            status = "lost"
        elif len(active) == fixed:
            status = "resolved"
        elif fixed:
            status = "partial"
        else:
            status = "open"
        result.append(dict(r, status=status, measured=len(active), missing=missing, below=fixed))
    return result


def repair_counts(rows):
    counts = Counter(r["status"] for r in rows)
    n = len(rows) - counts["unscored"]
    return dict(
        scored=n,
        unscored=counts["unscored"],
        resolved=counts["resolved"],
        partial=counts["partial"],
        lost=counts["lost"],
        unresolved=counts["open"],
        resolved_rate=counts["resolved"] / n if n else None,
    )


def quality(w, info):
    """Report pooled percentiles over original rows, and per-material repairs over raw evidence."""
    root = w["out"] / "automatic"
    repairs, addresses = [], []
    residuals = defaultdict(list)
    for k, item in info["shots"].items():
        selected = item["selected"]
        variants = ("initial", selected) if selected != "initial" else ("initial",)
        values = {}
        for name in variants:
            expected = item["initial" if name == "initial" else "final"]
            stem = root / name / k
            require(digest(stem.with_suffix(".npz")) == expected["camera"], "changed fitted camera")
            with np.load(stem.with_suffix(".npz")) as z:
                x = np.abs(z["err"])
                require(
                    len(x) == expected["observations"]
                    and str(z["data_sha256"]) == item["data"]
                    and abs(np.percentile(x, 95) - expected["p95_px"]) < 1.0e-6,
                    "inconsistent row residuals",
                )
            flow = [float(r["flow_px"]) for r in table(stem.with_suffix(".intervals.csv"))]
            key = "before" if name == "initial" else "after"
            residuals[key].append(x)
            residuals[key + "_flow"].append(np.asarray(flow))
            values[name] = raw_values(root, k, name, expected, (w.get("print_groups") or {}).get("alarm_px", 4.0))
        if selected == "initial":
            residuals["after"].append(x)
            residuals["after_flow"].append(np.asarray(flow))
        else:
            change = auto.compare_values(values["initial"], values[selected])
            for status in ("new", "recovered"):
                for key in change[status]:
                    reason, material, pts = key
                    x0, limit = values["initial"][key]
                    x1 = values[selected][key][0]
                    addresses.append(
                        dict(
                            programme=info["programme"],
                            shot=k,
                            variant=selected,
                            mount=item["mount"],
                            status=status,
                            reason=reason,
                            material=material,
                            pts=pts,
                            before_px=x0,
                            after_px=x1,
                            threshold_px=limit,
                        )
                    )
            trial = item["trials"][selected]
            require(
                not change["missing"]
                and not change["regressions"]
                and len(change["recovered"]) == trial["recovered"]
                and len(change["new"]) == trial["newly_above"],
                "could not reproduce paired pixel comparison " + k,
            )
        initial = table(root / "initial" / (k + ".windows.csv"))
        records = resolved_windows(initial, values["initial"], values[selected], w["step"])
        repairs.extend(dict(programme=info["programme"], selected=selected, **r) for r in records)
    stats = repair_counts(repairs)
    for name, seq in residuals.items():
        pool = np.concatenate(seq)
        require(name.endswith("_flow") or np.all(np.isfinite(pool)), "nonfinite observation")
        stats[name + "_p95"] = float(np.nanpercentile(pool, 95)) if np.isfinite(pool).any() else None
    return repairs, stats, addresses


def tail_by_path(pid, error, labels):
    """Identify concentration in the original fitted packet. Keep this separate from pixel evidence."""
    high = np.abs(error) > 10.0
    counts = np.bincount(pid[high])
    if not len(counts):
        return dict(over10=0, tail_material="", tail_count=0, tail_fraction=None)
    peak = int(counts.argmax())
    return dict(
        over10=int(high.sum()),
        tail_material=labels[peak],
        tail_count=int(counts[peak]),
        tail_fraction=float(counts[peak] / high.sum()),
    )


def reach(w, k, item, f):
    """Compare each successful band read against original (frame, path), not just shot coverage."""
    root = w["out"]
    selected = root / "automatic" / item["selected"]
    with np.load(root / (k + "_final_data.npz")) as a, np.load(selected / (k + ".pixels.npz")) as z:
        pid = a["path"].astype(np.int64)
        with np.load(selected / (k + ".npz")) as camera:
            stats = tail_by_path(pid, camera["err"], [p["label"] for p in f.paths.values()])
        stats["inferred_crossings"] = int((a["family"] == 7).sum())
        if "bands" not in z:
            return stats
        n = len(z["pts"])
        keys = pid * n + a["frame"]
        bands, labels = z["bands"], z["band_labels"]
        reads = bands[bands[:, 2] == 0]
        i, pid = reads[:, :2].astype(int).T
        represented = np.isin(pid * n + i, keys)
        alarms = coverage(table(selected / (k + ".windows.csv")), w["step"], ("ring_contour",))
        pts = z["pts"]
        marked = np.asarray([(k, labels[p], int(pts[j])) in alarms for j, p in zip(i, pid)], bool)
        require(len(reads) == item["final"]["counts"]["contour_reads"], "inconsistent scan count")
        return dict(
            **stats,
            contour_reads=len(reads),
            contour_without_row=int((~represented).sum()),
            contour_alarm_reads=int(marked.sum()),
            contour_alarm_without_row=int((marked & ~represented).sum()),
            no_flank_packet=int("flanks_sha256" not in a),
            alarm_without_flank_packet=int(marked.sum()) if "flanks_sha256" not in a else 0,
        )


def trial_rows(info):
    for k, item in info["shots"].items():
        for name, trial in item["trials"].items():
            yield dict(
                programme=info["programme"],
                shot=k,
                mount=item["mount"],
                candidate=name,
                selected=int(name == item["selected"]),
                decision=trial["decision"],
                motion_gate=trial.get("motion_gate"),
                jumps=trial.get("jumps"),
                rechecked=trial.get("rechecked"),
                columns=trial.get("supplements", {}).get("columns", 0),
                tips=trial.get("supplements", {}).get("tips", 0),
                pixel_replay=int("verification" in trial),
                lost=trial.get("lost"),
                recovered=trial.get("recovered"),
                newly_above=trial.get("newly_above"),
                local_regressions=len(trial.get("regressions", ())),
            )


def inventory(w, info, reselected):
    rows, conflicts, case_rows = [], [], []
    f = field(w)
    f.core.motion_projection_threads = 1
    root = w["out"] / "automatic"
    for k, item in info["shots"].items():
        values, disagree = ring_screen(w, k, item, f)
        rows.extend(values)
        conflicts.extend(disagree)
        source = root / item["selected"]
        frames = table(source / (k + ".exposures.csv"))
        intervals = table(source / (k + ".intervals.csv"))
        shot = w["shots"][k]
        pts = shot["pts"][shot["live"]]
        require(
            np.array_equal([int(r["pts"]) for r in frames], pts)
            and len(intervals) + 1 == len(pts)
            and all(
                (int(r["pts"]), int(r["next_pts"]), int(r["mid_num"]), int(r["mid_den"])) == (a, b, a + b, 2)
                and np.isfinite(float(r["curvature_px"]))
                for r, a, b in zip(intervals, pts, pts[1:])
            ),
            "incomplete exposure or midpoint ledger",
        )
        require(digest(w["out"] / (k + "_final_data.npz")) == item["data"], "changed observation packet")
        base, final = item["initial"], item["final"]
        trial = item["trials"].get(item["selected"], {})
        case_rows.append(
            dict(
                programme=info["programme"],
                shot=k,
                mount=item["mount"],
                selected=item["selected"],
                observations=final["observations"],
                exposures=len(pts),
                intervals=len(intervals),
                first_pts=int(pts[0]),
                last_pts=int(pts[-1]),
                p95_before=base["p95_px"],
                p95=final["p95_px"],
                flow_before=base["flow"].get("p95"),
                flow_p95=final["flow"].get("p95"),
                flow_max=final["flow"].get("maximum"),
                exposure_checks=final["counts"]["check"],
                weak=final["counts"]["weak"],
                reversals=final["counts"]["reversals"],
                motion=final["counts"]["motion"],
                recovered=trial.get("recovered", 0),
                new=trial.get("newly_above", 0),
                reselected=sum(name == k and source == "vote" for name, t, source in reselected),
                propagated=sum(name == k and source == "flow" for name, t, source in reselected),
                **reach(w, k, item, f),
            )
        )
    return rows, conflicts, case_rows


def conflicts_for_review(conflicts, step):
    """One decision per overlapping conflict. Explicitly retain every affected source tick."""
    rows = [
        dict(
            r,
            first_pts=r["pts"],
            last_pts=r["pts"],
            peak_pts=r["pts"],
            severity=min(abs(r["dx"]), abs(r["band"])) / 8.0,
            reason="inconsistent centre direction",
        )
        for r in conflicts
    ]
    return auto.review_queue(rows, step)


def revisit(w, info, records, bench):
    """Same source addresses on the new cameras. Old labels are not ground truth for the new fit."""
    if not bench or w["source_sha256"] != bench["source"]:
        return []
    requested = bench["required"]
    out = []
    for key in requested:
        k, label = key.split("/", 1)
        times = bench["required"][key]["pts"]
        name = info["shots"][k]["selected"]
        folder = w["out"] / "automatic" / name
        status = {int(r["pts"]): r["status"] for r in table(folder / (k + ".exposures.csv"))}
        alerts = coverage(table(folder / (k + ".windows.csv")), w["step"], ("ring_contour",))
        signed = {
            int(r["pts"]): float(r["dx_px"])
            for r in table(folder / (k + ".contours.csv"))
            if r["material"] == label and r["decision"] == "measured"
        }
        tips = {r["pts"]: r for r in records if (r["shot"], r["material"]) == (k, label)}
        for t in times:
            row = tips.get(t, {})
            out.append(
                dict(
                    programme=info["programme"],
                    shot=k,
                    pts=t,
                    material=label,
                    variant=name,
                    status=status[t],
                    band=signed.get(t),
                    dx=row.get("dx"),
                    chord=row.get("chord"),
                    corroborated=row.get("corroborated", 0),
                    contour_alarm=t in signed and (k, label, t) in alerts,
                )
            )
    return out


def examples(dest, completed, issues, revisit_rows, human):
    """At most one full resolution pair per programme, chosen without tuning individual shots."""
    import cv2
    from .ptz_inputs import frames
    from .ptz_reconstruction import render
    from .ptz_signals import source_time

    items = []
    for w, info, changed in completed:
        name = info["programme"]

        def matching(rows):
            return [r for r in rows if r["programme"] == name]

        candidates = matching(revisit_rows)
        backlog = matching(human)
        remaining = matching(issues)
        if backlog:
            r = backlog[0]
            k, t, message = r["shot"], r["peak_pts"], "测量方向相反 · " + r["material"]
        elif changed:
            k, t, basis = changed[0]
            message = "导航重选" if basis == "vote" else "导航由相邻实测运动回推"
        elif candidates:
            r = candidates[len(candidates) // 2]
            k, t, message = r["shot"], r["pts"], "回归位置 · " + r["material"]
        elif remaining:
            r = max(remaining, key=lambda x: (x["basis"] == "paired", x["evidence"] == "measured", x["priority"]))
            k, t, message = r["shot"], int(r["peak_pts"]), r["reason"] + " · " + r["material"]
        else:
            k = next(iter(w["shots"]))
            ts = w["shots"][k]["pts"][w["shots"][k]["live"]]
            t, message = int(ts[len(ts) // 2]), "抽查"
        c = load_camera(w, k, seed_camera(w, k), w["solution"])
        ix = np.flatnonzero(c.pts == t)
        require(len(ix) == 1, "example clock")
        i = int(ix[0])
        ((_, source, _),) = frames(w, c.pts[i : i + 1], bgr=True)
        overlay = render(w, field(w), c, i, source.copy(), k)[:, :1920]
        # The generic diagnostic renderer writes its own review title over the score.
        overlay[:65] = source[:65]
        result = dict(programme=name, shot=k, pts=int(t), time=source_time(t, w["tb"]), reason=message)
        for key, im in (("raw", source), ("overlay", overlay)):
            path = dest / (name + "_" + key + ".jpg")
            ok, data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            require(ok, "encoding QA pair")
            with ptz_storage.staging(path) as tmp:
                tmp.write_bytes(data.tobytes())
                ptz_storage.publish(tmp, path)
            result[key] = path.name
        items.append(result)
    return items


def dashboard(dest, result, priorities, revisits):
    """Self-contained offline summary. All on-screen figures link to the address-level ledgers."""
    from html import escape

    def fmt(val):
        if val is None:
            return "—"
        if isinstance(val, (float, np.floating)):
            return f"{val:.3f}"
        return escape(str(val))

    def grid(title, csv, headings, rows):
        html.append(f'<h2>{title} <a href="{csv}.csv">明细 ↗</a></h2>')
        html.append(
            '<div class="scroll"><table><thead><tr>'
            + "".join(f"<th>{c}</th>" for c in headings)
            + "</tr></thead><tbody>"
        )
        for row in rows:
            html.append("<tr>" + "".join("<td>" + fmt(v) + "</td>" for v in row) + "</tr>")
        html.append("</tbody></table></div>")

    b = result["benchmark"]
    runs = result["programmes"]
    c = result["totals"]
    r = result["repairs"]
    old, new = result["before"], result["after"]
    state = "已跑完" if result["complete"] else "尚未跑完"
    html = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PTZ 批量重建与原画复验</title>
<style>
body{margin:0;background:#f1f5f6;color:#122b3c;font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif}
main{max-width:1250px;margin:auto;padding:24px}header{background:#123344;color:#fff;padding:24px;border-radius:12px}
h1,h2,p{margin:6px 0 12px}h2{margin-top:28px;font-size:20px}a{color:#00695d;text-decoration:underline}
h2 a{font-size:14px;font-weight:400;margin-left:12px}.scroll{overflow:auto}table{background:white;width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:7px 11px;border-bottom:1px solid #dfe7ea}th{background:#d9e7ea}td:first-child,th:first-child{text-align:left}
.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:18px}
figure{margin:0;background:white;border:1px solid #dfe7ea}figcaption{padding:10px}label{cursor:pointer;display:block}
img{width:100%;display:block}.source,input:checked~.proj{display:none}input:checked~.source{display:block}
small{color:#476172}nav a{display:inline-block;margin:12px 15px 0 0}.alert{color:#942e06;font-weight:600}
</style><main>""",
        f'<header>{fmt(result["event"])}　/　{fmt(result["version"])}　冻结　·　未登记新参数'
        f'<h1>自动重建{state}　{len(runs)} 套节目 · {result["shots"]} 个镜头</h1>'
        f'{c["final_exposures"]:,} 次曝光　{c["final_intervals"]:,} 个同镜帧间区间　'
        f'{sum(x["observations"] for x in runs):,} 条拟合记录，含 {sum(x["inferred_crossings"] for x in runs):,} 条派生交点　留出 {sum(x["held_out"] for x in runs)}'
        f'　原片时基 {result["time_base"][0]}/{result["time_base"][1]}　步长 {result["step"]} PTS</header>',
        "<nav>"
        + "".join(
            f'<a href="{p}">{t}</a>'
            for p, t in (
                ("summary.json", "汇总"),
                ("shots.csv", "逐镜残差"),
                ("issues.csv", "所有报警和缺测"),
                ("manual.csv", "方向冲突"),
                ("paired_centres.csv", "靶圈测量"),
                ("failures.json", "未完成项"),
                ("runs.json", "运行清单"),
            )
        )
        + "</nav>",
    ]
    if result["failures"]:
        html.append('<p class="alert">未计入本次统计　' + fmt("、".join(result["failures"])) + "</p>")
    html.append(
        f'<h2>原画验收与剩余工作</h2><p>报警曝光 {c["initial_check"]:,} → {c["final_check"]:,}，'
        f'合并后 {old["review_intervals"]:,} → {new["review_intervals"]:,} 段。'
        f'选版后有 {new["direct_visits"]:,} 段涉及独立证据。相同曝光内整圈和双端测量方向相反，'
        f'且都超过阈值的有 {result["evidence_conflict_visits"]} 段。</p>'
        f'<p>未报警但证据薄弱 {c["final_weak"]:,} 次，当前检查均通过 {c["final_clear"]:,} 次。'
        f'含有读数缺口的共 {c["final_any_gap"]:,} 次，可与报警重叠。缺测留在自动补测队列。</p>'
    )
    if b:
        m = b["totals"]
        html.append(
            f'<h2>历史固定相机回归 <a href="{Path(b["summary"]).as_uri()}">原始基准 ↗</a></h2>'
            f'<p>阳性 {m["hits"]}/{m["positives"]}，漏检 {m["misses"]}。'
            f'整圈独立命中 {m["contour_hits"]}，仅双端命中 {m["tips_only"]}。双端与标注共享证据。'
            f'正常对照读到 {m["controls_read"]}/{m["controls"]}，误报 {m["false_positives"]}。'
            "这些比例只适用于已标注样本。</p>"
        )
        if b.get("history"):
            html.append(
                f'<p>历史规则复演 {b["history"]["addresses"]} 个位置，改变 {len(b["history"]["changed"])} 个。</p>'
            )
        for n in ([b["navigation"]] if b.get("navigation") else []) + b.get("unsupported_terminals", []):
            html.append(
                f'<p>{fmt(n["programme"])} {fmt(n["shot"])} 首尾导航回归，帧间背景误差峰值 {n["initial_peak"]:.2f} → {n["candidate_peak"]:.2f} px，'
                f'失效对应点 {n["original_invalid"]} → {n["invalid"]}。</p>'
            )
        comparison = []
        for key, values in b["required"].items():
            reads = [v for v in revisits if v["shot"] + "/" + v["material"] == key]
            dx = [abs(v["band"]) for v in reads if v["band"] is not None]
            comparison.append(
                [
                    key,
                    values["reference_median_px"],
                    values["old_clear"],
                    values["contour_hits"],
                    len(reads),
                    len(dx),
                    sum(x["contour_alarm"] for x in reads),
                    np.median(dx) if dx else None,
                ]
            )
        grid(
            "相同原片位置重新测量",
            "revisit",
            [
                "镜头 / 材料",
                "旧双端中位 |px|",
                "旧 clear",
                "旧版复测命中",
                "重建位置",
                "读到整圈",
                "整圈报警",
                "新整圈中位 |px|",
            ],
            comparison,
        )
    scan = result["reach"]
    html.append('<p><a href="address_changes.csv">逐项查看所选版新增超限和恢复的原片位置 ↗</a></p>')
    ab = Counter(result["cross_readings"])
    html.append(
        '<h2>批次内两路原画读数的一致性 <a href="paired_centres.csv">按位置核查 ↗</a></h2>'
        f'<p>双端和弦线报警 {ab["strong_pairs"]:,} 个位置，整圈读到 {ab["strong_pairs_read"]:,} 个，'
        f'其中触发整圈持续报警 {ab["strong_pairs_alarmed"]:,} 个。'
        f'双端和弦线均小于 4 px 的 {ab["quiet_pairs"]:,} 个位置中，整圈读到 {ab["quiet_pairs_read"]:,} 个，'
        f'其中整圈报警 {ab["quiet_pairs_alarmed"]:,} 个。'
        f'一路达到 8 px 而另一路低于 4 px 的有 {ab["scale_disagreements"]:,} 个，'
        '<a href="disagreements.csv">留作复测</a>。两路算法均可能失准，准确率只在固定标注集上统计。</p>'
    )
    html.append(
        f'<h2>原来没有取点的位置 <a href="shots.csv">逐镜覆盖 ↗</a></h2>'
        f'<p>整圈复测 {c["final_contour_reads"]:,} / {c["final_contour_trials"]:,} 个材料与曝光组合读数成功。'
        f'其中 {scan["contour_without_row"]:,} 个在同曝光同材料上没有入拟合读点，'
        f'{scan["contour_alarm_without_row"]:,} 个落在持续报警内。另按旧入口的双端数据包条件统计，'
        f'{scan["no_flank_packet"]} 个镜头原本不会扫描整圈，现读到 {scan["alarm_without_flank_packet"]:,} 个报警位置。'
        "两种统计可重叠。</p>"
    )
    html.append(
        '<p><a href="trials.csv">候选和回退依据 ↗</a>　'
        + "　".join(f"{fmt(k)} × {v}" for k, v in result["trials"].items())
        + "</p>"
    )
    route = Counter(result["routing"])
    html.append(
        f'<p>当前有 {route["repair"]:,} 个窗口进入修复清单，{route["remeasure"]:,} 个需要重新测量，'
        f'{route["coverage"]:,} 个为覆盖缺口，{route["conflict"]:,} 个涉及方向冲突。'
        '这些窗口可以重叠。<a href="progress.csv">按批次追踪验收结果 ↗</a></p>'
    )
    grid(
        "节目选版与全量残差",
        "programmes",
        [
            "节目",
            "镜头",
            "改选",
            "曝光",
            "拟合 P95 前",
            "后",
            "背景 P95 前",
            "后",
            "报警",
            "弱支持",
            "待查段数",
            "已修窗口 / 可比",
        ],
        [
            [
                x["programme"],
                x["shots"],
                x["accepted"],
                x["exposures"],
                x["before_p95"],
                x["after_p95"],
                x["before_flow_p95"],
                x["after_flow_p95"],
                x["exposure_checks"],
                x["weak"],
                x["review_after"],
                str(x["resolved"]) + "/" + str(x["scored"]),
            ]
            for x in runs
        ],
    )
    html.append(
        "<p>残差单位为原片像素。拟合按所有原始读点合并，背景按相邻曝光的对应点中位误差统计。"
        "机位来源、所选相机路径及校验值见节目明细。</p>"
    )
    rate = "—" if r["resolved_rate"] is None else f'{100*r["resolved_rate"]:.2f}%'
    html.append(
        f'<h2>自动修复率 {rate} <a href="repairs.csv">按原报警逐项对照 ↗</a></h2>'
        f'<p>共 {r["scored"]} 个可比窗口。全部回到阈值内 {r["resolved"]} 个，部分改善 {r["partial"]} 个，'
        f'仍超限 {r["unresolved"]} 个，丢失复测 {r["lost"]} 个。另有 {r["unscored"]} 个缺少同口径独立读数，单列保留。'
        "同一材料、分支和原片时刻的每个超限读数都需恢复，运动按区间起点核对。多种读法可能指向同一处偏差。</p>"
        f'<p>选中变化的镜头 {c["selected_changes"]}/{c["shots_with_trials"]}。被拒候选触发局部退化记录 '
        f'{c.get("regression_events_rejected",0)} 条。所选版同地址降至阈值以下 {c.get("matched_below_threshold",0)} 条，'
        f'新增超限 {c.get("new_above_threshold",0)} 条，超过退化容差 {c.get("selected_regressions",0)} 条。</p>'
    )
    grid(
        "优先排查的问题",
        "priorities",
        ["机位", "检查", "材料", "节目", "镜头", "段数", "曝光", "示例", "PTS", "示例 px"],
        [
            [
                x["mount"],
                x["reason"],
                x["material"],
                x["programmes"],
                x["shots"],
                x["visits"],
                x["exposures"],
                x["example_programme"] + " " + x["shot"],
                x["pts"],
                float(x["peak_px"]) if x["peak_px"] else None,
            ]
            for x in priorities[:15]
        ],
    )
    html.append(
        "<p>按超限程度、跨节目和跨镜头覆盖、影响长度及可减少的重复复核段数排序。缺测与拟合内残差保留各自类别。"
        "未解决项进入自动化问题清单，方向冲突另列。全部报警和对应原片时刻均可下载。</p>"
    )
    grid(
        "冻结相机下的共同场地筛查",
        "geometry",
        ["材料", "双端", "共同支持", "节目", "机位", "中位 |px| 前", "试算后", "判断"],
        [
            [
                x["material"],
                x["pairs"],
                x["supported"],
                x["programmes"],
                x["mounts"],
                x.get("before_px"),
                x.get("after_px"),
                {
                    "insufficient": "证据不足",
                    "partial_coverage": "覆盖不全",
                    "conflict": "机位冲突",
                    "joint_test_needed": "可做联合试验",
                }[x["verdict"]],
            ]
            for x in result["geometry"]
        ],
    )
    grid(
        "同一靶圈的内外带一起平移",
        "shared_centres",
        ["材料", "机位", "节目", "中位 |px| 前", "试算后", "中位收益", "P95 收益", "该机位与带"],
        [
            [
                r["material"],
                r["mount"],
                r["programmes"],
                r["before_px"],
                r["after_px"],
                r["gain_px"],
                r["p95_gain_px"],
                "改善" if r["passed"] else "退化或无收益",
            ]
            for r in result["shared_centres"]
        ],
    )
    html.append(
        "<p>用同曝光双端、弦线与整圈相符的读数试算靶圈平移。先按镜头取中位，再按节目和机位等权。"
        "单带值得试验时，还要检查同一靶圈的内外带能否共用一个位移。负收益表示退化。"
        "只作一阶筛查，未改场地。详表含各机位带符号中位差和收益。</p>"
        '<h2>原片对照</h2><p>每套节目只保留一个原片位置。点击切换投影与原画，可单独打开全分辨率图片。</p><div class="shots">'
    )
    for x in result["examples"]:
        html.append(
            f'<figure><label><input type="checkbox"> 显示原画'
            f'<img class="proj" loading="lazy" src="{fmt(x["overlay"])}" alt="所选投影">'
            f'<img class="source" loading="lazy" src="{fmt(x["raw"])}" alt="原画"></label>'
            f'<figcaption>{fmt(x["programme"])}　{fmt(x["shot"])}　{fmt(x["time"])}　PTS {x["pts"]}<br>'
            f'{fmt(x["reason"])}　<a href="{fmt(x["raw"])}">原画</a>　<a href="{fmt(x["overlay"])}">投影</a></figcaption></figure>'
        )
    html.append("</div></main></html>")
    path = dest / "index.html"
    with ptz_storage.staging(path) as tmp:
        tmp.write_text("\n".join(html), encoding="utf-8")
        ptz_storage.publish(tmp, path)


def progress(dest):
    """One row per completed output tag. Reopening a report cannot inflate the history."""
    rows = []
    for path in sorted(dest.parent.glob("*/summary.json")):
        if not (path.parent / "runs.json").is_file():
            continue
        obj = read(path)
        if obj.get("schema") != "rinkspace.ptz-batch-result/1" or not obj.get("complete"):
            continue
        labels = obj["benchmark"].get("totals", {})
        z = obj["totals"]
        rows.append(
            dict(
                output=path.parent.name,
                version=obj["version"],
                field=obj["field"],
                programmes=len(obj["programmes"]),
                shots=obj["shots"],
                exposures=z["final_exposures"],
                benchmark_sha256=obj["benchmark"].get("manifest"),
                positives=labels.get("positives"),
                misses=labels.get("misses"),
                controls=labels.get("controls_read"),
                false_positives=labels.get("false_positives"),
                selected=z["selected_changes"],
                guarded_rejections=z.get("regression_events_rejected", 0),
                new=z["new_above_threshold"],
                recovered=z["matched_below_threshold"],
                before=obj["before"]["review_intervals"],
                after=obj["after"]["review_intervals"],
                review_exposures=obj["after"]["review_exposures"],
                conflicts=obj["evidence_conflict_visits"],
                **obj["repairs"],
            )
        )
    csv_file(dest / "progress.csv", rows, fields=None if rows else ["output"])


def report(dest, spec, completed, failures, benchmark_report):
    all_issues, shots, pairs, conflicts, runs = [], [], [], [], []
    repairs, revisits, changes = [], [], []
    counter, initial, final = Counter(), Counter(), Counter()
    clocks = {(tuple(w["tb"]), w["step"], w["field"]) for w, info, changed in completed}
    require(len(clocks) == 1, "mixed clock or geometry")
    ((tb, step, geometry),) = clocks
    for w, info, changed in completed:
        samples, conflict, items = inventory(w, info, changed)
        revisits.extend(revisit(w, info, samples, benchmark_report))
        records, statistics, locations = quality(w, info)
        changes.extend(locations)
        repairs.extend(records)
        pairs.extend(samples)
        conflicts.extend(conflict)
        shots.extend(items)
        defects = auto.issues(w, info["shots"])
        classify(w, info, defects, samples, conflict)
        all_issues.extend(defects)
        before, _ = problem_workload(auto.issues(w, info["shots"], initial=True), step)
        after, _ = problem_workload(defects, step)
        initial.update(before)
        final.update(after)
        m = info["totals"]
        counter.update({k: v for k, v in m.items() if k != "selection_rate"})
        runs.append(
            dict(
                programme=info["programme"],
                output=w["out"].name,
                assignment=info["assignment"],
                shots=len(items),
                exposures=info["live"],
                intervals=m["final_intervals"],
                held_out=info["held_out"],
                observations=sum(x["observations"] for x in items),
                inferred_crossings=sum(x["inferred_crossings"] for x in items),
                reselected=sum(x["reselected"] for x in items),
                propagated=sum(x["propagated"] for x in items),
                accepted=m["selected_changes"],
                exposure_checks=m["final_check"],
                weak=m["final_weak"],
                gaps=m["final_any_gap"],
                review_before=before["review_intervals"],
                review_after=after["review_intervals"],
                direct_visits=after["direct_visits"],
                p95_median=float(np.median([x["p95"] for x in items])),
                worst_p95=max(x["p95"] for x in items),
                camera=info["camera"]["path"],
                camera_sha256=info["camera"]["sha256"],
                **statistics,
            )
        )
    require(len({r["programme"] for r in runs}) == len(runs), "duplicate programme")
    groups = group_issues(all_issues, step)
    human = conflicts_for_review(conflicts, step)
    screening = geometry_screen(pairs, len(spec["programmes"]))
    complete = len(completed) == len(spec["programmes"]) and not failures
    trials = [r for w, info, _ in completed for r in trial_rows(info)]
    joint = shared_centres(pairs, len(spec["programmes"]))
    for name, data in (
        ("programmes", runs),
        ("shots", shots),
        ("trials", trials),
        ("repairs", repairs),
        ("address_changes", sorted(changes, key=lambda r: (r["status"], r["programme"], r["pts"]))),
        ("issues", sorted(all_issues, key=lambda r: -r["priority"])),
        ("priorities", groups),
        ("paired_centres", pairs),
        ("disagreements", [r for r in pairs if r["scale_disagreement"]]),
        ("revisit", revisits),
        ("centre_conflicts", conflicts),
        ("manual", human),
        ("geometry", screening),
        ("shared_centres", joint),
    ):
        empty_fields = (
            ["programme", "shot", "first_pts", "last_pts", "peak_pts", "severity", "windows", "material", "reason"]
            if name == "manual"
            else ["material"]
        )
        csv_file(dest / (name + ".csv"), data, fields=None if data else empty_fields)
    result = dict(
        schema="rinkspace.ptz-batch-result/1",
        event=spec["event_id"],
        time_base=tb,
        step=step,
        field=geometry,
        version=spec["version"],
        complete=complete,
        failures=failures,
        benchmark=benchmark_report,
        programmes=runs,
        shots=len(shots),
        before=dict(initial),
        after=dict(final),
        totals=dict(counter),
        repairs=repair_counts(repairs),
        trials=dict(Counter(r["decision"] for r in trials)),
        reach={
            key: sum(x.get(key, 0) for x in shots)
            for key in (
                "contour_without_row",
                "contour_alarm_reads",
                "contour_alarm_without_row",
                "no_flank_packet",
                "alarm_without_flank_packet",
            )
        },
        evidence_conflict_visits=len(human),
        cross_readings=cross_readings(pairs),
        examples=examples(dest, completed, all_issues, revisits, human),
        evidence=dict(Counter(r["basis"] for r in all_issues)),
        routing=dict(Counter(r["route"] for r in all_issues)),
        decisions=dict(Counter(r["action"] for r in groups)),
        geometry=screening,
        shared_centres=joint,
        selected_shot_rate=(
            counter["selected_changes"] / counter["shots_with_trials"] if counter["shots_with_trials"] else None
        ),
        registered=False,
        geometry_decision="retain_frozen" if complete else "pending",
    )
    save_json(dest / "summary.json", result)
    progress(dest)
    dashboard(dest, result, groups, revisits)
    print("batch", len(runs), len(shots), counter["final_exposures"], "failed", list(failures), dest, flush=True)
    return result


def batch(args):
    """A failed camera does not cancel unrelated reconstructions. Publish a partial report, return nonzero."""
    from ..session.ptz_reconstruct import run, prepare, final_review
    from ..storage import AssetStore
    import os

    path = Path(args.job).resolve()
    spec = read(path)
    require(
        spec["schema"] == "rinkspace.ptz-batch/1"
        and spec["event_id"] == path.parent.name
        and not any(
            (
                args.shot,
                args.mount,
                args.programme,
                args.use_registered,
                args.from_navigation,
                args.marking_depth_mm,
            )
        )
        and args.workers > 0,
        "batch arguments",
    )
    tag = args.output or spec["output"]
    require(
        isinstance(tag, str)
        and Path(tag).name == tag
        and tag.rstrip(". ").casefold() not in ("", "ptz_acceptance"),
        "batch output",
    )
    data = AssetStore(Path.cwd()).data / "events" / path.parent.name
    dest = data / "qa" / "ptz_acceptance" / tag
    dest.mkdir(parents=True, exist_ok=True)
    index = dest / "runs.json"
    if not index.is_file():
        save_json(index, dict(manifest=digest(path), runs=dict.fromkeys(spec["programmes"], tag)))
    journal = read(index)
    require(
        journal["manifest"] == digest(path) and list(journal["runs"]) == list(spec["programmes"]), "batch run index"
    )
    control = path.parent / "ptz_acceptance.json"
    bench = {}
    if control.is_file():
        if args.stage == "batch" and benchmark(control, args.workers):
            raise ValueError("regression failed")
        reference = dest.parent / control.stem / "summary.json"
        obj = read(reference)
        require(obj["manifest"] == digest(control) and not obj["failed"], "missing passing regression")
        original = read(control)
        required = {}
        for gate in original["required"]:
            k, label = gate["shot"], gate["material"]
            key = k + "/" + label
            targets = original["shots"][k]["targets"][label]
            required[key] = dict(obj["groups"][key], pts=[t for t, dx, chord, positive in targets if positive])
        bench = dict(
            summary=str(reference),
            manifest=obj["manifest"],
            sha256=digest(reference),
            totals=obj["totals"],
            source=original["source"],
            required=required,
            navigation=obj.get("navigation"),
            unsupported_terminals=obj.get("unsupported_terminals", []),
            history=obj.get("history"),
        )
    completed, failures = [], {}
    for name, output in journal["runs"].items():
        try:
            w = prepare(path, output, programme=name)
            w.update(
                closed=True,
                verified=True,
                solution="solution",
                source_ice=True,
                calibrate_head=True,
                marking_depth_mm=0.0,
            )
            if args.stage == "batch" and not (w["out"] / "automatic" / "summary.json").is_file():
                if os.name == "nt":
                    ptz_storage.inherit(w["out"])
                solved = all((w["out"] / "solution" / (k + ".npz")).is_file() for k in w["shots"])
                options = Namespace(
                    **dict(vars(args), programme=name, output=output, stage="loop" if solved else "auto")
                )
                require(run(options) == 0, "automatic solve failed")
            info, changes = read_programme(w)
            if args.stage == "batch":
                info = final_review(w, info, args.workers)
            completed.append((w, info, changes))
        except Exception as exc:
            failures[name] = dict(error=str(exc), trace=traceback.format_exc())
            save_json(dest / "failures.json", failures)
            print(name, "blocked", exc, flush=True)
    require(completed, "no completed programmes, see " + str(dest / "failures.json"))
    results = report(dest, spec, completed, failures, bench)
    save_json(dest / "failures.json", failures)
    return int(not results["complete"])
