"""Replay immutable historical failures through production pixel checks."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from . import ptz_visual_check as visual
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def coverage(windows, step, reasons=("ring_contour", "ring_shift", "ring_tips")):
    keys = set()
    for r in windows:
        if r["level"] == "check" and r["reason"] in reasons:
            keys.update(
                (r["shot"], r["material"], t) for t in range(int(r["first_pts"]), int(r["last_pts"]) + 1, step)
            )
    return keys


def metrics(rows):
    positive = [r for r in rows if r["positive"]]
    negative = [r for r in rows if not r["positive"]]
    read = sum(r["read"] or r["hit"] for r in negative)
    fp = sum(r["hit"] for r in negative)
    fn = sum(not r["hit"] for r in positive)
    return dict(
        positives=len(positive),
        old_hits=sum(r["old_hit"] for r in positive),
        old_clear=sum(r["old_status"] == "clear" for r in positive),
        hits=len(positive) - fn,
        misses=fn,
        miss_rate=fn / len(positive) if positive else None,
        contour_hits=sum(r["contour_hit"] for r in positive),
        tips_only=sum(r["tips_hit"] and not r["contour_hit"] for r in positive),
        controls=len(negative),
        controls_read=read,
        false_positives=fp,
        false_positive_rate=fp / read if read else None,
        contour_unread=sum(not r["read"] for r in rows),
        silent_misses=sum(not r["hit"] and r["status"] == "clear" for r in positive),
    )


def score(spec, old, windows, frames, contours):
    before = coverage(old, spec["step"])
    after = coverage(windows, spec["step"])
    band = coverage(windows, spec["step"], ("ring_contour",))
    tips = coverage(windows, spec["step"], ("ring_tips",))
    measured = {(r["shot"], r["material"], r["pts"]): r for r in contours if r["decision"] == "measured"}
    result = []
    groups = {}
    for k, shot in spec["shots"].items():
        for label, targets in shot["targets"].items():
            group = []
            require(len({r[0] for r in targets}) == len(targets), "duplicate target")
            for t, dx, chord, positive in targets:
                require(type(t) is int and (k, t) in frames, "missing exact native PTS")
                key = k, label, t
                prev, now = frames[k, t]
                group.append(
                    dict(
                        shot=k,
                        material=label,
                        pts=t,
                        positive=bool(positive),
                        tips_px=dx,
                        chord_px=chord,
                        old_status=prev,
                        status=now,
                        read=key in measured,
                        measured_px=measured.get(key, {}).get("dx_px"),
                        old_hit=key in before,
                        hit=key in after,
                        contour_hit=key in band and key in measured,
                        tips_hit=key in tips,
                    )
                )
            result.extend(group)
            groups[k + "/" + label] = dict(
                metrics(group), reference_median_px=float(np.median([abs(r[1]) for r in targets]))
            )
    failures = []
    for gate in spec["required"]:
        key = gate["shot"] + "/" + gate["material"]
        stats = groups[key]
        if (
            any(stats[f] != gate[f] for f in ("positives", "old_clear", "old_hits"))
            or stats["contour_hits"] < gate["minimum_hits"]
            or stats["contour_unread"]
        ):
            failures.append(key)
    totals = metrics(result)
    for key, limit in (
        ("hits", "minimum_combined_hits"),
        ("contour_hits", "minimum_contour_hits"),
        ("controls_read", "minimum_controls_read"),
    ):
        if limit in spec and totals[key] < spec[limit]:
            failures.append(key)
    if "maximum_false_positives" in spec and totals["false_positives"] > spec["maximum_false_positives"]:
        failures.append("false_positives")
    return dict(totals=totals, groups=groups, failed=failures), result


def replay_history(event, qa, spec):
    """Re-run the original rules on their exact old cameras. Never transfer labels to a new trajectory."""
    from .ptz_signals import Series, flow_signals
    from .ptz_report import check_cases

    archive = qa / spec["archive"]
    cases = event / spec["cases"]
    history = archive / "history.csv"
    require(
        digest(cases) == spec["cases_sha256"] and digest(history) == spec["history_sha256"],
        "changed historical controls",
    )
    expected = table(history)
    source = read(cases)
    items, incidents = [], []
    for info in spec["inputs"]:
        name, k = info["programme"], info["shot"]
        dest = archive / name / k
        for key in ("signals", "pixels"):
            require(digest(dest / (key + ".npz")) == info[key], "changed historical " + key)
        work = dict(programme=name, shot=k, tb=source["time_base"], mount="", epoch="")
        items.append((work, dest))
        with np.load(dest / "pixels.npz") as pix, np.load(dest / "signals.npz") as z:
            model = dict(pts=pix["pts"], fx=pix["fx"])
            series = Series(work, model)
            kinds = {r["kind"] for r in source["cases"] if (r["programme"], r["shot"]) == (name, k)}
            if "reversal" in kinds:
                # The paired, alternating trigger depends on measured support and scatter.
                flow_signals(series, pix, {})
            keys, offset, data = z["keys"], z["offsets"], z["data"]
            for i, (kind, label) in enumerate(keys):
                if kind not in kinds or kind == "reversal":
                    continue
                trace = data[offset[i] : offset[i + 1]]
                values = np.full((len(model["pts"]), 2), np.nan)
                values[trace[:, 0].astype(int)] = trace[:, 1:3]
                series.add(kind, label, *values.T)
            incidents.extend(series.events)
    records = check_cases(cases, items, incidents)
    require(len(records) == len(expected) == sum(len(c["pts"]) for c in source["cases"]), "incomplete history")
    mismatch = []
    for before, now in zip(expected, records):
        require(all(str(now[key]) == before[key] for key in ("programme", "shot", "pts", "kind")), "history key")
        if any(now[h] != before[h] for h in ("current", "previous", "current_hits", "previous_hits")):
            mismatch.append(now)
    return records, mismatch


def navigation_case(event, case):
    """Start upstream of the failed pose, using only its immutable matches and tracks."""
    from ..session import ptz_resection as nav
    from ..session.ptz_reconstruct import navigation_consensus, prepare
    from .ptz_replay import medians

    w = prepare(event / case["batch"], case["output"], case["programme"])
    k = case["shot"]
    paths = {key: w["out"] / (k + "_" + key + ".npz") for key in ("seed", "matches", "track")}
    require(all(digest(p) == case[key] for key, p in paths.items()), "changed navigation benchmark")
    with np.load(paths["seed"]) as z, np.load(paths["matches"]) as m, np.load(paths["track"]) as tr:
        pts, rig = z["pts"], z["rig"]
        require(np.array_equal(pts, tr["pts"]) and np.array_equal(pts, w["shots"][k]["pts"]), "navigation PTS")
        initial, ids, y, selected, propagated = navigation_consensus(
            m["rows"][:, 0].astype(int),
            z["votes"],
            z["weight"],
            nav.background_travel(tr),
        )
        f = visual.field(w)
        state = nav.stabilize(f, rig, pts, w["tb"], initial, ids, y, tr, nav.intake(w, k))
        cam = nav.spline(pts, w["tb"], rig, state)
        idx, pairs = nav.flow_sample(tr, 42)
        require(np.array_equal(idx, z["flow_idx"]), "navigation feature clock")
        err, _, valid = nav.flow_error(f, cam, idx, pairs)

        def peak(e):
            use = np.isfinite(e).all(axis=1)
            values, counts = medians(idx[use], np.linalg.norm(e[use], axis=1), len(pts) - 1)
            require((counts > 0).all(), "unsupported navigation interval")
            return float(np.max(values))

        report = dict(
            programme=case["programme"],
            shot=k,
            propagated_pts=pts[propagated].tolist(),
            reselected_pts=pts[selected].tolist(),
            initial_peak=peak(z["flow_uv"]),
            candidate_peak=peak(err),
            intervals=len(pts) - 1,
            invalid=int((~valid).sum()),
            original_invalid=int((~z["flow_valid"]).sum()),
        )
    passed = (
        report["reselected_pts"] == case["reselected_pts"]
        and report["propagated_pts"] == case.get("propagated_pts", [])
        and not report["invalid"]
        and report["candidate_peak"] <= case["max_interval_median"]
    )
    return report, passed


def benchmark(path, workers, *, destination=None):
    from ..session.ptz_reconstruct import prepare

    path = Path(path).resolve()
    spec = read(path)
    require(spec["schema"] == "rinkspace.ptz-acceptance/1" and workers > 0, "benchmark")
    w = prepare(path.parent / spec["job"], spec["output"])
    review = w["out"] / "review"
    info = read(review / "summary.json")
    w.update(closed=True, verified=True, solution="solution", marking_depth_mm=info.get("marking_depth_mm", 0.0))
    require(
        spec["mask"] == digest(w["mask"])
        and spec["source"] == w["source_sha256"]
        and all(spec[h] == w[h] for h in ("field", "tb", "step"))
        and info["held_out"] == 0,
        "foreign historical run",
    )
    for name in ("exposures", "windows"):
        require(digest(review / "visual" / (name + ".csv")) == spec["old_" + name], "changed old " + name)
    old = table(review / "visual/windows.csv")
    status = {(r["shot"], int(r["pts"])): r["status"] for r in table(review / "visual/exposures.csv")}
    history = visual.prior_alerts(review, info)
    dest = destination or w["out"].parents[2] / "qa" / "ptz_acceptance" / path.stem
    dest.mkdir(parents=True, exist_ok=True)
    cfg = visual.policy(w)
    with ProcessPoolExecutor(min(workers, len(spec["shots"]))) as pool:
        tasks = {
            k: pool.submit(visual.check, w, k, shot, cfg, history.get(k, ()), dest)
            for k, shot in spec["shots"].items()
        }
        results = {k: v.result() for k, v in tasks.items()}
    frames = {
        (r["shot"], r["pts"]): (status[r["shot"], r["pts"]], r["status"])
        for _, data in results.values()
        for r in data[0]
    }
    windows = [r for _, data in results.values() for r in data[2]]
    contours = [r for _, data in results.values() for r in data[4]]
    report, rows = score(spec, old, windows, frames, contours)
    if "navigation" in spec:
        report["navigation"], passed = navigation_case(path.parent, spec["navigation"])
        if not passed:
            report["failed"].append("navigation")
    report["unsupported_terminals"] = []
    for case in spec.get("unsupported_terminals", ()):
        result, passed = navigation_case(path.parent, case)
        report["unsupported_terminals"].append(result)
        if not passed:
            report["failed"].append(case["programme"] + "/" + case["shot"])
    if "history" in spec:
        records, mismatch = replay_history(path.parent, w["out"].parents[2] / "qa", spec["history"])
        csv_file(dest / "history.csv", records)
        report["history"] = dict(
            addresses=len(records), changed=mismatch, kinds=dict(Counter(r["kind"] for r in records))
        )
        if mismatch:
            report["failed"].append("historical_rule_change")
    cases, _ = visual.triage(windows, w["step"], visual.print_support(review, info, w["step"]))
    report.update(
        schema="rinkspace.ptz-regression/1",
        manifest=digest(path),
        tb=w["tb"],
        shots={k: v[0] for k, v in results.items()},
        review_cases=len(cases),
        cases_by_family=dict(Counter(r["reason"] for r in cases)),
    )
    csv_file(dest / "labels.csv", rows)
    csv_file(dest / "windows.csv", windows)
    save_json(dest / "summary.json", report)
    print("regression", report["totals"], "failed", report["failed"], dest, flush=True)
    return int(bool(report["failed"]))
