"""Frozen pre-run controls, historical cameras and same-address batch comparisons."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import traceback

import cv2
import numpy as np
from .ptz_inputs import require, digest, read, checked, camera
from .ptz_audit import save_json
from .ptz_acceptance import coverage, table
from .ptz_report import csv_file
from . import ptz_visual_check as visual, ptz_replay as replay
from ..session import ptz_autofit as auto, ptz_recovery as recovery
from ..storage import AssetStore


def baseline(path):
    from ..session.ptz_reconstruct import prepare

    path = Path(path).resolve()
    controls = path.with_name("ptz_regressions.json")
    spec = read(controls)
    require(
        spec["schema"] == "rinkspace.ptz-regressions/1" and digest(path) == spec["batch_sha256"],
        "different benchmark",
    )
    parent = AssetStore(Path.cwd()).data / "events" / path.parent.name / "qa" / "ptz_acceptance"
    base = parent / spec["source_batch"]
    for name, sha in spec["report"].items():
        require(digest(base / (name + ".csv")) == sha, "changed baseline " + name)
    jobs = {}
    for name, entry in spec["programmes"].items():
        w = prepare(path, entry["tag"], programme=name)
        w.update(
            closed=True,
            verified=True,
            solution="solution",
            source_ice=True,
            calibrate_head=True,
            marking_depth_mm=0.0,
        )
        root = w["out"] / "automatic"
        info = read(checked(dict(path=str(root / "summary.json"), sha256=entry["summary"])))
        reg = read(checked(entry["registration"], path.parent))
        require(
            digest(w["mask"]) == entry["mask"]
            and reg["source"]["sha256"] == w["source_sha256"]
            and (reg.get("geometry_binding") or reg["scene"])["value_sha256"] == w["field"]
            and list(info["shots"]) == list(w["shots"]) == list(entry["tracks"])
            and info["held_out"] == 0,
            "foreign historical batch",
        )
        archive = checked(reg["camera"])
        jobs[name] = (w, info, archive, entry)
    return spec, jobs, base, parent / ("reference_" + digest(controls)[:12])


def historical_camera(w, k, archive):
    shot = next(x for x in w["scope"]["shots"] if x["id"] == k)
    with np.load(archive) as z:
        c = camera(
            z,
            dict(
                w,
                shot=k,
                scope=shot["processing"],
                mount=shot["rig_id"],
                legacy=read(w["job"]).get("legacy_spline", {}),
            ),
        )
    require(np.array_equal(c.pts, w["shots"][k]["pts"][w["shots"][k]["live"]]), "archive scope")
    return c


def fixed_labels(k, q, targets):
    from .ptz_ring_check import contour_signals

    pts = q["pts"]
    band = contour_signals(q["bands"], q["band_labels"], len(pts))
    triggered = {
        (name, int(pts[i])) for name, dx in band.items() for ids in visual.runs(dx, 8.0, 3) for i in ids
    }
    tips = {(name, int(pts[i])) for i, name, off in visual.confirmed_tips(q)}
    pairs = {
        (str(q["band_labels"][int(p)]), int(pts[int(i)])): (0.5 * (l + r), 0.5 * (a + b))
        for i, p, l, r, a, b in q["tip_pairs"]
    }
    result = []
    for row in targets:
        name, t = row["material"], int(row["pts"])
        key = name, t
        positive = row["tip_alarm"] == "True"
        match = key in pairs and np.allclose(
            pairs[key], [float(row["dx"]), float(row["chord"])], rtol=0.0, atol=1.0e-5
        )
        independent = key in triggered
        hit = independent or key in tips
        expected = row["contour_alarm"] == "True"
        j = np.searchsorted(pts, t)
        read_band = name in band and j < len(pts) and pts[j] == t and np.isfinite(band[name][j])
        result.append(
            dict(
                programme=row["programme"],
                shot=k,
                material=name,
                pts=t,
                positive=positive,
                match=match,
                independent=independent,
                expected_contour=expected,
                hit=hit,
                band_read=bool(read_band),
                passed=bool(
                    match
                    and hit == positive
                    and (not expected or independent)
                    and (not row["band"] or read_band)
                ),
            )
        )
    return result


def reference_shot(w, k, archive, entry, item, targets, upstream, dest):
    """Neither historical trajectory nor target labels are passed to any fitting step."""
    cv2.setNumThreads(1)
    require(digest(w["out"] / (k + "_track.npz")) == entry["tracks"][k], "reference motion")
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    a, seed, old = replay.packet(w, k)
    require(
        digest(auto.camera_path(w, k)) == item["final"]["camera"]
        and digest(w["out"] / (k + "_final_data.npz")) == item["data"],
        "reference camera",
    )
    history = historical_camera(w, k, archive)
    cfg = visual.policy(w)
    # Project the same reference packet for context, not a substitute for fresh image readings.
    cur = auto.residuals(f, a, history, guard_print=True, guard_ring=True)
    err = abs(cur["err"])
    require(np.isfinite(err).all(), "historical projection")
    samples = auto.model_samples(history, f)
    require(not samples["invalid"].any(), "historical intermediate")
    ids = np.argsort(a["frame"], kind="stable")
    groups = np.split(ids, np.cumsum(np.bincount(a["frame"], minlength=len(history.pts)))[:-1])
    r = dict(
        pts=history.pts,
        p95=np.array([np.percentile(err[i], 95) if len(i) else np.nan for i in groups]),
        ratio=replay.information(a, history.pts),
        layers=np.bincount(a["frame"][a["family"] <= 2], minlength=len(groups))[:, None],
        mid=samples["midpoint_px"],
        status=samples["pose_status"],
        **replay.motion(w, k, history, f),
    )
    previous, extra = auto.readings(w, k, f, a, history, r, cur, [])
    q, rail = visual.source_scan(w, k, f, history, cfg)
    counts, tables = visual.assess(w, k, f, a, q, rail, r, previous)
    ledger = dest / (k + ".pixels.npz")
    visual.save_scan(
        ledger,
        q,
        rail,
        camera_sha256=digest(archive),
        source_sha256=w["source_sha256"],
        field_sha256=w["field"],
        mask_sha256=entry["mask"],
        tb_clock=w["tb"],
        reversal_delta=r["reversal_delta"],
        reversal_alarm=r["reversal_alarm"],
        **extra,
    )
    for name, rows in zip(("exposures", "intervals", "windows", "materials", "contours"), tables):
        csv_file(dest / (k + "." + name + ".csv"), rows, fields=None if rows else ["shot", "pts"])
    result = dict(
        ledger=digest(ledger),
        counts=counts,
        rows=len(err),
        p95=float(np.percentile(err, 95)),
        flow=replay.summary(r["flow_median"][np.isfinite(r["flow_median"])]),
        motion=breaks(r),
        labels=[],
        restarts=[],
    )
    if targets:
        q, _ = visual.source_scan(w, k, f, old, cfg)
        result["labels"] = fixed_labels(k, q, targets)
    for case in upstream:
        p = w["out"] / (k + "_seed.npz")
        require(digest(p) == case["seed"], "changed restart regression")
        with np.load(w["out"] / (k + "_track.npz")) as tr:
            diag, new = recovery.retry_seed(w, k, f, replay.arrays(p), tr)
        result["restarts"].append(
            dict(
                diag,
                passed=new is not None
                and diag["after_all"] < case["threshold"]
                and any(
                    s["first_pts"] == case["first_pts"] and s["last_pts"] == case["last_pts"]
                    for s in diag["severe"]
                ),
            )
        )
    save_json(dest / (k + ".json"), result)
    print(w["scope"]["programme_id"], k, "compared", len(history.pts), "labels", len(targets), flush=True)
    return result


def breaks(r):
    return recovery.breakdown(r["flow_median"], r["flow_n"], r["pts"])


def reference(path, workers):
    spec, jobs, base, root = baseline(path)
    root.mkdir(parents=True, exist_ok=True)
    from .. import ptz_storage

    ptz_storage.inherit(root)
    from . import ptz_ring_check, ptz_ring_controls

    code = {
        Path(x.__file__).name: digest(Path(x.__file__))
        for x in (visual, ptz_ring_check, ptz_ring_controls, replay)
    }
    targets = defaultdict(list)
    for row in table(base / "paired_centres.csv"):
        if "True" in (row["tip_alarm"], row["quiet_pair"]):
            targets[row["programme"], row["shot"]].append(row)
    cases = defaultdict(list)
    for row in spec["upstream_cases"]:
        cases[row["programme"], row["shot"]].append(row)
    tasks = []
    for name, (w, info, archive, entry) in jobs.items():
        dest = root / name
        dest.mkdir(exist_ok=True)
        for k, item in info["shots"].items():
            tasks.append((w, k, archive, entry, item, targets[name, k], cases[name, k], dest))
    errors = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {
            pool.submit(reference_shot, *task): task
            for task in sorted(tasks, key=lambda r: -len(r[0]["shots"][r[1]]["pts"]))
        }
        for future, task in futures.items():
            try:
                future.result()
            except Exception:
                errors[task[-1].name + "/" + task[1]] = traceback.format_exc()
                save_json(root / "errors.json", errors)
                print("failed", task[-1].name, task[1], errors[task[-1].name + "/" + task[1]], flush=True)
    save_json(root / "errors.json", errors)
    require(not errors, "historical replay failed")
    all_labels = []
    stats = {}
    checks = {}
    for name, (w, info, archive, entry) in jobs.items():
        rr = []
        checks[name] = {}
        for k, item in info["shots"].items():
            p = root / name / (k + ".json")
            checks[name][k] = digest(p)
            r = read(p)
            rr.extend(r["labels"])
            require(all(x["passed"] for x in r["restarts"]), "restart regression")
        all_labels.extend(rr)
        stats[name] = dict(
            positives=sum(x["positive"] for x in rr),
            controls=sum(not x["positive"] for x in rr),
            contour_hits=sum(x["positive"] and x["independent"] for x in rr),
            failures=sum(not x["passed"] for x in rr),
        )
    csv_file(root / "labels.csv", all_labels)
    status = all(v["positives"] and not v["failures"] for v in stats.values())
    save_json(root / "summary.json", dict(code=code, stats=stats, checks=checks, passed=status))
    print("fixed reference", stats, root, flush=True)
    return int(not status)


def severe_local(old, new, step):
    """Exact-address deteriorations. Separate the original point tolerances from severe sequences."""
    by_key = defaultdict(list)
    for key in old.keys() & new.keys():
        kind, material, t = key
        x, limit = old[key]
        y, _ = new[key]
        require(limit == new[key][1], "different thresholds")
        gain = abs(y) - abs(x)
        motion = kind in ("flow", "drift", "reversal")
        if abs(y) >= limit and gain > (0.25 if motion else 1.0):
            by_key[kind, material].append((t, x, y, gain))
    result = []
    for (kind, material), seq in sorted(by_key.items()):
        seq.sort()
        times = np.array([v[0] for v in seq])
        for run in np.split(np.arange(len(times)), 1 + np.flatnonzero(np.diff(times) != step)):
            q = max((seq[i] for i in run), key=lambda v: v[3])
            if len(run) >= 3 or q[3] >= (1.5 if kind in ("flow", "drift", "reversal") else 3.0):
                result.append(
                    dict(
                        reason=kind,
                        material=material,
                        first_pts=int(times[run[0]]),
                        last_pts=int(times[run[-1]]),
                        peak_pts=q[0],
                        before=q[1],
                        after=q[2],
                        increase=q[3],
                        exposures=len(run),
                    )
                )
    return result


def ring_reliability(w, k, item, name):
    root = w["out"] / "automatic" / item["selected"]
    required = coverage(table(root / (k + ".windows.csv")), w["step"], ("ring_contour",))
    if not required:
        return []
    with np.load(root / (k + ".pixels.npz")) as z:
        labels, pts = z["band_labels"], z["pts"]
        sides = defaultdict(list)
        for row, why in zip(z["tips"], z["tip_reason"]):
            sides[str(labels[int(row[9])]), int(pts[int(row[0])])].append(str(why))
        pairs = {(str(labels[int(p)]), int(pts[int(i)])) for i, p, *_ in z["tip_pairs"]}
    result = []
    for _, label, t in sorted(required):
        quality = sides[label, t]
        result.append(
            dict(
                programme=name,
                shot=k,
                mount=item["mount"],
                material=label,
                pts=t,
                direct=quality.count("direct"),
                available=len(quality),
                pair=int((label, t) in pairs),
                reasons="|".join(sorted(quality)) or "outside",
            )
        )
    return result


def stage_values(folder, shot, item, threshold, stage):
    from .ptz_batch import raw_values

    version = "initial" if stage == "initial" else item["selected"]
    return raw_values(folder, shot, version, item[stage], threshold)


def matched_motion(view, k, f, cam, series):
    """A rerun of tracking cannot change the reference matches underneath a benchmark."""
    r = replay.motion(view, k, cam, f)
    for key in list(series):
        if key[0] in ("flow", "drift", "reversal"):
            del series[key]
    r["pts"] = cam.pts
    drift = np.fmax.reduce(np.linalg.norm(r["slow_drift"], axis=2), axis=1)
    intervals = [
        dict(pts=t, flow_px=x, drift_px=d, weak=n < 8)
        for t, x, n, d in zip(cam.pts[:-1], r["flow_median"], r["flow_n"], drift, strict=True)
    ]
    series.update(auto.signals(dict(q={}, r=r, extra={}, tables=([], intervals, [], [], []))))
    return r["flow_median"], r["flow_n"]


def evaluate_shot(w, archive_work, k, item, old, name, reference, old_targets):
    from . import ptz_batch as batch

    cv2.setNumThreads(1)
    root = w["out"] / "automatic"
    history = read(reference / name / (k + ".json"))
    old_root = archive_work["out"] / "automatic"
    threshold = w["print_groups"]["alarm_px"]
    fixed = stage_values(old_root, k, old, threshold, "initial")
    previous = stage_values(old_root, k, old, threshold, "final")
    initial = stage_values(root, k, item, threshold, "initial")
    final = stage_values(root, k, item, threshold, "final")
    hist = batch.raw_values(reference, k, name, history, threshold)
    step = w["step"]
    motors = []
    # Historical observations may have been assigned different stations. Replay the
    # exact same reference packet on all cameras as an extra, non-independent check.
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    packet = replay.arrays(archive_work["out"] / (k + "_final_data.npz"))
    compare = dict(
        programme=name,
        shot=k,
        mount=item["mount"],
        selected=item["selected"],
        exposures=item["initial"]["counts"]["exposures"],
        reference_rows=history["rows"],
        same_track=digest(w["out"] / (k + "_track.npz")) == digest(archive_work["out"] / (k + "_track.npz")),
        same_masks=digest(w["mask"]) == digest(archive_work["mask"]),
    )
    require(len(packet["row"]) == history["rows"], "reference packet change")
    if not compare["same_masks"]:
        # A cold detector may produce numerically different boxes. Use the fixed
        # masks and the old packet for evaluation only, retaining both raw ledgers.
        for key, series in (("initial", initial), (item["selected"], final)):
            cam = replace_camera(root / key / (k + ".npz"))
            cur = auto.residuals(f, packet, cam, guard_print=True, guard_ring=True)
            m = auto.model_samples(cam, f)
            rr = dict(
                pts=cam.pts,
                p95=np.array([series.get(("row_p95", "", int(t)), (np.nan,))[0] for t in cam.pts]),
                ratio=replay.information(packet, cam.pts),
                layers=np.bincount(packet["frame"][packet["family"] <= 2], minlength=len(cam.pts))[:, None],
                mid=m["midpoint_px"],
                status=m["pose_status"],
                **replay.motion(archive_work, k, cam, f),
            )
            alerts, extra = auto.readings(archive_work, k, f, packet, cam, rr, cur, [])
            q, rail = visual.source_scan(archive_work, k, f, cam, visual.policy(archive_work))
            _, tables = visual.assess(archive_work, k, f, packet, q, rail, rr, alerts)
            series.clear()
            series.update(auto.signals(dict(q=q, r=rr, extra=extra, tables=tables, alarm_px=threshold)))
            mask_dir = root / "fixed_mask"
            mask_dir.mkdir(exist_ok=True)
            visual.save_scan(
                mask_dir / (k + "." + key + ".pixels.npz"),
                q,
                rail,
                camera_sha256=digest(root / key / (k + ".npz")),
                source_sha256=w["source_sha256"],
                field_sha256=w["field"],
                mask_sha256=digest(archive_work["mask"]),
                tb_clock=w["tb"],
                reversal_delta=rr["reversal_delta"],
                reversal_alarm=rr["reversal_alarm"],
                **extra,
            )
    for stage, series in [("history", hist), ("baseline", fixed), ("initial", initial), ("final", final)]:
        if stage == "history":
            target = reference / name
            p95 = history["p95"]
            unsupported = 0
        else:
            target = (
                old_root / "initial"
                if stage == "baseline"
                else root / ("initial" if stage == "initial" else item["selected"])
            )
            cam = replace_camera(target / (k + ".npz"))
            require(np.array_equal(cam.pts[packet["frame"]], packet["pts"]), "fixed address clock")
            err = auto.residuals(f, packet, cam, guard_print=True, guard_ring=True)["err"]
            missing = ~np.isfinite(err)
            unsupported = int(missing.sum())
            p95 = np.percentile(abs(err), 95) if not unsupported else None
            if unsupported:
                addresses = [
                    dict(
                        shot=k,
                        pts=packet["pts"][i],
                        row=i,
                        material=f.paths[f.keys[packet["path"][i]]]["label"],
                    )
                    for i in np.flatnonzero(missing)
                ]
                csv_file(root / (k + "." + stage + ".unsupported.csv"), addresses)
            if stage in ("initial", "final"):
                margin = recovery.nav.trajectory_domain(cam, f)[1]
                compare[stage + "_minimum_margin"] = float(np.min(margin))
                require(margin.min() >= 0.35, "unsafe exported lens " + name + "/" + k)
        flow = table(target / (k + ".intervals.csv"))
        require(
            len(flow) == compare["exposures"] - 1
            and all(
                int(t["mid_num"]) == int(t["pts"]) + int(t["next_pts"]) and int(t["mid_den"]) == 2 for t in flow
            ),
            "incomplete camera clock",
        )
        pts = np.array([int(t["pts"]) for t in flow] + [int(flow[-1]["next_pts"])])
        require(np.array_equal(pts, w["shots"][k]["pts"][w["shots"][k]["live"]]), "historical time mismatch")
        m = np.array([float(t["flow_px"]) for t in flow])
        count = np.array([int(t["pairs"]) for t in flow])
        if not compare["same_track"] and stage in ("initial", "final"):
            m, count = matched_motion(archive_work, k, f, cam, series)
        breaks = recovery.breakdown(m, count, pts)
        for v in breaks:
            motors.append(dict(programme=name, shot=k, stage=stage, **v))
        compare.update(
            {
                stage + "_p95": p95,
                stage + "_unsupported": unsupported,
                stage + "_flow_max": float(np.nanmax(m)) if np.isfinite(m).any() else None,
                stage + "_sustained": sum(x["intervals"] >= 3 for x in breaks),
                stage + "_direct": len(series),
                stage + "_over": sum(abs(v) >= lim for v, lim in series.values()),
            }
        )
    records = batch.resolved_windows(old_targets, fixed, final, step)
    for a, b in zip(records, old_targets, strict=True):
        require((a["status"] == "unscored") == (b["status"] == "unscored"), "changed fixed denominator")
        a["baseline_result"] = b["status"]
        a["selected"] = item["selected"]
    issues = []
    for left, right, before, after in [
        ("history", "initial", hist, initial),
        ("history", "final", hist, final),
        ("previous", "final", previous, final),
        ("baseline", "final", fixed, final),
        ("initial", "final", initial, final),
    ]:
        key = left + "_to_" + right
        # P95 from two different observation sets is not a direct image address.
        # Keep it for the per-shot shared packet comparison and the selector's own guard.
        if left != "initial":
            before = {q: v for q, v in before.items() if q[0] != "row_p95"}
            after = {q: v for q, v in after.items() if q[0] != "row_p95"}
        delta = auto.compare_values(before, after)
        severe = severe_local(before, after, step)
        for v in severe:
            issues.append(dict(programme=name, shot=k, comparison=key, **v))
        compare.update(
            {
                key + "_new": len(delta["new"]),
                key + "_over_tolerance": len(delta["regressions"]),
                key + "_severe": len(severe),
                key + "_lost": len(delta["missing"]),
                key + "_unmatched": len(before.keys() - after.keys()),
                key + "_comparable": len(before.keys() & after.keys()),
            }
        )
    return compare, issues, records, motors, ring_reliability(w, k, item, name)


def replace_camera(path):
    from .ptz_inputs import Camera

    with np.load(path) as z:
        return Camera(z["pts"], z["rig"], z["ctrl"], z["time"], float(z["first"]), float(z["dt"]))


def window_metrics(records):
    from .ptz_batch import repair_counts

    out = repair_counts(records)
    components = sorted(set(r["reason"] for r in records))
    out["families"] = {k: repair_counts([r for r in records if r["reason"] == k]) for k in components}
    out["surface"] = repair_counts(
        [
            r
            for r in records
            if r["reason"] in ("ring_contour", "ring_tips", "ice_vs_blue", "ice_offset", "rail_offset")
        ]
    )
    return out


def comparison(path, tag, workers):
    from . import ptz_batch as batch, ptz_verification as verify
    from ..session.ptz_reconstruct import prepare

    spec, jobs, base, reference = baseline(path)
    dest = base.parent / tag
    current = read(dest / "summary.json")
    prior = read(base / "summary.json")
    require(
        current["complete"]
        and current["field"] == prior["field"]
        and current["time_base"] == prior["time_base"]
        and current["step"] == prior["step"]
        and current["shots"] == prior["shots"],
        "scope drift",
    )
    fixed = defaultdict(list)
    for row in table(base / "repairs.csv"):
        fixed[row["programme"], row["shot"]].append(row)
    checks = read(reference / "summary.json")
    require(checks["passed"], "missing reference")
    work = {}
    tasks = []
    diagnoses = []
    for name, (job, prev, archive, entry) in jobs.items():
        w = prepare(path, tag, programme=name)
        w.update(
            closed=True,
            verified=True,
            solution="solution",
            source_ice=True,
            calibrate_head=True,
            marking_depth_mm=0.0,
        )
        now, _ = batch.read_programme(w)
        work[name] = (w, now, archive, entry)
        for k, item in now["shots"].items():
            require(digest(reference / name / (k + ".json")) == checks["checks"][name][k], "reference changed")
            tasks.append((w, job, k, item, prev["shots"][k], name, reference, fixed[name, k]))
            diag = item.get("upstream", {})
            nav = diag.get("navigation", {})
            support = item.get("support", {})
            diagnoses.append(
                dict(
                    programme=name,
                    shot=k,
                    mount=item["mount"],
                    selected=item["selected"],
                    nav_decision=nav.get("decision", "missing"),
                    lens_retry=bool(nav.get("lens_retry")),
                    first_decision=nav.get("before_lens", nav).get("decision"),
                    first_peak=nav.get("before_lens", nav).get("peak"),
                    first_clipped=len(nav.get("before_lens", nav).get("last_clipped_pts", [])),
                    leading=nav.get("leading"),
                    trailing=nav.get("trailing"),
                    steps=nav.get("steps"),
                    clipped=len(nav.get("last_clipped_pts", [])),
                    peak=nav.get("peak"),
                    before_restart=nav.get("before_all"),
                    after_restart=nav.get("after_all"),
                    step_limits="|".join(diag.get("step_limit", [])),
                    motion_worse=len(diag.get("motion_worsened_pts", [])),
                    absolute_frames=support.get("absolute_frames"),
                    reweighted=support.get("reweighted"),
                    target_windows=len(support.get("windows", [])),
                    local=item["trials"].get("spatial", {}).get("decision"),
                    rollback=item["trials"].get("isolated", {}).get("decision"),
                )
            )
    csv_file(dest / "upstream.csv", diagnoses)
    shots, regressions, repairs, motion, reliability = [], [], [], [], []
    with ProcessPoolExecutor(workers) as pool:
        todo = [
            pool.submit(evaluate_shot, *args)
            for args in sorted(tasks, key=lambda v: -len(v[0]["shots"][v[2]]["pts"]))
        ]
        for f in todo:
            data, issues, outcomes, severe, rings = f.result()
            shots.append(data)
            regressions.extend(issues)
            repairs.extend(outcomes)
            motion.extend(severe)
            reliability.extend(rings)
    require(
        len(shots) == current["shots"] and len(repairs) == sum(map(len, fixed.values())),
        "incomplete comparison",
    )
    for filename, items in [
        ("three_cameras", shots),
        ("severe_local", regressions),
        ("fixed_repairs", repairs),
        ("motion_stages", motion),
        ("ring_support", reliability),
    ]:
        csv_file(dest / (filename + ".csv"), items, fields=None if items else ["programme", "shot"])
    metrics = window_metrics(repairs)
    require(metrics["scored"] == prior["repairs"]["scored"], "changed original denominator")
    rates = window_metrics(table(dest / "repairs.csv"))
    stats = dict(
        metrics=metrics,
        current=rates,
        regressions=dict(Counter(v["comparison"] for v in regressions)),
        active_motion=[v for v in motion if v["intervals"] >= 3],
        confirmed_cases=checks["stats"],
        direct_before=prior["after"]["direct_visits"],
        direct_after=current["after"]["direct_visits"],
        direct_exposures_before=prior["after"]["direct_exposures"],
        direct_exposures_after=current["after"]["direct_exposures"],
        reference_projection_failures={
            stage: sum(x[stage + "_unsupported"] for x in shots)
            for stage in ("history", "baseline", "initial", "final")
        },
        minimum_margin=min(x["final_minimum_margin"] for x in shots),
        lens_retries=sum(x["lens_retry"] for x in diagnoses),
        same_track=sum(x["same_track"] for x in shots),
        same_masks=sum(x["same_masks"] for x in shots),
        shots=len(shots),
        scope=list(jobs),
        reference=str(reference),
        unattended=read(dest / "freeze.json")["finished"],
    )
    save_json(dest / "comparison.json", stats)
    stats["restarts"] = []
    for case in spec["upstream_cases"]:
        shot = next(t for t in shots if t["programme"] == case["programme"] and t["shot"] == case["shot"])
        stage = next(t for t in diagnoses if t["programme"] == case["programme"] and t["shot"] == case["shot"])
        stats["restarts"].append(
            dict(
                case,
                passed=(
                    stage["nav_decision"] == "accept"
                    or stage["lens_retry"]
                    and stage["first_decision"] == "accept"
                )
                and all(
                    shot[p + "_flow_max"] is not None and shot[p + "_flow_max"] < case["threshold"]
                    for p in ["initial", "final"]
                ),
            )
        )
    stats["old_weak"] = read(reference / "controls/summary.json")
    stats["fixed_weak"] = verify.verify_programmes(jobs, dest, workers, fixed=True)
    stats["weak_changes"] = verify.compare_fixed(reference, dest, dest)
    stats["new_weak"] = verify.verify_programmes(work, dest, workers)
    # The new queue only escalates genuinely contradictory independent sources.
    checks = table(dest / "verification/visits.csv")
    conflicts = [
        dict(
            programme=r["programme"],
            shot=r["shot"],
            first_pts=r["first_pts"],
            last_pts=r["last_pts"],
            peak_pts=r["peak_pts"],
            material=r["material"],
            reason="opposed image readings",
        )
        for r in checks
        if r["state"] == "conflict"
    ]
    conflicts.extend(
        {s: r[s] for s in ("programme", "shot", "first_pts", "last_pts", "peak_pts", "material", "reason")}
        for r in table(dest / "manual.csv")
    )
    csv_file(
        dest / "decisions.csv",
        conflicts,
        fields=(
            None
            if conflicts
            else ["programme", "shot", "first_pts", "last_pts", "peak_pts", "material", "reason"]
        ),
    )
    from . import ptz_protection

    cfg, control = ptz_protection.policy(path, dest)
    lineage = control_audit(cfg, control, work, dest)
    primary = ptz_protection.verify(path, dest, work, shots, regressions, repairs, stats)
    gate = release_with_lineage(primary, lineage)
    if cfg.get("incumbent"):
        old = control.parent / cfg["incumbent"]
        output = dest / "incumbent"
        output.mkdir(exist_ok=True)
        previous = control_audit(dict(cfg, control=cfg["incumbent"]), old, work, output)
        stats["incumbent_weak"] = verify.compare_fixed(old, dest, output)
        gate.update(incumbent=previous, release=gate["release"] and previous["passed"])
    supplemental = secondary_audit(dest, work, repairs)
    if cfg.get("grid_history"):
        from .ptz_dual_grid import replay_gaps
        supplemental["history"] = replay_gaps(cfg["grid_history"], dest, next(iter(work.values()))[0]["step"])
    supplemental["redetection"] = repeat_grid(dest, work, table(dest/"dual_repairs.csv"))
    supplemental["sampling"] = sampling_audit(dest, work, table(dest / "repeat_windows.csv"))
    stats["protection"] = dict(gate, supplement=supplemental,
                               release=gate["release"] and supplemental["passed"])
    save_json(dest / "protection.json", stats["protection"])
    stats["manual"] = len(conflicts)
    save_json(dest / "comparison.json", stats)
    print(
        "completed frozen comparison", tag, stats["metrics"]["resolved"], stats["metrics"]["scored"], flush=True
    )
    return stats


def signature(path, jobs):
    """Pin code, batch policy, immutable sources, installation references and clock."""
    root = Path(__file__).resolve().parents[1]
    files = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*.py"))}
    from ..core.native import local_lens_library

    files["core/local_lens.json"] = digest(root / "core/local_lens.json")
    files["core/local_lens_binary"] = digest(local_lens_library())
    files.update(control_signature(path, jobs))
    files.update({"config/" + p.name: digest(p) for p in sorted(path.parent.glob("ptz*.json"))})
    for rel in ("configs/storage.json", "configs/storage.defaults.json", "environments/cudss-local.json"):
        for key, folder in (("snapshot", root.parents[1]), ("workspace", Path.cwd())):
            if (folder / rel).is_file():
                files[key + "/" + rel] = digest(folder / rel)
    for name, (w, _, archive, entry) in jobs.items():
        folder = path.parent / "programmes" / name
        inputs = {
            "scope": folder / w["spec"]["scope"],
            "camera": archive,
            "source": Path(w["source"]),
            "registration": path.parent / entry["registration"]["path"],
        }
        for key in ("native_library", "structure", "snapshot", "registration"):
            inputs["geometry/" + key] = checked(w["geometry"][key])
        for key, p in inputs.items():
            files[name + "/" + key] = digest(p)
    return files


def fresh_paths(base, jobs, tag):
    import re

    require(
        isinstance(tag, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", tag),
        "explicit new output tag required",
    )
    dest = base.parent / tag
    targets = {name: w["out"].parent / tag for name, (w, *_) in jobs.items()}
    for p in [dest, *targets.values()]:
        require(
            not p.exists() and not p.is_symlink() and p.resolve() == p, "fresh directory required " + str(p)
        )
    return dest, targets


def snapshot_package(source, dest):
    """Run the same source bytes in every subprocess even if the live checkout changes."""
    import os, shutil
    from .. import ptz_storage

    source = Path(source).resolve()
    target = dest / "src" / "rinkspace"
    dest.mkdir(parents=True, exist_ok=False)
    if os.name == "nt":
        ptz_storage.inherit(dest)
    allowed = {".py", ".json", ".html", ".css", ".js"}
    inventory = {
        p.relative_to(source): digest(p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.suffix in allowed and "__pycache__" not in p.parts
    }
    for name, sha in inventory.items():
        to = target / name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, to)
        require(digest(to) == sha, "changed file while freezing " + str(name))
    for name in ("storage.defaults.json", "storage.json"):
        p = Path.cwd() / "configs" / name
        if p.is_file():
            (dest / "configs").mkdir(exist_ok=True)
            shutil.copyfile(p, dest / "configs" / name)
    extra = Path.cwd() / "environments" / "cudss-local.json"
    if extra.exists():
        env = read(extra)
        env["root"] = str(AssetStore(Path.cwd()).resolve(env["root"], must_exist=True))
        (dest / "environments").mkdir(exist_ok=True)
        save_json(dest / "environments" / extra.name, env)
    return target


def frozen_process(path, tag, workers, src):
    import os, subprocess, sys

    package = Path(__file__).resolve().parents[1]
    if package == src / "src" / "rinkspace":
        return None
    copied = snapshot_package(package, src)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(copied.parent), str(Path.cwd()))),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    print("frozen sources", copied, flush=True)
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "rinkspace",
            "ptz-reconstruct",
            str(path),
            "--stage",
            "freeze",
            "--workers",
            str(workers),
            "--output",
            tag,
        ],
        env=env,
        check=False,
    ).returncode


def freeze(args):
    """No resume, old navigation cache, per-shot arguments or selected target cameras."""
    import os, sys, subprocess
    from datetime import datetime, timezone
    from argparse import Namespace
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from . import ptz_batch as batch, ptz_verification as verify
    from .. import ptz_storage
    from .ptz_acceptance import benchmark

    path = Path(args.job).resolve()
    tag = args.output
    spec, jobs, base, ref = baseline(path)
    dest, targets = fresh_paths(base, jobs, tag)
    snapshot = base.parent / "snapshots" / tag
    rc = frozen_process(path, tag, args.workers, snapshot)
    if rc is not None:
        return rc
    code = signature(path, jobs)
    workers = args.workers
    parallel = min(3, len(targets))

    def timestamp():
        return datetime.now(timezone.utc).isoformat()

    def create(p):
        p.mkdir()
        if os.name == "nt":
            ptz_storage.inherit(p)

    create(dest)
    record = dict(
        schema="rinkspace.ptz-freeze/1",
        started=timestamp(),
        finished=False,
        source_batch=spec["source_batch"],
        output=tag,
        workers=workers,
        parallel=parallel,
        files=code,
        code_root=str(snapshot),
        python=sys.version,
        platform=sys.platform,
        inputs="confirmed_mounts_only",
        results={},
    )
    save_json(dest / "freeze.json", record)
    require(benchmark(path.with_name("ptz_acceptance.json"), workers) == 0, "original benchmark failed")
    from . import ptz_ring_check, ptz_ring_controls

    detector = {
        Path(x.__file__).name: digest(Path(x.__file__))
        for x in (visual, ptz_ring_check, ptz_ring_controls, replay)
    }
    if not (ref / "summary.json").is_file() or read(ref / "summary.json")["code"] != detector:
        require(reference(path, workers) == 0, "reference failed")
    checks = read(ref / "summary.json")
    require(checks["passed"] and checks["code"] == detector, "reference detector changed")
    if not (ref / "controls/summary.json").is_file():
        verify.verify_programmes(jobs, ref, workers, fixed=True)
    require(
        read(ref / "controls/summary.json")["digest"] == digest(ref / "controls/verdicts.csv"),
        "reference controls changed",
    )
    record["reference"] = {
        str(t): digest(t)
        for t in (
            ref / "summary.json",
            ref / "controls/summary.json",
            base.parent / "ptz_acceptance/summary.json",
        )
    }
    require(signature(path, jobs) == code, "code or inputs changed before start")
    save_json(dest / "runs.json", dict(manifest=digest(path), runs=dict.fromkeys(targets, tag)))
    save_json(dest / "freeze.json", record)

    def cold(name):
        out = targets[name]
        create(out)
        command = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "rinkspace",
            "ptz-reconstruct",
            str(path),
            "--stage",
            "auto",
            "--programme",
            name,
            "--output",
            tag,
            "--workers",
            str(workers),
        ]
        start = timestamp()
        print("cold start", name, start, flush=True)
        with (out / "auto.log").open("xb") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        return dict(
            command=command, started=start, ended=timestamp(), status=proc.returncode, log=str(out / "auto.log")
        )

    with ThreadPoolExecutor(parallel) as pool:
        tasks = {pool.submit(cold, name): name for name in targets}
        for task in as_completed(tasks):
            name = tasks[task]
            try:
                result = task.result()
            except Exception:
                result = dict(error=traceback.format_exc(), status=-1)
            print("cold end", name, result["status"], flush=True)
            record["results"][name] = result
            save_json(dest / "freeze.json", record)
    record["ended"] = timestamp()
    record["unchanged"] = signature(path, jobs) == code and all(
        digest(Path(p)) == h for p, h in record["reference"].items()
    )
    record["finished"] = record["unchanged"] and all(x["status"] == 0 for x in record["results"].values())
    save_json(dest / "freeze.json", record)
    require(record["unchanged"], "configuration changed during run")
    status = batch.batch(Namespace(**dict(vars(args), stage="batch-report")))
    if not record["finished"] or status:
        return 1
    result = comparison(path, tag, workers + parallel)
    require(signature(path, jobs) == code, "configuration changed during comparison")
    record["compared"] = timestamp()
    record["protection_passed"] = result["protection"]["passed"]
    record["release"] = result["protection"]["release"]
    save_json(dest / "freeze.json", record)
    return 0 if record["protection_passed"] else 1


def selected_overrides(cfg, control):
    """Include accepted post-run selections in the frozen incumbent, never in the new fit."""
    if not cfg.get("incumbent_post") or control.name != cfg.get("incumbent"):
        return {}
    folder = control / "post"
    ledger = folder / "selection.csv"
    require(digest(ledger) == cfg["incumbent_post"], "changed incumbent selection")
    selected = {}
    for r in table(ledger):
        if r["outcome"] != "accept":
            continue
        name, k = r["programme"], r["shot"]
        root = folder / name
        row = read(root / (k + ".json"))
        require((name, k) not in selected and row["shot"] == k and row["final"]["camera"] == r["camera"]
                and (root / row["selected"]).resolve().is_relative_to(folder.resolve()), "invalid selection ledger")
        selected[name, k] = root, row, r["parent_sha256"]
    return selected


def control_signature(path, jobs, tag=None):
    """Lock the immediately preceding selection in addition to the older fixed benchmark."""
    import hashlib

    cfg = read(path.with_name("ptz_protection.json"))
    result = {}
    if tag is None and cfg.get("incumbent"):
        result.update(control_signature(path, jobs, cfg["incumbent"]))
    for name, (w, *_) in jobs.items():
        root = w["out"].parent / (tag or cfg["control"])
        folder = root / "automatic"
        files = [root / "people.npz", folder / "summary.json"]
        previous = read(folder / "summary.json")
        require(list(previous["shots"]) == list(w["shots"]), "previous control scope")
        for k, shot in previous["shots"].items():
            files.append(root / (k + "_track.npz"))
            source = folder / shot["selected"]
            require(source.resolve().is_relative_to(folder.resolve()), "foreign control folder")
            for suffix in ("npz", "pixels.npz", "exposures.csv", "intervals.csv", "materials.csv", "contours.csv"):
                files.append(source / (k + "." + suffix))
        fingerprint = hashlib.sha256()
        for file in files:
            fingerprint.update(file.relative_to(root).as_posix().encode() + b"\0")
            fingerprint.update(bytes.fromhex(digest(file)))
        result[name + ("/incumbent_selection" if tag else "/previous_selection")] = fingerprint.hexdigest()
    if tag:
        control = AssetStore(Path.cwd()).data / "events" / path.parent.name / "qa" / "ptz_acceptance" / tag
        result["incumbent_verdicts"] = digest(control / "controls/verdicts.csv")
        for (name, k), (root, row, _) in selected_overrides(cfg, control).items():
            require(k in jobs[name][0]["shots"], "unknown incumbent replacement")
            files = [root / (k + ".json")]
            for suffix in ("npz", "pixels.npz", "exposures.csv", "intervals.csv", "materials.csv", "contours.csv"):
                files.append(root / row["selected"] / (k + "." + suffix))
            result[name + "/post/" + k] = hashlib.sha256("".join(map(digest, files)).encode()).hexdigest()
    return result


def lineage_differences(fixed, prior, cold, final, step):
    """Retain regressions against the last selection even when an older baseline missed them."""
    def readings(values):
        # An aggregate over different material packets is not an image address.
        return {a: v for a, v in values.items() if a[0] != "row_p95"}

    old, new = readings(prior), readings(final)
    delta = auto.compare_values(old, new)
    events = severe_local(old, new, step)
    details = []

    def record(address, kind, span):
        reason, material, t = address
        threshold = old[address][1]
        for series in (fixed, cold, final):
            require(address not in series or series[address][1] == threshold, "changed control threshold")
        values = [s.get(address, (None,))[0] for s in (fixed, prior, cold, final)]
        origin = "unread" if values[0] is None else "above" if abs(values[0]) >= threshold else "below"
        details.append(
            dict(
                change=kind, reason=reason, material=material, pts=t, first_pts=span[0], last_pts=span[1],
                limit=threshold, fixed=values[0], previous=values[1], initial=values[2], final=values[3],
                fixed_state=origin,
            )
        )

    for r in events:
        record((r["reason"], r["material"], r["peak_pts"]), "severe", (r["first_pts"], r["last_pts"]))
    for a in sorted(delta["missing"]):
        record(a, "lost", (a[2], a[2]))
    return dict(
        matched=len(old.keys() & new.keys()), severe=len(events), lost=len(delta["missing"]),
        newly_above=len(delta["new"]), recovered=len(delta["recovered"]),
    ), details


def control_audit(cfg, control, jobs, dest):
    """Post-fit only. Compare on the same input clock, masks and motion tracks."""
    from .ptz_protection import all_columns

    base = read(control.parent / cfg["reference"] / "runs.json")["runs"]
    require(set(base) == set(jobs), "changed control programmes")
    overrides = selected_overrides(cfg, control)
    coverage, findings = [], []
    for name, (w, current, *_) in jobs.items():
        latest = w["out"] / "automatic"
        previous = w["out"].parent / cfg["control"] / "automatic"
        fixed = w["out"].parent / base[name] / "automatic"
        first, prior = (read(folder / "summary.json") for folder in (fixed, previous))
        for trial in (first, prior, current):
            require(
                trial["programme"] == name and trial["held_out"] == 0
                and list(trial["shots"]) == list(w["shots"])
                and all(
                    trial["binding"][key] == current["binding"][key]
                    for key in ("source", "field", "config", "scope", "tb", "step")
                ),
                "changed control inputs",
            )
        mask = digest(w["mask"])
        masks_equal = mask == digest(previous.parent / "people.npz") == digest(fixed.parent / "people.npz")
        limit = w["print_groups"]["alarm_px"]
        for k, spec in w["shots"].items():
            target = dict(programme=name, shot=k, mount=spec["mount"])
            tracks = {digest(root.parent / (k + "_track.npz")) for root in (fixed, previous, latest)}
            if not masks_equal or len(tracks) != 1:
                coverage.append(dict(**target, comparable=False, masks_equal=masks_equal, tracks_equal=len(tracks) == 1))
                continue
            stages = []
            for root, info, stage in (
                (fixed, first, "final"), (previous, prior, "final"),
                (latest, current, "initial"), (latest, current, "final"),
            ):
                row = info["shots"][k]
                if root == previous and (name, k) in overrides:
                    root, replacement, parent = overrides[name, k]
                    require(row["final"]["camera"] == parent and replacement["data"] == row["data"],
                            "changed incumbent parent")
                    row = replacement
                version = "initial" if stage == "initial" else row["selected"]
                file = root / version / (k + ".npz")
                require(digest(file) == row[stage]["camera"], "changed control camera")
                with np.load(file) as camera:
                    require(np.array_equal(camera["pts"], spec["pts"][spec["live"]]), "control clock")
                stages.append(stage_values(root, k, row, limit, stage))
            counts, changes = lineage_differences(*stages, w["step"])
            coverage.append(dict(**target, comparable=True, masks_equal=True, tracks_equal=True, **counts))
            findings.extend(dict(**target, **x) for x in changes)
    all_columns(dest / "lineage_shots.csv", coverage)
    all_columns(dest / "lineage_changes.csv", findings)
    result = dict(
        control=cfg["control"], fixed=cfg["reference"], shots=len(coverage),
        comparable=sum(x["comparable"] for x in coverage),
        **{field: sum(r.get(field, 0) for r in coverage) for field in ("matched", "severe", "lost")},
    )
    result["passed"] = bool(
        result["shots"] and result["shots"] == result["comparable"] and not result["severe"] and not result["lost"]
    )
    save_json(dest / "lineage.json", result)
    return result


def release_with_lineage(protection, lineage):
    """An explained change can pass its diagnostic gate while still blocking publication."""
    return dict(protection, lineage=lineage, release=protection["release"] and lineage["passed"])



def secondary_audit(dest, jobs, fixed=()):
    """Keep the original scores unchanged. Cross-reference holes and publish additional alarms."""
    from .ptz_protection import all_columns

    totals = Counter()
    rings = Counter()
    decisions = Counter()
    recovered = []
    holes = []
    counts = Counter()
    units = []
    attempts = []
    secondary = {}
    rereads, displaced, joint, routes = [], [], [], []
    old_ice, footprint_rows, remounts, target_checks = [], [], [], []
    shifts,seen_groups = 0,set()
    comparisons = [dest, dest / "incumbent"]
    missing = defaultdict(list)
    for parent in comparisons:
        report = parent / "lineage_changes.csv"
        if report.exists():
            tag = read(parent / "lineage.json")["control"]
            for r in table(report):
                missing[r["programme"], r["shot"]].append(dict(control=tag, **r))

    for name, (w, info, *_) in jobs.items():
        root = w.get("automatic_path", w["out"] / "automatic")
        for k, item in info["shots"].items():
            key = dict(programme=name, shot=k, selected=item["selected"])
            totals["shots"] += 1
            meta = item.get("supplement")
            if not meta:
                totals["unavailable"] += 1
                continue
            require(meta["version"] == item["selected"] and meta["camera"] == item["final"]["camera"],
                    "wrong supplementary selection")
            folder = root / "supplement"
            suffix = auto.candidate_policy.selection_suffix(item["selected"])
            for field, ext in (("sha256", ".npz"), ("selected", suffix), ("attempts", ".retry.csv"),
                               ("reads", ".readings.csv")):
                require(digest(folder / (k + ext)) == meta[field], "changed supplementary data")
            trial = table(folder / (k + ".retry.csv"))
            retry = {(r["material"], r["pts"]): r["decision"] for r in trial}
            require(len(trial) == len(retry), "duplicate grid retry")
            rings.update(r["decision"] for r in trial)
            totals["rail_sites"] += meta["rail_sites"]
            totals["witness_shots"] += int(bool(item.get("witnesses")))
            totals["witness_branches"] += len(item.get("witnesses", {}))
            totals["witness_rows"] += sum(source["guard_rows"] for source in item.get("witnesses", {}).values())
            totals["verified_print_windows"] += item.get("print_retry", {}).get("probed", 0)
            totals["verified_print_pts"] += item.get("print_retry", {}).get("supported", 0)
            decisions.update(v["decision"] for v in item["trials"].values())
            if item.get("units"):
                path = root / "windows" / (k + ".units.csv")
                require(digest(path) == item["units"]["sha256"], "changed units")
                for r in table(path):
                    units.append(dict(**key, **r, incumbent=item["units"]["incumbent"]))
                totals["local_winners"] += int(item["selected"].startswith("windows"))
            for source in ("constrained", "corroborated"):
                block = item.get(source, {})
                for r in block.get("units", ()):
                    names = r["attempted"]
                    attempts.append(dict(**key, source=source, parent=block["parent"], **{
                        **r, "alarm_first": r.get("alarm_first", r["first_pts"]),
                        "alarm_last": r.get("alarm_last", r["last_pts"]),
                        "attempted": "|".join(names),
                        "outcomes": "|".join(item["trials"][t]["decision"] for t in names),
                        "accepted": item["selected"] in names,
                        "rescanned": any("verification" in item["trials"][t] for t in names),
                    }))
            block = item.get("joint")
            if block:
                note = dict(**key, parent=block["parent"], mount=item["mount"])
                path = folder / (k + ".disagreement.csv")
                require(digest(path) == block["reread"], "changed third grid")
                rereads.extend(dict(**note, **r) for r in table(path))
                for r in block["units"]:
                    cap = r.get("capacity", {})
                    joint.append(dict(**note, **{h:v for h,v in r.items() if h!="capacity"},
                                      gap=cap.get("gap"), station_gap=cap.get("station_gap"),
                                      binding="|".join(dict.fromkeys(v["material"] for v in
                                              cap.get("station_binding", cap.get("binding", ()))))))
                if "grid" in block:
                    require(digest(path.with_suffix(".ice.npz")) == block["grid"], "changed displaced lattice")
                spot = block.get("footprint",{})
                if "review" in spot:
                    for field,ext in (("review",".footprint.csv"),("sites",".footprint.npz"),
                                      ("proposal",".proposal.csv")):
                        if field not in spot:
                            continue
                        artifact = path.with_suffix(ext)
                        require(digest(artifact)==spot[field],"changed footprint evidence")
                        if ext.endswith(".csv"):
                            footprint_rows.extend(dict(**note,stage=field,proposal_parent=spot["parent"],**r)
                                                  for r in table(artifact))
                shifts += block.get("identity_changed",0)
                if "legacy" in block:
                    address_file=path.with_suffix(".legacy.csv")
                    require(digest(address_file)==block["legacy"],"changed prior column support")
                    for r in table(address_file):
                        require(r["final"] and not(abs(float(r["initial"]))<float(r["limit"])<=abs(float(r["final"]))),
                                "regression on former ice column support")
                        old_ice.append(dict(**note,**r))
                revisit=item.get("rebundle")
                if revisit and (name,item["mount"]) not in seen_groups:
                    directory = root/"rebundle"/item["mount"]
                    require(digest(directory/"result.json")==revisit["sha256"],"changed mount retrial")
                    seen_groups.add((name,item["mount"]))
                    desc=read(directory/"result.json")
                    for attempt in desc["attempts"]:
                        if "record" not in attempt:
                            continue
                        file2=directory/(attempt["name"]+".json")
                        require(digest(file2)==attempt["record"] and digest(directory/(
                            "step.npz" if attempt["name"]=="joint_head" else "protected.npz"))==attempt["step_sha256"],
                            "changed cohort")
                        for shot in read(file2)["shots"]:
                            record=dict(programme=name,mount=item["mount"],attempt=attempt["name"],
                                        selection=desc["decision"],bound=attempt["linear_bound"])
                            remounts.append(dict(**record,**{h:v for h,v in shot.items() if h not in ("windows","direct")}))
                            for row in shot.get("direct",()):
                                target_checks.append(dict(**record,shot=shot["shot"],**row))
                if "ice" in block:
                    file = path.with_suffix(".ice.csv")
                    require(digest(file) == block["ice"] and block["ice_version"] == item["selected"],
                            "changed interleaved ice selection")
                    for r in table(file):
                        require(r["final"] and np.isfinite(float(r["final"])), "lost displaced reading")
                        require(not (abs(float(r["initial"])) < float(r["limit"]) <= abs(float(r["final"]))),
                                "new displaced ice alarm")
                        displaced.append(dict(**note, **r))
                for r in item.get("corroborated", {}).get("routes", ()):
                    domain = r["domains"][-1] if r["domains"] else {}
                    routes.append(dict(**note, route=r["route"], first_pts=r["first_pts"], last_pts=r["last_pts"],
                                       materials="|".join(r["materials"]), needed=r["needed"],
                                       shoulders="|".join(str(v["shoulder"]) for v in r["domains"]),
                                       shortfall=domain.get("shortfall"), station_gap=domain.get("capacity", {}).get("station_gap")))
            by_address = {}
            for r in table(folder / (k + suffix)):
                a = r["reason"], r["material"], r["pts"]
                require(a not in by_address, "duplicate supplemental reading")
                by_address[a] = r
                if r["final"]:
                    secondary[name, k, a[0], a[1], int(a[2])] = float(r["final"]), float(r["limit"])
                totals["readings"] += 1
                if not r["final"]:
                    totals["missing"] += 1
                above = bool(r["final"]) and abs(float(r["final"])) >= float(r["limit"])
                if above:
                    totals["above"] += 1
                    if abs(float(r["initial"])) < float(r["limit"]):
                        totals["new"] += 1
                if not r["primary"]:
                    totals["extra"] += 1
                    totals["extra_above"] += int(above)
                if above or not r["primary"] or not r["final"]:
                    recovered.append(dict(**key, **r, above=above, mount=item["mount"]))
            for r in missing[name, k]:
                s = by_address.get((r["reason"], r["material"], r["pts"]), {})
                v = s.get("final", "")
                status = ("branch" if s.get("branch") == "True" else "grid") if v else (
                    retry.get((r["material"], r["pts"]), "unavailable") if r["reason"] == "ring_contour"
                    else "unavailable"
                )
                counts[r["change"] + "/" + status] += 1
                holes.append(dict(**r, independent=v, status=status, above=abs(float(v)) >= float(r["limit"]) if v else ""))
    all_columns(dest / "supplement.csv", recovered)
    all_columns(dest / "rechecks.csv", holes)
    all_columns(dest / "units.csv", units)
    all_columns(dest / "local_attempts.csv", attempts)
    step = next(iter(jobs.values()))[0]["step"]
    primary = [row for w, info, *_ in jobs.values() for row in auto.issues(w, info["shots"])]
    work = secondary_workload(dest, primary, recovered, step)
    from .ptz_dual_grid import score, runs, union
    all_columns(dest / "third_grid.csv", rereads)
    all_columns(dest / "joint_windows.csv", joint)
    all_columns(dest / "large_routes.csv", routes)
    all_columns(dest / "displaced_ice.csv", displaced)
    all_columns(dest/"footprints.csv",footprint_rows)
    all_columns(dest/"rebundle.csv",remounts)
    all_columns(dest/"rebundle_targets.csv",target_checks)
    all_columns(dest/"former_ice.csv",old_ice)
    new_windows = list(runs(displaced, step))
    all_columns(dest / "displaced_windows.csv", new_windows)
    original = score(fixed, secondary, step)
    preserved = list(runs(old_ice,step))
    old_values = dict(secondary)
    for r in old_ice:
        old_values[r["programme"],r["shot"],r["reason"],r["material"],int(r["pts"])] = float(r["final"]),float(r["limit"])
    earlier = score(fixed,old_values,step)
    all_columns(dest/"former_dual.csv",earlier)
    all_columns(dest/"former_windows.csv",preserved)
    work.update(changed_admission=shifts,former_readings=len(old_ice),former_windows=len(preserved),
                former_dual=sum(r["dual"] for r in earlier),recalibrations=len(seen_groups))
    for r in displaced:
        secondary[r["programme"],r["shot"],r["reason"],r["material"],int(r["pts"])] = float(r["final"]),float(r["limit"])
    both = score(fixed, secondary, step)
    direct = [r for r in primary if r["evidence"] == "measured" and r["level"] == "check"]
    expanded = auto.review_queue(direct + union(recovered, step)[1] + new_windows, step)
    all_columns(dest / "combined_visits.csv", expanded)
    full = auto.review_queue(direct + union(recovered, step)[1] + new_windows + preserved, step)
    all_columns(dest / "both_policies.csv", full)
    work.update(all_visits=len(full), all_pts=sum(1+(r["last_pts"]-r["first_pts"])//step for r in full))
    work.update(dual_original=sum(r["dual"] for r in original),
                ice_readings=len(displaced), ice_windows=len(new_windows), combined=len(expanded),
                combined_pts=sum(1+(int(r["last_pts"])-int(r["first_pts"]))//step for r in expanded),
                reread=dict(Counter(r["state"] for r in rereads)), routes=dict(Counter(r["route"] for r in routes)))
    all_columns(dest / "dual_repairs.csv", both)
    work.update(legacy_expanded=len(table(dest / "legacy_expanded_visits.csv")),
                dual_complete=sum(r["dual"] for r in both),
                dual_eligible=sum(not r["grid_missing"] for r in both))
    return dict(totals=dict(totals), grids=dict(rings), decisions=dict(decisions), workload=work,
                comparison=dict(counts), units=dict(Counter(r["outcome"] for r in units)),
                passed=bool(totals["shots"] and not any(totals[s] for s in ("unavailable", "missing", "new", "extra_above"))))



def secondary_workload(dest, primary, readings, step):
    """Count additional direct review visits without changing the original denominator."""
    from . import ptz_batch as batch
    from .ptz_protection import all_columns

    from .ptz_dual_grid import union

    legacy, extra = union(readings, step)
    primary_visits = batch.problem_workload(primary, step)[0]["direct_visits"]
    direct = [r for r in primary if r["evidence"] == "measured" and r["level"] == "check"]
    visits = auto.review_queue(direct + extra, step)
    all_columns(dest / "legacy_expanded_visits.csv", auto.review_queue(direct + legacy, step))
    all_columns(dest / "supplement_windows.csv", extra)
    all_columns(dest / "supplement_priority.csv", batch.group_issues(extra, step))
    all_columns(dest / "expanded_visits.csv", visits)
    return dict(primary=primary_visits, supplemental_windows=len(extra), expanded=len(visits),
                expanded_pts=sum(1+(r["last_pts"]-r["first_pts"])//step for r in visits))


def repeat_window(row, primary, secondary, fresh, step):
    """Preserve both ledgers. A fresh footprint cannot excuse a missing or failed fixed read."""
    h, label = row["reason"], row["material"]
    trace = []
    for tick in range(int(row["first_pts"]), int(row["last_pts"])+1, step):
        addr = h, label, tick
        x, limit = primary[addr]
        y, previous_limit = secondary.get(addr, (None, limit))
        z, repeat_limit = fresh.get(addr, (None, limit))
        require(previous_limit == repeat_limit == limit, "changed repeat threshold")
        valid = all(v is not None and np.isfinite(v) and abs(v) < limit for v in (x, y, z))
        trace.append(dict(programme=row["programme"], shot=row["shot"], reason=h, material=label,
                          first_pts=row["first_pts"], last_pts=row["last_pts"], pts=tick, limit=limit,
                          primary=x, fixed=y, redetected=z, stable=valid))
    live = [r["redetected"] for r in trace if r["redetected"] is not None and np.isfinite(r["redetected"])]
    stable = bool(trace and all(r["stable"] for r in trace))
    require(not stable or row["dual"] in ("True", True), "inconsistent secondary scores")
    return dict(row, repeat_count=len(live), repeat_missing=len(trace)-len(live),
                repeat_peak=max(map(abs,live),default=None),
                repeat_above=sum(abs(x) >= trace[0]["limit"] for x in live), stable=stable), trace


def repeat_grid(dest, jobs, dual_rows):
    """Build new stations from the winning camera for every completed primary rail or ice window."""
    from . import ptz_batch as batch, ptz_dual_grid as dual
    from .ptz_protection import all_columns
    from ..session import ptz_joint_repair as joint

    selected = defaultdict(list)
    for row in dual_rows:
        if row["status"] == "resolved" and row["reason"] in ("rail_offset", "ice_offset"):
            selected[row["programme"], row["shot"]].append(row)
    if (dest/"grid_replay.csv").is_file():
        for row in table(dest/"grid_replay.csv"):
            if row["reason"] in ("rail_offset","ice_offset"):
                selected[row["programme"],row["shot"]].append(dict(row, history=True))
    summary, ticks, history = [], [], []
    for (name,k), requests in selected.items():
        w, info, *_ = jobs[name]
        item = info["shots"][k]
        root = w["out"] / "automatic"
        folder = root / item["selected"]
        require(digest(folder / (k+".npz")) == item["final"]["camera"], "changed repeat camera")
        f = auto.field(w)
        f.core.motion_projection_threads = 1
        a, _, cam = replay.packet(dict(w,solution=folder),k)
        primary = batch.raw_values(root,k,item["selected"],item["final"],w["print_groups"]["alarm_px"])
        secondary = {}
        saved = item["supplement"]
        sources = [(auto.candidate_policy.selection_suffix(item["selected"]), saved["selected"])]
        if item.get("joint",{}).get("ice"):
            sources.append((".disagreement.ice.csv",item["joint"]["ice"]))
        for suffix, sha in sources:
            file = root / "supplement" / (k+suffix)
            require(digest(file) == sha, "changed repeat evidence")
            for r in table(file):
                if r["final"] and r.get("branch") != "True":
                    secondary[r["reason"], r["material"], int(r["pts"])] = float(r["final"]), float(r["limit"])
        fresh = {}
        if any(r["reason"] == "ice_offset" for r in requests):
            q = replay.arrays(folder/(k+".pixels.npz"))
            grid = dual.offset_strips(w,f,cam,q)
            if grid is not None:
                fresh.update(dual.ice_values(f,cam,grid,joint.physical_columns(f,a,grid)))
        spans = [r for r in requests if r["reason"] == "rail_offset"]
        if spans:
            ids = np.concatenate([np.flatnonzero((cam.pts>=int(r["first_pts"])) &
                                                 (cam.pts<=int(r["last_pts"]))) for r in spans])
            grid = dual.native_rails(w, f, cam, ids)
            fresh.update(auto.candidate_policy.replay_supplement(w, f, cam, dual.valid_rails(grid)))
        for r in requests:
            if r.get("history"):
                for tick in range(int(r["first_pts"]),int(r["last_pts"])+1,w["step"]):
                    key = r["reason"], r["material"], tick
                    x, y, z = [v.get(key, (None,))[0] for v in (primary,secondary,fresh)]
                    history.append(dict(programme=name,shot=k,material=r["material"],pts=tick,
                                        first_pts=r["first_pts"],last_pts=r["last_pts"],
                                        primary=x,fixed=y,redetected=z,
                                        reason=r["reason"],above=z is not None and abs(z)>=4.))
                continue
            final, trace = repeat_window(r,primary,secondary,fresh,w["step"])
            summary.append(final)
            ticks.extend(trace)
    all_columns(dest/"repeat_windows.csv",summary)
    all_columns(dest/"repeat_grid.csv",ticks)
    all_columns(dest/"repeat_omissions.csv",history)
    unresolved = [r for r in ticks+history if r["redetected"] is None or not np.isfinite(r["redetected"]) or
                  abs(r["redetected"]) >= r.get("limit",4.)]
    all_columns(dest/"repeat_pending.csv",unresolved)
    result = dict(windows=len(summary), readings=len(ticks), stable=sum(r["stable"] for r in summary),
                  historical=len(history), pending=len(unresolved),
                  missing=sum(r["repeat_missing"] for r in summary), code=digest(Path(__file__)),
                  trace_sha256=digest(dest/"repeat_grid.csv"), windows_sha256=digest(dest/"repeat_windows.csv"))
    save_json(dest/"repeat_grid.json",result)
    return result



def assess_sampling(row, values, step):
    """Measure the additional grids separately. Never turn a previous failure into a pass."""
    h, name = row["reason"], row["material"]
    require(h in ("rail_offset", "ice_offset"), "unsupported sampling test")
    first, last = int(row["first_pts"]), int(row["last_pts"])
    require(first <= last and (last-first) % step == 0, "sampling window clock")
    phases = ("ice_15", "ice_45") if h == "ice_offset" else ("rail_37",)
    key = {k: row[k] for k in ("programme", "shot", "reason", "material", "first_pts", "last_pts")}
    detail = []
    for tick in range(first, last+1, step):
        for phase in phases:
            x, limit = values.get(phase, {}).get((h, name, tick), (None, 4.))
            require(limit == 4., "sampling threshold differs from primary")
            if x is not None and not np.isfinite(x):
                x = None
            detail.append(dict(**key, pts=tick, phase=phase, value=x, limit=limit,
                               missing=x is None, above=x is not None and abs(x) >= limit))
    bad = sum(bool(r["above"]) for r in detail)
    missing = sum(r["missing"] for r in detail)
    stable = row["stable"] in (True, "True")
    return dict(**key, repeated=stable, expected=len(detail), missing=missing, above=bad,
                peak=max((abs(r["value"]) for r in detail if not r["missing"]), default=None),
                robust=stable and not (bad or missing)), detail


def sampling_audit(dest, jobs, windows):
    """Read the same intervals at interstitial ice columns and on the third board lattice."""
    from . import ptz_dual_grid as dual
    from .ptz_protection import all_columns
    from ..session import ptz_joint_repair as joint

    selected = defaultdict(list)
    for row in windows:
        selected[row["programme"], row["shot"]].append(row)
    summaries, ticks = [], []
    for (name, k), group in selected.items():
        w, info, *_ = jobs[name]
        item = info["shots"][k]
        folder = w["out"] / "automatic" / item["selected"]
        require(digest(folder / (k + ".npz")) == item["final"]["camera"] and
                digest(folder / (k + ".pixels.npz")) == item["final"]["ledger"], "sampling source changed")
        f = auto.field(w)
        f.core.motion_projection_threads = 1
        a, _, c = replay.packet(dict(w, solution=folder), k)
        values = {}
        if any(r["reason"] == "ice_offset" for r in group):
            # Keep surrounding exposures for the original time consensus and all
            # neighbouring branches for the original competition/duplicate test.
            q = replay.arrays(folder / (k + ".pixels.npz"))
            for shift in (15, 45):
                grid = dual.offset_strips(w, f, c, q, shift=shift)
                if grid is not None:
                    columns = joint.physical_columns(f, a, grid)
                    values["ice_" + str(shift)] = dual.ice_values(f, c, grid, columns)
        spans = [r for r in group if r["reason"] == "rail_offset"]
        if spans:
            ids = np.concatenate([np.flatnonzero((c.pts >= int(r["first_pts"])) &
                                                  (c.pts <= int(r["last_pts"]))) for r in spans])
            grid = dual.native_rails(w, f, c, ids, spacing=.051, cell=37)
            if grid is not None:
                values["rail_37"] = auto.candidate_policy.replay_supplement(w, f, c, dual.valid_rails(grid))
        for row in group:
            score, details = assess_sampling(row, values, w["step"])
            summaries.append(score)
            ticks.extend(details)
    dest.mkdir(exist_ok=True, parents=True)
    all_columns(dest / "sampling_windows.csv", summaries)
    all_columns(dest / "sampling_ticks.csv", ticks)
    result = dict(windows=len(summaries), repeated=sum(r["repeated"] for r in summaries),
                  robust=sum(r["robust"] for r in summaries), samples=len(ticks),
                  missing=sum(r["missing"] for r in summaries), above=sum(r["above"] for r in summaries),
                  code=digest(Path(__file__)), grid=digest(Path(dual.__file__)),
                  windows_sha256=digest(dest / "sampling_windows.csv"),
                  ticks_sha256=digest(dest / "sampling_ticks.csv"))
    save_json(dest / "sampling.json", result)
    return result
