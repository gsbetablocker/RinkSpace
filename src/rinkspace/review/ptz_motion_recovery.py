"""Compare camera repairs at the same surveyed stations and on native source frames."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d

from . import ptz_print_validation as checks, ptz_print_results as extra
from . import ptz_replay as replay, ptz_pixels as pixels, ptz_reconstruction as overlay
from .ptz_audit import save_json
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file
from .. import ptz_storage
from ..session import ptz_motion_recovery as fit, ptz_autofit as auto, ptz_print_repair as ink
from ..session.ptz_experiment import save_arrays


def matching(left, right):
    """Check two-exposure displacement by exhaustive translation, without any camera prior."""
    first, valid = left
    second, mask = right
    xys = cv2.goodFeaturesToTrack(first, 85, 0.001, 23, mask=valid, blockSize=9)
    if xys is None:
        return []
    result = []
    r = 13
    for x, y in xys[:, 0].astype(int):
        patch = first[y - r : y + r + 1, x - r : x + r + 1]
        if patch.std() < 4.0:
            continue
        l, h = max(0, x - 129), min(960, x + 130)
        u, v = max(0, y - 61), min(540, y + 62)
        scores = cv2.matchTemplate(second[u:v, l:h], patch, cv2.TM_CCOEFF_NORMED)
        scores[mask[u + r : v - r, l + r : h - r] == 0] = -1.0
        _, peak, _, (ix, iy) = cv2.minMaxLoc(scores)
        if peak < 0.82 or not (0 < ix < scores.shape[1] - 1 and 0 < iy < scores.shape[0] - 1):
            continue

        def offset(a, b, c):
            return float(np.clip(0.5 * (c - a) / max(1.0e-6, 2 * b - a - c), -0.5, 0.5))

        dx = offset(*scores[iy, ix - 1 : ix + 2])
        dy = offset(*scores[iy - 1 : iy + 2, ix])
        scores[max(iy - 6, 0) : iy + 7, max(ix - 6, 0) : ix + 7] = -1.0
        if peak - scores.max() < 0.065:
            continue
        result.append((x, y, l + r + ix + dx, u + r + iy + dy))
        if len(result) >= 24:
            break
    if len(result) < 4:
        return []
    p = np.array(result) * 2 + 0.5
    _, ok = cv2.estimateAffinePartial2D(p[:, :2].copy(), p[:, 2:].copy(), ransacReprojThreshold=3.5)
    return p[ok[:, 0] > 0] if ok is not None and ok.sum() >= 4 else []


def check_pairs(w, c, active):
    boxes, stamp = pixels.people(w, c.pts)
    require(np.array_equal(stamp, c.pts), "unavailable native masks")
    lo, hi = np.flatnonzero(active)[[0, -1]]
    lo = max(0, lo - 2)
    buf, records = [], []
    for offset, planes, gate in frames(w, c.pts[lo : hi + 3]):
        i = offset + lo
        buf.append(fit.background(planes[0], boxes[i], w["hud"] + ([gate["xy_bounds"]] if gate else [])))
        if len(buf) > 2:
            records.extend([i - 2, *p] for p in matching(buf.pop(0), buf[-1]))
    return np.asarray(records, float).reshape(-1, 5)


def errors(f, c, observations):
    ix = observations[:, 0].astype(int)
    uv = observations[:, 1:3]
    if not len(ix):
        return np.empty(0)
    pose = c.pose(f.core, c.time[ix] + c.rig[37] * (uv[:, 1] / 1079.0 - 0.5))
    xyz = fit.nav.navigation_xyz(f.board, pose, uv)
    proj = c.project(f.core, ix + 2, xyz)
    require(not proj["status"].any(), "invalid second exposure")
    return np.linalg.norm(proj["uv"] - observations[:, 3:5], axis=1)


def paired_check(c, f, trial, obs):
    if not len(obs):
        return dict(pairs=0)
    before = errors(f, c, obs)
    after = errors(f, trial, obs)
    ix = obs[:, 0].astype(int)
    medians = [replay.medians(ix, y, len(c.pts) - 2)[0] for y in (before, after)]
    return dict(
        pairs=len(obs),
        intervals=len(np.unique(ix)),
        max_before=float(np.nanmax(medians[0])),
        max_after=float(np.nanmax(medians[1])),
        rms_before=float(np.sqrt(np.nanmean(medians[0] ** 2))),
        rms_after=float(np.sqrt(np.nanmean(medians[1] ** 2))),
    )


def compare_event(w, k, f, c, a, z, grid, words, folder, event, num):
    variants = sorted(
        [r for r in event["trials"] if r["verdict"] == "ok"], key=lambda x: (x["bad_after"], x["rms_after"])
    )
    if not variants:
        return None
    original = ink.addresses(w, words, c.pts)
    b = fit.model.chart(c, fine=True)[0]
    used = None
    for row in variants:
        file = folder / row["file"]
        require(digest(file) == row["sha256"], "modified PTZ candidate")
        update = replay.arrays(file)
        active = maximum_filter1d(update["active"], 5)
        if used is None:
            used = active
            tests = check_pairs(w, c, active)
            save_arrays(folder / f"two_step_{num}.npz", pairs=tests, pts=c.pts)
            prior = checks.picture(w, k, f, c, active)
            take = active[grid["frame"]]
            selected = {key: grid[key][take] for key in ("frame", "col", "station", "pid") if key in grid}
            if take.any():
                selected.update(labels=grid["labels"], stripes=grid["stripes"])
            before = extra.witnesses(w, k, f, c, a, z, active, selected)
        require(np.array_equal(active, used) and b.dt == update["dt"], "inconsistent trial scope")
        cam = replace(b, ctrl=b.ctrl + update["delta"])
        row["independent"] = other = paired_check(c, f, cam, tests)
        if not other["pairs"]:
            row["reject"] = "independent_motion_missing"
            continue
        if (
            other["rms_after"] > other["rms_before"] + 0.015
            or other["max_after"] > other["max_before"] + 0.25
        ):
            row["reject"] = "two_frame_motion"
            continue
        current = checks.picture(w, k, f, cam, active)
        risks = list(checks.risks(prior, current))
        rows, sub = fit.corrected_packet(f, a, cam, z["station"], active)
        changed = dict(z, ctrl=cam.ctrl, dt=cam.dt)
        for key in ("duv", "normal", "err"):
            changed[key] = z[key].copy()
            changed[key][rows] = sub[key]
        next_values = extra.witnesses(w, k, f, cam, a, changed, active, selected)
        risks.extend(checks.risks(before, next_values))
        reread = checks.measure_words(w, k, cam, words, active)
        _, problems = checks.print_changes(original, ink.addresses(w, reread, c.pts))
        risks.extend(problems)
        row.update(pixel_checks=len(prior), extra_checks=len(before), risks=risks)
        if risks:
            row["reject"] = "source_regression"
            continue
        if auto.material_guard(a, z["err"], changed["err"], c.pts):
            row["reject"] = "material_regression"
            continue
        for suffix, old, new in (("native", prior, current), ("extra", before, next_values)):
            values = [
                dict(
                    reason=h, material=m, pts=p, before=y[0], limit=y[1], after=new.get((h, m, p), (None,))[0]
                )
                for (h, m, p), y in old.items()
            ]
            if values:
                csv_file(folder / f"{suffix}_{num}.csv", values)
        event["chosen"] = row["file"]
        return active, update["delta"]
    return None


def verify(w, k, item, dest):
    cv2.setNumThreads(1)
    folder = dest / "evidence" / k
    c, a, z, signature = fit.inputs(w, k, item)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    report = read(folder / "proposals.json")
    require(
        report["shot"] == k
        and report["source"] == signature["camera"]
        and report["tracks"] == digest(folder / "tracks.npz")
        and report["solver"] == digest(Path(fit.__file__)),
        "changed recovery inputs",
    )
    tr = replay.arrays(folder / "tracks.npz")
    require(all(str(tr[key]) == value for key, value in signature.items()), "different track source")
    source = w["out"] / "automatic" / item["selected"]
    ledger = source / (k + ".pixels.npz")
    require(digest(ledger) == item["final"]["ledger"], "changed source pixels")
    grid = replay.arrays(ledger)
    words = grid["words"][grid["words"]["status"] == "ok"]
    active = np.zeros(len(c.pts), bool)
    selected = fit.model.chart(c, fine=True)[0]
    for num, event in enumerate(report["events"]):
        change = compare_event(w, k, f, c, a, z, grid, words, folder, event, num)
        if change:
            use, delta = change
            require(not (active & use).any(), "overlapping correction")
            active |= use
            selected = replace(selected, ctrl=selected.ctrl + delta)
    file = dest / "solution" / (k + ".npz")
    if active.any():
        material = fit.station_replay(f, a, selected, z["station"])
        changed = dict(
            z,
            **material,
            ctrl=selected.ctrl,
            dt=selected.dt,
            first=selected.first,
            parent_sha256=signature["camera"],
            refit_pts=c.pts[active],
        )
        off = ~active[a["frame"]]
        require(
            np.allclose(material["duv"][off], z["duv"][off], atol=1.0e-7, rtol=0.0),
            "unintended change outside window",
        )
        full = checks.ink.scan(w, k, selected)
        _, bad = checks.print_changes(
            ink.addresses(w, words, c.pts), ink.addresses(w, full[full["status"] == "ok"], c.pts)
        )
        require(
            not bad and not auto.material_guard(a, z["err"], material["err"], c.pts),
            "regression after assembling the shot",
        )
        save_arrays(file, **changed)
    else:
        selected = c
        changed = z
        ptz_storage.link_or_copy(source / (k + ".npz"), file, replace=True, verify=True)
        require(digest(file) == signature["camera"], "changed inactive shot")
    replay.reproject(f, a, selected, changed)
    cost = extra.projection_cost(z["err"], changed["err"])
    require(
        cost["good_sse_after"] <= cost["good_sse_before"] + 0.00001
        and np.sum(changed["err"] ** 2) <= np.sum(z["err"] ** 2) + 0.00001,
        "projection RMS worsened",
    )
    model = pixels.model_samples(selected, f)
    times = c.time[:-1, None] + np.diff(c.time)[:, None] * np.array([0.25, 0.5, 0.75])
    require(
        not model["invalid"].any() and not selected.pose(f.core, times.ravel())["status"].any(),
        "invalid native or intermediate pose",
    )
    i, p = fit.consensus(tr)
    m, n = fit.flow_summary(f, c, i, p)
    follow, n2 = fit.flow_summary(f, selected, i, p)
    require(np.array_equal(n, n2), "changed motion support")
    measured = n >= 12
    original = replay.motion(w, k, selected, f)
    # Preserve the original tracker, including static graphic matches, separately.
    save_arrays(
        folder / "replay.npz",
        pts=c.pts,
        old=tr["old_flow"],
        old_n=tr["old_n"],
        replay=original["flow_median"],
        fresh=m,
        fresh_n=n,
        corrected=follow,
        active=active,
        reversal=original["reversal_alarm"],
        midpoint=model["midpoint_px"],
    )
    v = dict(
        shot=k,
        frames=len(c.pts),
        intervals=len(c.pts) - 1,
        observations=len(a["frame"]),
        adjusted=int(active.sum()),
        windows=sum("chosen" in r for r in report["events"]),
        surveyed=int(measured.sum()),
        alarm_before=int(np.sum(m[measured] >= 1.5)),
        alarm_after=int(np.sum(follow[measured] >= 1.5)),
        severe_before=int(np.sum(m[measured] >= 3)),
        severe_after=int(np.sum(follow[measured] >= 3)),
        new_motion=int(np.sum((m < 1.5) & (follow >= 1.5) & measured)),
        maximum_before=float(m[measured].max(initial=0.0)),
        maximum_after=float(follow[measured].max(initial=0.0)),
        sse_before=float((z["err"] ** 2).sum()),
        sse_after=float((changed["err"] ** 2).sum()),
        camera=digest(file),
        **cost,
    )
    report["summary"] = v
    save_json(folder / "verified.json", report)
    return v


def assemble(w, info, dest):
    shots = []
    pack = replay.arrays(w["out"] / "export/camera.npz")
    require(
        str(pack["geometry_sha256"]) == w["field"]
        and str(pack["source_sha256"]) == w["source_sha256"]
        and np.array_equal(pack["native_time_base"], w["tb"]),
        "changed programme",
    )
    for k, item in info["shots"].items():
        result = read(dest / "evidence" / k / "verified.json")
        shot = result["summary"]
        path = dest / "solution" / (k + ".npz")
        require(
            shot["camera"] == digest(path) and result["source"] == item["final"]["camera"],
            "invalid motion replay",
        )
        with np.load(path) as z:
            for src, field in (("rig", "rig"), ("time", "times"), ("pts", "pts")):
                require(
                    np.array_equal(pack[k + "_" + field], z[src]), "changed clock or physical installation"
                )
            for src, field in (("ctrl", "controls"), ("first", "first"), ("dt", "dt")):
                pack[k + "_" + field] = z[src]
        shots.append(shot)
    require(set(pack["shot_ids"]) == set(w["shots"]), "partial solution")
    (dest / "export").mkdir(exist_ok=True)
    file = dest / "export" / "camera.npz"
    save_arrays(file, **pack)
    with np.load(file) as saved:
        require(
            all(
                (
                    np.array_equal(saved[key], value, equal_nan=True)
                    if saved[key].dtype.kind == "f"
                    else np.array_equal(saved[key], value)
                )
                for key, value in pack.items()
            ),
            "camera export mismatch",
        )
    csv_file(dest / "shots.csv", shots)
    total = {
        key: sum(r[key] for r in shots)
        for key in shots[0]
        if key not in ("shot", "camera", "maximum_before", "maximum_after", "worst_increase")
    }
    for key in ("maximum_before", "maximum_after", "worst_increase"):
        total[key] = max(row[key] for row in shots)
    save_json(
        dest / "summary.json",
        dict(
            programme=info["programme"],
            totals=total,
            baseline=info["camera"],
            camera=digest(file),
            field=w["field"],
            source=w["source_sha256"],
            held_out=0,
            shots=len(shots),
            changed=[r["shot"] for r in shots if r["adjusted"]],
            solver=digest(Path(fit.__file__)),
            validation=digest(Path(__file__)),
        ),
    )
    print(info["programme"], total, flush=True)


def run(args):
    w, info, dest = fit.prepare(args)
    require(not args.shot, "verify complete programmes")
    (dest / "solution").mkdir(exist_ok=True, parents=True)
    if args.stage == "motion-video":
        return video(w, info, dest, args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(verify, w, k, item, dest) for k, item in info["shots"].items()]
        for task in as_completed(tasks):
            v = task.result()
            print(v["shot"], v["adjusted"], v["severe_before"], v["severe_after"], flush=True)
    assemble(w, info, dest)
    return 0


def movie_part(w, k, root):
    cv2.setNumThreads(1)
    folder = root / "evidence" / k
    name = root / "review" / (k + "_overlay.mp4")
    proof = folder / "movie.json"
    cam_path = root / "solution" / (k + ".npz")
    camera = digest(cam_path)
    require(read(folder / "verified.json")["summary"]["camera"] == camera, "unverified overlay")
    signature = dict(camera=camera, renderer=digest(Path(overlay.__file__)), source=w["source_sha256"])
    if name.exists() and proof.exists() and read(proof) == dict(signature, sha256=digest(name)):
        return name
    a, seed, c = replay.packet(w, k)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    result, _, _ = replay.check(w, k, probe=(a, seed, c, f))
    measured = replay.arrays(folder / "replay.npz")
    use = measured["fresh_n"] >= 12
    require(np.array_equal(c.pts, measured["pts"]), "video readout clock")
    # The fresh flow replaces old navigation pairs only where it has support.
    for field, from_read in (("flow_median", "corrected"), ("flow_n", "fresh_n")):
        result[field][use] = measured[from_read][use]
    keys = ("camera_sha256", "pts", "count", "layers", "p95", "ratio", "fx", "mid", "flow_n", "flow_median")
    save_arrays(root / "review" / (k + ".npz"), **{key: result[key] for key in keys}, fresh=use)
    path = overlay.encode_shot(w, k)
    save_json(proof, dict(signature, sha256=digest(path)))
    return path


def video(w, info, dest, args):
    meta = read(dest / "summary.json")
    require(
        meta["baseline"] == info["camera"] and meta["camera"] == digest(dest / "export/camera.npz"),
        "unverified projection selection",
    )
    job = dict(w, solution=dest / "solution", review_dir=dest / "review", omit_centre=True)
    job["review_dir"].mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as pool:
        tasks = {
            k: pool.submit(movie_part, job, k, dest)
            for k in sorted(w["shots"], key=lambda k: -len(w["shots"][k]["pts"]))
        }
        files = [tasks[k].result() for k in w["shots"]]
    overlay.join_video(job, files)
    return 0
