"""Cross-check a full, frozen programme against fresh native pixel measurements."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..session import ptz_autofit as auto, ptz_joint_repair as joint
from . import ptz_batch as batch, ptz_dual_grid as dual, ptz_replay as replay, ptz_ring_audit
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_comparison import replace_camera
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_ring_model import float_rows, subset
from .ptz_ring_replay import exposure_set, span, supported_windows, visits


def paired_windows(rows, step):
    """Require both grids to persist on exactly the same signed addresses."""
    keep = []
    for row in rows:
        x, y = row["first"], row["second"]
        if x is None or y is None or not np.isfinite([x, y]).all():
            continue
        if abs(x) >= row["limit"] and np.sign(x)*y >= row["limit"]:
            keep.append(dict(row, final=x))
    for window in dual.runs(keep, step):
        yield dict(window, metric="dual_"+window["reason"])


def grid_measurements(w, f, k, item):
    root = w["out"] / "automatic" / item["selected"]
    cam = replace_camera(root/(k+".npz"))
    before = batch.raw_values(root.parent, k, item["selected"], item["final"],
                              (w.get("print_groups") or {}).get("alarm_px", 4.))
    grids = [{}, {}]
    for values, spacing, cell in zip(grids, (.089, .051), (53, 37)):
        g = dual.native_rails(w, f, cam, np.arange(len(cam.pts)), spacing=spacing, cell=cell)
        values.update(auto.candidate_policy.replay_supplement(w, f, cam, dual.valid_rails(g)))
    pixels = replay.arrays(root/(k+".pixels.npz"))
    raw = replay.arrays(w["out"]/(k+"_final_data.npz"))
    for values, shift in zip(grids, (15, 45)):
        g = dual.offset_strips(w, f, cam, pixels, shift=shift)
        if g is not None:
            values.update(dual.ice_values(f, cam, g, joint.physical_columns(f, raw, g)))
    keep = raw["keep"]
    require(len(keep) == item["final"]["observations"] and keep.all() and (raw["weight"] > 0).all()
            and np.array_equal(raw["pts"], cam.pts[raw["frame"]])
            and str(raw["source_sha256"]) == w["source_sha256"]
            and str(raw["field_sha256"]) == w["field"], "observation packet mismatch "+k)
    counts = np.bincount(raw["frame"], minlength=len(cam.pts))
    values = []
    for key in sorted(grids[0].keys() | grids[1].keys() | {
            key for key in before if key[0] in ("rail_offset", "ice_offset")}):
        reason, label, t = key
        limit, = {grid[key][1] for grid in (*grids, before) if key in grid}
        values.append(dict(programme=w["scope"]["programme_id"], shot=k, mount=item["mount"],
                           pts=t, reason=reason, material=label, limit=limit,
                           first=grids[0].get(key, (None,))[0], second=grids[1].get(key, (None,))[0],
                           primary=before.get(key, (None,))[0]))
    ledger = table(root/(k+".exposures.csv"))
    for row, count in zip(ledger, counts, strict=True):
        row["observations"] = int(count)
    print(k, len(values), "grid addresses", flush=True)
    return ledger, values


def annotate(windows, direct, states, step):
    """Separate coverage by the same signal, a different warning and no direct alert."""
    checked = {(r["shot"], r["reason"], r["material"], t)
               for r in direct for t in span(r, step)}
    covered = exposure_set(direct, step)
    summary = {}
    for r in windows:
        ticks = exposure_set([r], step)
        r["same"] = sum((k, r["reason"], r["material"], t) in checked for _, k, t in ticks)
        r["covered"] = len(covered & ticks)
        r["outside"] = len(ticks - covered)
        r["clear_outside"] = sum(states[t]["status"] == "clear" for t in ticks - covered)
        for t in ticks:
            states[t][r["metric"]] = True
    for (name,), part in subset(windows, "metric").items():
        ticks = exposure_set(part, step)
        summary[name] = dict(windows=len(part), addresses=sum(r["exposures"] for r in part),
                             same=sum(r["same"] for r in part), **visits(ticks, step),
                             outside=visits(ticks - covered, step),
                             status_outside=Counter(states[t]["status"] for t in ticks - covered))
    # Width alone has triggered historical negative controls. Keep it out of this union.
    strict = exposure_set([r for r in windows if r["metric"] != "width"], step)
    extra = strict - covered
    for t, state in states.items():
        state.update(direct=t in covered, additional=t in extra)
    return dict(groups=summary, repeated=visits(strict, step), additional=visits(strict-covered, step),
                status_outside=Counter(states[t]["status"] for t in strict-covered))


def transitions(states, before, after, repairs, grid, step):
    """Distinguish dropped direct warnings, frame status and paired measurement recovery."""
    prior = exposure_set([r for r in before if r["level"] == "check" and r["evidence"] == "measured"], step)
    current = exposure_set(after, step)
    require(prior | current <= states.keys(), "warning outside source clocks")
    lost = prior - current
    for t, row in states.items():
        row.update(initial_direct=t in prior, left_direct=t in lost)
    look = {(r["shot"], r["reason"], r["material"], r["pts"]): r for r in grid}
    tally = Counter()
    for r in repairs:
        if r["status"] != "resolved" or r["reason"] not in ("rail_offset", "ice_offset"):
            continue
        missing, peaks = 0, []
        for t in span(r, step):
            readout = look.get((r["shot"], r["reason"], r["material"], t))
            if readout is None or any(readout[k] is None or not np.isfinite(readout[k])
                                      for k in ("first", "second")):
                missing += 1
                continue
            peaks.append(max(abs(readout[k]) for k in ("first", "second")))
        require(len(peaks)+missing == int(r["exposures"]), "repair interval length")
        excess = sum(x >= 4. for x in peaks)
        verdict = "missing" if missing else "over" if excess else "supported"
        r.update(grid_verdict=verdict, grid_missing=missing, grid_excess=excess,
                 grid_peak=max(peaks, default=None))
        tally[verdict] += 1
    return dict(left_direct=visits(lost, step), entered_direct=visits(current-prior, step),
                left_status=Counter(states[t]["status"] for t in lost),
                additional_after_exit=sum(states[t]["additional"] for t in lost),
                resolved_rail_ice=tally)


# Localize a patch in the neighbouring *image*. The expected displacement
# is only computed after the forward/backward pixel test.
def track_patch(a, b, x, y):
    rx, ry = 39, 30
    left, right = max(x-rx-230, 0), min(x+rx+231, b.shape[1])
    top, bottom = max(y-ry-96, 0), min(y+ry+97, b.shape[0])
    patch = a[y-ry:y+ry+1, x-rx:x+rx+1]
    if patch.shape != (61, 79) or patch.std() < 10.:
        return None
    scores = cv2.matchTemplate(b[top:bottom, left:right], patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(scores)
    if peak < .85 or u < 1 or v < 1 or v+1 >= len(scores) or u+1 >= scores.shape[1]:
        return None

    def refine(lo, mid, hi):
        d = lo - 2*mid + hi
        return .5*(lo-hi)/d if d < 0 else 0.

    dx = refine(*scores[v, u-1:u+2])
    dy = refine(*scores[v-1:v+2, u])
    return np.array([left+rx+u+dx, top+ry+v+dy]), peak


def ad_sites(c, f, i, ads, a, hide):
    """One textured reference per horizontal cell, with no predicted motion filter."""
    if not len(ads):
        return []
    pose = c.pose(f.core, c.time[i])
    xyz = (ads-pose["centre"]) @ pose["rotation"][0].T
    ii = np.flatnonzero((xyz[:, 2] > 0) & (abs(xyz[:, 0])*pose["fx"][0] < 1150*xyz[:, 2])
                        & (abs(xyz[:, 1])*pose["fy"][0] < 730*xyz[:, 2]))
    if not len(ii):
        return []
    proj = c.project(f.core, np.full(len(ii), i), ads[ii])
    u, v = proj["uv"].T
    ok = (proj["status"] == 0) & (u >= 44) & (u < 1876) & (v >= 35) & (v < 1045)
    for x0, y0, x1, y1 in hide:
        ok &= (u < x0-44) | (u > x1+44) | (v < y0-35) | (v > y1+35)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    x, y = np.rint(proj["uv"][idx]).astype(int).T
    # Dense path vertices must not overweight a single letter. Rank texture
    # only on the current frame and take spatially disjoint patches.
    thumb = a[y[:, None, None]+np.arange(-28, 29, 7)[None, :, None],
              x[:, None, None]+np.arange(-36, 37, 9)[None, None, :]]
    choices = select_patches(x, thumb)
    return [(int(x[j]), int(y[j]), int(ii[idx[j]]), proj["uv"][idx[j]], mode)
            for j, mode in choices.items()]


def select_patches(x, thumb):
    """Compare contrast and 2-D gradient support on identical candidate locations."""
    contrast = thumb.std(axis=(1, 2))
    p = thumb.astype(np.float32)
    gx = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2])/18.
    gy = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1])/14.
    a, b, d = (v.sum(axis=(1, 2)) for v in (gx*gx, gx*gy, gy*gy))
    texture = np.maximum(0., a+d-np.hypot(a-d, 2*b))
    valid = contrast >= 10.
    chosen = {}
    for label, score in (("contrast", contrast), ("texture", texture)):
        score[~valid] = 0.
        while score.max() > 0.:
            j = score.argmax()
            chosen[j] = "both" if j in chosen else label
            score[abs(x-x[j]) < 90] = 0.
    return chosen


def patch_axes(plane, x, y):
    """Texture in two directions. A lone straight edge can slide along its tangent."""
    patch = plane[y-30:y+31, x-39:x+40].astype(np.float32)
    blur = cv2.GaussianBlur(patch, (5, 5), 1.)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)[2:-2, 2:-2]
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)[2:-2, 2:-2]
    a, b, d = np.sum(gx*gx), np.sum(gx*gy), np.sum(gy*gy)
    gap = np.hypot(a-d, 2.*b)
    return max(0., float((a+d-gap)/max(1.e-12, a+d+gap)))


def motion_state(samples):
    """Classify a consistent motion only with spatial support across the picture."""
    if len(samples) < 5 or np.ptp([r["x"] for r in samples]) < 600:
        return dict(state="sparse")
    err = np.array([[r["dx"], r["dy"]] for r in samples])
    centre = np.median(err, axis=0)
    dist = np.linalg.norm(err-centre, axis=1)
    length = np.linalg.norm(err, axis=1)
    hot = length >= 1.5
    aligned = err @ centre >= .8*length*np.linalg.norm(centre)
    state = "mixed"
    if np.linalg.norm(centre) > 0 and np.mean(hot & aligned) >= 2/3:
        state = "repeat"
    elif np.mean(~hot) >= 2/3:
        state = "below"
    return dict(state=state, median_px=np.median(length), median_dx=centre[0], median_dy=centre[1],
                spread_px=np.median(dist), over=int(hot.sum()))


def ad_motion(w, k, item, f, c, ads):
    from .ptz_inputs import frames
    from .ptz_pixels import people
    from .ptz_visual_check import policy

    boxes, clock = people(w, c.pts)
    require(np.array_equal(clock, c.pts), "motion clock "+k)
    masks = policy(w)["hud"]
    intervals = table(w["out"]/"automatic"/item["selected"]/(k+".intervals.csv"))
    details, summary = [], []
    prev = None
    for j, planes, gate in frames(w, c.pts):
        b = np.ascontiguousarray(planes[0])
        hide = [*masks, *boxes[j]] + ([gate["xy_bounds"]] if gate else [])
        if prev is not None:
            i, a, previous_hide = prev
            row = intervals[i]
            require((int(row["pts"]), int(row["next_pts"])) == (c.pts[i], c.pts[j]), "motion interval")
            matched = []
            sites = ad_sites(c, f, i, ads, a, previous_hide) if boxes[i] and boxes[j] else []
            for x, y, pid, uv, selection in sites:
                hit = track_patch(a, b, x, y)
                if hit is None:
                    continue
                target, score = hit
                xx, yy = np.rint(target).astype(int)
                if any(x0-44 <= xx <= x1+44 and y0-35 <= yy <= y1+35 for x0, y0, x1, y1 in hide):
                    continue
                back = track_patch(b, a, xx, yy)
                if back is None:
                    continue
                error = np.linalg.norm(back[0]+target-[xx, yy]-[x, y])
                if error <= 1.25:
                    ratio = min(patch_axes(a, x, y), patch_axes(b, xx, yy))
                    matched.append((pid, uv, dict(axis_ratio=ratio, selection=selection, shot=k, pts=int(c.pts[i]), x=x, y=y, reference=pid,
                                                  correlation=score, reverse_px=error,
                                                  measured_x=target[0]-x, measured_y=target[1]-y)))
            group = []
            if matched:
                q = c.project(f.core, np.full(len(matched), j), ads[[pid for pid, _, _ in matched]])
                for (pid, uv, record), end, status in zip(matched, q["uv"], q["status"]):
                    if status:
                        continue
                    dx, dy = end-uv
                    record.update(predicted_x=dx, predicted_y=dy,
                                  dx=record["measured_x"]-dx, dy=record["measured_y"]-dy)
                    group.append(record)
                details.extend(group)
            base = [r for r in group if r["selection"] != "texture"]
            textured = [r for r in base if r["axis_ratio"] >= .01]
            preferred = [r for r in group if r["selection"] != "contrast" and r["axis_ratio"] >= .01]
            two_d = motion_state(textured)
            ranked = motion_state(preferred)
            summary.append(dict(shot=k, pts=int(c.pts[i]), next_pts=int(c.pts[j]),
                                sites=sum(r[-1] != "texture" for r in sites),
                                matches=len(base), flow_px=row["flow_px"], alarm=int(row["alarm"]),
                                textured=len(textured), texture_state=two_d["state"],
                                texture_median_px=two_d.get("median_px"), **motion_state(base),
                                preferred_matches=len(preferred), preferred_state=ranked["state"],
                                preferred_median_px=ranked.get("median_px")))
        prev = j, b, hide
    require(len(summary) == len(intervals), "incomplete motion replay "+k)
    return summary, details


def run(args):
    from ..session.ptz_reconstruct import prepare

    job = args.job.resolve()
    dest, names = ptz_ring_audit.audit_root(job, args.output)
    require(names == [None] and args.workers > 0 and not any((
        args.shot, args.mount, args.programme, args.from_navigation, args.use_registered,
        args.marking_depth_mm, args.calibrate_head, args.source_ice)), "expected a complete single run")
    if not (dest/"inputs.json").exists():
        ptz_ring_audit.run(args)
    signature = read(dest/"inputs.json")
    binding, = signature["runs"]
    w = prepare(job, args.output)
    w.update(closed=True, verified=True, solution="solution", source_ice=True,
             calibrate_head=True, marking_depth_mm=0.)
    n, step = w["scope"]["programme_id"], w["step"]
    source = dest/n/"readings.csv"
    require(signature["job"] == digest(job) and signature["reader"] == digest(ptz_ring_audit.__file__)
            and binding["programme"] == n and binding["step"] == step
            and binding["readings"] == digest(source)
            and binding["summary"] == digest(w["out"]/"automatic/summary.json"), "changed ring audit")
    info, corrected = batch.read_programme(w)
    shots = info["shots"]
    repairs, stats, changes = batch.quality(w, info)
    rings, conflicts, cases = batch.inventory(w, info, corrected)
    issues = auto.issues(w, shots)
    before = auto.issues(w, shots, initial=True)
    direct = [r for r in issues if r["level"] == "check" and r["evidence"] == "measured"]
    f = field(w)
    f.core.motion_projection_threads = 1
    cv2.setNumThreads(1)
    grid, states = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for frames, values in pool.map(lambda k: grid_measurements(w, f, k, shots[k]), shots):
            grid.extend(values)
            for row in frames:
                states[n, row["shot"], int(row["pts"])] = row
    require(len(states) == info["totals"]["final_exposures"], "incomplete transfer ledger")
    for metric in ("rail_offset", "ice_offset"):
        for key in ("first", "second", "primary"):
            hits = Counter((n, r["shot"], r["pts"]) for r in grid
                           if r["reason"] == metric and r[key] is not None and np.isfinite(r[key]))
            for tick, frame in states.items():
                frame[metric+"_"+key] = hits[tick]
    windows = list(paired_windows(grid, step))
    raw = list(float_rows(source))
    require(len(raw) == binding["attempts"], "incomplete ring audit")
    for width in (False, True):
        for row in supported_windows(raw, step, width=width):
            windows.append(dict(row, metric="width" if width else "centre",
                                reason="ring_width" if width else "ring_contour"))
    check = annotate(windows, direct, states, step)
    check.update(transitions(states, before, direct, repairs, grid, step))
    missing = {tick for tick, row in states.items() if not row["observations"]}
    for case in cases:
        k = case["shot"]
        case["unobserved"] = sum(t[1] == k for t in missing)
        case["direct"] = sum(row["direct"] for row in states.values() if row["shot"] == k)
    # Use the public physical advertisement paths only for the starting sites.
    anchors = [f.exact(key, np.linspace(0., 1., 13)) for key, path in f.paths.items()
               if path["layer"] == "advertisement" and path["kind"] == 8]
    ads = np.vstack(anchors) if anchors else np.empty((0, 3))
    motion, patches = [], []

    def verify_motion(k):
        c = replace_camera(w["out"]/"automatic"/shots[k]["selected"]/(k+".npz"))
        return ad_motion(w, k, shots[k], f, c, ads)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k, (items, samples) in zip(shots, pool.map(verify_motion, shots)):
            motion.extend(items)
            patches.extend(samples)
            print(k, len(items), "motion intervals", flush=True)
    check["motion"] = {key: dict(intervals=len(items), alarm=sum(r["alarm"] for r in items))
                       for (key,), items in subset(motion, "state").items()}
    check["motion_texture"] = {key: dict(intervals=len(items), alarm=sum(r["alarm"] for r in items))
                               for (key,), items in subset(motion, "texture_state").items()}
    check["motion_preferred"] = {key: dict(intervals=len(items), alarm=sum(r["alarm"] for r in items))
                                 for (key,), items in subset(motion, "preferred_state").items()}
    require(len(motion) == info["totals"]["final_intervals"], "incomplete interval verification")
    out = dest/"transfer"
    out.mkdir(exist_ok=True)
    files = {}
    for name, records in (("cases", cases), ("repairs", repairs), ("changes", changes),
                          ("ring_support", rings), ("conflicts", conflicts), ("issues", issues),
                          ("frames", list(states.values())), ("grids", grid), ("windows", windows),
                          ("motion", motion), ("patches", patches)):
        path = out/(name+".csv")
        csv_file(path, records, None if records else ["shot"])
        files[path.name] = digest(path)
    result = dict(programme=n, inputs=digest(dest/"inputs.json"), camera=digest(w["out"]/"export/camera.npz"),
                  held_out=info["held_out"], observations=sum(r["observations"] for r in cases),
                  totals=info["totals"], before=batch.problem_workload(before, step)[0],
                  after=batch.problem_workload(issues, step)[0], quality=stats,
                  no_rows=visits(missing, step), no_rows_status=Counter(states[t]["status"] for t in missing),
                  verification=check, files=files, reader=digest(Path(__file__)))
    save_json(out/"summary.json", result)
    print(out, flush=True)
    return 0
