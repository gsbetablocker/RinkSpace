"""Repair loss of background tracking on a frozen native-clock PTZ solution."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from . import ptz_motion_fit as model, ptz_reconstruct, ptz_resection as nav
from .ptz_experiment import save_arrays
from .ptz_local_zoom import station_replay
from ..review import ptz_pixels as pixels, ptz_replay as replay
from ..review.ptz_audit import save_json
from ..review.ptz_comparison import replace_camera
from ..review.ptz_geometry import field, house_centers
from ..review.ptz_inputs import digest, frames, read, require
from ..review.ptz_print_validation import ranges
from ..review.ptz_report import csv_file


def background(y, boxes, hud):
    """Exclude the entire patch footprint, including the skirt under a live score graphic."""
    half = cv2.resize(y, (960, 540), interpolation=cv2.INTER_AREA)
    mask = np.full_like(half, 255)
    for rects, pad in ((hud, 32), (boxes, 17)):
        for x, y0, r, b in rects:
            cv2.rectangle(
                mask, (int(x / 2) - pad, int(y0 / 2) - pad), (int(r / 2) + pad, int(b / 2) + pad), 0, -1
            )
    mask[:14] = mask[-14:] = mask[:, :14] = mask[:, -14:] = 0
    return half, mask


def links(left, right, initial):
    """Subpixel bidirectional registration; retain the original pixel addresses for replay."""
    a, mask = left
    b, target = right
    pts = cv2.goodFeaturesToTrack(a, 450, 0.00035, 10, mask=mask, blockSize=7)
    empty = np.empty((0, 7))
    if pts is None:
        return empty
    # Under very tight zoom the strongest "corner" in an empty ice tile
    # can be a stationary codec block. Require resolved luminance structure.
    x0, y0 = pts[:, 0].astype(int).T
    p = np.arange(-10, 11)
    strip = a[y0[:, None, None] + p[:, None], x0[:, None, None] + p]
    pts = pts[strip.std(axis=(1, 2)) >= 3.0]
    if len(pts) < 3:
        return empty
    guess = pts + np.asarray(initial, np.float32).reshape(1, 1, 2) / 2
    opts = dict(winSize=(29, 29), maxLevel=3, criteria=(3, 35, 0.01), minEigThreshold=1.0e-6)
    end, valid, err = cv2.calcOpticalFlowPyrLK(a, b, pts, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    ret, ok, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **opts)
    fb = np.linalg.norm(ret[:, 0] - pts[:, 0], axis=1) * 2
    x, y = np.rint(end[:, 0]).astype(int).T
    use = (
        (fb < 1.15)
        & (err[:, 0] < 13)
        & valid.ravel().astype(bool)
        & ok.ravel().astype(bool)
        & (target[y.clip(0, 539), x.clip(0, 959)] > 0)
    )
    p, q = pts[use, 0] * 2 + 0.5, end[use, 0] * 2 + 0.5
    if len(p) < 3:
        return empty
    _, valid = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3.0, maxIters=500)
    if valid is None:
        return empty
    return np.c_[p, q, fb[use], err[use, 0], valid.ravel()].astype(float)


def inspect(w, k, c, f, a, base, folder, signature):
    r = replay.motion(w, k, c, f)
    n = len(c.pts)
    m = pixels.model_samples(c, f)
    require(not m["invalid"].any(), "invalid original camera")
    counts = np.bincount(a["frame"], minlength=n)
    velocity = -np.diff(m["ptz"][:, 0, :2], axis=0) * m["fx"][:-1, None]
    poor = (counts < 8) | (np.bincount(a["frame"][abs(base["err"]) > 8], minlength=n) > counts * 0.15)
    reversal = r["reversal_alarm"].any(1)
    suspect = (
        poor[:-1]
        | poor[1:]
        | (r["flow_median"] > 1.45)
        | reversal[:-1]
        | reversal[1:]
        | (np.abs(np.diff(m["ptz"][:, 0, 2])) > 0.018)
        | ((r["flow_n"] < 10) & (np.linalg.norm(velocity, axis=1) > 15.0))
        | (m["midpoint_px"][:-1] > 1.8)
    )
    active = maximum_filter1d(suspect, 101)
    boxes, stamps = pixels.people(w, c.pts)
    require(np.array_equal(c.pts, stamps), "non-native people mask")
    values, idx = [], []
    for lo, hi in ranges(active, 30):
        for i, planes, gate in frames(w, c.pts[lo : hi + 2]):
            j = i + lo
            hide = w["hud"] + ([gate["xy_bounds"]] if gate else [])
            image = background(planes[0], boxes[j], hide)
            if i and active[j - 1]:
                result = links(previous, image, velocity[j - 1])
                values.append(result)
                idx.extend([j - 1] * len(result))
            previous = image
    pairs = np.concatenate(values) if values else np.empty((0, 7))
    save_arrays(
        folder / "tracks.npz",
        pts=c.pts,
        idx=np.asarray(idx, int),
        pairs=pairs,
        active=active,
        suspect=suspect,
        old_n=r["flow_n"],
        old_flow=r["flow_median"],
        **signature,
    )
    return k, int(suspect.sum()), int(active.sum()), len(pairs)


def inputs(w, k, item):
    src = w["out"] / "automatic" / item["selected"]
    camera = src / (k + ".npz")
    raw = w["out"] / (k + "_final_data.npz")
    signature = dict(
        camera=digest(camera),
        raw=digest(raw),
        source=w["source_sha256"],
        field=w["field"],
        mask=digest(w["mask"]),
        flow=digest(w["out"] / (k + "_track.npz")),
    )
    require(
        signature["camera"] == item["final"]["camera"] and signature["raw"] == item["data"],
        "changed fit inputs",
    )
    c, a, base = replace_camera(camera), replay.arrays(raw), replay.arrays(camera)
    require(
        str(base["data_sha256"]) == signature["raw"]
        and np.all(a["keep"])
        and str(a["field_sha256"]) == w["field"]
        and str(a["source_sha256"]) == w["source_sha256"]
        and np.array_equal(c.pts, w["shots"][k]["pts"][w["shots"][k]["live"]])
        and np.all(np.diff(c.pts) == w["step"])
        and np.array_equal(a["pts"], c.pts[a["frame"]]),
        "changed native clock or observations",
    )
    return c, a, base, signature


def work(w, k, item, dest, mode):
    cv2.setNumThreads(1)
    folder = dest / "evidence" / k
    folder.mkdir(exist_ok=True, parents=True)
    c, a, base, signature = inputs(w, k, item)
    f = field(w)
    f.core.motion_projection_threads = 1
    replay.reproject(f, a, c, base)
    if mode == "motion-tracks":
        return inspect(w, k, c, f, a, base, folder, signature)
    tr = replay.arrays(folder / "tracks.npz")
    require(
        all(str(tr[key]) == value for key, value in signature.items()) and np.array_equal(tr["pts"], c.pts),
        "unmatched source motion",
    )
    return recover(w, k, item, dest, f, c, a, base, tr)


def prepare(args):
    require(
        args.output
        and args.trial_id
        and Path(args.trial_id).name == args.trial_id
        and args.trial_id not in (".", "..")
        and args.workers > 0,
        "invalid recovery name",
    )
    w = ptz_reconstruct.prepare(args.job.resolve(), args.output, args.programme)
    w.update(
        closed=True,
        verified=True,
        solution="solution",
        source_ice=True,
        calibrate_head=True,
        marking_depth_mm=0.0,
    )
    info = read(w["out"] / "automatic/summary.json")
    dest = w["out"] / "motion_recovery" / args.trial_id
    require(
        info["programme"] == w["scope"]["programme_id"]
        and info["held_out"] == 0
        and set(info["shots"]) == set(w["shots"])
        and digest(w["source"]) == w["source_sha256"]
        and info["camera"]["sha256"] == digest(w["out"] / "export/camera.npz"),
        "invalid input export",
    )
    return w, info, dest


def run(args):
    w, info, dest = prepare(args)
    keys = [args.shot] if args.shot else sorted(w["shots"], key=lambda k: -len(w["shots"][k]["pts"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(work, w, k, info["shots"][k], dest, args.stage) for k in keys]
        for task in as_completed(tasks):
            print(info["programme"], *task.result(), flush=True)
    return 0


def consensus(tr):
    ok = tr["pairs"][:, 6] > 0
    return tr["idx"][ok], tr["pairs"][ok]


def flow_summary(f, c, idx, uv):
    n = len(c.pts) - 1
    if not len(idx):
        return np.full(n, np.nan), np.zeros(n, int)
    err, _, ok = nav.flow_error(f, c, idx, uv)
    return replay.medians(idx[ok], np.linalg.norm(err[ok], axis=1), n)


def motion_equations(f, c, basis, mag, idx, uv, rate):
    """Use both row clocks. Equalise tiles so a single logo cannot vote by its area."""
    S = sparse.diags(1.0 / mag.ravel())
    H, g = sparse.csr_matrix((mag.size, mag.size)), np.zeros(mag.size)
    for l, h in zip(range(0, len(c.pts), 64), range(64, len(c.pts) + 64, 64)):
        take = (idx >= l) & (idx < h)
        if not take.any():
            continue
        i, p = idx[take], uv[take]
        r, J, valid = nav.flow_error(f, c, i, p)
        i, p, r = i[valid], p[valid], r[valid]
        if not len(i):
            continue
        tile = 48 * i + (p[:, 0] // 240).astype(int) + 8 * (p[:, 1] // 180).astype(int)
        local = model.balanced_residual(tile, r, len(c.pts) * 48, 1.2)
        wt = local / np.maximum(4.0, np.bincount(tile, local)[tile])
        wt /= np.maximum(1.5, np.bincount(i, wt)[i])
        wt *= rate[i]
        A = model.bundle.relative_motion(basis, i, p, J[valid]) @ S
        weight = np.repeat(wt, 2)
        H += A.T.multiply(weight) @ A
        g += A.T @ (weight * r.ravel())
    return H, g


def anchor_rows(f, a, z, active):
    original = model.auto.anchors(f, a, z)
    take = active[original["frame"]]
    rows = {k: v[take] for k, v in original.items()}
    index = np.r_[np.arange(len(a["frame"])), np.flatnonzero(a["fixed"])][take]
    return rows, index


def original_limits(A, err, index, fixed, old, room):
    # Protect the distance to the original named material at its original station.
    cap = np.where(old < 4.0, np.minimum(3.965, old + room), old + np.minimum(room, 0.8))
    yield A, -cap - err, cap - err
    pairs = np.flatnonzero(fixed)
    if len(pairs):
        x, y = np.split(pairs, 2)
        require(np.array_equal(index[x], index[y]), "unmatched fixed axes")
        for angle in np.arange(12) * np.pi / 12:
            u, v = np.cos(angle), np.sin(angle)
            radius = cap[x] * np.cos(np.pi / 24)
            offset = u * err[x] + v * err[y]
            yield u * A[x] + v * A[y], -radius - offset, radius - offset


def station_limits(w, k, f, a, c, b, mag, keep):
    """Limit motion of native ice columns and their difference from the rail above."""
    item = read(w["out"] / "automatic/summary.json")["shots"][k]
    file = w["out"] / "automatic" / item["selected"] / (k + ".pixels.npz")
    require(digest(file) == item["final"]["ledger"], "changed pixel baseline")
    q = replay.arrays(file)
    v = model.joint.physical_columns(f, a, q)
    if v is None:
        return
    extra = dict(side=np.zeros(0, int), frame=np.zeros(0, int))
    index, M = model.joint.surface(w, f, b, c, mag, q, extra, v, keep)
    use = [i for (typ, name, t), i in index.items() if typ in ("ice_offset", "ice_vs_blue")]
    if use:
        width = np.full(len(use), 0.32)
        yield M[use], -width, width


def rail_rows(w, f, cam, b, mag, active):
    from ..review import ptz_dual_grid as dual, ptz_rail_profiles as rail

    reads = dual.valid_rails(dual.native_rails(w, f, cam, np.flatnonzero(active)))
    frame = reads["frame"]
    if not len(frame):
        return None, [], None
    xyz, normal, _, error = rail.rail_projection(
        f, cam, frame, reads["pid"], reads["station"], reads["uv"], 0.0, w["metres"]
    )
    groups = 2 * frame + reads["side"]
    med, count = replay.medians(groups, error, 2 * len(cam.pts))
    mass = 0.18 / np.maximum(6, count[groups]) / (1.0 + ((error - med[groups]) / 2.0) ** 2)
    rows = dict(frame=frame, xyz=xyz, n=normal, uv=reads["uv"], base=error, mass=mass)
    return model.fit.matrix(cam, b, f, mag, rows)


def linear_motion(w, k, c, a, z, tr, f, active, *, prior=0.006, room=1.0, iterations=2, edges=False):
    """Bound corrections at actual row times, including both sides of missing frames."""
    b, mag, _ = model.chart(c, fine=True)
    t = b.first + np.arange(len(b.ctrl)) * b.dt
    movable = np.repeat(
        active[np.clip(np.rint((t - b.time[0]) / (b.time[1] - b.time[0])).astype(int), 0, len(active) - 1)], 3
    )
    idx, pairs = consensus(tr)
    chosen = active[idx] | active[idx + 1]
    idx, pairs = idx[chosen], pairs[chosen]
    n = len(c.pts)
    old, raw, change = nav.shot_flow(w, k, c)
    clean = ~pixels.blocked(raw[:, :2], [[x - 64, y - 64, r + 64, s + 64] for x, y, r, s in w["hud"]])
    take = (active[old] | active[old + 1]) & clean
    old, raw = old[take], raw[take]
    count = np.bincount(idx, minlength=n - 1)
    D = nav.difference(len(t))
    DD = nav.difference(len(t) - 1) @ D @ sparse.diags(1.0 / mag.ravel())
    j = np.clip(np.floor((t[1:-1] - b.time[0]) / (b.time[1] - b.time[0]) + 1.0e-6).astype(int), 0, n - 2)
    mid = np.minimum(j + 1, n - 2)
    far = np.maximum(0, j - 1)
    shock = change[j] | change[far] | change[mid]
    penalty = np.tile([0.38, 0.38, 0.85], (len(j), 1))
    penalty[shock] *= 0.035
    W = DD.T @ sparse.diags((penalty * mag[1:-1] ** 2).ravel()) @ DD
    keep = maximum_filter1d(active, 5)
    rows, ids = anchor_rows(f, a, z, keep)
    old_err = abs(z["err"][ids])
    spot = house_centers(f)[a["path"][ids]]
    cam = b
    source_limits = []
    mid = model.curve.spline_basis(b, c.time)
    half = model.curve.spline_basis(b, (c.time[:-1] + c.time[1:]) * 0.5)
    shape = 0.5 * (mid[1:] + mid[:-1]) - half
    scale = np.exp((mid @ b.ctrl)[:-1, 2])
    factor = np.c_[scale, scale, np.full(n - 1, 960.0)]
    curvature = (shape @ b.ctrl) * factor
    delta = (
        sparse.diags(factor.ravel())
        @ sparse.kron(shape, sparse.eye(3), format="csr")
        @ sparse.diags(1.0 / mag.ravel())
    )
    bound = np.maximum(np.linalg.norm(curvature, axis=1), 1.92)
    for axis in (0, 1, 2):
        radius = np.where(np.linalg.norm(curvature, axis=1) < 2.0, 1.12, bound)
        source_limits.append((delta[axis::3], -radius - curvature[:, axis], radius - curvature[:, axis]))
    if edges:
        source_limits.extend(station_limits(w, k, f, a, c, b, mag, keep))
    total = np.zeros(mag.size)
    for iteration in range(iterations):
        H, g = motion_equations(f, cam, b, mag, idx, pairs, np.ones(n - 1))
        P, y = motion_equations(f, cam, b, mag, old, raw, np.where(count >= 12, 0.22, 0.7))
        H += P + W + sparse.eye(mag.size) * 0.000001
        g += y + W @ (cam.ctrl * mag).ravel() + total * 0.000001
        limits = []
        if len(ids):
            if iteration:
                subset = {key: a[key][ids] for key in ("path", "frame", "uv", "fixed", "keep")}
                moved = station_replay(f, subset, cam, z["station"][ids])
                loose = ~a["fixed"][ids]
                rows["n"][loose] = moved["normal"][loose]
            A, err, mass = model.fit.matrix(cam, b, f, mag, rows)
            wt = (prior * (old_err < 4.0) + 0.018 * mass / (1.0 + (err / 2.0) ** 2)) * (~spot)
            H += A.T.multiply(wt) @ A
            g += A.T @ (wt * err)
            limits.extend(original_limits(A, err, ids, a["fixed"][ids], old_err, room))
        if edges and iteration >= 2:
            B, res, wgt = rail_rows(w, f, cam, b, mag, active)
            if len(res):
                H += B.T.multiply(wgt) @ B
                g += B.T @ (wgt * res)
        # Solve in total corrections so the incumbent stays the feasible origin
        # even when a previous first-order step crossed a nonlinear boundary.
        absolute = list(source_limits)
        for M, lo, hi in limits:
            current = M @ total
            absolute.append((M, lo + current, hi + current))
        absolute.append(
            (sparse.eye(mag.size, format="csr"), np.full(mag.size, -360.0), np.full(mag.size, 360.0))
        )
        total = model.constrained(H, g - H @ total, absolute, movable)
        cam = replace(b, ctrl=b.ctrl + total.reshape(-1, 3) / mag)
    return b, total.reshape(-1, 3) / mag


def intervals(raw, counts, original, previous, reverse):
    """Separate disjoint events before solving so rejected updates can be undone."""
    bad = ((counts >= 12) & (raw >= 1.5)) | ((original >= 8) & (previous >= 1.5) & (counts >= 12))
    bad |= (reverse[:-1] | reverse[1:]) & (counts >= 12)
    for l, h in ranges(bad, 20):
        active = np.zeros(len(bad) + 1, bool)
        active[max(0, l - 7) : h + 10] = True
        yield l, h, active


def corrected_packet(f, a, cam, stations, active):
    rows = active[a["frame"]]
    sub = {key: a[key][rows] for key in ("path", "frame", "uv", "fixed", "keep")}
    result = station_replay(f, sub, cam, stations[rows])
    return rows, result


def score_pair(baseline, trial, count, part):
    use = (count >= 12) & part
    old, new = baseline[use], trial[use]
    require(len(old) and np.isfinite(old).all() and np.isfinite(new).all(), "missing fresh motion")
    return dict(
        links=len(old),
        before=float(old.max()),
        after=float(new.max()),
        bad_before=int((old >= 1.5).sum()),
        bad_after=int((new >= 1.5).sum()),
        rms_before=float(np.sqrt((old**2).mean())),
        rms_after=float(np.sqrt((new**2).mean())),
    )


def select_trial(f, c, a, z, idx, uv, active, candidate, diagnostic, raw, prior):
    """Reject a changed support when even one previously passing source station crosses."""
    check = maximum_filter1d(active, 5)
    rows, result = corrected_packet(f, a, candidate, z["station"], check)
    old, new = abs(z["err"][rows]), abs(result["err"])
    ok = old < 4.0
    diagnostic.update(
        new_over=int((ok & (new >= 4.0)).sum()),
        recovered=int(((~ok) & (new < 4.0)).sum()),
        sse_good=float(np.sum((new**2 - old**2)[ok])),
        sse=float(np.sum(new**2 - old**2)),
    )
    local = check[:-1] | check[1:]
    use = local[idx]
    follow, num = flow_summary(f, candidate, idx[use], uv[use])
    start, number = raw
    if np.any(num[local] != number[local]):
        return "unsupported"
    stat = score_pair(start, follow, number, local)
    diagnostic.update(stat)
    if diagnostic["new_over"]:
        return "original_crossing"
    if diagnostic["sse_good"] > 1.0e-5:
        return "original_rms"
    if diagnostic["sse"] > 1.0e-5:
        return "overall_rms"
    if np.any((old >= 4.0) & (new > old + 1.25)):
        return "increased_outlier"
    if stat["bad_after"] > stat["bad_before"] or stat["after"] > stat["before"] + 0.01:
        return "motion_peak"
    if stat["rms_after"] >= stat["rms_before"] - 0.02:
        return "motion_rms"
    if stat["bad_after"] >= stat["bad_before"] and stat["after"] > stat["before"] - 0.25:
        return "no_recovery"
    now = pixels.model_samples(candidate, f)
    if now["invalid"].any():
        return "invalid_pose"
    if np.any((prior["midpoint_px"] < 2.0) & (now["midpoint_px"] >= 2.0)):
        return "midpoint"
    return "ok"


def recover(w, k, item, dest, f, c, a, z, tr):
    folder = dest / "evidence" / k
    idx, uv = consensus(tr)
    raw = flow_summary(f, c, idx, uv)
    prior = pixels.model_samples(c, f)
    source = w["out"] / "automatic" / item["selected"] / (k + ".pixels.npz")
    require(digest(source) == item["final"]["ledger"], "changed source ledger")
    with np.load(source) as q:
        reverse = q["reversal_alarm"].any(1)
    events = []
    for index, (l, h, active) in enumerate(intervals(*raw, tr["old_n"], tr["old_flow"], reverse)):
        trials = []
        evidence = dict(
            first=int(c.pts[l]),
            last=int(c.pts[h + 1]),
            start=int(c.pts[active][0]),
            end=int(c.pts[active][-1]),
            trials=trials,
        )
        events.append(evidence)
        severe = np.nanmax(raw[0][l : h + 1]) >= 5.0
        profiles = (
            [(2.8, 0.006, 4, False), (2.8, 0.006, 4, True), (1.0, 0.012, 3, False)]
            if severe
            else [(1.0, 0.004, 2, False), (0.75, 0.008, 2, False), (0.52, 0.001, 2, False)]
        )
        for p, (room, wt, iterations, edges) in enumerate(profiles):
            row = dict(room=room, prior=wt, iterations=iterations, edges=edges)
            trials.append(row)
            b, delta = linear_motion(w, k, c, a, z, tr, f, active, **row)
            candidate = replace(b, ctrl=b.ctrl + delta)
            row["verdict"] = select_trial(f, c, a, z, idx, uv, active, candidate, row, raw, prior)
            if row["verdict"] == "ok":
                file = folder / f"update_{index}_{p}.npz"
                save_arrays(file, delta=delta, dt=b.dt, active=active)
                row.update(file=file.name, sha256=digest(file))
                if not severe or (edges and not row["bad_after"]):
                    break
    save_json(
        folder / "proposals.json",
        dict(
            shot=k,
            source=item["final"]["camera"],
            tracks=digest(folder / "tracks.npz"),
            events=events,
            solver=digest(Path(__file__)),
        ),
    )
    return k, len(events), ["/".join(r["verdict"] for r in e["trials"]) for e in events]
