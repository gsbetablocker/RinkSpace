"""Native-clock metric checks around a fixed ice point, separate from image drift."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d

from . import ptz_motion_recovery as verify, ptz_pixels as pixels, ptz_replay as replay
from .ptz_inputs import checked, digest, frames, read, require
from .ptz_audit import save_json
from .ptz_report import csv_file
from ..session import ptz_motion_recovery as fit
from ..session import ptz_ground_fit as solve
from ..session.ptz_experiment import save_arrays


def setup(args):
    w, info, dest = fit.prepare(args)
    ref = read(args.ground_reference)
    frozen = checked(ref["camera"])
    root = Path(ref["origin"]["path"]).parent.parent
    summary = read(root / "summary.json")
    require(
        root.parent == dest.parent and dest != root and not (dest / "solution").exists()
        and ref["programme_id"] == info["programme"] == summary["programme"]
        and digest(root / "export/camera.npz") == digest(frozen) == summary["camera"]
        and summary["field"] == w["field"] == ref["geometry_binding"]["value_sha256"]
        and summary["source"] == w["source_sha256"] == ref["source"]["sha256"]
        and summary["held_out"] == 0 and not args.shot,
        "invalid baseline or unsafe destination",
    )
    checked(ref["geometry_binding"]["snapshot"])
    w.update(frozen=root, destination=dest, ref_sha=summary["camera"], mask_hash=digest(w["mask"]))
    return w, info


def original(w, k):
    path = w["frozen"] / "solution" / (k + ".npz")
    sha = read(w["frozen"] / "evidence" / k / "verified.json")["summary"]["camera"]
    require(digest(path) == sha, "shot signature")
    c = fit.replace_camera(path)
    with np.load(w["frozen"] / "export/camera.npz") as pack:
        for key, name in (("rig", "rig"), ("ctrl", "controls"), ("time", "times"),
                          ("first", "first"), ("dt", "dt"), ("pts", "pts")):
            require(np.array_equal(pack[k + "_" + name], getattr(c, key)), "camera bundle mismatch")
    require(np.all(np.diff(c.pts) == w["step"]), "discontinuous shot")
    return c, path


def collect(w, k):
    """One decode, two different matchers. Neither sees a fitted camera or the skater."""
    cv2.setNumThreads(1)
    c, _ = original(w, k)
    path = w["destination"] / "tracks" / (k + ".npz")
    signature = dict(source=w["source_sha256"], camera=w["ref_sha"], mask=w["mask_hash"],
                     procedure="zero-lk-blind-template-v1")
    if path.exists():
        with np.load(path) as tr:
            require(all(str(tr[n]) == v for n, v in signature.items())
                    and np.array_equal(tr["pts"], c.pts), "stale pixel matches")
            return k, len(tr["idx"]), len(tr["double"])
    boxes, stamps = pixels.people(w, c.pts)
    require(np.array_equal(stamps, c.pts), "unmatched person masks")
    recent, data, idx, tests = [], [], [], []
    for i, planes, gate in frames(w, c.pts):
        hide = w["hud"] + ([gate["xy_bounds"]] if gate else [])
        view = fit.background(planes[0], boxes[i], hide)
        if i:
            pair = fit.links(recent[-1], view, [0., 0.])
            data.append(pair)
            idx.extend([i - 1] * len(pair))
        if i >= 2:
            tests.extend([i - 2, *p] for p in verify.matching(recent.pop(0), view))
        recent.append(view)
    require(len(data) == len(c.pts) - 1, "missing source exposure")
    save_arrays(path, **signature, pts=c.pts, idx=np.asarray(idx, int), pairs=np.concatenate(data),
                double=np.asarray(tests, float).reshape(-1, 5))
    return k, len(idx), len(tests)


def run(args):
    w, info = setup(args)
    if args.stage == "ground-tracks":
        (w["destination"] / "tracks").mkdir(parents=True, exist_ok=True)
        jobs = sorted(info["shots"], key=lambda k: (k not in (args.ground_refit or ()),
                                                     -len(w["shots"][k]["pts"])))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(collect, w, k) for k in jobs]
            for task in as_completed(tasks):
                print(info["programme"], *task.result(), flush=True)
        return 0
    if args.stage == "ground-baseline":
        full_baseline(args, w, info)
        return 0
    if args.stage in ("ground-fit", "ground-protect"):
        w["guarded"] = args.stage == "ground-protect"
        candidates(args, w, info)
        return 0
    return audit(args, w, info)


def sampling_sites(w, path):
    """One immutable query per exposure. Never use its location as a fit residual."""
    from scipy.spatial import ConvexHull
    from calibration.program_tracking.body_tracking import programme_trajectory_impact as impact
    packet = path.parents[1] / "inputs/assoc/bundle.npz"
    with np.load(path) as p, np.load(packet) as b:
        t = p["pts"]
        require(str(p["camera_sha256"]) == w["ref_sha"] and str(p["source_sha256"]) == w["source_sha256"]
                and np.array_equal(t, b["pts"]) and np.all(np.diff(t) == w["step"]), "sampling clock")
        vert = impact.hardware(p)
        foot = p["skate_world_origin_m"].copy()
        for side in range(2):
            R = p["skate_world_rotation"][:, side]
            vertices = vert[side, ConvexHull(vert[side]).vertices]
            ix = np.argmin(R[:, 2] @ vertices.T, axis=1)
            foot[:, side] += np.einsum("nij,nj->ni", R, vertices[ix])
        side = np.argmin(foot[:, :, 2], axis=1)
        rows = np.arange(len(t))
        xyz = foot[rows, side]
        exposed = impact.visible_feet(b)[rows, side]
        usable = exposed & (np.abs(xyz[:, 2]) < .010) & (p["contact_state_probabilities"][:, 0] < .10)
        xyz[:, 2] = 0.
        return dict(pts=t, xyz=xyz / w["metres"], usable=usable, shot=b["shot_ids"],
                    motion=digest(path), packet=digest(packet), camera=w["ref_sha"])


def translation(normal, signed, groups, dist):
    """A local common image shift is identifiable only with nonparallel material edges."""
    if len(signed) < 6 or len(np.unique(groups)) < 2:
        return None
    _, rev, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    weights = (1. / np.maximum(5, cnt[rev])) / (1. + (dist / 360.) ** 2)
    wt = weights
    for _ in range(4):
        matrix = (normal.T * wt) @ normal
        eig = np.linalg.eigvalsh(matrix)
        if eig[0] <= .035 * eig[1]:
            return None
        v = np.linalg.solve(matrix, (normal.T * wt) @ signed)
        residual = abs(normal @ v - signed)
        wt = weights / (1. + (residual / 2.) ** 2)
    return v, np.median(residual), np.sqrt(eig[0] / eig[1])


def metric(jac, usable):
    out = np.full_like(jac, np.nan)
    take = usable & np.isfinite(jac).all((1, 2))
    take[take] = np.linalg.cond(jac[take]) < 1.e4
    out[take] = np.linalg.inv(jac[take])
    return out


def closest(w, f, c, sites):
    ix = np.flatnonzero(sites["shot"] == w["key"])
    require(np.array_equal(c.pts, sites["pts"][ix]), "unaligned metric probes")
    point = c.project(f.core, np.arange(len(ix)), sites["xyz"][ix], jac=True)
    valid = sites["usable"][ix] & (point["status"] == 0)
    jac = point["jacobian_xyz"][:, :, :2] / (1000. * w["metres"])
    return point["uv"], metric(jac, valid)


def groups_at(i, n):
    order = np.argsort(i, kind="stable")
    return np.split(order, np.searchsorted(i[order], np.arange(1, n)))


def baseline_residuals(f, c, i, uv, lag, angular=None):
    """Reproject the starting ray at its exact row time. Keep range failures separate."""
    pose = c.pose(f.core, c.time[i] + c.rig[37] * (uv[:, 1] / 1079. - .5))
    xyz, kind = fit.nav.navigation_xyz(f.board, pose, uv[:, :2], classify=True)
    miss = (kind == 2) if angular is None else angular
    q = c.project(f.core, i + lag, xyz)
    require(not q["status"].any(), "invalid predicted background")
    err = uv[:, 2:4] - q["uv"]
    relaxed = err.copy()
    if miss.any():
        p = {key: val[miss] for key, val in pose.items() if np.ndim(val)}
        far = fit.nav.navigation_xyz(f.board, p, uv[miss, :2], free_ray=np.ones(miss.sum(), bool))
        q = c.project(f.core, i[miss] + lag, far)
        require(not q["status"].any(), "invalid distant projection")
        relaxed[miss] = uv[miss, 2:4] - q["uv"]
    return err, relaxed, miss


def intervals(f, c, i, uv, lag, nmin, angular=None):
    pieces = []
    for j in range(0, len(i), 36000):
        take = slice(j, j + 36000)
        pieces.append(baseline_residuals(f, c, i[take], uv[take], lag,
                                        None if angular is None else angular[take]))
    r, r2, miss = (map(np.concatenate, zip(*pieces)) if pieces
                   else (np.empty((0, 2)), np.empty((0, 2)), np.zeros(0, bool)))
    n = len(c.pts)
    med, count = replay.medians(i, np.linalg.norm(r, axis=1), n)
    far, _ = replay.medians(i, np.linalg.norm(r2, axis=1), n)
    med[count < nmin] = far[count < nmin] = np.nan
    return med, far, count, miss, r2


def static_metrics(w, f, c, a, z, centre, inv):
    from ..session.ptz_ground_fit import ice_scale
    n = len(c.pts)
    scale = ice_scale(f, c, a, z, w["metres"])
    ice = np.isfinite(scale)
    mm = np.abs(scale * z["err"])
    ice_med, ice_n = replay.medians(a["frame"][ice], mm[ice], n)
    # Use the same baseline positions, irrespective of which candidate is tested.
    delta = a["uv"] - centre[a["frame"]]
    distance = np.linalg.norm(delta, axis=1)
    use = (distance < 720.) & ~fit.house_centers(f)[a["path"]]
    nearby = use & ice
    near_med, near_n = replay.medians(a["frame"][nearby], mm[nearby], n)
    shift = np.full((n, 2), np.nan)
    spread, conditioning = np.full((2, n), np.nan)
    valid = np.isfinite(inv[:, 0, 0])
    for j, rows in enumerate(groups_at(a["frame"], n)):
        if not valid[j]:
            continue
        take = rows[use[rows]]
        if not ice[take].any():
            continue
        # Fixed points contribute both measured components; curve tangents have no weight.
        fixed = take[a["fixed"][take]]
        lines = take[~a["fixed"][take]]
        B = np.vstack([z["normal"][lines], np.tile(np.eye(2), (len(fixed), 1))])
        d = np.r_[z["err"][lines], z["duv"][fixed].ravel()]
        ix = np.r_[lines, np.repeat(fixed, 2)]
        val = translation(B, d, a["path"][ix], distance[ix])
        if val is not None:
            shift[j], spread[j], conditioning[j] = val
    xy = np.einsum("nij,nj->ni", inv, shift)
    return dict(ice_n=ice_n, ice_mm=ice_med, nearby_n=near_n, nearby_mm=near_med,
                static_dx=shift[:, 0], static_dy=shift[:, 1], scatter=spread, rank=conditioning,
                east_mm=xy[:, 0], north_mm=xy[:, 1], equivalent_mm=np.linalg.norm(xy, axis=1),
                ice_sq=np.bincount(a["frame"][ice], mm[ice] ** 2, minlength=n))


def motion_metrics(f, c, tr, centre, inv, frozen=None):
    from calibration.program_tracking.body_tracking.programme_trajectory_impact import local_displacement
    n = len(c.pts)
    i, uv = fit.consensus(tr)
    single, adjusted, count, miss, residual = intervals(f, c, i, uv, 1, 12, None if frozen is None else frozen[0])
    dbl = tr["double"]
    two, alternate, cnt, miss2, _ = intervals(f, c, dbl[:, 0].astype(int), dbl[:, 1:], 2, 4,
                                              None if frozen is None else frozen[1])
    shift = np.full((n, 2), np.nan)
    spread, leverage = np.full((2, n), np.nan)
    near = np.zeros(n, int)
    for j, use in enumerate(groups_at(i, n)):
        if count[j] < 12 or not np.isfinite(inv[j]).all():
            continue
        take = use[~miss[use]]
        points = uv[take, :2]
        near[j] = np.sum(np.linalg.norm(points - centre[j], axis=1) < 400.)
        result = local_displacement(points, residual[take], centre[j])
        if result is not None:
            shift[j], spread[j], leverage[j] = result
    # Convert the error from a static point to an apparent ground displacement.
    # Do not subtract foot positions or integrate over a gap or a cut.
    xy = np.einsum("nij,nj->ni", inv, shift)
    supported = (near >= 3) & (leverage <= .20) & np.isfinite(xy[:, 0])
    xy[~supported] = np.nan
    dt = np.diff(c.time)
    velocity = xy[:-1] * .001 / dt[:, None]
    acc = np.diff(velocity, axis=0) / ((dt[:-1] + dt[1:]) * .5)[:, None]
    record = dict(flow_px=single, angular_px=adjusted, flow_n=count,
                  no_range=np.bincount(i[miss], minlength=n), two_px=two, two_angular_px=alternate, two_n=cnt,
                  local_x=shift[:, 0], local_y=shift[:, 1], local_scatter=spread, leverage=leverage,
                  within400=near, local_mm=np.linalg.norm(xy, axis=1),
                  speed_mps=np.r_[np.linalg.norm(velocity, axis=1), np.nan],
                  acceleration_mps2=np.r_[np.nan, np.linalg.norm(acc, axis=1), np.nan])
    return record, (miss, miss2)


def projection_checks(w, f, c, a, z):
    pose = pixels.model_samples(c, f)
    times = c.time[:-1, None] + np.diff(c.time)[:, None] * np.array([.25, .50, .75])
    require(not pose["invalid"].any() and not c.pose(f.core, times.ravel())["status"].any(),
            "invalid physical camera between native frames")
    replay.reproject(f, a, c, z)
    return pose["midpoint_px"]


def load_shot(w, k, item):
    cv2.setNumThreads(1)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    c, path = original(w, k)
    raw = w["out"] / (k + "_final_data.npz")
    a, z = replay.arrays(raw), replay.arrays(path)
    tr = replay.arrays(w["destination"] / "tracks" / (k + ".npz"))
    require(str(z["data_sha256"]) == digest(raw) == item["data"] and np.all(a["keep"])
            and str(a["source_sha256"]) == w["source_sha256"] == str(tr["source"])
            and str(a["field_sha256"]) == w["field"] and str(tr["mask"]) == w["mask_hash"]
            and np.array_equal(a["pts"], c.pts[a["frame"]]) and np.array_equal(tr["pts"], c.pts)
            and str(tr["camera"]) == w["ref_sha"], "changed source evidence")
    return f, c, a, z, tr


def baseline(w, k, item):
    f, c, a, z, tr = load_shot(w, k, item)
    middle = projection_checks(w, f, c, a, z)
    root = w["destination"]
    sites = replay.arrays(root / "sites.npz")
    centre, inv = closest(dict(w, key=k), f, c, sites)
    static = static_metrics(w, f, c, a, z, centre, inv)
    dynamic, flags = motion_metrics(f, c, tr, centre, inv)
    old, pairs, _ = fit.nav.shot_flow(w, k, c)
    med, count = fit.flow_summary(f, c, old, pairs)
    legacy = np.r_[np.where(count >= 8, med, np.nan), np.nan]
    good = np.abs(z["err"]) < 4.
    base = dict(pts=c.pts, uv=centre, inv=inv, legacy_px=legacy, middle=middle,
                count=np.bincount(a["frame"], minlength=len(c.pts)),
                good=np.bincount(a["frame"][good], minlength=len(c.pts)),
                dx_mm=np.linalg.norm(inv[:, :, 0], axis=1), dy_mm=np.linalg.norm(inv[:, :, 1], axis=1))
    save_arrays(root / "baseline" / (k + ".npz"), **base, **static, **dynamic,
                miss=flags[0], miss2=flags[1], sites=digest(root / "sites.npz"),
                tracks=digest(root / "tracks" / (k + ".npz")), source=w["ref_sha"])
    return k, len(c.pts), int(good.sum()), int(static["ice_n"].sum()), int(np.isfinite(dynamic["local_mm"]).sum())


def full_baseline(args, w, info):
    root = w["destination"]
    (root / "baseline").mkdir(exist_ok=True, parents=True)
    sites = sampling_sites(w, args.ground_motion)
    save_arrays(root / "sites.npz", **sites)
    keys = sorted(info["shots"], key=lambda k: (k not in (args.ground_refit or ()),
                                                -len(w["shots"][k]["pts"])))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(baseline, w, k, info["shots"][k]) for k in keys]
        for task in as_completed(tasks):
            print(info["programme"], *task.result(), flush=True)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def paired(before, after, use):
    same = use & np.isfinite(before) & np.isfinite(after)
    if not same.any():
        return {"n": 0}
    x, y = before[same], after[same]
    return dict(n=len(x), before=rms(x), after=rms(y), max_before=x.max(), max_after=y.max(),
                introduced_15=int(((x < 1.5) & (y >= 1.5)).sum()),
                introduced_30=int(((x < 3.) & (y >= 3.)).sum()))


def read_reference(w, k):
    dest = w["destination"]
    base = replay.arrays(dest / "baseline" / (k + ".npz"))
    require(str(base["tracks"]) == digest(dest / "tracks" / (k + ".npz"))
            and str(base["sites"]) == digest(dest / "sites.npz")
            and str(base["source"]) == w["ref_sha"], "changed baseline replay")
    return base


def local_tracks(tr, base, active):
    single = active[:-1] | active[1:]
    double = active[:-2] | active[2:]
    i, p = fit.consensus(tr)
    use = single[i]
    use2 = double[tr["double"][:, 0].astype(int)]
    return (dict(idx=i[use], pairs=p[use], double=tr["double"][use2]),
            (base["miss"][use], base["miss2"][use2]))


def survey(w, k, f, c, a, z, grid, active):
    take = active[grid["frame"]]
    sub = {key: grid[key][take] for key in ("frame", "col", "station", "pid") if key in grid}
    if take.any():
        sub.update(labels=grid["labels"], stripes=grid["stripes"])
    return (verify.checks.picture(w, k, f, c, active),
            verify.extra.witnesses(w, k, f, c, a, z, active, sub))


def source_risks(w, k, f, c, a, z, grid, active, prior):
    current = survey(w, k, f, c, a, z, grid, active)
    issues = []
    for before, after in zip(prior, current):
        issues.extend(verify.checks.risks(before, after))
        for key, (value, threshold) in before.items():
            if threshold > 4. and key in after and abs(value) < 4. <= abs(after[key][0]):
                issues.append(("new_4px_" + key[0], key[1], key[2]))
    words = grid["words"][grid["words"]["status"] == "ok"]
    reread = verify.checks.measure_words(w, k, c, words, active)
    _, bad = verify.checks.print_changes(verify.ink.addresses(w, words, c.pts),
                                         verify.ink.addresses(w, reread, c.pts))
    return issues + bad, current


def proposal_grade(w, f, c, a, z, cam, base, tr, window, streams, row):
    """Paired comparison at every original pixel and every touched motion endpoint."""
    obs, new = fit.corrected_packet(f, a, cam, z["station"], window)
    previous, current = z["err"][obs], new["err"]
    ok = abs(previous) < 4.
    row.update(new_over=int(np.sum(ok & (abs(current) >= 4.))),
               recovered=int(np.sum(~ok & (abs(current) < 4.))),
               good_sse=float(np.sum((current ** 2 - previous ** 2)[ok])),
               all_sse=float(np.sum(current ** 2 - previous ** 2)))
    if row["new_over"] or row["good_sse"] > 1.e-5 or row["all_sse"] > 1.e-5:
        return "projection", None
    if np.any(~ok & (abs(current) - abs(previous) > 1.25)):
        return "outlier", None
    packet = dict(z, ctrl=cam.ctrl, dt=cam.dt, first=cam.first)
    for key in ("duv", "normal", "err"):
        packet[key] = z[key].copy()
        packet[key][obs] = new[key]
    if verify.auto.material_guard(a, z["err"], packet["err"], c.pts):
        return "material", None
    # Restrict raw rows to the exact comparison window, preserving frame indices.
    raw = {key: a[key][obs] for key in ("uv", "fixed", "keep", "frame", "path")}
    static = static_metrics(w, f, cam, raw, new, base["uv"], base["inv"])
    row["ice_delta_sq"] = float(np.sum(static["ice_sq"] - base["ice_sq"] * window))
    if row["ice_delta_sq"] > 1.e-4:
        return "ice", None
    active = maximum_filter1d(window, 5)
    motion, _ = motion_metrics(f, cam, tr[0], base["uv"], base["inv"], tr[1])
    for name, values in dict(static, **motion).items():
        if name in ("ice_mm", "nearby_mm", "equivalent_mm", "local_mm", "flow_px",
                    "angular_px", "two_px", "two_angular_px"):
            row[name] = paired(base[name], values, active)
    primary, two = row["flow_px"], row["two_px"]
    if not primary["n"] or not two["n"]:
        return "missing_evidence", None
    if (primary["introduced_15"] or primary["introduced_30"]
            or primary["after"] >= primary["before"] or primary["max_after"] > primary["max_before"] + 1.e-6):
        return "adjacent", None
    if two["after"] >= two["before"] or two["max_after"] > two["max_before"] + .25:
        return "two_step", None
    for name in ("angular_px", "two_angular_px", "local_mm"):
        test = row[name]
        if test["n"] and test["after"] > test["before"] + 1.e-6:
            return name, None
    for key, i, uv, minimum, before in streams:
        mask = (window[:-1] | window[1:])[i]
        value, count = fit.flow_summary(f, cam, i[mask], uv[mask])
        tested = paired(before, value, count >= minimum)
        row[key] = tested
        if tested["n"] and (tested["introduced_15"] or tested["introduced_30"]):
            return key, None
    pose = pixels.model_samples(cam, f)
    if pose["invalid"].any() or np.any((base["middle"] < 2.) & (pose["midpoint_px"] >= 2.)):
        return "intermediate", None
    return "eligible", packet


def recipes():
    # The same options apply to every eligible shot. Pure pan is useful when
    # the vertical ice evidence and the zoom correction are in conflict.
    for radius, smooth, weight, lag, cap, metric, axes in (
        (1., 3., 1., 1., 4., 2., (1, 1, 1)),
        (1., 2., .1, .7, 4., .5, (1, 1, 1)),
        (.7, 2., .2, .7, 2., 1., (1, 1, 1)),
        (.55, 3., .15, .5, 4., 0., (1, 0, 0)),
        (1., 4., .2, 1., 5., 0., (1, 0, 0)),
    ):
        yield dict(radius=radius, smooth=smooth, weight=weight, lag_weight=lag, cap=cap,
                   tiles=bool(metric), axes=tuple(map(bool, axes)), metric=metric)


def guarded_recipes(w, k, f, c, a, z, tr, live, window):
    """Locate the fragile read on the unbounded trial, then protect its full row support."""
    options = list(recipes())
    large = solve.propose(w, k, f, c, a, z, tr, live, **options[0])
    original = verify.checks.picture(w, k, f, c, window)
    changed = verify.checks.picture(w, k, f, large, window)
    failed = list(verify.checks.risks(original, changed))
    core = [int(t) for _, _, t in failed]
    if core:
        yield dict(options[0], lock=sorted(set(core)), guard=True)
        yield dict(options[1], lock=sorted(set(core)), guard=True, columns=True)
    for opt in options[:2]:
        yield dict(opt, guard=True)
    yield dict(options[1], guard=True, damping=3., metric=.08, columns=True)
    yield dict(options[1], guard=True, damping=18., metric=.08)
    yield dict(options[0], guard=True, damping=70., metric=.35)


def balanced_updates(w, k, f, c, a, z, tr, base, live, window, chosen):
    """Preserve shared sample coverage and address a peak hidden by lower RMS."""
    previous, path = chosen
    require(digest(path) == previous["sha256"], "candidate changed")
    delta = replay.arrays(path)["delta"]
    row = previous["selected"]
    b = fit.model.chart(c, fine=True)[0]
    if row["equivalent_mm"]["n"] < np.sum(np.isfinite(base["equivalent_mm"][window])):
        yield dict(parent=str(path)), delta
    if row["flow_px"]["max_after"] >= row["flow_px"]["max_before"] - 1.e-6:
        # Add horizontal motion to the material-protected correction. Test
        # the combination on the original frames, never on the amended run.
        pan = next(o for o in recipes() if o["axes"] == (True, False, False))
        dx = solve.propose(w, k, f, c, a, z, tr, live, **pan).ctrl - b.ctrl
        for ratio in (1., .5, .25):
            yield dict(parent=str(path), pan=pan, ratio=ratio), ratio * delta + .35 * dx
    if worse_peak(row["two_px"]) or worse_peak(row["local_mm"]):
        # Prevent a compensation from travelling through the time immediately
        # preceding the worst independent interval.
        i = np.nanargmax(np.where(window, base["two_px"], np.nan))
        for lock in ([int(c.pts[max(i - 1, 0)])], [int(c.pts[i]), int(c.pts[i + 2])]):
            options = dict(next(recipes()), guard=True, lock=lock)
            trial = solve.propose(w, k, f, c, a, z, tr, live, **options)
            yield options, trial.ctrl - b.ctrl
            for ratio in (.5, .25):
                yield dict(options, parent=str(path), blend=ratio), ratio * (trial.ctrl - b.ctrl) + (1. - ratio) * delta


def worse_peak(record):
    return bool(record["n"] and record["max_after"] > record["max_before"] + 1.e-6)


def assess_window(w, k, f, c, a, z, grid, base, tr, streams, event, folder, guarded, chosen=None):
    folder.mkdir(parents=True, exist_ok=True)
    core = (c.pts >= event["first"]) & (c.pts <= event["last"])
    require(core.any(), "unknown window")
    live = maximum_filter1d(core, 9)
    window = maximum_filter1d(live, 5)
    report = dict(first=event["first"], last=event["last"], support=c.pts[window].tolist(), trials=[])
    test = local_tracks(tr, base, window)
    if (not len(test[0]["double"]) or not np.any(base["flow_px"][core] >= 1.5)
            or not np.any(base["two_px"][maximum_filter1d(core, 3)] >= 1.5)):
        report["disposition"] = "no_two_scale_confirmation"
        return report, None
    tr["lag"] = solve.long_links(w, c, window)
    save_arrays(folder / "lag.npz", pairs=tr["lag"], pts=c.pts)
    prior = None
    b = fit.model.chart(c, fine=True)[0]
    proposals = []
    if chosen:
        directions = balanced_updates(w, k, f, c, a, z, tr, base, live, window, chosen)
    else:
        profiles = guarded_recipes(w, k, f, c, a, z, tr, live, window) if guarded else recipes()
        directions = ((params, solve.propose(w, k, f, c, a, z, tr, live, **params).ctrl - b.ctrl)
                      for params in profiles)
    for params, delta in directions:
        file = folder / ("direction_%02d.npz" % len(proposals))
        save_arrays(file, delta=delta, dt=b.dt, pts=c.pts)
        proposals.append((file, delta, params))
    shortlist = []
    for file, delta, params in proposals:
        for step in (1., .7, .5, .35, .2):
            row = dict(direction=file.name, step=step, options=params)
            report["trials"].append(row)
            cam = replace(b, ctrl=b.ctrl + step * delta)
            status, _ = proposal_grade(w, f, c, a, z, cam, base, test, window, streams, row)
            row["status"] = status
            if status != "eligible":
                continue
            if chosen:
                if row["equivalent_mm"]["n"] < np.sum(np.isfinite(base["equivalent_mm"][window])):
                    row["status"] = "lost_absolute_support"
                    continue
                if worse_peak(row["two_px"]) or worse_peak(row["local_mm"]):
                    row["status"] = "motion_peak"
                    continue
            def ratio(name):
                q = row[name]
                return q["after"] / max(q["before"], 1.e-6) if q["n"] else 1.
            row["score"] = sum(ratio(s) for s in ("flow_px", "two_px", "local_mm", "ice_mm", "nearby_mm"))
            shortlist.append((row, cam))
    for row, cam in sorted(shortlist, key=lambda p: p[0]["score"]):
        if prior is None:
            prior = survey(w, k, f, c, a, z, grid, window)
        packet = dict(z, ctrl=cam.ctrl, dt=cam.dt, first=cam.first,
                      **fit.station_replay(f, a, cam, z["station"]))
        issues, current = source_risks(w, k, f, cam, a, packet, grid, window, prior)
        if issues:
            row.update(status="source", issues=issues)
            continue
        records = [dict(probe=i, pts=t, material=name, signal=signal, before=v, limit=lim,
                        after=after.get((signal, name, t), (None,))[0])
                   for i, (before, after) in enumerate(zip(prior, current))
                   for (signal, name, t), (v, lim) in before.items()]
        if records:
            csv_file(folder / "source.csv", records)
        row["status"] = "accepted"
        report.update(disposition="accepted", selected=row)
        return report, (window, cam.ctrl - b.ctrl)
    report["disposition"] = "retained"
    return report, None


def event_job(w, k, item, number, chosen=None):
    f, c, a, z, tr = load_shot(w, k, item)
    orig = w["frozen"] / "evidence" / k
    parent = read(orig / "verified.json")
    require(parent["summary"]["adjusted"] == 0, "only revisit unmodified recovery shots")
    base = read_reference(w, k)
    sites = replay.arrays(w["destination"] / "sites.npz")
    tr["metric"] = dict(base, xyz=sites["xyz"][sites["shot"] == k])
    source = w["out"] / "automatic" / item["selected"] / (k + ".pixels.npz")
    require(digest(source) == item["final"]["ledger"] and digest(orig / "tracks.npz") == parent["tracks"],
            "changed reference ledger")
    historic = replay.arrays(orig / "replay.npz")
    i, p, _ = fit.nav.shot_flow(w, k, c)
    ix, uv = fit.consensus(replay.arrays(orig / "tracks.npz"))
    streams = [("legacy", i, p, 8, base["legacy_px"][:-1]), ("seeded", ix, uv, 12, historic["corrected"])]
    guarded = w.get("guarded", False)
    folder = w["destination"] / ("paired" if chosen else "guarded" if guarded else "trials") / k / str(number)
    report, selected = assess_window(w, k, f, c, a, z, replay.arrays(source), base, tr, streams,
                                     parent["events"][number], folder, guarded, chosen)
    report["parent"] = parent["summary"]["camera"]
    if selected is not None:
        save_arrays(folder / "accepted.npz", active=selected[0], delta=selected[1], pts=c.pts)
        report["sha256"] = digest(folder / "accepted.npz")
    save_json(folder / "result.json", report)
    return k, number, report["disposition"]


def candidates(args, w, info):
    names = set(args.ground_refit or [])
    require(names <= set(info["shots"]), "unknown refit shot")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = []
        for k in sorted(names):
            events = read(w["frozen"] / "evidence" / k / "verified.json")["events"]
            for number in range(len(events)):
                tasks.append(pool.submit(event_job, w, k, info["shots"][k], number))
        for task in as_completed(tasks):
            print(info["programme"], *task.result(), flush=True)


def combine(w, k, c, item):
    base = fit.model.chart(c, fine=True)[0]
    change = np.zeros_like(base.ctrl)
    active = np.zeros(len(c.pts), bool)
    report = []
    if k not in w["allowed"]:
        return c, active, report
    parent = read(w["frozen"] / "evidence" / k / "verified.json")
    for num, event in enumerate(parent["events"]):
        options = []
        summary = dict(first=event["first"], last=event["last"])
        for method in ("trials", "guarded"):
            folder = w["destination"] / method / k / str(num)
            result = read(folder / "result.json")
            require(result["parent"] == parent["summary"]["camera"]
                    and result["first"] == event["first"] and result["last"] == event["last"],
                    "mismatched trials")
            summary[method] = result["disposition"]
            if result["disposition"] == "accepted":
                file = folder / "accepted.npz"
                require(result["sha256"] == digest(file), "changed candidate")
                options.append((result["selected"]["score"], method, file))
        if options:
            _, name, file = min(options)
            prior = read(file.with_name("result.json"))
            row = prior["selected"]
            met = read_reference(w, k)
            keep = np.isin(c.pts, prior["support"])
            lost = row["equivalent_mm"]["n"] < np.sum(np.isfinite(met["equivalent_mm"][keep]))
            if (lost or row["flow_px"]["max_after"] >= row["flow_px"]["max_before"] - 1.e-6
                    or worse_peak(row["two_px"]) or worse_peak(row["local_mm"])):
                _, _, verdict = event_job(w, k, item, num, (prior, file))
                summary["paired"] = verdict
                if verdict == "accepted":
                    name = "paired"
                    file = w["destination"] / name / k / str(num) / "accepted.npz"
                elif lost or worse_peak(row["two_px"]) or worse_peak(row["local_mm"]):
                    report.append(summary)
                    continue
            trial = replay.arrays(file)
            require(not np.any(active & trial["active"]) and np.array_equal(trial["pts"], c.pts),
                    "overlapping adjustments")
            active |= trial["active"]
            change += trial["delta"]
            summary.update(selected=name, path=str(file), sha256=digest(file))
        report.append(summary)
    return (replace(base, ctrl=base.ctrl + change) if active.any() else c), active, report


def ensure_unchanged(f, c, cam, active):
    require(np.array_equal(c.rig, cam.rig) and np.array_equal(c.time, cam.time)
            and np.array_equal(c.pts, cam.pts), "physical parameter or exposure changed")
    if not active.any():
        require(c is cam, "unexpected refit")
        return 0
    # The quarter-knot representation must reproduce the old curve *everywhere*
    # outside the affected basis functions, including the first and last row.
    b = fit.model.chart(c, fine=True)[0]
    mask = np.any(b.ctrl != cam.ctrl, axis=1)
    ticks = b.first + np.flatnonzero(mask) * b.dt
    gap = 2 * b.dt + abs(b.rig[37]) / 2
    near = np.searchsorted(ticks, b.time + gap) > np.searchsorted(ticks, b.time - gap, side="right")
    require(not np.any(near & ~active), "support leak at rolling shutter boundary")
    times = np.r_[c.time, (c.time[:-1, None] + np.diff(c.time)[:, None] * [.25, .5, .75]).ravel()]
    pos = c.pose(f.core, times)
    new = cam.pose(f.core, times)
    require(not np.any(pos["status"] | new["status"]), "invalid assembled camera")
    return int(near.sum())


def check_shot(w, k, item):
    f, c, a, z, tr = load_shot(w, k, item)
    base = read_reference(w, k)
    require(np.array_equal(c.pts, base["pts"]), "bad replay clock")
    cam, active, events = combine(w, k, c, item)
    touched = ensure_unchanged(f, c, cam, active)
    dest = w["result"] / "checked"
    path = w["frozen"] / "solution" / (k + ".npz")
    if active.any():
        packet = dict(z, **fit.station_replay(f, a, cam, z["station"]), ctrl=cam.ctrl,
                      first=cam.first, dt=cam.dt, parent_sha256=digest(path), refit_pts=c.pts[active])
        off = ~active[a["frame"]]
        require(np.allclose(packet["duv"][off], z["duv"][off], atol=1.e-7, rtol=0.), "station changed outside")
        require(not verify.auto.material_guard(a, z["err"], packet["err"], c.pts), "material regression")
        source = w["out"] / "automatic" / item["selected"] / (k + ".pixels.npz")
        require(digest(source) == item["final"]["ledger"], "changed source readings")
        grid = replay.arrays(source)
        prior = survey(w, k, f, c, a, z, grid, active)
        issues, _ = source_risks(w, k, f, cam, a, packet, grid, active, prior)
        require(not issues, ("assembled source regression", issues[:8]))
        words = grid["words"][grid["words"]["status"] == "ok"]
        scan = verify.checks.ink.scan(w, k, cam)
        _, lost = verify.checks.print_changes(verify.ink.addresses(w, words, c.pts),
                                             verify.ink.addresses(w, scan[scan["status"] == "ok"], c.pts))
        require(not lost, ("full shot print regression", lost[:8]))
        path = dest / (k + ".npz")
        save_arrays(path, **packet)
        cam = fit.replace_camera(path)
        packet = replay.arrays(path)
    else:
        packet = z
    middle = projection_checks(w, f, cam, a, packet)
    require(not ((base["middle"] < 2.) & (middle >= 2.)).any(), "new intermediate alarm")
    cost = verify.extra.projection_cost(z["err"], packet["err"])
    require(cost["good_sse_after"] <= cost["good_sse_before"] + 1.e-5
            and np.sum(packet["err"] ** 2) <= np.sum(z["err"] ** 2) + 1.e-5, "original RMS regression")
    src = w["out"] / "automatic" / item["selected"] / (k + ".npz")
    require(digest(src) == item["final"]["camera"], "changed pre-repair camera")
    with np.load(src) as ref:
        verify.extra.projection_cost(ref["err"], packet["err"])
    # Full, same-sample evaluation even for the unchanged programme.
    static = static_metrics(w, f, cam, a, packet, base["uv"], base["inv"])
    dynamic, _ = motion_metrics(f, cam, tr, base["uv"], base["inv"], (base["miss"], base["miss2"]))
    old, pairs, _ = fit.nav.shot_flow(w, k, cam)
    med, count = fit.flow_summary(f, cam, old, pairs)
    legacy = np.r_[np.where(count >= 8, med, np.nan), np.nan]
    final = dict(static, **dynamic, legacy_px=legacy, middle=middle)
    require(static["ice_sq"].sum() <= base["ice_sq"].sum() + 1.e-4, "ice projection regression")
    for name in ("flow_px", "legacy_px", "two_px", "local_mm", "ice_mm", "nearby_mm", "equivalent_mm"):
        old, new = base[name], final[name]
        require(np.array_equal(np.isfinite(old), np.isfinite(new)), "lost metric support " + name)
        if name in ("flow_px", "legacy_px"):
            for limit in (1.5, 3.):
                require(not ((old < limit) & (new >= limit)).any(), "new adjacent alarm")
        if name in ("flow_px", "two_px", "local_mm"):
            require(np.nansum(new ** 2) <= np.nansum(old ** 2) + 1.e-6, "motion regression " + name)
            require(np.max(new[np.isfinite(new)], initial=0.) <= np.max(old[np.isfinite(old)], initial=0.) + 1.e-6,
                    "motion peak regression " + name)
    if not active.any():
        for key, arr in final.items():
            require(np.array_equal(arr, base[key], equal_nan=True), "frozen replay mismatch " + key)
    changed = np.bincount(a["frame"][np.abs(z["err"] - packet["err"]) > 1.e-7], minlength=len(c.pts))
    restored = np.bincount(a["frame"][(abs(z["err"]) >= 4.) & (abs(packet["err"]) < 4.)], minlength=len(c.pts))
    save_arrays(dest / (k + ".metrics.npz"), **final, pts=c.pts, active=active, changed=changed, recovered=restored)
    info = dict(shot=k, source=str(path), camera=digest(path), frames=len(c.pts), intervals=len(c.pts)-1,
                observations=len(a["frame"]), new_crossings=0, active=int(active.sum()), touched=touched,
                support_changes=int((changed > 0).sum()), **cost)
    save_json(dest / (k + ".json"), dict(summary=info, events=events))
    return info


def assemble(w, info):
    dest = w["result"]
    records, changed = [], []
    pack = replay.arrays(w["frozen"] / "export/camera.npz")
    require(list(pack["shot_ids"]) == list(w["shots"]) and np.array_equal(pack["native_time_base"], w["tb"])
            and str(pack["geometry_sha256"]) == w["field"], "source camera or time base changed")
    for k in w["shots"]:
        row = read(dest / "checked" / (k + ".json"))["summary"]
        require(digest(row["source"]) == row["camera"], "verified solution changed")
        records.append(row)
        if row["active"]:
            require(k in w["allowed"], "unauthorised shot")
            changed.append(k)
            with np.load(row["source"]) as data:
                require(np.array_equal(data["rig"], pack[k + "_rig"])
                        and np.array_equal(data["pts"], pack[k + "_pts"]), "rig or PTS changed")
                for src, name in (("ctrl", "controls"), ("dt", "dt"), ("first", "first")):
                    pack[k + "_" + name] = data[src]
    file = w["frozen"] / "export/camera.npz"
    if changed:
        (dest / "export").mkdir(exist_ok=True)
        file = dest / "export/camera.npz"
        save_arrays(file, **pack)
    with np.load(file) as actual:
        require(all(np.array_equal(actual[k], v) for k, v in pack.items()), "camera readback")
    csv_file(dest / "shots.csv", records)
    return records, changed, file


METRICS = ("ice_mm", "nearby_mm", "equivalent_mm", "flow_px", "angular_px", "legacy_px",
           "two_px", "two_angular_px", "local_mm", "speed_mps", "acceleration_mps2")


def metrics_table(name, mask, original, final):
    out = []
    for key in METRICS:
        x, y = original[key], final[key]
        same = mask & np.isfinite(x) & np.isfinite(y)
        r = dict(scope=name, metric=key, n=int(same.sum()), missing=int(mask.sum() - same.sum()),
                 lost=int((mask & np.isfinite(x) & ~np.isfinite(y)).sum()))
        if same.any():
            for label, a in (("before", x[same]), ("after", y[same])):
                for attr, v in zip(("med", "p95", "peak", "rms"), (*np.percentile(a, [50, 95, 100]), rms(a))):
                    r[label + "_" + attr] = float(v)
            if key.endswith("_px"):
                r.update(before_15=int((x[same] >= 1.5).sum()), after_15=int((y[same] >= 1.5).sum()),
                         before_30=int((x[same] >= 3.).sum()), after_30=int((y[same] >= 3.).sum()))
        out.append(r)
    return out


def cut_checks(names, prior, updated, edge):
    """Compare local registration offsets at each cut, never physical skater positions."""
    for left, right in zip(names, names[1:]):
        record = dict(left=left, right=right, last_pts=int(prior[left]["pts"][-1]),
                      first_pts=int(prior[right]["pts"][0]))
        left_sample = slice(-edge, None)
        right_sample = slice(0, edge)
        a = []
        for s, ix in ((left, left_sample), (right, right_sample)):
            samples = [np.column_stack([t[s]["east_mm"][ix], t[s]["north_mm"][ix]]) for t in (prior, updated)]
            use = np.isfinite(samples).all(axis=(0, 2))
            record[("left" if s == left else "right") + "_count"] = int(use.sum())
            if use.sum() >= 3:
                a.append(np.median(np.stack(samples)[:, use], axis=1))
        if len(a) == 2:
            record["before_mm"], record["after_mm"] = np.linalg.norm(a[0] - a[1], axis=1)
        yield record


def report(w, shots, changed, path):
    dest = w["result"]
    before, after, rows, metrics = {}, {}, [], []
    sites = replay.arrays(w["destination"] / "sites.npz")
    names = list(w["shots"])
    extra = ("local_x", "local_y", "static_dx", "static_dy", "east_mm", "north_mm", "local_scatter",
             "scatter", "rank", "leverage", "middle", "ice_sq")
    for k in names:
        orig = before[k] = read_reference(w, k)
        new = after[k] = replay.arrays(dest / "checked" / (k + ".metrics.npz"))
        active = new["active"]
        use = np.ones(len(active), bool)
        metrics.extend(metrics_table(k, use, orig, new))
        for j, event in enumerate(read(dest / "checked" / (k + ".json"))["events"]):
            lo, hi = event["first"], event["last"]
            window = maximum_filter1d((orig["pts"] >= lo) & (orig["pts"] <= hi), 13)
            metrics.extend(metrics_table(k + "." + str(j), window, orig, new))
        for j, stamp in enumerate(orig["pts"]):
            line = dict(shot=k, pts=int(stamp), time_s=round(stamp * w["tb"][0] / w["tb"][1], 8),
                        active=int(active[j]), changed=int(new["changed"][j]), recovered=int(new["recovered"][j]))
            for key in ("count", "good", "ice_n", "nearby_n", "dx_mm", "dy_mm", "flow_n", "two_n",
                        "within400", "no_range"):
                line[key] = orig[key][j]
            for key in METRICS + extra:
                line[key + "_before"], line[key + "_after"] = orig[key][j], new[key][j]
            rows.append({key: value if isinstance(value, str) or np.isfinite(value) else "" for key, value in line.items()})
    require(np.array_equal(sites["pts"], [r["pts"] for r in rows]), "incomplete PTS coverage")
    total = np.ones(len(rows), bool)
    joined = [{key: np.concatenate([data[k][key] for k in names]) for key in METRICS} for data in (before, after)]
    metrics.extend(metrics_table("all", total, *joined))
    metrics.extend(metrics_table("windows", np.array([bool(r["active"]) for r in rows]), *joined))
    cuts = list(cut_checks(names, before, after, max(3, round(.2 * w["tb"][1] / w["tb"][0] / w["step"]))))
    csv_file(dest / "cuts.csv", cuts)
    csv_file(dest / "metrics.csv", metrics)
    csv_file(dest / "exposures.csv", rows)
    totals = {name: sum(row[name] for row in shots) for name in ("observations", "good", "new_crossings",
              "recovered", "active", "touched", "support_changes", "frames", "intervals")}
    summary = dict(programme=w["scope"]["programme_id"], camera=str(path), sha256=digest(path),
                   frozen=w["ref_sha"], scene=w["field"], source=w["source_sha256"], shots=len(shots),
                   motion=str(sites["motion"]), packet=str(sites["packet"]), totals=totals,
                   ice_measurements=sum(int(r["ice_n"]) for r in rows), allowed=sorted(w["allowed"]),
                   changed=changed, time_base=w["tb"], supported_cuts=sum("after_mm" in r for r in cuts),
                   held_out=0, solver=digest(Path(solve.__file__)), validation=digest(Path(__file__)))
    save_json(dest / "summary.json", summary)
    print(summary["programme"], changed, totals, flush=True)


def audit(args, w, info):
    w["allowed"] = set(args.ground_refit or ())
    require(w["allowed"] <= set(info["shots"]), "unknown refit shot")
    sites = replay.arrays(w["destination"] / "sites.npz")
    path = args.ground_motion
    def verify_inputs():
        require(str(sites["motion"]) == digest(path)
                and str(sites["packet"]) == digest(path.parents[1] / "inputs/assoc/bundle.npz")
                and str(sites["camera"]) == w["ref_sha"] == digest(w["frozen"] / "export/camera.npz"),
                "upstream or motion changed")
    verify_inputs()
    w["result"] = w["destination"] / "final"
    (w["result"] / "checked").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(check_shot, w, k, item) for k, item in info["shots"].items()]
        for task in as_completed(jobs):
            row = task.result()
            print(row["shot"], row["frames"], row["recovered"], flush=True)
    records, changed, file = assemble(w, info)
    verify_inputs()
    report(w, records, changed, file)
    return 0
