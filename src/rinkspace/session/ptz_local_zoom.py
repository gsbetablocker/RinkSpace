"""Shared focal-local continuation with independent pre-retry pixel protection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
from scipy import sparse

from .. import ptz_storage
from ..review import ptz_replay as replay
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from . import ptz_resection as nav, ptz_curve_repair as curve, ptz_autofit as auto
from .ptz_experiment import save_arrays


def copy_input(src, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), "existing protected input " + str(path))
    mode = ptz_storage.link_or_copy(src, path, replace=False, verify=True)
    if mode != "hardlink":
        require(digest(src) == digest(path), "incomplete input copy")


def first_fit(w, args, mount, keys, dest):
    """Repeat the *original* fit from this run's navigation, never from an archive.

    The unconditioned lens can be invalid off the observed image. It is a witness
    for measured pixels only and cannot itself be promoted to the output.
    """
    from .ptz_reconstruct import measure_and_fit

    root = w["out"]
    folder = root / "upstream"
    view = dict(w, selected_mount=mount, out=dest, verify_lens=False)
    for h in ("closed", "verified", "solution", "reuse_groups", "marking_depth_mm", "calibrate_head"):
        view.pop(h, None)
    copy_input(root / "references/index.json", dest / "references/index.json")
    original = read(folder / "before_lens/navigation.json")
    for k in w["shots"]:
        if k not in keys:
            copy_input(root / (k + "_ink.npz"), dest / (k + "_ink.npz"))
            continue
        for suffix in ("_track.npz", "_matches.npz"):
            copy_input(root / (k + suffix), dest / (k + suffix))
        name = k + "_seed.npz"
        before = folder / name
        if not before.exists():
            before = folder / "before_lens" / name
        require(digest(before) == original[k]["original_sha256"], "lost pre-retry navigation")
        copy_input(before, dest / name)
    measure_and_fit(view, args, mount, 0.0, True)
    return view


def test_navigation(w, args, keys, report, envelope):
    """Check the conditioned continuation on original matches before accepting a refit."""
    from .ptz_reconstruct import check_navigation
    from .ptz_recovery import recover_navigation, scan_navigation
    from ..review.ptz_reconstruction import seed_camera

    folder = w["out"] / "upstream" / "local_seed" / w["selected_mount"]
    for k in keys:
        for suffix in ("_track.npz", "_matches.npz"):
            copy_input(w["out"] / (k + suffix), folder / (k + suffix))
    with np.load(w["out"] / (keys[0] + "_seed.npz")) as z:
        safe = [v["focal_min"] for v in report.values() if not v["unsafe_pts"]]
        limits = nav.zoom_limits(z["rig"], z["reference_focal"], safe, envelope[-1])
    nav.resect(dict(w, seed_output=folder, transition_limits=limits), args)
    view = dict(w, out=folder, shots={k: w["shots"][k] for k in keys})
    check_navigation(view, args)
    recover_navigation(view, args.workers)
    after, bounds = scan_navigation(view, keys)
    f = auto.field(w)
    for k in keys:
        c = seed_camera(view, k)
        flow = replay.motion(view, k, c, f)
        med = flow["flow_median"]
        intact = report[k]["focal_min"] >= limits[1]
        with np.load(folder / (k + "_seed.npz")) as trial, np.load(w["out"] / (k + "_seed.npz")) as base:
            same = np.array_equal(trial["rig"][:43], base["rig"])
            change = float(np.max(abs(trial["context_ptz"] - base["context_ptz"])))
        after[k].update(
            peak=float(np.max(med)), tail=float(np.max(med[-12:])), control_change=change, outside=bool(intact)
        )
        require(not intact or (same and after[k]["focal_min"] >= limits[1]), "moved local zoom support")
    lower = safety(c.rig, *bounds)
    require(lower >= 0.35, "unsafe local navigation")
    return dict(limits=limits.tolist(), minimum=lower, shots=after)


def safety(rig, low, high):
    """Conservative lower bound over log intervals, including unsampled interior extrema.

    Interval bounds on the Brown polynomial coefficients, sensor radius and
    tangential norm. Minimise both radial eigenvalues on every radius interval.
    """
    x = np.unique(
        np.clip(
            np.r_[np.linspace(np.log(low), np.log(high), 8193), rig[38], rig[43:45]], np.log(low), np.log(high)
        )
    )
    if len(x) == 1:
        return float(nav.lens_domain(rig, np.array([low]))[0][0])
    z = x - np.log(rig[24])
    h = np.maximum(rig[38] - x, 0.0) ** 2
    t = x - rig[43]
    basis = np.c_[np.ones_like(z), z, h]
    m = np.array([[31, 33, 35, 36], [32, 34, 32, 34], [39, 40, 41, 42]])
    coeff = rig[m].copy()
    coeff[1, 2:] = 0.0
    mean = basis @ coeff
    local = np.c_[np.ones_like(t), t, t * t] @ rig[45:].reshape(3, 4)
    factor = nav.lens_weight(x, *rig[43:45])[:, None]
    value = mean + factor * local
    # Bound the variation from the left endpoint by total variation of each monomial.
    width = np.diff(x)[:, None]
    source = np.abs(np.diff(basis, axis=0)) @ abs(coeff)
    dt = np.maximum(abs(t[:-1]), abs(t[1:]))[:, None]
    change = width * (abs(rig[49:53]) + 2 * dt * abs(rig[53:57]))
    bound = source + factor[:-1] * change + abs(np.diff(factor, axis=0)) * abs(local[:-1])
    a, b = (value[:-1, :2] - bound[:, :2]).T
    tang = np.linalg.norm(abs(value[:-1, 2:]) + bound[:, 2:], axis=1)
    _, radius, _ = nav.lens_domain(rig, np.exp(x))
    r = np.maximum(radius[:-1], radius[1:]) * np.exp(np.diff(x))

    def radial(u, v):
        q = np.clip(-u / np.where(v > 0.0, 2 * v, 1.0), 0.0, r * r)
        return np.minimum(np.minimum(0.0, r * r * (u + v * r * r)), np.where(v > 0.0, q * (u + v * q), 0.0))

    return float(np.min(1.0 + np.minimum(radial(a, b), radial(3 * a, 5 * b)) - 6 * tang * r))


def station_replay(f, a, c, station):
    """Reproject the measured material on the original branch, including print corners."""
    uv = np.empty_like(a["uv"], dtype=float)
    normal = np.empty_like(uv)
    for ii in auto.batches(a):
        xyz, derivative = f.at(f.keys[a["path"][ii[0]]], station[ii])
        q = c.project(f.core, a["frame"][ii], xyz, jac=True)
        require(not q["status"].any(), "unsupported pixel station")
        d = np.einsum("nij,nj->ni", q["jacobian_xyz"], derivative)
        normal[ii] = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        uv[ii] = a["uv"][ii] - q["uv"]
    err = np.where(a["fixed"], np.linalg.norm(uv, axis=1), np.sum(uv * normal, axis=1))
    require(np.isfinite(err).all(), "invalid projected normal")
    return dict(station=station, normal=normal, duv=uv, err=err)


def constraints(f, a, z, previous=None, trusted=None):
    m = auto.anchors(f, a, z)
    keep = abs(z["err"]) < 2.0
    if previous is not None:
        keep &= abs(previous) < 2.0
    if trusted is not None:
        keep &= trusted[a["frame"]]
        m["mass"] *= np.where(trusted[m["frame"]], 1.0, 0.001)
    m["guard"] = np.r_[keep, keep[a["fixed"]]]
    return m


def original_packet(w, k, f, reference):
    """Preserve every row, but do not pin lost sectors to a bad ray.

    A failed extrapolation may have placed a sliding station behind the
    corrected lens. Reseed only such stations on the same measured path.
    Keep all inconsistent rows available to the audit.
    """
    a, _, c = replay.packet(w, k)
    require(np.array_equal(reference.pts, c.pts), "changed protection clock")
    z = replay.arrays(auto.camera_path(w, k))
    motion = replay.motion(w, k, c, f)
    previous = z["err"].copy()
    m = auto.anchors(f, a, z)
    pos = reference.project(f.core, m["frame"], m["xyz"])
    invalid = pos["status"][: len(previous)] != 0
    require(not (invalid & a["fixed"]).any(), "failed old fixed point")
    s = z["station"].copy()
    s[invalid] = np.nan
    v = auto.residuals(f, a, reference, init=s, guard_print=True, guard_ring=True)
    require(np.isfinite(v["err"]).all(), "incomplete pre-retry observation replay")
    z.update(station=v["s"], normal=v["normal"], err=v["err"])
    trusted = np.r_[True, motion["flow_median"] <= 3.0]
    return dict(
        a=a,
        before=previous,
        station=v["s"],
        reference=v["err"],
        reseed=invalid,
        rows=constraints(f, a, z, previous, trusted),
        peak=float(motion["flow_median"].max()),
    )


def local_columns(f, c, m):
    """Four row-aware perturbations give all 12 columns by the chain rule."""
    frame = m["frame"]
    change = np.zeros((len(frame), 12))
    # Check at readout time, not just the nearest control or frame centre.
    uv = c.project(f.core, frame, m["xyz"])["uv"]
    t = c.time[frame] + c.rig[37] * (uv[:, 1] / 1079.0 - 0.5)
    logf = c.pose(f.core, t)["log_f"]
    select = logf < c.rig[44]
    ids = frame[select]
    if len(ids):
        x = logf[select] - c.rig[43]
        for j in range(4):
            p = c.rig.copy()
            p[45 + j] += 1.0e-6
            q = replace(c, rig=p).project(f.core, ids, m["xyz"][select])
            require(not q["status"].any(), "unsupported local lens derivative")
            slope = np.einsum("ij,ij->i", q["uv"] - uv[select], m["n"][select]) * 1.0e6
            change[select, j::4] = slope[:, None] * np.c_[np.ones_like(x), x, x * x]
    return sparse.csr_matrix(change)


def solve_step(f, cams, data, target):
    """One global lens block, per-shot continuous PTZ and native motion links."""
    systems = {k: curve.drift_system(c, c, f, data[k]["tracks"], weight=0.45) for k, c in cams.items()}
    priors = []
    gradients = []
    sections = {}
    start = 0
    for k, c in cams.items():
        H, g, _ = systems[k]
        D = nav.difference(len(c.ctrl))
        priors.append(4.0 * H + 0.002 * D.T @ D + sparse.eye(len(g)) * 0.00008)
        gradients.append(4.0 * g)
        sections[k] = slice(start, start + len(g))
        start += len(g)
    prior = 1.0 / (np.array([0.012, 0.024, 0.002, 0.002])[:, None] * np.array([1, 5, 25])).T.ravel() ** 2
    H = sparse.block_diag([*priors, sparse.diags(prior)], format="csr")
    rig = next(iter(cams.values())).rig
    g = np.concatenate([*gradients, prior * (rig[45:] - target[45:])])
    limits = []
    for k, c in cams.items():
        sl = sections[k]
        group = [(m, m) for m in data[k]["rows"]]
        for m, B, err, mass, prev in curve.absolute_rows(c, c, f, systems[k][2], group):
            n = len(err)
            A = sparse.hstack(
                [
                    sparse.csr_matrix((n, sl.start)),
                    B,
                    sparse.csr_matrix((n, start - sl.stop)),
                    local_columns(f, c, m),
                ],
                format="csr",
            )
            keep = m["guard"]
            if m.get("paired_centre"):
                A = (A[::2] + A[1::2]) * 0.5
                err = (err[::2] + err[1::2]) * 0.5
                mass, prev, keep = mass[::2], prev[::2], keep[::2]
            ww = mass * 0.08 / (1.0 + (prev / 2.5) ** 2)
            H = H + A.T.multiply(ww) @ A
            g += A.T @ (ww * (err + 0.75 * prev))
            bound = np.minimum(3.1, np.abs(prev) + 1.05)
            limits.append((A[keep], err[keep], bound[keep], 4.0 * np.maximum(mass[keep], 0.02)))
    dx = curve.bounded_drift(H, g, limits)
    return {k: dx[s].reshape(-1, 3) / systems[k][2] for k, s in sections.items()}, dx[start:]


def evaluate(f, cams, data, w):
    report = {}
    for k, c in cams.items():
        focal, margin = nav.trajectory_domain(c, f)
        limits = focal_bounds(c)
        low = safety(c.rig, *limits)
        if min(low, float(margin.min())) < 0.35:
            return None
        motion = replay.motion(w, k, c, f)
        if not motion["flow_valid"].all() or not np.isfinite(motion["flow_median"]).all():
            return None
        y = station_replay(f, data[k]["a"], c, data[k]["z"]["station"])
        old = data[k]["old"]
        v = station_replay(f, old["a"], c, old["station"])
        bad = []
        for item, m in zip([y, v], data[k]["rows"]):
            keep = m["guard"][: len(item["err"])]
            bad.append(int(np.sum(keep & (abs(item["err"]) >= 4.0))))
        report[k] = dict(
            peak=float(motion["flow_median"].max()),
            tail=float(motion["flow_median"][-12:].max()),
            margin=low,
            p95=float(np.percentile(abs(y["err"]), 95)),
            crossings=bad,
            min_focal=limits[0],
            max_focal=limits[1],
        )
    return report


def refine(w, f, data, target):
    cams = {k: replace(v["c"], rig=target) for k, v in data.items()}
    trace = []
    accepted = []
    for iteration in range(3):
        delta, lens = solve_step(f, cams, data, target)
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            rig = next(iter(cams.values())).rig.copy()
            rig[45:] += step * lens
            trial = {k: replace(c, rig=rig, ctrl=c.ctrl + step * delta[k]) for k, c in cams.items()}
            item = evaluate(f, trial, data, w)
            trace.append(dict(iteration=iteration, scale=step, shots=item))
            if item is not None:
                break
        if item is None:
            break
        cams = trial
        peak = max(m["peak"] for m in item.values())
        hot = sum(sum(m["crossings"]) for m in item.values())
        if not hot and peak <= 1.50:
            accepted.append((peak, len(trace) - 1, cams))
    if not accepted:
        return None, trace, None
    _, index, cams = min(accepted, key=lambda item: item[:2])
    return cams, trace, index


def protected_controls(w, k, f, old, candidate):
    """Restore unaffected cubic controls, except at independently bad flow pairs.

    Leave space for PTZ readjustment in the shoulders of the C2 lens window.
    A sector pulse disappearing through lost support is a failed trial.
    """
    from .ptz_recovery import taper
    from scipy.ndimage import maximum_filter1d

    require(
        old.first == candidate.first
        and old.dt == candidate.dt
        and np.array_equal(old.time, candidate.time)
        and len(old.ctrl) == len(old.time) + 4,
        "control basis",
    )
    original = replay.motion(w, k, old, f)
    bad = np.r_[False, original["flow_median"] > 1.5]

    def shoulder(mask, width, half):
        return np.pad(taper(maximum_filter1d(mask, width), half), (2, 2), "edge")

    window = nav.lens_weight(old.ctrl[:, 2], np.mean(candidate.rig[43:45]), candidate.rig[44])
    gain = np.maximum(shoulder(bad, 7, 8), window)
    log = []
    for _ in range(4):
        c = replace(candidate, ctrl=old.ctrl + gain[:, None] * (candidate.ctrl - old.ctrl))
        r = replay.motion(w, k, c, f)
        previous = original["reversal_alarm"]
        lost = previous & ~np.isfinite(r["reversal_delta"])
        risk = ((r["reversal_alarm"] & ~previous) | lost).any(1) & (window[2:-2] == 0.0)
        log.append(
            dict(peak=float(np.max(r["flow_median"])), lost=int(lost.sum()), risk_pts=c.pts[risk].tolist())
        )
        if not risk.any():
            break
        gain = np.maximum(window, gain * (1.0 - 0.5 * shoulder(risk, 5, 6)))
    return c, log


def upstream_data(w, prior, k, f):
    a, seed_cam, c = replay.packet(w, k)
    z = replay.arrays(auto.camera_path(w, k))
    old = original_packet(prior, k, f, c)
    idx, pairs, _ = nav.shot_flow(w, k, c)
    return dict(
        a=a,
        c=c,
        z=z,
        seed=seed_cam,
        old=old,
        rows=[constraints(f, a, z), old["rows"]],
        tracks=curve.reconstruction_tracks(idx, pairs, c),
    )


def changed_camera(item, f, c):
    z = item["z"].copy()
    y = station_replay(f, item["a"], c, z["station"])
    scale = np.exp(item["seed"].ctrl[:, 2])
    mag = np.c_[scale, scale, np.full_like(scale, 800.0)]
    delta = (c.ctrl - item["seed"].ctrl) * mag
    z.update(
        y,
        rig=c.rig,
        ctrl=c.ctrl,
        delta_px=delta.reshape(z["delta_px"].shape),
        upstream_objective=z.pop("cost"),
        protected_zoom=True,
    )
    return z


def archive_differences(path, k, f, old, c):
    """Keep every projection, including the rows that disagreed before the correction."""
    v = station_replay(f, old["a"], c, old["station"])
    guard = old["rows"]["guard"][: len(old["before"])]
    changed = (abs(old["before"]) < 2.0) & (abs(v["err"]) >= 4.0)
    a = old["a"]
    save_arrays(
        path / (k + ".audit.npz"),
        pts=a["pts"],
        path=a["path"],
        row=a["row"],
        uv=a["uv"],
        station=old["station"],
        previous=old["before"],
        reference=old["reference"],
        after=v["err"],
        guard=guard,
        reseed=old["reseed"],
        crossed=changed,
    )
    return dict(
        total=len(guard),
        protected=int(guard.sum()),
        protected_worse=int((guard & changed).sum()),
        all_worse=int(changed.sum()),
        reseeded=int(old["reseed"].sum()),
    )


def compare_upstream(w, prior, k, f, data, c, dest):
    from ..review.ptz_comparison import severe_local

    a, seed_cam, original = replay.packet(prior, k)
    before = auto.inspect(prior, k, f, a, seed_cam, original)
    other = dict(w, solution=dest)
    save_arrays(auto.camera_path(other, k), **changed_camera(data, f, c))
    after = auto.inspect(other, k, f, data["a"], data["seed"], c)
    previous, current = auto.signals(before), auto.signals(after)
    changes = auto.compare_values(previous, current)
    severe = severe_local(previous, current, w["step"])
    from ..review.ptz_protection import inspect_bands, all_columns

    bands = inspect_bands(w, f, original, c, severe)
    all_columns(dest / (k + ".conflicts.csv"), bands)
    return dict(
        before=before["info"],
        after=after["info"],
        severe=severe,
        lost=changes["missing"],
        new=changes["new"],
        regressions=changes["regressions"],
        replay=archive_differences(dest, k, f, data["old"], c),
    )


def copy_branch(root, source, backup, k):
    """Retain the unselected branch and all evidence SHA bindings, including ink votes."""
    for folder in (Path("."), Path("bundle"), Path("refined"), Path("solution")):
        for src in (source / folder).glob(k + "*.npz"):
            if src.name not in (k + ".npz",) and not src.name.startswith(k + "_"):
                continue
            name = folder / src.name
            if src.name.endswith(("_matches.npz", "_track.npz")):
                require(digest(root / name) == digest(src), "changed motion correspondence")
                continue
            if (root / name).exists():
                copy_input(root / name, backup / name)
            mode = ptz_storage.link_or_copy(src, root / name, replace=True, verify=True)
            if mode != "hardlink":
                require(digest(root / name) == digest(src), "incomplete branch copy")


def select_mount(w, args, mount, entry, prior):
    """Compare before publishing any new cold camera. No per-shot lens substitutions."""
    root = w["out"]
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    folder = root / "upstream" / "protected" / mount
    dest = folder / "local"
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(mount=mount, limits=entry["local"]["limits"], unchanged={}, affected={}, decision="pending")
    report = folder / "comparison.json"
    keys = [k for k, s in w["shots"].items() if s["mount"] == mount]
    base = {}
    active = {}
    for k in keys:
        _, _, cam = replay.packet(prior, k)
        base[k] = cam
        require(np.array_equal(cam.rig, base[keys[0]].rig), "split prior")
        if min(np.exp(cam.ctrl[:, 2])) < info["limits"][1] or entry["before"][k]["unsafe_pts"]:
            active[k] = upstream_data(w, prior, k, f)
    require(active, "missing unsafe camera")
    target = nav.localized_rig(cam.rig, next(iter(active.values()))["c"].rig, info["limits"])
    candidate, history, index = refine(w, f, active, target)
    info.update(iterations=history, selected=index)
    save_json(report, info)
    if candidate is None:
        info.update(decision="hold", reason="no safe joint step")
        save_json(report, info)
        return info
    for k in candidate:
        candidate[k], log = protected_controls(w, k, f, base[k], candidate[k])
        info["affected"][k] = dict(controls=log)
    metric = evaluate(f, candidate, active, w)
    if metric is None or any(t["peak"] > 1.5 or sum(t["crossings"]) for t in metric.values()):
        info.update(decision="hold", reason="failed protection after restricting controls", checks=metric)
        save_json(report, info)
        return info

    rig = next(iter(candidate.values())).rig
    bounds = []
    unresolved = []
    for k, original in base.items():
        if k in candidate:
            cam = candidate[k]
            record = compare_upstream(w, prior, k, f, active[k], cam, dest)
            info["affected"][k].update(record, checks=metric[k])
            if record["lost"] or record["severe"] or record["replay"]["protected_worse"]:
                unresolved.append(k)
        else:
            cam = replace(original, rig=rig)
            a, _, _ = replay.packet(prior, k)
            z = replay.arrays(auto.camera_path(prior, k))
            # Every cubic value lies inside the convex hull of the corresponding controls.
            require(
                np.min(original.ctrl[:, 2]) >= rig[44] and np.array_equal(z["rig"], rig[:43]),
                "unsupported focal overlap",
            )
            replay.reproject(f, a, cam, z)
            z.update(rig=rig, protected_zoom=True)
            save_arrays(dest / (k + ".npz"), **z)
            info["unchanged"][k] = dict(
                rows=len(z["err"]),
                controls_identical=True,
                lens_change=0.0,
                camera=digest(auto.camera_path(prior, k)),
            )
        require(np.array_equal(cam.rig, rig), "inconsistent protected zoom")
        focal, margin = nav.trajectory_domain(cam, f)
        require(margin.min() >= 0.35, "trajectory safety")
        bounds.extend(focal_bounds(cam))
    if unresolved:
        from ..review.ptz_batch import raw_values
        from ..review.ptz_comparison import severe_local
        from ..review.ptz_protection import inspect_bands

        details = {k: inspect_bands(w, f, base[k], candidate[k], info["affected"][k]["severe"]) for k in active}
        branch, log = try_centres(w, f, active, candidate, details, target)
        info["reconsidered"] = log
        if branch is not None:
            # Evaluate each physical trial for the entire installation. A worse source
            # address cannot be compensated by a better average on other materials.
            for level in (1.0, 0.5):
                checked = folder / ("centres" if level == 1.0 else "reduced")
                checked.mkdir()
                update = {}
                reasons = {}
                step = {
                    k: replace(
                        c,
                        ctrl=c.ctrl + level * (branch[k].ctrl - c.ctrl),
                        rig=c.rig + level * (branch[k].rig - c.rig),
                    )
                    for k, c in candidate.items()
                }
                test = evaluate(f, step, active, w)
                if test is None or any(t["peak"] > 1.5 or sum(t["crossings"]) for t in test.values()):
                    log.append(dict(retry=level, checks=test, decision="unsafe"))
                    continue
                for k, c in step.items():
                    delta = compare_upstream(w, prior, k, f, active[k], c, checked)
                    update[k] = dict(delta, controls=info["affected"][k]["controls"], checks=test[k])
                    limit = w["print_groups"]["alarm_px"]
                    old = raw_values(folder, k, dest.name, info["affected"][k]["after"], limit)
                    new = raw_values(folder, k, checked.name, delta["after"], limit)
                    change = auto.compare_values(old, new)
                    severe = severe_local(old, new, w["step"])
                    if change["missing"] or change["new"] or severe or change["excess_gain"] <= 0.0:
                        reasons[k] = dict(
                            lost=change["missing"], new=change["new"], severe=severe, gain=change["excess_gain"]
                        )
                log.append(
                    dict(retry=level, checks=test, decision="reject" if reasons else "accept", reason=reasons)
                )
                if not reasons:
                    info["first"] = info["affected"]
                    info["affected"] = update
                    candidate = step
                    rig = next(iter(step.values())).rig
                    for k in keys:
                        if k not in active:
                            z = replay.arrays(dest / (k + ".npz"))
                            z.update(rig=rig)
                            save_arrays(checked / (k + ".npz"), **z)
                    dest = checked
                    unresolved = [k for k, item in update.items() if item["lost"] or item["severe"]]
                    bounds.extend(v[x] for v in test.values() for x in ("min_focal", "max_focal"))
                    break
    info["selection"] = dest.name
    info["minimum"] = safety(rig, min(bounds), max(bounds))
    require(info["minimum"] >= 0.35, "continuous lens margin")
    info.update(decision="working_with_conflicts" if unresolved else "accept", unresolved=unresolved)
    save_json(report, info)
    # This is a reversible working selection. A conflict cannot pass the release gate.
    backup = folder / "global"
    journal = read(root / "upstream/navigation.json")
    first = read(root / "upstream/before_lens/navigation.json")
    for stage in ("bundle", "refined", "solution"):
        relative = Path(stage) / (mount + ".json")
        copy_input(root / relative, backup / relative)
    for k in keys:
        name = Path("solution") / (k + ".npz")
        if k not in active:
            copy_branch(root, prior["out"], backup, k)
            journal[k] = dict(
                first[k],
                selected_sha256=digest(root / (k + "_seed.npz")),
                protected=True,
                trial=journal[k],
                lens_retry=True,
                before_lens=first[k],
            )
        else:
            copy_input(root / name, backup / name)
            for suffix in ("_ink.npz", "_seed.npz", "_final_data.npz"):
                copy_input(root / (k + suffix), backup / (k + suffix))
        mode = ptz_storage.link_or_copy(dest / (k + ".npz"), root / name, replace=True, verify=True)
        if mode != "hardlink":
            require(digest(root / name) == digest(dest / (k + ".npz")), "selected camera copy")
    for stage in ("bundle", "refined", "solution"):
        relative = Path(stage) / (mount + ".json")
        original = read(prior["out"] / relative)
        current = read(backup / relative)
        merged = {k: (current if k in active else original)["inputs"][k] for k in keys}
        save_json(
            root / relative,
            dict(
                original,
                inputs=merged,
                branches=dict(original=str(prior["out"] / relative), wide=str(backup / relative)),
                protected_zoom=str(report),
                shared_solution=stage == "solution",
            ),
        )
    save_json(root / "upstream/navigation.json", journal)
    return info


def protect_mounts(w, args):
    root = w["out"] / "upstream"
    for mount, entry in read(root / "lens.json").items():
        if entry["decision"] != "recomputed":
            continue
        keys = [k for k, s in w["shots"].items() if s["mount"] == mount]
        prior = first_fit(w, args, mount, keys, root / "protected" / mount / "original")
        info = select_mount(w, args, mount, entry, prior)
        print(mount, "zoom protection", info["decision"], list(info["affected"]), flush=True)
        require(info["decision"] != "hold", "unsafe upstream replacement, see protected comparison")


def band_rows(f, cam, details):
    """A centre is ONE constraint. Allow the chord and both endpoints to vary independently.

    Coordinates at horizontal extrema are used for the derivative only. The
    target is a measured centre shift, never two invented endpoint readings.
    """
    by_label = {v["label"]: i for i, v in enumerate(f.paths.values())}
    frame, xyz, shift = [], [], []
    for d in details:
        if d["cause"] != "projection_conflict" or d["local_clipped"]:
            continue
        i = int(np.searchsorted(cam.pts, d["pts"]))
        target = d["common_local"]
        if min(abs(target), abs(d["local_arc_dx"])) < 8 or target * d["local_arc_dx"] <= 0:
            continue
        pid = by_label[d["material"]]
        points = f.exact(f.keys[pid], np.arange(256) / 256.0)
        pos = cam.project(f.core, np.full(len(points), i), points)
        if pos["status"].any():
            continue
        u = pos["uv"][:, 0]
        index = [np.argmin(u), np.argmax(u)]
        frame.extend([i, i])
        xyz.extend(points[index])
        shift.extend([target, target])
    if not frame:
        return None
    frame, xyz = np.array(frame), np.array(xyz)
    uv = cam.project(f.core, frame, xyz)["uv"]
    uv[:, 0] += shift
    return dict(
        frame=frame,
        xyz=xyz,
        uv=uv,
        n=np.tile([1.0, 0.0], (len(frame), 1)),
        mass=np.full(len(frame), 8.0),
        base=np.zeros(len(frame)),
        guard=np.zeros(len(frame), bool),
        paired_centre=True,
    )


def try_centres(w, f, data, cams, bands, prior):
    """One joint branch with corroborated whole-band centres. Reject a bad local trade."""
    enriched = {}
    for k, c in cams.items():
        m = band_rows(f, c, bands[k])
        enriched[k] = dict(data[k], rows=data[k]["rows"] + ([m] if m is not None else []))
    if not any(len(enriched[k]["rows"]) > len(data[k]["rows"]) for k in cams):
        return None, []
    delta, lens = solve_step(f, cams, enriched, prior)
    log = []
    for scale in (1.0, 0.5, 0.25, 0.125):
        rig = next(iter(cams.values())).rig.copy()
        rig[45:] += scale * lens
        trial = {
            k: replace(
                c,
                rig=rig,
                ctrl=c.ctrl
                + scale * delta[k] * nav.lens_weight(c.ctrl[:, 2], np.mean(rig[43:45]), rig[44])[:, None],
            )
            for k, c in cams.items()
        }
        check = evaluate(f, trial, data, w)
        entry = dict(fraction=scale, checks=check, decision="unsafe")
        log.append(entry)
        if check is None or any(t["peak"] > 1.50 or sum(t["crossings"]) for t in check.values()):
            continue
        entry["decision"] = "no_joint_improvement"
        # The centre Jacobian is just a proposal. Check source evidence again before adoption.
        passed = True
        entry["predicted"] = {}
        for k, c in trial.items():
            if len(enriched[k]["rows"]) == len(data[k]["rows"]):
                continue
            q = enriched[k]["rows"][-1]

            def err(cam):
                dx = (cam.project(f.core, q["frame"], q["xyz"])["uv"] - q["uv"])[:, 0]
                return np.abs(dx.reshape(-1, 2).mean(axis=1))

            a, b = err(cams[k]), err(c)
            entry["predicted"][k] = dict(before=a.tolist(), after=b.tolist())
            if not np.all(b <= a + 0.1) or np.max(b) >= np.max(a) - 0.5:
                passed = False
        if passed:
            entry["decision"] = "recheck"
            return trial, log
    return None, log


def focal_bounds(c):
    """Exact cubic extrema on the live readout span, excluding unused padding knots."""
    from scipy.interpolate import BSpline, PPoly

    knots = np.arange(-2, len(c.ctrl) + 2, dtype=float)
    cubic = BSpline(knots, c.ctrl[:, 2], 3, extrapolate=False)
    half = abs(c.rig[37]) * 0.5
    lo, hi = (np.array([c.time[0] - half, c.time[-1] + half]) - c.first) / c.dt
    require(1.0 <= lo <= hi <= len(c.ctrl) - 2, "unsupported row span")
    roots = PPoly.from_spline(cubic).derivative().roots(extrapolate=False)
    sample = np.r_[lo, hi, roots[(roots > lo) & (roots < hi)]]
    values = np.exp(cubic(sample))
    require(np.isfinite(values).all(), "invalid continuous zoom")
    return float(values.min()), float(values.max())
