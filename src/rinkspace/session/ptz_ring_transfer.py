"""Matched field and zoom contrasts on native exposures, with a physical camera replay."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from ..storage import AssetStore
from . import ptz_ring_controls as control, ptz_ice_contact as contact
from . import ptz_panel_depth as base, ptz_resection as resection, ptz_ring_scale as ring
from ..review import ptz_ring_transfer as image
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_replay import arrays


def unpack(a):
    c = resection.Camera(**{k: a[k] for k in ("pts", "time", "ctrl", "first", "dt", "rig")})
    z, data = ({k[2:]: v for k, v in a.items() if k.startswith(prefix)} for prefix in ("z_", "m_"))
    return c, z, NS(**data)


def check(g, a, cfg):
    c, z, data = unpack(a)
    good, valid, admit = image.post_test(a["checks"], a["phase"], cfg["screen"])
    ok = a["checks"][:, 5] > 0
    r = control.ends(z)
    if not admit:
        r.reason[:] = "unconfirmed_view"
    else:
        r.reason[~ok[z["ends"][:, 0].astype(int)]] = "weak_pose"
    r = control.certify(g, c, z, r)
    stats = dict(
        poses=int(ok.sum()),
        visible=int(valid.sum()),
        votes=int(good.sum()),
        admitted=int(admit),
        tips=int(r.ok.sum()),
        pairs=len(r.pairs),
        status="fitted" if admit else "unconfirmed_view",
    )
    if valid.any():
        stats["phase"], stats["difference"] = np.median(a["phase"][valid, :2], axis=0)
    return c, z, data, r, stats


def indicator(g, camera, data):
    p = camera.project(g.core, data.frame, data.xyz)
    require(not p["status"].any() and np.isfinite(p["uv"]).all(), "lost print address")
    return data.delta + np.sum((data.uv - p["uv"]) * data.n, axis=1)


def resection_at(g, c, rig, marks, data, tb):
    """Keep identical print addresses and measured normals when changing the mount/readout."""
    centres = np.array([marks[marks[:, 6] == k, :3].mean(0) for k in (0, 5)])
    p = c.pose(g.core, c.time)
    state = np.column_stack([p[k] for k in ("pan", "tilt", "log_f")])
    target = image.corners.project(g, c.rig, state, centres)
    for _ in range(5):
        current = image.corners.project(g, rig, state, centres)
        jac = np.stack(
            [(image.corners.project(g, rig, state + u, centres) - current) * 1.0e6 for u in np.eye(3) * 1.0e-6], -1
        ).reshape(-1, 4, 3)
        live = np.unique(data.frame)
        require(np.isfinite(jac[live]).all(), "no visible print reference")
        state[live] += np.einsum("nij,nj->ni", np.linalg.pinv(jac[live]), (target - current)[live].reshape(-1, 4))
    camera = resection.spline(c.pts, tb, rig, state)
    scale = np.array([10000.0, 10000.0, 1000.0])
    for _ in range(6):
        y = indicator(g, camera, data)
        J = (
            np.column_stack(
                [
                    (y - indicator(g, replace(camera, ctrl=camera.ctrl + u), data)) * 1.0e7
                    for u in np.eye(3) * 1.0e-7
                ]
            )
            / scale
        )
        w = np.minimum(data.quality / 20.0, 1.0) / (1.0 + (y / 1.8) ** 2)
        h, b = resection.blocks(len(c.pts), data.frame, J[:, None], y[:, None], w)
        state += np.linalg.solve(h + 0.1 * np.eye(3), b[..., None])[..., 0] / scale
        camera = resection.spline(c.pts, tb, rig, state)
    return camera


def alternatives(job, data, marks, tb, rig):
    # Isolate the timing change from the other intrinsics and installation parameters.
    c = job.c
    fast = c.rig.copy()
    fast[37] = rig[37]
    return {
        name: resection_at(job.g, c, r, marks, data, tb)
        for name, r in (("refit", c.rig), ("timing", fast), ("alternate", rig))
    }


def wall_stats(data, err):
    result = {}
    for j in np.unique(data.frame):
        k = (data.frame == j) & (abs(data.n[:, 0]) >= 0.82)
        if k.sum() >= 12:
            result[j] = np.median(err[k] / data.n[k, 0])
    return result


def direct(job, z, r, series, block, name, data=None, variants=None):
    """Measured-minus-projected pixel convention. Preserve each side and each native clock."""
    c, g = job.c, job.g
    tip = control.tangent(job, z, r)
    if tip is None:
        return [], None
    pose = c.pose(g.core, c.time)
    focal = pose["fx"]
    # At a tangent the station derivative vanishes. Use the local sensor velocity at fixed world XYZ.
    uv = c.project(g.core, tip.j, tip.xyz)["uv"]
    dt = np.where(tip.j == len(c.pts) - 1, -1.0e-5, 1.0e-5)
    moved = c.project(g.core, tip.j, tip.xyz, times=c.time[tip.j] + dt)
    require(not moved["status"].any(), "invalid tangent velocity")
    vx = (moved["uv"][:, 0] - uv[:, 0]) / dt
    rate = np.gradient(np.log(focal), c.time) if (np.diff(c.time) > 0).all() else np.zeros_like(focal)
    both = set(tip.pairs.ravel())
    obs = [
        dict(
            series=series,
            block=block,
            name=name,
            pts=int(c.pts[j]),
            frame=int(j),
            side=int(tip.side[k]),
            paired=int(k in both),
            x=tip.x[k],
            y=uv[k, 1],
            f=focal[j],
            dx=tip.err[k],
            chord=tip.chord[k],
            vx=vx[k],
            zoom_s=rate[j],
            dx10k=tip.err[k] * 1.0e4 / focal[j],
        )
        for k, j in enumerate(tip.j)
    ]
    if data is not None:
        for mode, cam in dict(prior=c, **(variants or {})).items():
            err = control.tangent_error(job, cam, tip, g)
            photo = indicator(g, cam, data)
            offsets = wall_stats(data, photo)
            for k, (row, j) in enumerate(zip(obs, tip.j)):
                if mode != "prior":
                    row[mode] = err[k]
                if j in offsets:
                    row[mode + "_print_x"] = offsets[j]
                row[mode + "_print_abs"] = np.median(abs(photo[data.frame == j]))
    return obs, tip


def harmonize(job, points, pair, marks):
    """Transfer the exact measured endpoint to common print-only cameras on programme clocks."""
    if not points:
        return
    c, g = job.c, job.g
    d = next(row for row in job.data if row.name == "current")
    eligible = (d.group == 2) & ~d.fixed & (d.weight > 0.0)
    ii = np.flatnonzero(eligible)
    if not len(ii):
        return
    ids = [d.g.keys[k].split("::")[0] for k in d.pid[ii]]
    _, groups = np.unique(ids, return_inverse=True)
    # No original ice correspondence or PTZ penalty participates in this diagnostic refit.
    data = NS(
        frame=d.j[ii],
        group=groups + 10,
        xyz=d.xyz[ii],
        uv=d.uv[ii],
        n=d.n[ii],
        delta=np.zeros(len(ii)),
        quality=20.0 * np.minimum(d.weight[ii] / np.median(d.weight[ii]), 1.0),
    )
    t = np.array([p["frame"] for p in points])
    use = np.isin(data.frame, np.unique((t[:, None] + np.arange(-2, 3)).ravel()))
    data = NS(**{k: v[use] for k, v in vars(data).items()})
    if not len(data.frame):
        return
    checks = []
    for key, rig in pair.items():
        cam = resection_at(g, c, rig, marks, data, job.v.w["tb"])
        err = indicator(g, cam, data)
        ok = image.support(data.frame, data.group, data.n, data.uv, err, len(c.pts))[:, 5] > 0
        checks.append(ok[t])
        offsets = wall_stats(data, err)
        q = control.tangent_error(job, cam, job.tip, g)
        pose = cam.pose(g.core, cam.time)
        for i, row in enumerate(points):
            row[key] = q[i]
            row[key + "_f"] = pose["fx"][t[i]]
            if t[i] in offsets:
                row[key + "_print_x"] = offsets[t[i]]
    for r, trusted in zip(points, np.logical_and.reduce(checks)):
        r["wall_ok"] = int(trusted)


def nearby(points, j, x, y, pid, labels):
    """Independent near-line residuals remain vertical. Never turn a flat line into a horizontal point."""
    for row in points:
        take = np.flatnonzero((j == row["frame"]) & (abs(x - row["x"]) <= 325.0))
        if len(take):
            k = take[np.argmin(abs(x[take] - row["x"]))]
            row.update(line=labels[int(pid[k])], line_x=x[k], line_dy=y[k])


def print_rows(job, points):
    d = next(row for row in job.data if row.name == "current")
    k = (d.group == 2) & ~d.fixed & (abs(d.n[:, 0]) >= 0.82)
    uv = job.c.project(job.g.core, d.j[k], d.xyz[k])
    require(not uv["status"].any(), "lost programme print")
    y = (d.n[k] * (d.uv[k] - uv["uv"])).sum(1) / d.n[k, 0]
    for row in points:
        h = d.j[k] == row["frame"]
        if h.sum() >= 12:
            row["prior_print_x"] = np.median(y[h])
            row["prior_print_abs"] = np.median(abs(y[h]))


def neighbours(g, c, v, points, spec):
    z = ring.image.capture(v, g, c, spec)
    if z is None:
        return
    ok = ring.line_mask(z)[1] & (z["line_y"] > z["edge"][z["line"], 3])
    k = z["line"][ok]
    nearby(points, z["frame"][k], z["x"][k], z["score"][ok, 0], z["pid"][ok], spec["lines"])


def standardized(raw):
    """One common rig and print-only pan/tilt/zoom, for comparisons across both clocks."""
    out = []
    for a in raw:
        if a["series"] == "replay":
            out.append(a)
        elif a.get("wall_ok"):
            delta = a["reference"] - a["dx"]
            out.append(
                dict(
                    a,
                    dx=a["reference"],
                    chord=a["chord"] + delta,
                    f=a["reference_f"],
                    prior_print_x=a.get("reference_print_x"),
                )
            )
    return out


def match(points, cfg, axis, within, series):
    """Match same physical end only. Rank by nuisance distances before looking at residuals."""
    if not points:
        return []
    x, y, f, s = np.array([[a[k] for k in ("x", "y", "f", "side")] for a in points]).T
    group = np.array([a["block"] for a in points])
    if series == "common_motion":
        speed = np.array([p["vx"] for p in points])
        rate = np.array([p["zoom_s"] for p in points])
    matches = []
    for i, a in enumerate(points):
        same = (group == group[i]) == within
        if series == "common_motion":
            same &= (abs(speed - speed[i]) <= cfg["motion_px_s"]) & (abs(rate - rate[i]) <= cfg["motion_log_s"])
        dy = abs(y - y[i]) / cfg["y_px"]
        dx = (x - x[i]) / cfg["x_px"]
        df = np.log(f / f[i]) / np.log1p(cfg["relative_f"])
        if axis == "position":
            other = df
            changes = x - x[i] >= cfg["move_px"]
        else:
            other = dx
            changes = f >= (1.0 + cfg["zoom"]) * f[i]
        live = np.flatnonzero((s == s[i]) & same & (dy <= 1.0) & (abs(other) <= 1.0) & changes)
        matches.extend((dy[k] ** 2 + other[k] ** 2, i, k) for k in live)
    result, used = [], set()
    for cost, i, k in sorted(matches):
        a, b = points[i], points[k]
        pair = {(p["name"], p["pts"]) for p in (a, b)}
        if len(pair) < 2 or pair & used:
            continue
        used.update(pair)
        row = dict(
            series=series,
            axis=axis,
            scope="within" if within else "across",
            side=a["side"],
            a=a["name"],
            a_pts=a["pts"],
            b=b["name"],
            b_pts=b["pts"],
            block_a=a["block"],
            block_b=b["block"],
            x_a=x[i],
            x_b=x[k],
            y_a=y[i],
            y_b=y[k],
            f_a=f[i],
            f_b=f[k],
            offset=x[k] - x[i],
            ratio=f[k] / f[i],
            speed=b["vx"] - a["vx"],
            rate=b["zoom_s"] - a["zoom_s"],
        )
        for key in ("dx", "chord", "alternate", "timing", "prior_print_x", "line_dy"):
            if a.get(key) is None or b.get(key) is None or (key == "line_dy" and a["line"] != b["line"]):
                continue
            row[key] = b[key] - a[key]
            row[key + "_10k"] = 1.0e4 * (b[key] / f[k] - a[key] / f[i])
        result.append(row)
    return result


def regression(points, value, normalized, adjust, series):
    """Within sequence and end. Report sensitivity to removing a sequence, not an IID error bar."""
    rows = [p for p in points if value in p]
    if len(rows) < 8:
        return
    a = np.array(
        [
            [
                p["x"] / 500.0,
                np.log(p["f"]) / np.log(1.2),
                p["y"] / 100.0,
                p["vx"] / 1000.0,
                p["zoom_s"],
                p[value] * (1.0e4 / p["f"] if normalized else 1.0),
            ]
            for p in rows
        ]
    )
    grp = np.array([p["block"] for p in rows])
    side = np.array([p["side"] for p in rows])
    valid = np.zeros(len(rows), bool)
    weights = np.zeros(len(rows))
    for k in np.unique(grp):
        for sign in (-1, 1):
            m = (grp == k) & (side == sign)
            if m.sum() >= 3:
                a[m] -= a[m].mean(0)
                valid |= m
        ii = valid & (grp == k)
        if ii.any():
            weights[ii] = 1.0 / ii.sum()
    design = a[:, : 5 if adjust else 3]

    def solve(m):
        d = np.sqrt(weights[m])
        X = design[m] * d[:, None]
        if len(X) <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
            return
        return np.linalg.lstsq(X, a[m, -1] * d, rcond=None)[0]

    beta = solve(valid)
    if beta is None:
        return
    groups = np.unique(grp[valid])
    effects = [b for k in groups if (b := solve(valid & (grp != k))) is not None]
    row = dict(
        series=series,
        reading=value,
        normalized=int(normalized),
        motion=int(adjust),
        rows=int(valid.sum()),
        blocks=len(groups),
        deletions=len(effects),
        condition=np.linalg.cond(design[valid] * np.sqrt(weights[valid, None])),
    )
    for i, key in enumerate(("x500", "zoom20", "y100", "speed1000", "rate")[: len(beta)]):
        row[key] = beta[i]
        if effects:
            row[key + "_lo"], row[key + "_hi"] = np.min(effects, axis=0)[i], np.max(effects, axis=0)[i]
    return row


def paired(points):
    result = []
    groups = defaultdict(dict)
    for row in points:
        if row["paired"]:
            group = groups[row["name"], row["pts"]]
            require(row["side"] not in group, "reused horizontal end")
            group[row["side"]] = row
    for (name, pt), group in groups.items():
        require(set(group) == {-1, 1}, "incomplete horizontal pair")
        l, h = group[-1], group[1]
        require(l["f"] == h["f"] and l["x"] < h["x"], "inconsistent exposure")
        row = dict(
            series=l["series"],
            block=l["block"],
            name=name,
            pts=pt,
            f=l["f"],
            x=0.5 * (l["x"] + h["x"]),
            y=0.5 * (l["y"] + h["y"]),
            left=l["dx"],
            right=h["dx"],
        )
        for k in ("dx", "chord", "refit", "timing", "reference", "alternate"):
            if k not in l or k not in h:
                continue
            if k in ("reference", "alternate") and not all(p.get("wall_ok", True) for p in (l, h)):
                continue
            row[k + "_centre"] = 0.5 * (l[k] + h[k])
            row[k + "_diameter"] = h[k] - l[k]
        result.append(row)
    return result


def contrasts(points, mount, cfg, tables):
    tables["pairs"] = paired(points)
    target = [p for p in points if p["series"] in ("replay", mount)]
    for series in sorted({p["series"] for p in points}) + ["common", "common_motion"]:
        rows = standardized(target) if series.startswith("common") else [p for p in points if p["series"] == series]
        for axis in ("position", "focal"):
            for within in (True, False):
                pairs = match(rows, cfg, axis, within, series)
                tables["matches"].extend(pairs)
                groups = {(a["block_a"], a["block_b"]) for a in pairs}
                info = dict(
                    series=series,
                    axis=axis,
                    scope="within" if within else "across",
                    n=len(pairs),
                    blocks=len(groups),
                    observations=len(rows),
                )
                for key in (
                    "offset",
                    "ratio",
                    "dx",
                    "dx_10k",
                    "chord",
                    "chord_10k",
                    "alternate",
                    "timing",
                    "prior_print_x",
                    "line_dy",
                    "speed",
                    "rate",
                ):
                    items = [a for a in pairs if key in a]
                    if items:
                        info[key + "_n"] = len(items)
                        info[key] = np.median([r[key] for r in items])
                        means = [
                            np.median([r[key] for r in items if (r["block_a"], r["block_b"]) == g])
                            for g in {(a["block_a"], a["block_b"]) for a in items}
                        ]
                        info[key + "_balanced"] = np.median(means)
                        info[key + "_positive"] = int(np.sum(np.array(means) > 0.0))
                tables["contrasts"].append(info)
        if series == "common_motion":
            continue
        for value in ("dx", "chord", "alternate", "timing"):
            if value in ("alternate", "timing") and (
                series not in ("common", "replay") or (series == "common" and value == "timing")
            ):
                continue
            for normalized in (True, False):
                for adjust in (True, False):
                    fit = regression(rows, value, normalized, adjust, series)
                    if fit:
                        tables["slopes"].append(fit)


def compensate(job, motion_px, anchor):
    """Jacobian of PTZ response to an optical perturbation, with no free baseline re-fit."""
    n = job.B.shape[1]
    job.prior = contact.clock.penalty(job.c, job.B, motion_px, anchor=anchor)
    job.rhs = np.zeros(n)
    job.aux = []
    _, _, sol = base.normals(job, np.zeros(base.N), np.zeros(n))
    return sol[:, 1:]


def optical_job(g, c, m, data, tip):
    # Print anchors alone absorb pan/tilt/focal in the broadcast. F2 is the response, never an anchor.
    weight = np.sqrt(np.minimum(data.quality / 20.0, 1.0) / (1.0 + (data.delta / 1.8) ** 2))
    wall = NS(
        g=g,
        j=data.frame,
        xyz=data.xyz,
        n=data.n,
        uv=data.uv + data.delta[:, None] * data.n,
        weight=weight,
        fixed=np.zeros(len(data.frame), bool),
    )
    job = NS(g=g, c=c, m=m, data=[wall], B=base.house.basis(c, c.dt), tip=tip)
    job.change = compensate(job, 4.0, 0.02)
    _, A, D = base.response(g, c, tip.j, tip.xyz, tip.n, m, job.B)
    job.derivative = D + A @ job.change
    return job


def proposals(parts, sigma):
    """Ridge-regularized response. Correlated readings share a fixed weight per broadcast sequence."""
    counts = {}
    for p in parts:
        counts[p.block] = counts.get(p.block, 0) + len(p.tip.j)
    require(counts, "no additional observed tips")
    J = np.vstack([p.derivative for p in parts])
    y = np.concatenate([p.tip.err for p in parts])
    weights = np.concatenate([1.0 / np.hypot(4.0, p.tip.err - p.tip.chord) ** 2 / counts[p.block] for p in parts])
    scale = np.array(sigma)
    results = {}
    for name, indices in (("pupil", [5]), ("field", [11, 14]), ("joint", [5, 11, 12, 14]), ("pivot", [1, 2])):
        A = J[:, indices] * scale[indices]
        b = np.zeros(len(indices))
        for _ in range(6):
            W = weights / np.hypot(1.0, (y - A @ b) / 5.0)
            b = np.linalg.solve(np.eye(len(b)) + A.T @ (W[:, None] * A), A.T @ (W * y))
        step = np.zeros(base.N)
        step[indices] = scale[indices] * b / max(1.0, np.linalg.norm(b) / 2.0)
        results[name] = step
    # Also challenge the camera with a full prior-scale change when the fitted effect is very small.
    results["stress"] = results["joint"] / max(np.linalg.norm(results["joint"] / scale), 1.0e-10)
    for divisor in (16, 256):
        results["pivot_" + str(divisor)] = results["pivot"] / divisor
    return results


def cameras(job, delta):
    return dict(
        prior=job.c,
        **{name: base.moved(job.c, job.m, step, job.B, job.change @ step) for name, step in delta.items()},
    )


def test_broadcast(job, delta):
    trials = []
    for mode, camera in cameras(job, delta).items():
        err = control.tangent_error(job, camera, job.tip, job.g)
        d = job.data[0]
        p = camera.project(job.g.core, d.j, d.xyz)
        require(not p["status"].any(), "lost broadcast anchor")
        wall = ((d.uv - p["uv"]) * d.n).sum(1)
        row = dict(
            name=job.name,
            block=job.block,
            trial=mode,
            tips=len(err),
            tip_abs=np.median(abs(err)),
            tip_p95=np.percentile(abs(err), 95),
            print_p95=np.percentile(abs(wall), 95),
        )
        if len(job.tip.pairs):
            l, h = job.tip.pairs.T
            row.update(pairs=len(l), centre=np.median(0.5 * (err[h] + err[l])), diameter=np.median(err[h] - err[l]))
        trials.append(row)
    return trials


def programme(v, out, ctx, cfg, spec, rigs, scans, delta):
    job = contact.setup(v, out, ctx)
    c, g = job.c, job.g
    name = v.name + ".npz"
    parent = out.parent / "ring_controls"
    z = arrays(parent / "ends" / name)
    r = control.certify(g, c, z, control.ends(z))
    points, job.tip = direct(job, z, r, v.mount, v.name, v.name)
    if points:
        print_rows(job, points)
        if v.mount == cfg["mount"]:
            harmonize(job, points, rigs, image.labels(g, cfg))
    evidence = {}
    if "scans/" + name in scans:
        z = arrays(out.parent / "ring_scale" / "scans" / name)
        w = arrays(out.parent / "ice_contact" / "scans" / name)
        a = contact.controls(v, g, c, z, w, cfg, spec)
        evidence = contact.readings(job, z, w, a, cfg, spec)
        k = z["line"][a.near]
        nearby(points, z["frame"][k], z["x"][k], z["score"][a.near, 0], z["pid"][a.near], spec["lines"])
    w = arrays(parent / "junctions" / name)
    trace = control.track(w)
    line = np.array(g.paths[g.keys[w["paths"][0]]]["parameters"])
    trace.segment = control.recover_columns(w, trace, np.linalg.norm(line[3:6] - line[:3]) * job.m)
    fields = control.branches(job, w, trace)
    evidence.update(fields)
    cams = {"prior": c}
    if v.mount == cfg["mount"]:
        aug = control.augmented(job, NS(fields=fields, tip=job.tip))
        job.change = compensate(aug, v.settings["motion_px"], 2.0)
        cams = cameras(job, delta)
    material, count, affected = contact.population(job, cams, spec, {})
    flow = contact.flow(job, cams, out.parent) if len(cams) > 1 else []
    trials = []
    for mode, cam in cams.items():
        q = contact.quantify(job, evidence, cam, mode)
        if mode == "prior":
            require(not q["lost"], "invalid original incidence")
        else:
            uv, between, reverse = contact.probe(job, cam)
            change = contact.clock.review.differences(uv - job.before)
            worst = max(material, key=lambda r: r[mode + "_p95"] - r["prior_p95"])
            q.update(
                between=between,
                reverse=reverse,
                step=change[:, 0].max(),
                bend=change[:, 1].max(),
                flow_growth=contact.growth(flow, mode, "prior", ("match", "nearby", "tail")),
                worst=worst["source"] + "/" + worst["target"],
                material_growth=contact.growth(material, mode, "prior", ("p95",)),
                direct_growth=max(
                    [0.0] + [q[k] - val for k, val in trials[0].items() if k.endswith("_p95") and k in q]
                ),
            )
        trials.append(q)
    control.assess(job, job.tip, trials, cams, {}, spec)
    info = dict(
        **ring.identity(v),
        frames=len(c.pts),
        middle=len(c.pts) - 1,
        **job.counts,
        evaluated=count,
        affected=affected,
        between=job.between,
        reverse=job.reverse,
        tips=len(points),
        pairs=len(r.pairs),
        refitted=sum(a.get("wall_ok", 0) for a in points),
    )
    return dict(clock=[info], material=material, motion=flow, trial=trials, points=points)


def endpoint_rows(name, z, r):
    target = dict(coverage=[], response=[], brackets=[], endpoints=[])
    measurement = NS(support={}, response={}, checks=[], tips=r, ends=z["ends"], pts=z["pts"], crossing=[])
    control.record(NS(name=name), measurement, target)
    return target["endpoints"]


def broadcast(window, block, pts, g, metres, rigs, marks, native, settings, cfg, spec, out):
    anchor = str(window["anchor"])
    name = "full_" + anchor
    tables = dict(windows=[], attempts=[], points=[], checks=[], masks=[])
    files, panels = [], []
    common = dict(name=name, block=block, first=window["first"], last=window["last"], exposures=len(pts))

    def capture(wnd, suffix):
        path = out / "scans" / (anchor + suffix + ".npz")
        a = image.acquire(g, rigs["reference"], marks, native, settings, cfg, pts, wnd, path)
        files.append(path)
        return a

    try:
        a = capture(window, "")
    except ValueError as ex:
        if cfg["failures"].get(anchor) != str(ex):
            raise
        tables["windows"].append(dict(**common, status=str(ex), admitted=0, tips=0, pairs=0, poses=0))
        return tables, files, panels, None
    if anchor in cfg["rescreen"]:
        c, z, data, r, stats = check(g, a, cfg)
        before = endpoint_rows(name, z, r)
        if r.ok.any():
            job = NS(g=g, c=c, m=metres)
            cams = alternatives(job, data, marks, settings["tb"], rigs["alternate"])
            points, tip = direct(job, z, r, "replay", block, name, data, cams)
            for h, t in zip([b for b in before if b["status"] == "direct"], points):
                h.update(t)
            if window["exclude"][0][0] > cfg["rescreen"][anchor][0][0]:
                i = np.nanargmax(np.where(r.ok, abs(r.dx), np.nan))
                panels.append(image.paired_picture(native, settings, c, z, r, i, "Before masking only"))
        tables["masks"].extend(before)
        window = dict(window, exclude=cfg["rescreen"][anchor])
        a = capture(window, "_mask")
        common.update(original_tips=stats["tips"], original_pairs=stats["pairs"])
    c, z, data, r, stats = check(g, a, cfg)
    tables["windows"].append(dict(**common, **stats))
    tables["attempts"].extend(endpoint_rows(name, z, r))
    for pt, test, post in zip(pts, a["checks"], a["phase"]):
        n, span, err, count, width, ok = test
        tables["checks"].append(
            dict(
                name=name,
                pts=int(pt),
                n=int(n),
                span=span,
                groups=int(count),
                median=(err if n else None),
                width=width,
                pose=int(ok),
                phase=post[0],
                contrast=post[1],
                visible=int(post[3]),
            )
        )
    part = None
    if r.ok.any():
        job = NS(g=g, c=c, m=metres)
        variants = alternatives(job, data, marks, settings["tb"], rigs["alternate"])
        obs, tip = direct(job, z, r, "replay", block, name, data, variants)
        v = image.mask_view(native, c.pts, window, settings)
        v.w["metres"] = metres
        neighbours(g, c, v, obs, spec)
        tables["points"].extend(obs)
        part = optical_job(g, c, metres, data, tip)
        part.block, part.name = block, name
        k = r.pairs[:, 0] if len(r.pairs) else np.flatnonzero(r.ok)
        panels.append(image.paired_picture(native, settings, c, z, r, k[len(k) // 2], "Broadcast"))
    return tables, files, panels, part


def ranges(root, views, settings, cfg):
    excluded = image.corners.ranges(root, {v.pg for v in views}, settings)
    extra = read(root / "ptz_edge_motion.json")["windows"]
    step = settings["step"]
    excluded.extend([s["first"], s["last"] + step] for s in settings["windows"] + extra)
    blocked = list(excluded)
    batch = []
    require(len(cfg["windows"]) == len(cfg["sequences"]), "unbound replay window")
    for w, block in zip(cfg["windows"], cfg["sequences"]):
        pts = image.corners.unused(w, settings, blocked)
        blocked.append([w["first"], w["last"] + step])
        batch.append((w, "block_" + str(block), pts))
    return excluded, batch


def replay(views, rigs, root, out, cfg, spec, settings, batch, excluded, workers, tables):
    media = (AssetStore(Path.cwd()).data / "events" / root.name / "media" / "originals").resolve()
    native = (media / settings["source"]).resolve()
    require(native.parent == media and digest(native) == settings["sha256"], "broadcast source mismatch")
    proxy = media / settings["discovery"]["proxy"]
    require(proxy.resolve().parent == media and digest(proxy) == settings["discovery"]["sha256"], "changed proxy")
    ranking = out / "proxy.csv"
    require(ranking.resolve() == ranking, "indirect proxy output")
    if not ranking.exists():
        image.discover(views, cfg, settings, excluded, media, workers, ranking)
    require(digest(ranking) == cfg["ranking_sha256"], "discovery receipt changed")
    candidates = {int(r["pts"]) for r in base.motion.base.corners.read_rows(ranking)}
    require(all(w["anchor"] in candidates for w, _, _ in batch), "unknown broadcast anchor")
    ref = views[cfg["reference"]]
    g = image.corners.field(ref.w)
    g.core.motion_projection_threads = 1
    marks = image.labels(g, cfg)
    tables["witnesses"] = image.controls(
        views, cfg, g, marks, lambda v: ring.lens.selected_camera(v, out.parent / "lens_depth")
    )
    parts, files, pictures = [], [ranking], []

    def observe(item):
        return broadcast(*item, g, ref.w["metres"], rigs, marks, native, settings, cfg, spec, out)

    with ThreadPoolExecutor(workers) as pool:
        for i, (records, paths, panels, part) in enumerate(pool.map(observe, batch)):
            for key, rows in records.items():
                tables[key].extend(rows)
            files.extend(paths)
            pictures.extend(panels)
            if part is not None:
                parts.append(part)
            if (i + 1) % 10 == 0:
                print("replay", i + 1, len(tables["points"]), flush=True)
    proof = out / "native.jpg"
    require(
        proof.resolve() == proof
        and pictures
        and cv2.imwrite(str(proof), np.vstack(pictures), [cv2.IMWRITE_JPEG_QUALITY, 96]),
        "missing native evidence",
    )
    files.append(proof)
    return parts, files, len(candidates)


def decide(tables, delta, limits):
    for mode in delta:
        rows = [x for x in tables["trial"] if x["trial"] == mode]
        prior = {a["name"]: a for a in tables["trial"] if a["trial"] == "prior"}
        pairs = [(prior[r["name"]], r) for r in rows]
        live = [x for x in tables["broadcast"] if x["trial"] == mode]
        old = {x["name"]: x for x in tables["broadcast"] if x["trial"] == "prior"}
        s = dict(
            trial=mode,
            shots=len(rows),
            programmes=len({r["pg"] for r in rows}),
            lost=sum(r["lost"] for r in rows),
            print_max=max(r["print_p95"] - old[r["name"]]["print_p95"] for r in live),
            replay_improved=sum(int(r["tip_abs"] < old[r["name"]]["tip_abs"]) for r in live),
            replay_n=len(live),
            replay_change=np.median([r["tip_abs"] - old[r["name"]]["tip_abs"] for r in live]),
        )
        for key in ("material", "direct", "flow"):
            y = [r[key + "_growth"] for r in rows]
            threshold = limits["flow_px" if key == "flow" else "material_px"]
            s[key + "_fail"] = sum(int(t > threshold) for t in y)
            s[key + "_max"] = max(y)
        for item in ("tip", "centre", "diameter", "mid", "span", "wall_gap"):
            key = item + "_abs"
            active = [(a, b) for a, b in pairs if key in a]
            s[item + "_n"] = len(active)
            s[item + "_better"] = sum(int(key in b and b[key] < a[key]) for a, b in active)
        tables["decisions"].append(s)


def totals(tables, parent, cfg, settings, ranked):
    old = parent["totals"]
    clocks = tables["clock"]
    shots = {s["name"] for s in clocks}
    result = dict(shots=len(shots), programmes=len({r["pg"] for r in clocks}), held_out=0)
    for key in ("frames", "middle", "rows", "added", "renew", "sampled", "zero", "affected", "evaluated"):
        result[key] = sum(r[key] for r in clocks)
    require(all(old[key] == y for key, y in result.items()), "changed replay population")
    require(
        result["evaluated"] == sum(r["n"] for r in tables["material"] if r["target"] == "all"), "incomplete replay"
    )
    for key in ("tips", "pairs"):
        require(sum(r[key] for r in clocks) == old["profiles"][key], "changed endpoint set")
    windows = tables["windows"]
    result["broadcast"] = dict(
        checked=settings["discovery"]["pts_checked"],
        ranked=ranked,
        windows=len(windows),
        blocks=len({r["block"] for r in windows if r["tips"]}),
        usable=sum(r["tips"] > 0 for r in windows),
        decoded=len(tables["checks"]),
        **{k: sum(r[k] for r in windows) for k in ("exposures", "admitted", "poses", "tips", "pairs")},
    )
    for mount in sorted({r["mount"] for r in clocks}):
        section = [r for r in clocks if r["mount"] == mount]
        result[mount] = dict(
            shots=len(section),
            direct_shots=sum(r["tips"] > 0 for r in section),
            programmes=len({r["pg"] for r in section if r["tips"]}),
            **{k: sum(r[k] for r in section) for k in ("tips", "pairs", "refitted")},
        )
    require(len(tables["points"]) == old["profiles"]["tips"] + result["broadcast"]["tips"], "incomplete readings")
    require(all(r["shots"] == result[cfg["mount"]]["shots"] for r in tables["decisions"]), "partial trials")
    return result


def execute(args, pool, ref):
    root = args.spec.resolve().parent
    folder = (ref / "opening_joint" / "separation").resolve()
    out, parent = folder / "ring_transfer", folder / "ring_controls" / "summary.json"
    report = out / "summary.json"
    require(all(p.resolve() == p for p in (out, out / "scans", parent, report)), "indirect transfer outputs")
    (out / "scans").mkdir(parents=True, exist_ok=True)
    panel = read(root / "ptz_panel_depth.json")
    limits = read(root / "ptz_exposure_clock.json")["limits"]
    spec = read(root / "ptz_ring_scale.json")
    settings = read(root / "ptz_ice_corners.json")
    cfg = {**read(root / "ptz_ice_contact.json"), **read(root / "ptz_ring_transfer.json"), "ring": spec["ring"]}
    views = {v.name: v for v in pool}
    require(
        cfg["schema"] == "rinkspace.ptz-ring-transfer/1"
        and all(views[cfg[k]].mount == cfg["mount"] for k in ("reference", "alternate"))
        and all(v.w["geometry"]["snapshot"]["sha256"] == cfg["geometry_sha"] for v in pool),
        "wrong transfer inputs",
    )
    excluded, batch = ranges(root, pool, settings, cfg)
    key = dict(
        session=digest(Path(__file__)),
        review=digest(Path(image.__file__)),
        dependencies={
            module.__name__: digest(Path(module.__file__))
            for module in (resection, image.corners, image.edge, base, ring.image)
        },
        parent=digest(parent),
        cfg=cfg,
        settings=settings,
        excluded=excluded,
        panel=panel,
        limits=limits,
        spec=spec,
    )
    if report.exists():
        old = read(report)
        if old["key"] == key:
            require(all(digest(out / k) == sha for k, sha in old["files"].items()), "changed transfer artifacts")
            print("ring transfer", old["totals"], flush=True)
            return 0
    tables = defaultdict(list)
    rigs = {
        k: ring.lens.selected_camera(views[cfg[k]], folder / "lens_depth").rig for k in ("reference", "alternate")
    }
    parts, files, ranked = replay(
        views, rigs, root, out, cfg, spec, settings, batch, excluded, args.workers, tables
    )
    delta = proposals(parts, panel["shared_sigma"])
    for p in parts:
        tables["broadcast"].extend(test_broadcast(p, delta))
    print("broadcast", len(tables["points"]), len(parts), flush=True)
    ctx = base.context(root, out, panel)
    scans = read(folder / "ice_contact" / "summary.json")["files"]

    def score(v):
        return programme(v, out, ctx, cfg, spec, rigs, scans, delta)

    order = sorted(pool, key=lambda v: v.mount != cfg["mount"])
    with ThreadPoolExecutor(args.workers) as executor:
        for i, (v, result) in enumerate(zip(order, executor.map(score, order))):
            for k, rows in result.items():
                tables[k].extend(rows)
            if (i + 1) % 10 == 0:
                print("transfer", i + 1, v.name, len(tables["points"]), flush=True)
    contrasts(tables["points"], cfg["mount"], cfg["match"], tables)
    decide(tables, delta, limits)
    result = totals(tables, read(parent), cfg, settings, ranked)
    for k, rows in tables.items():
        path = out / (k + ".csv")
        require(path.resolve() == path, "indirect transfer table")
        csv_file(path, rows)
        files.append(path)
    changes = {
        k: {
            label.removesuffix("_cm") + ("_m" if label.endswith("_cm") else ""): x
            for label, x in zip(base.PARAMS, step * base.UNITS)
            if x
        }
        for k, step in delta.items()
    }
    require(
        digest(parent) == key["parent"]
        and key["session"] == digest(Path(__file__))
        and key["review"] == digest(Path(image.__file__)),
        "changed reference during replay",
    )
    save_json(
        report,
        dict(
            key=key,
            totals=result,
            registered=False,
            cameras="lens_depth/selected",
            changes_si=changes,
            files={p.relative_to(out).as_posix(): digest(p) for p in files},
        ),
    )
    print("ring transfer", result, flush=True)
    return 0


def run(args):
    cv2.setNumThreads(1)
    control.run(args)
    return execute(args, *ring.lens.review.local.view_pool(args))
