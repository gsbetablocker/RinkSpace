"""Native source checks for shared rink candidates. Fit shapes without reusing tip positions."""

from __future__ import annotations

import csv
from collections import defaultdict

import cv2
import numpy as np
import scipy.special as sp

from .ptz_admission import load_camera
from .ptz_geometry import field
from .ptz_inputs import frames, require
from .ptz_observations import occluders
from .ptz_reconstruction import seed_camera
from .ptz_report import csv_file


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def extract(w, targets, controls):
    """Read source luminance on a regular grid around each visible inner boundary."""
    nm = w['scope']['programme_id']
    f = field(w)
    active = [t + ':inner' for t in targets]
    control = [t + ':inner' for t in controls]
    labels = {b['label']: k for k, b in f.paths.items()}
    vv = defaultdict(list)
    for r in rows(w['out'] / 'review/flank_pairs.csv'):
        vv[int(r['pts']), r['label']] = r
    prev_r = {}
    for r in rows(w['out'] / 'review/flanks.csv'):
        if r['used'] == '1':
            prev_r[int(r['pts']), r['label'], r['side']] = r
    frameset = defaultdict(list)
    for k, shot in w['shots'].items():
        c = load_camera(w, k, seed_camera(w, k), 'solution')
        boxes, _ = occluders(w, c.pts)
        bylabel = {}
        for label in active + control:
            key = labels[label]
            ii = np.arange(len(c.pts))
            angle = np.arange(64) / 64
            u = c.project(f.core, np.repeat(ii, 64), np.tile(f.exact(key, angle), (len(ii), 1)))
            xy = u['uv'].reshape(len(ii), 64, 2)
            centre = (xy.min(1) + xy.max(1)) * 0.5
            rx = np.ptp(xy[:, :, 0], axis=1) * 0.5
            slope = ((xy[:, :, 0] - centre[:, 0:1]) * (xy[:, :, 1] - centre[:, 1:2])).sum(1) / np.maximum(
                ((xy[:, :, 0] - centre[:, 0:1]) ** 2).sum(1), 1
            )
            ry = np.ptp(xy[:, :, 1] - slope[:, None] * xy[:, :, 0], axis=1) * 0.5
            valid = (
                (u['status'].reshape(-1, 64) == 0).all(1)
                & (rx > 42)
                & (ry > 4)
                & (xy > [8, 3]).all((1, 2))
                & (xy < [1912, 1077]).all((1, 2))
            )
            for i, pts in enumerate(c.pts):
                if (int(pts), label) in vv:
                    valid[i] = True
            bylabel[label] = (valid, centre, rx, ry, slope)
        both = bylabel[active[0]][0] & bylabel[active[1]][0]
        for label, (valid, centre, rx, ry, slope) in bylabel.items():
            for i in np.flatnonzero(valid):
                pts = int(c.pts[i])
                pair = vv.get((pts, label))
                if not pair and not both[i] and i % 9:
                    continue
                if label in control and not pair and i % 19:
                    continue
                x, y = centre[i]
                if not (25 < x < 1895 and 4 < y < 1076 and 35 < rx[i] < 700 and 3 < ry[i] < 300):
                    continue
                frameset[pts].append(
                    (
                        dict(
                            prog=nm,
                            shot=k,
                            mount=shot['mount'],
                            label=label,
                            pts=pts,
                            i=i,
                            both=int(both[i]),
                            x=x,
                            y=y,
                            rx=rx[i],
                            ry=ry[i],
                            slope=slope[i],
                            prior=pair['centre_dx_px'] if pair else '',
                            oldwidth=pair['width_delta_px'] if pair else '',
                            avoid=int(
                                bool(pair)
                                and all(prev_r[(pts, label, t)]['person_box'] == '0' for t in ['left', 'right'])
                            ),
                        ),
                        boxes[i],
                    )
                )
    wanted = sorted(frameset)
    if not wanted:
        return
    # frames() validates *every* native PTS after the initial seek.
    clock = np.arange(wanted[0], wanted[-1] + 1, w["step"], dtype=np.int64)
    require(np.isin(wanted, clock).all(), "non-native view PTS")
    for n, planes, _ in frames(w, clock):
        Y = planes[0]
        for r, boxes in frameset.get(clock[n], ()):
            # Sampled native luminance with one common affine grid per observed house.
            x, y, rx, ry, slope = [r[h] for h in ['x', 'y', 'rx', 'ry', 'slope']]
            gx = np.linspace(-1.58, 1.58, 201)
            gy = np.linspace(-1.6, 1.6, 47)
            X, Y0 = np.meshgrid(x + rx * gx, y + ry * gy)
            Y0 += (X - x) * slope
            v = cv2.remap(Y, X.astype('f'), Y0.astype('f'), cv2.INTER_LINEAR).astype('f')
            for a, b, d, e in boxes + w['hud']:
                v[(X >= a - 1) & (X <= d + 1) & (Y0 >= b - 1) & (Y0 <= e + 1)] = 0
            yield v, r


def fit_shape(y, r):
    """Fit both sides of a blurred elliptical boundary, excluding the centre spot."""
    gx = np.linspace(-1.58, 1.58, 201, dtype='f')
    gy = np.linspace(-1.6, 1.6, 47, dtype='f')
    X, Y = np.meshgrid(gx, gy)
    rx, ry = r["rx"], r["ry"]
    # An ellipse after the predicted tilt has been subtracted, plus a residual shear.
    # Zero shift and unit scale are the same for every clip. No tip coordinates used.
    valid = (y > 100) & (y < 227)
    a = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.077, 0.15])
    dx = gx[1] - gx[0]
    dy = gy[1] - gy[0]

    def model(z):
        u, v = (X - z[0]) / z[2], (Y - z[1] - z[4] * (X - z[0])) / z[3]
        return u, v, np.sqrt(u * u + v * v + 1e-8)

    def smooth(t):
        return cv2.GaussianBlur(
            t, (0, 0), float(a[5] / dx), sigmaY=float(a[6] / dy), borderType=cv2.BORDER_REPLICATE
        )

    def robust(curve, m):
        ix = np.flatnonzero(m)
        if len(ix) < 400:
            return None
        p, y0, u, v = (
            curve.flat[ix].astype(float),
            y.flat[ix].astype(float),
            X.flat[ix].astype(float),
            Y.flat[ix].astype(float),
        )
        # Independent ice and paint gradients, clipping occluded or saturated regions.
        b = np.c_[np.ones(len(ix)), u, v, u * u, v * v, -p, -p * u, -p * v]
        wi = np.ones(len(ix))
        prior = np.diag([0.01, 5.0, 25.0, 90.0, 90.0, 0.01, 25.0, 35.0])
        for _ in range(3):
            wt = b.T * wi
            beta = np.linalg.solve(wt @ b + prior, wt @ y0)
            e = y0 - b @ beta
            wi = 1.0 / (1.0 + (e / 4.0) ** 2) ** 0.75
        return ix, beta, e, wi, b

    for it in range(16):
        u, v, rho = model(a)
        base = sp.ndtr((1 - rho) / 0.026)
        pg = smooth(base)
        m = valid & (rho > 0.54) & (rho < 1.44)
        q = robust(pg, m)
        if q is None:
            return
        ix, beta, e, wi, b = q
        # Local variable projection removes the nuisance illumination Jacobian.
        d = np.exp(-0.5 * ((rho - 1) / 0.026) ** 2) / (0.026 * 2.50662828 * rho)
        tx = d * u / a[2]
        ty = d * v / a[3]
        H = smooth(np.stack((tx - a[4] * ty, ty, tx * u, ty * v, ty * (X - a[0])), axis=-1)).reshape(-1, 5)[ix]
        # The heat equation gives the derivatives with respect to Gaussian blur.
        H = np.column_stack(
            (
                H,
                (a[5] / dx**2) * cv2.Sobel(pg, -1, 2, 0, ksize=1).flat[ix],
                (a[6] / dy**2) * cv2.Sobel(pg, -1, 0, 2, ksize=1).flat[ix],
            )
        )
        A = np.c_[-(beta[5] + beta[6] * b[:, 1] + beta[7] * b[:, 2])[:, None] * H, b]
        grad = A.T * wi
        n = H.shape[1]
        prior = np.r_[np.array([5.0, 12.0, 8.0, 8.0, 30.0, 160.0, 100.0])[:n], np.full(b.shape[1], 0.1)]
        delta = np.linalg.solve(grad @ A + np.diag(prior**2), grad @ e)[:n]
        limit = np.max(abs(delta) / np.array([0.09, 0.10, 0.07, 0.08, 0.09, 0.04, 0.07])[:n])
        a[:n] += delta / max(1.0, limit)
        a[5:] = np.clip(a[5:], [0.011, 0.031], [0.22, 0.38])
        if np.max(abs(a[:2])) > 0.58 or min(a[2:4]) < 0.60 or max(a[2:4]) > 1.4:
            return
        if it >= 4 and np.max(abs(delta)) < 0.0005:
            break
    edge = abs(rho - 1) < 0.12
    support = []
    for d0 in np.arange(0, 8) * np.pi / 4:
        sec = edge & (np.cos(d0) * u + np.sin(d0) * v > 0.926 * rho)
        support.append((m & sec).sum() / max(1, sec.sum()))
    return dict(
        dx=rx * a[0],
        dy=ry * a[1] + r['slope'] * rx * a[0],
        dw=2 * rx * (a[2] - 1),
        dh=2 * ry * (a[3] - 1),
        shear=ry * a[4],
        blur_x=a[5] * rx,
        blur_y=a[6] * ry,
        amp=beta[5],
        noise=np.median(abs(e)),
        rel_noise=np.median(abs(e)) / max(1, beta[5]),
        max_side=max(support[0], support[4]),
        min_side=min(support[0], support[4]),
        visible=np.mean(support),
        support=min(support),
        iterations=it + 1,
    )


def measure(w, spec, root):
    """Additional view check only. Candidate residuals never affect the input membership."""
    records = []
    for yy, r in extract(w, spec["targets"], spec["controls"]):
        fit = fit_shape(yy, r)
        ok = (
            fit
            and fit['amp'] >= 10
            and fit['rel_noise'] < 0.115
            and fit['visible'] >= 0.8
            and fit['min_side'] >= 0.75
            and abs(fit['shear']) < 0.35 * r['ry']
            and 0.031 < fit['blur_y'] / r['ry'] < 0.38
            and fit['blur_x'] / r['rx'] < 0.22
        )
        d = dict(**r, accepted=int(bool(ok)))
        if fit:
            d.update(fit)
        records.append(d)
    require(records, "no ring views")
    csv_file(root / "shape.csv", records)
    print(root.name, "source views", len(records), sum(r["accepted"] for r in records), flush=True)


def selected(path, k, targets):
    return [
        r
        for r in rows(path)
        if int(r["accepted"]) and r["shot"] == k and r["label"] in {label + ":inner" for label in targets}
    ]


def extrema(obs, f, c):
    """Initialise the extrema of x and the two projected vertical shoulders on the complete contour."""
    labels = {v["label"]: k for k, v in f.paths.items()}
    i = np.array([int(r["i"]) for r in obs])
    require(np.array_equal(c.pts[i], [int(r["pts"]) for r in obs]), "exposure mapping")
    key = [labels[r["label"]] for r in obs]
    slope = np.array([float(r["slope"]) for r in obs])
    measured = np.array(
        [
            [
                float(r[field]) + float(r[delta]) * (0.5 if field in ("rx", "ry") else 1.0)
                for field, delta in (("x", "dx"), ("y", "dy"), ("rx", "dw"), ("ry", "dh"))
            ]
            for r in obs
        ]
    )
    # Screen horizontal extrema are not the projection of the 3-D centre.
    n = 128
    code = {h: f.exact(h, np.arange(n) / n) for h in set(key)}
    p = c.project(f.core, np.repeat(i, n), np.vstack([code[h] for h in key]))
    require(not p["status"].any(), "invisible solid ring")
    xy = p["uv"].reshape(-1, n, 2)
    x = xy[:, :, 0]
    y = xy[:, :, 1] - slope[:, None] * x
    z = np.stack([-x, x, -y, y], axis=1)
    j = z.argmax(axis=2)
    a, b = np.indices(j.shape)
    l, m, r = (z[a, b, (j + s) % n] for s in (-1, 0, 1))
    den = l + r - 2 * m
    off = np.divide(0.5 * (l - r), den, out=np.zeros_like(m), where=abs(den) > 1.0e-9)
    return i, key, slope, measured, ((j + np.clip(off, -0.5, 0.5)) / n) % 1.0


def discrepancy(cache, f, c):
    """Two coordinates of the midpoint and two full widths in original pixels."""
    i, key, slope, measured, stations = cache
    xyz = np.zeros((len(i), 4, 3))
    for name in set(key):
        ix = np.flatnonzero(np.equal(key, name))
        xyz[ix] = f.exact(name, stations[ix].ravel()).reshape(-1, 4, 3)
    p = c.project(f.core, np.repeat(i, 4), xyz.reshape(-1, 3))
    require(not p["status"].any(), "invalid ring projection")
    xy = p["uv"].reshape(-1, 4, 2)
    x = xy[:, :2, 0]
    y = xy[:, 2:, 1] - slope[:, None] * xy[:, 2:, 0]
    cx = x.mean(1)
    return (measured - np.c_[cx, y.mean(1) + slope * cx, np.diff(x, axis=1) * 0.5, np.diff(y, axis=1) * 0.5]) * [
        1,
        1,
        2,
        2,
    ]


def profile_normal(obs, scene, shot, c, q):
    """Differentiate source fits along the all-row conditional step, keeping the original image evidence."""
    from ..session.ptz_parallax import backsubstitute, CAMERA

    dim = len(q["g"])
    nc = len(CAMERA)
    f = shot.f
    centre = backsubstitute(c, q, np.zeros(dim))
    cache = extrema(obs, f, centre)
    raw = discrepancy(cache, f, centre)

    def sample(d):
        ff = scene.shifted(shot, d[nc:]) if d[nc:].any() else f
        return discrepancy(cache, ff, backsubstitute(c, q, d))

    h = 0.01
    J = np.stack([(sample(d) - sample(-d)) / (2 * h) for d in h * np.eye(dim)], axis=2)
    # Cap contiguous repetitions of one colour boundary. Both views of one
    # object are correlated. Each shot and target has at most 20 effective readings.
    _, idx, n = np.unique([r["label"] for r in obs], return_inverse=True, return_counts=True)
    mass = np.minimum(1.0, 20.0 / n[idx])
    # Cauchy IRLS at the reference state, fixed for competing camera charts.
    sigma = np.array([5.0, 1.5, 8.0, 2.0])
    w = mass[:, None] / (sigma**2 + (raw / 4.0) ** 2)
    j = J.reshape(-1, dim)
    A = j.T * w.ravel()
    h_gap, g_gap = pair_information(obs, raw, J)
    return A @ j, A @ raw.ravel(), h_gap, g_gap


def pair_information(obs, residual, derivatives):
    """Compare only *simultaneous* projected centres. A common image translation cancels."""
    dim = derivatives.shape[2]
    frameset = defaultdict(dict)
    for i, r in enumerate(obs):
        bucket = frameset[r["shot"], int(r["pts"])]
        require(r["label"] not in bucket, "duplicate ring measurement")
        bucket[r["label"]] = i
    pairs = [list(b.values()) for b in frameset.values() if len(b) == 2]
    if not pairs:
        return np.zeros((dim, dim)), np.zeros(dim)
    a, b = np.array(pairs).T
    # One additional contrast along x and y. Do not include endpoints a
    # second time. This is a sensitivity experiment on relative alignment.
    s = np.array([5.0, 2.0])
    j = ((derivatives[a, :2] - derivatives[b, :2]) / s[:, None]).reshape(-1, dim)
    g = ((residual[a, :2] - residual[b, :2]) / s).ravel()
    scale = min(1.0, 20.0 / len(a))
    return scale * (j.T @ j), scale * (j.T @ g)


def flank_check(flanks, f, c):
    from ..session.ptz_factors import tips_xy

    if not flanks:
        return []
    labels = {v["label"]: j for j, v in enumerate(f.paths.values())}
    frame = np.searchsorted(c.pts, [int(r["pts"]) for r in flanks])
    require(np.array_equal(c.pts[frame], [int(r["pts"]) for r in flanks]), "tip exposure clock")
    code = np.array([[i, labels[r["label"]], 0, sign] for r, i in zip(flanks, frame) for sign in (-1, 1)])
    _, pred = tips_xy(f, c, code)
    observed = np.array([[float(r[h]) for h in ("left_x", "right_x")] for r in flanks])
    delta = observed - pred.reshape(-1, 2)
    return np.stack((delta.mean(1), np.diff(delta, axis=1)[:, 0]), axis=1)


def pairs(records, targets):
    bins = defaultdict(dict)
    for r in records:
        key = tuple(r[h] for h in ("programme", "shot", "mount", "pts", "method", "variant"))
        if r["role"] == "target":
            require(r["label"] not in bins[key], "repeated ring")
            bins[key][r["label"]] = r
    for (name, k, m, t, method, v), values in bins.items():
        if len(values) == 2:
            a, b = (values[h + ":inner"] for h in targets)
            yield dict(
                programme=name,
                shot=k,
                mount=m,
                pts=t,
                method=method,
                variant=v,
                first_dx=a["dx"],
                second_dx=b["dx"],
                gap=b["dx"] - a["dx"],
                width_first=a["dw"],
                width_second=b["dw"],
            )


def screen(tasks, spec, qs, proposals, out, *, cameras=None):
    from ..session.ptz_parallax import CAMERA, context, backsubstitute
    from ..session.ptz_experiment import save_arrays
    from .ptz_geometry import on_ice

    targets = spec["targets"]
    records, params, ground = [], [], []
    for name, w in tasks.items():
        obj, scene = context(w, targets)
        table = out / name / "shape.csv"
        original = rows(w["out"] / "review/flank_pairs.csv")
        fixed = rows(w["out"] / "review/fixed_ice.csv") if "fixed_ice.csv" in w["summary"]["evidence"] else []
        for k, s in w["shots"].items():
            q = qs[name, k]
            c0 = load_camera(w, k, seed_camera(w, k), "solution")
            obs = selected(table, k, targets + spec["controls"])
            flanks = [r for r in original if r["shot"] == k]
            ref = [r for r in fixed if r["shot"] == k]
            deltas = {n: v[name, k] for n, v in proposals.items()}
            save_arrays(out / name / (k + "_steps.npz"), **deltas)
            for v, d in [("base", None), *deltas.items()]:
                if d is None:
                    f, c = obj.f, c0
                else:
                    f = scene.shifted(obj, d[len(CAMERA) :])
                    c = cameras[name, k, v] if cameras is not None else backsubstitute(c0, q, d, v)
                    change = d[: len(CAMERA)] * q["units"]
                    fields = [
                        label + "_" + h + "_cm"
                        for label in targets
                        for h in ("x", "y", "inner", "middle", "outer")
                    ]
                    fields += [label + "_lane_cm" for label in targets]
                    if scene.faceoff:
                        fields += [scene.faceoff + "_" + h + "_cm" for h in ("x", "y", "radius")]
                    if scene.circles:
                        fields += [scene.circles[0] + "_" + h + "_cm" for h in ("x", "y", "radius")]
                        fields += [scene.circles[1].split(":")[0] + "_" + h + "_cm" for h in ("x", "y", "outer", "middle")]
                    params.append(
                        dict(
                            programme=name,
                            shot=k,
                            mount=s["mount"],
                            variant=v,
                            predicted_delta=d @ q["g"] + 0.5 * d @ q["H"] @ d if cameras is None else "",
                            max_control_px=abs((c.ctrl - c0.ctrl) * q["mag"]).max(),
                            **dict(zip(CAMERA, change)),
                            **dict(zip(fields, d[len(CAMERA) :])),
                        )
                    )
                key = dict(programme=name, shot=k, mount=s["mount"], variant=v)
                for method, marks in [("shape", obs), ("flank", flanks)]:
                    if not marks:
                        continue
                    error = (
                        discrepancy(extrema(obs, f, c), f, c) if method == "shape" else flank_check(flanks, f, c)
                    )
                    require(np.isfinite(error).all(), "invalid observed ring")
                    for r, dev in zip(marks, error):
                        role = "target" if r["label"].split(":")[0] in targets else "control"
                        records.append(
                            dict(
                                **key,
                                method=method,
                                pts=int(r["pts"]),
                                label=r["label"],
                                role=role,
                                **dict(zip(("dx", "dy", "dw", "dh") if method == "shape" else ("dx", "dw"), dev)),
                            )
                        )
                if ref:
                    pts = np.array([int(r["pts"]) for r in ref])
                    idx = np.searchsorted(c.pts, pts)
                    require(np.array_equal(c.pts[idx], pts), "historical clock")
                    uv = np.array([[float(r[z]) for z in ("x", "y")] for r in ref])
                    target = np.array([[float(r[z]) for z in ("target_x_m", "target_y_m")] for r in ref])
                    xy, _ = on_ice(f.core, c, idx, uv)
                    diff = 100.0 * (xy * w["metres"] - target)
                    require(np.isfinite(diff).all(), "invalid historical intersection")
                    for r, point in zip(ref, diff):
                        ground.append(
                            dict(
                                **key,
                                pts=int(r["pts"]),
                                row=r["row"],
                                path=r["path"],
                                dx_cm=point[0],
                                dy_cm=point[1],
                                distance_cm=np.linalg.norm(point),
                            )
                        )
        print(name, "source projections complete", flush=True)
    csv_file(out / "parameters.csv", params)
    csv_file(out / "measurements.csv", records)
    csv_file(out / "pairs.csv", list(pairs(records, targets)))
    if ground:
        csv_file(out / "fixed.csv", ground)


def gallery(tasks, targets, qs, proposals, out, views, *, cameras=None, focus=()):
    from .ptz_arc_report import pictures
    from .ptz_reconstruction import render, display_paths
    from ..session.ptz_parallax import CAMERA, REPLAY, backsubstitute, context
    from fractions import Fraction

    chosen = defaultdict(dict)
    marks = defaultdict(list)
    if cameras is None:
        for r in rows(out / "central.csv"):
            if not int(r["old"]):
                marks[r["programme"], int(r["pts"])].append((round(float(r["x"])), round(float(r["y"]))))
    elif (out / "identity.csv").is_file():
        for r in rows(out / "identity.csv"):
            if int(r["binding"]):
                triplet = [(round(float(r[t + "x"])), round(float(r[t + "y"]))) for t in ("", "left_", "right_")]
                marks[r["programme"], int(r["pts"])].append(triplet)
    for v in views:
        name, pts = v.split("/")
        require(name in tasks, "unknown gallery programme")
        chosen[name][int(pts)] = "指定时刻"
    for r in focus:
        chosen[r["programme"]][int(r["pts"])] = r.get("reason", "局部退步复核") + "　" + r["label"]
    # Cover favourable and unfavourable paired changes and the other camera angles.
    by_shot = defaultdict(dict)
    for r in rows(out / "pairs.csv"):
        if r["method"] == "shape" and r["variant"] in ("base", "joint"):
            key = r["programme"], r["shot"]
            by_shot[key].setdefault(int(r["pts"]), {})[r["variant"]] = abs(float(r["gap"]))
    for name, k in by_shot:
        values = by_shot[name, k]
        order = sorted(values, key=lambda t: values[t]["joint"] - values[t]["base"])
        for t, label in [(order[0], "间距变化最有利"), (order[-1], "间距变化最不利")]:
            chosen[name].setdefault(t, label)
    result = []
    for name, w in tasks.items():
        obj, scene = context(w, targets)
        templates = {}
        for k, s in w["shots"].items():
            q = qs[name, k]
            obs = selected(out / name / "shape.csv", k, targets)
            if obs and (name, k) not in by_shot:
                u = max(obs, key=lambda r: abs(float(r["dx"])))
                chosen[name].setdefault(int(u["pts"]), "单圈原始横偏较大")
            want = np.isin(q["pts"], list(chosen[name]))
            if not want.any():
                continue
            c0 = load_camera(w, k, seed_camera(w, k), "solution")
            models = {"base": (obj.f, c0)}
            field_ids = {"base": ()}
            for v in REPLAY if cameras is None else proposals:
                d = proposals[v][name, k]
                f = scene.shifted(obj, d[len(CAMERA) :]) if d[len(CAMERA) :].any() else obj.f
                field_ids[v] = tuple(d[len(CAMERA) :]) if f is not obj.f else ()
                models[v] = f, cameras[name, k, v] if cameras is not None else backsubstitute(c0, q, d, v)
            for i, image in pictures(w, q["pts"], want):
                t = int(c0.pts[i])
                sec = float(Fraction(*w["tb"]) * t)
                key = f"view_{len(result):03d}"
                for v in ("raw", *models):
                    if v == "raw":
                        pixels = image
                    else:
                        f, c = models[v]
                        # The shared field is the same across shots. Reuse only the
                        # static 3-D samples, always project at this exact source PTS.
                        stamp = field_ids[v]
                        if stamp not in templates:
                            templates[stamp] = display_paths(f)
                        pixels = render(w, f, c, i, image, k, display=templates[stamp])[:, :1920]
                        for xy in marks[name, t]:
                            if cameras is None or v == "base":
                                cv2.drawMarker(
                                    pixels, xy if cameras is None else xy[0], (0, 0, 255), cv2.MARKER_CROSS, 11, 1
                                )
                            else:
                                for point in xy[1:]:
                                    cv2.drawMarker(pixels, point, (255, 160, 0), cv2.MARKER_CROSS, 7, 1)
                    require(
                        cv2.imwrite(str(out / (key + "_" + v + ".png")), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 2]),
                        "view write",
                    )
                result.append(
                    dict(
                        key=key,
                        programme=name,
                        shot=k,
                        mount=s["mount"],
                        pts=t,
                        time=f"{int(sec//60):02d}:{sec%60:06.3f}",
                        reason=chosen[name].pop(t) + (f"　标记 {len(marks[name,t])}" if marks[name, t] else ""),
                    )
                )
        require(not chosen[name], "view outside live exposures")
    csv_file(out / "views.csv", result)
    return result


def view_scores(out):
    from .ptz_report import summary

    readings = defaultdict(list)
    for r in rows(out / "measurements.csv"):
        for pg in ("all", r["programme"]):
            for part in [r["role"], r["label"]]:
                for key in ("dx", "dy", "dw", "dh"):
                    if r.get(key):
                        readings[pg, r["mount"], r["method"], part, r["variant"], key].append(float(r[key]))
    for r in rows(out / "pairs.csv"):
        for pg in ("all", r["programme"]):
            readings[pg, r["mount"], r["method"], "pair", r["variant"], "gap"].append(float(r["gap"]))
    values = [
        dict(
            programme=p, mount=m, method=h, part=t, variant=v, metric=q, **summary(np.abs(x)), signed=np.median(x)
        )
        for (p, m, h, t, v, q), x in readings.items()
    ]
    csv_file(out / "views_summary.csv", values)
    return values


def check_replay(w, k, q, proposals, root):
    from ..session.ptz_parallax import REPLAY, backsubstitute
    from .ptz_replay import arrays

    base = arrays(root / (k + "_base.npz"))
    c = load_camera(w, k, seed_camera(w, k), "solution")
    require(
        str(base["grid"]) == w["grid_hash"]
        and np.array_equal(base["pts"], c.pts)
        and base["primary"] == q["primary"]
        and len(base["frame"]) == q["rows"],
        "wrong replay reference",
    )
    parts = {"base": base}
    for v in REPLAY:
        if v == "chord" and "chord" not in q:
            parts[v] = parts["cross"]
            continue
        rec = arrays(root / (k + "_" + v + ".npz"))
        d = proposals[v][root.name, k]
        cc = backsubstitute(c, q, d, v)
        require(
            str(rec["grid"]) == w["grid_hash"]
            and np.array_equal(rec["pts"], c.pts)
            and all(
                np.allclose(rec[h], x, atol=1.0e-8, rtol=0.0)
                for h, x in [("delta", d), ("ctrl", cc.ctrl), ("rig", cc.rig)]
            ),
            "stale trial camera",
        )
        parts[v] = rec
    for p in parts.values():
        require(
            len(p["err"]) == q["rows"]
            and np.isfinite(p["err"]).all()
            and np.isfinite(p["mid"]).all()
            and len(p["flow"]) == len(p["mid"]) == len(c.pts) - 1
            and np.array_equal(np.isfinite(p["flow"]), p["support"] > 0),
            "coverage mismatch",
        )
    return parts


def replay_scores(tasks, targets, qs, proposals, out, *, reader=None):
    from .ptz_report import summary

    scores, exposures, counts = [], [], []
    chords = defaultdict(list)
    for row in rows(out / "central.csv") if reader is None else ():
        if not int(row["old"]):
            chords[row["programme"], row["shot"]].append(int(row["idx"]))
    for name, w in tasks.items():
        accumulated = defaultdict(list)
        for k, s in w["shots"].items():
            mount = s["mount"]
            parts = check_replay(w, k, qs[name, k], proposals, out / name) if reader is None else reader(name, k)
            base = parts["base"]
            n = int(base["primary"])
            pts = base["pts"]
            frame = base["frame"][:n]
            counts.append(
                dict(
                    programme=name,
                    shot=k,
                    mount=mount,
                    exposures=len(pts),
                    intervals=len(pts) - 1,
                    primary=n,
                    archive=len(base["err"]) - n,
                )
            )
            masks = {str(layer): base["layers"] == layer for layer in np.unique(base["layers"])}
            for target in targets:
                code = target.rsplit("R", 1)[1]
                for prefix in (
                    target + ":",
                    "ice.lane" + code + ":",
                    "ice.house_connection_F" + code + "_" + target.split(".")[-1] + ":",
                ):
                    for label in set(base["labels"]):
                        if label.startswith(prefix):
                            masks[str(label)] = base["labels"] == label
                    masks[prefix[:-1]] = np.char.startswith(base["labels"], prefix)
            groups = {key: mask[base["path"][:n]] for key, mask in masks.items() if mask[base["path"][:n]].any()}
            if "rebound" in base:
                amended = base["rebound"]
                # Use the same rows for individual paths across versions. Score a pair only once.
                for key in groups:
                    if key.startswith("ice."):
                        groups[key] &= ~amended
                groups.update(rebound=amended, unchanged=~amended)
            if chords[name, k]:
                conflict = np.zeros(n, bool)
                conflict[chords[name, k]] = True
                groups["central"] = conflict
                groups["other"] = ~conflict
                groups["same_line_other"] = ~conflict & np.isin(
                    base["path"][:n], np.unique(base["path"][:n][conflict])
                )
            order = frame.argsort(kind="stable")
            by_frame = np.split(order, np.cumsum(np.bincount(frame, minlength=len(pts)))[:-1])
            for variant, trial in parts.items():
                common = dict(programme=name, mount=mount, variant=variant)
                err = abs(trial["err"][:n])
                marks = {
                    "primary": err,
                    "archive": abs(trial["err"][n:]),
                    "flow": trial["flow"],
                    "mid": trial["mid"],
                    "drift_100ms": np.linalg.norm(trial["drift"], axis=-1).ravel(),
                }
                for key, values in [*marks.items(), *((key, err[mask]) for key, mask in groups.items())]:
                    if len(values):
                        scores.append(dict(**common, shot=k, part=key, **summary(values)))
                        accumulated[mount, variant, key].append(values)
                        if key in marks or key in ("rebound", "unchanged"):
                            accumulated["all", variant, key].append(values)
                for i, ix in enumerate(by_frame):
                    line = dict(**common, shot=k, pts=int(pts[i]), count=len(ix))
                    if len(ix):
                        line.update(p95=np.percentile(err[ix], 95), peak=np.max(err[ix]))
                    if i + 1 < len(pts):
                        line.update(
                            next_pts=int(pts[i + 1]),
                            mid=trial["mid"][i],
                            flow_n=trial["support"][i],
                            flow=trial["flow"][i] if trial["support"][i] else "",
                        )
                    exposures.append(line)
        for (mount, variant, key), values in accumulated.items():
            scores.append(
                dict(
                    programme=name,
                    mount=mount,
                    variant=variant,
                    shot="all",
                    part=key,
                    **summary(np.concatenate(values)),
                )
            )
        print(name, "verified full replays", flush=True)
    csv_file(out / "coverage.csv", counts)
    csv_file(out / "exposures.csv", exposures)
    csv_file(out / "replay.csv", scores)
    return counts, scores


def report(tasks, spec, qs, proposals, out, views):
    from .ptz_audit import save_json
    from .ptz_inputs import read
    from ..session.ptz_parallax import REPLAY

    targets = spec["targets"]
    scores = view_scores(out)
    counts, replay = replay_scores(tasks, targets, qs, proposals, out)
    photos = gallery(tasks, targets, qs, proposals, out, views)
    stats = {h: sum(r[h] for r in counts) for h in ("exposures", "intervals", "primary", "archive")}
    stats["held_out"] = 0
    available = {
        p: {
            v: sum(
                r["n"]
                for r in replay
                if r["programme"] == p
                and r["mount"] == "all"
                and r["shot"] == "all"
                and r["part"] == "flow"
                and r["variant"] == v
            )
            for v in ("base", *REPLAY)
        }
        for p in tasks
    }
    shapes = [r for p in tasks for r in rows(out / p / "shape.csv")]
    stats.update(sampled=len(shapes), accepted=sum(int(r["accepted"]) for r in shapes))
    save_json(
        out / "result.json",
        dict(
            inputs=read(out / "parallax.json"),
            targets=targets,
            counts=stats,
            flow_intervals=available,
            screen=list(proposals),
            replayed=REPLAY,
            iterations=1,
            time_base={p: w["tb"] for p, w in tasks.items()},
            status="diagnostic_only",
        ),
    )
    html(out, spec, tasks, stats, scores, replay, photos)


def html(out, spec, tasks, stats, scores, replay, photos, *, multi=None, balance=False, shift=False, depth=False, marks=False, oblique=False, faceoff=None):
    from html import escape
    from .ptz_report import MOUNTS

    versions = {
        "base": "登记版",
        "camera": "只调相机",
        "inner": "只调内径",
        "joint": "联合",
        "cross": "加强其他机位",
        "chord": "穿心降权",
    }
    subtitle = "单步试算"
    marks = "红叉为新增穿心疑点"
    method = (
        "所有试算都允许镜内水平转角、俯仰和变焦随时间变化。只调相机固定场地，只调内径固定机头。"
        "联合版同时试调机头、圆心、内半径和相邻道线。加强其他机位版将非弧尖机位的整圈及间距附加项权重乘四。"
        "穿心降权版沿用加强版的机头和场地，仅将新增的穿过内圈中心的可疑线读数降至原权重的 5%，重新计算镜内 PTZ。冻结场地保持原值。"
    )
    if multi is not None:
        versions = {"base": "原绑定", "corrected": "只改材料", "cross": "上轮单步", "joint": "多轮联合"}
        subtitle = "冰线与靶圈　/　多轮联合优化"
        marks = "红叉为原线中点，蓝叉为改绑后同一剖面的两侧边界"
        method = (
            "只改材料沿用登记相机和冻结场地。上轮单步与多轮联合均使用修订后的材料计分。"
            "两条边界的法向误差按均方根计作一个样本。分材料表的具体路径只比较始终保留原身份的读数。"
            "对照中的形状观测也参与联合拟合，原片与拟合数据同源。候选保存在独立目录。"
        )

    if balance:
        versions = {
            "base": "登记参数",
            "prior": "上轮联合",
            "timing": "读出与 PTZ",
            "pan": "竖边与 PTZ",
            "ring": "加强圈形",
            "guard": "综合保护",
            "mix": "折中复算",
            "coupled": "位置与间距",
            "joint": "本轮候选",
        }
        subtitle = "横摇竖边与双圈间距"
        marks = "所有版本都使用原画和相同场地坐标系"
        method = (
            "登记参数使用相同改绑剖面计分。上轮联合沿用先前收敛的几何和相机。"
            "读出与 PTZ 固定上轮场地，调整副机滚动快门读出时间后复算连续 PTZ。竖边版增加原片亮度复测并平衡广告水平方向的信息量。"
            "加强圈形版在上述基础上联合调整共享场地、各机头与 PTZ，保护此前退步的圈边并加强同帧圈距。"
            "综合保护版进一步约束远处围挡、广告和模糊竖边的不确定范围。折中版为两套节目选用同一插值比例，重新求解副机连续 PTZ，"
            "对连续可见的强模糊边界加以保护。位置与间距版同时加强两圈绝对轮廓和相对间距。"
            "本轮候选限制原本贴合的局部区域继续退步，重新计算同一场地及各机位的物理参数，全部数据逐行复投。"
        )

    if shift:
        versions = {"base": "登记参数", "prior": "上轮平衡", "joint": "本轮副机"}
        subtitle = "副机横移与原画复读"
        marks = "三套参数使用同一曝光"
        method = (
            "本轮固定上轮共同场地和读出时间，只改副机每套节目内共享的机头和镜内连续 PTZ。"
            "同帧两圈的平均横偏与有向间距同时参与求解。广告、围挡、冰面分别约束局部移动。"
            "副机冰线两次复读一致且能求交时，加入横向约束，同一曝光限制合计权重。"
            "整圈的两次重读和告警复查只用于验收。对照与拟合同源。"
        )

    if depth:
        versions = {"base": "登记参数", "prior": "上轮副机", "joint": "景深与材料修订"}
        subtitle = "景深相对偏差与冰面材料复核"
        marks = "三版使用同一原片时刻"
        method = (
            "同帧双圈和广告竖边按原画减投影求有符号水平差，同时保护圈距和原来贴合的区域。"
            "两套节目共用场地，机头按节目和机位共享，固定读出时间。材料复查沿原像素两侧验证走向，"
            "要求两轮相机和两种复读均支持，并有相邻曝光佐证。另对跨节目重复的未建模疑点降权。"
            "随后固定场地和机头，按材料变化重算连续 PTZ。全片各版以相同原绑定计分，改绑后的残差另表列出。"
        )

    if marks:
        versions = {"base": "登记参数", "prior": "上轮景深", "joint": "圈边与图案修订"}
        subtitle = "主机圈边、副机景深与冰面图案"
        method = (
            "共用上一轮场地、机头读出时间和原片时钟。主机圈边逐点双窗重读，副机同时限制单圈、间距、竖边和相对横偏。"
            "从两套节目一致支持的图案中提取实测暗纹。另一节目的纹理用于复核身份，两套节目等权组成的轮廓提供弱法向约束。"
            "图案旁的浅线只用于检查。所有原始观测参与求解，公共残差表始终用原标签，修订身份和图案另表统计。"
        )

    if oblique:
        versions = {"base": "登记参数", "prior": "上轮圈边与图案", "joint": "本轮候选"}
        subtitle = "副机景深、端机浅角度冰线与球门区"
        method = ("场地与读出时间固定。副机在相同曝光上同时限制圈距与相对横偏，端机按原画复读的线段求解。"
                  "球门区利用亮度和色度变化区分蓝区两侧。原始读点全部保留，补测的圆弧边缘单独计分。")

    if faceoff:
        versions = {"base": "登记参数", "prior": "上轮场地与机头", "joint": "本轮联合解"}
        subtitle = "争球圈与相机联合优化"
        method = ("两套节目共用一个圆心和半径。每个安装机位共用一组物理参数，各镜头保留独立连续 PTZ。"
                  "保留原有材料账本、读出时间和其他场地参数。双窗复读参与拟合，两窗共用一份权重。")
        if next(iter(tasks.values())).get("circle_labels"):
            subtitle = "争球线、同心靶圈与相机联合试算"
            method = ("两套节目共用争球圈、靶心及各圈半径。固定内圈半径，沿用上轮读出时间与材料账本。"
                      "保留所有原始观测。靶圈的补充读数按视线方向降低权重。")

    def table(header, data, klass=""):
        def row(tag, values):
            return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"

        return (
            f'<div class="scroll"><table class="{klass}"><thead>'
            + row("th", header)
            + "</thead><tbody>"
            + "".join(row("td", r) for r in data)
            + "</tbody></table></div>"
        )

    def compare(pool, metric):
        info = {r["variant"]: r for r in pool}
        return (
            ([info["base"]["n"]] + [f'{info[v][metric]:.2f}' if v in info else "—" for v in versions])
            if info
            else ["—"] * (1 + len(versions))
        )

    select = []
    for pic in sorted(photos, key=lambda p: not p["reason"].startswith("指定时刻")):
        desc = (
            f'{pic["programme"]}　{pic["shot"]} / {pic["mount"]}　{pic["time"]}　PTS {pic["pts"]}　{pic["reason"]}'
        )
        select.append(f'<option value="{pic["key"]}">{escape(desc)}</option>')
    buttons = "".join(
        f'<button data-mode="{v}">{j}　{h}</button>'
        for j, (v, h) in enumerate({"raw": "原画", **versions}.items())
    )
    heading = ["样本数", *versions.values()]
    all_views = []
    by_programme = []
    tags = {
        "primary": "本版全部读点",
        "archive": "历史读点",
        "mid": "中点弯曲",
        "flow": "背景光流",
        "drift_100ms": "慢镜局部 100 ms",
        "advertisement": "广告",
        "board": "围挡",
        "ice": "冰面",
        "central": "新增穿心疑点",
        "rebound": "改绑的原剖面",
        "unchanged": "未改绑的本版读点",
        "other": "疑点镜头其余行",
        "same_line_other": "同镜同线其余行",
    }
    for name in ["all", *tasks]:
        lines = []
        for mt in sorted({r["mount"] for r in scores}):
            subset = [r for r in scores if r["programme"] == name and r["mount"] == mt]
            for h, p, m, title in [
                ("shape", "pair", "gap", "整圈间距"),
                ("flank", "pair", "gap", "弧尖间距"),
                ("shape", "target", "dx", "单圈中点横偏"),
                ("shape", "target", "dw", "单圈全宽"),
                ("shape", "control", "dx", "参照圈横偏"),
            ]:
                group = [r for r in subset if (r["method"], r["part"], r["metric"]) == (h, p, m)]
                if not group and title != "整圈间距":
                    continue
                lines.append([MOUNTS.get(mt, mt), title, *compare(group, "p50")])
        grid = table(["机位", "测量", *heading], lines)
        if name == "all":
            all_views.append(grid)
            continue
        proj = [r for r in replay if r["programme"] == name and r["shot"] == "all"]
        materials = []
        for mt in sorted({r["mount"] for r in proj}):
            for part in sorted({r["part"] for r in proj if r["mount"] == mt}):
                if part.startswith("ice.") and ":" in part and not part.endswith((":inner", ":outer")):
                    continue
                group = [r for r in proj if r["mount"] == mt and r["part"] == part and r["n"]]
                if group:
                    materials.append([MOUNTS.get(mt, "全片"), tags.get(part, part), *compare(group, "p95")])
        by_programme.append(
            f'<details><summary>{escape(name)}　·　{escape(tasks[name]["out"].name)}</summary>'
            + '<h3>原画读数　绝对误差中位数</h3>'
            + grid
            + '<h3>全量重投和帧间运动　P95</h3>'
            + table(["机位", "材料或指标", *heading], materials)
            + "</details>"
        )
    files = {
        "result.json": "运行与覆盖",
        "pairs.csv": "同帧两圈",
        "measurements.csv": "逐圈误差",
        "views_summary.csv": "全部假设",
        "parameters.csv": "参数变化",
        "replay.csv": "分材料残差",
        "coverage.csv": "逐镜覆盖",
        "exposures.csv": "逐曝光和区间",
        "fixed.csv": "历史冰面交点",
    }
    files["central.csv"] = "穿心读数"
    if multi is not None:
        files.update(
            {
                "identity.csv": "材料与读点追溯",
                "iterations.json": "逐轮代价",
                "rounds.csv": "逐轮分项",
                "common_shift.csv": "固定相机平移双圈",
                "regressions.csv": "局部退步明细",
                "candidate.json": "候选参数索引",
            }
        )
    if balance:
        files.update(
            {
                "verticals.csv": "逐条竖边",
                "motion.csv": "横摇与静止分项",
                "timing.csv": "读出时间估计",
                "protected/iterations.json": "综合保护迭代",
                "protected.csv": "重点保护的轮廓",
                "previous.csv": "上轮退步位置复查",
                "search.csv": "折中比例预估",
                "selection.json": "折中参数校验",
                "coupled/iterations.json": "轮廓与间距迭代",
                "regions.json": "局部保护与参数校验",
                "coincident.csv": "横摇同帧冰面与竖边",
                "alerts.csv": "各版本局部退步统计",
                "edgecheck.csv": "竖边告警双窗口复读",
            }
        )
    if shift:
        files.update({"icecheck.csv": "冰线与靶圈告警复查", "contours.csv": "整圈两次原读",
                      "repeat.csv": "整圈复读重投", "lateral.csv": "副机横向误差",
                      "persistent.csv": "冰面持续偏差", "runs.csv": "持续片段复核", "line_x.csv": "逐点冰线横偏",
                      "line_x_summary.csv": "分线横移", "synchronous.csv": "同帧双圈与竖边",
                      "fit.json": "求解记录", "candidate.npz": "完整候选参数"})
    if depth:
        files.update({"models.csv": "分项试算", "materials.csv": "逐点材料与原绑定对照",
                      "material_runs.csv": "原片段追溯", "contrast.csv": "景深分项复投"})
    if marks:
        files.update({"arc_scores.csv": "主机圈边分项", "arc_frames.csv": "逐帧圈边",
                      "marks.csv": "图案与邻线复读", "ridges.json": "实测暗纹坐标",
                      "previous_runs.csv": "上轮固定片段逐段复查"})
    if oblique:
        files.update({"paint_scores.csv": "浅角度与球门区分项", "paint_frames.csv": "曝光分项", "goal_edges.csv": "蓝区补测与冲突", "fixed_paint.csv": "固定片段复查"})
    if faceoff:
        files.update({"faceoff.csv": "争球圈分项", "faceoff_frames.csv": "逐曝光同点对照", "fit.json": "联合求解记录"})
        files.update({"paired.csv": "跨机位差异", "parallel.csv": "同曝光冰线", "orientation.csv": "直径方向性"})
    downloads = "".join(f'<a href="{k}">{v}</a>' for k, v in files.items() if (out / k).exists())
    title = escape(faceoff or " / ".join(spec["targets"]))
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}　跨节目对照</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#10151a;color:#ecf0f4;font:15px/1.6 system-ui,sans-serif}}
main{{max-width:1350px;padding:20px;margin:auto}} h1,h2,h3{{letter-spacing:.02em;font-weight:600}}
h1{{font-size:28px;margin:.35em 0}} h2{{font-size:21px;margin-top:1.6em}} p{{color:#b6c3cf;margin:.5em 0}}
small,a{{color:#77dac4}} a{{margin-right:18px;display:inline-block}} button,select,summary{{cursor:pointer}}
nav{{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}} select,button{{font:inherit;padding:6px 10px;border:1px solid #36424d;
border-radius:5px;color:inherit;background:#1b242c}} select{{max-width:100%;flex:1;min-width:150px}}
button.active{{background:#92e4ca;color:#13282d}} #canvas{{overflow:auto;line-height:0;max-height:78vh}}
img{{width:100%;cursor:zoom-in}} img.zoom{{width:1920px;max-width:none;cursor:zoom-out}}
.scroll{{overflow:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{text-align:right;padding:7px 12px;border-bottom:1px solid #2c363f}} th{{background:#26343e}}
td:nth-child(-n+2),th:nth-child(-n+2){{text-align:left}} td:nth-child(4){{color:#afbac6}}td:last-child{{color:#88dbca}}
summary{{padding:12px 0;color:#9adfd2;font-weight:600}} details{{border-top:1px solid #34424e;padding-bottom:6px}}
</style><main><small>共同场地　/　多机位实测　/　{subtitle}</small>
<h1>{title}　原片与相机对照</h1>
<p>{stats['exposures']:,} 个曝光　·　{stats['intervals']:,} 个镜内区间　·　{stats['primary']+stats['archive']:,} 条观测与派生约束　·　零留出</p>
<nav><button id="prev">←</button><select id="frame">{''.join(select)}</select><button id="next">→</button></nav>
<nav>{buttons}</nav><div id="canvas"><img id="picture" alt="相同原片时刻的不同投影"></div>
<p>数字键切换版本，左右键换帧。点击画面切换原始像素尺寸。黄色为冰线，蓝色为围挡，绿色为广告，{marks}。</p>
{multi if multi is not None else ""}
<h2>同帧间距与轮廓偏差　·　像素</h2>
<p>表中为绝对误差中位数。间距取同帧两个横向极值中点的水平差。短横表示缺少双圈读数。两种读法会用到同一帧，请分开看。</p>
{''.join(all_views)}
<h2>逐节目检查</h2>
<p>整圈复读 {stats['sampled']} 次，保留 {stats['accepted']} 次，含参照圈。零留出指所有原有观测均参加计算。整圈复读也是拟合输入。</p>
<p>主表按本版观测行计，历史行单列。帧间弯曲来自模型，光流按有匹配的区间计。残差用原画像素，历史交点单列厘米单位。</p>
{''.join(by_programme)}
<h2>方法与数据</h2>
<p>{method}</p>
{downloads}</main>"""
    script = """
<script>
const frame=document.querySelector('#frame'), pic=document.querySelector('#picture');
const buttons=[...document.querySelectorAll('[data-mode]')];
const candidate=buttons.findIndex(b=>b.dataset.mode==='joint');
let current=candidate;
function show(index=current){
  current=index;
  buttons.forEach((b,i)=>b.classList.toggle('active',i===index));
  pic.src=frame.value+'_'+buttons[current].dataset.mode+'.png';
  pic.alt=frame.selectedOptions[0].text+' '+buttons[current].textContent;
}
function move(n){frame.selectedIndex=(frame.selectedIndex+n+frame.length)%frame.length;show()}
document.querySelector('#prev').onclick=()=>move(-1);
document.querySelector('#next').onclick=()=>move(1);
frame.onchange=()=>show();
buttons.forEach((b,i)=>b.onclick=()=>show(i));
document.querySelectorAll('[data-revisit]').forEach(b=>b.onclick=()=>{
  frame.value=b.dataset.revisit;show(candidate);frame.scrollIntoView({block:'center'});
});
document.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target===frame)return;
  if(/^[0-9]$/.test(e.key)&&+e.key<buttons.length)show(+e.key);
  if(e.key==='ArrowLeft')move(-1);
  if(e.key==='ArrowRight')move(1);
});
pic.onclick=e=>{
  const u=e.offsetX/pic.clientWidth,v=e.offsetY/pic.clientHeight;
  pic.classList.toggle('zoom');
  const box=pic.parentNode;
  box.scrollLeft=u*pic.clientWidth-box.clientWidth/2;
  box.scrollTop=v*pic.clientHeight-box.clientHeight/2;
};
show();
</script></html>"""
    (out / "index.html").write_text(page + script, encoding="utf-8")
