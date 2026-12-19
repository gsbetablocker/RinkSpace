"""Board crown from independent luma/chroma transects at the native exposure."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np

from . import ptz_line_audit as la, ptz_rail_profiles as rail
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from ..session.ptz_experiment import save_arrays


def shoulder(luma, crossing):
    """Bright shoulder on the *front* blue-white boundary. No model residuals."""
    r = np.arange(len(luma))[:, None]
    centre = np.rint(crossing - rail.U[0]).astype(int)
    require(luma.shape == (len(centre), 3, len(rail.U)), "missing crown transect")
    j = np.clip(centre[:, None] + np.arange(-7, 8), 0, len(rail.U) - 1)
    x = luma[r, :, j].astype(float).transpose(0, 2, 1)
    d = x[:, :, 4:] + 2 * x[:, :, 3:-1] - 2 * x[:, :, 1:-3] - x[:, :, :-4]
    peak = np.argmax(d, axis=2).clip(1, d.shape[2] - 2)
    a, b, h = np.take_along_axis(d, peak[:, :, None] + np.arange(-1, 2), axis=2).transpose(2, 0, 1)
    y = centre[:, None] + rail.U[0] + peak - 5 + 0.5 * (h - a) / np.maximum(2 * b - a - h, 1.0)
    value = np.median(y, axis=1)
    good = (np.min(b, axis=1) > 42) & (np.ptp(y, axis=1) < 1.8) & (abs(value - crossing) < 2.5)
    return value, good


def extract(out, workers):
    """Keep both old crossings, the direct lower shoulder, and all failures."""
    raw = out / "rail_profiles"
    scans = out / "rails"
    inputs = dict(
        schema="rinkspace.crown-luma/1", raw=digest(raw / "files.json"), scan=digest(scans / "files.json")
    )
    token = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    folder = out / "grazing/crowns" / token
    folder.mkdir(parents=True, exist_ok=True)
    book = folder / "files.json"
    originals, measurements = read(raw / "files.json"), read(scans / "files.json")
    require(set(originals) == set(measurements), "missing crown captures")
    done = read(book) if book.exists() else {}

    def one(k):
        path = folder / k
        require(digest(scans / k) == measurements[k] and digest(raw / k) == originals[k], "changed crown source")
        if k in done:
            require(digest(path) == done[k], "changed crown reading")
            return k, done[k]
        a = arrays(scans / k)
        u = arrays(raw / k)
        require(
            str(a["profiles"]) == originals[k]
            and all(
                np.array_equal(a[h], u[h])
                for h in ("use", "source", "clock", "tb", "station", "frame", "uv", "path")
            ),
            "other crown scans",
        )
        ix = np.flatnonzero(a["use"] % 2 == 0)
        i = a["use"][ix] // 2
        y, good = shoulder(u["raw"][ix, :, 0, :], a["values"][ix, 1])
        uv = a["uv"][i, 0].copy()
        lower = y + uv[:, 1]
        uv[:, 1] += a["values"][ix, 0]
        path.parent.mkdir(exist_ok=True)
        save_arrays(
            path,
            source=a["source"],
            pts=a["clock"],
            tb=a["tb"],
            frame=a["frame"][i],
            station=a["station"][i],
            pid=np.full(len(i), a["path"][0], int),
            index=ix,
            uv=uv,
            lower=lower,
            found=a["valid"][ix],
            good=good & a["valid"][ix],
        )
        return k, digest(path)

    with ThreadPoolExecutor(workers) as pool:
        result = dict(pool.map(one, measurements))
    if book.exists():
        require(done == result and read(folder / "inputs.json") == inputs, "incomplete crown ledger")
    else:
        save_json(folder / "inputs.json", inputs)
        save_json(book, result)
    return folder


def project(f, c, a, metres, face):
    """Positive error is down. Only the shoulder and colour silhouette are direct."""
    from .ptz_conflicts import inward

    select = a["found"]
    fr, station, pid, uv = [a[k][select] for k in ("frame", "station", "pid", "uv")]
    xyz, n, g, sil = rail.rail_projection(f, c, fr, pid, station, uv, 0.0, metres)
    low = uv.copy()
    low[:, 1] = a["lower"][select]
    _, _, _, front = rail.rail_projection(f, c, fr, pid, station, low, -face, metres)
    ratio = np.zeros(len(g))
    if len(g):
        key = f.keys[pid[0]]
        tangent = f.at(key, station)[1]
        p = c.project(f.core, fr, xyz, jac=True)
        H = np.einsum("ni,nij->nj", n, p["jacobian_xyz"])
        ratio = np.sum(H[:, :2] * inward(xyz[:, :2], tangent[:, :2]), 1) * 0.01 / (metres * g)
    return dict(
        frame=fr,
        station=station,
        x=uv[:, 0],
        g=g,
        ratio=ratio,
        sil=sil,
        front=front,
        width=(low[:, 1] - uv[:, 1]) / g,
        good=a["good"][select],
    )


def grazing(q, opts):
    return (
        q["good"]
        & (q["ratio"] >= opts["minimum_incidence"])
        & (q["g"] >= opts["pixels_per_cm"])
        & (q["width"] >= opts["face_cm"] - 0.65)
        & (q["width"] <= opts["face_cm"] + 4.5)
    )


def course_fit(samples, period, opts):
    """Neighbouring stations, equal votes per programme. No image-coordinate offsets."""
    step = opts["spacing_m"]
    limit = opts["max_cm"]
    require(step > 0 and 0 < limit < opts["face_cm"] and opts["min_programmes"] >= 2, "invalid crown calibration")
    nodes = np.linspace(0, period, int(np.ceil(period / step)) + 1)
    height = np.zeros(len(nodes))
    proof = []
    for i, node in enumerate(nodes[:-1]):
        votes = {}
        for name, (s, offset) in samples.items():
            mask = abs((s - node + period * 0.5) % period - period * 0.5) <= step
            if mask.sum() >= opts["min_samples"]:
                votes[name] = float(np.median(offset[mask]))
        if votes:
            v = np.asarray(list(votes.values()))
            close = v[abs(v - np.median(v)) <= opts["spread_cm"] * 0.5]
            if len(close) >= opts["min_programmes"] and 2 * len(close) > len(v):
                height[i] = np.clip(np.median(close), -limit, limit)
            proof.append(dict(course_m=float(node), cm=float(height[i]), votes=votes))
    height[-1] = height[0]
    # A broad interpolation cell must not carry one side of a gate into
    # the unsupported side, including across the board's periodic origin.
    if "taper_m" in opts:
        fade = opts["taper_m"]
        require(0 < fade <= step, "invalid crown taper")
        runs = [s for s, _ in samples.values() if len(s) >= opts["min_samples"]]
        if runs:
            support = np.unique(np.concatenate(runs))
            gaps = [
                (a, b)
                for a, b in zip(support, np.r_[support[1:], support[0] + period], strict=True)
                if b - a > 2.0 * step
            ]
            turns = np.array([v % period for a, b in gaps for v in (a, a + fade, b - fade, b)])
            dense = np.union1d(nodes, turns)
            height = np.interp(dense, nodes, height)
            for a, b in gaps:
                t = (dense - a) % period
                use = t <= b - a
                height[use] *= np.clip(1.0 - np.minimum(t[use], b - a - t[use]) / fade, 0.0, 1.0)
            nodes = dense
            height[-1] = height[0]
    return dict(course_m=nodes.tolist(), height_cm=height.tolist(), votes=proof)


def calibrate(folder, ref, f, metres, opts, workers):
    book = read(folder / "files.json")
    verified = read(ref / "verified.json")
    require(
        set(book) == set(verified) and opts["pixels_per_cm"] > 0 and opts["minimum_incidence"] > 0,
        "invalid crown coverage",
    )

    def one(name):
        a = arrays(folder / name)
        require(digest(ref / "parameters" / name) == verified[name]["parameters"], "changed crown control")
        c, tb, _ = la.open_camera(ref / "parameters", name, full_scene=True)
        require(np.array_equal(a["pts"], c.pts) and np.array_equal(tb, a["tb"]), "other crown clock")
        q = project(f, c, a, metres, opts["face_cm"])
        j = grazing(q, opts)
        return name.split("/")[0], np.c_[q["station"][j] * metres, -q["front"][j] / q["g"][j]]

    grouped = {}
    with ThreadPoolExecutor(workers) as pool:
        for pg, data in pool.map(one, book):
            grouped.setdefault(pg, []).append(data)
    return course_fit({pg: np.vstack(a).T for pg, a in grouped.items()}, f.period * metres, opts)


def correction(cap, station, metres):
    return np.interp(station * metres, cap["course_m"], cap["height_cm"])


def rows(f, c, q, a, B, chart, profile, metres):
    """Add one bounded, resolved front-face constraint per exposure in total."""
    from ..session import ptz_grazing_fit as gf, ptz_marking_profile as mp

    cap = profile["crown"]
    require(all(np.array_equal(q[k], a[k]) for k in ("source", "tb", "pts")), "foreign cap")
    r = project(f, c, a, metres, cap["face_cm"])
    mask = grazing(r, cap)
    if "rail_side" in q:
        # A silhouette does not constrain the ice relative to the advertising plane at grazing incidence.
        top = q["rail_side"] == 0
        require(
            np.array_equal(q["rail_station"][top], r["station"])
            and np.array_equal(q["rail_uv"][top], a["uv"][a["found"]]),
            "changed crown columns",
        )
        q["rail_screen"] = top.copy()
        q["rail_screen"][np.flatnonzero(top)[r["ratio"] >= cap["minimum_incidence"]]] = False
    if not mask.any():
        return
    ix = np.flatnonzero(a["found"])[mask]
    s = a["station"][ix]
    frame = a["frame"][ix]
    uv = a["uv"][ix].copy()
    uv[:, 1] = a["lower"][ix]
    dz = correction(cap, s, metres) - cap["face_cm"]
    xyz, n, g, e = rail.rail_projection(f, c, frame, a["pid"][ix], s, uv, dz, metres)
    _, t, j = gf.derivatives(f, c, frame, xyz, n, np.zeros(len(frame)), metres)
    cols = [j[:, 3:9]]
    if chart is not None:
        cols.append(j[:, 5, None] * (gf.cp.spline_basis(c, t) @ chart))
    cols.extend([j[:, 9:], np.zeros((len(e), mp.count(profile))), e])
    mass = cap["weight"] / np.bincount(frame)[frame]
    scale = np.sqrt(
        mass * np.minimum(1.0, 2.0 / np.maximum(0.01, abs(e))) / (1.0 + (cap["uncertainty_cm"] * g) ** 2)
    )
    L = gf.local_design(c, t, j, B)
    return L.multiply(scale[:, None]).tocsr(), np.column_stack(cols) * scale[:, None]


def fixed_installation(ctx, job, cfg, out, dest, system, workers):
    """Refit the same spline and shared scene with the print increments fixed at zero."""
    from ..session import ptz_grazing_fit as gf

    key = read(dest / "inputs.json")
    opts = key["config"]
    if "rms_slack" in opts["profile"]["installation"]:
        from ..session.ptz_installation import control_input

        key, token = control_input(key)
        dest = dest.parent / token
        opts = key["config"]
        require(read(dest / "inputs.json") == key, "wrong installation control")
    folder = dest / "crown_only"
    folder.mkdir(exist_ok=True)
    binding = dict(key, held_installation=True)
    if (folder / "inputs.json").exists():
        require(read(folder / "inputs.json") == binding, "wrong fixed installation")
    else:
        save_json(folder / "inputs.json", binding)
    steps = gf.solve(system, prior=opts["prior"], active=gf.RIG + gf.PLANE + ("response", "carrier", "profile"))
    width = len(opts["profile"]["installation"]["axes"])
    require(all(not step[2][-width:].any() for step in steps.values()), "released print control")
    gf.verify_all(ctx, job, cfg, out, opts, folder, steps, workers)
    return folder


def matched_stations(station, x, mask, errors):
    """One vote per exact physical station in the same shot. Require repeats on both sides."""
    areas = {"centre": (x >= 720) & (x < 1200), "left": x < 320, "right": x >= 1600}

    def medians(inside):
        idx = np.flatnonzero(inside & mask)
        if not len(idx):
            return {}
        idx = idx[np.argsort(station[idx], kind="stable")]
        return {
            station[j[0]]: np.median(errors[j], axis=0)
            for j in np.split(idx, np.flatnonzero(np.diff(station[idx])) + 1)
            if len(j) >= 2
        }

    core = medians(areas["centre"])
    for side in ("left", "right"):
        rim = medians(areas[side])
        yield side, np.asarray([rim[s] - core[s] for s in sorted(core.keys() & rim.keys())]).reshape(
            -1, errors.shape[1]
        )


def report(ctx, out, dest, reference, control, workers):
    """Score identical measured columns and strokes, preserving the older edition."""
    from .ptz_report import csv_file
    from .ptz_grazing import trial_path
    from ..session.ptz_installation import placed, feature_groups
    from collections import defaultdict

    key = read(dest / "inputs.json")
    opts = key["config"]
    cap = opts["profile"]["crown"]
    spec = opts["profile"]["installation"]
    trial = trial_path(out, opts)
    folders = {"reference": reference, "crown": control, "candidate": dest}
    ledgers = {tag: read(d / "verified.json") for tag, d in folders.items()}
    fields = {}
    w = next(iter(ctx[0].values()))
    for tag, d in folders.items():
        fields[tag] = la.candidate_field(w, arrays(d / "parameters/scene.npz"))
    f = fields["candidate"]
    labels, base, now = f.placement
    metres = cap["metres"]
    dims = []
    for i, label in enumerate(labels):
        row = dict(label=label)
        for tag, param in (("before", base), ("after", now)):
            centre = placed(np.array([0.5, 0.5]), param, 2 + 3 * i)
            row.update(
                {
                    tag + "_" + k: float(v * metres * 1000.0)
                    for k, v in zip(
                        ("width_mm", "height_mm", "centre_s_mm", "centre_z_mm"),
                        [*np.exp(param[:2]), *centre],
                        strict=True,
                    )
                }
            )
            row[tag + "_radians"] = float(param[4 + 3 * i])
        dims.append(row)
    csv_file(dest / "installations.csv", dims)
    crowns = out / "grazing/crowns" / key["crowns"]
    ledger = read(crowns / "files.json")
    require(
        digest(crowns / "files.json") == key["crown_digest"]
        and all(set(x) == set(ledger) for x in ledgers.values()),
        "incomplete crown comparison",
    )
    index = read(trial / "replay.json")["files"]
    mounts = read(out / "grazing/response/files.json")
    stroke = feature_groups(f.keys)

    def one(name):
        pg, shot = name[:-4].split("/")
        source = trial / "fit" / name
        require(digest(source) == index[name] and ledger[name] == digest(crowns / name), "changed material")
        a = arrays(crowns / name)
        orig = arrays(source)
        letters = arrays(out / "grazing/words" / key["words"] / name)
        codes = orig["pid"]
        primary = np.arange(len(codes)) < int(orig["primary"])
        direct = primary & ~orig["fixed"]
        stats = {}
        outcomes = []
        reprojections = []
        word = []
        for tag, d in folders.items():
            path = d / "replay" / name
            require(digest(path) == ledgers[tag][name]["replay"], "changed installation replay")
            with np.load(path) as r:
                require(
                    np.array_equal(r["pts"], a["pts"])
                    and np.array_equal(r["tb"], a["tb"])
                    and np.array_equal(r["stable"], letters["stable"]),
                    "unpaired installation replay",
                )
                outcomes.append(r["err"])
                word.append(r["word"])
            cam, tb, _ = la.open_camera(d / "parameters", name, full_scene=True)
            require(np.array_equal(a["pts"], cam.pts) and np.array_equal(a["tb"], tb), "mismatched crown time")
            reprojections.append(project(fields[tag], cam, a, metres, cap["face_cm"]))
        e = np.stack(outcomes, axis=1)
        wxy = np.stack(word, axis=1)
        for label in labels:
            match = (orig["labels"] == label)[codes]
            if match.any():
                stats[label, "archive"] = e[match & ~primary]
                stats[label, "fixed"] = e[match & primary & orig["fixed"]]
                hit = np.flatnonzero(match & direct)
                stats[label, "contour"] = e[hit]
                for side in ("top", "bottom", "vertical", "inside"):
                    stats[label, side] = e[hit[stroke[codes[hit]] == side]]
            use = (letters["label"] == label) & letters["stable"]
            if use.any():
                stats[label, "word_xy"] = np.linalg.norm(wxy[use], axis=2)
                stats[label, "word_x"] = wxy[use, :, 0]
                stats[label, "word_y"] = wxy[use, :, 1]
        stats["board", "old_top"] = e[(orig["labels"] == "board.top")[codes] & primary]
        stats["board", "old_bottom"] = e[(orig["labels"] == "board.bottom")[codes] & primary]
        r = reprojections[0]
        sil = np.column_stack([s["sil"] for s in reprojections])
        front = np.column_stack([s["front"] for s in reprojections])
        steep = grazing(r, cap)
        right = r["x"] >= 1600
        normal = r["good"] & (r["ratio"] <= 0.03) & (r["g"] >= cap["pixels_per_cm"])
        for label, m in (
            ("grazing", steep),
            ("grazing_right", steep & right),
            ("normal_right", normal & right),
            ("normal_centre", normal & (r["x"] >= 720) & (r["x"] < 1200)),
        ):
            stats[label, "silhouette"] = sil[m]
            if label.startswith("grazing"):
                stats[label, "shoulder"] = front[m]
        records = []
        for j in np.flatnonzero(steep):
            row = dict(
                programme=pg,
                shot=shot,
                pts=int(cam.pts[r["frame"][j]]),
                x=r["x"][j],
                station_m=r["station"][j] * metres,
                width_cm=r["width"][j],
                px_cm=r["g"][j],
                ratio=r["ratio"][j],
            )
            for i, h in enumerate(folders):
                row[h + "_silhouette"] = sil[j, i]
                row[h + "_shoulder"] = front[j, i]
            records.append(row)
        pairs = {}
        for group, mask, err in (("normal", normal, sil), ("grazing", steep, front)):
            for region, values in matched_stations(r["station"], r["x"], mask, err):
                pairs[mounts[name]["mount"], group, region] = values
        return pg, shot, stats, records, pairs

    grouped = defaultdict(list)
    points = []
    matched = defaultdict(list)

    def summarize(pg, shot, label, kind, V):
        row = dict(programme=pg, shot=shot, label=label, feature=kind, n=len(V))
        for k, v in zip(folders, V.T, strict=True):
            row.update(
                {
                    k + "_p95": np.percentile(abs(v), 95),
                    k + "_over4": int(np.sum(abs(v) > 4)),
                    k + "_median": np.median(v),
                    k + "_rms": np.mean(v**2) ** 0.5,
                }
            )
        return row

    summary = []
    with ThreadPoolExecutor(workers) as pool:
        for pg, shot, stats, records, pairs in pool.map(one, ledger):
            points.extend(records)
            for identity, v in pairs.items():
                matched[identity].append(v)
            for (label, kind), v in stats.items():
                if not len(v):
                    continue
                summary.append(summarize(pg, shot, label, kind, v))
                grouped[pg, label, kind].append(v)
                grouped["all", label, kind].append(v)
    for (pg, label, kind), values in sorted(grouped.items()):
        summary.append(summarize(pg, "all", label, kind, np.vstack(values)))
    csv_file(dest / "crown_columns.csv", points)
    csv_file(dest / "crown_scores.csv", summary)
    positions = []
    for (mount, group, region), values in sorted(matched.items()):
        v = np.vstack(values)
        row = dict(mount=mount, group=group, region=region, matched=len(v))
        if len(v):
            for k, h in zip(folders, v.T, strict=True):
                row[k + "_median"] = np.median(h)
                row[k + "_p95"] = np.percentile(abs(h), 95)
        positions.append(row)
    csv_file(dest / "crown_positions.csv", positions)
