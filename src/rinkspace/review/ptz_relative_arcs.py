"""Same-exposure checks of a stripe, the two sides of an annulus and printed words."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
from scipy import ndimage

from . import ptz_grazing as gr, ptz_line_audit as la
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from .ptz_audit import save_json
from ..session.ptz_experiment import save_arrays


def peaks(raw, frame, col, predicted, slope):
    """Read outer/far, middle/far, middle/near, outer/near. Positive Y points down."""
    # Work on the original luminance strips. Shift each strip by its own
    # tangent only for comparing its measured location with its neighbours.
    pos = predicted[:, :, None] + slope[:, :, None] * [-16.0, 0.0, 16.0]
    row = np.rint(pos).astype(int)
    offsets = np.arange(-18, 19)
    y = row[:, :, :, None] + offsets
    pix = (
        raw[
            frame[:, None, None, None],
            col[:, None, None, None],
            np.arange(3)[None, None, :, None],
            y.clip(0, raw.shape[-1] - 1),
        ]
        / gr.STRIP
    )
    smooth = ndimage.gaussian_filter1d(pix, 1.35, axis=-1)
    direction = np.array([-1.0, 1.0, -1.0, 1.0])[None, :, None]
    grad = np.gradient(smooth, axis=-1) * direction[:, :, :, None]
    k = 6 + np.argmax(grad[:, :, :, 6:-6], axis=3)

    def get(a, i):
        return np.take_along_axis(a, i[:, :, :, None], axis=3)[..., 0]

    l, g, r = [get(grad, k + step) for step in (-1, 0, 1)]
    dy = 0.5 * (r - l) / np.maximum(2 * g - l - r, 1.0e-6)
    shift = row - pos + k - 18 + dy.clip(-0.5, 0.5)
    contrast = (get(smooth, k + 4) - get(smooth, k - 4)) * direction
    visible = (row >= 18) & (row < raw.shape[-1] - 18)
    good = visible & (k > 6) & (k < 30) & (g > 0.48) & (contrast > 3.0) & (get(smooth, k) > 92.0)
    agree = good & (abs(shift - np.median(shift, axis=-1, keepdims=True)) < 1.8)
    count = agree.sum(2)
    offset = (shift * agree).sum(2) / np.maximum(count, 1)
    return predicted + offset, count, shift, contrast


def annuli(raw, field, cam, labels, hud):
    """Keep the two edges of each side together. No predicted or mirrored observations."""
    require(np.array_equal(raw["pts"], cam.pts) and np.array_equal(raw["x"], gr.X), "wrong arc clock")
    ids = {p["label"]: k for k, p in field.paths.items()}
    sides = [gr.addresses(field, cam, ids[h], 0.0, max_slope=0.35, max_span=360.0) for h in labels]
    if any(s is None for s in sides):
        return {}
    keys = [s["frame"] * len(gr.X) + s["col"] for s in sides]
    both, i, j = np.intersect1d(*keys, return_indices=True)
    if not len(both):
        return {}
    frame, col = divmod(both, len(gr.X))

    def stack(k):
        return np.column_stack((sides[0][k][i, 0], sides[1][k][j], sides[0][k][i, 1]))

    station = stack("station")
    pred, slope = stack("y"), stack("slope")
    out = []
    for k in range(0, len(frame), 1024):
        s = slice(k, k + 1024)
        out.append(peaks(raw["raw"], frame[s], col[s], pred[s], slope[s]))
    obs, count, shift, contrast = [np.concatenate(a) for a in zip(*out)]
    # One flag per side. Preserve individual failed profiles.
    d = obs - pred
    gaps = pred[:, 1::2] - pred[:, ::2]
    span = obs[:, 1::2] - obs[:, ::2]
    flags = np.zeros(gaps.shape, np.uint8)
    flags[(gaps < 7.0) | (pred[:, 2:3] - pred[:, 1:2] < 10.0)] = 1
    flags[(count.reshape(-1, 2, 2).min(2) < 2) & (flags == 0)] = 2
    flags[((span < 6.0) | (abs(span - gaps) > np.maximum(3.5, 0.28 * gaps))) & (flags == 0)] = 3
    for side in range(2):
        cols = slice(2 * side, 2 * side + 2)
        issue = gr.occluded(raw, dict(frame=frame, col=col, edges=obs[:, cols]), hud)
        flags[issue, side] = 4
        # A second column of this same annulus must confirm both edge shifts.
        valid = flags[:, side] == 0
        cols0 = np.full(len(cam.pts) * len(gr.X), -1, int)
        cols0[both[valid]] = np.flatnonzero(valid)
        support = np.zeros(len(frame), int)
        for step in (-3, -2, -1, 1, 2, 3):
            other = cols0[(both + step).clip(0, len(cols0) - 1)]
            support += (
                (other >= 0)
                & (both + step >= 0)
                & (both + step < len(cols0))
                & (frame[other] == frame)
                & (np.max(abs(d[:, cols] - d[other, cols]), axis=1) < 2.5 + 0.4 * abs(step))
            )
        flags[valid & (support == 0), side] = 5
    return dict(
        frame=frame,
        col=col,
        station=station,
        predicted=pred,
        slope=slope,
        observed=obs,
        strength=contrast,
        shifts=shift,
        count=count,
        flags=flags,
    )


def capture(out, reference, field, opts, hud, workers):
    """Bind all readings to an immutable solution and to the original strip archive."""
    root = out / "grazing"
    folders = [root / "strips", root / "cross_view/strips"]
    manifests = [read(f / "files.json") for f in folders]
    shots = read(reference / "verified.json")
    require(
        set(manifests[0]).isdisjoint(manifests[1]) and set(manifests[0]) | set(manifests[1]) == set(shots),
        "incomplete strip archive",
    )
    binding = dict(
        schema="rinkspace.relative-annulus/2",
        labels=opts["labels"],
        hud=hud,
        strips=[digest(v / "files.json") for v in folders],
        baseline=digest(reference / "parameters/cameras.json"),
    )
    folder = root / "arc_depth" / hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:12]
    folder.mkdir(exist_ok=True, parents=True)
    book = folder / "files.json"
    if (folder / "inputs.json").exists():
        require(read(folder / "inputs.json") == binding, "different arc input")
    else:
        save_json(folder / "inputs.json", binding)
    known = read(book) if book.exists() else {}

    def one(name):
        path = folder / name
        if name in known:
            require(digest(path) == known[name]["sha"], "changed arc evidence")
            return name, known[name]
        j = int(name in manifests[1])
        source = folders[j] / name
        require(digest(source) == manifests[j][name], "changed native strips")
        cam, tb, _ = la.open_camera(reference / "parameters", name, full_scene=True)
        raw = arrays(source)
        require(np.array_equal(tb, raw["tb"]), "arc timebase")
        data = annuli(raw, field, cam, opts["labels"], hud)
        path.parent.mkdir(exist_ok=True)
        save_arrays(path, pts=cam.pts, tb=tb, source=raw["source"], labels=opts["labels"], **data)
        n = int((data["flags"] == 0).sum()) if data else 0
        return name, dict(
            sha=digest(path),
            sides=n,
            frames=int(len(np.unique(data["frame"][(data["flags"] == 0).any(1)]))) if n else 0,
        )

    with ThreadPoolExecutor(workers) as pool:
        for name, record in pool.map(one, shots):
            if name not in known:
                known[name] = record
                save_json(book, known)
    require(set(known) == set(shots), "incomplete paired arcs")
    return folder


def readings(data):
    """Flatten visible sides without introducing a point from the missing side."""
    if "flags" not in data or not np.any(data["flags"] == 0):
        return
    h, b = np.nonzero(data["flags"] == 0)
    i = h.repeat(2)
    j = (2 * b[:, None] + [0, 1]).ravel()
    return dict(
        frame=data["frame"][i],
        x=gr.X[data["col"][i]],
        y=data["observed"][i, j],
        station=data["station"][i, j],
        side=b.repeat(2),
        kind=((j == 1) | (j == 2)).astype(int),
        channel=j,
        initial=(data["observed"] - data["predicted"])[i, j],
    )


def project(field, camera, data, record):
    """Re-intersect the same sensor columns on the same near/far branches."""
    require(np.array_equal(data["pts"], camera.pts), "different arc exposure clock")
    keys = {v["label"]: k for k, v in field.paths.items()}
    frame = record["frame"]
    station = np.empty(len(frame))
    y = np.empty_like(station)
    slope = np.empty_like(station)
    pid = np.zeros(len(frame), int)
    for h, label in enumerate(data["labels"]):
        k = keys[label]
        i = record["kind"] == h
        s, yy, d, ok = gr.at_x(field, camera, k, frame[i], record["x"][i], record["station"][i], iterations=5)
        delta = (s - record["station"][i] + 0.5) % 1.0 - 0.5
        require(ok.all() and np.all(abs(delta) < 0.12), "lost annulus branch")
        y[i] = yy
        slope[i] = d
        station[i] = s
        pid[i] = field.ids[k]
    return record["y"] - y, station, slope, pid


CHANNELS = ("outer_far", "middle_far", "middle_near", "outer_near", "stripe", "word_x", "word_y")


def medians(n, r, errors, stripe_frames, stripe_y, word_frames, word_xy):
    """Pool per material within one exposure. Missing evidence remains missing."""
    u = np.full((n, len(CHANNELS)), np.nan)
    for k in range(4):
        at = r["channel"] == k
        if np.any(at):
            u[:, k] = la.grouped_percentile(r["frame"][at], errors[at], n, 0.5)
    if len(stripe_y):
        u[:, 4] = la.grouped_percentile(stripe_frames, stripe_y, n, 0.5)
    if len(word_frames):
        for j in range(2):
            u[:, 5 + j] = la.grouped_percentile(word_frames, word_xy[:, j], n, 0.5)
    return u


def contrasts(u):
    """Remove only common vertical translation. Never borrow another exposure."""
    a, b, h, k, B, _, y = u.T
    far = (a + b) * 0.5
    near = (h + k) * 0.5
    midpoint = (far + near) * 0.5
    A = np.column_stack((far, near, B, y))
    return dict(
        far=far,
        near=near,
        span=near - far,
        stripe_gap=B - midpoint,
        word_gap=y - midpoint,
        spread=np.std(A, axis=1),
    )


def summarize(u, edges):
    d = contrasts(u)
    valid = np.isfinite(u).all(axis=1)

    def rms(x):
        return float(np.sqrt(np.mean(x**2))) if len(x) else None

    def p95(x):
        return float(np.percentile(abs(x), 95)) if len(x) else None

    stats = dict(
        edges=len(edges),
        edge_p95=p95(edges),
        edge_over4=int(np.sum(abs(edges) > 4)),
        joint=int(valid.sum()),
        spread95=p95(d["spread"][valid]),
    )
    for k, v in dict(**d, **dict(zip(CHANNELS[4:], u[:, 4:].T, strict=True))).items():
        stats[k + "_rms"] = rms(v[valid])
    return stats


def compare(field, cam, data, r, stripe, words):
    errors = project(field, cam, data, r)[0]
    sy = gr.replay(field, cam, stripe, gr.readings(stripe))[0] if "err" in stripe else np.empty(0)
    i = words["stable"]
    wf = words["frame"][i]
    xy = words["xy"][i].copy()
    if len(wf):
        from ..session.ptz_installation import words as placed

        p = cam.project(field.core, wf, placed(field, words["label"][i], words["xyz"][i]))
        require(not p["status"].any(), "lost stable word")
        xy -= p["uv"]
    return medians(len(cam.pts), r, errors, stripe.get("read_frame"), sy, wf, xy), errors


def inputs(out, binding, name):
    root = out / "grazing"
    packets = []
    for dirname, key, signature in [
        ("arc_depth", "arcs", "arc_digest"),
        ("cross_view", "cross", "cross_digest"),
        ("words", "words", "word_digest"),
    ]:
        folder = root / dirname / binding[key]
        require(digest(folder / "files.json") == binding[signature], "changed relative evidence manifest")
        entry = read(folder / "files.json")[name]
        require(digest(folder / name) == (entry if key == "words" else entry["sha"]), "changed relative evidence")
        packets.append(arrays(folder / name))
    data, stripe, words = packets
    require(
        all(np.array_equal(data[k], a[k]) for a in (stripe, words) for k in ("pts", "tb", "source")),
        "different relative inputs",
    )
    require(
        np.array_equal(data["labels"], binding["config"]["profile"]["arcs"]["labels"])
        and np.array_equal(stripe["labels"], [binding["config"]["profile"]["cross"]["label"]]),
        "mismatched relative labels",
    )
    return data, readings(data), stripe, words


def changes(entries):
    """Rank co-visible exposures and keep absolute regressions beside the relative result."""
    key = ("programme", "shot", "mount", "pts", "tb_num", "tb_den")
    grouped = {}
    for d in entries:
        idx = tuple(d[k] for k in key)
        by_model = grouped.setdefault(idx, {})
        require(d["model"] not in by_model, "duplicate arc replay")
        by_model[d["model"]] = d
    result = []
    for idx, by_model in grouped.items():
        require(
            set(by_model) == {"reference", "fixed_ring", "candidate"}
            and len({v["joint"] for v in by_model.values()}) == 1,
            "different paired support",
        )
        a, b = by_model["reference"], by_model["candidate"]
        if not a["joint"]:
            continue
        row = dict(
            zip(key, idx, strict=True),
            reference=a["spread"],
            fixed_ring=by_model["fixed_ring"]["spread"],
            candidate=b["spread"],
            growth=b["spread"] - a["spread"],
        )
        for h in ("far", "near", "stripe", "word_y", "span", "stripe_gap", "word_gap"):
            row[h + "_growth"] = abs(b[h]) - abs(a[h])
        result.append(row)
    return sorted(result, key=lambda x: -x["growth"])


def report(ctx, out, dest, reference, system, workers):
    """Score exactly the same pixels for all three models and export the native PTS ledger."""
    from .ptz_report import csv_file
    from ..session import ptz_grazing_fit as gf

    key = read(dest / "inputs.json")
    cfg = key["config"]
    fixed = gf.solve(system, prior=cfg["prior"], freeze_ring=True)
    trial = gr.trial_path(out, cfg) / "diags/parameters"
    w = next(iter(ctx[0].values()))
    base = la.candidate_field(w, arrays(trial / "scene.npz"))
    fields = {
        k: la.candidate_field(w, arrays(parent / "parameters/scene.npz"))
        for k, parent in (("reference", reference), ("candidate", dest))
    }
    roster = read(dest / "verified.json")

    def one(name):
        d, r, b, z = inputs(out, key, name)
        if r is None:
            require(roster[name]["arc_edges"] == 0, "missing paired observations")
            return name, {}, []
        parent, _, sc = la.open_camera(trial, name, full_scene=True)
        cam, scene = gf.apply(parent, sc, fixed[name], cfg["fit"]["seconds"], cfg["grid"], cfg["profile"])
        views = {"fixed_ring": (gf.install(base, scene), cam)}
        for k, p in (("reference", reference), ("candidate", dest)):
            c, tb, _ = la.open_camera(p / "parameters", name, full_scene=True)
            require(np.array_equal(d["tb"], tb), "different paired timebase")
            views[k] = fields[k], c
        pg, shot = name[:-4].split("/")
        frames = np.unique(r["frame"])
        results = {}
        entries = []
        for k, (f, c) in views.items():
            u, errors = compare(f, c, d, r, b, z)
            if k == "candidate":
                with np.load(dest / "replay" / name) as archive:
                    require(np.allclose(errors, archive["arc"], rtol=0.0, atol=1.0e-6), "arc replay mismatch")
            results[k] = u[frames], errors
            series = dict(zip(CHANNELS, u.T, strict=True), **contrasts(u))
            for i in frames:
                entries.append(
                    dict(
                        programme=pg,
                        shot=shot,
                        mount=system[name]["mount"],
                        model=k,
                        pts=int(c.pts[i]),
                        tb_num=d["tb"][0],
                        tb_den=d["tb"][1],
                        joint=int(np.isfinite(u[i]).all()),
                        **{h: (float(a[i]) if np.isfinite(a[i]) else None) for h, a in series.items()},
                    )
                )
        return name, results, entries

    with ThreadPoolExecutor(workers) as pool:
        values = list(pool.map(one, roster))
    entries = [r for _, _, batch in values for r in batch]
    csv_file(dest / "arc_frames.csv", entries)
    csv_file(dest / "arc_changes.csv", changes(entries))
    result = []
    for scope, group in [
        ("all", lambda n: "all"),
        ("mount", lambda n: system[n]["mount"]),
        ("programme", lambda n: n.split("/")[0]),
        ("shot", lambda n: n[:-4]),
    ]:
        for label in sorted(set(map(group, roster))):
            shots = [v for n, v, _ in values if group(n) == label]
            for tag in ("reference", "fixed_ring", "candidate"):
                pairs = [v[tag] for v in shots if v]
                u, e = map(np.concatenate, zip(*pairs)) if pairs else (np.empty((0, 7)), np.empty(0))
                result.append(
                    dict(
                        scope=scope,
                        name=label,
                        model=tag,
                        shots=len(shots),
                        visible=len(pairs),
                        frames=len(u),
                        **summarize(u, e),
                    )
                )
    csv_file(dest / "arc_summary.csv", result)
