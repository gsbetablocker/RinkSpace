"""Reinspect old ice tags. Original pixels, weights and camera clocks stay immutable."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import hashlib
import json
import numpy as np

from . import ptz_circle_views as cv, ptz_line_audit as la, ptz_line_native as nt
from . import ptz_identity_sources as src, ptz_identity_policy as policy
from .ptz_geometry import on_ice, marking_surface, residuals
from .ptz_inputs import read, require, digest
from .ptz_replay import arrays
from .ptz_audit import save_json
from ..session.ptz_experiment import save_arrays


def sample(item, parent, source, args, masks, out, cfg, hud):
    """Audit all protected ice outliers. For reconstruction inputs inspect the configured families too."""
    from ..session import ptz_grazing_fit as gf

    pg, k, m, primary, w, f, _, _ = item
    name = pg + "/" + k + ".npz"
    path = parent / "replay" / name
    require(digest(path) == source[name]["replay"], "unbound reference replay")
    c, tb, scene = la.open_camera(parent / "parameters", name, full_scene=True)
    field = la.candidate_field(w, scene)
    _, _, z, a, _, _ = gf.load_fit(item, *args)
    n = int(z["primary"])
    prot = a.get("protected", np.zeros(len(z["pid"]), bool))[:n]
    pid = z["pid"][:n]
    er = arrays(path)
    require(
        np.array_equal(c.pts, z["pts"])
        and np.array_equal(tb, z["tb"])
        and np.array_equal(z["err"], er["previous"]),
        "old tag address",
    )
    check = prot | np.isin(z["labels"][pid], cfg["inspect"])
    ii = np.flatnonzero(check & (z["layers"][pid] == "ice") & (abs(er["err"][:n]) > cfg["threshold"]))
    d = dict(
        index=ii,
        locked=prot[ii],
        prior=er["err"][ii],
        initial=z["err"][ii],
        clock=c.pts,
        tb=tb,
        source_hash=z["source"],
        names=z["labels"],
        weight=z["weight"][ii],
        **{h: a[h][ii] for h in ("row", "frame", "uv", "path", "fixed", "radius")},
    )
    d["gate"] = a.get("gate_row", np.zeros(n, bool))[ii]
    d["normal"] = a["normal"][ii].astype(float)
    d["pts"] = c.pts[d["frame"]]
    if not len(ii):
        return d
    xy, _ = on_ice(field.core, c, d["frame"], d["uv"], plane=field.marking_plane)
    d["world"] = marking_surface(np.c_[xy, np.zeros(len(ii))], field.marking_plane)
    d["world_xy"] = xy * float(scene["metres"])
    good = np.isfinite(xy).all(1) & (np.linalg.norm(d["normal"], axis=1) > 0.98)
    d["family"] = np.where(good, "stripe", "unknown")
    d["source"] = np.full(len(ii), "ice")
    d["original"] = d["uv"]
    work = nt.work_for(item, out, masks)
    shot = SimpleNamespace(c=c, w=dict(work, hud=list(hud)), native=field.core)
    src.collect(shot, d, np.zeros(len(c.pts), bool), None)
    del d["stroke"], d["original"]
    return d


def capture(ctx, job, lc, out, config, workers):
    from ..session import ptz_grazing_fit as gf

    cfg = config["profile"]["recheck"]
    root = out / "grazing"
    parent = (root / cfg["reference"]).resolve()
    require(
        parent.parent == root.resolve()
        and digest(parent / "verified.json") == cfg["verified"]
        and digest(parent / "parameters/cameras.json") == cfg["cameras"],
        "changed recheck source",
    )
    source = read(parent / "verified.json")
    base = gf.setup(ctx, lc, out, config)
    masks = read(out / "occlusion/files.json")
    proof = dict(
        schema="rinkspace.material-pixels/1",
        recheck=cfg,
        hud=config["hud"],
        masks=digest(out / "occlusion/files.json"),
        trial=digest(base[2] / "replay.json"),
    )
    code = hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()[:12]
    folder = root / "recheck" / code
    folder.mkdir(exist_ok=True, parents=True)
    book = folder / "files.json"
    if book.exists():
        require(read(folder / "inputs.json") == proof, "different recheck parameters")
    else:
        save_json(folder / "inputs.json", proof)
    known = read(book) if book.exists() else {}

    def one(item):
        name = item[0] + "/" + item[1] + ".npz"
        path = folder / name
        if name in known:
            require(known[name] == digest(path), "changed recheck packet")
            return name, known[name]
        d = sample(item, parent, source, base, masks, out, cfg, config["hud"])
        path.parent.mkdir(exist_ok=True)
        save_arrays(path, **d)
        return name, digest(path)

    with ThreadPoolExecutor(workers) as pool:
        for name, sha in pool.map(one, cv.items(ctx, job)):
            if name not in known:
                known[name] = sha
                save_json(book, known)
    require(set(known) == set(source), "missing old material packet")
    return folder


def project_lines(f, c, q, pids, uv):
    """Finite carrier projection. Demand a short Euclidean distance and compatible normal."""
    n = len(uv)
    dist = np.full((n, len(pids)), np.inf)
    align = np.zeros_like(dist)
    stations = np.full_like(align, np.nan)
    for j, h in enumerate(pids):
        a = dict(
            row=np.arange(n),
            path=np.full(n, h),
            keep=np.ones(n, bool),
            frame=q["frame"],
            fixed=np.zeros(n, bool),
            radius=np.full(n, np.inf),
            station=np.full(n, np.nan),
            uv=uv,
        )
        x = residuals(f, a, c)
        live = (x["s"] > 0.002) & (x["s"] < 0.998) & np.isfinite(x["err"])
        dist[live, j] = np.linalg.norm(x["duv"][live], axis=1)
        align[live, j] = abs(np.sum(x["normal"][live] * q["normal"][live], axis=1))
        stations[live, j] = x["s"][live]
    return dist, align, stations


def rail_gap(f, c, frame, uv):
    """Highest visible board/ice crossing on the measured image column."""
    key = next(k for k, p in f.paths.items() if p["label"] == "board.bottom")
    grid = np.linspace(0.0, f.period, 1025)
    xyz = f.at(key, grid)[0]
    unique = np.unique(frame)
    result = np.full(len(uv), np.nan)
    for start in range(0, len(unique), 32):
        ids = unique[start : start + 32]
        z = c.project(f.core, np.repeat(ids, len(xyz)), np.tile(xyz, (len(ids), 1)))
        valid = z["status"].reshape(len(ids), -1) == 0
        for i, fr in enumerate(ids):
            row = np.flatnonzero(frame == fr)
            x, y = z["uv"].reshape(len(ids), -1, 2)[i].T
            use = valid[i, :-1] & valid[i, 1:] & (abs(np.diff(x)) > 1.0e-5) & (abs(np.diff(x)) < 360.0)
            t = (uv[row, 0, None] - x[:-1][use]) / np.diff(x)[use]
            h = y[:-1][use] + np.diff(y)[use] * t
            h[(t < 0) | (t > 1)] = np.inf
            value = np.min(h, axis=1, initial=np.inf) - uv[row, 1]
            result[row] = np.where(np.isfinite(value), value, np.nan)
    return result


def decide(q, models, cfg):
    """Require three direct profiles, a contiguous run and the same finite line in both cameras."""
    n = len(q["index"])
    if not n:
        return {}
    good, measure, chroma = policy.line_test(q["raw"], q["seen"])
    shift, contrast, width = np.moveaxis(measure[:, :, :3], 2, 0)
    consistent = (
        q["seen"].all(1)
        & (contrast.min(1) >= 3.0)
        & (width.min(1) >= 2.2)
        & (width.max(1) <= 23.0)
        & (abs(shift[:, 1]) <= 1.65)
        & (np.ptp(shift, axis=1) < 2.5)
        & (np.ptp(width, axis=1) < 4.0)
        & (measure[:, :, 3].max(1) < 2.4)
        & (measure[:, :, 4].max(1) < 2.7)
        & (measure[:, :, 5].max(1) < 0.72)
    )
    uv = q["uv"] + shift[:, 1, None] * q["normal"]
    pids = np.array([list(q["names"]).index(label) for label in cfg["targets"]])
    a, b = (project_lines(f, c, q, pids, uv) for f, c in models)
    distances = np.maximum(a[0], b[0])
    j = distances.argmin(1)
    k = np.arange(n)
    dist = distances[k, j]
    cos = np.minimum(a[1], b[1])[k, j]
    margin = np.sort(distances, axis=1)[:, 1]
    rival = pids[j]
    old = np.minimum(abs(q["initial"]), abs(q["prior"]))
    geometric = (
        (old >= 8.0)
        & (dist <= 3.25)
        & (old > dist + 6.0)
        & (cos >= 0.945)
        & (q["path"] != rival)
        & (margin > dist + 3.0)
    )
    regular = geometric & (good | consistent)
    # A weak local strip needs a strong ridge from this same material in the same exposure.
    key = dict(frame=q["frame"], path=q["path"], rival=rival, uv=uv)
    spatial = policy.neighbours(key, regular, shift[:, 1])
    from scipy.spatial import cKDTree

    loc = np.c_[q["frame"] * 1.0e5, q["path"] * 1.0e5, rival * 1.0e5, uv]
    strong = regular & (contrast[:, 1] >= 5.0)
    near = cKDTree(loc[strong]).query(loc)[0] if strong.any() else np.full(n, np.inf)
    gap = np.min(np.stack([rail_gap(f, c, q["frame"], q["uv"]) for f, c in models]), axis=0)
    visible = np.isfinite(gap) & (gap < -5)
    agreed = regular & spatial & (near <= 105.0) & visible & ~q["fixed"] & ~q["gate"] & ~np.isfinite(q["radius"])
    state = np.full(n, "unresolved", dtype="U24")
    state[geometric] = "geometry_only"
    state[regular] = "no_cluster"
    state[regular & spatial & ~visible] = "near_rail"
    state[gap > 8.0] = "above_rail"
    state[agreed] = "stripe"
    return dict(
        index=q["index"],
        row=q["row"],
        frame=q["frame"],
        pts=q["pts"],
        path=q["path"],
        locked=q["locked"],
        fixed=q["fixed"],
        gate=q["gate"],
        uv=q["uv"],
        prior=q["prior"],
        state=state,
        measured=uv,
        rival=np.where(geometric, rival, -1),
        distance=dist,
        alignment=cos,
        rail_gap=gap,
        observed=q["seen"].all(1),
        strong=good,
        consistent=consistent,
        spatial=spatial,
        shift=shift[:, 1],
        contrast=contrast[:, 1],
        width=width[:, 1],
        chroma=chroma,
        station=b[2][k, j],
    )


def paired_rows(a, primary, pid, band):
    """Compare each old centre to two enclosing observed columns. Do not infer missing frames."""
    if "err" not in band:
        return {}
    mask = a["path"][:primary] == pid
    ix = np.flatnonzero(mask)
    if not len(ix):
        return {}
    uv = a["uv"][ix]
    frame = a["frame"][ix]
    fr = band["read_frame"]
    x = band["read_x"].astype(float)
    keys = fr * 4096.0 + x
    order = np.argsort(keys)
    i = np.searchsorted(keys[order], frame * 4096.0 + uv[:, 0])
    ok = (i > 0) & (i < len(keys))
    l = order[(i - 1).clip(0, len(keys) - 1)]
    r = order[i.clip(0, len(keys) - 1)]
    span = x[r] - x[l]
    edges = band["edges"][band["flags"] == 0]
    ok &= (fr[l] == frame) & (fr[r] == frame) & (span >= 59.0) & (span <= 121.0)
    ok &= abs(np.diff(edges[l], axis=1).ravel() - np.diff(edges[r], axis=1).ravel()) <= 4.0
    step = (uv[:, 0] - x[l]) / np.maximum(span, 1.0)
    bounds = edges[l] + (edges[r] - edges[l]) * step[:, None]
    width = np.diff(bounds, axis=1).ravel()
    dy = uv[:, 1] - bounds.mean(1)
    # Retain the full set. This flag is a material diagnostic, never a new direct observation.
    inside = ok & (width >= 10.0) & (abs(dy) > 0.20 * width) & (abs(dy) < 0.65 * width)
    same = policy.neighbours(
        dict(frame=frame, path=np.full(len(frame), pid), rival=np.sign(dy), uv=uv), inside, dy
    )
    return dict(
        index=ix[ok],
        row=a["row"][ix[ok]],
        frame=frame[ok],
        uv=uv[ok],
        bounds=bounds[ok],
        delta=dy[ok],
        off_centre=same[ok],
        left=x[l[ok]],
        right=x[r[ok]],
    )


def unique_reads(d, a, n, sources, spacing=6.0):
    """Never add an old confirmed station, a previous centre or a correlated neighbour a second time."""
    from scipy.spatial import cKDTree

    used = np.zeros(len(d["index"]), bool)
    for pid in np.unique(d["rival"][d["state"] == "stripe"]):
        ii = np.flatnonzero((d["state"] == "stripe") & (d["rival"] == pid))
        rows = np.flatnonzero(a["path"] == pid)
        other = [np.c_[a["frame"][rows], a["uv"][rows]]]
        for fr, path, x, y in sources:
            use = path == pid
            other.append(np.c_[fr[use], x[use], y[use]])
        z = np.vstack(other)
        z[:, 0] *= 4096.0
        p = np.c_[d["frame"][ii] * 4096.0, d["measured"][ii]]
        valid = cKDTree(z).query(p)[0] >= spacing if len(z) else np.ones(len(p), bool)
        tree = cKDTree(p)
        for j in np.argsort(-d["contrast"][ii], kind="stable"):
            if valid[j]:
                used[ii[j]] = True
                valid[tree.query_ball_point(p[j], spacing)] = False
    return used


def ice_samples(field):
    """Finite polylines for a competing-path veto, never additional fit pixels."""
    xyz, pid = [], []
    for i, key in enumerate(field.keys):
        p = field.paths[key]
        if p["layer"] != "ice":
            continue
        steps = 64 if p["kind"] == 0 else (768 if p["kind"] == 1 else 192)
        xyz.append(field.at(key, np.linspace(0.0, 1.0, steps + 1))[0])
        pid.append(np.full(steps + 1, i))
    return np.vstack(xyz), np.concatenate(pid)


def rivals(projected, valid, paths, uv, normal, target):
    """Distance to the target and the next aligned, finite, different ice path."""
    step = np.diff(projected, axis=0)
    k = np.flatnonzero(valid[:-1] & valid[1:] & (paths[:-1] == paths[1:]) & np.isfinite(step).all(axis=1))
    direction = step[k]
    den = np.maximum(np.sum(direction**2, axis=1), 1e-12)
    pid = paths[k]
    primary = np.full(len(target), np.inf)
    other = primary.copy()
    competitor = np.full(len(target), -1, int)
    for i, (point, n) in enumerate(zip(uv, normal, strict=True)):
        v = point - projected[k]
        s = np.clip(np.sum(v * direction, axis=1) / den, 0.0, 1.0)
        distance = np.linalg.norm(v - s[:, None] * direction, axis=1)
        aligned = abs(direction[:, 0] * n[1] - direction[:, 1] * n[0]) >= 0.945 * np.sqrt(den)
        primary[i] = distance[pid == target[i]].min(initial=np.inf)
        distance[~aligned | (pid == target[i])] = np.inf
        if np.isfinite(distance).any():
            j = distance.argmin()
            other[i] = distance[j]
            competitor[i] = pid[j]
    return primary, other, competitor


def project_ice(core, cam, frame, geometry, window=None):
    """Optional wide pinhole window before native row projection, preserving clipped segments."""
    xyz, paths = geometry
    index = np.arange(len(xyz))
    if window is not None:
        cx, cy = window
        require(cx >= 1920 and cy >= 1080, "too small a competing-path window")
        pose = cam.pose(core, cam.time[[frame]])
        require(not pose["status"][0], "unavailable camera for competing paths")
        x, y, z = ((xyz - pose["centre"][0]) @ pose["rotation"][0].T).T
        u, v = x * pose["fx"][0], y * pose["fy"][0]
        # Keep an entire finite segment if it can cross the enlarged view,
        # including the case where both ends are outside on opposite sides.
        keep = paths[:-1] == paths[1:]
        for plane in (z, cx * z - u, cx * z + u, cy * z - v, cy * z + v):
            keep &= ~((plane[:-1] < 0) & (plane[1:] < 0))
        index = np.flatnonzero(np.r_[keep, False] | np.r_[False, keep])
    uv = np.full((len(xyz), 2), np.nan)
    valid = np.zeros(len(xyz), bool)
    if len(index):
        p = cam.project(core, np.full(len(index), frame), xyz[index])
        uv[index] = p["uv"]
        valid[index] = p["status"] == 0
    return uv, valid


def screen(d, normal, core, cam, geometry, margin, window=None):
    """A nearby line or circle with a similar normal invalidates a unique stripe identity."""
    take = d["state"] == "stripe"
    _, pids = geometry
    first, second = np.full((2, len(take)), np.nan)
    pid = np.full(len(take), -1, int)
    for i in np.unique(d["frame"][take]):
        seq = (d["frame"] == i) & take
        uv, valid = project_ice(core, cam, i, geometry, window)
        first[seq], second[seq], pid[seq] = rivals(
            uv, valid, pids, d["measured"][seq], normal[seq], d["rival"][seq]
        )
    ambiguous = take & (~np.isfinite(first) | (second <= first + margin))
    keep = take & ~ambiguous
    # Repeat the spatial check after removing competitors from the supporting cluster.
    group = dict(frame=d["frame"], path=d["path"], rival=d["rival"], uv=d["measured"])
    nearby = policy.neighbours(group, keep, d["shift"])
    d["state"][ambiguous] = "competing_ice"
    d["state"][keep & ~nearby] = "lost_cluster"
    d.update(proposal=take, competing_pid=pid, proposal_px=first, competing_px=second)


def resolve(ctx, job, lc, out, config, pixels, cross, bands, workers):
    from ..session import ptz_grazing_fit as gf

    cfg = config["profile"]["recheck"]
    parent = out / "grazing" / cfg["reference"]
    base = gf.setup(ctx, lc, out, config)
    proofs = [read(p / "files.json") for p in (pixels, cross, bands)]
    proof = dict(
        schema="rinkspace.material-evidence/1",
        recheck=cfg,
        inputs=[digest(p / "files.json") for p in (pixels, cross, bands)],
    )
    competition = config["profile"].get("competition")
    if competition:
        root = (out / "grazing").resolve()
        ref = (root / competition["reference"]).resolve()
        require(
            ref.parent == root
            and digest(ref / "verified.json") == competition["verified"]
            and digest(ref / "parameters/cameras.json") == competition["cameras"]
            and competition["margin"] > 0,
            "changed competing geometry",
        )
        original = read(ref / "inputs.json")
        require(
            original["pixel_digest"] == proof["inputs"][0]
            and original["cross_digest"] == proof["inputs"][1]
            and original["band_digest"] == proof["inputs"][2],
            "different competing source",
        )
        proof["competition"] = competition
        scene = la.candidate_field(next(iter(ctx[0].values())), arrays(ref / "parameters/scene.npz"))
        geometry = ice_samples(scene)
    code = hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()[:12]
    folder = pixels / code
    folder.mkdir(exist_ok=True)
    book = folder / "files.json"
    if book.exists():
        require(read(folder / "inputs.json") == proof, "changed material audit")
    else:
        save_json(folder / "inputs.json", proof)
    known = read(book) if book.exists() else {}

    def one(item):
        name = item[0] + "/" + item[1] + ".npz"
        path = folder / name
        if name in known:
            require(digest(path) == known[name]["sha"], "changed rechecked rows")
            return name, known[name]
        require(
            digest(pixels / name) == proofs[0][name]
            and digest(cross / name) == proofs[1][name]["sha"]
            and digest(bands / name) == proofs[2][name]["sha"],
            "different stripe source",
        )
        q = arrays(pixels / name)
        f, c, z, a, _, _ = gf.load_fit(item, *base)
        n = int(z["primary"])
        ix = q["index"]
        require(
            np.array_equal(q["clock"], c.pts)
            and str(q["source_hash"]) == item[4]["source_sha256"]
            and all(np.array_equal(q[h], a[h][ix]) for h in ("row", "path", "uv", "frame"))
            and np.array_equal(z["weight"][ix], q["weight"]),
            "changed original row",
        )
        old, tb, sc = la.open_camera(parent / "parameters", name, full_scene=True)
        require(np.array_equal(old.pts, c.pts) and np.array_equal(q["tb"], tb), "rival clock")
        previous = gf.install(f, sc)
        cross_data = arrays(cross / name)
        b = list(z["labels"]).index(config["profile"]["cross"]["label"])
        pair = paired_rows(a, n, b, cross_data)
        d = decide(q, [(previous, old), (f, c)], cfg)
        if d and competition:
            camera, timebase, _ = la.open_camera(ref / "parameters", name, full_scene=True)
            require(
                np.array_equal(camera.pts, c.pts)
                and np.array_equal(timebase, tb)
                and {i: label for i, label in enumerate(q["names"]) if label.startswith("ice.")}
                == {
                    i: scene.paths[k]["label"]
                    for i, k in enumerate(scene.keys)
                    if scene.paths[k]["layer"] == "ice"
                },
                "wrong competing path or exposure",
            )
            screen(d, q["normal"], scene.core, camera, geometry, competition["margin"], competition.get("window"))
        payload = dict(
            clock=c.pts,
            tb=tb,
            source=z["source"],
            names=z["labels"],
            **{"pair_" + k: v for k, v in pair.items()},
            **d,
        )
        count = 0
        if d:
            prior = arrays(out / "grazing/response" / name)
            supplemental = arrays(bands / name)
            samples = []
            for packet in [cross_data, prior, supplemental]:
                if packet is cross_data:
                    if "err" in packet:
                        samples.append(
                            (packet["read_frame"], packet["read_pid"], packet["read_x"], packet["read_y"])
                        )
                elif "material" in packet:
                    targets = list(config["stripes"]) + list(config["rings"]) + list(config["profile"]["bands"])
                    paths = np.array([list(z["labels"]).index(h) for h in targets])
                    samples.append(
                        (
                            packet["frame"][int(packet.get("raw", 0)) :],
                            paths[packet["material"]],
                            packet["ice_x"],
                            packet["ice_y"],
                        )
                    )
            use = unique_reads(d, a, n, samples)
            payload["used"] = use
            count = int(use.sum())
            if count:
                station = d["station"][use]
                pid = d["rival"][use]
                frame = d["frame"][use]
                xyz = gf.paths(f, pid, station)
                # Derive the normal from the recipient's projected tangent, not the old tag.
                result = project_targets(f, c, frame, d["measured"][use], pid, station)
                uv, t, J = gf.derivatives(f, c, frame, xyz, result["normal"], np.ones(count), float(sc["metres"]))
                payload.update(
                    fit_pid=pid,
                    fit_s=station,
                    fit_frame=frame,
                    fit_xy=xyz[:, :2] * float(sc["metres"]),
                    fit_J=J,
                    fit_time=t,
                    fit_err=np.sum((d["measured"][use] - uv) * result["normal"], axis=1),
                )
        path.parent.mkdir(exist_ok=True)
        save_arrays(path, **payload)
        return name, dict(sha=digest(path), examined=len(ix), extra=count)

    with ThreadPoolExecutor(workers) as pool:
        for name, meta in pool.map(one, cv.items(ctx, job)):
            if name not in known:
                known[name] = meta
                save_json(book, known)
    require(set(known) == set(proofs[0]), "incomplete identity recovery")
    return folder


def project_targets(f, c, frame, uv, path, station):
    n = len(uv)
    a = dict(
        row=np.arange(n),
        keep=np.ones(n, bool),
        path=path,
        station=station,
        frame=frame,
        uv=uv,
        fixed=np.zeros(n, bool),
        radius=np.full(n, np.inf),
    )
    result = residuals(f, a, c, init=station)
    require(np.isfinite(result["err"]).all(), "lost verified stripe")
    return result


def baseline(cfg, reference):
    """Selection used the older camera. Compare the solve against the actual control run."""
    if "crowns" in cfg:
        original = {k: v for k, v in cfg.items() if k not in ("crowns", "crown_digest")}
        profile = {k: v for k, v in cfg["config"]["profile"].items() if k not in ("crown", "installation")}
        original["config"] = dict(cfg["config"], profile=profile)
        require(read(reference / "inputs.json") == original, "not a matched crown control")
    elif "arcs" in cfg:
        original = {k: v for k, v in cfg.items() if k not in ("arcs", "arc_digest")}
        profile = {k: v for k, v in cfg["config"]["profile"].items() if k != "arcs"}
        original["config"] = dict(cfg["config"], profile=profile)
        require(read(reference / "inputs.json") == original, "not a matched annulus control")
    elif "confidence" in cfg:
        original = {k: v for k, v in cfg.items() if k not in ("confidence", "confidence_digest")}
        original["config"] = {k: v for k, v in cfg["config"].items() if k != "confidence"}
        require(read(reference / "inputs.json") == original, "not a matched confidence control")
    else:
        require(reference.name == cfg["config"]["profile"]["recheck"]["reference"], "wrong recheck baseline")


def baseline_errors(reference, name, q):
    with np.load(reference / "replay" / name) as old:
        require(
            np.array_equal(old["pts"], q["clock"]) and np.array_equal(old["tb"], q["tb"]),
            "wrong original replay clock",
        )
        return old["err"][q["index"]]


def report(ctx, out, dest, reference):
    """Keep the inherited and re-read errors side by side. Neither overwrites the other."""
    from .ptz_report import csv_file
    from ..session import ptz_grazing_fit as gf
    from .ptz_grazing import trial_path

    cfg = read(dest / "inputs.json")
    baseline(cfg, reference)
    folder = out / "grazing/recheck" / cfg["pixels"] / cfg["recheck"]
    book = folder / "files.json"
    require(
        digest(book) == cfg["recheck_digest"] and digest(folder.parent / "files.json") == cfg["pixel_digest"],
        "changed identity evidence",
    )
    base = trial_path(out, cfg["config"]) / "diags/parameters"
    f = la.candidate_field(next(iter(ctx[0].values())), arrays(base / "scene.npz"))
    decisions = []
    pairs = []
    counts = []
    for name, meta in read(book).items():
        require(digest(folder / name) == meta["sha"], "wrong old label audit")
        q = arrays(folder / name)
        pg, k = name[:-4].split("/")
        tb = q["tb"]
        head = dict(programme=pg, shot=k, tb_num=tb[0], tb_den=tb[1])
        counts.append(
            dict(
                **head,
                examined=meta["examined"],
                new_factors=meta["extra"],
                stripe=int(np.sum(q["state"] == "stripe")) if "state" in q else 0,
                above=int(np.sum(q["state"] == "above_rail")) if "state" in q else 0,
                paired=len(q.get("pair_index", [])),
                off_centre=int(q.get("pair_off_centre", np.zeros(0)).sum()),
            )
        )
        if "pair_index" in q:
            with np.load(dest / "cross" / name) as r:
                keys = r["frame"] * 4096.0 + r["x"]
                order = np.argsort(keys)
                edges = []
                for side in ("left", "right"):
                    key = q["pair_frame"] * 4096.0 + q["pair_" + side]
                    i = order[np.searchsorted(keys[order], key)]
                    require(np.array_equal(keys[i], key), "different flank sample")
                    edges.append(i)
                a, b = edges
                u = (q["pair_uv"][:, 0] - q["pair_left"]) / (q["pair_right"] - q["pair_left"])
                shifts = {h: (1.0 - u) * r[h][a] + u * r[h][b] for h in ("reference", "candidate")}
            for j in np.flatnonzero(q["pair_off_centre"]):
                pairs.append(
                    dict(
                        **head,
                        pts=q["clock"][q["pair_frame"][j]],
                        row=q["pair_row"][j],
                        index=q["pair_index"][j],
                        x=q["pair_uv"][j, 0],
                        y=q["pair_uv"][j, 1],
                        left=q["pair_left"][j],
                        right=q["pair_right"][j],
                        upper=q["pair_bounds"][j, 0],
                        lower=q["pair_bounds"][j, 1],
                        original_minus_interpolated_centre=q["pair_delta"][j],
                        reference=shifts["reference"][j],
                        candidate=shifts["candidate"][j],
                    )
                )
        if not meta["examined"]:
            continue
        with np.load(dest / "replay" / name) as replay:
            error = replay["err"][q["index"]]
        before = baseline_errors(reference, name, q)
        i = q["state"] == "stripe"
        values = {}
        for tag, folder0 in (("reference", reference), ("candidate", dest)):
            e = np.full(len(i), np.nan)
            if i.any():
                c, t, sc = la.open_camera(folder0 / "parameters", name, full_scene=True)
                require(np.array_equal(c.pts, q["clock"]) and np.array_equal(t, tb), "different recheck PTS")
                result = project_targets(
                    gf.install(f, sc), c, q["frame"][i], q["measured"][i], q["rival"][i], q["station"][i]
                )
                e[i] = result["err"]
            values[tag] = e
        matched = np.full(len(i), np.nan)
        if i.any():
            same = project_targets(gf.install(f, sc), c, q["frame"][i], q["uv"][i], q["rival"][i], q["station"][i])
            matched[i] = same["err"]
        for j in range(len(i)):
            decisions.append(
                dict(
                    **head,
                    pts=q["pts"][j],
                    row=q["row"][j],
                    index=q["index"][j],
                    x=q["uv"][j, 0],
                    y=q["uv"][j, 1],
                    original=q["names"][q["path"][j]],
                    locked=int(q["locked"][j]),
                    state=q["state"][j],
                    alternative=q["names"][q["rival"][j]] if i[j] else "",
                    proposed=q["names"][q["rival"][j]] if "proposal" in q and q["proposal"][j] else "",
                    competing=(
                        q["names"][q["competing_pid"][j]]
                        if "competing_pid" in q and q["competing_pid"][j] >= 0
                        else ""
                    ),
                    proposed_distance=q["proposal_px"][j] if "proposal_px" in q else "",
                    competing_distance=q["competing_px"][j] if "competing_px" in q else "",
                    used=int(q["used"][j]),
                    **(dict(selection_raw=q["prior"][j]) if "confidence" in cfg else {}),
                    reference_raw=before[j],
                    candidate_raw=error[j],
                    reread_x=q["measured"][j, 0] if i[j] else "",
                    reread_y=q["measured"][j, 1] if i[j] else "",
                    reference_reread=values["reference"][j],
                    candidate_reread=values["candidate"][j],
                    same_pixel_rival=matched[j],
                    above_bottom=q["rail_gap"][j],
                    three_frames=int(q["observed"][j]),
                    contrast=q["contrast"][j],
                    width=q["width"][j],
                    alignment=q["alignment"][j],
                )
            )
    csv_file(dest / "recheck.csv", decisions)
    csv_file(dest / "recheck_shots.csv", counts)
    csv_file(dest / "flanks.csv", pairs)


def bottom_evidence(q, pixels, originals, primary):
    """Bracket suspicious ice pixels between real board readings, at the same PTS only."""
    index = np.flatnonzero((q["state"] == "unresolved") & (abs(q["rail_gap"]) < 2.0))
    require(
        np.array_equal(q["clock"], pixels["clock"])
        and np.array_equal(q["row"], pixels["row"])
        and np.array_equal(q["uv"], pixels["uv"])
        and np.array_equal(originals["uv"][q["index"][index]], q["uv"][index]),
        "different bottom audit pixels",
    )
    pid = list(q["names"]).index("board.bottom")
    ids = np.flatnonzero(originals["path"][:primary] == pid)
    u, v = q["uv"][index].T
    frame = q["frame"][index]
    dy = np.full(len(index), np.nan)
    left = np.full(len(index), -1, int)
    right = left.copy()
    if len(ids) >= 2:
        x, y = originals["uv"].T
        f = originals["frame"]
        key = f * 4096.0 + x
        order = ids[np.argsort(key[ids], kind="stable")]
        j = np.searchsorted(key[order], frame * 4096.0 + u).clip(1, len(order) - 1)
        a, b = order[j - 1], order[j]
        span = x[b] - x[a]
        ok = (
            (f[a] == frame)
            & (f[b] == frame)
            & (x[a] <= u)
            & (u <= x[b])
            & (u - x[a] <= 60.0)
            & (x[b] - u <= 60.0)
            & (span >= 0.25)
        )
        offset = v - y[a] - (y[b] - y[a]) * (u - x[a]) / np.maximum(span, 0.25)
        dy[ok] = offset[ok]
        left[ok], right[ok] = originals["row"][a[ok]], originals["row"][b[ok]]
    # Orient the chroma strip towards the boards. Compare to the ice below.
    # No board assignment is made, even when all three times show yellow.
    ny = pixels["normal"][index, 1]
    strip = pixels["raw"][index, :, 3].astype(float)
    strip[ny > 0] = strip[ny > 0, :, ::-1]
    middle = np.median(strip[:, :, 23:29], axis=2)
    drop = np.median(strip[:, :, 10:16], axis=2) - middle
    seen = pixels["seen"][index].all(axis=1) & (abs(ny) >= 0.90)
    low = np.where(seen, drop.min(axis=1), np.nan)
    yellow = seen & (low >= 4.0) & (middle[:, 1] <= 125.0)
    flag = yellow & (dy >= -8.0) & (dy <= 2.0)
    return dict(index=index, left=left, right=right, delta=dy, min_drop=low, yellow=yellow, flag=flag)


def check_bottom(ctx, job, out, dest, line_cfg, workers, reference=None):
    """Corroborate near-board candidates separately from any new ice factors."""
    from .ptz_report import csv_file
    from ..session import ptz_grazing_fit as gf

    config = read(dest / "inputs.json")
    root = out / "grazing/recheck" / config["pixels"]
    folder = root / config["recheck"]
    hashes = read(root / "files.json")
    book = read(folder / "files.json")
    args = gf.setup(ctx, line_cfg, out, config["config"])

    def one(item):
        name = item[0] + "/" + item[1] + ".npz"
        if not book[name]["examined"]:
            return []
        require(digest(folder / name) == book[name]["sha"], "changed bottom audit")
        q = arrays(folder / name)
        if not np.any((q["state"] == "unresolved") & (abs(q["rail_gap"]) < 2.0)):
            return []
        require(digest(root / name) == hashes[name], "changed old profiles")
        _, _, z, a, _, _ = gf.load_fit(item, *args)
        r = bottom_evidence(q, arrays(root / name), a, int(z["primary"]))
        before = baseline_errors(reference, name, q) if reference is not None else q["prior"]
        return [
            dict(
                programme=item[0],
                shot=item[1],
                pts=q["pts"][i],
                tb_num=q["tb"][0],
                tb_den=q["tb"][1],
                row=q["row"][i],
                original=q["names"][q["path"][i]],
                x=q["uv"][i, 0],
                y=q["uv"][i, 1],
                **(dict(selection_raw=q["prior"][i]) if "confidence" in config else {}),
                reference_raw=before[i],
                left_row=r["left"][j],
                right_row=r["right"][j],
                y_minus_interpolated_bottom=r["delta"][j],
                min_u_drop=r["min_drop"][j],
                three_yellow=int(r["yellow"][j]),
                suspect=int(r["flag"][j]),
            )
            for j, i in enumerate(r["index"])
        ]

    with ThreadPoolExecutor(workers) as pool:
        entries = [r for batch in pool.map(one, cv.items(ctx, job)) for r in batch]
    csv_file(dest / "rail_checks.csv", entries)


def edge_peak(gradient, sign, radius):
    """Subpixel maximum within a signed one-dimensional normal profile."""
    centre = gradient.shape[1] // 2
    value = gradient * np.asarray(sign).reshape(-1, 1)
    p = np.argmax(value[:, centre - radius : centre + radius + 1], axis=1) + centre - radius
    a, b, c = [value[np.arange(len(p)), p + k] for k in (-1, 0, 1)]
    shift = 0.5 * (c - a) / np.maximum(2 * b - a - c, 1.0e-6)
    return p - centre + np.clip(shift, -0.5, 0.5), b


def confirm_edges(y, normal, uv, frame, label, stripe, rings, supporting):
    """Check both stripe flanks and opposite-polarity annulus pairs at the old pixels."""
    from scipy.ndimage import gaussian_filter1d

    grad = gaussian_filter1d(y.astype(float), 1.4, order=1, axis=1)
    valid = np.isfinite(y).all(1) & (normal[:, 1] >= 0.95)
    l, falling = edge_peak(grad, -1, 35)
    r, rising = edge_peak(grad, 1, 35)
    width = r - l
    offset = (r + l) * 0.5
    band = (label == stripe) & valid & (np.minimum(falling, rising) > 1.4) & (width >= 10) & (width <= 40)
    flank = np.zeros(len(y), bool)
    sign = np.sign(y[:, 52:56].mean(1) - y[:, 41:45].mean(1))
    edge, strength = edge_peak(grad, sign, 8)
    sharp = valid & (abs(edge) <= 1.25) & (strength > 1.5)
    paired = np.zeros(len(y), bool)
    for k in np.unique(frame):
        t = frame == k
        j = np.flatnonzero(t & band)
        # The earlier test required two independently read columns. Allow a
        # missing bracket only with a new measurement of both edges here.
        source = supporting["pair_off_centre"] & (supporting["pair_frame"] == k)
        bounds = supporting["pair_bounds"][source]
        if len(bounds) < 2:
            continue
        direction = -np.sign(np.median(supporting["pair_delta"][source]))
        span = np.median(bounds[:, 1] - bounds[:, 0])
        side = direction * offset[j]
        flank[j] = (
            (side > 0.2 * width[j])
            & (side < 0.65 * width[j])
            & (abs(width[j] - span * normal[j, 1]) < max(3.0, 0.20 * span))
        )
        if flank[j].sum() < 3:
            continue
        for outer in rings:
            middle = outer.rsplit(":", 1)[0] + ":middle"
            a = np.flatnonzero(t & sharp & (label == outer))
            b = np.flatnonzero(t & sharp & (label == middle))
            if not len(a) or not len(b):
                continue
            dx, dy = np.moveaxis(uv[a, None, :] - uv[b], 2, 0)
            ok = (
                (abs(dx) <= 45)
                & (abs(dy) >= 7)
                & (abs(dy) <= 40)
                & (sign[a, None] * dy > 0)
                & (sign[a, None] * sign[b] < 0)
            )
            paired[a] = ok.any(1)
            paired[b] = ok.any(0)
    return dict(
        left=l,
        right=r,
        falling=falling,
        rising=rising,
        flank=flank,
        edge=edge,
        strength=strength,
        sign=sign,
        paired=paired,
        valid=valid,
    )


def local_profiles(work, a, z, q, cfg):
    """Sample source luma along each original normal. Occlusions and failed reads stay missing."""
    import cv2
    from .ptz_inputs import frames
    from .ptz_pixels import people

    n = int(z["primary"])
    rings = cfg["rings"]
    stripe = cfg["profile"]["cross"]["label"]
    labels = z["labels"][z["pid"][:n]]
    selected = [stripe, *rings, *(s.rsplit(":", 1)[0] + ":middle" for s in rings)]
    times = q["pair_frame"][q["pair_off_centre"]]
    ix = np.flatnonzero(np.isin(a["frame"][:n], times) & np.isin(labels, selected))
    frame = a["frame"][ix]
    uv = a["uv"][ix]
    normal = z["normal"][ix].copy()
    normal[normal[:, 1] < 0] *= -1.0
    tangent = normal[:, ::-1] * [-1.0, 1.0]
    boxes, stamps = people(work, q["clock"])
    y = np.full((len(ix), 97), np.nan, dtype=np.float32)
    start = int(frame.min())
    for off, planes, _ in frames(work, q["clock"][start : frame.max() + 1]):
        k = start + off
        j = np.flatnonzero(frame == k)
        if not len(j) or stamps[k] != q["clock"][k] or not len(boxes[k]):
            continue
        x, v = uv[j].T
        keep = np.ones(len(j), bool)
        for x0, y0, x1, y1 in [*boxes[k], *cfg["hud"]]:
            keep &= (x + 17 < x0) | (x - 17 >= x1) | (v + 38 < y0) | (v - 38 >= y1)
        j = j[keep]
        if not len(j):
            continue
        for part in range(0, len(j), 256):
            r = j[part : part + 256]
            pos = (
                uv[r, None, None, :]
                + tangent[r, None, None, :] * np.arange(-8, 9)[:, None]
                + normal[r, None, None, :] * np.arange(-48, 49)[:, None, None]
            )
            sample = cv2.remap(
                planes[0].astype(np.float32),
                pos.reshape(-1, 17, 2).astype(np.float32),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            )
            y[r] = sample.reshape(len(r), 97, 17).mean(2)
    return dict(
        index=ix,
        frame=frame,
        uv=uv,
        row=a["row"][ix],
        normal=normal,
        luma=y,
        label=labels[ix],
        **confirm_edges(y, normal, uv, frame, labels[ix], stripe, rings, q),
    )


def local_replay(ctx, out, dest, reference, name, d, factor, cfg):
    """Check both cameras at exactly the same measured features and retain failed profiles."""
    from .ptz_grazing import trial_path

    pg, shot = name[:-4].split("/")
    trial = trial_path(out, cfg)
    with np.load(trial / "fit" / name) as z:
        ix = d["local_index"]
        station = z["station"][ix]
        path = z["pid"][ix]
        require(
            np.array_equal(d["local_label"], z["labels"][path])
            and np.array_equal(d["local_frame"], z["frame"][ix]),
            "unmatched profile address",
        )
    band = d["local_label"] == cfg["profile"]["cross"]["label"]
    use = d["local_flank"] | d["local_paired"]
    offset = np.where(band, (d["local_left"] + d["local_right"]) * 0.5, d["local_edge"])
    uv = d["local_uv"] + offset[:, None] * d["local_normal"]
    values = {}
    for key, folder in (("reference", reference), ("candidate", dest)):
        err = np.full(len(ix), np.nan)
        if use.any():
            c, tb, scene = la.open_camera(folder / "parameters", name, full_scene=True)
            require(np.array_equal(c.pts, d["clock"]) and np.array_equal(tb, d["tb"]), "wrong profile time")
            f = la.candidate_field(next(iter(ctx[0].values())), scene)
            r = project_targets(f, c, d["local_frame"][use], uv[use], path[use], station[use])
            err[use] = r["err"] * np.sign((r["normal"] * d["local_normal"][use]).sum(1))
        values[key] = err
    return [
        dict(
            programme=pg,
            shot=shot,
            pts=d["clock"][d["local_frame"][j]],
            tb_num=d["tb"][0],
            tb_den=d["tb"][1],
            row=d["local_row"][j],
            index=i,
            label=d["local_label"][j],
            x=d["local_uv"][j, 0],
            y=d["local_uv"][j, 1],
            visible=int(d["local_valid"][j]),
            flank=int(d["local_flank"][j]),
            paired=int(d["local_paired"][j]),
            offset=offset[j] if use[j] else "",
            factor=factor[i],
            reread_x=uv[j, 0] if use[j] else "",
            reread_y=uv[j, 1] if use[j] else "",
            reference=values["reference"][j] if use[j] else "",
            candidate=values["candidate"][j] if use[j] else "",
        )
        for j, i in enumerate(ix)
    ]
