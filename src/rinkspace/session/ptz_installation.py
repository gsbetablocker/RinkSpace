"""Shared print dimensions and per-instance placements on a continuous board."""

from __future__ import annotations

import numpy as np
from ..review.ptz_inputs import read, require


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def basis(native, metres):
    """Tangent in centimetres at the centre. The native pivot is a corner."""
    size = np.exp(native[:2])
    cm = 0.01 / metres
    matrix = np.zeros((len(native), len(native)))
    matrix[:2, :2] = np.diag(cm / size)
    for d in range(2, len(native), 3):
        R = rotation(native[d + 2])
        mid = R @ size / 2
        matrix[d : d + 2, :2] = -R * cm * 0.5
        matrix[d : d + 2, d : d + 2] = np.eye(2) * cm
        matrix[d + 2, d + 2] = cm / size[0]
        matrix[d : d + 2, d + 2] = np.array([mid[1], -mid[0]]) * matrix[d + 2, d + 2]
    return matrix


def design(f, scene, options):
    ids = options["instances"]
    matches = [a for a in f.print_assets if a.get("instance_ids") == ids]
    require(len(set(ids)) == len(ids) >= 2 and len(matches) == 1, "unbound shared print")
    asset = matches[0]
    data = read(asset["path"])
    instances = {x["id"]: x for x in data["instances"]}
    size = asset["shared_size_block_id"]
    blocks = {x["id"]: x for x in f.parameter_layout["blocks"]}
    labels = []
    names = [size + ".width", size + ".height"]

    def indices(key, n):
        block = blocks[key]
        require(block["size"] == n and block["available"], "wrong installation block")
        return list(range(block["offset"], block["offset"] + n))

    cols = indices(size, 2)
    for iid in ids:
        inst = instances[iid]
        require(inst["size_block_id"] == size, "different print sizes")
        cols.extend(indices(inst["placement_block_id"], 3))
        (label,) = {v["label"] for key, v in f.paths.items() if key.startswith(iid + "::") and v["kind"] == 8}
        labels.append(label)
        names.extend([iid + "." + k for k in ("centre_s", "centre_z", "rise")])
    weights = np.asarray(options["prior"])
    require(
        len(np.unique(cols)) == len(cols) == len(weights)
        and np.isfinite(weights).all()
        and np.all(weights > 0.0)
        and len(set(labels)) == len(labels),
        "invalid print design",
    )
    base = scene["scene_values"][cols]
    require(
        np.array_equal(base, scene["origin"][cols]) and not scene["directions"][cols].any(),
        "overlapping print axis",
    )
    return dict(options, axes=names, labels=labels, indices=cols, native=base.tolist(), asset=asset["sha256"])


def material(sz, params, d):
    return (sz - params[d : d + 2]) @ rotation(params[d + 2]) / np.exp(params[:2])


def placed(uv, params, d):
    return (uv * np.exp(params[:2])) @ rotation(params[d + 2]).T + params[d : d + 2]


def tangent(f, s):
    def pos(t):
        return np.asarray(f.core.board_points(f.board, t, np.zeros_like(t)))

    return (pos(s + 1.0e-6) - pos(s - 1.0e-6)) / 0.000002


def address(f, xyz, origin, d):
    # Word anchors may average several nearby vertices. Preserve their normal offset.
    s = np.full(len(xyz), placed(np.array([0.5, 0.5]), origin, d)[0])
    for _ in range(4):
        xyz0 = np.asarray(f.core.board_points(f.board, s, xyz[:, 2]))
        ds = tangent(f, s)
        s += np.sum((xyz - xyz0) * ds, axis=1) / np.sum(ds * ds, axis=1)
    return np.c_[s, xyz[:, 2]]


def columns(f, options, labels, xyz, j):
    """Chain the row-aware world derivative through the two native block types."""
    native = np.asarray(options["native"])
    out = np.zeros((len(labels), len(native)))
    size = np.exp(native[:2])
    for i, label in enumerate(options["labels"]):
        m = labels == label
        if not m.any():
            continue
        d = 2 + i * 3
        sz = address(f, xyz[m], native, d)
        local = material(sz, native, d) - 0.5
        R = rotation(native[d + 2])
        w = -j[m, 3:6]
        H = np.c_[np.sum(w * tangent(f, sz[:, 0]), axis=1), w[:, 2]]
        out[m, :2] = (H @ R) * local
        out[m, d : d + 2] = H
        r = (local * size) @ R.T
        out[m, d + 2] = (r[:, 0] * H[:, 1] - r[:, 1] * H[:, 0]) / size[0]
    return out


def original(f, z, q, profile, archive=None):
    from .ptz_grazing_fit import paths
    from ..review.ptz_cap_review import correction

    spec = profile["installation"]
    if archive is not None:
        from .ptz_bundle import registered_field
        from ..review.ptz_geometry import field

        current, history = archive
        f, _ = registered_field(field(current), field(history))
    rr = np.r_[np.arange(len(z["pid"])), np.flatnonzero(z["fixed"])]
    require(
        len(rr) == int(q["raw"])
        and np.array_equal(q["frame"][: len(rr)], z["frame"][rr])
        and np.array_equal(z["labels"], [f.paths[k]["label"] for k in f.keys]),
        "wrong installation stations",
    )
    ids = z["pid"][rr]
    top = np.flatnonzero((z["labels"] == "board.top")[ids])
    if len(top):
        cap = profile["crown"]
        # Old readings remain in the objective. Move the physical front, never the pixels.
        q["err"][top] += q["J"][top, 5] * correction(cap, z["station"][rr[top]], cap["metres"])
    ix = np.flatnonzero(np.isin(z["labels"], spec["labels"])[ids])
    xyz = paths(f, ids[ix], z["station"][rr[ix]])
    return ix, columns(f, spec, z["labels"][ids[ix]], xyz, q["J"][ix])


def append(scene, spec, step, axes, vectors, cm):
    native = np.asarray(spec["native"])
    cols = np.asarray(spec["indices"])
    require(np.array_equal(scene["origin"][cols], native), "wrong print origin")
    M = np.zeros((len(scene["origin"]), len(cols)))
    M[cols] = basis(native, float(scene["metres"]))
    vectors.extend(M.T)
    axes.extend(spec["axes"])
    cm.extend(step)
    return dict(
        print_indices=cols,
        print_labels=np.asarray(spec["labels"]),
        print_instances=np.asarray(spec["instances"]),
        print_asset=np.array(spec["asset"]),
    )


def install(field, scene):
    """Rebuild all paths using the native template, including warped glyphs."""
    from ..domain.parameters import ParameterState
    from ..domain.print_assets import frozen_print_curves
    from ..review.ptz_inputs import digest
    from pathlib import Path

    field.paths = field.paths.copy()
    field.tables = field.tables.copy()
    if "crown_s" in scene:
        (key,) = [k for k, p in field.paths.items() if p["label"] == "board.top" and p["kind"] == 7]
        s, h = scene["crown_s"], scene["crown_z"]
        require(
            len(s) == len(h) >= 2
            and s[0] == 0
            and abs(s[-1] - field.period) < 1.0e-9
            and h[0] == h[-1]
            and np.isfinite(h).all()
            and np.all(np.diff(s) > 0),
            "open crown profile",
        )
        field.paths[key] = dict(field.paths[key], crown=(s, h))
        field.tables.pop(key, None)
    if "print_indices" not in scene:
        return
    ids = scene["print_instances"].tolist()
    (asset,) = [a for a in field.print_assets if a.get("instance_ids") == ids]
    require(asset["sha256"] == str(scene["print_asset"]) == digest(Path(asset["path"])), "changed print template")
    data = read(asset["path"])
    state = ParameterState(field.parameter_layout, scene["scene_values"])
    for iid, label in zip(ids, scene["print_labels"], strict=True):
        curves = frozen_print_curves(data, iid, field.core, parameter_state=state)
        require(
            {p["id"] for p in curves}
            == {k for k, p in field.paths.items() if p["label"] == label and not k.startswith("registered/")},
            "changed print paths",
        )
        for p in curves:
            key = p["id"]
            require(np.array_equal(p["knots"], field.paths[key]["knots"]), "changed print station")
            field.paths[key] = dict(field.paths[key], vertices=p["vertices"])
            field.tables.pop(key, None)
    ix = scene["print_indices"]
    field.placement = scene["print_labels"], scene["origin"][ix], scene["scene_values"][ix]
    # Preserve each older drawing and all its station knots. Transfer only the
    # installation increment in the unwrapped board chart.
    labels, base, now = field.placement
    for key, p in field.paths.items():
        if key.startswith("registered/") and p["label"] in labels:
            d = 2 + 3 * labels.tolist().index(p["label"])
            old = np.asarray(p["vertices"])
            new = placed(material(old, base, d), now, d)
            field.paths[key] = dict(p, vertices=new.tolist())
            field.tables.pop(key, None)


def words(field, labels, xyz):
    if not hasattr(field, "placement"):
        return xyz
    names, base, now = field.placement
    out = xyz.copy()
    for i, label in enumerate(names):
        m = labels == label
        if not m.any():
            continue
        d = 2 + 3 * i
        old = address(field, xyz[m], base, d)
        new = placed(material(old, base, d), now, d)

        def points(a):
            return np.asarray(field.core.board_points(field.board, a[:, 0], a[:, 1]))

        out[m] += points(new) - points(old)
    return out


def feature_groups(keys):
    return np.array(
        [
            (
                "top"
                if "top_edge/" in k
                else "bottom" if "bottom_edge/" in k else "vertical" if "_vertical/" in k else "inside"
            )
            for k in keys
        ]
    )


def bounded(H, target, moments, slack):
    """Minimize the reduced joint quadratic inside per-feature RMS ellipsoids."""
    from scipy.optimize import minimize

    require(np.isfinite(slack) and slack >= 0 and len(moments) > 0, "invalid print allowance")
    Q = np.stack(moments)
    require(Q.shape[1:] == (len(target) + 1,) * 2 and np.isfinite(Q).all(), "invalid print moments")
    limits = (np.sqrt(Q[:, -1, -1]) + slack) ** 2
    scale = max(np.linalg.norm(target), 1.0)

    def loss(v):
        return (0.5 * v @ H @ v - target @ v) / scale, (H @ v - target) / scale

    def margin(v):
        a = np.r_[v, 1.0]
        return limits - a @ Q @ a

    def jac(v):
        return -2.0 * (Q @ np.r_[v, 1.0])[:, :-1]

    result = minimize(
        loss,
        np.zeros_like(target, dtype=float),
        method="SLSQP",
        jac=True,
        constraints=dict(type="ineq", fun=margin, jac=jac),
        options=dict(ftol=1.0e-11, maxiter=500),
    )
    require(result.success and np.min(margin(result.x)) >= -1.0e-7, "print bounds infeasible")
    return result.x


def screen(system, cfg, root, trial, field, word_folder, workers):
    """Condition all camera and marking increments on each print axis before guarding it."""
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from . import ptz_grazing_fit as gf
    from ..review.ptz_replay import arrays
    from ..review.ptz_inputs import digest

    specs = cfg["profile"]["installation"]
    prior = cfg["prior"]
    H, target = gf.solve(system, prior=prior, reduced_print=True)
    variations = [
        gf.solve(system, prior=prior, panel_step=step)
        for step in np.vstack([np.zeros(len(target)), np.eye(len(target))])
    ]
    labels = specs["labels"]
    features = feature_groups(field.keys)
    proof = read(root / "response/files.json")
    word_proof = read(word_folder / "files.json")
    fits = read(trial / "replay.json")["files"]

    def one(k):
        require(
            digest(trial / "fit" / k) == fits[k]
            and digest(word_folder / k) == word_proof[k]
            and digest(root / "response" / k) == proof[k]["sha"],
            "foreign print evidence",
        )
        with np.load(trial / "fit" / k) as z:
            pid = z["pid"]
            tags = z["labels"]
            ix = np.flatnonzero(
                np.isin(tags, labels)[pid] & (~z["fixed"]) & (np.arange(len(pid)) < int(z["primary"]))
            )
            paths, s = pid[ix], z["station"][ix]
        require((paths < len(field.keys)).all(), "foreign primary print")
        a = arrays(word_folder / k)
        sel = np.flatnonzero(np.isin(a["label"], labels) & a["stable"])
        if not len(ix) + len(sel):
            return {}
        cam, _, sc = gf.la.open_camera(trial / "diags/parameters", k, full_scene=True)
        B = gf.basis(cam, cfg["fit"]["seconds"])
        chart = gf.gc.chart(cam.ctrl, cfg["grid"]) if system[k]["mount"] in cfg["mounts"] else None
        ptz, delta, panel = [np.column_stack(col) for col in zip(*(v[k] for v in variations), strict=True)]

        def response(t, J, W):
            L = gf.local_design(cam, t, J, B)
            A = J[:, 3:]
            if chart is not None:
                A = np.column_stack([J[:, 3:9], J[:, 5, None] * (gf.cp.spline_basis(cam, t) @ chart), J[:, 9:]])
            return L @ ptz + A @ delta + W @ panel[-W.shape[1] :]

        result = {}

        def add(label, key, E):
            if len(E):
                x = np.column_stack((E[:, 1:] - E[:, 0, None], E[:, 0]))
                result[label, key] = (x.T @ x, len(x))

        if len(ix):
            with np.load(root / "response" / k) as q:
                J, t, e = q["J"][ix], q["time"][ix], q["err"][ix]
            W = columns(field, specs, tags[paths], gf.paths(field, paths, s), J)
            E = e[:, None] - response(t, J, W)
            for label in labels:
                m = tags[paths] == label
                add(label, "contour", E[m])
                for side in np.unique(features[paths][m]):
                    add(label, side, E[m & (features[paths] == side)])
        if len(sel):
            xyz = a["xyz"][sel].repeat(2, axis=0)
            name = a["label"][sel]
            uv, t, J = gf.derivatives(
                field,
                cam,
                a["frame"][sel].repeat(2),
                xyz,
                np.tile(np.eye(2), (len(sel), 1)),
                np.zeros(2 * len(sel)),
                float(sc["metres"]),
            )
            W = columns(field, specs, name.repeat(2), xyz, J)
            E = (a["xy"][sel] - uv[::2]).ravel()[:, None] - response(t, J, W)
            for label in labels:
                add(label, "word_x", E[0::2][name == label])
                add(label, "word_y", E[1::2][name == label])
        return result

    parts = defaultdict(list)
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(one, system):
            for key, v in result.items():
                parts[key].append(v)
    require(
        all(
            (label, feature) in parts
            for label in labels
            for feature in ("top", "bottom", "vertical", "inside", "word_x", "word_y")
        ),
        "insufficient print coverage",
    )
    M = {k: sum(x for x, n in a) / sum(n for x, n in a) for k, a in sorted(parts.items())}
    step = bounded(H, target, list(M.values()), specs["rms_slack"])
    free = np.linalg.solve(H, target)
    report = []
    for (label, feature), A in M.items():

        def rms(x):
            return float(np.sqrt(np.r_[x, 1.0] @ A @ np.r_[x, 1.0]))

        report.append(
            dict(
                label=str(label),
                feature=str(feature),
                n=sum(n for _, n in parts[label, feature]),
                fixed=rms(np.zeros_like(step)),
                unbounded=rms(free),
                bounded=rms(step),
            )
        )
    return step, dict(unbounded=free.tolist(), bounded=step.tolist(), groups=report)


def control_input(key):
    import hashlib, json
    from copy import deepcopy

    original = deepcopy(key)
    original["config"]["profile"]["installation"].pop("rms_slack")
    return original, hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()[:12]
