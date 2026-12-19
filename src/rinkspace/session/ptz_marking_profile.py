"""Shared ice marking corrections, in centimetres in the native rink frame."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np

from ..review import ptz_grazing as gr, ptz_line_audit as la
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from .ptz_experiment import save_arrays


def sites(root, trial, field, cfg, workers):
    """Cache exact material coordinates and supplementary observations for all shots."""
    from . import ptz_grazing_fit as gf

    entry = dict(
        schema="rinkspace.band-sites/1",
        parent=digest(root / "response/files.json"),
        strips=digest(root / "strips/files.json"),
        bands=cfg["profile"]["bands"],
        hud=cfg["hud"],
        min_focal=cfg["min_focal"],
    )
    key = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:12]
    folder = root / "bands" / key
    folder.mkdir(exist_ok=True, parents=True)
    book = folder / "files.json"
    if book.exists():
        require(read(folder / "inputs.json") == entry, "different stripe site origin")
    else:
        save_json(folder / "inputs.json", entry)
    known = read(book) if book.exists() else {}
    records = read(root / "response/files.json")
    strips = read(root / "strips/files.json")
    sources = read(trial / "replay.json")["files"]
    ids = {v["label"]: field.ids[h] for h, v in field.paths.items()}

    def one(name):
        path = folder / name
        if name in known:
            require(known[name]["sha"] == digest(path), "changed stripe sites")
            return known[name]
        require(
            records[name]["sha"] == digest(root / "response" / name)
            and sources[name] == digest(trial / "fit" / name),
            "changed expansion point",
        )
        c, _, sc = la.open_camera(trial / "diags/parameters", name, full_scene=True)
        q = arrays(root / "response" / name)
        with np.load(trial / "fit" / name) as a:
            rr = np.r_[np.arange(len(a["pid"])), np.flatnonzero(a["fixed"])]
            ix = np.flatnonzero(q["family"][: len(rr)] == 0)
            pid = a["pid"][rr[ix]]
            station = a["station"][rr[ix]]
        require(len(rr) == int(q["raw"]), "invalid rank-two address")
        n = len(q["frame"])
        extra = {}
        count = 0
        if name in strips:
            raw = root / "strips" / name
            require(digest(raw) == strips[name], "changed original strips")
            obs = arrays(root / "measurements" / name)
            wide = gr.measure_bands(arrays(raw), field, c, obs, cfg)
            extra.update({"sample_" + h: v for h, v in wide.items()})
            for supplement, pixels in enumerate([obs, wide]):
                p = gr.readings(pixels)
                if p is None:
                    continue
                e, s, d = gr.replay(field, c, pixels, p)
                require(np.isfinite(e).all(), "lost material at expansion point")
                codes = np.array([ids[label] for label in pixels["labels"]])[p["pid"]]
                if supplement:
                    count = len(e)
                    xyz = gf.paths(field, codes, s)
                    uv, t, J = gf.derivatives(
                        field, c, p["frame"], xyz, np.c_[-d, np.ones(len(d))], np.ones(len(d)), float(sc["metres"])
                    )
                    group = p["frame"] * len(pixels["labels"]) + p["pid"]
                    extra.update(
                        frame=p["frame"],
                        time=t,
                        J=J,
                        err=e,
                        weight=1 / np.sqrt(np.bincount(group)[group]),
                        family=np.full(count, 3, dtype=np.int8),
                        material=p["pid"] + len(obs["labels"]),
                        ice_x=p["x"],
                        ice_y=p["y"],
                        branch=p["branch"],
                    )
                    add = np.arange(n, n + count)
                else:
                    add = np.arange(len(rr), n)
                    require(
                        np.array_equal(q["site"], p["index"])
                        and np.array_equal(q["branch"], p["branch"])
                        and np.allclose(q["err"][add], e, atol=0.005, rtol=0),
                        "different inherited columns",
                    )
                ix = np.r_[ix, add]
                station = np.r_[station, s]
                pid = np.r_[pid, codes]
        xy = gf.paths(field, pid, station)[:, :2] * float(sc["metres"])
        path.parent.mkdir(exist_ok=True)
        save_arrays(path, ix=ix, xy=xy, pid=pid, pts=c.pts, source=q["source"], **extra)
        return dict(sha=digest(path), extra=count)

    with ThreadPoolExecutor(workers) as pool:
        for name, result in zip(records, pool.map(one, records), strict=True):
            if name not in known:
                known[name] = result
                save_json(book, known)
    require(set(known) == set(records), "changed shot roster")
    return folder


def extend(q, packet):
    require(
        np.array_equal(q["pts"], packet["pts"]) and str(q["source"]) == str(packet["source"]),
        "different band clock",
    )
    if "err" in packet:
        for h in ("frame", "time", "J", "err", "weight", "family", "material", "ice_x", "ice_y", "branch"):
            q[h] = np.concatenate((q[h], packet[h])) if h in q else packet[h].copy()
    require(
        np.array_equal(np.flatnonzero((q["family"] == 0) | (q["family"] >= 3)), packet["ix"]), "lost marking site"
    )
    return q


def design(profile, spec):
    """Derive the shared carrier parameters from the native scene definitions."""
    codes = {p["label"]: p.get("generated_code") for p in spec["paths"]}
    labels = profile["bands"]
    native = [codes[h] for h in labels]
    require(
        spec["shared_geometry_options"] == 1023
        and len(spec["shared_layout"]) == 155
        and len(set(native)) == len(native)
        and all(k in (400, 401, 402) for k in native),
        "unsupported marking carriers",
    )
    return dict(profile, codes=native)


def line_axes(profile):
    for name, code in zip(profile["bands"], profile["codes"], strict=True):
        # Translating the central carrier would also move the centre circle.
        if code != 400:
            yield name, code, 0
        yield name, code, 1


def ring_design(profile, spec, scene, field):
    """Differentiate every affected native path, including the connecting line."""
    arc = profile["arcs"]
    labels = arc["labels"]
    require(len(labels) == 2, "expected an outer and a middle ring")
    weights = [arc[k] for k in ("position", "span", "width", "stripe", "print", "word", "centre", "guard")]
    require(
        all(np.isfinite(k) and k >= 0.0 for k in weights) and 0.0 <= arc["pull"] <= 1.0,
        "invalid relative projection weights",
    )
    head = labels[0].rsplit(":", 1)[0]
    require(labels == [head + ":outer", head + ":middle"], "need outer and middle of the same house")
    axes = [head + "." + t for t in ("x", "y", "middle", "outer")]
    basis = scene["directions"][:, [list(scene["axes"]).index(k) for k in axes]]
    metres = float(scene["metres"])
    affected = []
    for p in spec["paths"]:
        if "generated_code" not in p:
            continue
        code = p["generated_code"]

        def geometry(ds):
            return np.array(
                field.core.shared_geometry(
                    field.board, (scene["scene_values"] + ds)[6:161], code, options=int(scene["options"])
                )[1]
            )

        derivative = np.column_stack(
            [(geometry(b * 0.01) - geometry(-b * 0.01)) * (50.0 * metres * 100) for b in basis.T]
        )
        if np.max(abs(derivative)) < 1.0e-7:
            continue
        path = field.paths[p["id"]]
        par = np.asarray(path["parameters"]) * metres
        require(
            path["kind"] in (0, 1)
            and len(par) == 6
            and np.allclose(geometry(np.zeros(len(basis))) * metres, par, atol=1.0e-9),
            "unsupported linked geometry",
        )
        affected.append(
            dict(
                label=p["label"], code=int(code), kind=int(path["kind"]), xy=par.tolist(), jac=derivative.tolist()
            )
        )
    require(set(labels).issubset({r["label"] for r in affected}), "missing native annulus axes")
    return dict(profile, arcs=dict(arc, axes=axes, paths=affected, plane_slope=float(scene["marking_plane"][1])))


def ring_columns(xy, path):
    """Planar changes per cm at a fixed station. Circular arcs retain a single centre."""
    p = np.asarray(path["xy"])
    D = np.asarray(path["jac"])
    if path["kind"] == 1:
        direction = (xy - p[:2]) / p[3]
        return D[:2] + direction[:, :, None] * D[3]
    v = p[3:5] - p[:2]
    station = (xy - p[:2]) @ v / (v @ v)
    return D[:2] + station[:, None, None] * (D[3:5] - D[:2])


def count(profile):
    return (
        len(list(line_axes(profile)))
        + len(profile["x"]) * len(profile["y"])
        + len(profile.get("arcs", {}).get("axes", []))
        + len(profile.get("installation", {}).get("axes", []))
    )


def response(field, packet, profile):
    ids = {v["label"]: field.ids[k] for k, v in field.paths.items()}
    axes = [(ids[name], kind) for name, _, kind in line_axes(profile)]
    if "arcs" in profile:
        profile = dict(profile, linked={ids[p["label"]]: p for p in profile["arcs"]["paths"]})
    return packet["ix"], packet["pid"], packet["xy"], axes, profile


def columns(info, j, start):
    """World XY along each original material. Never infer ice from board coordinates."""
    from ..review.ptz_geometry import optical_basis

    ix, pid, xy, axes, profile = info
    lo, hi = np.searchsorted(ix, [start, start + len(j)])
    out = np.zeros((len(j), count(profile)))
    if lo == hi:
        return out
    take = ix[lo:hi] - start
    for side, (path, kind) in enumerate(axes):
        m = pid[lo:hi] == path
        pos = take[m]
        out[pos, side] = -j[pos, 3] * (xy[lo:hi, 1][m] / 10 if kind else 1.0)
    stop = len(axes) + len(profile["x"]) * len(profile["y"])
    out[take, len(axes) : stop] = (
        optical_basis(xy[lo:hi], profile["x"], profile["y"], profile["width"]) * j[take, 9, None]
    )
    for path, desc in profile.get("linked", {}).items():
        m = pid[lo:hi] == path
        if m.any():
            pos = take[m]
            J = -j[pos, 3:5].copy()
            J[:, 1] += profile["arcs"]["plane_slope"] * j[pos, 9]
            out[pos, stop : stop + 4] = np.einsum("ni,nij->nj", J, ring_columns(xy[lo:hi][m], desc))
    return out


def update(scene, profile, coefficients):
    """Append independent native axes before the last two plane coordinates."""
    require(len(coefficients) == count(profile) and np.isfinite(coefficients).all(), "bad optical profile")
    axes = list(scene["axes"][:-2])
    vectors = list(scene["directions"][:, :-2].T)
    cm = list(scene["cm"][:-2])
    values = scene["scene_values"]
    pairs = list(line_axes(profile))
    for (label, code, kind), v in zip(pairs, coefficients[: len(pairs)], strict=True):
        key = label + (".per_10m" if kind else ".offset")
        col = np.zeros(len(values))
        col[6 + 39 + 72 + kind * 5 + code - 400] = 0.001 if kind else 0.01 / (float(scene["metres"]) * values[25])
        if key in axes:
            k = axes.index(key)
            require(np.allclose(vectors[k], col, atol=1.0e-13, rtol=0), "wrong carrier basis")
            cm[k] += v
        else:
            vectors.append(col)
            cm.append(v)
            axes.append(key)
    extra = {}
    if "crown" in profile:
        cap = profile["crown"]
        scale = float(scene["metres"])
        extra.update(
            crown_s=np.array(cap["course_m"]) / scale,
            crown_z=np.array(cap["height_cm"]) * 0.01 / scale,
            crown_face_cm=np.array(cap["face_cm"]),
        )
    if "installation" in profile:
        from . import ptz_installation as pi

        spec = profile["installation"]
        n = len(spec["axes"])
        extra.update(pi.append(scene, spec, coefficients[-n:], axes, vectors, cm))
        coefficients = coefficients[:-n]
    if "arcs" in profile:
        arc = profile["arcs"]
        k = len(arc["axes"])
        for key, value in zip(arc["axes"], coefficients[-k:], strict=True):
            cm[axes.index(key)] += value
        coefficients = coefficients[:-k]
        extra.update(
            linked_labels=np.array([p["label"] for p in arc["paths"]]),
            linked_codes=np.array([p["code"] for p in arc["paths"]]),
        )
    axes.extend(scene["axes"][-2:])
    cm = np.r_[cm, scene["cm"][-2:]]
    directions = np.column_stack([*vectors, scene["directions"][:, -2:]])
    return dict(
        scene,
        axes=np.asarray(axes),
        directions=directions,
        cm=cm,
        scene_values=scene["origin"] + directions @ cm,
        band_labels=np.array(profile["bands"]),
        band_codes=np.array(profile["codes"]),
        optical_x=np.array(profile["x"]),
        optical_y=np.array(profile["y"]),
        optical_width=np.array(profile["width"]),
        optical_cm=coefficients[len(pairs) :],
        **extra,
    )


def carriers(field, scene):
    """Update the native carrier paths, preserving the original rink and all other paths."""
    field.paths = field.paths.copy()
    indices = {v["label"]: h for h, v in field.paths.items()}
    for k, code in zip(
        [*scene["band_labels"], *scene.get("linked_labels", [])],
        [*scene["band_codes"], *scene.get("linked_codes", [])],
        strict=True,
    ):
        h = indices[k]
        kind, par = field.core.shared_geometry(
            field.board, scene["scene_values"][6:161], int(code), options=int(scene["options"])
        )
        require(kind == field.paths[h]["kind"] and kind in (0, 1), "marking kind changed")
        field.paths[h] = dict(field.paths[h], parameters=par)


def stripe_modes(frame, x, error, centres, tilt):
    """Bound total weight per exposure. Contrast opposed sides around their weighted x centroid."""
    from scipy import sparse

    i = np.arange(len(frame))
    size = np.bincount(frame)
    # Only within-frame outliers are downweighted. A whole offset or inclination is evidence.
    w = np.minimum(1.0, 5.0 / np.maximum(1.0e-5, abs(error)))
    mass = np.bincount(frame, weights=w)
    alpha = w / mass[frame]
    u = x - np.bincount(frame, weights=x * alpha)[frame]
    var = np.bincount(frame, weights=alpha * u**2)
    leverage = np.minimum(1.0, np.sqrt(var) / 295.0)
    use = np.minimum(1.0, size / 9.0)
    slope = alpha * u / np.sqrt(np.maximum(1.0, var[frame]))
    scale = np.sqrt(use[frame])
    # A single centre and the orthogonal, signed tilt are estimated jointly.
    data = np.r_[scale * alpha * np.sqrt(centres), scale * slope * leverage[frame] * np.sqrt(tilt)]
    return sparse.csr_matrix((data, (np.r_[frame, frame + len(size)], np.r_[i, i])), shape=(2 * len(size), len(i)))


def stripe_rows(c, f, q, B, chart, profile, params):
    """Aggregate the original image columns in two orthogonal modes, using their own row times."""
    from . import ptz_grazing_fit as gf

    require(np.array_equal(q["pts"], c.pts), "different stripe exposure")
    if "err" not in q:
        return
    J, t, err = q["J"], q["time"], q["err"]
    info = response(f, dict(ix=np.arange(len(t)), pid=q["read_pid"], xy=q["xy"]), profile)
    V = [J[:, 3:9]]
    if chart is not None:
        V.append(J[:, 5, None] * (gf.cp.spline_basis(c, t) @ chart))
    V.extend([J[:, 9:], columns(info, J, 0), err[:, None]])
    A = stripe_modes(q["read_frame"], q["read_x"], err, *params)
    return A @ gf.local_design(c, t, J, B), A @ np.hstack(V)


def rechecked_rows(c, f, data, B, chart, profile):
    """New three-exposure confirmations share a bounded weight per material and time."""
    from . import ptz_grazing_fit as gf

    if "fit_err" not in data:
        return
    require(np.array_equal(data["clock"], c.pts), "rechecked material clock")
    frame, pid = data["fit_frame"], data["fit_pid"]
    J, t, err = data["fit_J"], data["fit_time"], data["fit_err"]
    info = response(f, dict(ix=np.arange(len(t)), pid=pid, xy=data["fit_xy"]), profile)
    group = frame * len(f.keys) + pid
    scale = np.sqrt(profile["recheck_weight"] / np.bincount(group)[group])
    scale *= np.sqrt(np.minimum(1.0, 2.5 / np.maximum(abs(err), 1.0e-5)))
    V = [J[:, 3:9]]
    if chart is not None:
        V.append(J[:, 5, None] * (gf.cp.spline_basis(c, t) @ chart))
    V.extend([J[:, 9:], columns(info, J, 0), err[:, None]])
    return gf.local_design(c, t, J, B).multiply(scale[:, None]).tocsr(), np.hstack(V) * scale[:, None]


def word_sites(ctx, job, out, workers, ms):
    """Bind already checked word locations and repeatably tracked displacements."""
    from ..review import ptz_circle_views as cv, ptz_print_audit as ta

    source, proof = ta.local_source(out, ms)
    key = hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()[:12]
    folder = out / "grazing" / "words" / key
    folder.mkdir(exist_ok=True, parents=True)
    book = folder / "files.json"
    if book.exists():
        require(read(folder / "inputs.json") == proof, "changed word source")
    else:
        save_json(folder / "inputs.json", proof)
    known = read(book) if book.exists() else {}

    def one(item):
        name = item[0] + "/" + item[1] + ".npz"
        path = folder / name
        if name in known:
            require(known[name] == digest(path), "changed word data")
            return name, known[name]
        r, _, xyz, xy, info, a = ta.local_data(item, out, source, ms)
        path.parent.mkdir(exist_ok=True)
        save_arrays(
            path,
            xyz=xyz,
            xy=xy,
            stable=info["stable"],
            frame=r["frame"],
            label=r["label"],
            word=r["word"],
            pts=item[6].pts,
            tb=item[4]["tb"],
            source=item[4]["source_sha256"],
            links=a["links"],
            good=a["good"],
            mass=a["mass"],
            delta=a["measured"][:, :, :2].mean(1),
        )
        return name, digest(path)

    with ThreadPoolExecutor(workers) as pool:
        index = dict(pool.map(one, cv.items(ctx, job)))
    require(set(index) == set(source[-1]), "missing word data")
    if not book.exists():
        save_json(book, index)
    return folder


def word_rows(c, f, packet, B, chart, metres, profile):
    """Position from full glyphs and displacements from corresponding pairs.

    Cap mass per exposure, and bound the influence of conflicting glyphs.
    Retain each direct source reading in the original solve.
    """
    from . import ptz_grazing_fit as gf

    frame = packet["frame"]
    if not len(frame):
        return None
    require(np.array_equal(packet["pts"], c.pts), "wrong word clock")
    uv, t, J = gf.derivatives(
        f,
        c,
        frame.repeat(2),
        packet["xyz"].repeat(2, axis=0),
        np.tile(np.eye(2), (len(frame), 1)),
        np.zeros(2 * len(frame)),
        metres,
    )
    L = gf.local_design(c, t, J, B)
    e = packet["xy"] - uv[::2]
    cols = [J[:, 3:9]]
    if chart is not None:
        cols.append(J[:, 5, None] * (gf.cp.spline_basis(c, t) @ chart))
    cols.append(np.zeros((len(t), len(gf.PLANE) + count(profile))))
    shared = np.column_stack(cols)
    if "installation" in profile:
        from .ptz_installation import columns as print_columns

        W = print_columns(
            f, profile["installation"], packet["label"].repeat(2), packet["xyz"].repeat(2, axis=0), J
        )
        shared[:, -W.shape[1] :] = W
    hit = np.flatnonzero(packet["stable"])
    mass = profile["word_weight"] / np.bincount(frame[hit])[frame[hit]]
    mass *= np.minimum(1.0, 6.0 / np.maximum(np.linalg.norm(e[hit], axis=1), 1.0e-6))
    take = np.flatnonzero(packet["good"])
    start, stop = packet["links"][take].T
    diff = packet["delta"][take] - (uv[::2][stop] - uv[::2][start])
    cost = profile["pair_weight"] * packet["mass"][take] / np.bincount(frame[start])[frame[start]]
    cost *= np.minimum(1.0, 0.65 / np.maximum(np.linalg.norm(diff, axis=1), 1.0e-6))

    def rows(i):
        return (2 * i[:, None] + [0, 1]).ravel()

    p, i, j = map(rows, (hit, start, stop))
    local = gf.sparse.vstack((L[p], L[j] - L[i]), format="csr")
    a = np.vstack((shared[p], shared[j] - shared[i]))
    h = np.r_[e[hit].ravel(), diff.ravel()]
    weights = np.sqrt(np.r_[np.repeat(mass, 2) * np.tile([1.0, 0.3], len(hit)), np.repeat(cost, 2)])
    return local.multiply(weights[:, None]).tocsr(), np.column_stack((a, h)) * weights[:, None]


def arc_rows(c, f, data, stripe, words, B, chart, metres, profile):
    """Pool repeated pixels by material and PTS, then contrast co-visible measurements."""
    from ..review import ptz_relative_arcs as ra
    from . import ptz_grazing_fit as gf
    from scipy import sparse

    r = ra.readings(data)
    if r is None:
        return
    opts = profile["arcs"]
    require(
        all(np.array_equal(p["pts"], c.pts) for p in (data, stripe, words)), "unpaired relative exposure clock"
    )
    n = len(c.pts)
    err, s, d, pid = ra.project(f, c, data, r)
    frame = r["frame"]
    xyz = gf.paths(f, pid, s)
    _, t, j = gf.derivatives(f, c, frame, xyz, np.c_[-d, np.ones(len(d))], np.ones(len(d)), metres)
    blocks = []
    groups = []
    masses = []

    def append(frame, code, time, J, error, mass, pid=None, xy=None, lettering=None):
        shared = [J[:, 3:9]]
        if chart is not None:
            shared.append(J[:, 5, None] * (gf.cp.spline_basis(c, time) @ chart))
        cols = np.zeros((len(J), count(profile)))
        if pid is not None:
            info = response(f, dict(ix=np.arange(len(time)), pid=pid, xy=xy), profile)
            cols = columns(info, J, 0)
        if lettering is not None and "installation" in profile:
            from .ptz_installation import columns as print_columns

            W = print_columns(f, profile["installation"], *lettering, J)
            cols[:, -W.shape[1] :] = W
        shared.extend([J[:, 9:], cols, error[:, None]])
        blocks.append((gf.local_design(c, time, J, B), np.hstack(shared)))
        groups.append(7 * frame + code)
        masses.append(mass)

    append(
        frame,
        r["channel"],
        t,
        j,
        err,
        np.minimum(1.0, 4.0 / np.maximum(abs(r["initial"]), 1.0e-5)),
        pid,
        xyz[:, :2] * metres,
    )
    active = np.zeros(n, bool)
    active[frame] = True
    if "err" in stripe:
        m = active[stripe["read_frame"]]
        if m.any():
            e = stripe["err"][m]
            append(
                stripe["read_frame"][m],
                4,
                stripe["time"][m],
                stripe["J"][m],
                e,
                np.minimum(1.0, 5.0 / np.maximum(abs(e), 1.0e-5)),
                stripe["read_pid"][m],
                stripe["xy"][m],
            )
    use = words["stable"] & active[words["frame"]]
    if use.any():
        i = words["frame"][use].repeat(2)
        uv, t, j = gf.derivatives(
            f,
            c,
            i,
            words["xyz"][use].repeat(2, axis=0),
            np.tile(np.eye(2), (use.sum(), 1)),
            np.zeros(len(i)),
            metres,
        )
        e = words["xy"][use] - uv[::2]
        append(
            i,
            np.tile([5, 6], use.sum()),
            t,
            j,
            e.ravel(),
            np.minimum(1.0, 5.0 / np.maximum(np.linalg.norm(e, axis=1), 1.0e-5)).repeat(2),
            lettering=(
                (words["label"][use].repeat(2), words["xyz"][use].repeat(2, axis=0))
                if "installation" in profile
                else None
            ),
        )

    code = np.concatenate(groups)
    mass = np.concatenate(masses)
    total = np.bincount(code, weights=mass, minlength=7 * n)
    avg = sparse.csr_matrix((mass / total[code], (code, np.arange(len(code)))), shape=(7 * n, len(code)))
    local = avg @ sparse.vstack([block[0] for block in blocks], format="csr")
    shared = avg @ np.vstack([block[1] for block in blocks])
    basis = sparse.eye(7 * n, format="csr")
    a, b, h, k, band, wx, wy = [basis[i::7] for i in range(7)]
    far = (a + b) * 0.5
    near = (h + k) * 0.5
    count0 = total.reshape(n, 7)
    support = np.minimum(1.0, count0 / 4.0)
    sf, sn, sb = support[:, :2].min(1), support[:, 2:4].min(1), support[:, 4]
    sw = np.minimum(1.0, count0[:, 5])
    terms = []

    def add(matrix, mass):
        ids = np.flatnonzero(mass > 0)
        if len(ids):
            terms.append(matrix[ids].multiply(np.sqrt(mass[ids])[:, None]))

    # A single branch cannot distinguish a displaced centre from a
    # different projected radius. Leave ordinary word factors in force,
    # but only reinforce their position on complete depth evidence.
    paired = np.minimum(sf, sn) * sb * sw
    for link, support0, opposite in [(far, sf, sn), (near, sn, sf)]:
        # Where both sides are present divide shared stripe and word mass.
        mass = support0 / (1.0 + opposite)
        add(link, opts["position"] * support0)
        add(link - band, opts["stripe"] * mass * sb)
        add(link - wy, 0.5 * opts["print"] * paired)
    add(near - far, opts["span"] * sf * sn)
    add(a - b, opts["width"] * sf)
    add(k - h, opts["width"] * sn)
    add(band, opts["centre"] * np.maximum(sf, sn) * sb)
    add(wy, opts["word"] * paired)
    add(wx, opts["word"] * paired)
    if not terms:
        return
    weight = sparse.vstack(terms, format="csr")
    return weight @ local, weight @ shared
