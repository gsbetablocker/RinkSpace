"""Inspect the two sides of real ice profiles and compare complete PTZ trials."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ptz_ice as ice
from . import ptz_parallax as pp
from .ptz_inputs import digest, require, frames
from .ptz_observations import occluders
from .ptz_geometry import field, on_ice
from .ptz_reconstruction import seed_camera
from .ptz_admission import load_camera
from .ptz_report import csv_file
from ..session.ptz_experiment import save_arrays

OFFSETS = np.array([-96, -64, -40, -24, -12, 0, 12, 24, 40, 64, 96], dtype=float)
HALF = 56
RADII = ("center", "inner", "middle", "outer")


def candidates(w, k, f, c, central):
    """Trace full native line profiles to the playing surface, independently of line residuals."""
    root = w["out"]
    src = root / (k + "_source.npz")
    packet = root / (k + "_final_data.npz")
    solution = root / "solution" / (k + ".npz")
    require(digest(solution) == w["summary"]["shots"][k]["camera_sha256"], "unbound camera")
    with np.load(solution) as z:
        require(str(z["data_sha256"]) == digest(packet), "changed packet")
    with np.load(packet) as a:
        require(
            str(a["profiles_sha256"]) == digest(src) and np.array_equal(a["pts"], c.pts[a["frame"]]),
            "changed stripes",
        )
        direct = np.flatnonzero((a["family"] == ice.LINE) & (a["profile_index"] >= 0) & ~a["fixed"])
        row = {
            key: a[key][direct]
            for key in ("path", "frame", "profile_index", "normal", "uv", "station", "ring_ambiguous")
        }
    with np.load(src) as z:
        width = z["stats"][row["profile_index"], 2]
    # Retain earlier disputed lines even when the refined and final views differ.
    prior = np.isin(direct, list(central)) | row["ring_ambiguous"]
    valid = np.flatnonzero((width >= 6.0) | prior)
    houses = list(ice.rings(f))
    paths = [f.ids[next(h for h, p in f.paths.items() if p["label"] == name + ":inner")] for name, _, _ in houses]
    result = []
    for start in range(0, len(valid), 24000):
        ii = valid[start : start + 24000]
        pid = row["path"][ii]
        normal = row["normal"][ii]
        uv = (
            row["uv"][ii, None]
            + normal[:, None] * width[ii, None, None] * np.linspace(-0.5, 0.5, 5)[None, :, None]
        )
        xy, _ = on_ice(f.core, c, np.repeat(row["frame"][ii], 5), uv.reshape(-1, 2))
        xy = xy.reshape(-1, 5, 2)
        direction = np.empty((len(ii), 2))
        for j in np.unique(pid):
            use = pid == j
            _, t = f.at(f.keys[j], row["station"][ii[use]])
            direction[use] = (
                t[:, [1, 0]] * [-1, 1] / np.maximum(np.linalg.norm(t[:, :2], axis=1, keepdims=True), 1.0e-10)
            )
        closest = np.full(len(ii), np.inf)
        home = np.full(len(ii), -1, int)
        span = np.zeros(len(ii))
        for j, (_, centre, radii) in enumerate(houses):
            d = np.linalg.norm(xy[:, 2] - centre, axis=1)
            use = d < closest
            closest[use] = d[use]
            home[use] = j
        mask = prior[ii].copy()
        centre_cut = np.zeros_like(mask)
        for j, (_, centre, radii) in enumerate(houses):
            h = np.flatnonzero((home == j) & (closest < 1.25 * radii[-1]))
            if len(h):
                count, ratio, _ = ice.stripe_conflict(xy[h], direction[h], centre, radii)
                spot = ice.central_chord(xy[h], centre, radii, ratio)
                mask[h] |= ((count >= 3) & (ratio >= 0.28)) | spot
                centre_cut[h] = spot
                span[h] = ratio
        need = mask & (home >= 0)
        result.append((ii[need], np.take(paths, home[need]), span[need], centre_cut[need]))
    if not result:
        return {}
    idx, ring, span, spot = (np.concatenate(v) for v in zip(*result))
    return dict(
        idx=direct[idx],
        ring=ring,
        span=span,
        spot=spot,
        prior_spot=np.isin(direct[idx], list(central)),
        width=width[idx],
        **{h: x[idx] for h, x in row.items()},
    )


def capture(w, k, central, dest):
    """Use the measured stripe centre as search origin. Adjacent strips were not used by the old reader."""
    c = load_camera(w, k, seed_camera(w, k), "solution")
    f = field(w)
    a = candidates(w, k, f, c, central)
    n = len(a.get("idx", []))
    if n:
        samples = np.zeros((n, len(OFFSETS), 2 * HALF + 1), np.uint8)
        boxes, _ = occluders(w, c.pts)
        ix = np.argsort(a["frame"], kind="stable")
        grouped = np.split(ix, np.cumsum(np.bincount(a["frame"], minlength=len(c.pts)))[:-1])
        for i, planes, _ in frames(w, c.pts):
            jj = grouped[i]
            if not len(jj):
                continue
            v = a["normal"][jj]
            tangent = v[:, ::-1] * [1, -1]
            xy = (
                a["uv"][jj, None, None]
                + tangent[:, None, None] * OFFSETS[None, :, None, None]
                + v[:, None, None] * np.arange(-HALF, HALF + 1)[None, None, :, None]
            )
            x, y = xy[..., 0], xy[..., 1]
            raw = cv2.remap(
                planes[0], xy.reshape(-1, 2 * HALF + 1, 2).astype("f"), None, cv2.INTER_LINEAR
            ).reshape(x.shape)
            for x0, y0, x1, y1 in boxes[i] + w["hud"]:
                raw[(x >= x0 - 1) & (x <= x1 + 1) & (y >= y0 - 1) & (y <= y1 + 1)] = 0
            samples[jj] = raw
        a.update(samples=samples, pts=c.pts[a["frame"]])
    save_arrays(dest, **a, grid=w["grid_hash"], count=n)
    print(dest.parent.name, k, "stripe candidates", n, "previous spot", len(central), flush=True)


def boundary_traces(f, c, a):
    """Coordinates along the source normal where each ring intersects every parallel scan."""
    require(np.array_equal(c.pts[a["frame"]], a["pts"]), "profile clock")
    pid = {p["label"]: i for i, p in enumerate(f.paths.values())}
    n = len(a["idx"])
    t = OFFSETS
    out = np.full((n, len(t), 4, 2), np.nan)
    paths = np.zeros((n, 4), int)
    stations = np.zeros((n, 4, 2))
    steps = 192
    for inner in np.unique(a["ring"]):
        ii = np.flatnonzero(a["ring"] == inner)
        name = f.paths[f.keys[inner]]["label"].rsplit(":", 1)[0]
        for radius, h in enumerate(RADII):
            j = pid[name + ":" + h]
            paths[ii, radius] = j
            track = f.exact(f.keys[j], np.arange(steps + 1) / steps)
            ids, inv = np.unique(a["frame"][ii], return_inverse=True)
            proj = c.project(f.core, np.repeat(ids, len(track)), np.tile(track, (len(ids), 1)))
            curve = proj["uv"].reshape(len(ids), -1, 2)
            curve[proj["status"].reshape(len(ids), -1).any(1)] = np.nan
            for m in range(0, len(ii), 512):
                sl = ii[m : m + 512]
                z = curve[inv[m : m + 512]] - a["uv"][sl, None]
                nor = a["normal"][sl]
                x = np.einsum("nki,ni->nk", z, nor[:, ::-1] * [1, -1])
                y = np.einsum("nki,ni->nk", z, nor)
                cross = x[:, :, None] > t
                r, i, l = np.where(cross[:, :-1] != cross[:, 1:])
                off = (t[l] - x[r, i]) / (x[r, i + 1] - x[r, i])
                u = y[r, i] + off * (y[r, i + 1] - y[r, i])
                for side, sign in enumerate((1, -1)):
                    val = np.full((len(sl), len(t)), np.inf)
                    np.minimum.at(val, (r, l), u * sign)
                    hit = (l == len(t) // 2) & (u * sign == val[r, l])
                    stations[sl[r[hit]], radius, side] = ((i[hit] + off[hit]) / steps) % 1.0
                    out[sl, :, radius, side] = np.where(np.isfinite(val), val * sign, np.nan)
    return out.reshape(n, len(t), 8), paths, stations.reshape(n, 8)


# Crossing from ice into paint on the first side and from paint into ice on the second.
# Allow one unresolved white spot, but not a single band across both large white gaps.
EDGES = np.array([[2, 3], [2, 0], [1, 3], [6, 4], [5, 7], [6, 7]])


def contrast(samples, location):
    """Signed edge contrast over a short footprint, ignoring masks and the edge of the search window."""
    s = samples.reshape(-1, samples.shape[-1]).astype("f")
    smooth = cv2.GaussianBlur(s, (7, 1), 1.45)
    h = np.where(np.isfinite(location), location, 1e4).reshape(len(s), -1)
    pos = h + HALF
    base = np.floor(pos).astype(int).clip(6, len(s[0]) - 8)
    mix = pos - base
    ids = np.arange(len(s))[:, None]

    def at(k):
        return smooth[ids, base + k] * (1.0 - mix) + smooth[ids, base + k + 1] * mix

    valid = (mix >= 0) & (mix <= 1) & (cv2.erode(s, np.ones((1, 15), "uint8"))[ids, base] > 96)
    return np.where(valid, (at(3) - at(-3)) * [-1, 1], np.nan).reshape(location.shape)


def stripe_trace(f, c, a):
    """Follow the local projected path including curved and foreshortened competitors."""
    r = np.zeros((len(a["idx"]), len(OFFSETS)))
    for pid in np.unique(a["path"]):
        key = f.keys[pid]
        ii = np.flatnonzero(a["path"] == pid)
        # Straight profiles were already sampled along their projected normals.
        if f.paths[key]["kind"] == 0:
            continue
        t = a["station"][ii, None] + np.linspace(-0.16, 0.16, 65)
        t = t % 1.0 if f.paths[key]["kind"] == 1 else t.clip(0, 1)
        q = c.project(f.core, np.repeat(a["frame"][ii], t.shape[1]), f.exact(key, t.ravel()))
        uv = q["uv"].reshape(len(ii), -1, 2) - a["uv"][ii, None]
        x = np.einsum("ijk,ik->ij", uv, a["normal"][ii, ::-1] * [1, -1])
        y = np.einsum("ijk,ik->ij", uv, a["normal"][ii])
        ix, j, l = np.where((x[:, :-1, None] > OFFSETS) != (x[:, 1:, None] > OFFSETS))
        frac = (OFFSETS[l] - x[ix, j]) / (x[ix, j + 1] - x[ix, j])
        value = y[ix, j] + frac * (y[ix, j + 1] - y[ix, j])
        nearest = np.full((len(ii), len(OFFSETS)), np.inf)
        dist = abs(j + frac - 32.0)
        np.minimum.at(nearest, (ix, l), dist)
        ok = dist == nearest[ix, l]
        line = np.full_like(nearest, np.nan)
        line[ix[ok], l[ok]] = value[ok]
        line[q["status"].reshape(t.shape).any(1)] = np.nan
        r[ii] = line - line[:, len(OFFSETS) // 2, None]
    return r


def confirm(test, a):
    """Resolve weak directions only with a second measured profile on the same exposure and band."""
    from scipy.spatial import cKDTree

    strong = test["state"] == 1
    nearby = np.zeros(len(strong), int)
    possible = (test["state"] >= 0) & ~strong & (test["margin"] >= -0.35) & (test["support"] >= 4)
    possible &= (test["anchor"] < 3.0 + 0.15 * a["width"]) & (test["ring_score"].min(1) > 2.0)
    if strong.any() and possible.any():
        keys = np.c_[a["frame"] * 200.0, a["ring"] * 200.0, test["mode"] * 200.0, a["uv"]]
        nearby[possible] = cKDTree(keys[strong]).query_ball_point(keys[possible], 90.0, return_length=True)
    return np.where(strong, 1, np.where(nearby >= 2, 2, 0))


def compare_edges(samples, width, trace, span, shift=None):
    """Compare the measured two flanks under *relative* predicted motion, with one common anchor."""
    m = len(OFFSETS) // 2
    ref = width[:, None] * np.array([-0.5, 0.5])
    z = trace[:, m, EDGES]
    err = np.sqrt(np.mean((z - ref[:, None]) ** 2, axis=-1))
    # A tangent to the outside band cannot run through the unpainted annular gap.
    err[np.isfinite(trace[:, m, 4]), 5] = np.inf
    ix = np.where(np.isfinite(err), err, np.inf).argmin(axis=1)
    pick = EDGES[ix]
    pred = trace[np.arange(len(width))[:, None, None], np.arange(len(OFFSETS))[None, :, None], pick[:, None]]
    delta = pred - pred[:, m : m + 1]
    curve = ref[:, None] + delta
    straight = np.broadcast_to(ref[:, None], curve.shape) if shift is None else ref[:, None] + shift[:, :, None]
    ring = contrast(samples, curve)
    line = contrast(samples, straight)
    # Independent scans: do not use the central strip for the directional comparison.
    valid = np.isfinite(ring).all(2) & np.isfinite(line).all(2) & (curve[:, :, 1] > curve[:, :, 0] + 1.0)
    valid[:, m] = False
    count = valid.sum(1)

    def score(q):
        return np.where(valid[:, :, None], np.clip(q, -10, 16), 0.0).sum(1) / np.maximum(count[:, None], 1)

    strength = score(ring)
    control = score(line)
    support = np.sum(valid & (ring.min(2) > 1.25), axis=1)
    mismatch = err[np.arange(len(err)), ix]
    separation = score(abs(curve - straight)).mean(1)
    # Once the curves become nearly parallel their orientation cannot identify the stripe.
    # Both painted shoulders and sufficient physical width are still required for a chord.
    margin = (strength - control).mean(1)
    ok = (
        (count >= 4)
        & (support >= np.maximum(3, 0.4 * count))
        & (strength.min(1) > 1.8)
        & (mismatch < 3.5 + 0.17 * width)
    )
    directional = ok & (margin > 0.55) & (separation > 1.25)
    parallel = ok & ~directional & (margin >= -0.35) & (separation <= 1.65) & (span > 0.85)
    line_clear = (count >= 4) & (margin < -0.8) & (control.min(1) > 2.0) & (separation > 1.25)
    state = np.select([directional, parallel, line_clear], [1, 2, -1], default=0)
    return dict(
        state=state,
        mode=ix,
        margin=margin,
        ring_score=strength,
        line_score=control,
        support=support,
        available=count,
        separation=separation,
        anchor=mismatch,
    )


def identify(w, k, src, dest):
    from .ptz_replay import arrays

    a = arrays(src)
    require(str(a["grid"]) == w["grid_hash"], "stale scans")
    base = dict(grid=w["grid_hash"], input_sha256=digest(src))
    if not int(a["count"]):
        save_arrays(dest, **base, idx=np.empty(0, int))
        return
    f = field(w)
    c = load_camera(w, k, seed_camera(w, k), "solution")
    trace, paths, stations = boundary_traces(f, c, a)
    test = compare_edges(a["samples"], a["width"], trace, a["span"], stripe_trace(f, c, a))
    test["binding"] = confirm(test, a)
    modes = EDGES[test["mode"]]
    chosen = np.arange(len(modes))[:, None]
    pair = paths[chosen, modes // 2]
    seed = stations[chosen, modes]
    edges = (
        a["uv"][:, None] + a["normal"][:, None] * a["width"][:, None, None] * np.array([-0.5, 0.5])[None, :, None]
    )
    save_arrays(
        dest,
        **base,
        **test,
        edge=edges,
        pair=pair,
        seed=seed,
        **{h: v for h, v in a.items() if h not in ("samples", "grid")},
    )
    print(dest.parent.name, k, len(pair), np.bincount(test["state"] + 1, minlength=4), flush=True)


def combined(error, ids, n):
    """Each profile gets one vote, retaining its two signed residuals in the packet."""
    require(len(error) == n + len(ids), "profile accounting")
    dev = error[:n].copy()
    dev[ids] = np.hypot(dev[ids], error[n:]) / np.sqrt(2.0)
    return dev


def check_camera(w, k, ref, solution):
    from dataclasses import replace
    from ..session.ptz_bundle import mount

    c = load_camera(w, k, seed_camera(w, k), "solution")
    require(np.array_equal(solution["pts"], c.pts) and str(solution["grid"]) == w["grid_hash"], "trial clock")
    rig = mount(c.rig, ref["units"] * solution["delta"][: len(ref["units"])])
    require(np.allclose(rig, solution["rig"], rtol=0, atol=1.0e-10), "trial head")
    # Reconstruct the chart for validation only. A shared readout can lose an
    # ulp in the conversion through the programme's original head scales.
    return replace(c, rig=solution["rig"], ctrl=solution["ctrl"])


def replay_shot(w, k, spec, out, folder):
    from ..session import ptz_joint as pj, ptz_parallax as pa
    from .ptz_replay import arrays, motion, model_samples
    from .ptz_geometry import residuals

    root = out / w["scope"]["programme_id"]
    z = arrays(out / folder / root.name / (k + ".npz"))
    b, x = pj.restore(w, k, root)
    b.f.core.motion_projection_threads = 3
    c = check_camera(w, k, {"units": b.units}, z)
    require(np.array_equal(c.ctrl, b.camera(z["x"], c.rig).ctrl), "trial PTZ")
    sc = pa.ring_directions(b, spec["targets"])
    f = sc.shifted(b, z["delta"][pj.NC :])
    # A second native projection at the accepted stations checks every raw constraint.
    frozen = dict(b.a, station=z["station"], radius=np.zeros(len(z["err"])))
    err = residuals(f, frozen, c, init=z["station"])["err"]
    require(np.allclose(err, z["err"], rtol=0.0, atol=1.0e-6), "station replay")
    del frozen
    with np.load(root / (k + "_packet.npz")) as a:
        n = len(a["original"])
        ids = a["ids"]
    old = np.empty(0)
    if len(ids):
        with np.load(b.file) as raw:
            source = {h: raw[h][ids] for h in pj.MATERIAL}
        with np.load(w["out"] / "solution" / (k + ".npz")) as state:
            old = residuals(f, source, c, init=state["station"][ids])["err"]
    m = model_samples(c, f)
    mv = motion(w, k, c, f)
    mid = m["midpoint_px"][:-1]
    require(
        not m["invalid"].any()
        and np.isfinite(mid).all()
        and np.isfinite(old).all()
        and np.isfinite(err).all()
        and len(mid) == len(mv["flow_median"]) == len(c.pts) - 1,
        "exposure or interval failure",
    )
    save_arrays(
        root / (k + "_replay.npz"),
        pts=c.pts,
        grid=w["grid_hash"],
        ctrl=c.ctrl,
        rig=c.rig,
        delta=z["delta"],
        err=combined(err, ids, n),
        old_line=old,
        pair=np.c_[err[ids], err[n:]],
        mid=mid,
        flow=mv["flow_median"],
        support=mv["flow_n"],
        drift=mv["slow_drift"],
        solution=digest(out / folder / root.name / (k + ".npz")),
    )
    print(root.name, k, "recomputed", n, "profiles", len(mid), "intervals", flush=True)


def replay(tasks, spec, out, workers):
    from concurrent.futures import ThreadPoolExecutor
    from .ptz_inputs import read
    from .ptz_audit import save_json

    log = read(out / "iterations.json")
    folder = log[-1]["folder"]
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(replay_shot, w, k, spec, out, folder) for w in tasks.values() for k in w["shots"]]
        for fut in jobs:
            fut.result()
    save_json(
        out / "replay.json",
        dict(
            history=digest(out / "iterations.json"),
            files={
                name + "/" + k: digest(out / name / (k + "_replay.npz"))
                for name, w in tasks.items()
                for k in w["shots"]
            },
        ),
    )


def local_changes(a, base, joint):
    """Find previously well-aligned sections that moved together. Only compare unchanged rows."""
    n = int(base["primary"])
    paths = base["path"][:n]
    ok = ~(base["rebound"] | a["fixed"][:n])
    ii = np.flatnonzero(ok)
    if not len(ii):
        return []
    normal = a["normal"][:n]
    axis = np.argmax(abs(normal), axis=1)
    frame = base["frame"][:n].astype(np.int64)
    key = (frame * len(base["labels"]) + paths) * 2 + axis
    ix = ii[np.argsort(key[ii], kind="stable")]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(key[ix]))]
    sizes = np.diff(np.r_[starts, len(ix)])
    # A visual-review shortlist only. Avoid testing a single corner or a sparse mark.
    before = abs(base["err"][ix])
    after = abs(joint["err"][ix])
    worse = np.add.reduceat((after - before >= 1.0).astype(int), starts)
    candidate = (sizes >= 4) & (worse * 2 > sizes)
    uv = a["uv"][:n]
    rows = []
    for j in np.flatnonzero(candidate):
        group = slice(starts[j], starts[j] + sizes[j])
        med0 = np.median(before[group])
        med1 = np.median(after[group])
        if med0 > 3.0 or med1 - med0 < 2.0:
            continue
        indices = ix[group]
        first = indices[0]
        pid = paths[first]
        xy = uv[indices].mean(0)
        rows.append(
            dict(
                pts=base["pts"][frame[first]],
                layer=base["layers"][pid],
                path=pid,
                label=base["labels"][pid],
                axis="xy"[axis[first]],
                x=xy[0],
                y=xy[1],
                n=sizes[j],
                worse=worse[j],
                before=med0,
                after=med1,
                increase=med1 - med0,
            )
        )
    return rows


def series(tasks, targets, out, ref, qs, folder):
    """Compare the same corrected evidence at the registered, one-step and final camera states."""
    from ..session import ptz_parallax as pa
    from ..session.ptz_joint import MATERIAL
    from .ptz_geometry import residuals
    from .ptz_replay import arrays
    from .ptz_inputs import read

    manifest = read(out / "replay.json")
    require(manifest["history"] == digest(out / "iterations.json"), "stale joint replay")
    proposals = {n: {} for n in ("corrected", "cross", "joint")}
    cameras = {}
    identity = []
    local = []

    def reader(name, k):
        w = tasks[name]
        dest = out / name
        base = arrays(ref / name / (k + "_base.npz"))
        cross = arrays(ref / name / (k + "_cross.npz"))
        final = dest / (k + "_replay.npz")
        require(manifest["files"][name + "/" + k] == digest(final), "changed replay")
        joint = arrays(final)
        require(str(joint["solution"]) == digest(out / folder / name / (k + ".npz")), "wrong solution")
        refit = arrays(dest / (k + "_id.npz"))
        with np.load(dest / (k + "_packet.npz")) as z:
            ids = z["ids"]
            require(np.array_equal(base["err"], z["original"]), "changed original errors")
            corrected = dict(base, err=z["corrected"])
            n = len(base["err"])
            group = np.r_[ids, n : n + len(ids)]
            part = {h: z[h][group] for h in MATERIAL} if len(ids) else {}
            base["rebound"] = np.isin(np.arange(int(base["primary"])), ids)
            local.extend(
                dict(programme=name, shot=k, mount=w["shots"][k]["mount"], **r)
                for r in local_changes(z, base, joint)
            )
        result = dict(base=base, corrected=corrected, cross=cross, joint=joint)
        q = qs[name, k]
        for v, trial in result.items():
            require(
                np.array_equal(trial["pts"], q["pts"])
                and str(trial["grid"]) == w["grid_hash"]
                and len(trial["err"]) == n
                and np.isfinite(trial["err"]).all()
                and np.isfinite(trial["mid"]).all()
                and len(trial["mid"]) == len(trial["flow"]) == len(q["pts"]) - 1
                and np.array_equal(trial["support"] > 0, np.isfinite(trial["flow"])),
                "replay coverage",
            )
            if v == "base":
                continue
            if v == "corrected":
                proposals[v][name, k] = np.zeros_like(joint["delta"])
                cameras[name, k, v] = load_camera(w, k, seed_camera(w, k), "solution")
            else:
                proposals[v][name, k] = trial["delta"]
                cameras[name, k, v] = check_camera(w, k, q, trial)
        if len(ids):
            obj, scene = pa.context(w, targets)
            f = scene.shifted(obj, cross["delta"][len(q["units"]) :])
            e = residuals(f, part, cameras[name, k, "cross"])["err"]
            require(np.isfinite(e).all(), "one-step edge replay")
            cross["err"][ids] = np.hypot(*e.reshape(2, -1)) / np.sqrt(2.0)
        require(
            np.array_equal(ids, refit["idx"][refit["binding"] > 0]) if len(refit["idx"]) else not len(ids),
            "source identity mapping",
        )
        active = {i: j for j, i in enumerate(ids)}
        for j, i in enumerate(refit["idx"]):
            l, r = refit["edge"][j]
            rec = dict(
                programme=name,
                shot=k,
                mount=w["shots"][k]["mount"],
                pts=int(refit["pts"][j]),
                idx=i,
                profile=refit["profile_index"][j],
                x=refit["uv"][j, 0],
                y=refit["uv"][j, 1],
                width=refit["width"][j],
                left_x=l[0],
                left_y=l[1],
                right_x=r[0],
                right_y=r[1],
                line=base["labels"][refit["path"][j]],
                first=base["labels"][refit["pair"][j, 0]],
                second=base["labels"][refit["pair"][j, 1]],
                spot=int(refit["prior_spot"][j]),
                prior_reduced=int(refit["ring_ambiguous"][j]),
                binding=refit["binding"][j],
                evidence=(
                    "direction"
                    if refit["binding"][j] == 1
                    else (
                        "neighbours"
                        if refit["binding"][j] == 2
                        else "line" if refit["state"][j] == -1 else "ambiguous"
                    )
                ),
                mode=refit["mode"][j],
                separation=refit["separation"][j],
                support=refit["support"][j],
                available=refit["available"][j],
                margin=refit["margin"][j],
                **{v: abs(z["err"][i]) for v, z in result.items()},
            )
            if i in active:
                h = active[i]
                rec.update(
                    left_signed=joint["pair"][h, 0],
                    right_signed=joint["pair"][h, 1],
                    old_line_signed=joint["old_line"][h],
                )
            identity.append(rec)
        return result

    counts, scores = pp.replay_scores(tasks, targets, qs, proposals, out, reader=reader)
    csv_file(out / "identity.csv", identity)
    local.sort(key=lambda v: -v["increase"])
    csv_file(
        out / "regressions.csv",
        local,
        fields=[
            "programme",
            "shot",
            "mount",
            "pts",
            "layer",
            "path",
            "label",
            "axis",
            "x",
            "y",
            "n",
            "worse",
            "before",
            "after",
            "increase",
        ],
    )
    return counts, scores, proposals, cameras, identity, local


def rounds(tasks, spec, out, history):
    """Source-profile counts are fixed even when the model uses two edges."""
    from dataclasses import replace
    from ..session import ptz_parallax as pa
    from ..session.ptz_joint import NC

    records = []
    for name, w in tasks.items():
        obj, scene = pa.context(w, spec["targets"])
        archive = defaultdict(lambda: defaultdict(list))
        for k, s in w["shots"].items():
            with np.load(out / name / (k + "_packet.npz")) as packet:
                n = int(packet["primary"])
                ids = packet["ids"]
                count = len(packet["original"])
                paths = packet["path"][:n]
                reference = packet["corrected"][:n]
            masks = {
                t + ":outer": np.array([p["label"] == t + ":outer" for p in obj.f.paths.values()])[paths]
                for t in spec["targets"]
            }
            masks["advertisement"] = np.array([p["layer"] == "advertisement" for p in obj.f.paths.values()])[paths]
            # A rebound point is a different measurement and has its own group.
            for mask in masks.values():
                mask[ids] = False
            obs = pp.selected(out / name / "shape.csv", k, spec["targets"])
            cam = load_camera(w, k, seed_camera(w, k), "solution")
            for row in [None] + [z for z in history if z["accepted"]]:
                if row:
                    tag = row["iteration"]
                    with np.load(out / row["folder"] / name / (k + ".npz")) as z:
                        error = combined(z["err"], ids, count)[:n]
                        c = replace(cam, rig=z["rig"], ctrl=z["ctrl"])
                        f = scene.shifted(obj, z["delta"][NC:])
                else:
                    tag = 0
                    error, c, f = reference, cam, obj.f
                group = archive[tag]
                group["all", "profiles"].append(abs(error))
                for key, mask in masks.items():
                    if mask.any():
                        group[s["mount"], key].append(abs(error[mask]))
                if obs:
                    values = pp.discrepancy(pp.extrema(obs, f, c), f, c)
                    gap = defaultdict(list)
                    for r, x in zip(obs, values):
                        gap[r["pts"]].append(x[0])
                    both = [abs(v[1] - v[0]) for v in gap.values() if len(v) == 2]
                    if both:
                        group[s["mount"], "gap"].append(np.array(both))
        for iteration, group in archive.items():
            for (mt, part), blocks in group.items():
                x = np.concatenate(blocks)
                records.append(
                    dict(
                        programme=name,
                        iteration=iteration,
                        mount=mt,
                        part=part,
                        n=len(x),
                        median=np.median(x),
                        p95=np.percentile(x, 95),
                        over10=np.sum(x > 10),
                    )
                )
    csv_file(out / "rounds.csv", records)
    return records


def translation_test(tasks, targets, out, folder, cameras):
    """Hold PTZ, relative spacing and radii fixed. Reproject the original ring rows."""
    from ..session import ptz_parallax as pa
    from ..session.ptz_joint import MATERIAL, NC
    from .ptz_geometry import residuals

    shifts = [(0.0, 0.0)] + [(d, d) for d in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)]
    shifts.extend([(d, 0.0) for d in (-1.0, 1.0)] + [(0.0, d) for d in (-1.0, 1.0)])
    records = []
    for name, w in tasks.items():
        obj, scene = pa.context(w, targets)
        obj.f.core.motion_projection_threads = 3
        labels = np.array([p["label"] for p in obj.f.paths.values()])
        wanted = np.isin(labels, [t + ":" + h for t in targets for h in RADII if h != "center"])
        rollup = defaultdict(list)
        for k, s in w["shots"].items():
            with np.load(out / name / (k + "_packet.npz")) as a:
                mask = wanted[a["path"][: int(a["primary"])]]
                mask[a["ids"]] = False
                if not mask.any():
                    continue
                ii = np.flatnonzero(mask)
                part = {h: a[h][ii] for h in MATERIAL}
            with np.load(out / folder / name / (k + ".npz")) as z:
                station = z["station"][ii]
                delta = z["delta"][NC:]
            c = cameras[name, k, "joint"]
            by_path = {p: np.flatnonzero(part["path"] == p) for p in np.unique(part["path"])}
            for dx, dy in shifts:
                change = delta.copy()
                change[: 5 * len(targets)].reshape(-1, 5)[:, :2] += (dx, dy)
                f = scene.shifted(obj, change)
                e = residuals(f, part, c, init=station)["err"]
                require(np.isfinite(e).all(), "invalid ring displacement")
                for p, ix in by_path.items():
                    rollup[s["mount"], labels[p], dx, dy].append(abs(e[ix]))
        for (mt, part, dx, dy), blocks in rollup.items():
            value = np.concatenate(blocks)
            records.append(
                dict(
                    programme=name,
                    mount=mt,
                    part=part,
                    dx_cm=dx,
                    dy_cm=dy,
                    n=len(value),
                    median=np.median(value),
                    p95=np.percentile(value, 95),
                    over10=np.sum(value > 10),
                )
            )
    csv_file(out / "common_shift.csv", records)


def export_candidate(tasks, spec, out, proposals, cameras, *, history=None):
    from ..session import ptz_parallax as pa
    from ..session.ptz_joint import NC
    from .ptz_inputs import read
    from .ptz_audit import save_json

    changes = [v[NC:] for v in proposals["joint"].values()]
    shift = changes[0]
    require(all(np.array_equal(shift, d) for d in changes), "more than one playing surface")
    obj, scene = pa.context(next(iter(tasks.values())), spec["targets"])
    scene_values = scene.values + scene.directions @ shift
    bundle = dict(scene_values=scene_values, delta_cm=shift, targets=spec["targets"])
    extra = {}
    if scene.faceoff:
        extra = dict(faceoff=scene.faceoff, faceoff_cm=(shift[-10:-7] if scene.circles else shift[-3:]).tolist())
        if scene.circles:
            extra.update(circle_labels=list(scene.circles),circle_cm=shift[-7:].tolist())
        bundle.update(extra)
    index = {}
    for name, w in tasks.items():
        items = {}
        rigs = {}
        for k, s in w["shots"].items():
            c = cameras[name, k, "joint"]
            require(
                np.array_equal(rigs.setdefault(s["mount"], c.rig), c.rig), "camera changed within installation"
            )
            prefix = name + "_" + k + "_"
            for h in ("pts", "time", "rig", "ctrl", "first", "dt"):
                bundle[prefix + h] = getattr(c, h)
            items[k] = dict(prefix=prefix, mount=s["mount"], exposures=len(c.pts), intervals=len(c.pts) - 1)
        index[name] = dict(shots=items, tb=w["tb"], grid_sha256=w["grid_hash"], source_sha256=w["source_sha256"])
    save_arrays(out / "candidate.npz", **bundle)
    save_json(
        out / "candidate.json",
        dict(
            schema="rinkspace.ptz-joint-candidate/1",
            status="diagnostic_only",
            parameters="candidate.npz",
            sha256=digest(out / "candidate.npz"),
            programmes=index,
            held_out=0,
            geometry_source=obj.w["geometry"]["snapshot"],
            targets=spec["targets"],
            field_change_cm=shift.tolist(),
            **extra,
            history=history or read(out / "iterations.json")[-1]["folder"],
        ),
    )


def report(tasks, spec, out, ref, views):
    from .ptz_inputs import read
    from .ptz_audit import save_json
    from ..session import ptz_parallax as pa

    log = read(out / "iterations.json")
    qs, _, files = pa.system(tasks, spec["targets"], ref)
    require(files == read(ref / "normals.json"), "different comparison")
    counts, replay, proposals, cameras, checks, local = series(
        tasks, spec["targets"], out, ref, qs, log[-1]["folder"]
    )
    export_candidate(tasks, spec, out, proposals, cameras)
    pp.screen(tasks, spec, qs, proposals, out, cameras=cameras)
    scores = pp.view_scores(out)
    progression = rounds(tasks, spec, out, log)
    translation_test(tasks, spec["targets"], out, log[-1]["folder"], cameras)
    stats = {h: sum(v[h] for v in counts) for h in ("primary", "archive", "exposures", "intervals")}
    shapes = [r for name in tasks for r in pp.rows(out / name / "shape.csv")]
    stats.update(sampled=len(shapes), accepted=sum(int(r["accepted"]) for r in shapes), held_out=0)
    selected = [r for r in checks if r["binding"]]
    prior = [r for r in checks if r["spot"]]
    valid = sum(
        int(r["n"])
        for r in replay
        if r["variant"] == "joint" and r["shot"] == "all" and r["mount"] == "all" and r["part"] == "flow"
    )
    meta = dict(
        scanned=len(checks),
        confirmed=len(selected),
        directional=sum(int(r["binding"] == 1) for r in checks),
        line=sum(r["evidence"] == "line" for r in checks),
        ambiguous=sum(r["evidence"] == "ambiguous" for r in checks),
        central=len(prior),
        central_kept=sum(int(not r["binding"]) for r in prior),
        verified_intervals=valid,
    )
    save_json(
        out / "result.json",
        dict(
            counts=stats,
            identity=meta,
            iterations=len([r for r in log if r["accepted"]]),
            stop=log[-1]["stop"],
            source="inputs.json",
            parameters="candidate.json",
            candidate="joint",
            local_groups=len(local),
        ),
    )
    focus = {}
    for row in local:
        focus.setdefault((row["programme"], row["mount"], row["layer"]), row)
    examples = list(focus.values())
    shots = pp.gallery(tasks, spec["targets"], qs, proposals, out, views, cameras=cameras, focus=examples)
    section = review_table(tasks, meta, checks, progression, log, local, examples, shots)
    pp.html(out, spec, tasks, stats, scores, replay, shots, multi=section)


def review_table(tasks, meta, checks, progression, log, local, examples, shots):
    from html import escape

    table = []
    for name in tasks:
        v = [r for r in checks if r["programme"] == name and r["binding"]]
        if v:
            before, after, final = [np.median([r[key] for r in v]) for key in ("base", "corrected", "joint")]
            table.append(
                f"<tr><td>{escape(name)}</td><td>{len(v):,}</td><td>{before:.2f}</td>"
                f"<td>{after:.2f}</td><td>{final:.2f}</td></tr>"
            )
    sequence = []
    for row in [None] + [r for r in log if r["accepted"]]:
        number = row["iteration"] if row else 0
        dev = [v for v in progression if v["iteration"] == number and v["part"] == "profiles"]
        value = row["cost"] if row else log[0]["start"]
        numbers = "".join(f'<td>{r["p95"]:.3f}</td>' for r in dev)
        sequence.append(f"<tr><td>{number}</td><td>{value:,.0f}</td>{numbers}</tr>")
    labels = "".join("<th>" + escape(n) + "</th>" for n in tasks)
    chosen = {(p["programme"], p["pts"]): p for p in shots}
    regressions = []
    for r in examples:
        p = chosen[r["programme"], r["pts"]]
        regressions.append(f"""<tr><td>{escape(p["programme"])}</td><td>
<button data-revisit="{p['key']}">{escape(p['shot'])}　{p['time']}</button></td>
<td>{escape(r['label'])}</td><td>{r['axis']}</td><td>{r['x']:.0f}, {r['y']:.0f}</td>
<td>{r['n']}</td><td>{r['before']:.2f}</td><td>{r['after']:.2f}</td></tr>""")
    return f"""<h2>冰线与靶圈　·　同源剖面误差中位数</h2>
<p>复查 {meta['scanned']:,} 条候选剖面。相邻剖面的边界走向直接支持 {meta['directional']:,} 条，
同帧相邻读数补充支持 {meta['confirmed']-meta['directional']:,} 条。
{meta['line']:,} 条支持原冰线，另有 {meta['ambiguous']:,} 条证据不足，均沿用原绑定。
原有 {meta['central']:,} 条穿心疑点中 {meta['central_kept']} 条保留原绑定。</p>
<div class="scroll"><table><thead><tr><th>节目</th><th>改绑数</th><th>原中点</th><th>只改材料</th><th>多轮联合</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<p>中点与两侧边界是不同测量。只改材料使用原参数，和多轮联合按完全相同的两侧边界比较。</p>
<details><summary>每轮目标值与本版读数 P95　·　像素</summary><div class="scroll"><table>
<thead><tr><th>轮次</th><th>目标值</th>{labels}</tr></thead><tbody>{''.join(sequence)}</tbody></table></div>
<p>第 0 轮只修正材料。代价包含几何、观测和运动先验。原始误差、二次检查与弱证据保留在下方表格文件中。</p></details>
<h2>局部退步复核　·　像素</h2>
<p>全片筛出 {len(local):,} 组。只查没有改绑的非固定读点。同帧同路径按原法向主轴分组，每组至少 4 点，原绝对误差中位数最多 3 像素，
联合后中位数增加至少 2 像素且过半数读点至少增加 1 像素。按节目、机位和材料大类展示增幅最大的一组。点击时间回看，按 0 看原片、1 看原绑定、4 看联合。</p>
<div class="scroll"><table><thead><tr><th>节目</th><th>原片</th><th>材料</th><th>主轴</th><th>平均位置 x, y</th><th>点数</th><th>原绑定</th><th>联合</th></tr></thead>
<tbody>{''.join(regressions)}</tbody></table></div>"""
