"""Fixed-field refinement of an installation with native centre and separation constraints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

from . import ptz_balance as bs, ptz_joint as pj, ptz_bundle as ba, ptz_parallax as pa
from .ptz_experiment import eliminate, save_arrays
from ..review import ptz_parallax as pp, ptz_balance as pb
from ..review.ptz_inputs import require, digest, read
from ..review.ptz_replay import arrays
from ..review.ptz_audit import save_json
from ..review.ptz_report import csv_file


def restore(w, k, spec, src, parent, readout):
    pg = w["scope"]["programme_id"]
    p = pj.Piece(w, k, src / pg, spec, 0.0)
    b = p.b
    rig = b.c.rig.copy()
    rig[37] = readout
    b.c = replace(b.c, rig=rig)
    raw = arrays(parent / pg / (k + "_border.npz"))
    require(np.array_equal(raw["clock"], b.c.pts) and str(raw["grid"]) == w["grid_hash"], "vertical evidence")
    bs.extend(b, bs.edge_rows(raw, 3.0))
    p.resume(parent / "limit")
    p.set_scene(p.delta)
    c = p.camera(p.controls, p.delta)
    bs.motion_refresh(b, c, p.controls)
    return p, c, raw


def paired(obs):
    by_frame = {}
    for j, r in enumerate(obs):
        b = by_frame.setdefault((r["shot"], int(r["pts"])), {})
        require(r["label"] not in b, "duplicate centre")
        b[r["label"]] = j
    return np.array([list(b.values()) for b in by_frame.values() if len(b) == 2], int).reshape(-1, 2)


def local_jacobian(b, c, state, frame, fun, *, controls_only=False, include_readout=False):
    """Differentiate all local knots of a native exposure, including both rolling shutter extremes."""
    nv = c.ctrl.size
    head = 0 if controls_only else pj.NC
    e = fun(c)
    require(e.ndim == 1 and e.size == len(frame) and np.isfinite(e).all(), "image residual")
    if not len(e):
        return e, sparse.csr_matrix((0, nv + head))
    # The grouped measurements may span different rows, including opposite contour tips.
    span = 0.5 * abs(c.rig[37]) + 1.0e-4
    t = c.time[frame] - c.first
    first = np.floor((t - span) / c.dt).astype(int) - 1
    last = np.floor((t + span) / c.dt).astype(int) + 2
    require(first.min() >= 0 and last.max() < len(c.ctrl), "rolling exposure support")
    period = int((last - first).max() + 1)
    eps = 1.0e-4
    row, col, val = [], [], []
    for j in range(period):
        idx = first + (j - first) % period
        take = np.flatnonzero(idx <= last)
        for h in range(3):
            ctrl = c.ctrl.copy()
            ctrl[j::period, h] += eps / b.mag[j::period, h]
            row.append(take)
            col.append(idx[take] * 3 + h)
            val.append(((fun(replace(c, ctrl=ctrl)) - e) / eps)[take])
    for h in range(head):
        if pa.CAMERA[h] == "readout" and not include_readout:
            continue
        d = state.copy()
        d[h] += eps
        rig = ba.mount(b.c.rig, b.units * d)
        row.append(np.arange(len(e)))
        col.append(np.full(len(e), nv + h))
        val.append((fun(replace(c, rig=rig)) - e) / eps)
    J = sparse.csr_matrix(
        (np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(len(e), nv + head)
    )
    J.eliminate_zeros()
    return e, J


def ring_rows(p, c):
    f = p.b.f
    obs = p.obs
    if not obs:
        return np.empty((0, 2)), sparse.csr_matrix((0, c.ctrl.size + pj.NC)), paired(obs)
    cache = pp.extrema(obs, f, c)
    uv, jac = local_jacobian(
        p.b, c, p.delta[: pj.NC], np.repeat(cache[0], 2), lambda cam: pp.discrepancy(cache, f, cam)[:, :2].ravel()
    )
    return uv.reshape(-1, 2), jac, paired(obs)


def full_system(p, c):
    sc = p.set_scene(p.delta)
    # Use the same generated geometry in the native normal and nonlinear replay.
    (H, g), cost = p.b.linearize(p.controls, c.rig, p.delta[: pj.NC], scene=sc, reduce=False)
    n = c.ctrl.size + pj.NC
    return H[:n, :n].tocsr(), g[:n], cost


def region_rows(p, c):
    """Separate image regions for the displacement prior, retaining every row in the data normal."""
    b = p.b
    n = b.n_current
    with np.load(p.root / (p.k + "_packet.npz")) as z:
        good = ~b.a["fixed"][:n]
        good[z["ids"]] = False
        initial = z["corrected"][:n]
    a = b.a
    axis = np.argmax(abs(a["normal"][:n]), axis=1)
    frame = a["frame"][:n].astype(np.int64)
    path = a["path"][:n]
    # The same image region as in local_changes; sample both ends and the middle for its motion.
    code = (frame * len(b.f.keys) + path) * 2 + axis
    idx = np.flatnonzero(good)
    idx = idx[np.argsort(code[idx], kind="stable")]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(code[idx]))] if len(idx) else np.empty(0, int)
    sizes = np.diff(np.r_[starts, len(idx)])
    j = np.flatnonzero(sizes >= 4)
    ix = idx[starts[j, None] + (sizes[j, None] * np.array([0.15, 0.5, 0.85])).astype(int)]
    layer = np.array(p.layers)[path[ix[:, 0]]]
    xyz = np.empty((ix.size, 3))
    take = ix.ravel()
    for pid in np.unique(path[take]):
        use = path[take] == pid
        xyz[use] = b.f.exact(b.f.keys[pid], b.station[take[use]])

    def fun(cam):
        proj = cam.project(b.f.core, frame[take], xyz)
        require(not proj["status"].any(), "invalid region projection")
        return np.einsum("ij,ij->i", a["uv"][take] - proj["uv"], b.normal[take])

    e, D = local_jacobian(b, c, p.delta[: pj.NC], frame[take], fun)
    return e, D, layer, axis[ix[:, 0]], initial[ix]


def pair_support(frames):
    """Short appearances get less influence on the joint term. Retain all individual contours."""
    frames = np.asarray(frames, dtype=np.int64)
    require(len(frames) == len(np.unique(frames)), "duplicate pair exposure")
    ordered = np.sort(frames)
    n = np.searchsorted(ordered, frames + 3, side="right") - np.searchsorted(ordered, frames - 3)
    return np.minimum(1.0, n / 4.0) ** 2


def ring_system(xy, B, pairs, frames):
    """Constrain both common offset and separation using the same two physical contours."""
    cx = B[::2]
    lo, hi = pairs.T
    centre = (cx[lo] + cx[hi]) * 0.5
    gap = cx[lo] - cx[hi]
    support = pair_support(frames)
    gain = 192.0 * min(1.0, 8.0 / max(1, len(pairs)))
    strength = 400.0 * min(1.0, len(pairs) / 11.0)
    C = centre.T.multiply(gain * support)
    G = gap.T.multiply(strength * support)
    w = np.broadcast_to([16.0, 256.0], xy.shape).ravel()
    J = B.T.multiply(w)
    H = J @ B + C @ centre + G @ gap
    g = J @ xy.ravel() + C @ xy[pairs, 0].mean(1) + G @ (xy[lo, 0] - xy[hi, 0])
    return H, g


def reduce_shot(p, c, raw, stripes):
    """A single bounded, damped step about the balanced solution, in original scaled coordinates."""
    H, g, cost = full_system(p, c)
    H = H * 1.35
    xy, B, ix = ring_rows(p, c)
    frames = np.array([int(p.obs[j]["i"]) for j in ix[:, 0]], int)
    Q, u = ring_system(xy, B, ix, frames)
    H += Q
    g += u
    # Estimate motion at constant observed row, in the same camera chart as the original samples.
    z, E = local_jacobian(
        p.b, c, p.delta[: pj.NC], raw["frame"][raw["accepted"]], lambda cam: pb.edge_error(p.b.f, cam, raw, raw)
    )
    # Protect large remaining conflicts with a partial return towards the measured border.
    tail = 56.0 * np.clip((abs(z) - 5.0) / 4.0, 0.0, 1.0) ** 2
    stable = 240.0 * np.clip(1.0 - abs(z) / 3.0, 0.0, 1.0)
    H += E.T.multiply(14.0 + tail + stable) @ E
    g += E.T @ ((14.0 * 0.8 + 0.35 * tail) * z)
    e, D, layer, axis, initial = region_rows(p, c)
    # One budget per region. The largest trust penalty is on stable horizontal print support.
    w = np.where((layer == "advertisement") & (axis == 0), 288.0, np.where(layer == "ice", 52.0, 15.0))
    w[layer == "board"] = 64.0
    w *= np.where(np.median(abs(initial), axis=1) <= 3.0, 1.0, 0.12)
    A = D.T.multiply(np.repeat(w / 3.0, 3))
    H += A @ D
    g += A @ (0.4 * np.clip(e, -5.0, 5.0))
    # Avoid carrying a large coherent ice offset through an apparent improvement in ring centres.
    # Use a gradual onset at 4..6 px and cap the pull of any one original reading.
    bias = np.median(abs(e.reshape(-1, 3)), axis=1)
    active = (layer == "ice") * np.clip((bias - 4.0) / 2.0, 0.0, 1.0)
    ice = D.T.multiply(np.repeat(8.0 * active, 3))
    H += ice @ D
    g += ice @ (0.7 * np.clip(e, -8.0, 8.0))
    # The native stripe is one extra directional constraint. Cap correlated readings per exposure.
    lines = 0
    if stripes.is_file():
        offset, X, where = stripe_rows(p, c, arrays(stripes))
        lines = len(offset)
        mass = 128.0 / np.maximum(2, np.bincount(where)[where])
        T = X.T.multiply(mass)
        H += T @ X
        g += T @ offset
    # Regularise only the change in fitted motion. The actual camera can still pan or zoom.
    first_flow = 3 * c.ctrl.size - 9
    flow = p.b.L[first_flow:]
    diff = ba.difference(len(c.ctrl))
    H += sparse.block_diag(
        (800.0 * (diff.T @ diff) + 4.0 * (flow.T @ flow), sparse.csr_matrix((pj.NC, pj.NC))), format="csr"
    )
    g[: c.ctrl.size] += 4.0 * (flow.T @ (flow @ p.controls + p.b.offset[first_flow:]))
    info = dict(
        rows=len(p.b.station),
        cost=cost,
        circles=len(xy),
        pairs=len(ix),
        verticals=len(z),
        regions=len(initial),
        lines=lines,
    )
    return eliminate(H, g, c.ctrl.size), info


def shared_step(blocks):
    """One rig update per programme installation. The shared measured readout is fixed."""
    use = np.array(pa.CAMERA) != "readout"
    require(blocks, "missing installation")
    H = sum(v["H"] for v in blocks) + 6000.0 * np.eye(pj.NC)
    gradient = sum(v["g"] for v in blocks)
    R = np.linalg.cholesky(H[use][:, use]).T
    sol = lsq_linear(R, np.linalg.solve(R.T, -gradient[use]), bounds=(-0.5, 0.5), method="bvls")
    require(sol.success and np.isfinite(sol.x).all(), "camera update")
    head = np.zeros(pj.NC)
    head[use] = sol.x
    return head


def solve(tasks, groups, tie, spec, src, parent, out):
    from shutil import copyfile

    readout = read(parent / "readout.json")
    folder = out / "fit"
    folder.mkdir(exist_ok=True)
    log = []
    for key in dict.fromkeys(groups.values()):
        pg, head = key
        work = [k for g, k in groups if groups[g, k] == key]
        target = folder / pg
        target.mkdir(exist_ok=True)
        if head not in tie:
            for k in work:
                copyfile(parent / "limit" / pg / (k + ".npz"), target / (k + ".npz"))
            continue
        require(head in readout, "unmeasured common readout")
        pieces = {}
        for k in work:
            p, c, a = restore(tasks[pg], k, spec, src, parent, readout[head])
            q, info = reduce_shot(p, c, a, out / pg / (k + "_line_x.npz"))
            pieces[k] = (p, q, info)
            print("source normal", pg, k, info, flush=True)
        first = next(iter(pieces.values()))[0]
        require(
            all(
                np.array_equal(p.b.c.rig, first.b.c.rig) and np.array_equal(p.delta, first.delta)
                for p, q, i in pieces.values()
            ),
            "installation chart",
        )
        update = shared_step([q for _, q, _ in pieces.values()])
        for k, (p, q, info) in pieces.items():
            move = q["conditional"] @ np.r_[1.0, update]
            d = np.zeros_like(p.delta)
            d[: pj.NC] = update
            trial = p.trial(d, move, 1.0)
            require(np.isfinite(trial["data"]), "invalid cost")
            p.accept(trial, folder)
            log.append(
                dict(
                    programme=pg,
                    shot=k,
                    **info,
                    trial=trial["data"],
                    max_control=float(abs(move).max()),
                    step=update.tolist(),
                )
            )
            print("evaluated", pg, k, trial["data"], flush=True)
    save_json(out / "fit.json", dict(normal=log, files=files(groups, folder)))


def files(groups, folder):
    return {pg + "/" + k: digest(folder / pg / (k + ".npz")) for pg, k in groups}


def parent_inputs(tasks, groups, tie, ref, src, parent):
    result = read(parent / "result.json")
    require(result["folders"]["joint"] == "limit" and tie, "completed balance fit with a shared head required")
    for h in ("inputs.json", "replay.json", "evidence.json", "regressions.csv", "readout.json", "candidate.json"):
        require(result["hashes"][h] == digest(parent / h), "changed input " + h)
    require(read(parent / "inputs.json") == bs.binding(tasks, ref, src), "inconsistent parent")
    require(
        bs.input_assets(tasks, groups, tie, parent) == read(parent / "evidence.json"),
        "changed vertical measurements",
    )
    prev = read(parent / "replay.json")["files"]
    for pg, k in groups:
        path = parent / pg / (k + "_replay_joint.npz")
        require(prev[path.relative_to(parent).as_posix()] == digest(path), "previous replay changed")
        with np.load(path) as z:
            require(str(z["solution"]) == digest(parent / "limit" / pg / (k + ".npz")), "previous camera changed")
    return dict(
        schema="rinkspace.ptz-shift/4",
        parent=digest(parent / "result.json"),
        earlier=digest(src / "regressions.csv"),
        references=read(ref / "parallax.json"),
    )


def run(args):
    from argparse import Namespace
    from concurrent.futures import ThreadPoolExecutor
    from ..storage import AssetStore
    from ..review import ptz_shift as review

    data = AssetStore(Path.cwd()).data.resolve()
    out = (data / args.out).resolve()
    parent = (data / args.shift_from).resolve()
    old = Namespace(**{**vars(args), "out": args.balance_from, "resume": True, "stage": "compare"})
    tasks, groups, tie, spec, ref, src = pj.prepare(old)
    require(
        parent.is_relative_to(data)
        and out != data
        and out.is_relative_to(data)
        and all(
            not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (parent, src, ref, *[w["out"] for w in tasks.values()])
        ),
        "separate shift output",
    )
    binding = parent_inputs(tasks, groups, tie, ref, src, parent)
    marker = out / "inputs.json"
    if out.exists() and any(out.iterdir()):
        require(args.resume and marker.exists() and read(marker) == binding, "changed inputs or missing --resume")
    else:
        require(args.stage in ("all", "normals"), "reread native contours first")
        out.mkdir(parents=True, exist_ok=True)
        for pg in tasks:
            require((out / pg).resolve().parent == out, "programme folder")
            (out / pg).mkdir(exist_ok=True)
        save_json(marker, binding)
    side = [(pg, k) for (pg, k), (_, head) in groups.items() if head in tie]

    def source_files():
        paths = [out / "contours.csv"]
        for pg, k in side:
            line_file = out / pg / (k + "_line_x.npz")
            if line_file.is_file():
                paths.append(line_file)
            if pp.selected(src / pg / "shape.csv", k, spec["targets"] + spec["controls"]):
                paths.append(out / pg / (k + "_contours.npz"))
        return {p.relative_to(out).as_posix(): digest(p) for p in paths}

    if args.stage in ("all", "normals") and not (out / "evidence.json").exists():
        with ThreadPoolExecutor(min(2, args.workers)) as pool:
            jobs = [pool.submit(review.repeat_shapes, tasks[pg], k, src, out, spec) for pg, k in side]
            contours = [r for job in jobs for r in job.result()]
        require(contours, "no matched lateral contours")
        csv_file(out / "contours.csv", contours)
        review.capture_lines(tasks, side, src, parent, out)
        save_json(out / "evidence.json", source_files())
        print("reread", len(contours), "circles", flush=True)
    require(read(out / "evidence.json") == source_files(), "changed native contours")
    if args.stage == "normals":
        return 0
    if args.stage in ("all", "fit") and not (out / "fit.json").exists():
        solve(tasks, groups, tie, spec, src, parent, out)
    require(read(out / "fit.json")["files"] == files(groups, out / "fit"), "changed or incomplete fit")
    if args.stage == "fit":
        return 0
    if args.stage in ("all", "replay"):
        readout = read(parent / "readout.json")
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [
                pool.submit(
                    pb.evaluation,
                    tasks[pg],
                    k,
                    spec,
                    src,
                    out,
                    {"joint": "fit"},
                    readout.get(h),
                    h in tie,
                    evidence=parent,
                )
                for (pg, k), (_, h) in groups.items()
            ]
            replay = {p: d for job in jobs for p, d in job.result().items()}
        save_json(out / "replay.json", dict(fit=digest(out / "fit.json"), files=replay))
    if args.stage in ("all", "compare"):
        review.report(tasks, groups, tie, spec, ref, src, parent, out, args.view, args.workers)
    return 0


def stripe_rows(p, c, z):
    """Same native stripe centre as the source check. Condition on its measured image row."""
    from ..review.ptz_shift import horizontal_offset

    b = p.b
    index = z["index"]
    require(
        np.array_equal(c.pts[b.a["frame"][index]], z["pts"])
        and np.array_equal(b.a["uv"][index], z["original"])
        and np.array_equal(b.a["path"][index], z["path"]),
        "stripe membership",
    )
    active = z["used"] & np.isfinite(z["prior"])
    ix = index[active]
    a = {h: b.a[h][ix] for h in ("path", "station", "radius", "frame")}
    uv = z["uv"][active]
    frame = a["frame"]

    def fun(cam):
        return horizontal_offset(b.f, cam, a, uv)

    r, D = local_jacobian(b, c, p.delta[: pj.NC], frame, fun)
    require(np.allclose(r, z["prior"][active], atol=1.0e-6), "prior stripe replay")
    return r, D, frame
