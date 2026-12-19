"""Multi-round physical field and PTZ refinement on complete registered programmes."""

from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import ptz_bundle as ba
from . import ptz_parallax as pa
from .ptz_experiment import save_arrays
from ..review import ptz_joint as ji
from ..review import ptz_parallax as pp
from ..review.ptz_geometry import field, residuals
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_audit import save_json

NC = len(pa.CAMERA)
# The same order is used in the packet, the derivative columns and the audit.
MATERIAL = ("frame", "path", "uv", "normal", "fixed", "weight", "station", "radius", "keep", "row")


def rebind(a, ids, edges, paths, seed):
    """Replace one mistaken midline factor by two measured half-contrast edges.

    The input row and its new partner reconstruct the exact original midpoint.
    Retain the squared weight budget of the single source measurement.
    """
    if not len(ids):
        return a
    require(len(np.unique(ids)) == len(ids) and not a["fixed"][ids].any(), "duplicate or fixed stripe")
    require(np.allclose(edges.mean(1), a["uv"][ids], rtol=0, atol=1.0e-5), "moved profile centre")
    n = len(a["row"])
    ii = np.column_stack((ids, n + np.arange(len(ids))))
    result = {h: np.concatenate([a[h], a[h][ids]]) for h in MATERIAL}
    result["row"] = np.arange(n + len(ids))
    result["uv"][ii] = edges
    result["path"][ii] = paths
    result["station"][ii] = seed
    result["radius"][ii] = 0.05
    result["weight"][ii] = a["weight"][ids, None] / np.sqrt(2.0)
    require((result["weight"] > 0.0).all() and result["keep"].all(), "dropped source")
    return result


def packet(w, k, root):
    b, x, err = pa.recover(w, k)
    path = root / (k + "_id.npz")
    match = arrays(path)
    require(
        str(match["grid"]) == w["grid_hash"] and str(match["input_sha256"]) == digest(root / (k + "_strips.npz")),
        "stale evidence",
    )
    use = match["binding"] > 0 if len(match["idx"]) else np.empty(0, bool)
    ids = match["idx"][use]
    n = len(err)
    a = {h: b.a[h] for h in MATERIAL}
    if len(ids):
        require(
            np.array_equal(a["frame"][ids], match["frame"][use])
            and np.array_equal(a["path"][ids], match["path"][use])
            and (ids < b.n_current).all(),
            "profile row mapping",
        )
        a = rebind(a, ids, match["edge"][use], match["pair"][use], match["seed"][use])
    station = np.r_[b.station, a["station"][n:]]
    normal = np.vstack((b.normal, a["normal"][n:]))
    corrected = err.copy()
    edges = np.empty((0, 2))
    if len(ids):
        local = np.r_[ids, n : n + len(ids)]
        part = {h: v[local] for h, v in a.items()}
        r = residuals(b.f, part, b.camera(x, b.c.rig))
        require(np.isfinite(r["err"]).all(), "invalid revised profile")
        station[local] = r["s"]
        normal[local] = r["normal"]
        edges = r["err"].reshape(2, -1).T
        # For statistics count each profile once. Its fitting terms remain separate.
        corrected[ids] = np.sqrt(np.mean(edges**2, axis=1))
    save_arrays(
        root / (k + "_packet.npz"),
        **a,
        initial_s=station,
        initial_normal=normal,
        original=err,
        corrected=corrected,
        ids=ids,
        edges=edges,
        x=x,
        rig=b.c.rig,
        primary=b.n_current,
        grid=w["grid_hash"],
        identity=digest(path),
        ground_rows=b.ground_rows,
        ground_matrix=b.ground_matrix,
    )
    print(root.name, k, "source profiles", n, "reassigned", len(ids), flush=True)


def restore(w, k, root):
    path = root / (k + "_packet.npz")
    raw = arrays(path)
    require(
        str(raw["grid"]) == w["grid_hash"] and str(raw["identity"]) == digest(root / (k + "_id.npz")),
        "packet binding",
    )
    b = ba.BundleShot(w, k)
    require(b.n_current == int(raw["primary"]), "primary row change")
    if "registered" in w:
        b.f, _ = ba.registered_field(b.f, field(w["registered"][k]))
    b.c = replace(b.c, rig=raw["rig"])
    b.units = ba.lateral_scales(w["metres"])
    b.ground_rows = raw["ground_rows"]
    b.ground_matrix = raw["ground_matrix"]
    b.a = {h: raw[h] for h in MATERIAL}
    b.station, b.normal = raw["initial_s"], raw["initial_normal"]
    return b, raw["x"]


def shape_cost(obs, f, c, pair_scale=1.0):
    """Cauchy loss and same-exposure contrast matching the profiled normal equations."""
    if not obs:
        return 0.0
    raw = pp.discrepancy(pp.extrema(obs, f, c), f, c)
    _, idx, n = np.unique([r["label"] for r in obs], return_inverse=True, return_counts=True)
    mass = np.minimum(1.0, 20.0 / n[idx])
    sigma = np.array([5.0, 1.5, 8.0, 2.0])
    cost = 8.0 * np.sum(mass[:, None] * np.log1p((raw / (4.0 * sigma)) ** 2))
    pairs = {}
    for row, e in zip(obs, raw):
        pairs.setdefault((row["shot"], int(row["pts"])), []).append(e[:2])
    diff = [(v[0] - v[1]) / [5.0, 2.0] for v in pairs.values() if len(v) == 2]
    if diff:
        cost += pair_scale * min(1.0, 20.0 / len(diff)) * np.sum(np.square(diff))
    return float(cost)


def penalty(state, groups, prior):
    a = {groups[k]: d[:NC] for k, d in state.items()}
    shared = next(iter(state.values()))[NC:]
    n = len(shared) // 6
    sigma = np.r_[np.tile([2.0, 2.0, 1.5, 1.5, 1.5], n), np.full(n, 3.0)]
    return 0.5 * prior * sum(d @ d for d in a.values()) + 120.0 * np.sum((shared / sigma) ** 2)


class Piece:
    """One native exposure sequence. Use a cumulative chart for both the head and the shared field."""

    def __init__(self, w, k, root, spec, factor):
        b, x = restore(w, k, root)
        self.b = b
        b.f.core.motion_projection_threads = 3
        self.ref = b.f
        self.scene = pa.ring_directions(b, spec["targets"])
        self.controls = x
        self.delta = np.zeros(NC + self.scene.directions.shape[1])
        self.obs = pp.selected(root / "shape.csv", k, spec["targets"])
        self.factor = factor
        self.pair_scale = 1.0
        self.k = k
        self.labels = [p["label"] for p in b.f.paths.values()]
        self.layers = [p["layer"] for p in b.f.paths.values()]
        self.root = root
        self.targets = spec["targets"]

    def set_scene(self, d):
        b = self.b
        scene = self.scene
        z = scene.values + scene.directions @ d[NC:]
        b.f = self.ref
        b.f = scene.shifted(b, d[NC:])
        b.layout = z[6:161]
        return replace(scene, values=z)

    def camera(self, x, d):
        b = self.b
        rig = ba.mount(b.c.rig, b.units * d[:NC])
        require(abs(rig[37]) < 0.019, "readout")
        return b.camera(x, rig)

    def linearize(self):
        b = self.b
        sc = self.set_scene(self.delta)
        c = self.camera(self.controls, self.delta)
        q, gpu = b.linearize(self.controls, c.rig, self.delta[:NC], scene=sc)
        q.update(
            pts=c.pts,
            rig=c.rig,
            mag=b.mag,
            targets=self.targets,
            units=b.units,
            cost=gpu,
            origin_rig=b.c.rig,
            head=self.delta[:NC],
        )
        extra = None
        if self.obs:
            H, g, P, r = pp.profile_normal(self.obs, sc, b, c, q)
            extra = self.factor * (H + 2 * self.pair_scale * P), self.factor * (g + 2 * self.pair_scale * r)
        return q, extra, gpu, self.factor * shape_cost(self.obs, b.f, c, self.pair_scale)

    def trial(self, step, move, scale):
        b = self.b
        state = self.delta + step * scale
        x = self.controls + move * scale
        self.set_scene(state)
        c = self.camera(x, state)
        total, r = b.evaluate(x, c.rig)
        return dict(
            data=total,
            shape=self.factor * shape_cost(self.obs, b.f, c, self.pair_scale),
            delta=state,
            x=x,
            normal=r["normal"],
            station=r["s"],
            err=r["err"],
        )

    def accept(self, r, folder, *, evidence=None):
        self.delta = r["delta"]
        self.controls = r["x"]
        b = self.b
        b.normal, b.station = r["normal"], r["station"]
        target = folder / self.root.name
        target.mkdir(exist_ok=True)
        c = self.camera(self.controls, self.delta)
        save_arrays(
            target / (self.k + ".npz"),
            pts=c.pts,
            ctrl=c.ctrl,
            rig=c.rig,
            x=self.controls,
            delta=self.delta,
            grid=b.w["grid_hash"],
            station=b.station,
            normal=b.normal,
            err=r["err"],
            primary=b.n_current,
            data=r["data"],
            shape=r["shape"],
            **(evidence or {}),
        )

    def resume(self, folder):
        b = self.b
        z = arrays(folder / self.root.name / (self.k + ".npz"))
        self.delta = z["delta"]
        self.controls = z["x"]
        b.normal, b.station = z["normal"], z["station"]
        c = self.camera(self.controls, self.delta)
        require(
            str(z["grid"]) == b.w["grid_hash"]
            and np.array_equal(c.pts, z["pts"])
            and np.array_equal(c.rig, z["rig"])
            and np.array_equal(c.ctrl, z["ctrl"])
            and len(b.station) == len(b.a["row"]),
            "iteration checkpoint",
        )


def objective(costs, states, groups, prior):
    return sum(v[0] + v[1] for v in costs.values()) + penalty(states, groups, prior)


def fit(tasks, groups, tie, spec, out, workers, *, factory=None, camera="full"):
    from time import monotonic

    clock = monotonic()
    history = out / "iterations.json"
    log = read(history) if history.exists() else []
    if log and log[-1]["stop"]:
        return
    prior = 12000.0
    pieces = {}
    for key, (name, epoch) in groups.items():
        _, k = key
        piece = pieces[key] = (
            Piece(tasks[name], k, out / name, spec, 500.0 if epoch in tie else 2000.0)
            if factory is None
            else factory(key)
        )
        if log:
            piece.resume(out / log[-1]["folder"])
        print("restored", name, k, len(piece.b.station), round(monotonic() - clock, 1), flush=True)
    last = {}
    with ThreadPoolExecutor(workers) as pool:
        while True:
            states = {k: b.delta for k, b in pieces.items()}
            qs, extra, costs = {}, {}, {}
            for k, b in pieces.items():
                qs[k], h, gpu, profile = b.linearize()
                if h is not None:
                    extra[k] = h
                if k in last:
                    require(
                        abs(gpu - last[k][0]) < max(1.0, last[k][0] * 0.0005), (k, gpu, last[k][0], "GPU cost")
                    )
                costs[k] = gpu, profile
            current = objective(costs, states, groups, prior)
            # The shape observations constrain the shared physical variables along
            # the conditional PTZ response. No extra isolated motion knots are introduced.
            step = pa.solve(
                qs, groups, camera, "lanes", camera_limit=0.5, prior=prior, extra=extra, previous=states
            )
            motion = {k: q["conditional"] @ np.r_[1.0, step[k]] for k, q in qs.items()}
            peak = max(abs(x).max() for x in motion.values())
            scale = min(1.0, 24.0 / max(peak, 1.0e-10))
            turn = len(log) + 1
            print(
                "normal",
                turn,
                round(monotonic() - clock, 1),
                round(current, 3),
                "peak",
                round(peak, 3),
                "field",
                np.round(next(iter(step.values()))[NC:], 3),
                flush=True,
            )
            trials = []
            accepted = False
            while scale >= 1.0 / 128:
                fs = {k: pool.submit(b.trial, step[k], motion[k], scale) for k, b in pieces.items()}
                values = {}
                failed = []
                for k, future in fs.items():
                    try:
                        values[k] = future.result()
                    except ba.InvalidProjection:
                        failed.append(list(k))
                if failed:
                    trials.append(dict(scale=scale, invalid=failed))
                else:
                    next_cost = {k: (r["data"], r["shape"]) for k, r in values.items()}
                    candidate = objective(next_cost, {k: r["delta"] for k, r in values.items()}, groups, prior)
                    trials.append(dict(scale=scale, cost=candidate))
                    print(
                        "trial",
                        turn,
                        round(monotonic() - clock, 1),
                        round(scale, 5),
                        round(candidate, 3),
                        flush=True,
                    )
                    if np.isfinite(candidate) and candidate < current:
                        accepted = True
                        break
                scale *= 0.5
                del values, fs
            folder = f"round_{turn:02d}" if accepted else (log[-1]["folder"] if log else "")
            require(folder, "no admissible initial update")
            if accepted:
                dest = out / folder
                dest.mkdir(exist_ok=True)
                for k, b in pieces.items():
                    b.accept(values[k], dest)
                last = next_cost
                del fs, values
            change = (current - candidate) / current if accepted else 0.0
            stop = (
                "no_descent"
                if not accepted
                else "small_step" if peak * scale < 0.015 else "relative_cost" if change < 0.0001 else ""
            )
            log.append(
                dict(
                    iteration=turn,
                    folder=folder,
                    start=current,
                    trial=trials,
                    accepted=accepted,
                    cost=candidate if accepted else current,
                    relative=change,
                    scale=scale if accepted else 0.0,
                    peak_px=peak,
                    stop=stop,
                    field_cm=next(iter(pieces.values())).delta[NC:].tolist(),
                    components=[
                        dict(programme=k[0], shot=k[1], raw=v[0], shape=v[1]) for k, v in (last or costs).items()
                    ],
                )
            )
            save_json(history, log)
            if stop:
                break


def prepare(args):
    from argparse import Namespace
    from pathlib import Path
    from ..storage import AssetStore

    data = AssetStore(Path.cwd()).data.resolve()
    dest = (data / args.out).resolve()
    reference = (data / args.joint_from).resolve()
    require(
        dest != data
        and dest.is_relative_to(data)
        and not dest.is_relative_to(reference)
        and not reference.is_relative_to(dest),
        "separate output directory under data root required",
    )
    prior = Namespace(**{**vars(args), "out": reference, "resume": True, "stage": "compare"})
    tasks, groups, tie, spec, ref = pa.setup(prior)
    require(read(ref / "result.json")["inputs"] == read(ref / "parallax.json"), "comparison provenance")
    manifest = read(ref / "normals.json")
    sources = {}
    for name, w in tasks.items():
        require(
            (dest / name).resolve().parent == dest
            and not dest.is_relative_to(w["out"])
            and not w["out"].is_relative_to(dest),
            "unsafe programme output",
        )
        table = ref / name / "shape.csv"
        require(manifest[name + "/shape.csv"] == digest(table), "shape evidence changed")
        for k in w["shots"]:
            for suffix in ("_cross.npz", "_base.npz"):
                path = ref / name / (k + suffix)
                sources[path.relative_to(ref).as_posix()] = digest(path)
    binding = dict(
        schema="rinkspace.ptz-joint/1",
        reference=read(ref / "parallax.json"),
        normals=digest(ref / "normals.json"),
        charts=digest(ref / "chords.json"),
        snapshots=sources,
    )
    marker = dest / "inputs.json"
    if dest.exists() and any(dest.iterdir()):
        require(
            args.resume and marker.exists() and read(marker) == binding,
            "unrelated joint output or missing --resume",
        )
    else:
        require(args.stage in ("all", "normals"), "complete the identity step first")
        dest.mkdir(parents=True, exist_ok=True)
        save_json(marker, binding)
    return tasks, groups, tie, spec, ref, dest


def evidence(tasks, ref, out, workers):
    from shutil import copyfile

    central = pp.rows(ref / "central.csv")
    jobs = []
    for name, w in tasks.items():
        root = out / name
        root.mkdir(exist_ok=True)
        copyfile(ref / name / "shape.csv", root / "shape.csv")
        for k in w["shots"]:
            prior = {int(r["idx"]) for r in central if r["programme"] == name and r["shot"] == k}
            src = root / (k + "_strips.npz")
            ji.capture(w, k, prior, src)
            ji.identify(w, k, src, root / (k + "_id.npz"))
            jobs.append((w, k, root))
    with ThreadPoolExecutor(min(2, workers)) as pool:
        for future in [pool.submit(packet, *job) for job in jobs]:
            future.result()


def assets(tasks, out):
    return {
        name + "/" + k + suffix: digest(out / name / (k + suffix))
        for name, w in tasks.items()
        for k in w["shots"]
        for suffix in ("_strips.npz", "_id.npz", "_packet.npz")
    }


def run(args):
    tasks, groups, tie, spec, ref, out = prepare(args)
    index = out / "evidence.json"
    if not index.exists() and args.stage in ("all", "normals"):
        evidence(tasks, ref, out, args.workers)
        save_json(index, assets(tasks, out))
    require(index.exists() and read(index) == assets(tasks, out), "unverified material evidence")
    require(
        all(digest(out / n / "shape.csv") == digest(ref / n / "shape.csv") for n in tasks), "changed shape table"
    )
    if args.stage in ("all", "fit"):
        fit(tasks, groups, tie, spec, out, args.workers)
    if args.stage in ("all", "replay", "compare"):
        log = read(out / "iterations.json")
        require(log[-1]["stop"] and log[-1]["folder"], "joint fit still in progress")
        if args.stage in ("all", "replay"):
            ji.replay(tasks, spec, out, args.workers)
        if args.stage in ("all", "compare"):
            ji.report(tasks, spec, out, ref, args.view)
    return 0
