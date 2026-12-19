"""Balance horizontal pan evidence and cross-view ring alignment in a common native camera model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

from . import ptz_joint as pj, ptz_bundle as ba, ptz_parallax as pa
from .ptz_experiment import save_arrays
from ..review import ptz_balance as pb, ptz_parallax as pp
from ..review.ptz_inputs import read, require, digest
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_geometry import field
from ..review.ptz_report import csv_file


def timing(tasks, groups, tie, out):
    """A common readout trial only for the same installation with conflicting reference timings."""
    by_head = {}
    table = []
    for name, w in tasks.items():
        f = field(w)
        for k, s in w["shots"].items():
            head = groups[name, k]
            if head[1] not in tie:
                continue
            a = arrays(out / name / (k + "_border.npz"))
            c = pb.load_camera(w, k, pb.seed_camera(w, k), "solution")
            ok = a["accepted"]
            x = pb.timing_samples(f, c, a)
            if not len(x):
                continue
            y = a["slope"][ok]
            p = a["path"][ok]
            dt, info = pb.timing_fit(x, y, p)
            ref = c.rig[37] * 1000
            table.append(
                dict(
                    programme=name,
                    shot=k,
                    mount=s["mount"],
                    n=len(x),
                    reference_ms=ref,
                    change_ms=dt,
                    fit_ms=ref + dt,
                    information=info,
                )
            )
            by_head.setdefault(head, []).append((ref, np.c_[x, y, p]))
    result = {}
    for epoch in tie:
        individual = []
        for head, v in by_head.items():
            if head[1] != epoch:
                continue
            ref = v[0][0]
            require(all(u[0] == ref for u in v), "source readout")
            x, y, p = np.vstack([u[1] for u in v]).T
            dt, info = pb.timing_fit(x, y, p)
            if info > 1.0e-5 and 0.0 < ref + dt < 18.0:
                individual.append((ref, ref + dt))
        if len(individual) > 1:
            ref, estimate = np.array(individual).T
            if np.ptp(ref) > 5.0 and np.ptp(estimate) < np.ptp(ref) * 0.5:
                result[epoch] = float(np.median(estimate) * 0.001)
    csv_file(out / "timing.csv", table)
    save_json(out / "readout.json", result)
    return result


def edge_rows(a, amount):
    """Use five separated valid scans per native panel with one shared information budget."""
    good = np.flatnonzero(a["accepted"])
    if not len(good):
        return None
    m = a["valid"][good]
    cnt = m.sum(1)
    which = ((cnt[:, None] - 0.01) * (np.arange(5) + 0.5) / 5).astype(int)
    j = (m.cumsum(1)[:, None, :] > which[:, :, None]).argmax(2).ravel()
    ix = np.repeat(good, 5)
    uv = a["uv"][ix, j].copy()
    uv[:, 0] += a["centre"][ix, j]
    n = len(ix)
    # Blur and profile scatter change precision. Multiple scans on a single edge are correlated.
    mass = amount / np.sqrt(5.0 * (1.0 + (a["blur"][ix] / 35.0) ** 2 + (a["noise"][ix] / 1.2) ** 2))
    return dict(
        frame=a["frame"][ix],
        path=a["path"][ix],
        uv=uv,
        station=pb.STATIONS[j],
        weight=mass,
        normal=np.tile([1.0, 0.0], (n, 1)),
        radius=np.full(n, 0.12),
        keep=np.ones(n, bool),
        fixed=np.zeros(n, bool),
    )


def extend(b, add):
    if add is None:
        return
    b.a = {h: np.concatenate([b.a[h], add[h]]) for h in pj.MATERIAL if h != "row"}
    b.a["row"] = np.arange(len(b.a["frame"]))
    b.station = np.r_[b.station, add["station"]]
    b.normal = np.vstack([b.normal, add["normal"]])


def weights(piece, amount):
    """Boost underrepresented horizontal constraints, leaving all native and archive rows active."""
    a = piece.b.a
    normal = a["normal"]
    idx = (np.array(piece.layers)[a["path"]] == "advertisement") & ~a["fixed"] & (abs(normal[:, 0]) > 0.8)
    mass = np.bincount(a["frame"][idx], a["weight"][idx] ** 2)
    a["weight"][idx] *= np.sqrt(1.0 + (amount**2 - 1.0) / (1.0 + mass[a["frame"][idx]] / 10.0))


def motion_refresh(b, cam, x):
    """Rebuild short-range flow in the new row-time chart, including its affine offset."""
    A, d, b.flow_links = ba.motion_prior(b.w, b.k, b.f, cam, b.motion, intermittent=True)
    size = b.motion.shape[1] * 3 - 9
    b.L = sparse.vstack([b.L[:size], A], format="csr")
    b.offset = np.r_[b.offset[:size], d - A @ x]
    b.prior = b.L.T @ b.L
    b.prior_gradient = b.L.T @ b.offset


def initialise(w, k, src, out, spec, folder, readout=None, amount=0.0, boost=1.0):
    p = pj.Piece(w, k, src / w["scope"]["programme_id"], spec, 500.0)
    p.resume(src / folder)
    b = p.b
    p.native_count = len(b.station)
    if readout is not None:
        rig = b.c.rig.copy()
        rig[37] = readout
        b.c = replace(b.c, rig=rig)
        p.delta[13] = 0.0
    p.set_scene(p.delta)
    if boost != 1.0:
        weights(p, boost)
    if amount:
        raw = arrays(out / p.root.name / (k + "_border.npz"))
        require(np.array_equal(raw["clock"], b.c.pts) and str(raw["grid"]) == w["grid_hash"], "vertical clock")
        extend(b, edge_rows(raw, amount))
    cam = p.camera(p.controls, p.delta)
    if readout is not None:
        motion_refresh(b, cam, p.controls)
    cost, r = b.evaluate(p.controls, cam.rig, update=True)
    return p, cost, r


def pan_trial(p, cost, r):
    """Reprofile continuous PTZ with the scene and physical head held fixed."""
    b = p.b
    history = []
    while True:
        c = p.camera(p.controls, p.delta)
        q, gpu = b.linearize(p.controls, c.rig, p.delta[: pj.NC])
        require(abs(gpu - cost) < max(1.0, cost * 0.0005), "conditional pan cost")
        motion = q["conditional"][:, 0]
        scale = min(1.0, 16.0 / max(1.0e-9, abs(motion).max()))
        accepted = False
        while scale >= 1.0 / 64:
            trial = p.controls + scale * motion
            candidate, v = b.evaluate(trial, c.rig)
            if candidate < cost:
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        r = v
        b.station, b.normal = v["s"], v["normal"]
        p.controls = trial
        delta = (cost - candidate) / cost
        history.append((cost, candidate, scale))
        cost = candidate
        if delta < 0.0005 or scale * abs(motion).max() < 0.025:
            break
    return (
        dict(
            x=p.controls,
            delta=p.delta,
            station=r["s"],
            normal=r["normal"],
            err=r["err"],
            data=cost,
            shape=pj.shape_cost(p.obs, b.f, p.camera(p.controls, p.delta)),
        ),
        history,
    )


def protections(replay, targets):
    """Identify accurately registered ring contours harmed by the earlier joint solve."""
    lookup = defaultdict(dict)
    for r in replay:
        if r["shot"] != "all" or r["part"].split(":")[0] not in targets or ":" not in r["part"]:
            continue
        if int(r["n"]) >= 250 and r["variant"] in ("corrected", "joint"):
            lookup[r["programme"], r["mount"], r["part"]][r["variant"]] = float(r["p95"])
    guard = {}
    for key, v in lookup.items():
        if set(v) != {"corrected", "joint"}:
            continue
        start, end = v["corrected"], v["joint"]
        if start < 3.5 and end > start + max(0.25, 0.1 * start):
            guard[key] = min(5.0, 1.0 + 12.0 * (end - start) / max(start, 1.0))
    return guard


def balanced(tasks, groups, tie, spec, src, out, workers, *, protect=False, coupled=False):
    folder = read(src / "iterations.json")[-1]["folder"]
    readouts = read(out / "readout.json")
    guard = protections(pp.rows(src / "replay.csv"), spec["targets"])
    trial = out / "coupled" if coupled else out / "protected" if protect else out
    trial.mkdir(exist_ok=True)
    csv_file(
        trial / "protected.csv", [dict(programme=h[0], mount=h[1], part=h[2], weight=v) for h, v in guard.items()]
    )

    def factory(key):
        pg, k = key
        w = tasks[pg]
        head = groups[key][1]
        if head in tie:
            p, _, _ = initialise(w, k, src, out, spec, folder, readouts.get(head), 3.0, 2.5)
            p.resume(out / "pan")
            p.pair_scale = 4.0
        else:
            p = pj.Piece(w, k, src / pg, spec, 2000.0)
            p.resume(src / folder)
        mt = w["shots"][k]["mount"]
        mult = np.array([guard.get((pg, mt, h), 1.0) for h in p.labels])
        # Only unchanged registered contour rows get the extra protection.
        with np.load(src / pg / (k + "_packet.npz")) as z:
            ids = z["ids"]
        b = p.b
        extra = mult[b.a["path"][: b.n_current]]
        extra[ids] = 1.0
        b.a["weight"][: b.n_current] *= extra
        if protect or coupled:
            p.resume(out / ("selected" if coupled else read(out / "iterations.json")[-1]["folder"]))
            if head in tie:
                b.pan_bounds = VerticalBound(b.f, arrays(out / pg / (k + "_border.npz")))
                if coupled:
                    p.factor = 1500.0
                    b.pan_bounds.weight *= 3.0
                rings = np.array([h.split(":")[0] in spec["targets"] for h in p.labels])
                b.a["weight"][rings[b.a["path"]]] *= 1.4
            elif any(key[:2] == (pg, mt) for key in guard):
                # Protect the original far board and print content from the change of ring emphasis.
                controls = np.isin(p.layers, ["advertisement", "board"])[b.a["path"]]
                b.a["weight"][controls] *= 1.5 if coupled else 2.1
        return p

    pj.fit(tasks, groups, tie, spec, trial, workers, factory=factory, camera="fixed_readout")


def binding(tasks, ref, src):
    history = read(src / "iterations.json")
    replay = read(src / "replay.json")
    require(history[-1]["stop"] and replay["history"] == digest(src / "iterations.json"), "previous joint replay")
    require(pj.assets(tasks, src) == read(src / "evidence.json"), "previous material evidence")
    files = {}
    for name, w in tasks.items():
        require(digest(src / name / "shape.csv") == digest(ref / name / "shape.csv"), "previous shape records")
        for k in w["shots"]:
            path = src / name / (k + "_replay.npz")
            require(replay["files"][name + "/" + k] == digest(path), "previous shot replay")
            with np.load(path) as z:
                require(
                    str(z["solution"]) == digest(src / history[-1]["folder"] / name / (k + ".npz")),
                    "previous joint state",
                )
    for h in ["inputs.json", "iterations.json", "evidence.json", "replay.json", "replay.csv", "result.json"]:
        files[h] = digest(src / h)
    return dict(schema="rinkspace.ptz-balance/1", inputs=files)


def input_assets(tasks, groups, tie, out, *, pan=False):
    paths = []
    if pan:
        for (name, k), (_, epoch) in groups.items():
            if epoch in tie:
                for h in ("timing", "pan"):
                    paths.extend([out / h / name / (k + s) for s in (".npz", "_steps.json")])
    else:
        paths = [out / "readout.json", out / "timing.csv"]
        for name, k in groups:
            paths.extend([out / name / (k + s) for s in ("_pan.npz", "_border.npz")])
    return {h.relative_to(out).as_posix(): digest(h) for h in paths}


def measure(w, k, out, joint):
    folder = out / w["scope"]["programme_id"]
    folder.mkdir(exist_ok=True)
    src = folder / (k + "_pan.npz")
    pb.capture(w, k, src)
    a = arrays(src)
    r = pb.summarise(a)
    if r["accepted"].any():
        c = pb.load_camera(w, k, pb.seed_camera(w, k), "solution")
        f = field(w)
        r["before"] = pb.edge_error(f, c, a, r)
        z = arrays(joint / folder.name / (k + "_replay.npz"))
        r["after"] = pb.edge_error(f, replace(c, ctrl=z["ctrl"], rig=z["rig"]), a, r)
    save_arrays(folder / (k + "_border.npz"), **{h: v for h, v in a.items() if h != "raw"}, **r)


def pan_fit(tasks, groups, tie, spec, src, out):
    readouts = read(out / "readout.json")
    folder = read(src / "iterations.json")[-1]["folder"]
    for variant, amount, boost in (("timing", 0.0, 1.0), ("pan", 3.0, 2.5)):
        target = out / variant
        target.mkdir(exist_ok=True)
        for (pg, k), (_, epoch) in groups.items():
            if epoch not in tie:
                continue
            p, cost, r = initialise(tasks[pg], k, src, out, spec, folder, readouts.get(epoch), amount, boost)
            val, hist = pan_trial(p, cost, r)
            p.accept(val, target)
            save_json(target / pg / (k + "_steps.json"), hist)
            print(variant, pg, k, len(hist), flush=True)


def run(args):
    from argparse import Namespace
    from ..storage import AssetStore

    data = AssetStore(Path.cwd()).data.resolve()
    dest = (data / args.out).resolve()
    prior = Namespace(**{**vars(args), "out": args.balance_from, "resume": True, "stage": "compare"})
    tasks, groups, tie, spec, ref, src = pj.prepare(prior)
    require(
        dest != data
        and dest.is_relative_to(data)
        and all(
            not dest.is_relative_to(p) and not p.is_relative_to(dest)
            for p in (ref, src, *[w["out"] for w in tasks.values()])
        ),
        "isolated comparison required",
    )
    marker = dest / "inputs.json"
    manifest = binding(tasks, ref, src)
    if dest.exists() and any(dest.iterdir()):
        require(
            args.resume and marker.exists() and read(marker) == manifest, "different inputs or missing --resume"
        )
    else:
        require(args.stage in ("normals", "all"), "measure native profiles first")
        dest.mkdir(parents=True, exist_ok=True)
        save_json(marker, manifest)
    index = dest / "evidence.json"
    if not index.exists() and args.stage in ("all", "normals"):
        with ThreadPoolExecutor(min(args.workers, 2)) as pool:
            for f in [pool.submit(measure, tasks[name], k, dest, src) for name, k in groups]:
                f.result()
        timing(tasks, groups, tie, dest)
        save_json(index, input_assets(tasks, groups, tie, dest))
    require(
        index.exists() and input_assets(tasks, groups, tie, dest) == read(index), "changed vertical measurements"
    )
    if args.stage == "normals":
        return 0
    checkpoint = dest / "pan.json"
    if not checkpoint.exists() and args.stage in ("all", "fit"):
        pan_fit(tasks, groups, tie, spec, src, dest)
        save_json(checkpoint, input_assets(tasks, groups, tie, dest, pan=True))
    require(
        checkpoint.exists() and input_assets(tasks, groups, tie, dest, pan=True) == read(checkpoint),
        "pan checkpoint",
    )
    if args.stage in ("all", "fit"):
        balanced(tasks, groups, tie, spec, src, dest, args.workers)
        balanced(tasks, groups, tie, spec, src, dest, args.workers, protect=True)
        if not (dest / "selection.json").exists():
            finish(tasks, groups, tie, spec, src, dest, args.workers)
    chosen = read(dest / "selection.json")
    require(
        chosen["first"] == digest(dest / "iterations.json")
        and chosen["second"] == digest(dest / "protected/iterations.json")
        and chosen["search"] == digest(dest / "search.csv"),
        "changed search endpoints",
    )
    require(
        len(chosen["shots"]) == len(groups)
        and {(r["programme"], r["shot"]): r["file"] for r in chosen["shots"]}
        == {(pg, k): digest(dest / "selected" / pg / (k + ".npz")) for pg, k in groups},
        "changed selected cameras",
    )
    if args.stage in ("all", "fit"):
        balanced(tasks, groups, tie, spec, src, dest, args.workers, coupled=True)
    else:
        require((dest / "regions.json").exists(), "complete the constrained fit first")
    protect_regions(tasks, groups, tie, spec, src, dest, args.workers)
    if args.stage in ("all", "replay", "compare"):
        require(read(dest / "iterations.json")[-1]["stop"], "incomplete balance")
        if args.stage in ("all", "replay"):
            pb.replay(tasks, groups, tie, spec, src, dest, args.workers)
        if args.stage in ("all", "compare"):
            pb.report(tasks, groups, tie, spec, ref, src, dest, args.view)
    return 0


def persistent_edges(a):
    """Only use separated, stable shoulders tracked on adjacent native exposures."""
    if not len(a["frame"]):
        return np.empty(0, int)
    ok = a["accepted"] & (a["noise"] < 1.0) & (a["blur"] > 10.0) & (a["valid"].sum(1) >= 18)
    ok &= abs(a["speed"][a["frame"]]) >= 800.0
    u = a["frame"].astype(np.int64) + a["path"] * (len(a["clock"]) + 2)
    return np.flatnonzero(ok & (np.isin(u - 1, u[ok]) | np.isin(u + 1, u[ok])))


class VerticalBound:
    """One soft interval on the same observed edge. No additional observation count."""

    def __init__(self, f, a):
        ii = persistent_edges(a)
        self.i = np.repeat(a["frame"][ii], 2)
        self.core = f.core
        self.xyz = np.empty((len(ii), 2, 3))
        for p in np.unique(a["path"][ii]):
            self.xyz[a["path"][ii] == p] = f.exact(f.keys[p], np.array([0.08, 0.92]))
        self.xyz = self.xyz.reshape(-1, 3)
        self.weight = np.empty(0)
        if not len(ii):
            return
        valid = a["valid"][ii]
        x0, self.y = (np.sum(a["uv"][ii] * valid[:, :, None], 1) / valid.sum(1)[:, None]).T
        a1, a2 = a["half"][ii], a["offset"][ii]
        padding = 1.0 + 0.035 * a["blur"][ii]
        self.left = x0 + np.minimum(a1, a2) - padding
        self.right = x0 + np.maximum(a1, a2) + padding
        self.weight = 3.0 / np.sqrt(1.0 + a["noise"][ii] ** 2)

    def project(self, c):
        v = c.project(self.core, self.i, self.xyz)
        if v["status"].any():
            raise ba.InvalidProjection("vertical projection failed")
        x, y = v["uv"].reshape(-1, 2, 2).transpose(2, 0, 1)
        if (abs(y[:, 1] - y[:, 0]) < 1.0).any():
            raise ba.InvalidProjection("degenerate projected vertical")
        u = (self.y - y[:, 0]) / (y[:, 1] - y[:, 0])
        return x[:, 0] + u * (x[:, 1] - x[:, 0]), y

    def residual(self, c):
        if not len(self.i):
            return np.empty(0)
        x, _ = self.project(c)
        return (x - np.clip(x, self.left, self.right)) * self.weight

    def linearize(self, b, c, state, ng):
        """Disjoint knot colours give full local derivatives through the native rolling projection."""
        e = self.residual(c)
        nv = c.ctrl.size
        if not len(e):
            return e, sparse.csr_matrix((0, nv + ng))
        x, y = self.project(c)
        stamp = c.time[self.i[::2], None] + c.rig[37] * (y / 1079.0 - 0.5)
        knot = np.floor((stamp - c.first) / c.dt).astype(int)
        first = knot.min(1) - 1
        last = knot.max(1) + 2
        period = int((last - first).max()) + 1
        require(first.min() >= 0 and last.max() < len(c.ctrl), "vertical spline support")
        eps = 1.0e-4
        rows, cols, values = [], [], []

        def delta(cam):
            return (self.project(cam)[0] - x) / eps

        for h in range(3):
            for j in range(period):
                idx = first + (j - first) % period
                use = np.flatnonzero((idx <= last) & (e != 0.0))
                if not len(use):
                    continue
                ctrl = c.ctrl.copy()
                ctrl[j::period, h] += eps / b.mag[j::period, h]
                rows.append(use)
                cols.append(3 * idx[use] + h)
                values.append(delta(replace(c, ctrl=ctrl))[use] * self.weight[use])
        # Ring and lane coordinates leave the print geometry unchanged.
        use = np.flatnonzero(e)
        for h in range(pj.NC):
            d = state.copy()
            d[h] += eps
            rig = ba.mount(b.c.rig, b.units * d)
            rows.append(use)
            cols.append(np.full(len(use), nv + h))
            values.append(delta(replace(c, rig=rig))[use] * self.weight[use])
        J = sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(len(e), nv + ng)
        )
        return e, J


def compromise(groups, theta):
    """Minimax relative loss over the two ends of each material's P95 frontier."""
    curves = {}
    for key, blocks in groups.items():
        pair = np.vstack(blocks)
        end = pair[:, 0]
        d = pair[:, 1] - end
        curves[key] = np.array([np.percentile(abs(end + v * d), 95) for v in theta])
    if not curves:
        return 1.0, {}
    regret = []
    for q in curves.values():
        regret.append((q - min(q[0], q[-1])) / max(0.25, abs(q[-1] - q[0])))
    index = np.argmin(np.max(regret, axis=0))
    return float(theta[index]), curves


def line_search(tasks, src, out, folders, targets):
    eligible = {(v["programme"], v["mount"]) for v in pp.rows(out / "protected.csv")}
    primary = defaultdict(list)
    for pg, w in tasks.items():
        for k, s in w["shots"].items():
            mt = s["mount"]
            if (pg, mt) not in eligible:
                continue
            with np.load(src / pg / (k + "_packet.npz")) as a:
                n = int(a["primary"])
                ok = ~a["fixed"][:n]
                ok[a["ids"]] = False
                paths = a["path"][:n]
            catalog = field(w).paths.values()
            layers = np.array([p["layer"] for p in catalog])[paths]
            labels = np.array([p["label"] for p in catalog])[paths]
            e = []
            for folder in folders:
                with np.load(out / folder / pg / (k + ".npz")) as z:
                    val = z["err"][:n]
                    normal = z["normal"][:n]
                if e:
                    val = np.where((normal * start).sum(1) < 0.0, -val, val)
                else:
                    start = normal
                e.append(val)
            for h in ["advertisement", "board", *(t + ":outer" for t in targets)]:
                ids = ok & ((layers == h) | (labels == h))
                if ids.any():
                    primary[pg, mt, h].append(np.stack(e, axis=1)[ids])
    grid = np.linspace(0.0, 1.0, 21)
    chosen, curves = compromise(primary, grid)
    csv_file(
        out / "search.csv",
        [
            dict(programme=k[0], mount=k[1], part=k[2], fraction=t, predicted_p95=v, selected=int(t == chosen))
            for k, q in curves.items()
            for t, v in zip(grid, q)
        ],
    )
    return chosen


def finish(tasks, groups, tie, spec, src, out, workers):
    result = out / "selected"
    result.mkdir(exist_ok=True)
    first = read(out / "iterations.json")[-1]
    second = read(out / "protected/iterations.json")[-1]
    require(first["stop"] and second["stop"], "incomplete endpoints")
    folders = [first["folder"], "protected/" + second["folder"]]
    readouts = read(out / "readout.json")
    warm = read(src / "iterations.json")[-1]["folder"]
    fraction = line_search(tasks, src, out, folders, spec["targets"])
    print("common field and camera fraction", fraction, flush=True)

    def shot(key):
        pg, k = key
        epoch = groups[key][1]
        side = epoch in tie
        if side:
            p, _, _ = initialise(tasks[pg], k, src, out, spec, warm, readouts.get(epoch), 3.0, 2.5)
        else:
            p = pj.Piece(tasks[pg], k, src / pg, spec, 2000.0)
        p.resume(out / folders[1])
        b = p.b
        with np.load(out / folders[0] / pg / (k + ".npz")) as q:
            require(
                np.array_equal(q["pts"], b.c.pts) and str(q["grid"]) == tasks[pg]["grid_hash"], "compromise clock"
            )
            p.controls = q["x"] + fraction * (p.controls - q["x"])
            p.delta = q["delta"] + fraction * (p.delta - q["delta"])
        p.set_scene(p.delta)
        b.f.core.motion_projection_threads = 3
        if side:
            b.pan_bounds = VerticalBound(b.f, arrays(out / pg / (k + "_border.npz")))
            b.pan_bounds.weight *= 3.0
            rings = np.array([h.split(":")[0] in spec["targets"] for h in p.labels])
            b.a["weight"][rings[b.a["path"]]] *= 1.4
        cost, r = b.evaluate(p.controls, p.camera(p.controls, p.delta).rig, update=True)
        if side:
            val, hist = pan_trial(p, cost, r)
        else:
            val = dict(
                x=p.controls,
                delta=p.delta,
                station=r["s"],
                normal=r["normal"],
                err=r["err"],
                data=cost,
                shape=pj.shape_cost(p.obs, b.f, p.camera(p.controls, p.delta)),
            )
            hist = []
        p.accept(val, result)
        print("selected", pg, k, len(hist), flush=True)
        return dict(programme=pg, shot=k, pan=hist, file=digest(result / pg / (k + ".npz")))

    with ThreadPoolExecutor(workers) as pool:
        # CPU station updates can overlap. The native GPU solve owns one resident context.
        jobs = [pool.submit(shot, q) for q in groups if groups[q][1] not in tie]
        slots = [shot(q) for q in groups if groups[q][1] in tie]
        slots.extend(f.result() for f in jobs)
    save_json(
        out / "selection.json",
        dict(
            fraction=fraction,
            shots=slots,
            search=digest(out / "search.csv"),
            first=digest(out / "iterations.json"),
            second=digest(out / "protected/iterations.json"),
        ),
    )


def profile_block(w, k, spec, src, out, side, folders):
    """Local field derivatives and physical camera secants, all on the same observed rows."""
    pg = w["scope"]["programme_id"]
    b, _ = pj.restore(w, k, src / pg)
    b.f.core.motion_projection_threads = 2
    scene = pa.ring_directions(b, spec["targets"])
    a = b.a
    reference = out / "pan" if side else src / read(src / "iterations.json")[-1]["folder"]
    paths = [p / pg / (k + ".npz") for p in (reference, *[out / h for h in folders])]
    n = len(b.station)
    nf = scene.directions.shape[1]
    with np.load(paths[0]) as z:
        d = z["delta"][pj.NC :]
        c = replace(b.c, ctrl=z["ctrl"], rig=z["rig"])
        y = z["err"][:n]
        normals = z["normal"][:n]
        station = z["station"][:n]
    f = scene.shifted(b, d)
    labels = np.array([p["label"] for p in f.paths.values()])
    is_ice = np.array([p["layer"] == "ice" for p in f.paths.values()])
    jac = np.zeros((n, nf))
    idx = a["path"]
    use = np.flatnonzero(is_ice[idx])
    pieces = use[np.argsort(idx[use], kind="stable")]
    units = [scene.shifted(b, d + h) for h in np.eye(nf)]
    for ii in np.split(pieces, 1 + np.flatnonzero(np.diff(idx[pieces]))):
        if not len(ii):
            continue
        key = f.keys[idx[ii[0]]]
        st = station[ii]
        xyz = f.exact(key, st)
        q = c.project(f.core, a["frame"][ii], xyz, jac=True)
        require(not q["status"].any(), "frozen material support")
        direction = normals[ii].copy()
        fixed = a["fixed"][ii]
        if fixed.any():
            e = a["uv"][ii[fixed]] - q["uv"][fixed]
            direction[fixed] = e / np.maximum(1.0e-9, np.linalg.norm(e, axis=1, keepdims=True))
        grad = np.einsum("ij,ijk->ik", -direction, q["jacobian_xyz"])
        for j, t in enumerate(units):
            jac[ii, j] = np.einsum("ij,ij->i", grad, t.exact(key, st) - xyz)
    r = arrays(out / pg / (k + "_border.npz"))
    obs = pp.selected(src / pg / "shape.csv", k, spec["targets"])

    def shape(ff, cc):
        return pp.discrepancy(pp.extrema(obs, ff, cc), ff, cc) if obs else np.empty((0, 4))

    initial = shape(f, c)
    base_j = np.stack([shape(t, c) - initial for t in units], 2)
    edges = [pb.edge_error(f, c, r, r)]
    cols = []
    shapes = []
    for path in paths[1:]:
        with np.load(path) as z:
            sign = np.where(a["fixed"] | ((normals * z["normal"][:n]).sum(1) >= 0), 1.0, -1.0)
            shift = z["delta"][pj.NC :] - d
            cols.append(z["err"][:n] * sign - y - jac @ shift)
            camera = replace(c, ctrl=z["ctrl"], rig=z["rig"])
        edges.append(pb.edge_error(f, camera, r, r))
        shapes.append(shape(f, camera) - initial)
    # The intervals only evaluate candidate states. All original samples remain in the camera solve.
    shape_j = np.concatenate([base_j, np.stack(shapes, 2)], 2)
    m = np.array(edges).T
    ve = np.c_[m[:, 0], m[:, 1:] - m[:, 0:1]]
    dest = out / "linear" / pg
    dest.mkdir(exist_ok=True, parents=True)
    with np.load(src / pg / (k + "_packet.npz")) as z:
        eligible = ~a["fixed"][: b.n_current]
        eligible[z["ids"]] = False
        before = z["corrected"][: b.n_current]
    save_arrays(
        dest / (k + ".npz"),
        basis=np.column_stack([y, jac, *cols]).astype("f"),
        shape=np.concatenate([initial[:, :, None], shape_j], 2),
        vertical=ve,
        eligible=eligible,
        before=before.astype("f"),
        delta=d,
        folders=folders,
    )
    print("material response", pg, k, len(y), flush=True)


def reduced(tasks, groups, tie, spec, src, out, folders):
    anchors = list(dict.fromkeys(groups.values()))
    nf = len(spec["targets"]) * 6
    nc = len(folders)
    size = 1 + nf + nc * len(anchors)
    cost = defaultdict(lambda: np.zeros((size, size)))
    observations = []
    guard = protections(pp.rows(src / "replay.csv"), spec["targets"])
    for (pg, k), key in groups.items():
        w = tasks[pg]
        mt = w["shots"][k]["mount"]
        side = key[1] in tie
        z = arrays(out / "linear" / pg / (k + ".npz"))
        require(z["folders"].tolist() == folders, "camera bases")
        if not observations:
            start = z["delta"]
        require(np.array_equal(start, z["delta"]), "field origin")
        with np.load(src / pg / (k + "_packet.npz")) as a:
            path = a["path"]
            n = int(a["primary"])
            weight = a["weight"]
        path = path[:n]
        f = field(w)
        labels = np.array([p["label"] for p in f.paths.values()])
        layer = np.array([p["layer"] for p in f.paths.values()])
        focus = np.array([(pg, mt, h) in guard for h in labels])[path]
        frozen = np.zeros(len(weight), bool)
        frozen[:n] = z["eligible"] & (abs(z["before"]) <= 3.0)
        role = np.zeros(len(weight), int)
        role[:n] = z["eligible"] * np.where(focus[:n], 1, np.where((layer[path[:n]] == "ice"), 2, 3))
        j = 1 + nf + nc * anchors.index(key)
        ix = np.r_[0 : 1 + nf, j : j + nc]

        def add(name, x, w=1.0):
            y = x.reshape(-1, len(ix)).astype(float)
            if not len(y):
                return
            cost[name][np.ix_(ix, ix)] += y.T @ (y * np.broadcast_to(w, len(y))[:, None])

        a = z["basis"]
        for lo in range(0, len(a), 100000):
            sl = slice(lo, lo + 100000)
            part = a[sl]
            # At most one unit of leverage per well-localised source row in the local model.
            w0 = weight[sl] ** 2 / np.maximum(1.0, abs(part[:, 0] * weight[sl]) / 1.75)
            add("data", part, w0)
            for i, h in enumerate(("focus", "ice", "wall"), 1):
                q = role[sl] == i
                add(h, part[q], np.minimum(1.0, w0[q] / 0.25))
            q = frozen[sl] & (role[sl] != 1)
            protect = part[q].copy()
            protect[:, 0] = 0.0
            add("stable", protect, np.minimum(1.0, w0[q] / 0.25))
        obs = pp.selected(src / pg / "shape.csv", k, spec["targets"])
        sh = z["shape"]
        count = defaultdict(list)
        for i, r in enumerate(obs):
            count[int(r["pts"])].append(i)
        pairs = np.array([sh[v[0], 0] - sh[v[1], 0] for v in count.values() if len(v) == 2]).reshape(-1, len(ix))
        add("shape", sh / np.array([5.0, 1.5, 8.0, 2.0])[None, :, None], min(1.0, 40.0 / max(1, len(sh))))
        add("side" if side else "other", pairs, 1.0 / max(1, len(pairs)))
        raw = arrays(out / pg / (k + "_border.npz"))
        mask = abs(raw["speed"][raw["frame"][raw["accepted"]]]) >= 800.0
        edges = z["vertical"][mask] if side else np.empty((0, nc + 1))
        add("edge", np.c_[edges[:, 0], np.zeros((len(edges), nf)), edges[:, 1:]])
        observations.append((pg, k, ix, side, pairs, sh, edges))
    return anchors, start, cost, observations


def local_support(records, src, out):
    values = []
    for pg, k, ix, side, pairs, sh, edges in records:
        z = arrays(out / "linear" / pg / (k + ".npz"))
        old = z["before"]
        n = len(old)
        with np.load(src / pg / (k + "_packet.npz")) as a:
            frame = a["frame"][:n]
            pid = a["path"][:n]
            axis = np.argmax(abs(a["normal"][:n]), axis=1)
        if not n:
            continue
        key = (frame.astype(np.int64) * (int(pid.max()) + 1) + pid) * 2 + axis
        ii = np.flatnonzero(z["eligible"])
        if not len(ii):
            continue
        u = ii[np.lexsort((abs(old[ii]), key[ii]))]
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(key[u]))]
        sizes = np.diff(np.r_[starts, len(u)])
        med = (abs(old[u[starts + sizes // 2]]) + abs(old[u[starts + (sizes - 1) // 2]])) * 0.5
        ok = (sizes >= 4) & (med <= 3.0)
        data = z["basis"]
        # Signed mean is a smooth local surrogate. The exact median is checked at replay.
        b = data[u].astype(float)
        vec = np.add.reduceat(b, starts, axis=0) / sizes[:, None]
        values.append((ix, vec[ok], med[ok]))
    return values


def region_step(start, anchors, folders, cost, coefficients, local, weight, margin):
    from scipy.optimize import minimize

    nf = len(start)
    nc = len(folders)
    H = np.zeros((nf + nc * len(anchors) + 1,) * 2)
    for h, m in coefficients.items():
        if h in cost:
            H += cost[h] * m
    scale = max(1.0, np.max(abs(H[0])))
    n = len(H) - 1
    field_cap = np.r_[np.tile([7.0, 7.0, 4.0, 4.0, 4.0], nf // 6), np.full(nf // 6, 8.0)]
    bounds = list(zip(-field_cap - start, field_cap - start)) + [(0.0, 1.0)] * (n - nf)
    weights = np.zeros((len(anchors), n))
    weights[:, nf:] = np.kron(np.eye(len(anchors)), np.ones((1, nc)))
    A = np.zeros((sum(len(b) for _, b, _ in local), n + 1))
    j = 0
    for ix, b, med in local:
        A[j : j + len(b), ix] = b
        j += len(b)
    medians = np.concatenate([med for _, _, med in local]) if local else np.empty(0)
    limit = np.maximum(medians + margin, abs(A[:, 0]) + 0.05)

    def objective(x):
        y = np.r_[1.0, x]
        a = H @ y
        r = A @ y
        i = np.flatnonzero(abs(r) > limit)
        e = r[i] - np.sign(r[i]) * limit[i]
        g = a + weight * (e @ A[i])
        return 0.5 * (y @ a + weight * (e @ e)) / scale, g[1:] / scale

    r = minimize(
        objective,
        np.zeros(n),
        jac=True,
        bounds=bounds,
        method="SLSQP",
        constraints=[dict(type="ineq", fun=lambda x: 1.0 - weights @ x, jac=lambda x: -weights)],
        options=dict(maxiter=500, ftol=1.0e-10),
    )
    require(r.success and np.isfinite(r.x).all(), r.message)
    return np.r_[1.0, r.x]


def reproject(tasks, groups, tie, spec, src, out, workers, folders, step, target):
    """Materialise one shared field and one convex camera update per installation, then re-search all stations."""
    anchors = list(dict.fromkeys(groups.values()))
    nf = 6 * len(spec["targets"])
    nc = len(folders)
    target.mkdir(exist_ok=True)
    arch = src / read(src / "iterations.json")[-1]["folder"]
    readouts = read(out / "readout.json")

    def shot(key):
        pg, k = key
        w = tasks[pg]
        epoch = groups[key][1]
        side = epoch in tie
        p = pj.Piece(w, k, src / pg, spec, 500.0 if side else 2000.0)
        b = p.b
        if side:
            rig = b.c.rig.copy()
            if epoch in readouts:
                rig[37] = readouts[epoch]
            b.c = replace(b.c, rig=rig)
            extend(b, edge_rows(arrays(out / pg / (k + "_border.npz")), 3.0))
        p.resume(out / "pan" if side else arch)
        col = nf + 1 + nc * anchors.index(groups[key])
        weights = step[col : col + nc]
        require(len(weights) == nc and min(weights) >= -1.0e-8 and weights.sum() <= 1.0 + 1.0e-7, "camera weights")
        d = p.delta.copy()
        x = p.controls.copy()
        for h, scale in zip(folders, weights):
            with np.load(out / h / pg / (k + ".npz")) as z:
                require(
                    np.array_equal(z["pts"], b.c.pts) and str(z["grid"]) == w["grid_hash"], "model interpolation"
                )
                p.controls += scale * (z["x"] - x)
                p.delta[: pj.NC] += scale * (z["delta"][: pj.NC] - d[: pj.NC])
        p.delta[pj.NC :] += step[1 : 1 + nf]
        p.set_scene(p.delta)
        c = p.camera(p.controls, p.delta)
        val, r = b.evaluate(p.controls, c.rig, update=True)
        p.accept(
            dict(
                x=p.controls,
                delta=p.delta,
                station=r["s"],
                normal=r["normal"],
                err=r["err"],
                data=val,
                shape=pj.shape_cost(p.obs, b.f, c),
            ),
            target,
        )
        print("reprojected", pg, k, flush=True)
        return dict(programme=pg, shot=k, file=digest(target / pg / (k + ".npz")))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(shot, groups))


def camera_bases(out):
    a, b, c = (read(out / h / "iterations.json") for h in ("", "protected", "coupled"))
    require(all(q[-1]["stop"] for q in (a, b, c)), "unfinished iterations")
    return [a[-1]["folder"], "protected/" + b[-1]["folder"], "selected", "coupled/" + c[0]["folder"]]


def state_files(groups, out, folders):
    return {h + "/" + pg + "/" + k: digest(out / h / pg / (k + ".npz")) for h in folders for pg, k in groups}


def protect_regions(tasks, groups, tie, spec, src, out, workers):
    """Constrain local losses while retaining one physical solution for the complete source set."""
    folders = camera_bases(out)
    manifest = out / "regions.json"
    inputs = state_files(
        groups, out, sorted(set(folders) | {"coupled/" + read(out / "coupled/iterations.json")[-1]["folder"]})
    )
    if not manifest.exists():
        with ThreadPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(profile_block, tasks[pg], k, spec, src, out, e in tie, folders)
                for (pg, k), (_, e) in groups.items()
            ]
            for job in jobs:
                job.result()
        anchors, start, cost, records = reduced(tasks, groups, tie, spec, src, out, folders)
        local = local_support(records, src, out)
        factors = dict(
            data=1.0,
            focus=14.0,
            ice=0.1,
            wall=0.15,
            stable=1.0,
            shape=500.0,
            side=5500.0,
            other=11000.0,
            edge=190.0,
        )
        weight, margin = 12000.0, 1.25
        step = region_step(start, anchors, folders, cost, factors, local, weight, margin)
        nf = len(start)
        print("region-constrained field", np.round(start + step[1 : nf + 1], 3), flush=True)
        shots = reproject(tasks, groups, tie, spec, src, out, workers, folders, step, out / "limit")
        save_json(
            manifest,
            dict(
                folders=folders,
                inputs=inputs,
                selection=digest(out / "selection.json"),
                coupled=digest(out / "coupled/iterations.json"),
                anchors=anchors,
                origin=start.tolist(),
                step=step.tolist(),
                weight=weight,
                margin=margin,
                factors=factors,
                local=sum(len(b) for _, b, _ in local),
                shots=shots,
            ),
        )
    state = read(manifest)
    require(
        state["selection"] == digest(out / "selection.json")
        and state["inputs"] == inputs
        and state["coupled"] == digest(out / "coupled/iterations.json")
        and state["folders"] == folders,
        "changed region constraints",
    )
    require(
        len(state["shots"]) == len(groups)
        and {(r["programme"], r["shot"]): r["file"] for r in state["shots"]}
        == {(pg, k): digest(out / "limit" / pg / (k + ".npz")) for pg, k in groups},
        "changed bounded cameras",
    )
