"""Cross-check concentric material edges and shared mount seeds on the audited source."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rinkspace.session.ptz_experiment import setup
from rinkspace.storage import AssetStore
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_materials import measure


def prepare(args):
    data = AssetStore(Path.cwd()).data.resolve()
    root, out = (data/args.experiment).resolve(), (data/args.out).resolve()
    require((root/"implementation.json").is_file() and (root/"result.json").is_file(),
            "need a completed PTZ experiment")
    spec, original, seeds, root = setup(args.spec, args.experiment, True)
    audit = original[0][1].parents[1].resolve()
    require(out != data and out.is_relative_to(data) and not out.is_relative_to(root)
            and not out.is_relative_to(audit), "use a separate evidence directory")
    items = []
    manifest = dict(experiment=digest(root/"experiment.json"), solver=digest(root/"implementation.json"),
                    summary=digest(root/"result.json"), profiles=[])
    for w, src, trial in original:
        dest = out/w["programme"]/w["shot"]
        require(dest.resolve().is_relative_to(out), "unsafe evidence path")
        m = read(trial/"comparison.json")
        require(m["camera"] == w["camera_sha256"] and m["packet"] == w["packet_sha256"]
                and m["source"] == w["source_sha256"], "changed evidence")
        for name in ("scores.npz", "baseline_replay.npz", "joint_replay.npz"):
            require(m["hashes"][name] == digest(trial/name), name)
        manifest["profiles"].append(digest(trial/"comparison.json"))
        items.append((w, src, trial, dest))
    marker = out/"evidence.json"
    if out.exists():
        require(args.resume and marker.is_file() and read(marker) == manifest, "use a new evidence directory")
    else:
        out.mkdir(parents=True)
        save_json(marker, manifest)
    for _, _, _, dest in items:
        dest.mkdir(parents=True, exist_ok=True)
    return spec, items, seeds, out


def parallel(items, task, workers, *args):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(task, item, *args):item[3] for item in items}
        for i, job in enumerate(as_completed(jobs), 1):
            if job.exception() is not None:
                for other in jobs:
                    other.cancel()
            dest = jobs[job]
            print(task.__name__, i, dest.parent.name, dest.name, job.result(), flush=True)


def run(args):
    require(args.workers > 0, "worker count")
    spec, items, seeds, out = prepare(args)
    if args.stage in ("all", "sample"):
        parallel(items, measure, args.workers)
    if args.stage in ("all", "sample", "direct"):
        parallel(items, raw_profiles, args.workers)
    if args.stage in ("all", "screen"):
        from .ptz_mounts import screen
        screen(items, seeds, out, args.workers)
    if args.stage in ("all", "refit"):
        from .ptz_mounts import refit
        refit(items, spec, out, args.workers)
    if args.stage in ("all", "report"):
        from .ptz_evidence_report import same_pixels, material_summary, write_results
        parallel(items, same_pixels, args.workers, spec["targets"])
        material = material_summary(items, spec, out)
        save_json(out/"material_summary.json", material)
        write_results(items, spec, out, material)
    return 0



def raw_profiles(item):
    """Rescan through each original row, at its own azimuth, not at the nearest polar sample."""
    import cv2
    import numpy as np
    from .ptz_inputs import frames, cameras
    from .ptz_geometry import field
    from .ptz_materials import collect, crossing_positions, OFFSETS, SIGN, READERS, LAYERS
    from .ptz_pixels import people
    from rinkspace.session.ptz_experiment import save_arrays
    w, src, _, dest = item
    output, done = dest/"direct.npz", dest/"direct.json"
    key = dict(code=digest(Path(__file__)), edges=digest(dest/"edges.json"))
    if done.is_file() and output.is_file():
        old = read(done)
        if old["key"] == key and digest(output) == old["sha256"]:
            return "cached"
    cv2.setNumThreads(1)
    with np.load(dest/"matches.npz") as m, np.load(src/"ice.npz") as g, np.load(src/"rows.npz") as a:
        rows, layer, house = m["rows"], m["layer"], m["house"]
        frame, direct_uv = m["frame"], a["uv"][rows]
        ice = np.searchsorted(g["index"], rows)
        require(np.array_equal(g["index"][ice], rows), "unmatched ice observation")
        xy = g["xy"][ice]
    with np.load(dest/"material.npz") as z:
        layout = z["layout"]
    c = cameras(w)[0]
    f = field(w)
    cm = w["metres"]*100
    r = xy-layout[house, :2]
    radius = np.linalg.norm(r, axis=1)
    direction = r/np.maximum(radius[:, None], 1e-12)
    signs = SIGN[layer]
    step = OFFSETS[layer, 25]
    data = np.empty((len(rows), 49, 3), np.float16)
    flags = np.full(len(rows), 255, np.uint8)
    boxes, _ = people(w, c.pts)
    groups = {}
    ix = np.argsort(frame)
    for sub in np.split(ix, np.flatnonzero(np.diff(frame[ix]))+1):
        if len(sub):
            groups[frame[sub[0]]] = sub
    worst = 0.
    if groups:
        first = min(groups)
        for k, planes, _ in frames(w, c.pts[first:max(groups)+1]):
            i = first+k
            if i not in groups:
                continue
            use = groups[i]
            world = np.zeros((len(use), 49, 3))
            world[:, :, :2] = xy[use, None]+direction[use, None]*OFFSETS[layer[use], :, None]/cm
            p = c.project(f.core, np.full(world.size//3, i), world.reshape(-1, 3))
            uv = p["uv"].reshape(1, len(use), 49, 2)
            err = np.linalg.norm(uv[0, :, 24]-direct_uv[use], axis=1)
            require(np.isfinite(err).all() and err.max() < .0001, "raw pixel did not round-trip")
            worst = max(worst, float(err.max()))
            value, status, _ = collect(planes, boxes[i]+w["hud"], uv.astype(np.float32),
                                       p["status"].reshape(1, len(use), 49))
            data[use], flags[use] = value[0], status[0]
    require(not np.any(flags == 255), "missing raw profile")
    flags[radius*cm <= OFFSETS[layer, -1]] |= 8
    offset = np.full((len(rows), len(READERS)), np.nan, np.float32)
    active = np.flatnonzero(flags == 0)
    for start in range(0, len(active), 12000):
        part = active[start:start+12000]
        v = data[part].astype(np.float32)
        st = step[part]
        signals = crossing_positions(v[:, :, 0], signs[part], st, 7.)
        small = crossing_positions(v[:, 6:-6, 0], signs[part], st, 7.)[:, 1]
        change = np.median(v[:, -6:, 1:], axis=1)-np.median(v[:, :6, 1:], axis=1)
        col = abs(change).argmax(axis=1)
        ids = np.arange(len(col))
        chroma = crossing_positions(v[ids, :, col+1], np.sign(change[ids, col]), st, 6.)[:, 1]
        offset[part] = np.c_[signals, small, chroma]
    save_arrays(output, rows=rows, frame=frame, pts=c.pts[frame], flags=flags, yuv=data, readers=READERS,
                layers=LAYERS, layer=layer, house=house, offset=offset)
    save_json(done, dict(key=key, sha256=digest(output), n=len(rows), worst_uv=worst))
    return len(rows), len(active)
