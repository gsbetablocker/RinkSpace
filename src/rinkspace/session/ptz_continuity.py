"""Trace interrupted ice bands and compare whole-shot alternatives from an arc-review run."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_arc_report as report, ptz_arc_policy
from ..review import ptz_continuity as policy, ptz_stripe_tracks as reader
from ..review import ptz_ice_segments, ptz_identity_policy, ptz_identity_report as replay
from ..review import ptz_profiles, ptz_quality, ptz_geometry, ptz_mounts
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_arc_review as parent, ptz_identity, ptz_direction, ptz_limits, ptz_experiment
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/path).resolve() for path in (args.review, args.out))
    require(src.is_relative_to(root) and out.is_relative_to(root) and not out.is_relative_to(src)
            and not src.is_relative_to(out) and args.workers > 0, "separate data roots required")
    binding, manifest = read(src/"bindings.json"), read(src/"manifest.json")
    require(manifest["binding"] == digest(src/"bindings.json")
            and manifest["report_code"] == digest(Path(report.__file__)), "arc report mismatch")
    for name in ("summary.json", "shots.csv", "rows.csv", "matched_alerts.csv", "targets.csv"):
        require(digest(src/name) == manifest["reports"][name], "stale arc report "+name)
    tasks, _ = parent.setup(SimpleNamespace(spec=args.spec, segments=Path(binding["segments"]),
                                           out=src, resume=True, workers=args.workers))
    studies = manifest["studies"]["primary"]
    require(len(tasks) == len(studies), "incomplete arc run")
    focus = sorted(set(args.focus or []))
    config = dict(review=str(src), manifest=digest(src/"manifest.json"), focus=focus,
                  reasons=list(reader.REASONS))
    results = []
    for task in tasks:
        prev, folder, key, spec, *_ = task
        item, segments, *_ = prev
        tag = key["tag"]
        w = item[0][0][0][0]
        meta = studies[tag]
        require(meta["packet"] == w["packet_sha256"] and meta["source"] == w["source_sha256"]
                and meta["camera"] == w["camera_sha256"] and meta["field"] == w["field"]
                and meta["tb"] == w["tb"], "foreign trial "+tag)
        for base in (segments, item[1], item[0][1], item[0][0][1], *item[0][0][0][1:4]):
            folder_root = base.parents[1]
            require(not out.is_relative_to(folder_root) and not folder_root.is_relative_to(out), "overlap")
        require((out/tag).resolve().is_relative_to(out), "unsafe shot path")
        target = parent.control(task) if meta["reused"] else folder
        # A replay task always points to the exact previous observation package, independently of
        # which upstream pass most recently changed its camera.
        prior = dict(meta, reused=False, limited=meta["trial"], limited_sha256=meta["trial_sha256"])
        adapted = ((item, target, *prev[2:]), out/tag, dict(tag=tag, previous=prior), spec)
        results.append((task, adapted, config))
    require(set(focus).issubset(studies), "unknown focus shot")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "use a new output or resume with identical inputs")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return results, out


def verify(task):
    source, current, config = task
    _, folder, key, spec, *_ = source
    meta = current[2]["previous"]
    parent.previous.verify(source[0])
    for name, sha in key["previous"]["hashes"].items():
        require(digest(source[0][1]/(name+".npz")) == sha, "stale segment result "+name)
    for name, sha in meta["hashes"].items():
        require(digest(folder/(name+".npz")) == sha, "stale arc result "+name)
    require(digest(Path(meta["trial"])) == meta["trial_sha256"], "stale arc camera")
    scope = parent.control(current)
    arms = read(scope/"replay.json")["arms"]
    require(valid(scope, "replay", replay.replay_key(scope, arms)), "stale reference replay")
    if not meta["hashes"]:
        return None
    require(valid(folder, "profiles", key), "stale source or feedback")
    z = load_file(folder/"links.npz")
    positions = np.flatnonzero(np.isin(z["verdict"], reader.REASONS))
    if not len(positions):
        return None
    require(z["auto"][positions].all() and (z["action"][positions] == "keep").all(), "nonautomatic input")
    return z, positions


def sample(task, prior, positions, stage):
    _, current, config = task
    job, dest, key = current[0][0][0], current[1], current[2]
    stamp = dict(reference=config["manifest"], tag=key["tag"], rows=prior["row"][positions].tolist(),
                 code=signature(reader, ptz_ice_segments, ptz_profiles, ptz_quality, ptz_geometry))
    dest.mkdir(exist_ok=True, parents=True)
    for name, offset in (("grid", 0.), ("minus", -18.), ("plus", 18.)):
        token = dict(stamp, offset=offset)
        if not valid(dest, name, token):
            require(stage == "read", "missing native grid "+name)
            a = reader.capture(job, prior, positions, offset)
            ptz_identity.save(dest, name, token, a, exposures=int(a["sampled"].sum()))
    return stamp


def classify(task, prior, positions, stage):
    source, current, _ = task
    item, dest = current[0][0], current[1]
    key = dict(grids=[digest(dest/(name+".json")) for name in ("grid", "minus", "plus")],
               code=signature(policy, ptz_arc_policy, ptz_identity_policy, ptz_mounts, ptz_geometry, ptz_identity))
    if all(valid(dest, name, key) for name in ("profiles", "links", "change")):
        return load_file(dest/"change.npz"), load_file(dest/"links.npz")
    require(stage == "fit", "missing temporal decisions")
    before = load_file(parent.control(current)/"change.npz")
    job, _, _, spec, _ = item
    shot, e = ptz_direction.read_shot(job[0])
    ptz_identity.overlay(shot, e, before)
    red = np.array([spec["stripes"][shot.names[p]] == "red" for p in prior["rival"][positions]])
    with np.load(source[1]/"profiles.npz") as pack:
        src = {k:pack[k] for k in ("ids", "frame", "uv", "station", "path", "strong", "circle",
                                  "origin_row", "source_packet", "source_row", "family", "admission_reason")}
    grid = load_file(dest/"grid.npz")
    profiles, z, change = policy.assess(shot, e, current[2]["previous"]["limited"], prior, src, before, grid, red)
    for name in ("minus", "plus"):
        a = load_file(dest/(name+".npz"))
        require(np.array_equal(a["times"], grid["times"]) and np.array_equal(a["positions"], positions)
                and np.array_equal(a["row"], z["row"]), "offset control alignment")
        pixel = before["original"][z["ids"]]+a["offset"]*a["normal"][:, reader.HALO, reader.CENTRE]
        test = policy.classify(a, policy.track(a, pixel), prior, pixel, red)
        z[name] = test["verdict"]
        del a
    for name, data in (("profiles", profiles), ("links", z), ("change", change)):
        ptz_identity.save(dest, name, key, data)
    return change, z


def worker(task, stage):
    cv2.setNumThreads(1)
    result = verify(task)
    if result is None:
        return None
    prior, positions = result
    sample(task, prior, positions, stage)
    current = task[1]
    if stage == "read":
        return len(positions), read(current[1]/"grid.json")["exposures"]
    change, links = classify(task, prior, positions, stage)
    return replay_changes(current, change, links, stage)


def replay_changes(current, change, links, stage):
    """Refit a revised observation package and replay both arms at native times."""
    item, dest = current[0][0], current[1]
    total = int((links["action"] == "replace").sum())
    controls = [int((links[k] == "stripe").sum()) for k in ("minus", "plus")]
    if not total:
        return total, controls
    trial = (item[0], dest, *item[2:])
    names = ["free", "limited"]
    for name in names:
        key = dict(change=digest(dest/"change.json"), arm=name,
                   code=signature(ptz_identity, ptz_limits, ptz_direction, ptz_experiment))
        if not valid(dest, name, key):
            require(stage == "fit", "missing independent fit "+name)
            ptz_identity.solve(trial, name, change, key)
    if stage == "fit":
        return total, controls
    return replay.evaluate(trial, change, names)


def run(args):
    from ..review.ptz_continuity_report import publish
    return run_stages(args, *setup(args), worker, publish)


def run_stages(args, tasks, out, process, publish):
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        workers = min(args.workers, 2) if stage == "fit" else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(process, task, stage):task[1][2]["tag"] for task in tasks}
            for future in as_completed(jobs):
                value = future.result()
                if value is not None:
                    print(stage, jobs[future], value, flush=True)
        if stage == "report":
            publish(tasks, out)
    return 0
