"""Check follow-up windows on the source clock, then replay whole-shot PTZ alternatives."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_ice_segments as reader, ptz_identity_page as prior, ptz_identity_report as baseline
from ..review import ptz_profiles, ptz_quality
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_identity as parent


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.identity, args.out))
    require(src.is_relative_to(root) and out.is_relative_to(root) and not out.is_relative_to(src)
            and not src.is_relative_to(out) and args.workers > 0, "identity and output roots")
    binding = read(src/"bindings.json")
    manifest = read(src/"manifest.json")
    require(manifest["binding"] == digest(src/"bindings.json")
            and manifest["report_code"] == digest(Path(prior.__file__)), "identity report binding")
    for name in ("peaks.csv", "followup.csv", "summary.json", "original_alerts.csv", "matched_alerts.csv"):
        require(digest(src/name) == manifest["reports"][name], "stale report "+name)
    items, _ = parent.setup(SimpleNamespace(spec=args.spec, policy=args.policy, guard=Path(binding["guard"]),
                                           out=src, resume=True, workers=args.workers))
    require(len(items) == len(manifest["shots"]), "incomplete identity run")
    records = defaultdict(list)
    for v in prior.read_rows(src/"followup.csv"):
        if int(v["stable"]) >= 3:
            records[v["programme"]+"/"+v["shot"]].append(v)
    config = dict(identity=str(src), manifest=digest(src/"manifest.json"), scope="stable_triplets")
    tasks = []
    for item in items:
        job, orig, key, policy, _ = item
        tag = key["tag"]
        meta = manifest["shots"][tag]
        require(meta["input"] == key["stamp"] and meta["packet"] == job[0][2]["packet"]
                and meta["keep_camera"] == job[0][0][0]["camera_sha256"], "foreign shot "+tag)
        for folder in (job[1], job[0][1], *job[0][0][1:4]):
            folder = folder.parents[1]
            require(not out.is_relative_to(folder) and not folder.is_relative_to(out), "overlap with source")
        require((out/tag).resolve().is_relative_to(out), "shot output")
        targets = records.pop(tag, [])
        token = dict(context=config, tag=tag, files=meta["hashes"], reader=signature(reader, ptz_profiles, ptz_quality))
        tasks.append((item, out/tag, token, targets))
    require(not records and any(t[3] for t in tasks), "missing follow-up shots")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "choose a new path or resume the same identity inputs")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return tasks, out


def signature(*modules):
    return {Path(m.__file__).name:digest(Path(m.__file__)) for m in modules}


def verify(task):
    item, dest, key, _ = task
    parent.verify(item)
    folder = item[1]
    require(valid(folder, "materials", item[2]), "source observations")
    arms = read(folder/"replay.json")["arms"]
    require(valid(folder, "replay", baseline.replay_key(folder, arms)), "old replay")
    for name, sha in key["files"].items():
        require(digest(folder/(name+".npz")) == sha, "identity hash "+name)
    dest.mkdir(exist_ok=True, parents=True)


def worker(task, stage):
    item, dest, key, records = task
    cv2.setNumThreads(1)
    verify(task)
    if not records:
        return "unchanged"
    if not valid(dest, "profiles", key):
        require(stage == "read", "missing segment samples")
        data = reader.capture(item, records)
        parent.save(dest, "profiles", key, data, windows=len(records))
        return len(records), int(data["sampled"].sum()), int(data.get("live", np.empty(0)).sum())
    if stage == "read":
        return "cached"
    return process(task, stage)


def run(args):
    tasks, out = setup(args)
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        workers = min(args.workers, 2) if stage == "fit" else args.workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, t, stage):t[1] for t in tasks}
            for future in as_completed(futures):
                result = future.result()
                if result != "unchanged":
                    print(stage, futures[future].relative_to(out), result, flush=True)
        if stage == "report":
            from ..review.ptz_segment_report import report
            report(tasks, out)
    return 0


def process(task, stage):
    from ..review import ptz_segment_links, ptz_mounts, ptz_identity_policy, ptz_geometry
    from . import ptz_limits, ptz_direction, ptz_experiment
    item, dest, _, _ = task
    token = dict(profiles=digest(dest/"profiles.json"),
                 code=signature(ptz_segment_links, ptz_mounts, ptz_identity_policy, ptz_geometry, parent))
    if not valid(dest, "links", token) or not valid(dest, "change", dict(links=digest(dest/"links.json"))):
        require(stage == "fit", "missing segment decisions")
        change, links = ptz_segment_links.analyze(task)
        parent.save(dest, "links", token, links)
        parent.save(dest, "change", dict(links=digest(dest/"links.json")), change)
    else:
        links, change = load_file(dest/"links.npz"), load_file(dest/"change.npz")
    counts = [int((links["action"] == name).sum()) for name in ("replace", "soft")]
    if not sum(counts):
        return "reuse"
    trial = (item[0], dest, *item[2:])
    names = ["free", "limited"]
    for name in names:
        key = dict(change=digest(dest/"change.json"), arm=name,
                   code=signature(parent, ptz_limits, ptz_direction, ptz_experiment))
        if not valid(dest, name, key):
            require(stage == "fit", "missing fit "+name)
            parent.solve(trial, name, change, key)
    if stage == "fit":
        return counts
    return baseline.evaluate(trial, change, names)
