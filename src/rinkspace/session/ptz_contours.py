"""Bind a contour measurement experiment to the unchanged long-line replay."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_contours as reader, ptz_lane_report, ptz_identity_report as replay
from ..review import ptz_geometry, ptz_profiles, ptz_ice_segments, ptz_pixels, ptz_stripe_tracks, ptz_inputs
from ..review.ptz_audit import save_json
from ..review.ptz_identity_page import read_rows
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_lanes as parent, ptz_continuity, ptz_direction, ptz_identity
from .ptz_arc_review import control
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.lanes, args.out))
    require(args.workers > 0 and src.is_relative_to(root) and out.is_relative_to(root)
            and not src.is_relative_to(out) and not out.is_relative_to(src), "separate data paths required")
    m, bind = read(src/"manifest.json"), read(src/"bindings.json")
    require(m["binding"] == digest(src/"bindings.json") and m["report_code"] == digest(Path(ptz_lane_report.__file__)),
            "changed lanes binding")
    for name in ("summary.json", "shots.csv", "rows.csv", "matched_alerts.csv", "frames.csv"):
        require(digest(src/name) == m["reports"][name], "changed baseline "+name)
    prior, _ = parent.setup(SimpleNamespace(spec=args.spec, crossview=Path(bind["crossview"]), focus=bind["focus"],
                                            out=src, resume=True, workers=args.workers))
    rows = defaultdict(list)
    for v in read_rows(src/"rows.csv"):
        rows[v["programme"]+"/"+v["shot"]].append(v)
    focus = sorted(set(args.focus or []))
    config = dict(lanes=str(src), manifest=digest(src/"manifest.json"), focus=focus,
                  reader=signature(reader, ptz_geometry, ptz_profiles, ptz_ice_segments, ptz_pixels,
                                   ptz_stripe_tracks, ptz_inputs))
    tasks = []
    for old in prior:
        prev, folder, key, spec = old[1]
        tag = key["tag"]
        item = prev[0]
        w = item[0][0][0][0]
        meta = m["shots"][tag]
        require(meta["packet"] == w["packet_sha256"] and meta["source"] == w["source_sha256"]
                and meta["camera"] == w["camera_sha256"] and meta["field"] == w["field"]
                and meta["tb"] == w["tb"], "cohort mismatch "+tag)
        scope = control(old[1]) if meta["reused"] else folder
        for base in (scope, item[1], item[0][1], item[0][0][1], *item[0][0][0][1:4]):
            require(not out.is_relative_to(base.parents[1]) and not base.parents[1].is_relative_to(out),
                    "overlapping input")
        require((out/tag).resolve().is_relative_to(out), "unsafe path")
        group = rows.pop(tag, [])
        sel = reader.targets(group, item[3])
        for i, p, label in sel:
            require(any(int(v["frame"]) == i and int(v["rival"]) == p and int(v["pts"]) ==
                        meta["pts"][0]+w["step"]*i for v in group), "frame mismatch")
        current = ((item, scope, *prev[2:]), out/tag, dict(tag=tag, previous=meta), spec)
        tasks.append((old, current, config, sel))
    require(not rows and len(tasks) == len(m["shots"]) and set(focus) <= {a[1][2]["tag"] for a in tasks if a[3]},
            "incomplete cohort")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and config == read(out/"bindings.json"),
                "use new output or resume identical source")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return tasks, out


def verify(task):
    old, current, _, _ = task
    parent.verify(old)
    meta = current[2]["previous"]
    for name, sha in meta["hashes"].items():
        require(digest(old[1][1]/(name+".npz")) == sha, "prior data "+name)
    scope = current[0][1]
    require(digest(Path(meta["trial"])) == meta["trial_sha256"]
            and valid(scope, "replay", replay.replay_key(scope, read(scope/"replay.json")["arms"])),
            "changed prior fit")


def worker(task, stage):
    cv2.setNumThreads(1)
    verify(task)
    _, current, _, targets = task
    if not targets:
        return None
    item, dest, key = current[0][0], current[1], current[2]
    stamp = dict(binding=digest(dest.parents[1]/"bindings.json"), tag=key["tag"], count=len(targets))
    if not valid(dest, "profiles", stamp):
        require(stage == "read", "missing measurements")
        dest.mkdir(exist_ok=True, parents=True)
        shot, _ = ptz_direction.read_shot(item[0][0])
        a = reader.capture(item[0], shot, targets, item[3])
        ptz_identity.save(dest, "profiles", stamp, a, exposures=int(a["sampled"].sum()))
    if stage == "read":
        return len(targets), read(dest/"profiles.json")["exposures"]
    return process(current, stage)


def assemble(item, change):
    """Recreate the prior solver population, with every original row, before adding any contour."""
    job = item[0]
    shot, e = ptz_direction.read_shot(job[0])
    ptz_identity.overlay(shot, e, change)
    n, weight = shot.n, shot.weight.copy()
    for folder, name in ((job[0][1], "tracks"), (job[1], "border")):
        ptz_direction.extend(shot, load_file(folder/(name+".npz")))
    require(np.array_equal(weight, np.r_[shot.weight[:n], shot.weight[shot.n:]]) and (shot.weight > 0).all(),
            "original factor loss")
    return shot, e


def add(shot, links):
    n, weight = shot.n, shot.weight.copy()
    ptz_direction.extend(shot, links)
    require(shot.n == n+links["accepted"].sum() and (shot.weight > 0).all()
            and np.array_equal(np.r_[shot.weight[:n], shot.weight[shot.n:]], weight), "contour factor loss")


def fit(item, dest, name, change, links, key):
    from . import ptz_limits, ptz_experiment
    shot, e = assemble(item, change)
    add(shot, links)
    if name == "free":
        delta = np.zeros(shot.ng+4)
        normals = dict(rig=shot.c.rig, seed=shot.c.ctrl,
                       conditional=np.zeros((shot.motion.shape[1], len(delta)+1)))
        ptz_experiment.local_step(shot, dest, name, delta, normals, key["change"])
        save_json(dest/"free.json", dict(key=key, sha256=digest(dest/"free.npz")))
    else:
        result = ptz_limits.solve(shot, e)
        with np.load(dest/"free.npz") as prior:
            require(np.isclose(result["initial"], prior["initial"], rtol=1.e-9), "different initial cost")
        ptz_identity.save(dest, name, key, result, rows=len(shot.idx), contours=int(links["accepted"].sum()))


def process(current, stage):
    from ..review import ptz_contour_policy as policy
    from . import ptz_limits, ptz_experiment
    (item, scope, *_), dest, *_ = current
    token = dict(profiles=digest(dest/"profiles.json"), runner=digest(Path(__file__)),
                 code=signature(policy, ptz_identity, ptz_direction), baseline=digest(scope/"change.npz"))
    if not all(valid(dest, name, token) for name in ("links", "change")):
        require(stage == "fit", "missing contour decision")
        change = load_file(scope/"change.npz")
        shot, _ = assemble(item, change)
        links = policy.assess(shot, load_file(dest/"profiles.npz"))
        ptz_identity.save(dest, "links", token, links)
        ptz_identity.save(dest, "change", token, change)
        del shot
    else:
        links, change = (load_file(dest/(name+".npz")) for name in ("links", "change"))
    result = (int(links["observed"].sum()), int(links["accepted"].sum()))
    if not result[1]:
        return result
    names = ["free", "limited"]
    for name in names:
        key = dict(change=digest(dest/"change.json"), links=digest(dest/"links.json"), arm=name,
                   code=signature(ptz_limits, ptz_experiment))
        if not valid(dest, name, key):
            require(stage == "fit", "missing fit "+name)
            fit(item, dest, name, change, links, key)
    if stage == "report":
        return replay.evaluate((item[0], dest, *item[2:]), change, names)
    return result


def publish(tasks, out):
    from ..review.ptz_contour_report import publish as report
    report(tasks, out)


def run(args):
    tasks, out = setup(args)
    return ptz_continuity.run_stages(args, tasks, out, worker, publish)
