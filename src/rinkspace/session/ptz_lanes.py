"""Run a complete line audit from a signed cross-programme replay."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2

from rinkspace.storage import AssetStore
from ..review import ptz_crossview_report as baseline, ptz_lanes as lanes, ptz_identity_report as replay
from ..review import ptz_geometry, ptz_ice_segments, ptz_profiles, ptz_quality, ptz_stripe_tracks
from ..review.ptz_audit import save_json
from ..review.ptz_identity_page import read_rows
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_quality_replay import trial
from ..review.ptz_revision_page import load_file
from . import ptz_crossview as parent, ptz_continuity, ptz_direction, ptz_identity
from .ptz_arc_review import control
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/p).resolve() for p in (args.crossview,args.out))
    require(src.is_relative_to(root) and out.is_relative_to(root) and args.workers > 0, "data paths required")
    manifest, bind = read(src/"manifest.json"), read(src/"bindings.json")
    require(digest(src/"bindings.json") == manifest["binding"]
            and digest(Path(baseline.__file__)) == manifest["report_code"], "crossview binding")
    for name in ("summary.json","shots.csv","matched_alerts.csv","history.csv"):
        require(digest(src/name) == manifest["reports"][name], "changed input "+name)
    prior, _ = parent.setup(SimpleNamespace(spec=args.spec, junctions=Path(bind["junctions"]),
                           focus=bind["focus"], out=src, resume=True, workers=args.workers))
    policy = prior[0][1][0][0][3]
    labels = set(policy["priority"]) - set(policy["stripes"]) - {read(args.spec)["circle"]}
    selection = defaultdict(list)
    for v in read_rows(src/"matched_alerts.csv"):
        if (v["candidate"],v["against"],v["evidence"]) == ("trial","absolute","supported") and v["label"] in labels:
            selection[baseline.tag(v)].append(v)
    focus = sorted(set(args.focus or []))
    require(selection and set(focus) <= selection.keys() and len(manifest["shots"]) == len(prior), "cohort mismatch")
    config = dict(crossview=str(src), manifest=digest(src/"manifest.json"), focus=focus, labels=sorted(labels),
                  reader=signature(lanes,ptz_ice_segments,ptz_quality,ptz_geometry,ptz_profiles,ptz_stripe_tracks))
    tasks = []
    for old in prior:
        prev, folder, key, spec = old[1]
        tag = key["tag"]
        meta = manifest["shots"][tag]
        w = prev[0][0][0][0][0]
        require(meta["packet"] == w["packet_sha256"] and meta["camera"] == w["camera_sha256"]
                and meta["field"] == w["field"] and meta["source"] == w["source_sha256"]
                and meta["tb"] == w["tb"] and prev[0][3] == policy, "incompatible shot "+tag)
        item = prev[0]
        for base in (folder, old[0][1][1], old[0][0][1][1], old[0][0][0][1],
                     old[0][0][0][0][1], item[1], item[0][1], item[0][0][1], *item[0][0][0][1:4]):
            require(not out.is_relative_to(base.parents[1]) and not base.parents[1].is_relative_to(out),
                    "overlapping data roots")
        require((out/tag).resolve().is_relative_to(out), "unsafe shot path")
        scope = control(old[1]) if meta["reused"] else folder
        last = dict(meta,reused=False,limited=meta["trial"],limited_sha256=meta["trial_sha256"])
        current = ((item,scope,*prev[2:]), out/tag, dict(tag=tag,previous=last), spec)
        tasks.append((old,current,config,selection.pop(tag,[])))
    require(not selection, "unbound alerts")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "resume with identical inputs or use a new output")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json",config)
    return tasks,out


def verify(task):
    old,current,_,_ = task
    parent.verify(old)
    meta = current[2]["previous"]
    for name,sha in meta["hashes"].items():
        require(digest(old[1][1]/(name+".npz")) == sha, "changed input "+name)
    scope = control(current)
    require(digest(Path(meta["trial"])) == meta["trial_sha256"] and
            valid(scope,"replay",replay.replay_key(scope,read(scope/"replay.json")["arms"])), "changed prior trial")


def worker(task,stage):
    cv2.setNumThreads(1)
    verify(task)
    _,current,config,alerts = task
    item, dest, key = current[0][0], current[1], current[2]
    if not alerts:
        require(not (dest/"links.npz").exists(), "unexpected proposed change")
        return None
    job, _, _, spec, _ = item
    w = job[0][0][0]
    stamp = dict(binding=digest(dest.parents[1]/"bindings.json"),tag=key["tag"],alerts=len(alerts))
    if not valid(dest,"profiles",stamp):
        require(stage == "read", "missing profiles")
        dest.mkdir(exist_ok=True,parents=True)
        shot,e = ptz_direction.read_shot(job[0])
        d = lanes.population(w,control(current),alerts,shot,e)
        previous = trial(shot.c,Path(key["previous"]["trial"]))
        lanes.nominate(shot,previous,d,spec,w["metres"])
        a = lanes.capture(job,shot,d)
        ptz_identity.save(dest,"profiles",stamp,a,exposures=int(a["sampled"].sum()),rows=len(a["row"]))
    if stage == "read":
        meta = read(dest/"profiles.json")
        return len(alerts),meta["rows"],meta["exposures"]
    return process(current,stage)

def process(current,stage):
    from ..review import ptz_lane_policy as policy, ptz_continuity, ptz_junctions, ptz_identity_policy
    from . import ptz_limits, ptz_experiment
    item,dest = current[0][0], current[1]
    token = dict(profiles=digest(dest/"profiles.json"), runner=digest(Path(__file__)),
                 code=signature(policy,ptz_continuity,ptz_junctions,ptz_identity_policy,ptz_identity))
    if not all(valid(dest,name,token) for name in ("links","change")):
        require(stage == "fit", "missing decision")
        shot,e = ptz_direction.read_shot(item[0][0])
        before = load_file(control(current)/"change.npz")
        ptz_identity.overlay(shot,e,before)
        z,change = policy.assess(shot,e,before,load_file(dest/"profiles.npz"))
        for name,data in (("links",z),("change",change)):
            ptz_identity.save(dest,name,token,data)
    else:
        z,change = (load_file(dest/(k+".npz")) for k in ("links","change"))
    result = tuple(int((z["action"] == k).sum()) for k in ("replace","soft"))
    if sum(result) == 0:
        return result
    trial_item = (item[0],dest,*item[2:])
    names = ["free","limited"]
    for name in names:
        key = dict(change=digest(dest/"change.json"),arm=name,
                   code=signature(ptz_identity,ptz_limits,ptz_direction,ptz_experiment))
        if not valid(dest,name,key):
            require(stage == "fit", "missing independent fit "+name)
            ptz_identity.solve(trial_item,name,change,key)
    if stage == "report":
        return replay.evaluate(trial_item,change,names)
    return result

def publish(tasks,out):
    from ..review.ptz_lane_report import publish as report
    report(tasks,out)


def run(args):
    tasks,out = setup(args)
    return ptz_continuity.run_stages(args,tasks,out,worker,publish)
