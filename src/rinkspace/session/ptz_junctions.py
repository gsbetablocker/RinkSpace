"""Sample and replay the unresolved crossing rows of an interrupted-stripe review."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_continuity_report as upstream, ptz_continuity, ptz_arc_policy
from ..review import ptz_ice_segments, ptz_geometry, ptz_profiles, ptz_identity_policy, ptz_quality
from ..review import ptz_stripe_tracks as reader, ptz_identity_report as replay, ptz_compare
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import cameras, digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_continuity as parent, ptz_direction, ptz_identity
from .ptz_arc_review import control
from .ptz_segments import signature

GRIDS = (("grid", 0.), ("minus", -18.), ("plus", 18.))


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/path).resolve() for path in (args.continuity, args.out))
    require(src.is_relative_to(root) and out.is_relative_to(root) and not out.is_relative_to(src)
            and not src.is_relative_to(out) and args.workers > 0, "separate data roots required")
    binding, manifest = read(src/"bindings.json"), read(src/"manifest.json")
    require(manifest["binding"] == digest(src/"bindings.json")
            and manifest["report_code"] == digest(Path(upstream.__file__)), "continuity report mismatch")
    for name in ("summary.json", "shots.csv", "junctions.csv", "history.csv", "history_targets.csv",
                 "rows.csv", "matched_alerts.csv", "pending.csv"):
        require(digest(src/name) == manifest["reports"][name], "stale report "+name)
    tasks, _ = parent.setup(SimpleNamespace(spec=args.spec, review=Path(binding["review"]), out=src,
                                            resume=True, workers=args.workers, focus=binding["focus"]))
    studies = manifest["shots"]
    selected = defaultdict(list)
    for v in upstream.read_rows(src/"junctions.csv"):
        selected[upstream.tag(v)].append(v)
    focus = sorted(set(args.focus or []))
    require(len(tasks) == len(studies) and selected and set(focus) <= selected.keys(), "incomplete or empty cohort")
    config = dict(continuity=str(src), manifest=digest(src/"manifest.json"), focus=focus)
    results = []
    for old in tasks:
        prev, folder, key, spec = old[1]
        item = prev[0]
        tag = key["tag"]
        w = item[0][0][0][0]
        meta = studies[tag]
        require(meta["packet"] == w["packet_sha256"] and meta["source"] == w["source_sha256"]
                and meta["camera"] == w["camera_sha256"] and meta["field"] == w["field"]
                and meta["tb"] == w["tb"], "foreign trial "+tag)
        for base in (old[0][1], old[0][0][1], item[1], item[0][1], item[0][0][1], *item[0][0][0][1:4]):
            require(not out.is_relative_to(base.parents[1]) and not base.parents[1].is_relative_to(out), "overlap")
        require((out/tag).resolve().is_relative_to(out), "unsafe shot path")
        scope = control(old[1]) if meta["reused"] else folder
        prior = dict(meta, reused=False, limited=meta["trial"], limited_sha256=meta["trial_sha256"])
        adapted = ((item, scope, *prev[2:]), out/tag, dict(tag=tag, previous=prior), spec)
        results.append((old, adapted, config, selected.pop(tag, [])))
    require(not selected, "unknown junction shots")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "use a new output or resume with identical inputs")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return results, out


def verify(task):
    old, current, _, rows = task
    parent.verify(old)
    meta = current[2]["previous"]
    for name, sha in meta["hashes"].items():
        require(digest(old[1][1]/(name+".npz")) == sha, "stale previous result "+name)
    require(digest(Path(meta["trial"])) == meta["trial_sha256"], "stale previous camera")
    scope = control(current)
    require(valid(scope, "replay", replay.replay_key(scope, read(scope/"replay.json")["arms"])), "stale replay")
    if not rows:
        require(not (current[1]/"links.npz").exists(), "unexpected junction decisions")
        return None
    prior = load_file(old[0][1]/"links.npz")
    keys = np.array([int(v["row"]) for v in rows])
    j = np.searchsorted(prior["row"], keys)
    require(len(np.unique(keys)) == len(keys) and np.array_equal(prior["row"][j], keys)
            and np.array_equal(prior["pts"][j], [int(v["pts"]) for v in rows])
            and np.array_equal(prior["rival"][j], [int(v["rival"]) for v in rows])
            and (prior["action"][j] == "keep").all() and prior["auto"][j].all(), "unbound row")
    return prior, j


def plan(job, prior, j, rows):
    """One station grid per carrier at each junction, plus the original stripe stations."""
    w = job[0][0][0]
    f, c = ptz_geometry.field(w), cameras(w)[0]
    keys = np.array([[int(v[k]) for k in ("pts", "rival", "crossing_path")] for v in rows])
    cases, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    station = []
    for _, p, q in cases:
        a, b = (f.paths[f.keys[k]]["parameters"] for k in (p, q))
        station.extend([ptz_compare.lines_intersect(a, b), ptz_compare.lines_intersect(b, a)])
    require(None not in station, "paths do not cross on the ice")
    pts = np.repeat(cases[:, 0], 2)
    grid = dict(row=np.r_[-1-np.arange(len(pts)), prior["row"][j]], rival=np.r_[cases[:, 1:].ravel(), keys[:, 1]],
                station=np.r_[station, prior["station"][j]], pts=np.r_[pts, keys[:, 0]],
                frame=np.r_[np.searchsorted(c.pts, pts), prior["frame"][j]])
    return grid, cases, group


def sample(task, prior, j, stage):
    _, current, config, rows = task
    job, dest, key = current[0][0][0], current[1], current[2]
    grid, cases, group = plan(job, prior, j, rows)
    stamp = dict(reference=config["manifest"], tag=key["tag"], cases=cases.tolist(), group=group.tolist(),
                 grid={k:v.tolist() for k, v in grid.items()},
                 code=signature(reader, ptz_ice_segments, ptz_profiles, ptz_geometry, ptz_compare, ptz_quality))
    dest.mkdir(exist_ok=True, parents=True)
    for name, offset in GRIDS:
        token = dict(stamp, offset=offset)
        if not valid(dest, name, token):
            require(stage == "read", "missing native grid "+name)
            a = reader.capture(job, grid, np.arange(len(grid["row"])), offset)
            if offset == 0.:
                xy = [[float(v["projection_x"]), float(v["projection_y"])] for v in rows]
                require(np.allclose(a["base"][2*group, reader.HALO, reader.CENTRE], xy, rtol=0, atol=.001),
                        "nomination projection mismatch")
            ptz_identity.save(dest, name, token, dict(a, cases=cases, group=group), exposures=int(a["sampled"].sum()))
    return len(cases)


def classify(task, prior, j, stage):
    from ..review import ptz_junctions as policy
    old, current, _, rows = task
    item, dest = current[0][0], current[1]
    key = dict(grids=[digest(dest/(name+".json")) for name, _ in GRIDS],
               code=signature(policy, ptz_continuity, ptz_arc_policy, ptz_identity_policy, ptz_identity, ptz_geometry),
               runner=digest(Path(__file__)))
    if all(valid(dest, name, key) for name in ("profiles", "links", "change")):
        return load_file(dest/"change.npz"), load_file(dest/"links.npz")
    require(stage == "fit", "missing junction decisions")
    before = load_file(control(current)/"change.npz")
    job, _, _, spec, _ = item
    shot, e = ptz_direction.read_shot(job[0])
    ptz_identity.overlay(shot, e, before)
    red = np.array([spec["stripes"][shot.names[p]] == "red" for p in prior["rival"][j]])
    with np.load(old[0][1]/"profiles.npz") as pack:
        src = {k:pack[k] for k in ("ids", "circle", "origin_row", "source_packet", "source_row",
                                  "family", "admission_reason")}
    grid = load_file(dest/"grid.npz")
    pixel = np.array([[float(v["raw_u"]), float(v["raw_v"])] for v in rows])
    require(np.array_equal(before["original"][prior["ids"][j]], pixel), "moved original")
    profiles, z, change = policy.assess(shot, e, current[2]["previous"]["limited"], prior, j, src, before, grid, red)
    for name, offset in GRIDS[1:]:
        a = load_file(dest/(name+".npz"))
        require(float(a["offset"]) == offset and all(np.array_equal(a[k], grid[k]) for k in
                ("times", "pts", "cases", "group", "row", "path", "s")), "misaligned control")
        test = policy.observe(a, pixel, red, z["ordered"])
        z[name], z[name+"_cross"] = test["verdict"], test["accepted"]
        del a, test
    for name, data in (("profiles", profiles), ("links", z), ("change", change)):
        ptz_identity.save(dest, name, key, data)
    return change, z


def worker(task, stage):
    cv2.setNumThreads(1)
    result = verify(task)
    if result is None:
        return None
    prior, j = result
    count = sample(task, prior, j, stage)
    if stage == "read":
        return len(j), count, read(task[1][1]/"grid.json")["exposures"]
    return parent.replay_changes(task[1], *classify(task, prior, j, stage), stage)


def run(args):
    from ..review.ptz_junction_report import publish
    return parent.run_stages(args, *setup(args), worker, publish)
