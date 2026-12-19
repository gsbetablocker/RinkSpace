"""Compare physical ice stations across programmes before revisiting historical automatic readings."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from ..review import ptz_crossview as sampler, ptz_junction_report as prior, ptz_junctions
from ..review import ptz_continuity, ptz_arc_policy, ptz_identity_policy, ptz_identity_report as replay
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_profiles import valid
from ..review.ptz_revision_page import load_file
from . import ptz_junctions as parent, ptz_direction, ptz_identity
from .ptz_arc_review import control
from .ptz_segments import signature


def setup(args):
    root = AssetStore(Path.cwd()).data.resolve()
    src, out = ((root/path).resolve() for path in (args.junctions, args.out))
    require(src.is_relative_to(root) and out.is_relative_to(root) and not out.is_relative_to(src)
            and not src.is_relative_to(out) and args.workers > 0, "separate data roots required")
    binding, manifest = read(src/"bindings.json"), read(src/"manifest.json")
    require(manifest["binding"] == digest(src/"bindings.json")
            and manifest["report_code"] == digest(Path(prior.__file__)), "junction report mismatch")
    for name in ("summary.json", "rows.csv", "junctions.csv", "matched_alerts.csv",
                 "history.csv", "history_targets.csv", "pending.csv"):
        require(digest(src/name) == manifest["reports"][name], "stale junction report "+name)
    tasks, _ = parent.setup(SimpleNamespace(spec=args.spec, continuity=Path(binding["continuity"]), out=src,
                            resume=True, workers=args.workers, focus=binding["focus"]))
    selected = defaultdict(list)
    for v in prior.read_rows(src/"rows.csv"):
        if v["action"] == "keep":
            selected[prior.tag(v)].append(v)
    focus = sorted(set(args.focus or binding["focus"]))
    require(len(tasks) == len(manifest["shots"]) and selected and set(focus) <= selected.keys(), "incomplete cohort")
    config = dict(junctions=str(src), manifest=digest(src/"manifest.json"), focus=focus,
                  reader=signature(sampler, parent.reader, parent.ptz_ice_segments, parent.ptz_profiles,
                                   parent.ptz_geometry, parent.ptz_quality, parent.ptz_compare))
    results = []
    for old in tasks:
        prev, folder, key, spec = old[1]
        item, tag = prev[0], key["tag"]
        meta = manifest["shots"][tag]
        w = item[0][0][0][0]
        require(meta["packet"] == w["packet_sha256"] and meta["source"] == w["source_sha256"]
                and meta["camera"] == w["camera_sha256"] and meta["field"] == w["field"]
                and meta["tb"] == w["tb"], "foreign trial "+tag)
        for base in (old[0][1][1], old[0][0][1], old[0][0][0][1], item[1], item[0][1], item[0][0][1],
                     *item[0][0][0][1:4]):
            require(not out.is_relative_to(base.parents[1]) and not base.parents[1].is_relative_to(out), "overlap")
        require((out/tag).resolve().is_relative_to(out), "unsafe shot path")
        scope = control(old[1]) if meta["reused"] else folder
        last = dict(meta, reused=False, limited=meta["trial"], limited_sha256=meta["trial_sha256"])
        current = ((item, scope, *prev[2:]), out/tag, dict(tag=tag, previous=last), spec)
        results.append((old, current, config, selected.pop(tag, [])))
    require(not selected, "unbound cohort")
    if out.exists():
        require(args.resume and (out/"bindings.json").is_file() and read(out/"bindings.json") == config,
                "use a new output or resume with identical inputs")
    else:
        out.mkdir(parents=True)
        save_json(out/"bindings.json", config)
    return results, out


def verify(task):
    old, current, config, rows = task[:4]
    parent.verify(old)
    meta = current[2]["previous"]
    for name, sha in meta["hashes"].items():
        require(digest(old[1][1]/(name+".npz")) == sha, "changed junction output "+name)
    scope = control(current)
    require(digest(Path(meta["trial"])) == meta["trial_sha256"] and
            valid(scope, "replay", replay.replay_key(scope, read(scope/"replay.json")["arms"])), "changed trial")
    if not rows:
        require(not (current[1]/"links.npz").exists(), "unexpected decisions")


def rank(task, sites):
    cv2.setNumThreads(1)
    verify(task)
    return sampler.rank(task[1][0][0][0], sites)


def schedule(tasks, out, args):
    file = out/"views.json"
    sites = sorted({(int(v["rival"]), int(v["crossing_path"])) for t in tasks for v in t[3]})
    if args.stage in ("read", "all"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(rank, t, sites) for t in tasks]
            candidates = []
            baseline = None
            for job in jobs:
                model, views = job.result()
                if baseline is None:
                    baseline = model
                require(baseline == model, "cross-programme ice paths or scale differ")
                candidates.extend(views)
        chosen = sampler.choose(candidates)
        require(chosen, "no common views")
        plan = dict(binding=digest(out/"bindings.json"), model=baseline, views=candidates)
        if file.exists():
            require(read(file) == plan, "changed selection")
        else:
            save_json(file, plan)
    plan = read(file)
    require(plan["binding"] == digest(out/"bindings.json"), "unbound selection")
    chosen = [v for v in plan["views"] if v["chosen"]]
    todo = defaultdict(set)
    for v in chosen:
        todo[prior.tag(v)].add((int(v["pts"]), v["p"], v["q"]))
    work = []
    for t in tasks:
        tag = t[1][2]["tag"]
        cases = todo.pop(tag, set())
        cases.update((int(v["pts"]), int(v["rival"]), int(v["crossing_path"])) for v in t[3])
        work.append((*t, sorted(cases)))
    require(not todo, "unknown reference shots")
    return work


def sample(task, stage):
    _, current, config, _, cases = task
    job, dest, key = current[0][0][0], current[1], current[2]
    stamp = dict(binding=digest(dest.parents[1]/"bindings.json"), tag=key["tag"], cases=[list(v) for v in cases])
    tokens = {name:dict(stamp, offset=offset) for name, offset in parent.GRIDS}
    if not all(valid(dest, k, token) for k, token in tokens.items()):
        require(stage == "read", "missing raw profiles")
        dest.mkdir(exist_ok=True, parents=True)
        data = sampler.capture(job, np.array(cases, np.int64))
        for (name, offset), pack in zip(parent.GRIDS, data):
            require(float(pack["offset"]) == offset, "wrong offset")
            ptz_identity.save(dest, name, tokens[name], pack, exposures=int(pack["sampled"].sum()))


def worker(task, stage):
    cv2.setNumThreads(1)
    if stage != "read":
        verify(task)
    if not task[4]:
        return None
    sample(task, stage)
    if stage == "read":
        return len(task[4]), read(task[1][1]/"grid.json")["exposures"]
    if task[3]:
        return parent.parent.replay_changes(task[1], *classify(task, stage), stage)
    return None


def reference_key(tasks, out):
    from ..review import ptz_crossview_policy as policy, ptz_mounts
    return dict(views=digest(out/"views.json"), code=signature(policy, ptz_junctions, ptz_continuity, ptz_mounts),
                inputs={t[1][2]["tag"]:[digest(t[1][1]/(name+".json")) for name,_ in parent.GRIDS]
                        for t in tasks if t[4]})


def build_reference(tasks, out):
    from ..review import ptz_crossview_policy as policy
    key = reference_key(tasks, out)
    rows = [v for v in read(out/"views.json")["views"] if v["chosen"]]
    for task in tasks:
        tag, dest = task[1][2]["tag"], task[1][1]
        views = [v for v in rows if prior.tag(v) == tag]
        if not views:
            continue
        sample(task, "fit")
        for name, _ in parent.GRIDS:
            a = load_file(dest/(name+".npz"))
            z = policy.read_bands(a)
            for v in views:
                k = task[4].index((v["pts"], v["p"], v["q"]))
                result = policy.reference(a, z, k)
                if name == "grid":
                    v["evidence"] = result
                else:
                    v[name] = int(result["through"])
    save_json(out/"reference.json", dict(key=key, records=rows))


def classify(task, stage):
    from ..review import ptz_crossview_policy as policy
    old, current, config, rows, cases = task
    item, dest = current[0][0], current[1]
    out = dest.parents[1]
    key = dict(reference=digest(out/"reference.json"), inputs=config["manifest"], tag=current[2]["tag"],
               code=signature(policy, ptz_junctions, ptz_continuity, ptz_arc_policy, ptz_identity_policy,
                              ptz_identity, parent.ptz_geometry), runner=digest(Path(__file__)))
    if all(valid(dest, name, key) for name in ("profiles", "links", "change")):
        return load_file(dest/"change.npz"), load_file(dest/"links.npz")
    require(stage == "fit", "missing cross-programme decisions")
    job, _, _, spec, _ = item
    shot, e = ptz_direction.read_shot(job[0])
    before = load_file(control(current)/"change.npz")
    ptz_identity.overlay(shot, e, before)
    origin = old[1][1]
    prior_links = load_file(origin/"links.npz")
    with np.load(origin/"profiles.npz") as pack:
        src = {k:pack[k] for k in ("circle", "origin_row", "source_packet", "source_row",
                                   "family", "admission_reason")}
    ids = [int(v["row"]) for v in rows]
    require(len(set(ids)) == len(ids), "duplicate row")
    j = np.searchsorted(prior_links["row"], ids)
    g = np.array([cases.index(tuple(int(v[f]) for f in ("pts", "rival", "crossing_path"))) for v in rows])
    red = np.array([spec["stripes"][shot.names[p]] == "red" for p in prior_links["rival"][j]])
    pixel = np.array([[float(v["raw_u"]), float(v["raw_v"])] for v in rows])
    require(np.array_equal(before["original"][prior_links["ids"][j]], pixel)
            and np.array_equal(prior_links["row"][j], ids), "changed pixel")
    records = read(out/"reference.json")["records"]
    refs = [policy.consensus(records, rows[0]["programme"], cases[k][1:]) for k in g]
    for name, offset in parent.GRIDS:
        a = load_file(dest/(name+".npz"))
        require(float(a["offset"]) == offset, "control alignment")
        raw = policy.align(a, load_file(origin/(name+".npz")), j, g)
        if name == "grid":
            profiles, z, change = policy.assess(shot, e, current[2]["previous"]["limited"], prior_links, j,
                                               src, before, a, raw, g, refs, red)
        else:
            test = policy.observe(a, policy.read_bands(a, True), raw, pixel, g, refs, red, z["ordered"])
            z[name] = test["verdict"]
            z[name+"_cross"] = test["accepted"]
    for name, data in (("profiles", profiles), ("links", z), ("change", change)):
        ptz_identity.save(dest, name, key, data)
    return change, z


def run(args):
    tasks, out = setup(args)
    tasks = schedule(tasks, out, args)
    for stage in (("read", "fit", "report") if args.stage == "all" else (args.stage,)):
        if stage == "fit":
            build_reference(tasks, out)
        if stage in ("fit", "report"):
            require(read(out/"reference.json")["key"] == reference_key(tasks, out), "stale reference votes")
        parent.parent.run_stages(SimpleNamespace(stage=stage, workers=args.workers), tasks, out, worker, publish)
    return 0


def publish(tasks, out):
    from ..review.ptz_crossview_report import publish as report
    report(tasks, out)
