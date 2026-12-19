"""Isolated programme trials. Never publish over a selected source camera."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import time

import cv2
import numpy as np

from ..session import ptz_autofit as auto, ptz_candidate as policy, ptz_motion_fit as fit
from ..session.ptz_local_zoom import station_replay
from ..session.ptz_reconstruct import prepare
from . import ptz_batch as batch, ptz_replay as replay, ptz_transfer_check as transfer
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_ring_audit import audit_root
from .ptz_ring_replay import exposure_set, visits


def context(w, k, item, grids, patches, events, *, fine=None):
    source = w["out"]/"automatic"
    f = field(w)
    f.core.motion_projection_threads = 1
    a, seed, c = replay.packet(w, k)
    path = auto.camera_path(w, k)
    require(digest(path) == item["final"]["camera"] and digest(w["out"]/(k+"_final_data.npz")) == item["data"],
            "changed selected data "+k)
    z = replay.arrays(path)
    pixels = replay.arrays(source/item["selected"]/(k+".pixels.npz"))
    before = batch.raw_values(source, k, item["selected"], item["final"],
                              (w.get("print_groups") or {}).get("alarm_px", 4.), restore=True)
    before["r"].update(replay.motion(w, k, c, f), final=z["err"])
    policy.restore(w, k, f, c, before, item)
    grid = {(r["reason"], r["material"], int(r["pts"])): tuple(float(r[h] or "nan") for h in ("first","second"))
            for r in grids}
    model = fit.MotionFit(w, k, f, a, c, z, before, pixels, grid, patches, events, fine=fine)
    check = fit.patch_residual(c, f, model.patches)
    if len(patches):
        require(np.allclose(check+model.patches["uv"], [[float(r["predicted_x"]), float(r["predicted_y"])]
                                                      for r in patches], atol=1.e-6, rtol=0.),
                "changed physical projection of patch "+k)
    return dict(w=w, k=k, a=a, f=f, seed=seed, z=z, c=c, model=model, before=before,
                events=events, patches=patches, grids=grids)


def save_camera(dest, k, c, z, parent, station):
    data = {key:z[key] for key in ("data_sha256", "seed_sha256", "flow_links", "head_mode", "marking_depth_mm")
            if key in z}
    data.update(pts=c.pts, ctrl=c.ctrl, time=c.time, first=c.first, dt=c.dt, rig=c.rig,
                parent_camera=parent, **station)
    auto.save_arrays(dest/(k+".npz"), **data)


def risk_rows(old, new):
    result = auto.compare_values(old, new)
    risks = []
    for reason in ("new", "missing"):
        for addr in result[reason]:
            risks.append(dict(kind=reason, address=list(addr), before=old[addr][0],
                              after=new[addr][0] if addr in new else None))
    for row in result["regressions"]:
        risks.append(dict(row, kind="regression"))
    return risks


def direct(windows):
    return [r for r in windows if r["level"]=="check" and r["evidence"]=="measured"]


def signal_ticks(rows, step):
    return {(r["reason"], r["material"], t) for r in rows
            for t in range(int(r["first_pts"]),int(r["last_pts"])+1,step)}


def current_windows(w, k, item, output, name):
    return auto.issues(dict(w, out=output), {k:dict(item, selected=name)})


def replay_trial(state, candidate, dest, item):
    w, k, f, a, c, z, before, model = (state[h] for h in ("w","k","f","a","c","z","before","model"))
    require(np.array_equal(candidate.pts,c.pts) and np.array_equal(candidate.rig,c.rig)
            and np.array_equal(candidate.time,c.time), "rig or clock changed")
    root = dest.parent.parent
    step = w["step"]
    cur = station_replay(f, a, candidate, z["station"])
    regress = auto.material_guard(a, z["err"], cur["err"], c.pts)
    severe = (abs(z["err"]) < 2.) & (abs(cur["err"]) >= 4.)
    save_camera(dest,k,candidate,z,item["final"]["camera"],cur)
    trial = dict(w, solution=dest)
    after = auto.inspect(trial,k,f,a,state["seed"],candidate)
    old = auto.issues(w, {k:item})
    new = current_windows(w,k,item,root,dest.name)
    old_ticks, new_ticks = [exposure_set(direct(r),step) for r in (old,new)]
    sources = [auto.signals(r) for r in (before,after)]
    primary = risk_rows(*sources)
    secondary = policy.replay_supplement(w,f,candidate,before["supplement"])
    supplemental = risk_rows(before["secondary"], secondary)
    choice = auto.selection(before, after)
    changed = signal_ticks(direct(new),step) - signal_ticks(direct(old),step)
    missed = [int(x["pts"]) for x,y in zip(before["tables"][0],after["tables"][0],strict=True)
              if x["status"]=="clear" and y["status"]!="clear"]
    flow = after["r"]["flow_median"]
    initial = before["r"]["flow_median"]
    larger = (flow>2.) & (flow>initial+1.e-7)
    deficient = (before["r"]["flow_valid"] & ~after["r"]["flow_valid"]).sum()
    anchor_risk = policy.guard_frames(before, candidate, f)
    midpoint = np.array([float(r["curvature_px"]) for r in before["tables"][1]])
    mid = after["r"]["mid"][:-1]
    unstable = (~np.isfinite(mid) | (mid > np.maximum(2., midpoint+.25)))
    was = np.abs(z["err"])
    now = np.abs(cur["err"])
    worse = (was < 4.) & (now >= 4.)
    better = (was >= 4.) & (now < 4.)
    new_local = []
    for window in after["tables"][2]:
        if window["level"] != "check":
            continue
        if not any(v["reason"] == window["reason"] and v["material"] == window["material"]
                   and v["first_pts"] <= window["last_pts"] and v["last_pts"] >= window["first_pts"]
                   for v in before["tables"][2]):
            new_local.append([int(window[h]) for h in ("first_pts","last_pts")])
    problems = dict(trajectory=int(unstable.sum()), local=len(new_local), material=len(regress), station=int(severe.sum()), primary=len(primary),
                    supplement=len(supplemental), direct=len(changed), clear=len(missed), tail=larger.sum(),
                    flow_missing=deficient, witnesses=len(anchor_risk))
    cases = dict(trajectory=c.pts[:-1][unstable].tolist(), local=new_local,
                 missed_flow=c.pts[before["r"]["flow_frame"][before["r"]["flow_valid"] &
                                   ~after["r"]["flow_valid"]]].tolist(),
                 primary=primary, supplemental=supplemental, materials=regress,
                 clear=missed, direct=sorted(changed), severe=np.unique(a["pts"][severe]).tolist(),
                 tail=c.pts[:-1][larger].tolist(), witnesses=c.pts[anchor_risk].tolist())
    save_json(dest/(k+".risks.json"), cases)
    check = dict(decision=choice["decision"], risks=problems, recovered=choice["recovered"],
                 old=visits(old_ticks,step), new=visits(new_ticks,step),
                 removed=len(old_ticks-new_ticks), added=len(new_ticks-old_ticks), verification=after["info"],
                 links=model.links, patches=len(model.patches["frame"]), rows=len(cur["err"]),
                 motion_p95=after["info"]["flow"]["p95"], max_flow=np.nanmax(flow),
                 initial_max=np.nanmax(initial), crossed=int(worse.sum()), restored=int(better.sum()),
                 old_mid_peak=np.max(midpoint), mid_peak=np.max(mid))
    check["safe"] = not any(problems.values()) and choice["decision"]=="accept"
    return check, cases, old_ticks-new_ticks


def protection_times(cases, step):
    danger = set()
    for kind in ("clear", "severe", "tail", "witnesses", "missed_flow"):
        danger.update(cases[kind])
    for kind in ("primary", "supplemental"):
        danger.update(r["address"][2] for r in cases[kind])
    danger.update(t for _,_,t in cases["direct"])
    for r in cases["materials"]:
        if "first_pts" in r:
            danger.update(range(r["first_pts"], r["last_pts"]+1, step))
    for first, last in cases["local"]:
        danger.update(range(first, last+1, step))
    # Midpoint risks are addressed by explicit spline constraints during the refit.
    return danger


ARMS = ("joint", "control", "protected", "flow")
SPATIAL = ("native", "fine")


def variants(w):
    return SPATIAL if w["motion_profile"]=="spatial" else ARMS


def measurements(dest, k):
    return {t:digest(dest/(k+"."+t)) for t in ("npz","pixels.npz","exposures.csv","intervals.csv",
                                               "materials.csv","windows.csv","contours.csv","risks.json")}


def solve_shot(arg):
    w, out, k, item, grids, patches, events = arg
    cv2.setNumThreads(1)
    start = time.monotonic()
    context0 = None
    protect, include, records = set(), set(), {}
    for name in variants(w):
        balance = name in SPATIAL
        if context0 is None or balance:
            context0 = None
            context0 = context(w,k,item,grids,patches,events,fine=(name=="fine") if balance else None)
            model = context0["model"]
            times = set(model.c.pts[model.motion])
            include.update(times)
        dest = out/"automatic"/name
        frozen = None
        if balance:
            frozen = np.zeros(len(model.chart[0].ctrl),bool)
        elif name in ("protected", "flow"):
            spatial = name == "protected"
            frozen = fit.protect_knots(model.c, model.chart[0], protect if spatial else set(),
                                       include if spatial else times)
        cam, u = model.solve(use_patches=name!="control", spatial=name!="flow", frozen=frozen,
                             balance=balance)
        if not np.any(u):
            records[name] = dict(decision="unchanged")
            continue
        result, cases, removed = replay_trial(context0,cam,dest,item)
        if name == "joint":
            protect = protection_times(cases,w["step"])
            include.update(t for _,_,t in removed)
        predicted = model.error - model.targets @ u.ravel()
        result["linear_targets"] = len(predicted)
        result["linear_below"] = int((abs(predicted)<4.).sum())
        result["active_controls"] = int(np.any(u!=0,axis=1).sum())
        result["frozen_controls"] = 0 if frozen is None else int(frozen.sum())
        result["files"] = measurements(dest,k)
        records[name] = result
        save_json(dest/(k+".json"),result)
        print(k,name,result["decision"],result["removed"],result["added"],result["risks"],
              round(time.monotonic()-start,1),flush=True)
    save_json(out/(k+".json"), records)
    return k, records


def run(args):
    path = args.job.resolve()
    dest, names = audit_root(path,args.output)
    require(names == [None] and args.workers>0 and not any((args.shot,args.mount,args.programme,
            args.from_navigation,args.use_registered,args.marking_depth_mm,args.calibrate_head,args.source_ice)),
            "complete single programme only")
    w = prepare(path,args.output)
    w.update(closed=True, verified=True, solution="solution", source_ice=True,
             calibrate_head=True, marking_depth_mm=0.)
    info,_ = batch.read_programme(w)
    w["motion_profile"] = args.motion_profile
    base = dest/"transfer"
    audit = read(base/"summary.json")
    require(audit["programme"] == info["programme"] and audit["held_out"] == 0
            and audit["camera"] == digest(w["out"]/"export/camera.npz")
            and audit["reader"] == digest(transfer.__file__)
            and all(digest(base/file) == value for file,value in audit["files"].items()), "stale transfer check")
    out = dest/"motion_fit"/args.trial_id
    require(re.fullmatch(r"[a-zA-Z0-9_-]+",args.trial_id) and not Path(args.trial_id).is_reserved(),
            "invalid trial id")
    out.mkdir(exist_ok=True,parents=True)
    signature = dict(profile=args.motion_profile, summary=digest(w["out"]/"automatic/summary.json"), transfer=digest(base/"summary.json"),
                     solver=digest(fit.__file__), runner=digest(Path(__file__)), job=digest(path))
    if (out/"binding.json").exists():
        require(read(out/"binding.json")==signature,"use a new trial id")
    else:
        save_json(out/"binding.json",signature)
    for name in variants(w):
        (out/"automatic"/name).mkdir(exist_ok=True,parents=True)
    groups = []
    for filename in ("grids.csv","patches.csv","motion.csv"):
        shots = defaultdict(list)
        for r in table(base/filename):
            shots[r["shot"]].append(r)
        groups.append(shots)
    for k in info["shots"]:
        if (out/(k+".json")).exists():
            records = read(out/(k+".json"))
            require(list(records)==list(variants(w)), "incomplete trial "+k)
            for name, record in records.items():
                path = out/"automatic"/name
                if record["decision"] != "unchanged":
                    require(read(path/(k+".json"))==record and measurements(path,k)==record["files"],
                            "changed trial "+k)
    jobs = [(w,out,k,item,*(g[k] for g in groups)) for k,item in info["shots"].items() if not (out/(k+".json")).exists()]
    jobs.sort(key=lambda u:-len(w["shots"][u[2]]["pts"]))
    print(out,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(solve_shot,jobs))
    print("finished",out,flush=True)
    return 0
