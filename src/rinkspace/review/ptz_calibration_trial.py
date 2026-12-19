"""Compare three installation-wide camera calibrations on a frozen programme."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..session import ptz_autofit as auto, ptz_candidate as policy, ptz_shared_calibration as fit
from ..session.ptz_local_zoom import station_replay
from ..session.ptz_reconstruct import prepare
from . import ptz_batch as batch, ptz_material_report as matched, ptz_motion_report as motion
from . import ptz_motion_trial as trial, ptz_replay as replay
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_comparison import replace_camera
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_ring_audit import audit_root


def inspect(job):
    """Reread the actual source for one shot. Every arm uses one shared rig per mount."""
    w, dest, k, item, result = job
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    source = w["out"]/"automatic"
    a, seed, cam = replay.packet(w,k)
    path = auto.camera_path(w,k)
    require(digest(path) == item["final"]["camera"] and digest(w["out"]/(k+"_final_data.npz")) == item["data"],
            "changed projection source " + k)
    z = replay.arrays(path)
    before = batch.raw_values(source,k,item["selected"],item["final"],
                              (w.get("print_groups") or {}).get("alarm_px",4.), restore=True)
    before["r"].update(replay.motion(w,k,cam,f),final=z["err"])
    policy.restore(w,k,f,cam,before,item)
    signals = auto.signals(before)
    old = auto.issues(w,{k:item})
    step = w["step"]
    for arm in fit.ARMS:
        folder = dest/"automatic"/arm
        journal = folder/(k+".json")
        if journal.exists():
            rec = read(journal)
            require(rec["files"] == trial.measurements(folder,k)
                    and rec["experiment"] == digest(dest/"models.json")
                    and rec["repairs"] == digest(folder/(k+".repairs.csv")), "stale evaluation " + k)
            continue
        model = result["arms"][arm]
        candidate = replace(cam,rig=np.array(model["rig"]))
        current = station_replay(f,a,candidate,z["station"])
        trial.save_camera(folder,k,candidate,z,item["final"]["camera"],current)
        after = auto.inspect(dict(w,solution=folder),k,f,a,seed,candidate)
        new = trial.current_windows(w,k,item,dest,arm)
        selected = auto.signals(after)
        fixed = batch.resolved_windows(trial.direct(old),signals,selected,step)
        status = {int(r["pts"]):r["status"] for r in after["tables"][0]}
        counts = motion.burden(old,new,status,fixed,step)
        prior = abs(z["err"])
        now = abs(current["err"])
        crossed = (prior<4.) & (now>=4.)
        extra = policy.replay_supplement(w,f,candidate,before["supplement"])
        midpoint = np.array([float(r["curvature_px"]) for r in before["tables"][1]])
        mid = after["r"]["mid"][:-1]
        failures = dict(crossed=np.flatnonzero(crossed), severe=np.flatnonzero(crossed & (prior<2.)),
                        primary=trial.risk_rows(signals,selected), secondary=trial.risk_rows(before["secondary"],extra),
                        material=auto.material_guard(a,z["err"],current["err"],cam.pts),
                        direct=sorted(trial.signal_ticks(trial.direct(new),step)-trial.signal_ticks(trial.direct(old),step)),
                        downgraded=[int(r["pts"]) for r in before["tables"][0] if r["status"]=="clear"
                                    and status[int(r["pts"])]!="clear"],
                        trajectory=cam.pts[:-1][~np.isfinite(mid) | (mid>np.maximum(2.,midpoint+.25))],
                        witnesses=policy.guard_frames(before,candidate,f))
        failures = {h:list(v) for h,v in failures.items()}
        save_json(folder/(k+".risks.json"),failures)
        csv_file(folder/(k+".repairs.csv"),fixed)
        stats = dict(arm=arm, shot=k, **counts, **{"risk_"+h:len(v) for h,v in failures.items()},
                     returned=int(np.sum((prior>=4.) & (now<4.))), files=trial.measurements(folder,k),
                     repairs=digest(folder/(k+".repairs.csv")), experiment=digest(dest/"models.json"),
                     verification=after["info"])
        save_json(journal,stats)
        print("verified", k, arm, counts["visits"], counts["exposures"], stats["risk_crossed"],flush=True)


def mounts(info):
    result = defaultdict(list)
    for k,item in info["shots"].items():
        result[matched.component(item["mount"])].append(k)
    return dict(result)


def models(w, dest, cache, info, workers):
    groups = mounts(info)
    blocks = dest/"design"
    blocks.mkdir(exist_ok=True)
    f = field(w)
    f.core.motion_projection_threads = 1
    def linearize(k):
        path = blocks/(k+".npz")
        if not path.exists():
            fit.make_block(w,f,k,info["shots"][k],cache/info["programme"],path)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(linearize, sorted(info["shots"],key=lambda k:-len(w["shots"][k]["pts"]))))
    matched.bind(dest/"blocks.json",{k:digest(blocks/(k+".npz")) for k in info["shots"]})
    def solve(name):
        path = dest/(name+".json")
        if not path.exists():
            save_json(path,fit.solve_mount(w,f,blocks,groups[name]))
        result = read(path)
        require(result["shots"] == groups[name] and result["arms"].keys() == fit.ARMS.keys(), "split mount")
        for arm, spec in result["arms"].items():
            x = np.array(spec["step"])
            require(all(x[j] == 0. for j,h in enumerate(fit.NAMES) if h not in fit.ARMS[arm])
                    and np.array_equal(fit.change(np.array(result["original"]),x,w["metres"]),spec["rig"]),
                    "parameter leak between models")
        return result
    with ThreadPoolExecutor(min(workers,len(groups))) as pool:
        result = dict(zip(groups,pool.map(solve,groups)))
    matched.bind(dest/"models.json",dict(names=list(fit.NAMES), mounts=result,
                 blocks=digest(dest/"blocks.json"), inputs=digest(dest/"inputs.json")))
    return result


def start(w, info, audit, reference, dest, workers):
    cache = audit/"cross_geometry"
    control = cache/matched.component(reference)
    base = read(control/"summary.json")
    live = digest(w["out"]/"export/camera.npz")
    require(base["camera"] == live and base["programme"] == info["programme"] and base["held_out"] == 0
            and base["measurements"] == digest(cache/"measurements.json")
            and base["inputs"] == digest(cache/"inputs.json")
            and base["reader"] == digest(matched.__file__)
            and base["files"]["columns.csv"] == digest(control/"columns.csv")
            and read(cache/"inputs.json")["runs"][info["programme"]] == digest(w["out"]/"automatic/summary.json"),
            "changed material-geometry baseline")
    inventory = read(cache/"measurements.json")
    for k in info["shots"]:
        path = cache/info["programme"]/(k+".columns.npz")
        require(digest(path) == inventory[str(path.relative_to(cache))], "changed co-column data " + k)
    dest.mkdir(parents=True,exist_ok=True)
    matched.bind(dest/"inputs.json",dict(camera=live, reference=digest(control/"summary.json"),
                 step=int(w["step"]), tb=list(w["tb"]), chart=digest(fit.__file__),
                 programme=info["programme"], baseline=base["totals"]["baseline"], held_out=0))
    specs = models(w,dest,cache,info,workers)
    for arm in fit.ARMS:
        (dest/"automatic"/arm).mkdir(parents=True, exist_ok=True)
    jobs = [(w,dest,k,it,specs[it["mount"]]) for k,it in info["shots"].items()]
    jobs.sort(key=lambda job:-len(w["shots"][job[2]]["pts"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(inspect,jobs))
    require(digest(w["out"]/"export/camera.npz") == live, "source export changed")
    return specs


def at_columns(w, f, k, item, cache, cameras):
    """Keep all three observed y values. Intersect each new projection at the same native x."""
    from . import ptz_grazing as gr, ptz_rail_profiles as rail
    from .ptz_panel_height import curve

    z = replay.arrays(cache/(k+".columns.npz"))
    if not len(z["frame"]):
        return
    path = w["out"]/"automatic"/item["selected"]/(k+".pixels.npz")
    require(digest(path) == item["final"]["ledger"], "changed original column eligibility")
    with np.load(path) as q:
        if "pid" not in q:
            return
        original = q["labels"][q["pid"]]
        source = q["frame"]*len(gr.X)+q["col"]
        used = q["flags"] == 0
    pts, frame, mat, col, u = (z[h] for h in ("pts","frame","path","col","coords"))
    valid = z["agree"] & ~z["conflict"] & z["top_valid"] & z["print_valid"] & (z["panel"] >= 0)
    high = f.keys[rail.rails(f)[0]]
    for j in np.unique(mat[valid]):
        key = f.keys[j]
        label = f.paths[key]["label"]
        old = source[used & (original==label)]
        mask = valid & (mat==j) & np.isin(frame*len(gr.X)+col,old)
        for panel in np.unique(z["panel"][mask]):
            i = np.flatnonzero(mask & (z["panel"]==panel))
            tick, x = frame[i], u[i,5]
            e, top, ad = u[i,10], z["blue"][i], z["print_delta"][i]
            terms = dict(ice=e, rail=top, print=ad, ice_top=e-top, ice_ad=e-ad)
            # Re-evaluate all three intercepts on the base rig too. Differences cancel
            # any subpixel tolerance in the stored projection-to-column iteration.
            def intercept(c):
                _, y, _, ok = gr.at_x(f,c,key,tick,x,u[i,2])
                blue = curve(f,c,high,z["top_station"][i],tick,x,w["metres"])
                ink = curve(f,c,f.keys[panel],z["ad_station"][i],tick,x,w["metres"])
                return np.column_stack([y,blue.y,ink.y]), ok & blue.valid & ink.valid
            origin, ok = intercept(cameras["baseline"])
            require(ok.all(), "lost native reference " + k)
            for arm, cam in cameras.items():
                if arm == "baseline":
                    continue
                new, good = intercept(cam)
                ice, wall, print_edge = np.where(good[:,None], new-origin, np.nan).T
                terms[arm+"_ice"] = e-ice
                terms[arm+"_rail"] = top-wall
                terms[arm+"_print"] = ad-print_edge
                terms[arm+"_top"] = (e-ice)-(top-wall)
                terms[arm+"_ad"] = (e-ice)-(ad-print_edge)
            for ids in matched.splits(tick):
                row = dict(shot=k, mount=item["mount"], pts=int(pts[tick[ids[0]]]),
                           line=label, panel=str(z["labels"][panel]), columns=len(ids))
                for name, values in terms.items():
                    sample = values[ids]
                    row[name] = float(np.median(sample)) if len(ids)>=3 and np.isfinite(sample).all() else None
                yield row


def columns(w, info, audit, reference, dest, specs):
    f = field(w)
    f.core.motion_projection_threads = 1
    cache = audit/"cross_geometry"
    rows = []
    for k,item in info["shots"].items():
        cam = replace_camera(auto.camera_path(w,k))
        mix = specs[item["mount"]]
        require(np.array_equal(cam.rig,mix["original"]), "different reference installation")
        cameras = dict(baseline=cam)
        for arm, r in mix["arms"].items():
            cameras[arm] = replace(cam,rig=np.array(r["rig"]))
            proposed = fit.change(cam.rig,np.array(r["proposal"]),w["metres"])
            cameras["raw_"+arm] = replace(cam,rig=proposed)
        rows.extend(at_columns(w,f,k,item,cache/info["programme"],cameras))
    def key(r):
        return r["shot"],int(r["pts"]),r["line"],r["panel"]
    original = table(cache/reference/"columns.csv")
    basis = {key(r):r for r in original}
    require(len(rows) == len(original) == len(basis) and {key(r) for r in rows} == set(basis),
            "different same-column addresses")
    for row in rows:
        prior = basis[key(row)]
        require(int(prior["columns"]) == row["columns"],"changed column support")
        for h in ("ice_top","ice_ad"):
            require((not prior[h] and row[h] is None) or
                    (prior[h] and row[h] is not None and abs(float(prior[h])-row[h]) < 1.e-8), "different intercept")
    csv_file(dest/"columns.csv", rows)
    return rows


def targets(base):
    return {h:base[h]*9//10 for h in ("guarded_visits","guarded_exposures")}


def verdict(base,row):
    good = {h:row[h] <= value for h,value in targets(base).items()}
    good["original_projections"] = row["risk_crossed"] == 0
    return dict(criteria=good, passed=all(good.values()))


def recompute(w, dest, k, item, arm, model, columns):
    """Derive the review queue again from original addresses, never from fit statistics."""
    seed = w["out"]/"automatic"/item["selected"]
    folder = seed if arm=="baseline" else dest/"automatic"/arm
    def path(h):
        return folder/(k+"."+h)
    baseline = auto.issues(w,{k:item})
    is_base = arm=="baseline"
    current = baseline if is_base else trial.current_windows(w,k,item,dest,arm)
    fixed = [] if is_base else table(path("repairs.csv"))
    cam = replay.arrays(path("npz"))
    original = replay.arrays(seed/(k+".npz"))
    require(digest(seed/(k+".npz")) == item["final"]["camera"] and
            all(np.array_equal(cam[h],original[h]) for h in
                ("ctrl","time","pts","first","dt","station","data_sha256")), "clock, trajectory or sample changed")
    expected = model["original"] if is_base else model["arms"][arm]["rig"]
    require(np.array_equal(cam["rig"],expected) and np.isfinite(cam["err"]).all(), "incorrect shared rig")
    pts = cam["pts"]
    status = {int(r["pts"]):r["status"] for r in table(path("exposures.csv"))}
    links = table(path("intervals.csv"))
    require(np.array_equal(list(status),pts) and len(links)==len(pts)-1 and
            all(int(r["pts"])==t and int(r["next_pts"])==u and int(r["mid_num"])==t+u
                and int(r["mid_den"])==2 and np.isfinite(float(r["curvature_px"]))
                for r,t,u in zip(links,pts,pts[1:])), "invalid interval clock")
    counts = motion.burden(baseline,current,status,fixed,w["step"])
    require(counts["checks"] == sum(s=="check" for s in status.values()), "inconsistent exposure queue")
    before, after = abs(original["err"]), abs(cam["err"])
    trials = {}
    if not is_base:
        rec = read(path("json"))
        require(rec["files"] == trial.measurements(folder,k) and rec["experiment"] == digest(dest/"models.json")
                and rec["repairs"] == digest(path("repairs.csv")) and all(rec[h] == v for h,v in counts.items()),
                "changed evaluation " + k)
        failures = read(path("risks.json"))
        for reason, limit in (("crossed",4.),("severe",2.)):
            require(failures[reason] == np.flatnonzero((before<limit) & (after>=4.)).tolist(), "changed risk rows")
        trials = {reason:len(events) for reason,events in failures.items()}
        step = model["arms"][arm]
        require(trials["crossed"] == step["after_guard"][k]["crossed"], "inconsistent nonlinear replay")
        counts["raw_crossed"] = step["before_guard"][k]["crossed"]
        counts["raw_severe"] = step["before_guard"][k]["severe"]
        counts["primary_new"] = sum(r["kind"]=="new" for r in failures["primary"])
        counts["secondary_new"] = sum(r["kind"]=="new" for r in failures["secondary"])
    else:
        counts.update(raw_crossed=0,raw_severe=0,primary_new=0,secondary_new=0)
    counts.update({"risk_"+h:trials.get(h,0) for h in ("crossed","severe","primary","secondary","material",
                  "direct","downgraded","trajectory","witnesses")})
    guards = matched.guard_counts(columns,pts,arm,baseline,current,status,w["step"])
    counts.update(guards)
    counts.update(returned=int(((before>=4.) & (after<4.)).sum()),frames=len(pts),gaps=len(links),
                  motion=sum(int(r["alarm"]) for r in links),measurements=len(before),
                  protected=int((before<4.).sum()),attention=counts["checks"]+counts["weak"])
    measured, confirmed = matched.confirmed_columns(columns,pts,arm)
    missing = matched.confirmed_columns(columns,pts,"baseline")[1]-measured
    direct = {t for _,_,t in trial.signal_ticks(trial.direct(current),w["step"])}
    bad = {t for _,_,t in confirmed}
    saved = {t for _,_,t in missing}
    queue = direct | bad | saved
    ticks = [dict(arm=arm,shot=k,pts=t,status=status[t],direct=int(t in direct),dual=int(t in bad),
                  missing=int(t in saved),review=int(t in queue)) for t in pts]
    return dict(arm=arm,shot=k,mount=item["mount"],**counts), ticks


def summarize(w, info, dest, specs, rows):
    by_shot = defaultdict(list)
    for r in rows:
        by_shot[r["shot"]].append(r)
    shots, ticks, totals = [], [], {}
    for arm in ("baseline",*fit.ARMS):
        for k,item in info["shots"].items():
            record, timeline = recompute(w,dest,k,item,arm,specs[item["mount"]],by_shot[k])
            shots.append(record)
            ticks.extend(timeline)
        totals[arm] = {h:sum(r[h] for r in shots if r["arm"]==arm)
                       for h in record if h not in ("shot","arm","mount")}
    base = totals["baseline"]
    origin = read(dest/"inputs.json")
    require(all(base[h]==v for h,v in origin["baseline"].items()), "audit baseline failed to replay")
    require(digest(w["out"]/"export/camera.npz") == origin["camera"], "production export changed")
    csv_file(dest/"shots.csv",shots)
    csv_file(dest/"queue.csv",ticks)
    csv_file(dest/"totals.csv",[dict(arm=h,**v) for h,v in totals.items()])
    results = {h:verdict(base,totals[h]) for h in fit.ARMS}
    summary = dict(programme=info["programme"], held_out=0, camera=origin["camera"], totals=totals,
                   targets=targets(base), tests=results, stop=not any(t["passed"] for t in results.values()),
                   reader=digest(Path(__file__)), files={h:digest(dest/h) for h in
                   ("inputs.json","models.json","blocks.json","columns.csv","shots.csv","queue.csv","totals.csv")})
    save_json(dest/"summary.json",summary)
    return summary


def run(args):
    path = args.job.resolve()
    audit, programmes = audit_root(path,args.output)
    require(programmes == [None] and args.workers>0 and not any((args.shot,args.mount,args.programme,
            args.from_navigation,args.use_registered,args.marking_depth_mm,args.calibrate_head,args.source_ice)),
            "calibration trial takes a frozen full programme")
    w = prepare(path,args.output)
    w.update(closed=True,verified=True,solution="solution",source_ice=True,calibrate_head=True,marking_depth_mm=0.)
    info,_ = batch.read_programme(w)
    dest = audit/"shared_calibration"/matched.component(args.trial_id)
    specs = start(w,info,audit,args.calibration_baseline,dest,args.workers)
    rows = columns(w,info,audit,args.calibration_baseline,dest,specs)
    summary = summarize(w,info,dest,specs,rows)
    print("verified all shots",dest,summary["tests"],flush=True)
    return 0
