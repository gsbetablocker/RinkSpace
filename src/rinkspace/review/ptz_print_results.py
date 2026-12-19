"""Final independent gates, paired source evidence and queue accounting for stationary ink."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import (ptz_dual_grid as dual, ptz_ice as ice, ptz_print_validation as audit,
               ptz_review_audit as review, ptz_review_desk as desk, ptz_review_queue as queue,
               ptz_replay as replay, ptz_short_side as side, ptz_visual_check as visual)
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from ..session import ptz_joint_repair as joint, ptz_candidate as policy


def witnesses(w,k,f,c,a,record,active,grid):
    found = {}
    fresh = dual.native_rails(w,f,c,np.flatnonzero(active))
    found.update(policy.replay_supplement(w,f,c,dual.valid_rails(fresh)))
    interleaved = dual.offset_strips(w,f,c,grid)
    if interleaved is not None:
        points = joint.physical_columns(f,a,interleaved)
        found.update(dual.ice_values(f,c,interleaved,points))
    for row in ice.paired_flanks(ice.flank_records(w,k,f,c,a)):
        if active[np.searchsorted(c.pts,row["pts"])]:
            for attr,limit in (("centre_dx_px",8.),("width_delta_px",12.)):
                found[attr,row["label"],int(row["pts"])] = (float(row[attr]),limit)
    if "side_sha256" in a:
        settings = side.policy(w,k)
        data,_ = side.validate(w,k,c,a,record,[])
        measures = ("top_dy","top_slope","resolved_top_dy","motif_dx","motif_dy",
                    "motif_slope","relative_slope","near_ice_dy","side_dy")
        motifs = [m+s for m in settings["motifs"] for s in ("_dx","_dy")]
        for row,i in zip(data,range(len(active))):
            if active[i]:
                for attr in (*measures,*motifs):
                    if row.get(attr) is not None and np.isfinite(row[attr]):
                        found["end",attr,int(c.pts[i])] = (float(row[attr]),settings["alarm_px"])
    return found


def screen(w,k,root,options,item):
    cv2.setNumThreads(1)
    n = w["scope"]["programme_id"]
    parent = root/"comparison"/n
    report = read(parent/(k+".json"))["summary"]
    option = report["option"]
    require(report["signature"]["camera"] == item["final"]["camera"] and
            report["signature"]["ledger"] == item["final"]["ledger"],"unmatched base")
    require(option in options, "invalid trial option")
    file = options[option]/n/k/"candidate.npz"
    old = root/"frozen"/n/(k+".npz")
    data = w["out"]/(k+"_final_data.npz")
    ledger = w["out"]/"automatic"/item["selected"]/(k+".pixels.npz")
    require(digest(file)==report["camera"] and digest(old)==report["signature"]["camera"]
            and digest(data)==report["signature"]["raw"] and digest(ledger)==report["signature"]["ledger"],
            "changed proposal")
    f = review.field(w)
    f.core.motion_projection_threads = 1
    base,proposed = review.replace_camera(old),review.replace_camera(file)
    a = replay.arrays(data)
    left,right = replay.arrays(old),replay.arrays(file)
    active = np.isin(base.pts,right["refit_pts"])
    require(active.sum()==report["changed"],"changed support")
    with np.load(ledger) as z:
        mask = active[z["frame"]]
        grid = {key:z[key][mask] for key in ("frame","col","station","pid") if key in z}
        if mask.any():
            grid.update(labels=z["labels"],stripes=z["stripes"])
    prior = witnesses(w,k,f,base,a,left,active,grid)
    current = witnesses(w,k,f,proposed,a,right,active,grid)
    bad = list(audit.risks(prior,current))
    records = [dict(reason=g,material=m,pts=t,before=v[0],limit=v[1],
                    after=current.get((g,m,t),(None,))[0]) for (g,m,t),v in prior.items()]
    if records:
        csv_file(parent/(k+".secondary.csv"),records)
    save_json(parent/(k+".secondary.json"),dict(option=option,camera=digest(file),readings=len(prior),
              counts=dict(Counter(x[0] for x in prior)),violations=bad))
    return n,k,len(prior),len(bad)


def run(args):
    root = review.root(args.job,args.output)
    parent = review.root(args.job,args.parent)
    options = {root.name:root}
    if args.alternative:
        options[args.alternative]=review.root(args.job,args.alternative)
    require(parent not in options.values() and args.workers>0,"separate audit output required")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for arm in ("existing","fresh"):
            for _,w in review.jobs(args.job,arm):
                n = w["scope"]["programme_id"]
                for k,item in read(w["out"]/"automatic/summary.json")["shots"].items():
                    report = read(root/"comparison"/n/(k+".json"))["summary"]
                    if report["option"]!="baseline":
                        pending.append(pool.submit(screen,w,k,root,options,item))
        for task in as_completed(pending):
            print(*task.result(),flush=True)
    return 0


def case_status(row, signals, audited):
    """A task is indivisible. Do not infer disposition from a single recovered peak."""
    if (row["kind"]!="returned" or row["action"]!="review" or
            row["return_state"] not in ("missing","border") or int(row["protected"]) or
            int(row["confirmed"]) or int(row["return_confirmed"]) or int(row["disproved"])
            or not signals or len(signals)!=int(row["alarms"])):
        return "keep"
    available = []
    scope = set()
    for r in signals:
        if r["reason"]!="print" or r["result"] not in ("missing","border"):
            return "keep"
        key = row["programme"],row["shot"],r["material"],int(r["first_pts"]),int(r["last_pts"])
        if key not in audited:
            return "keep"
        available.append(audited[key])
        scope.update(queue.span(r,row["step"]))
    if scope!=set(queue.span(row,row["step"])):
        return "keep"
    if all(x["verified"] for x in available):
        return "verified"
    if all(x["primary"] for x in available):
        return "primary_only"
    return "keep"


def projection_cost(old, new):
    """Compare the same originally passing rows, even if other rows recover."""
    old, new = np.abs(old), np.abs(new)
    require(old.shape == new.shape and np.isfinite(old).all() and np.isfinite(new).all(),
            "unpaired projection errors")
    ok = old < 4.
    require(not np.any(ok & (new >= 4.)), "new crossing in selected camera")
    delta = (new - old)[ok]
    return dict(good=int(ok.sum()), good_sse_before=float((old[ok]**2).sum()),
                good_sse_after=float((new[ok]**2).sum()),
                worsened_gt_half=int((delta > .5).sum()), improved_gt_half=int((delta < -.5).sum()),
                worst_increase=float(delta.max(initial=0.)), recovered=int(((~ok) & (new < 4.)).sum()))


def report(args):
    """Read the original signed work list and labels only after candidate selection."""
    root = review.root(args.job,args.output)
    parent = review.root(args.job,args.parent)
    runs = {root.name:root}
    if args.alternative:
        runs[args.alternative]=review.root(args.job,args.alternative)
    checks = root/"comparison"
    shots,alarms,points,work,manual = [],[],[],[],[]
    details,guards,active = defaultdict(list),defaultdict(set),{}
    manifest = {}
    costs = {}
    for arm in ("existing","fresh"):
        queues,metadata = desk.catalog(parent/arm)
        work.extend(queues["after"])
        for r in table(parent/arm/"return_alarms.csv"):
            details[r["programme"],r["shot"],int(r["case_start"]),int(r["case_end"])].append(r)
        for r in table(parent/arm/"evidence.csv"):
            if int(r["guard"]):
                guards[r["programme"],r["shot"]].add(int(r["pts"]))
        for _,w in review.jobs(args.job,arm):
            n = w["scope"]["programme_id"]
            ref = metadata["programmes"][n]
            summary = read(w["out"]/"automatic/summary.json")
            require(summary["camera"]["sha256"]==ref["camera"] and digest(w["source"])==ref["source"]
                    and w["field"]==ref["field"],"source changed since validation")
            manifest[n] = {}
            for k,item in summary["shots"].items():
                data = read(checks/n/(k+".json"))
                s = data["summary"]
                name = s["option"]
                chosen = root/"frozen"/n/(k+".npz")
                require(digest(chosen)==s["signature"]["camera"]==item["final"]["camera"]
                        ==digest(w["out"]/"automatic"/item["selected"]/(k+".npz")),
                        "changed selected shot")
                active[n,k] = set()
                conflict = []
                if name!="baseline":
                    guard = read(checks/n/(k+".secondary.json"))
                    require(guard["camera"]==s["camera"] and guard["option"]==name,"mismatched final check")
                    conflict=guard["violations"]
                    if conflict:
                        name="baseline"
                    else:
                        chosen = runs[name]/n/k/"candidate.npz"
                        require(digest(chosen)==s["camera"],"changed output camera")
                        with np.load(chosen) as p:
                            active[n,k]=set(map(int,p["refit_pts"]))
                        require(not (active[n,k] & guards[n,k]),"changed protected exposure")
                applied = name!="baseline"
                with np.load(root/"frozen"/n/(k+".npz")) as source:
                    old = source["err"]
                new = old
                if applied:
                    with np.load(chosen) as target:
                        new = target["err"]
                cost = projection_cost(old, new)
                require(cost["good"] == s["good"] and len(old) == s["observations"] and
                        cost["recovered"] == (s["improved_rows"] if applied else 0),
                        "inconsistent projection accounting")
                costs[n,k] = dict(programme=n, shot=k, variant=name, tasks=0, **cost)
                manifest[n][k]=dict(path=str(chosen.resolve()),sha256=digest(chosen),variant=name,
                    parent=s["signature"]["camera"],field=w["field"],source=ref["source"])
                for row in data["alarms"]:
                    if not applied:
                        row.update(after=row["before"],primary=False,verified=False)
                    alarms.append(row)
                for point in data["points"]:
                    if not applied:
                        point={key:x for key,x in point.items() if not key.startswith("after_")}
                        point.update(after=point["before"],primary_clear=False,confirmed=False,second_clear=False)
                        point.update({"after_"+key[7:]:v for key,v in point.items() if key.startswith("before_")})
                    points.append(dict(programme=n,shot=k,**point))
                shots.append(dict(programme=n,shot=k,variant=name,attempted=s["option"],rejected=len(conflict),
                    frames=s["frames"],intervals=s["intervals"],readings=s["readings"],observations=s["observations"],
                    good=s["good"],improved=s["improved_rows"] if applied else 0,changed=len(active[n,k]),
                    before=s["alarm_windows"],after=s["alarms_after"] if applied else s["alarm_windows"],
                    ticks=s["alarms"],tick_reduction=s["recovered"] if applied else 0,
                    verified=s["confirmed"] if applied else 0,guarded=len(guards[n,k])))
    audited={(r["programme"],r["shot"],r["material"],r["first_pts"],r["last_pts"]):r for r in alarms}
    require(len(audited)==len(alarms) and len(shots)==len(active),"duplicate comparison")
    disposition,remaining = {},[]
    for r in work:
        n,k,lo,hi = r["programme"],r["shot"],r["first_pts"],r["last_pts"]
        state = case_status(r,details[n,k,lo,hi],audited)
        if guards[n,k].intersection(queue.span(r,r["step"])):
            state="keep"
        disposition[r["id"]]=state
        if state!="verified":
            remaining.append(r)
        else:
            costs[n,k]["tasks"] += 1
    if args.sample:
        require(Path(args.sample).name==args.sample and args.sample not in (".",".."),"invalid sample path")
        study=parent/args.sample
        plan=read(study/"plan.json")
        index={r["id"]:r for r in work}
        for i,group in enumerate(("A","B")):
            path=study if not i else study/"B"
            session=read(path/("session-"+group+".json"))
            require(session["study"]==read(path/"study.json")["study"] and
                    session["schema"]=="ptz-review-time/1","wrong human response version")
            submitted={u["id"]:u for u in session["events"]}
            require(len(submitted)==len(plan["pairs"])==len(session["events"]),"incomplete judgment log")
            for number,pair in enumerate(plan["pairs"],1):
                answer=submitted[pair[i]]
                row=index[pair[i]]
                require(answer["complete_view"] and answer["mode"]=="after","unverified human response")
                change=active[row["programme"],row["shot"]]
                manual.append(dict(batch=group,number=number,programme=row["programme"],shot=row["shot"],
                    material=row["return_material"],human=answer["answer"],first_pts=row["first_pts"],
                    last_pts=row["last_pts"],peak_pts=row["focus_pts"],step=row["step"],
                    changed_core=len(change.intersection(queue.span(row,row["step"]))),
                    changed_clip=sum(row["start_pts"]<=t<=row["end_pts"] for t in change),
                    status=disposition[row["id"]],elapsed_ms=answer["elapsed_ms"],id=row["id"]))
    totals=dict(shots=len(shots),variants=dict(Counter(r["variant"] for r in shots)),
                before=queue.workload(work),after=queue.workload(remaining),
                visits=dict(Counter(disposition.values())),judgments=dict(Counter(r["status"] for r in manual)),
                alarms=dict(Counter("verified" if v["verified"] else "primary_only" if v["primary"]
                                    else "open" for v in alarms)),
                sums={k:sum(s[k] for s in shots) for k in ("frames","intervals","observations","readings","good",
                      "improved","changed","before","after","ticks","tick_reduction","verified","guarded")})
    require(totals["sums"]["ticks"]==len(points) and totals["sums"]["verified"]==sum(r["verified"]for r in alarms),
            "inconsistent verification results")
    changed = [c for c in costs.values() if c["variant"] != "baseline"]
    strict = [c for c in changed if c["good_sse_after"] <= c["good_sse_before"]]
    good = totals["sums"]["good"]
    require(good > 0, "no passing original projections to compare")
    totals["original_good"] = dict(
        rms_before=float(np.sqrt(sum(c["good_sse_before"] for c in costs.values()) / good)),
        rms_after=float(np.sqrt(sum(c["good_sse_after"] for c in costs.values()) / good)),
        worsened_gt_half=sum(c["worsened_gt_half"] for c in changed),
        improved_gt_half=sum(c["improved_gt_half"] for c in changed),
        worst_increase=max((c["worst_increase"] for c in changed), default=0.),
        shots_without_rms_increase=len(strict), tasks_saved_without_rms_increase=sum(c["tasks"] for c in strict))
    for filename,values in (("projection_cost",list(costs.values())),("shots",shots),("alarms",alarms),
            ("readings",points),("human",manual),
            ("visits",[dict(r,assessment=disposition[r["id"]])for r in work]),("remaining",remaining)):
        if values:
            csv_file(root/(filename+".csv"),values)
    save_json(root/"selection.json",manifest)
    save_json(root/"summary.json",totals)
    print(totals)
    return 0
