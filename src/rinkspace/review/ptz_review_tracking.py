"""Collect native ring neighbourhoods without using the alarm as a displacement prior."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import ptz_review_audit as audit, ptz_review_queue as queue
from . import ptz_review_decisions as decisions, ptz_review_reread as rd
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file
from .ptz_ring_check import conic

RADIUS = 8


def selected(r):
    return r["kind"] in ("decision","returned") and all(
        m.startswith("ring_") for m in r["material"].split("|"))


def sources(args):
    parent = audit.root(args.job,args.parent)
    root = audit.root(args.job,args.output)
    base = parent/args.arm
    report = read(base/"results.json")
    first = audit.root(args.job,report["parent_name"])
    require(root.resolve() not in (parent.resolve(),first.resolve()),"use a new output")
    prev,orig = read(parent/"rules.json"),read(first/"rules.json")
    require(prev["code"]==digest(decisions.__file__) and prev["reader"]==rd.signature()
            and prev["parent"]==digest(first/"rules.json") and orig["job"]==digest(args.job)
            and orig["acquisition"]==audit.signature() and orig["code"]==digest(queue.__file__),
            "first or second review changed")
    require(report["parent"]==digest(first/args.arm/"results.json") and report["safety"]
            and report["rules"]==digest(parent/"rules.json")
            and all(digest(base/k)==h for k,h in {**report["outputs"],**report["inputs"]}.items()),
            "changed review")
    rd.selection(first/args.arm)
    spec = Path(args.job).resolve().parent/read(args.job)["benchmark"]
    control = read(root/"control"/"summary.json")
    require(control["manifest"]==digest(spec) and not control["failed"]
            and digest(root/"control"/"labels.csv")==prev["labels"],"changed historical control")
    return first,parent,root


def tasks(first,base):
    """Exactly the source triggers of each open question, not unrelated alerts in a long visit."""
    index = defaultdict(list)
    for r in table(first/"routes.csv"):
        if r["reason"].startswith("ring_"):
            index[r["programme"],r["shot"]].append(r)
    returned = defaultdict(list)
    for a in table(base/"verdicts.csv"):
        if a["outcome"] not in ("reject","false_alarm"):
            returned[a["programme"],a["shot"],int(a["case_start"]),int(a["case_end"])].append(a)
    scope = {}
    for visit in table(base/"after.csv"):
        if not selected(visit):
            continue
        key = rd.address(visit)
        n,k,a,b = key
        step = int(visit["step"])
        expected = set(visit["material"].split("|"))
        items = []
        if visit["kind"]=="returned":
            items = returned[key]
        else:
            for r in index[n,k]:
                if r["reason"]+" "+r["material"] not in expected or int(r["first_pts"])>b or int(r["last_pts"])<a:
                    continue
                if r["audit_source"]=="history":
                    items.append(dict(r,peak_pts=r["pts"] or r["first_pts"],peak_px=r["final"]))
                elif (r["audit_source"]=="alternate" or r["evidence"]=="measured" and r["level"]=="check"):
                    if len(queue.span(r,step))>=3 and float(r["severity"])>=2 and int(r["same_support"])<3:
                        items.append(r)
        if visit["question"]=="historical_change":
            for m in expected:
                reason,label = m.split(" ",1)
                for r in table(base/"history.csv"):
                    if (r["shot"]==k and r["material"]==label and r["detected"]=="0"
                            and a<=int(r["pts"])<=b):
                        items.append(dict(reason=reason,material=label,first_pts=r["pts"],last_pts=r["pts"],
                                          peak_pts=r["pts"],peak_px=r["tips_px"],audit_source="history",source_row=""))
        addressed = queue.coverage(items,step)
        require(items and addressed<=set(queue.span(visit,step))
                and (len(items)==int(visit["unresolved"]) if visit["kind"]=="returned" else len(addressed)==int(visit["urgent"]))
                and key not in scope
                and {r["reason"]+" "+r["material"] for r in items}==expected,"missing trigger "+str(key))
        scope[key] = (visit,items)
    return scope


def projected(f,c,keys,label,i):
    house,edge = label.rsplit(":",1)
    inner = {"inner":"center","outer":"middle"}[edge]
    pair = [label,house+":"+inner]
    xyz = np.concatenate([f.exact(keys[m],np.arange(128)/128.) for m in pair])
    p = c.project(f.core,np.full(len(xyz),i),xyz)
    if p["status"].any():
        return
    rings = [conic(t) for t in np.split(p["uv"],2)]
    if any(z is None for z in rings):
        return
    return np.array(rings)


def capture(w,k,wanted,dest,meta,archive):
    cv2.setNumThreads(1)
    f = audit.field(w)
    f.core.motion_projection_threads = 1
    if archive:
        _,_,c = rd.ptz_replay.packet(w,k)
    else:
        path = w["out"]/"automatic"
        item = read(path/(k+".json"))
        exported = path/item["selected"]/(k+".npz")
        require(digest(exported)==item["final"]["camera"],"changed camera")
        c = audit.replace_camera(exported)
    boxes,clock = rd.people(w,c.pts)
    require(np.array_equal(clock,c.pts) and np.all(np.diff(clock)==w["step"]),"non-native masks")
    keys = {p["label"]:key for key,p in f.paths.items() if p["kind"]==1}
    needed = defaultdict(set)
    for t,m in wanted:
        i = int(np.searchsorted(clock,t))
        require(i<len(clock) and clock[i]==t,"wrong target PTS")
        for j in range(max(0,i-RADIUS),min(len(clock),i+RADIUS+1)):
            needed[j].add(m)
    hud = list((rd.policy(w) or w)["hud"])
    data,records = {},[]
    ticks = sorted(needed)
    for run in np.split(ticks,np.flatnonzero(np.diff(ticks)>40)+1):
        for j,planes,gate in frames(w,clock[run[0]:run[-1]+1]):
            i = int(run[0]+j)
            if i not in needed:
                continue
            hide = hud+boxes[i]+([gate["xy_bounds"]] if gate else [])
            for label in sorted(needed[i]):
                t = int(clock[i])
                row = dict(pts=t,material=label,frame=i,target=int((t,label) in wanted),status="masked")
                records.append(row)
                if not boxes[i]:
                    continue
                cones = projected(f,c,keys,label,i)
                row["status"] = "projection"
                if cones is None:
                    continue
                x,y,a,b,s = cones[0]
                padx,pady = 1.32*a+40,1.52*b+abs(s)*1.4+36
                l,r = max(0,int(x-padx)),min(1920,int(x+padx+1))
                top,bot = max(0,int(y-pady)),min(1080,int(y+pady+1))
                if r-l<50 or bot-top<18:
                    continue
                # Store exact, unwarped luma. Masked sites are sentinels, never dark observations.
                crop = planes[0][top:bot,l:r].copy()
                for x0,y0,x1,y1 in hide:
                    lo,hi = max(l,int(x0)-4),min(r,int(x1)+5)
                    u,v = max(top,int(y0)-4),min(bot,int(y1)+5)
                    if lo<hi and u<v:
                        crop[u-top:v-top,lo-l:hi-l] = 0
                name = str(len(records))
                row.update(status="native",name=name,x=l,y=top)
                data["i"+name] = crop
                data["p"+name] = cones
    require(sum(r["target"] for r in records)==len(wanted),"missing target")
    dest.mkdir(parents=True,exist_ok=True)
    csv_file(dest/"index.csv",records)
    np.savez(dest/"native.npz",**data)
    save_json(dest/"capture.json",dict(meta=meta,targets=len(wanted),frames=len(records),
              files={p:digest(dest/p) for p in ("index.csv","native.npz")}))
    return len(wanted),len(records)


def archive_work(path):
    spec = read(path)
    w = audit.prepare(path.parent/spec["job"],spec["output"])
    w.update(closed=True,verified=True,solution="solution",
             marking_depth_mm=read(w["out"]/"review"/"summary.json").get("marking_depth_mm",0.))
    require(w["source_sha256"]==spec["source"] and w["field"]==spec["field"]
            and digest(w["mask"])==spec["mask"],"historical source changed")
    return w


def inventory(args,first,parent,root):
    arm = args.arm
    base = parent/arm
    version = digest(__file__)
    if arm=="existing":
        path = Path(args.job).resolve().parent/read(args.job)["benchmark"]
        w = archive_work(path)
        seeds = defaultdict(set)
        for r in table(root/"control"/"labels.csv"):
            seeds[r["shot"]].add((int(r["pts"]),r["material"]))
        for k,items in seeds.items():
            meta = dict(code=version,control=digest(root/"control"/"summary.json"),
                        packet=digest(w["out"]/(k+"_final_data.npz")),step=w["step"],tb=w["tb"])
            yield w,k,items,root/"archive"/k,meta,True
    requests = defaultdict(set)
    for (n,k,_,_),(visit,issues) in tasks(first/arm,base).items():
        for r in issues:
            requests[n,k].update((t,r["material"]) for t in queue.span(r,int(visit["step"])))
    for job,w in audit.jobs(args.job,arm):
        n = w["scope"]["programme_id"]
        source = audit.verify(w)
        require(source==read(first/arm/n/"evidence.json")["signature"]["inputs"],"changed export")
        meta = dict(code=version,parent=digest(base/"results.json"),source=source,step=w["step"],tb=w["tb"])
        for k in w["shots"]:
            if (n,k) in requests:
                yield w,k,requests.pop((n,k)),root/arm/n/k,meta,False
    require(not requests,"unknown jobs")


def verify(dest,meta):
    saved = read(dest/"capture.json")
    require(saved["meta"]==meta and all(digest(dest/p)==h for p,h in saved["files"].items()),
            "changed native capture "+str(dest))


def run(args):
    first,parent,root = sources(args)
    pending = {}
    with ProcessPoolExecutor(args.workers) as workers:
        for job in inventory(args,first,parent,root):
            w,k,_,dest,meta,_ = job
            if (dest/"capture.json").exists():
                verify(dest,meta)
                continue
            pending[workers.submit(capture,*job)] = (dest.parent.name,k)
        for future in as_completed(pending):
            print(*pending[future],future.result(),flush=True)
    return 0
