"""Inventory and remeasure each disputed material in costly frozen review visits."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2

from . import ptz_review_audit as audit, ptz_review_queue as queue
from . import ptz_review_reread as reread, ptz_review_counterproof as counter
from . import ptz_review_tracking as capture, ptz_review_tracked as tracked
from .ptz_acceptance import table
from .ptz_inputs import digest, read, require

address = reread.address
ref = counter.ref_key


def selected(r):
    if r["kind"] not in ("decision", "returned"):
        return False
    multi = "|" in r["material"] or "|" in r["signals"]
    long = r["frames"]*r["step"]*r["tb_num"] >= 2*r["tb_den"]
    geometry = any(m and m.split()[0] not in queue.MOTION for m in r["material"].split("|"))
    return geometry and (multi or long)


def order(r):
    duration = r["frames"]*r["step"]*r["tb_num"]/r["tb_den"]
    return -duration, -len(r["material"].split("|")), address(r)


def severe(r):
    """Match the original evidence threshold used in queue.assess."""
    if r["audit_source"]!="alternate" and not (
            r["audit_source"]=="original" and r["level"]=="check" and r["evidence"]=="measured"):
        return False
    h = r["reason"]
    n = int(r["exposures"])
    persistent = h in queue.MOTION or n>=(3 if h.startswith("ring") else 5)
    return (persistent and float(r["severity"])>=2.
            and int(r["same_support"])<(1 if h in queue.MOTION else min(3,n)))


def sources(args):
    parent = audit.root(args.job,args.parent)
    root = audit.root(args.job,args.output)
    base = parent/args.arm
    previous = read(base/"results.json")
    ring = audit.root(args.job,previous["parent_name"])
    proof = read(ring/args.arm/"results.json")
    p = SimpleNamespace(job=args.job,arm=args.arm,parent=proof["parent_name"],output=previous["parent_name"])
    first,second,_ = capture.sources(p)
    require(root.resolve() not in {x.resolve() for x in (parent,ring,first,second)}, "new output required")
    for folder,report,prior,rule in ((ring,proof,second,tracked.policy(second,ring)),
                                     (parent,previous,ring,counter.policy(ring,parent))):
        work = folder/args.arm
        require(report["safety"] and report["parent"]==digest(prior/args.arm/"results.json")
                and report["rules"]==digest(folder/"rules.json") and read(folder/"rules.json")==rule
                and all(digest(work/k)==h for k,h in {**report.get("inputs",{}),**report["outputs"]}.items()),
                "changed upstream evidence "+str(folder))
    return SimpleNamespace(first=first/args.arm,second=second/args.arm,ring=ring/args.arm,base=base,
                           root=root,work=root/args.arm,previous=previous,stamp=digest(base/"results.json"))


def inventory(paths):
    current = tracked.tickets(paths.base/"after.csv")
    scope = {address(t):t for t in sorted(current,key=order) if selected(t)}
    require(len(scope)==sum(map(selected,current)), "duplicate review")
    routes,returned = defaultdict(list),defaultdict(list)
    for r in table(paths.first/"routes.csv"):
        if severe(r):
            routes[r["programme"],r["shot"]].append(r)
    for a in table(paths.second/"verdicts.csv"):
        if a["outcome"] not in ("reject","false_alarm"):
            returned[ref(a)].append(a)
    plan = defaultdict(list)
    for key,t in scope.items():
        n,k,lo,hi = key
        if t["kind"]=="returned":
            items = returned[key]
            require(len(items)==int(t["unresolved"]), "unmatched returned visit")
        else:
            items = [dict(r,case_start=lo,case_end=hi) for r in routes[n,k]
                     if int(r["first_pts"])<=hi and int(r["last_pts"])>=lo and
                     (r["reason"]+" "+r["material"]).strip() in t["material"].split("|")]
        require(all(lo<=int(r["first_pts"])<=int(r["last_pts"])<=hi for r in items),
                "cross-visit alarm")
        if set(t["question"].split("|"))<={"unsupported_geometry","unsupported_motion"}:
            require(items and len(queue.coverage(items,t["step"]))==t["urgent"] and
                    queue.material_list({(a["reason"],a["material"]) for a in items})==t["material"],
                    "incomplete dispute reconstruction")
        plan[n,k].extend(items)
    return current,scope,plan


def wanted(entries):
    return {(t,a["material"]) for a in entries if a["reason"].startswith("ring_")
            for t in queue.span(a,int(a["step"]))}


def requests(scope, entries):
    # Old returned tasks already have native second readings. Previously inspected
    # ring tasks also retain both successful and failed tracks, without retries.
    # Endpoint shift requires both real tips. The reflection reader describes
    # contours only, so use the dedicated two-ended tracker for that signal.
    new = [r for r in entries if scope[ref(r)]["kind"]=="decision" and r["reason"]!="ring_shift"]
    extra = [dict(r,step=scope[ref(r)]["step"]) for r in entries if not scope[ref(r)]["ring_question"]]
    return new,wanted(extra)


def metadata(paths,source):
    return dict(source=source,reader=reread.signature(),code=digest(__file__),
                tracker=digest(capture.__file__),parent=paths.stamp)


def measure(w,k,rows,targets,dest,meta):
    cv2.setNumThreads(1)
    if rows:
        if not (dest/"done.json").is_file():
            reread.task(w,k,rows,dest,meta)
        reread.verified(dest,meta)
    if targets:
        folder = dest/"rings"
        if not (folder/"capture.json").is_file():
            capture.capture(w,k,targets,folder,meta,False)
        capture.verify(folder,meta)
        tracked.measure(folder,w["step"])
    return len(rows),len(targets)


def run(args):
    paths = sources(args)
    _,scope,plan = inventory(paths)
    jobs = {}
    for _,w in audit.jobs(args.job,args.arm):
        n = w["scope"]["programme_id"]
        source = audit.verify(w)
        require(source==read(paths.first/n/"evidence.json")["signature"]["inputs"], "new camera or scene")
        jobs[n] = w,metadata(paths,source)
    active = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (n,k),entries in plan.items():
            rows,targets = requests(scope,entries)
            if rows or targets:
                w,meta = jobs[n]
                future = pool.submit(measure,w,k,rows,targets,paths.work/"measurements"/n/k,meta)
                active[future] = (n,k)
        for future in as_completed(active):
            print(*active[future],*future.result(),flush=True)
    return 0
