"""Audit tracked ring failures as a new layer on top of the frozen review queue."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import ptz_review_arcs as arcs, ptz_review_tracking as track
from . import ptz_review_decisions as decisions, ptz_review_audit as audit
from . import ptz_review_queue as queue, ptz_review_reread as rd
from .ptz_acceptance import table
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_audit import save_json


def provenance(folder):
    return dict(reader=digest(arcs.__file__),capture=digest(folder/"capture.json"),
                sampler=digest(track.__file__),templates=digest(arcs.ring.__file__),
                correlation=digest(rd.shapes.__file__))


def verify(folder):
    status = read(folder/"tracking"/"tracked.json")
    require(status["meta"]==provenance(folder)
            and all(digest(folder/"tracking"/k)==h for k,h in status["files"].items()),"stale tracking "+str(folder))
    return status


def measure(folder,step):
    meta = provenance(folder)
    if (folder/"tracking"/"tracked.json").exists():
        return verify(folder)["counts"]
    checks,links,edges = arcs.run(folder,step,track.RADIUS)
    (folder/"tracking").mkdir(exist_ok=True)
    files = {}
    for name,data in (("targets",checks),("links",links),("edges",edges)):
        p = folder/"tracking"/(name+".csv")
        csv_file(p,data)
        files[p.name] = digest(p)
    require(provenance(folder)==meta,"changed during tracking")
    counts = dict(Counter(r["stage"] for r in checks))
    save_json(folder/"tracking"/"tracked.json",dict(meta=meta,files=files,counts=counts))
    return counts


def acquire(args,first,parent,root):
    jobs = {}
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(args.workers) as workers:
        for w,k,_,dest,meta,archive in track.inventory(args,first,parent,root):
            track.verify(dest,meta)
            jobs[workers.submit(measure,dest,w["step"])] = (archive,dest)
        for future in as_completed(jobs):
            archive,dest = jobs[future]
            counts = future.result()
            totals["archive" if archive else args.arm].update(counts)
            print(dest.parent.name,dest.name,counts,flush=True)
    print(dict(totals))
    return 0


def run(args):
    first,parent,root = track.sources(args)
    if args.stage=="ring-track":
        return acquire(args,first,parent,root)
    return adjudicate(args,first,parent,root)

def point(row,reason,step):
    """Return four signed measurements only if both temporal anchors and both lobes survived."""
    if row["stage"]!="verified" or row["status"]!="direct":
        return
    t = int(row["pts"])
    for side,sign in (("prior",-1),("next",1)):
        delta = (int(row[side+"_source"])-t)*sign
        require(0<delta<=track.RADIUS*step and delta%step==0,"foreign anchor time")
    prop = "width" if reason=="ring_width" else "dx"
    if not int(row[prop+"_consistent"]):
        return
    if reason in ("ring_width","ring_tips","ring_shift") and min(int(row[h+"_tip"]) for h in ("left","right"))<8:
        return
    return [float(row[h+prop]) for h in ("","check_","prior_","next_")]


def longest(ticks,step):
    return max(queue.groups(ticks,step),key=len,default=[])


def judge(trigger,index,step):
    """Do not pool detections across time gaps, different materials, directions, or alarms."""
    h,m = trigger["reason"],trigger["material"]
    require(h in ("ring_contour","ring_tips","ring_shift","ring_width"),"unknown alarm")
    limit = 12 if h=="ring_width" else 8
    need = 1 if h=="ring_tips" else 3
    prop = "width" if h=="ring_width" else "dx"
    sign = 1 if float(trigger["peak_px"])>0 else -1
    native,tracked,hits,opposite,fine = [],[],[],[],[]
    ticks = queue.span(trigger,step)
    for t in ticks:
        row = index[t,m]
        require((int(row["pts"]),row["material"])==(t,m),"changed read address")
        if row.get("status")=="direct":
            native.append(t)
            if max(sign*float(row[p+prop]) for p in ("","check_"))<=-limit:
                opposite.append(t)
        values = point(row,h,step)
        if values is None:
            continue
        tracked.append(t)
        if min(sign*x for x in values)>=limit:
            hits.append(t)
            if row["scale"]=="fine":
                fine.append(t)
    best = longest(hits,step)
    if opposite:
        outcome = "conflict"
    elif len(best)>=need:
        outcome = "reject"
    elif len(longest(native,step))<need:
        outcome = "edges"
    elif len(longest(tracked,step))<need:
        outcome = "tracking"
    else:
        outcome = "threshold"
    return dict(reason=h,material=m,first_pts=ticks[0],last_pts=ticks[-1],peak_pts=int(trigger["peak_pts"]),
                peak_px=float(trigger["peak_px"]),audit_source=trigger["audit_source"],source_row=trigger["source_row"],
                limit=limit,minimum=need,requested=len(ticks),direct=len(native),tracked=len(tracked),
                opposite=len(opposite),hits=len(hits),longest=len(best),fine_run=len(longest(fine,step)),
                from_pts=best[0] if best else "",to_pts=best[-1] if best else "",outcome=outcome)


def classify(visit,trials,protected):
    """The unit of work is always the complete original human visit."""
    require(trials,"empty case")
    pending = [r for r in trials if r["outcome"]!="reject"]
    locked = protected or bool(set(visit["question"].split("|"))-
                               {"unsupported_geometry","reread_missing","reread_border"})
    reasons = {r["outcome"] for r in pending}
    if locked:
        reasons.add("protected")
    focus = max(pending,key=lambda r:abs(r["peak_px"])/r["limit"])["peak_pts"] if pending else visit["peak_pts"]
    return dict(action="review" if reasons else "reject",triggers=len(trials),
                reproduced=len(trials)-len(pending),pending=len(pending),protected=int(locked),
                fine_only=int(not reasons and all(a["fine_run"]>=a["minimum"] for a in trials)),
                ring_question="|".join(sorted(reasons)),ring_focus=int(focus),
                unresolved_material=queue.material_list({(r["reason"],r["material"]) for r in pending}))


def verified_rows(folder,step):
    verify(folder)
    edges = {(int(r["pts"]),r["material"]):r for r in table(folder/"tracking/edges.csv")}
    links = {(int(r["pts"]),r["material"],r["scale"],int(r["source"])):r
             for r in table(folder/"tracking/links.csv") if r["stage"]=="linked"}
    output = {}
    for row in table(folder/"tracking/targets.csv"):
        t,m = int(row["pts"]),row["material"]
        require((t,m) not in output and int(edges[t,m]["target"]),"duplicate or unrequested frame")
        if row["stage"]=="verified":
            point(row,"ring_contour",step)
            for name in ("prior","next"):
                s = int(row[name+"_source"])
                link = links[t,m,row["scale"],s]
                require(int(edges[s,m]["clear"]) and all(float(link[lobe+"_cycle"])<=2. and
                        float(link[lobe+"_ncc"])>=.68 and float(link[lobe+"_gap"])>=.012
                        for lobe in ("left","right")),"incomplete two-sided tracks")
                require(all(link[axis]==row[name+"_"+axis] for axis in ("dx","dy","width")),
                        "transfer mismatch")
        output[t,m] = row
    return output


def controls(root,labels):
    probes = {}
    for k in sorted({r["shot"] for r in labels}):
        folder = root/"archive"/k
        sig = read(folder/"capture.json")
        require(sig["meta"]["control"]==digest(root/"control/summary.json"),"invalid historical replay")
        track.verify(folder,sig["meta"])
        step = sig["meta"]["step"]
        for key,row in verified_rows(folder,step).items():
            probes[k,*key] = row,step
    summary,rows = Counter(),[]
    require(len(probes)==len(labels),"incomplete labelled sample")
    for label in labels:
        r,step = probes[label["shot"],int(label["pts"]),label["material"]]
        pos = label["positive"]=="True"
        sign = 1 if float(label["tips_px"])>0 else -1
        val = point(r,"ring_contour",step)
        hit = val is not None and (min(val)>=8 or max(val)<=-8)
        direct = r.get("status")=="direct" and abs(float(r["dx"]))>=8
        name = "positive" if pos else "normal"
        summary[name] += 1
        summary[name+"_tracked"] += int(val is not None)
        summary[name+"_hit"] += int(hit)
        summary[name+"_direct"] += int(direct)
        require(not hit or pos and min(sign*x for x in val)>=8,"historical tracking regression")
        rows.append(dict(label,tracked=int(val is not None),track_hit=int(hit),direct_hit=int(direct),
                         track_stage=r["stage"],**{k:r.get(k) for k in ("dx","check_dx","prior_dx","next_dx")}))
    return rows,dict(summary)


def policy(parent,root):
    return dict(previous=digest(parent/"rules.json"),sampler=digest(track.__file__),
                tracker=digest(arcs.__file__),decision=digest(__file__),
                control=digest(root/"control/summary.json"),labels=digest(root/"control/labels.csv"))


def tickets(path):
    result = table(path)
    for r in result:
        for h in ("first_pts","last_pts","start_pts","end_pts","peak_pts","exposures","frames",
                  "step","tb_num","tb_den","support","veto","urgent"):
            r[h] = int(r[h])
    return result


def keys(rows):
    return {(r["programme"],r["shot"],t) for r in rows for t in queue.span(r,r["step"])}


def adjudicate(args,first,parent,root):
    arm = args.arm
    work,base,original = root/arm,parent/arm,first/arm
    stamp = digest(base/"results.json")
    previous = read(base/"results.json")
    rules = policy(parent,root)
    if arm=="fresh":
        require(read(root/"rules.json")==rules,"freeze rules on the existing arm first")
        prior = read(root/"existing/results.json")
        require(prior["safety"] and prior["rules"]==digest(root/"rules.json") and
                not {v["source"] for v in prior["programmes"].values()} &
                {v["source"] for v in previous["programmes"].values()},"reused programme or unsafe queue")
    cfg = read(args.job)
    spec = Path(args.job).resolve().parent/cfg["benchmark"]
    history = Path(read(spec)["job"]).parent.name
    labels = table(root/"control/labels.csv")
    scope = track.tasks(original,base)
    current = tickets(base/"after.csv")
    before = tickets(base/"before.csv")
    require(queue.compare(before,current)==previous["efficiency"],"changed parent time")
    timeline = table(base/"evidence.csv")
    by_pts = {(r["programme"],r["shot"],int(r["pts"])):r for r in timeline}
    require(len(timeline)==len(by_pts) and keys(current)=={key for key,r in by_pts.items()
            if int(r["queued"])},"wrong previous queue")
    cases,detail,checks,old,previous_queue,sources = {},[],[],[],[],{}
    programmes,ledger = {},[]
    for job,w in audit.jobs(args.job,arm):
        n = w["scope"]["programme_id"]
        step = w["step"]
        control = labels if n==history else []
        a,b,shots,tests,source = decisions.replay(w,job,original,control,cfg["challenges"])
        old.extend(a)
        previous_queue.extend(b)
        checks.extend(tests)
        ref = previous["programmes"][n]
        require(all(source[key]==ref[key] for key in ("camera","field","source","held_out")),
                "changed frozen camera or field")
        for k,events in shots.items():
            require(all(by_pts[n,k,t]["previous"]==ev["decision"] for t,ev in events.items()),
                    "different first-stage decisions")
            todo = [key for key in scope if key[:2]==(n,k)]
            if not todo:
                continue
            folder = work/n/k
            track.verify(folder,dict(code=digest(track.__file__),parent=stamp,source=source,step=step,tb=w["tb"]))
            index = verified_rows(folder,step)
            sources[n+"/"+k+"/tracking/tracked.json"] = digest(folder/"tracking/tracked.json")
            ledger.extend(dict(programme=n,shot=k,**r) for r in index.values())
            wanted = set()
            for key in todo:
                visit,items = scope[key]
                protected = any(int(by_pts[n,k,t]["guard"]) and by_pts[n,k,t]["verdict"]=="review"
                                for t in queue.span(visit,step))
                trials = [dict(programme=n,shot=k,case_start=key[2],case_end=key[3],**judge(z,index,step))
                          for z in items]
                wanted.update((t,z["material"]) for z in items for t in queue.span(z,step))
                cases[key] = dict(visit,**classify(visit,trials,protected))
                detail.extend(trials)
            require(wanted==index.keys(),"missing or extra ring reading")
        print(n,Counter(r["action"] for k,r in cases.items() if k[0]==n),flush=True)
    require(set(cases)==set(scope),"unaddressed ring task")
    decisions.existing_rows(old,base/"before.csv")
    decisions.existing_rows(previous_queue,original/"after.csv")
    require([rd.address(x) for x in current if x["kind"]!="returned"]==
            [rd.address(x) for x in previous_queue],"changed retained visits")
    decisions.existing_rows([x for x in current if x["kind"]=="returned"],base/"returned.csv")
    after,removed = [],[]
    for task in current:
        key = rd.address(task)
        if key not in cases:
            after.append(task)
        elif cases[key]["action"]=="reject":
            removed.append(task)
        else:
            after.append(dict(task,**{h:cases[key][h] for h in
                                     ("ring_question","ring_focus","unresolved_material","reproduced","triggers")}))
    seen,cut = keys(after),keys(removed)
    require(not seen & cut and seen|cut==keys(current) and len(seen)==sum(r["exposures"] for r in after),
            "duplicated or truncated review")
    require(keys(tickets(base/"before.csv"))>=cut,"new task removed")
    for key,r in by_pts.items():
        prev = r["verdict"]
        if key in cut:
            require(prev in ("review","veto"),"incorrect release")
        r.update(prior_verdict=prev,prior_queued=r["queued"],queued=int(key in seen),
                 verdict="veto" if key in cut else prev,resolved=int(key in cut))
        require((r["verdict"]!="review" or key in seen) and
                (not int(r["guard"]) or r["verdict"] in ("review","veto")),"lost protected evidence")
    steps = {r["programme"]:r["step"] for r in before}
    for x in checks:
        n,k = x["programme"],x["shot"]
        x["review_frames"] = sum((n,k,t) in seen for t in queue.span(x,steps[n]))
    require(checks==previous["checks"],"different challenge coverage")
    for n,ref in previous["programmes"].items():
        def take(rows):
            return [r for r in rows if r["programme"]==n]
        programmes[n] = dict(ref,previous_verdicts=ref["verdicts"],
                             verdicts=dict(Counter(r["verdict"] for r in take(timeline))),
                             ring_actions=dict(Counter(r["action"] for r in take(cases.values()))),
                             efficiency=queue.compare(take(before),take(after)))
    tables = dict(before=before,after=after,ring_cases=list(cases.values()),ring_alarms=detail,
                  targets=ledger,removed=removed,evidence=timeline,challenges=checks)
    history_stats = {}
    if arm=="existing":
        decisions.existing_rows(labels,base/"history.csv")
        probes,history_stats = controls(root,labels)
        tables.update(history=probes)
    require(stamp==digest(base/"results.json") and rules==policy(parent,root),"modified while reviewing")
    queue.freeze(root,rules)
    files = {}
    for name,rows in tables.items():
        path = work/(name+".csv")
        csv_file(path,rows)
        files[path.name] = digest(path)
    report = dict(parent_name=args.parent,parent=stamp,rules=digest(root/"rules.json"),
                  inputs=sources,outputs=files,programmes=programmes,efficiency=queue.compare(before,after),
                  incremental=queue.compare(current,after),previous=previous["efficiency"],control=history_stats,
                  cases=dict(Counter(x["action"] for x in cases.values())),
                  reasons=dict(Counter(x["ring_question"] for x in cases.values() if x["action"]=="review")),
                  alarms=dict(Counter(r["outcome"] for r in detail)),
                  checks=checks,historical=previous["historical"],safety=True)
    save_json(work/"results.json",report)
    print(arm,report["efficiency"],report["cases"],report["control"])
    return 0
