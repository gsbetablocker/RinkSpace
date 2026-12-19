"""Revisit costly geometry warnings without letting one material certify a different one."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

from . import ptz_review_materials as sources, ptz_review_queue as queue
from . import ptz_review_audit as audit, ptz_review_decisions as decisions
from . import ptz_review_reread as reread, ptz_review_tracking as capture
from . import ptz_review_tracked as tracked
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file

address, ref = sources.address, sources.ref


def label(r):
    return (r["reason"]+" "+r["material"]).strip()


def identifier(r):
    return (*ref(r), r["audit_source"], r["source_row"], r["reason"], r["material"],
            int(r["first_pts"]), int(r["last_pts"]))


def original(r):
    return r["audit_source"]=="alternate" or (r["audit_source"]=="original" and
            r["level"]=="check" and r["evidence"]=="measured")


def event_key(r):
    return r["programme"], r["shot"], int(r["pts"])


def side_plan(paths,scope):
    """Do not silently discard a weakly supported veto in the shoulders of a long visit."""
    ledger = {event_key(r):r for r in table(paths.first/"evidence.csv")}
    current = {event_key(r):r for r in table(paths.base/"evidence.csv")}
    by_shot = defaultdict(list)
    for a in table(paths.first/"routes.csv"):
        if original(a):
            by_shot[a["programme"],a["shot"]].append(a)
    uncovered,extra = {},defaultdict(list)
    for key,task in scope.items():
        n,k,lo,hi = key
        step = task["step"]
        core = set(queue.span(task,step))
        missing = {t for t in core if current[n,k,t]["verdict"]=="veto"
                   and not ledger[n,k,t]["supported"]}
        if not missing:
            uncovered[key] = set()
            continue
        overlaps = []
        for a in by_shot[n,k]:
            if int(a["first_pts"])>hi or int(a["last_pts"])<lo:
                continue
            part = queue.span(a,step)
            require(set(part)<=core, "alarm crosses frozen core")
            supported = [t for t in part if label(a) in ledger[n,k,t]["supported"].split("|")]
            require(len(supported)==int(a["same_support"]), "different material support")
            minimum = 1 if a["reason"] in queue.MOTION else min(3,len(part))
            if any(len(run)>=minimum for run in queue.groups(supported,step)):
                missing.difference_update(part)
            else:
                overlaps.append(a)
        uncovered[key] = missing
        for a in overlaps:
            if missing.intersection(queue.span(a,step)):
                extra[n,k].append(dict(a,case_start=lo,case_end=hi))
    return uncovered,extra


def side_requests(entries,step):
    rows = [r for r in entries if r["reason"]!="ring_shift"]
    targets = sources.wanted([dict(r,step=step) for r in entries])
    return rows,targets


def acquire(args,paths,extra):
    jobs = {}
    for _,w in audit.jobs(args.job,args.arm):
        n = w["scope"]["programme_id"]
        source = audit.verify(w)
        require(source==read(paths.first/n/"evidence.json")["signature"]["inputs"], "changed frozen inputs")
        jobs[n] = w,sources.metadata(paths,source)
    active = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (n,k),entries in extra.items():
            w,meta = jobs[n]
            rows,targets = side_requests(entries,w["step"])
            task = pool.submit(sources.measure,w,k,rows,targets,paths.work/"support"/n/k,meta)
            active[task] = (n,k)
        for task in as_completed(active):
            print(*active[task],*task.result(),flush=True)
    return 0


def run(args):
    cv2.setNumThreads(1)
    paths = sources.sources(args)
    current,scope,plan = sources.inventory(paths)
    uncovered,extra = side_plan(paths,scope)
    if args.stage=="material-support":
        return acquire(args,paths,extra)
    return adjudicate(args,paths,current,scope,plan,uncovered,extra)

def combine(a, direct, arc, observations, step):
    """Confirm only the exact source failure. A different material's success never counts."""
    reason = a["reason"]
    conflict = direct.get("outcome")=="conflict" or arc.get("outcome")=="conflict"
    # The paired transfer tests both tips and separates diameter from shift.
    # Opposite-arc registration can corroborate a centre, not an endpoint or width.
    hit = direct.get("outcome")=="reject" and reason not in ("ring_tips","ring_width","ring_shift")
    tracked_hit = arc.get("outcome")=="reject"
    if hit and reason=="ring_contour":
        sign = 1 if float(a["peak_px"])>0 else -1
        for t in range(int(direct["from_pts"]), int(direct["to_pts"])+1, step):
            row = observations[t,a["material"]]
            if row["status"]=="direct" and min(sign*float(row[h]) for h in ("dx","check_dx"))<8:
                hit = False
                break
    if conflict:
        return "conflict","",None
    if tracked_hit:
        return "confirmed","track",arc
    if hit:
        return "confirmed",direct["method"],direct
    return "pending","",None


def check_shot(paths, w, k, source, entries, scope, side, previous, files):
    n = w["scope"]["programme_id"]
    step = w["step"]
    rows,targets = (side_requests(entries,step) if side else sources.requests(scope,entries))
    role = "support" if side else "measurements"
    dest = paths.work/role/n/k
    meta = sources.metadata(paths,source)
    new,prior = {},{}
    if rows:
        reread.verified(dest,meta)
        decisions.existing_rows(rows, dest/"alarms.csv")
        by_seq = defaultdict(list)
        for r in table(dest/"readings.csv"):
            by_seq[int(r["seq"])].append(r)
        require(set(by_seq)==set(range(len(rows))), "missing secondary measurements")
        sectors = {}
        if any(r["reason"]=="drift" for r in rows):
            f = audit.field(w)
            f.core.motion_projection_threads = 1
            folder = w["out"]/"automatic"
            selected = read(folder/(k+".json"))["selected"]
            c = audit.replace_camera(folder/selected/(k+".npz"))
            sectors = decisions.sectors(w,k,c,f)
        for i,a in enumerate(rows):
            samples = by_seq[i]
            require(reread.limits(w,a)==(float(samples[0]["limit"]),int(samples[0]["minimum"])),
                    "changed evidence threshold")
            result = decisions.decide(a,samples,step,sectors.get(int(a["peak_pts"])))
            new[identifier(a)] = dict(result,seq=i)
        files[str(dest/"done.json")] = digest(dest/"done.json")
    if targets:
        folder = dest/"rings"
        capture.verify(folder,meta)
        prior = tracked.verified_rows(folder,step)
        require(set(prior)==targets, "different new tracking addresses")
        files[str(folder/"tracking/tracked.json")] = digest(folder/"tracking/tracked.json")
    archived = {}
    if not side and any(scope[ref(a)]["ring_question"] and a["reason"].startswith("ring_") for a in entries):
        folder = paths.ring/n/k
        capture.verify(folder,dict(code=digest(capture.__file__),parent=digest(paths.second/"results.json"),
                                   source=source,step=step,tb=w["tb"]))
        archived = tracked.verified_rows(folder,step)
    result = []
    for a in entries:
        key = identifier(a)
        part = queue.span(a,step)
        require(int(a["peak_pts"]) in part, "off-clock peak")
        direct = new.get(key,a if not side and scope[ref(a)]["kind"]=="returned" else {})
        ring,obs = {},{}
        if a["reason"].startswith("ring_"):
            old = not side and bool(scope[ref(a)]["ring_question"])
            obs = archived if old else prior
            ring = tracked.judge(a,obs,step)
            if old:
                saved = previous[key]
                require(all(str(ring[s])==saved[s] for s in
                            ("outcome","longest","requested","hits","opposite","from_pts","to_pts")),
                        "changed previous ring decision")
        status,method,proof = combine(a,direct,ring,obs,step)
        threshold = ring if ring else direct
        start,end = (int(proof["from_pts"]),int(proof["to_pts"])) if proof else ("","")
        if proof:
            require(start in part and end in part and (end-start)//step+1>=int(proof["minimum"]),
                    "invalid confirmation interval")
        item = {h:a[h] for h in ("programme","shot","case_start","case_end","reason","material",
                "first_pts","last_pts","peak_pts","peak_px","audit_source","source_row")}
        result.append(dict(item,role=role,seq=direct.get("seq",""),limit=threshold["limit"],
                           minimum=threshold["minimum"],requested=len(part),result=status,method=method,
                           from_pts=start,to_pts=end,repeat=direct.get("outcome",""),
                           repeat_run=direct.get("longest",""),repeat_valid=direct.get("valid",""),
                           tracking=ring.get("outcome",""),track_run=ring.get("longest",""),
                           track_valid=ring.get("tracked","")))
    return result


def assignment(task, events, ledger, main, extra, missing):
    """Return all unresolved addresses, including overlaps, gaps and independent conflicts."""
    n,k,_,_ = address(task)
    step = task["step"]
    core = set(queue.span(task,step))
    prior = {t for t in core if ledger[n,k,t]["verdict"]=="review"}
    guard = {t for t in core if int(ledger[n,k,t]["guard"])}
    before = {t for t in core if events[t]["question"]}
    require(all(ref(a)==address(task) and set(queue.span(a,step))<=core for a in main+extra),
            "mixed material ledger")
    if task["kind"]=="returned":
        require(core==prior and len(main)==int(task["unresolved"]), "changed returned review")
    else:
        require(prior==before, "changed questions")
    active = defaultdict(set)
    unresolved = set()
    confirmed = set()
    for r in main:
        part = set(queue.span(r,step))
        require(part<=prior, "trigger outside dispute")
        for t in part:
            active[t].add((r["reason"],r["material"]))
        if r["result"]=="confirmed":
            confirmed.update(part)
        else:
            unresolved.update(part)
    lock = set(guard)
    if task["kind"]=="returned":
        if unresolved or task["question"]=="reread_conflict" or int(task["protected"] or 0):
            lock |= core
    else:
        for t in prior:
            x = events[t]
            if (x["question"]-{"unsupported_geometry","unsupported_motion"}
                    or x["disputed"]-active[t] or not active[t]):
                lock.add(t)
    keep = lock | unresolved | (prior-confirmed)
    # Confirmed supplemental evidence can explain a previously vetoed exposure.
    # It is never permitted to settle any outstanding question.
    explained = queue.coverage([r for r in extra if r["result"]=="confirmed"],step)
    unresolved_extra = queue.coverage([r for r in extra if r["result"]!="confirmed"],step)
    residual = (missing-explained) | unresolved_extra
    need = keep | residual
    if guard:
        need |= core
    require(need<=core and unresolved<=need and unresolved_extra<=need and guard<=need, "uncovered review")
    return need,prior-need,residual,lock


def material_names(main, extra, residual, events, lock, step):
    names = {(r["reason"],r["material"]) for r in main if r["result"]!="confirmed"}
    names.update((r["reason"],r["material"]) for r in extra
                 if r["result"]!="confirmed" and residual.intersection(queue.span(r,step)))
    for t in lock:
        names.update(events[t]["disputed"])
    return queue.material_list(names)


def focus(task,need,pending,events):
    """One continuous window per original visit, keeping both half-second shoulders."""
    require(need,"empty focus")
    a,b = min(need),max(need)
    step = task["step"]
    pad = round(.5*task["tb_den"]/task["tb_num"]/step)*step
    lo = max(task["start_pts"],a-pad)
    hi = min(task["end_pts"],b+pad)
    values = [r for r in pending if int(r["peak_pts"]) in need]
    if values:
        peak = int(max(values,key=lambda r:abs(float(r["peak_px"]))/float(r["limit"]))["peak_pts"])
    elif task["peak_pts"] in need:
        peak = task["peak_pts"]
    else:
        peak = max(sorted(need),key=lambda t:events[t]["peak"])
    # The source times and labels of the full task stay in the audit trail.
    count = (b-a)//step+1
    fields = dict(first_pts=a,last_pts=b,peak_pts=peak,start_pts=lo,end_pts=hi,frames=(hi-lo)//step+1,
                  exposures=count,urgent=len(need),support=sum(bool(events[t]["supported"]) for t in range(a,b+1,step)),
                  dy4_cm=events[peak]["row"].get("dy4_cm"),review_focus=peak)
    if task.get("ring_question"):
        fields["ring_focus"] = peak
    return dict(task,**fields)


def process(task, events, ledger, main, extra, missing):
    need,solved,residual,lock = assignment(task,events,ledger,main,extra,missing)
    n,k,a,b = address(task)
    step = task["step"]
    for t in solved:
        require(ledger[n,k,t]["verdict"]=="review" and not int(ledger[n,k,t]["guard"]), "guarded review")
        ledger[n,k,t]["verdict"] = "veto"
    for t in need:
        ledger[n,k,t]["required"] = 1
    fields = dict(source_first=a,source_last=b,original_frames=task["frames"],
                  original_start=task["start_pts"],original_end=task["end_pts"],
                  issues=len(main),confirmed_issues=sum(r["result"]=="confirmed" for r in main),
                  extra_issues=len(extra),extra_confirmed=sum(r["result"]=="confirmed" for r in extra),
                  needed=len(need),resolved_pts=len(solved),extra_needed=len(residual),locked=len(lock))
    kept = None
    names = material_names(main,extra,residual,events,lock,step)
    if need:
        pending = [r for r in main+extra if r["result"]!="confirmed"]
        kept = focus(task,need,pending,events)
        kept.update(fields, review_material=names or task["material"], cost_review=1,
                    veto=sum(ledger[n,k,t]["verdict"]=="veto" for t in queue.span(kept,step)))
        require(set(queue.span(kept,step))>=need,"lost context")
    else:
        require(main and all(r["result"]=="confirmed" for r in main+extra) and
                all(ledger[n,k,t]["verdict"]=="veto" for t in queue.span(task,step)),
                "unsubstantiated removal")
    action = "reject" if kept is None else "focus" if kept["frames"]<task["frames"] else "review"
    case = dict(task,**fields,action_now=action,remaining=names,after_frames=kept["frames"] if kept else 0,
                after_start=kept["start_pts"] if kept else "",after_end=kept["end_pts"] if kept else "")
    return kept,case

def policy(paths):
    return dict(parent=digest(paths.base.parent/"rules.json"), source=digest(sources.__file__),
                code=digest(__file__), controls=digest(paths.root/"control/summary.json"),
                labels=digest(paths.root/"control/labels.csv"))


def adjudicate(args,paths,current,scope,plan,uncovered,extra):
    root,work = paths.root,paths.work
    rules = policy(paths)
    config = read(args.job)
    spec = Path(args.job).resolve().parent/config["benchmark"]
    control = read(root/"control/summary.json")
    require(not control["failed"] and control["manifest"]==digest(spec) and
            rules["labels"]==digest(paths.base.parent/"control/labels.csv"),"changed safety control")
    if args.arm=="fresh":
        old = read(root/"existing/results.json")
        require(read(root/"rules.json")==rules and old["safety"] and old["rules"]==digest(root/"rules.json")
                and not {r["source"] for r in old["programmes"].values()} &
                {r["source"] for r in paths.previous["programmes"].values()},"unfrozen or reused source")
    labels = table(root/"control/labels.csv")
    history = Path(read(spec)["job"]).parent.name
    timeline = table(paths.base/"evidence.csv")
    ledger = {event_key(r):r for r in timeline}
    require(len(ledger)==len(timeline) and tracked.keys(current)==
            {k for k,r in ledger.items() if int(r["queued"])}, "changed previous queue")
    for r in timeline:
        r.update(pre_cost=r["verdict"],pre_cost_queued=r["queued"],required=0)
    previous = {identifier(r):r for r in table(paths.ring/"ring_alarms.csv")}
    before,initial,checks,tests = [],[],[],[]
    records,cases,files = {},{},{}
    for job,w in audit.jobs(args.job,args.arm):
        n = w["scope"]["programme_id"]
        step = w["step"]
        require(digest(w["source"])==w["source_sha256"],"different original media")
        prior = paths.previous["programmes"][n]
        controls = labels if n==history else []
        a,b,shots,trials,source = decisions.replay(w,job,paths.first,controls,config["challenges"])
        require(all(prior[key]==source[key] for key in ("source","field","camera","held_out")),
                "changed scene or camera")
        before.extend(a)
        initial.extend(b)
        checks.extend(trials)
        guards = {(r["shot"],t) for r in trials for t in queue.span(r,step)}
        guards.update((r["shot"],int(r["pts"])) for r in controls if r["positive"]=="True")
        for k,events in shots.items():
            for t,event in events.items():
                r = ledger[n,k,t]
                require(event["decision"]==r["previous"] and int(r["guard"])==int((k,t) in guards),
                        "different exposure replay")
            keys = [key for key in scope if key[:2]==(n,k)]
            if not keys:
                continue
            results = defaultdict(list)
            for side,items in ((False,plan[n,k]),(True,extra[n,k])):
                if items:
                    part = check_shot(paths,w,k,source,items,scope,side,previous,files)
                    require(len(items)==len(part), "incomplete issue ledger")
                    tests.extend(part)
                    for item in part:
                        results[ref(item),side].append(item)
            for key in keys:
                records[key],cases[key] = process(scope[key],events,ledger,results[key,False],
                                                  results[key,True],uncovered[key])
        print(n,Counter(r["action_now"] for r in cases.values() if r["programme"]==n),flush=True)
        require(audit.verify(w)==source,"changed export in flight")
    require(records.keys()==scope.keys(),"unprocessed visit")
    decisions.existing_rows(before, paths.base/"before.csv")
    decisions.existing_rows(initial, paths.first/"after.csv")
    if args.arm=="existing":
        decisions.existing_rows(labels,paths.second/"history.csv")
    require(queue.compare(before,current)==paths.previous["efficiency"],"different previous time")
    # The first comparison removes complete visits only. The second also exposes
    # the exact continuous playback windows, without merging or splitting jobs.
    withdrawn = [x for x in current if records.get(address(x),x) is None]
    whole = [x for x in current if records.get(address(x),x) is not None]
    after = sorted([records.get(address(x),x) for x in whole],key=sources.order)
    queued = tracked.keys(after)
    require(len(whole)==len(after) and len(queued)==sum(r["exposures"] for r in after) and
            queued<=tracked.keys(whole), "unrelated windows were merged or moved")
    for key,r in ledger.items():
        r["queued"] = int(key in queued)
        require((r["verdict"]==r["pre_cost"] or (r["pre_cost"],r["verdict"])==("review","veto"))
                and (not r["required"] or r["queued"]) and (r["verdict"]!="review" or r["queued"])
                and (not int(r["guard"]) or (r["verdict"]==r["pre_cost"] and
                     r["queued"]==int(r["pre_cost_queued"])))
                and (r["queued"] or not int(r["pre_cost_queued"]) or r["verdict"]=="veto"),
                "uncovered review or changed guard")
    for item in checks:
        item["review_frames"] = sum((item["programme"],item["shot"],t) in queued for t in queue.span(item,step))
    require(checks==paths.previous["checks"], "lost known challenge")
    programmes = {}
    for n,prior in paths.previous["programmes"].items():
        def take(values):
            return [r for r in values if r["programme"]==n]
        programmes[n] = dict(prior,previous_verdicts=prior["verdicts"],
                             verdicts=dict(Counter(r["verdict"] for r in take(timeline))),
                             material_actions=dict(Counter(r["action_now"] for r in take(cases.values()))),
                             whole=queue.compare(take(before),take(whole)),
                             efficiency=queue.compare(take(before),take(after)))
    require(policy(paths)==rules and digest(paths.base/"results.json")==paths.stamp
            and all(digest(k)==value for k,value in files.items()),"changed review in flight")
    work.mkdir(parents=True,exist_ok=True)
    queue.freeze(root,rules)
    tables = dict(before=before, after=after, whole=whole, withdrawn=withdrawn,
                  evidence=timeline, challenges=checks, materials=tests, costs=[cases[key] for key in scope],
                  ranking=sorted(current,key=sources.order))
    outputs = {}
    for key,rows in tables.items():
        p = work/(key+".csv")
        csv_file(p,rows,list(current[0]) if key=="withdrawn" and current else None)
        outputs[p.name] = digest(p)
    report = dict(parent_name=args.parent,parent=paths.stamp,rules=digest(root/"rules.json"),
                  outputs=outputs,inputs=files,programmes=programmes,checks=checks,historical=control["totals"],
                  efficiency=queue.compare(before,after),incremental=queue.compare(current,after),
                  whole=queue.compare(before,whole),previous=paths.previous["efficiency"],
                  cases=dict(Counter(r["action_now"] for r in cases.values())),
                  findings={h:dict(Counter(r["result"] for r in tests if r["role"]==h))
                            for h in ("measurements","support")},safety=True)
    save_json(work/"results.json",report)
    print(args.arm,report["cases"],report["findings"],report["whole"]["after"],report["efficiency"])
    return 0
