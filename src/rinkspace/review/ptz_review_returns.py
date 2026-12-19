"""Adjudicate complete returned visits against native repeat measurements."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2

from . import ptz_review_audit as audit, ptz_review_queue as queue, ptz_review_decisions as decisions
from . import ptz_review_cost as cost, ptz_review_materials as materials, ptz_review_dense as dense
from . import ptz_review_tracked as tracked, ptz_review_reread as rd
from .ptz_inputs import read, digest, require
from .ptz_acceptance import table
from .ptz_report import csv_file
from .ptz_audit import save_json


def inputs(args):
    base = audit.root(args.job,args.parent)/args.arm
    root = audit.root(args.job,args.output)
    report = read(base/"results.json")
    prior = materials.sources(SimpleNamespace(job=args.job,arm=args.arm,
                             parent=report["parent_name"],output=args.parent))
    require(root.resolve() not in {folder.parent.resolve() for folder in
            (base,prior.base,prior.first,prior.second,prior.ring)},"choose a new review output")
    require(report["safety"] and report["parent"]==prior.stamp and
            report["rules"]==digest(base.parent/"rules.json") and read(base.parent/"rules.json")==cost.policy(prior)
            and all(digest(base/p)==h for p,h in {**report["inputs"],**report["outputs"]}.items()),
            "changed cost comparison")
    rows = tracked.tickets(base/"after.csv")
    cases = {rd.address(r):r for r in rows if r["kind"]=="returned"}
    require(len(cases)==sum(r["kind"]=="returned" for r in rows),"duplicate returned task")
    alarms,plan = defaultdict(list),defaultdict(list)
    for a in table(prior.second/"verdicts.csv"):
        key = cost.ref(a)
        if key in cases:
            alarms[key].append(a)
            if a["outcome"] not in ("reject","false_alarm"):
                plan[key[:2]].append(a)
    for key,r in cases.items():
        group = alarms[key]
        require(len(group)==int(r["alarms"]) and
                sum(a["outcome"]=="reject" for a in group)==int(r["confirmed"]) and
                sum(a["outcome"]=="false_alarm" for a in group)==int(r["disproved"]) and
                sum(a["outcome"] in ("missing","border","conflict") for a in group)==int(r["unresolved"])>0
                and len({cost.identifier(a) for a in group})==len(group)
                and queue.coverage(group,r["step"])==set(queue.span(r,r["step"])),
                "missing original interval")
    return SimpleNamespace(root=root,work=root/args.arm,base=base,report=report,stamp=digest(base/"results.json"),
                           prior=prior,plan=plan,cases=cases,alarms=alarms,rows=rows)


def metadata(paths,source):
    return dict(code=digest(dense.__file__),reader=rd.signature(),parent=paths.stamp,source=source)


def acquire(args,paths):
    jobs = {}
    for _,w in audit.jobs(args.job,args.arm):
        n = w["scope"]["programme_id"]
        source = audit.verify(w)
        require(source==read(paths.prior.first/n/"evidence.json")["signature"]["inputs"],"changed frozen inputs")
        jobs[n] = w,metadata(paths,source)
    pending = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (n,k),items in paths.plan.items():
            w,meta = jobs[n]
            dst = paths.work/"measurements"/n/k
            pending[pool.submit(dense.task,w,k,items,dst,meta)] = (n,k)
        for task in as_completed(pending):
            print(*pending[task],task.result(),flush=True)
    return 0


def run(args):
    cv2.setNumThreads(1)
    paths = inputs(args)
    if args.stage=="return-frames":
        return acquire(args,paths)
    return adjudicate(args,paths)

def rim(pic,cones):
    """Fit two disjoint sets of native rim blocks. Never use a measured shift as a seed."""
    import numpy as np
    from scipy.optimize import least_squares
    from .ptz_ring_check import band_residual
    if pic is None or not np.isfinite(cones).all():
        return {}
    u,v,a,b,s = cones[0]
    if not (60<a<1500 and 6<b<450):
        return {}
    sx,sy = max(1,int(a/71)),max(1,int(b/24))
    x,y = np.meshgrid(np.arange(sx//2,pic.shape[1],sx),np.arange(sy//2,pic.shape[0],sy))
    h = (x-u)/a
    w = (y-v-s*h)/b
    r = np.hypot(h,w)
    full = (pic[y,x]>106)&(pic[y,x]<244)&(r>=.64)&(r<=1.32)
    pattern = (x//max(6,sx*3)+y//max(4,sy*3))%2
    out = {}
    for j in (0,1):
        use = full&(pattern==j)
        edge = use&(r>.78)&(r<1.15)
        group = np.floor(np.arctan2(w[edge],h[edge])*12/np.pi).astype(int)%24
        out[f"sectors{j}"] = int((np.bincount(group,minlength=24)>=6).sum())
        if out[f"sectors{j}"]<16 or min((h[edge]<-.66).sum(),(h[edge]>.66).sum())<40:
            continue
        values = pic[y[use],x[use]].astype(float)
        floor,base = np.percentile(values,[18,82])
        start = np.array([0.,0.,0.,0.,0.,0.,min(18.,a*.07),2.,base,0.,0.,np.clip(base-floor,9,25),0.])
        upper = np.array([.24*a,min(20.,.44*b),.18,.23,12.,.21,min(75.,.31*a),10.,255.,30.,30.,60.,50.])
        lower = -upper
        lower[[6,7,8,11,12]] = [1.,.65,100.,4.,0.]
        # Only the outer boundary contributes. The inner radius and ink are unobserved.
        active = [0,1,2,3,4,6,7,8,9,10,11]
        def residual(p,jac=False):
            state = start.copy()
            state[active] = p
            res = band_residual(state,(x[use],y[use]),values,cones[:1],jac)
            return res[:,active] if jac else res
        fit = least_squares(residual,start[active],jac=lambda p:residual(p,True),
                            bounds=(lower[active],upper[active]),loss="soft_l1",f_scale=2.,
                            max_nfev=30,ftol=1.e-5,x_scale="jac")
        p = fit.x
        noise = np.median(abs(fit.fun))
        out.update({f"noise{j}":noise,f"contrast{j}":p[-1],f"estimate{j}":p[0]})
        if (fit.success and not fit.active_mask.any() and p[-1]>=9. and noise<.18*p[-1] and
                abs(p[0])<.22*a and abs(p[1])<10 and abs(p[2])<.14 and abs(p[3])<.16):
            out.update({f"x{j}":p[0],f"width{j}":2*p[2]*a})
    return out


def crossing(values,sign,limit):
    signed = [sign*float(x) for x in values]
    return len(signed)==2 and min(signed)>=limit and max(signed)-min(signed)<=min(2.,limit)


def pair(row,prefix="x"):
    return [float(row[prefix+j]) for j in ("0","1") if row.get(prefix+j) not in ("",None)]


def opposed(a,values):
    """Incomplete copies cannot confirm. A complete quiet reading can block a new veto."""
    limit = float(a["limit"])
    sign = 1 if float(a["peak_px"])>0 else -1
    return bool(values) and (min(sign*v for v in values)<=-limit or
                             max(map(abs,values))<=min(2.,limit/2))


def runs_in(part,lines,minimum,step):
    """A short alternate alarm requires a continuous run through the actual disputed interval."""
    runs = []
    for method,ticks in lines.items():
        for run in queue.groups(ticks,step):
            if len(part)<minimum:
                if not set(part)<=set(run):
                    continue
            elif not set(run)<=set(part):
                continue
            runs.append((method,run))
    return max(runs,key=lambda r:len(r[1]),default=("",[]))


def judge(a,new,prior,step,edges,rims):
    h = a["reason"]
    sector = int(a["sector"]) if a["sector"] else None
    limit,minimum = float(a["limit"]),int(a["minimum"])
    sign = 1 if float(a["peak_px"])>0 else -1
    part = queue.span(a,step)
    requested = [int(a["peak_pts"])] if h in queue.MOTION else list(part)
    baseline = {int(r["pts"]):r for r in prior}
    require(list(baseline)==requested and len(prior)==len(requested),"changed prior ticks")
    extended = h in ("rail_offset","ring_contour") and len(part)<minimum
    pts = [int(x["pts"]) for x in new]
    require((requested==pts or (extended and set(requested)<=set(pts) and len(queue.groups(pts,step))==1))
            and len(set(pts))==len(pts) and all((x["reason"],x["material"])==(h,a["material"]) and
            float(x["limit"])==limit and int(x["minimum"])==minimum for x in new+prior),"wrong reading")
    if h=="print":
        require(all(r["start"]==baseline[int(r["pts"])]["start"] for r in new),"changed print origin")
    lines = defaultdict(list)
    conflict = a["outcome"]=="conflict"
    available = 0
    for row in new:
        t = int(row["pts"])
        hit = ""
        if h.startswith("ring_"):
            edge = edges.get((t,a["material"]),{})
            good = edge.get("status")=="direct"
            attr = "width" if h=="ring_width" else "dx"
            readings = [float(edge[key]) for key in (attr,"check_"+attr)] if good else []
            if t in part and good and max(sign*v for v in readings)<=-limit:
                conflict = True
            if h=="ring_contour":
                profile = rims.get((t,a["material"]),{})
                obs = pair(profile)
                cols = pair(row)
                if good and crossing(readings,sign,limit):
                    for name,samples in (("rim",obs),("chord",cols)):
                        if (crossing(samples,sign,limit) and
                                max(samples+readings)-min(samples+readings)<=5):
                            hit = name
                            break
                    if t in part and any(len(v)==2 and opposed(a,v) for v in (cols,obs)):
                        conflict = True
                available += int(good and (len(obs)==2 or len(cols)==2))
            elif t in part and edge:
                measured = tracked.point(edge,h,step)
                available += int(measured is not None)
                if measured and min(sign*v for v in measured)>=limit:
                    hit = "track"
        else:
            values = decisions.votes(row,sector)
            available += bool(values)
            for method,val in values.items():
                strict = h in ("flow","drift","print")
                if crossing(val,sign,limit) and (not strict or min(sign*v for v in val)>limit):
                    hit = method+("/"+row["pair"] if row.get("pair") else "")
                if t in part and min(sign*v for v in val)<=-limit:
                    conflict = True
        if hit:
            if t in baseline:
                old = baseline[t]
                values = decisions.votes(old,sector)
                if h=="reversal":
                    # Earlier zeros code a failed pair. Only actual deltas describe the displacement.
                    values = {k:pair(old,k+"delta") for k in ("","dense_")}
                if any(opposed(a,val) for val in values.values() if val and
                       (len(val)>1 or h!="reversal")):
                    conflict = True
            lines[hit].append(t)
    method,run = runs_in(part,lines,minimum,step)
    status = ("conflict" if conflict else "confirmed" if len(run)>=minimum else
              "missing" if available<minimum else "border")
    return dict(result=status,reader=method,valid_new=available,longest_new=len(run),
                new_from=run[0] if run else "",new_to=run[-1] if run else "",
                samples=len(new),extended=int(extended))


def classify(task,items,guard):
    require(len(items)==int(task["unresolved"])>0 and
            all(cost.ref(r)==rd.address(task) for r in items),"wrong task ownership")
    if guard or int(task["protected"]) or "reread_conflict" in task["question"].split("|"):
        return "protected"
    if any(x["result"]=="conflict" for x in items):
        return "conflict"
    if any(x["result"]=="missing" for x in items):
        return "missing"
    if any(x["result"]!="confirmed" for x in items):
        return "border"
    return "reject"


def check_shot(w,k,paths,source,items,files,profiles):
    n = w["scope"]["programme_id"]
    step = w["step"]
    dest = paths.work/"measurements"/n/k
    earlier = paths.prior.second/n/k
    rd.verified(dest,metadata(paths,source))
    decisions.existing_rows(items,dest/"alarms.csv")
    rd.verified(earlier,dict(source=source,rules=rd.signature(),parent=digest(paths.prior.first/"results.json")))
    for folder in (earlier,dest):
        files[str(folder/"done.json")] = digest(folder/"done.json")
    initial = table(earlier/"alarms.csv")
    def by_seq(folder):
        result = defaultdict(list)
        for r in table(folder/"readings.csv"):
            result[int(r["seq"])].append(r)
        return result
    old,new = by_seq(earlier),by_seq(dest)
    require(set(new)==set(range(len(items))),"wrong repeat rows")
    wanted = {(t,r["material"]) for r in items if r["reason"].startswith("ring_") for t in queue.span(r,step)}
    edges,rims = {},{}
    if wanted:
        folder = paths.prior.ring/n/k
        code = digest(dense.tracking.__file__)
        meta = dict(code=code,parent=digest(paths.prior.second/"results.json"),source=source,step=step,tb=w["tb"])
        for t,m,row,pic,cones,_ in dense.proof.images(folder,w,wanted,meta):
            edges[t,m] = row
            rims[t,m] = rim(pic,cones)
            profiles.append(dict(programme=n,shot=k,pts=t,material=m,edge=row["status"],
                                 dx=row["dx"],check_dx=row["check_dx"],**rims[t,m]))
        require(set(edges)==wanted,"missing rim address")
        for row in table(folder/"tracking/edges.csv"):
            edges.setdefault((int(row["pts"]),row["material"]),row)
        for p in (folder/"tracking/tracked.json",folder/"capture.json"):
            files[str(p)] = digest(p)
    output = []
    for i,a in enumerate(items):
        seq = int(a["seq"])
        require(cost.identifier(a)==cost.identifier(initial[seq]) and
                rd.limits(w,a)==(float(a["limit"]),int(a["minimum"])),"changed original alarm")
        result = judge(a,new[i],old[seq],step,edges,rims)
        output.append(dict(a,repeat_seq=i,**result))
    return output

def policy(paths):
    return dict(code=digest(__file__),reader=digest(dense.__file__),
                parent=digest(paths.base.parent/"rules.json"),control=digest(paths.root/"control/summary.json"),
                labels=digest(paths.root/"control/labels.csv"))


def adjudicate(args,paths):
    root,work,base = paths.root,paths.work,paths.base
    rule = policy(paths)
    config = read(args.job)
    spec = Path(args.job).resolve().parent/config["benchmark"]
    control = read(root/"control/summary.json")
    require(not control["failed"] and control["manifest"]==digest(spec)
            and rule["labels"]==digest(base.parent/"control/labels.csv"),"different safety control")
    if args.arm=="fresh":
        original = read(root/"existing/results.json")
        require(rule==read(root/"rules.json") and original["safety"] and original["rules"]==digest(root/"rules.json")
                and not {r["source"] for r in original["programmes"].values()} &
                {r["source"] for r in paths.report["programmes"].values()},"unfrozen rules or repeated source")
    labels = table(root/"control/labels.csv")
    history = Path(read(spec)["job"]).parent.name
    timeline = table(base/"evidence.csv")
    ledger = {cost.event_key(r):r for r in timeline}
    require(len(ledger)==len(timeline) and tracked.keys(paths.rows)==
            {key for key,r in ledger.items() if int(r["queued"])},"different input queue")
    for r in timeline:
        r.update(pre_return=r["verdict"],pre_return_queued=r["queued"],pre_return_required=r["required"])
    steps = {}
    before,initial,checks,detail,profiles = [],[],[],[],[]
    files,results,cases = {},defaultdict(list),{}
    for job,w in audit.jobs(args.job,args.arm):
        n = w["scope"]["programme_id"]
        step = steps[n] = w["step"]
        require(digest(w["source"])==w["source_sha256"],"source changed")
        prior = paths.report["programmes"][n]
        controls = labels if n==history else []
        a,b,shots,trials,source = decisions.replay(w,job,paths.prior.first,controls,config["challenges"])
        require(all(prior[k]==source[k] for k in ("source","field","camera","held_out")),"changed inputs")
        before.extend(a)
        initial.extend(b)
        checks.extend(trials)
        guards = {(x["shot"],t) for x in trials for t in queue.span(x,step)}
        guards.update((x["shot"],int(x["pts"])) for x in controls if x["positive"]=="True")
        for k,events in shots.items():
            for t,event in events.items():
                row = ledger[n,k,t]
                require(event["decision"]==row["previous"] and int(row["guard"])==int((k,t) in guards),
                        "changed baseline decision")
            items = paths.plan.get((n,k),[])
            if items:
                group = check_shot(w,k,paths,source,items,files,profiles)
                detail.extend(group)
                for x in group:
                    results[cost.ref(x)].append(x)
        for ident,task in paths.cases.items():
            if ident[0]!=n:
                continue
            k = ident[1]
            entries = results[ident]
            addresses = [(n,k,t) for t in queue.span(task,step)]
            locked = any(int(ledger[key]["guard"]) for key in addresses)
            require(all(ledger[key]["verdict"]=="review" and ledger[key]["previous"]=="veto"
                        and int(ledger[key]["queued"]) for key in addresses),"not a returned veto")
            action = classify(task,entries,locked)
            pending = [r for r in entries if r["result"]!="confirmed"]
            if action=="reject":
                require(not pending and not int(task["disproved"]) and
                        len(entries)+int(task["confirmed"])==int(task["alarms"]),"incomplete case")
                for key in addresses:
                    ledger[key].update(verdict="veto",queued=0,required=0)
            else:
                for key in addresses:
                    ledger[key]["required"] = 1
            remaining = queue.material_list({(r["reason"],r["material"]) for r in pending})
            cases[ident] = dict(task,decision_now=action,confirmed_now=len(entries)-len(pending),
                                open_now=len(pending),remaining=remaining,guard=int(locked))
        print(n,Counter(x["decision_now"] for key,x in cases.items() if key[0]==n),flush=True)
        require(audit.verify(w)==source,"changed export in flight")
    require(set(results)==set(cases)==set(paths.cases) and len(detail)==sum(map(len,paths.plan.values())),
            "unprocessed dispute")
    decisions.existing_rows(before,base/"before.csv")
    decisions.existing_rows(initial,paths.prior.first/"after.csv")
    if args.arm=="existing":
        decisions.existing_rows(labels,paths.prior.second/"history.csv")
    require(queue.compare(before,paths.rows)==paths.report["efficiency"],"different parent denominator")
    removed = [r for r in cases.values() if r["decision_now"]=="reject"]
    withdrawn = {rd.address(r) for r in removed}
    after = [r for r in paths.rows if rd.address(r) not in withdrawn]
    queued = tracked.keys(after)
    off = tracked.keys(removed)
    require(queued.isdisjoint(off) and len(after)+len(removed)==len(paths.rows),"overlapping review")
    for key,r in ledger.items():
        require(int(r["queued"])==int(key in queued) and (not int(r["required"]) or key in queued)
                and (r["verdict"]!="review" or key in queued) and
                ((key in off and not int(r["guard"]) and r["verdict"]=="veto" and r["pre_return"]=="review")
                 or (key not in off and r["verdict"]==r["pre_return"] and r["queued"]==r["pre_return_queued"])),
                "lost required address")
    for check in checks:
        step = steps[check["programme"]]
        check["review_frames"] = sum((check["programme"],check["shot"],t) in queued for t in queue.span(check,step))
    require(checks==paths.report["checks"],"changed known challenge")
    programmes = {}
    for n,prior in paths.report["programmes"].items():
        def take(items):
            return [r for r in items if r["programme"]==n]
        programmes[n] = dict(prior,previous_verdicts=prior["verdicts"],
                             verdicts=dict(Counter(x["verdict"] for x in take(timeline))),
                             return_actions=dict(Counter(x["decision_now"] for x in take(cases.values()))),
                             efficiency=queue.compare(take(before),take(after)))
    require(rule==policy(paths) and paths.stamp==digest(base/"results.json") and
            all(digest(p)==h for p,h in files.items()),"changed comparison in flight")
    work.mkdir(parents=True,exist_ok=True)
    queue.freeze(root,rule)
    existing = [r for r in table(base/"materials.csv") if cost.ref(r) not in cases]
    tables = dict(before=before,after=after,return_cases=list(cases.values()),return_alarms=detail,
                  rim=profiles,withdrawn=removed,materials=existing,evidence=timeline,challenges=checks)
    outputs = {}
    for name,values in tables.items():
        path = work/(name+".csv")
        csv_file(path,values,list(next(iter(cases.values()))) if name=="withdrawn" and cases else None)
        outputs[path.name] = digest(path)
    report = dict(parent_name=args.parent,parent=paths.stamp,rules=digest(root/"rules.json"),
                  outputs=outputs,inputs=files,programmes=programmes,checks=checks,historical=control["totals"],
                  efficiency=queue.compare(before,after),incremental=queue.compare(paths.rows,after),
                  returned=queue.compare(list(paths.cases.values()),[x for x in after if x["kind"]=="returned"]),
                  cases=dict(Counter(x["decision_now"] for x in cases.values())),
                  alarms=dict(Counter(x["result"] for x in detail)),safety=True)
    save_json(work/"results.json",report)
    print(args.arm,report["cases"],report["alarms"],report["incremental"])
    return 0
