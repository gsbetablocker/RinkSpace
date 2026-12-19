"""Re-evaluate unsupported decisions using new native reads and replay the complete queues."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from . import ptz_review_audit as audit, ptz_review_queue as queue, ptz_review_reread as rd
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file


def register(a, b):
    """Follow the actual ink between exposures, without using model colours or the alarm.

    The contour vertices provide only the correspondence between projected areas.
    Compare actual pixels, in both directions. No template rendered from the model.
    """
    image, xy, hide = a
    other, uv, hide2 = b
    r = 12
    if len(xy) < 6 or len(xy) != len(uv):
        return
    for p, boxes in ((xy, hide), (uv, hide2)):
        if not np.isfinite(p).all() or p.min()<r+5 or (p.max(0)>[1914-r,1074-r]).any():
            return
        mid = (p.max(0)+p.min(0))*.5
        if rd.shapes.footprint(mid[None], np.ptp(p, axis=0)*.5+r+4, boxes)[0]:
            return
    H, _ = cv2.findHomography(xy, uv, 0)
    if H is None or np.max(abs(cv2.perspectiveTransform(xy[None], H)[0]-uv))>.4:
        return
    x, y = np.floor(xy.min(0)).astype(int)-3
    u, v = np.ceil(xy.max(0)).astype(int)+4
    if min(u-x, v-y)<16:
        return
    template = image[y:v,x:u]
    grid = np.mgrid[y-r:v+r,x-r:u+r][::-1].transpose(1,2,0).astype("f")
    search = cv2.remap(other, cv2.perspectiveTransform(grid,H), None, cv2.INTER_LINEAR)
    if template.std()<8 or search.std()<8:
        return
    scores = cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
    hit = rd.shapes.peak(scores,r,r,5)
    if hit and hit[2]>.85 and hit[3]>.08:
        return hit


def image_pairs(w, f, c, alarms, reads):
    """Additional photographic check for small measured print changes."""
    selected = [(i,r,q) for i,r in enumerate(alarms) if r["reason"]=="print" and "/change_" in r["material"]
                for q in reads[i] if q.get("blur0") and q.get("blur1")]
    if not selected:
        return []
    names = rd.verify.named_templates(f,w,alarms)
    boxes, clock = rd.people(w,c.pts)
    require(np.array_equal(clock,c.pts),"changed tracking masks")
    hud = list((rd.policy(w) or w)["hud"])
    needed = defaultdict(set)
    for i,r,q in selected:
        name = r["material"].rsplit("/",1)[0]
        for key in ("start","pts"):
            needed[int(np.searchsorted(clock,int(q[key])))].add(name)
    images = {}
    for run in np.split(sorted(needed),np.flatnonzero(np.diff(sorted(needed))>36)+1):
        for j,planes,gate in frames(w,clock[run[0]:run[-1]+1]):
            t = int(j+run[0])
            if t not in needed or not boxes[t]:
                continue
            hide = hud+boxes[t]+([gate["xy_bounds"]] if gate else [])
            for name in needed[t]:
                xyz = names[name][0][0]
                p = c.project(f.core,np.full(len(xyz),t),xyz)
                if not p["status"].any():
                    images[int(clock[t]),name] = (planes[0].copy(),p["uv"],hide)
    result = []
    for i,r,q in selected:
        name, axis = r["material"].rsplit("/",1)
        a,b = int(q["start"]),int(q["pts"])
        item = dict(seq=i,material=r["material"],start=a,pts=b)
        result.append(item)
        if (a,name) not in images or (b,name) not in images or a>=b:
            continue
        l,h = images[a,name],images[b,name]
        first,second = register(l,h),register(h,l)
        if first and second:
            j = "xy".index(axis[-1])
            item.update(forward=first[j],backward=second[j],ncc=min(first[2],second[2]),
                        cycle=float(np.linalg.norm(np.add(first[:2],second[:2]))))
            if item["cycle"]<=.55:
                q.update(photo0=first[j],photo1=-second[j])
    return result


def history_probe(spec, labels):
    """Sensitivity of the supplementary arc reader on archived labelled frames."""
    cfg = read(spec)
    w = audit.prepare(spec.parent/cfg["job"],cfg["output"])
    w.update(closed=True,verified=True,solution="solution",
             marking_depth_mm=read(w["out"]/"review"/"summary.json").get("marking_depth_mm",0.))
    f = audit.field(w)
    f.core.motion_projection_threads = 1
    keys = {p["label"]:k for k,p in f.paths.items() if p["kind"]==1}
    output = []
    for k in sorted({v["shot"] for v in labels}):
        _,_,c = rd.ptz_replay.packet(w,k)
        boxes,clock = rd.people(w,c.pts)
        require(np.array_equal(clock,c.pts),"historical masks")
        hud = list((rd.policy(w) or w)["hud"])
        where = defaultdict(list)
        for r in labels:
            if r["shot"]==k:
                i = int(np.searchsorted(clock,int(r["pts"])))
                require(clock[i]==int(r["pts"]),"historical clock")
                where[i].append(r)
        lo = min(where)
        for h,planes,gate in frames(w,clock[lo:max(where)+1]):
            i = h+lo
            for r in where.get(i,[]):
                hide = hud+boxes[i]+([gate["xy_bounds"]] if gate else [])
                obs = rd.shapes.circle(f,c,i,keys[r["material"]],planes[0],hide) if boxes[i] else {}
                output.append(dict(r,**obs,arc_hit=int(abs(obs.get("arc",0))>=8)))
    require(len(output)==len(labels),"missing control")
    return output


def sectors(w,k,c,f):
    # Reconstruct the identity of the sector that produced the original peak.
    # Its value never counts as a new vote.
    data = rd.ptz_replay.motion(w,k,c,f)["slow_drift"]
    return {int(c.pts[i]):int(np.nanargmax(np.linalg.norm(v,axis=1)))
            for i,v in enumerate(data) if np.isfinite(v).all(1).any()}


def votes(q,sector):
    """Comparable readouts only. Width and centre are not interchangeable."""
    h = q["reason"]
    if h=="ring_width":
        return {}
    if h=="drift":
        if sector is None:
            return {}
        columns = {p+"sector"+str(sector):[p+f"s{sector}_{i}" for i in (0,1)] for p in ("","dense_")}
    else:
        columns = {"split":["x0","x1"]}
        if h.startswith("ring"):
            columns.update(arc=["arc"],area=["area"])
        if h=="print":
            columns.update(ink=["blur0","blur1"],photo=["photo0","photo1"])
        if h in ("flow","reversal"):
            columns["native"] = ["dense_x0","dense_x1"]
    out = {}
    for key,fields in columns.items():
        if all(q.get(s) not in ("",None) and isfinite(float(q[s])) for s in fields):
            out[key] = [float(q[s]) for s in fields]
    return out


def decide(r,records,step,sector=None):
    """Reproduce one original alarm, without joining readers, materials or missing ticks."""
    h,m = r["reason"],r["material"]
    expect = list(queue.span(r,step)) if h not in queue.MOTION else [int(r["peak_pts"])]
    require([int(q["pts"]) for q in records]==expect and all(
        (q["reason"],q["material"])==(h,m) for q in records),"misaddressed reading")
    limit = float(records[0]["limit"])
    minimum = int(records[0]["minimum"])
    sign = 1 if float(r["peak_px"])>0 else -1
    require(limit>0 and minimum>0 and all(float(q["limit"])==limit and int(q["minimum"])==minimum
            for q in records),"changed threshold")
    lines, quiet, conflict, valid = defaultdict(list),[],[],[]
    bound = min(2.,limit/2)
    for t,q in zip(expect,records):
        values = votes(q,sector)
        # Auxiliary readings can contradict a result but never trigger a veto alone.
        active = set(values)-{"area","photo"}
        if active:
            valid.append(t)
        all_values = [sign*x for v in values.values() for x in v]
        if not all_values:
            continue
        bad = min(all_values)<=-limit or (max(all_values)>=limit and any(
            max(map(abs,v))<=bound for v in values.values()))
        if bad:
            conflict.append(t)
            continue
        for key in sorted(active):
            v = values[key]
            crossed = min(sign*x for x in v)
            strict = h in ("flow","drift","print")
            if (crossed>limit if strict else crossed>=limit) and max(v)-min(v)<=min(limit,2.):
                lines[key+"/"+q.get("pair","")].append(t)
        # For exoneration, require positive counterevidence at every original address.
        # Zero-coded 'no reversal', missing sectors and weak edges cannot clear an alarm.
        other = [float(q[k]) for k in ("x0","x1","dense_x0","dense_x1","blur0","blur1")
                 if q.get(k) not in ("",None)]
        if all(abs(z)<=bound for z in all_values+other) and (
                h=="print" and "/change_" in m and {"ink","photo"}<=values.keys()
                or h=="print" and "/change_" not in m and {"ink","split"}<=values.keys()
                or h=="ring_contour" and {"arc","area","split"}<=values.keys()
                or h=="flow" and {"split","native"}<=values.keys()):
            quiet.append(t)
    runs = [(key,run) for key,v in lines.items() for run in queue.groups(v,step)]
    key, best = max(runs,key=lambda a:len(a[1]),default=("",[]))
    if conflict:
        outcome = "conflict"
    elif len(best)>=minimum:
        outcome = "reject"
    elif len(quiet)==len(expect):
        outcome = "false_alarm"
    elif len(valid)<min(len(expect),minimum) or not valid:
        outcome = "missing"
    else:
        outcome = "border"
    return dict(outcome=outcome,limit=limit,minimum=minimum,requested=len(expect),valid=len(valid),
                conflict=len(conflict),quiet=len(quiet),longest=len(best),method=key.rstrip("/"),
                from_pts=best[0] if best else "",to_pts=best[-1] if best else "",
                sector=sector if h=="drift" else "")

def classify(alarms,protected=False):
    """A partial resolution still costs one full human visit."""
    require(alarms, "case without alarm")
    pending = [a for a in alarms if a["outcome"] not in ("reject","false_alarm")]
    if protected and any(a["outcome"]=="false_alarm" for a in alarms):
        pending.extend(dict(a,outcome="conflict") for a in alarms if a["outcome"]=="false_alarm")
    if pending:
        question = "|".join(sorted({"reread_"+a["outcome"] for a in pending}))
        material = queue.material_list({(a["reason"],a["material"]) for a in pending})
        return "review",question,material
    return ("reject" if any(a["outcome"]=="reject" for a in alarms) else "false_alarm"),"",""


def replay(w,job,base,controls,checks):
    """Replay all exposures, including accepted frames, before amending a single ticket."""
    n = w["scope"]["programme_id"]
    sig = dict(inputs=audit.verify(w),methods=audit.signature())
    snapshot = read(base/n/"evidence.json")
    require(sig==snapshot["signature"] and not sig["inputs"]["held_out"],"changed baseline "+n)
    extra,carried,visits,reference = queue.inputs(job,w,{})
    issues = table(w["out"]/"automatic/issues.csv")
    shots = {}
    step = w["step"]
    for k in w["shots"]:
        def take(rows):
            return None if rows is None else [r for r in rows if r["shot"]==k]
        folder = base/n/k
        require(audit.verified(folder,sig)==snapshot["shots"][k],"different evidence "+k)
        ev,_ = queue.assess(folder,take(issues),take(extra),take(carried),take(controls),step)
        require(list(ev)==list(w["shots"][k]["pts"][w["shots"][k]["live"]]),"changed live scope")
        for t in queue.baseline(ev,step,take(visits),take(reference)):
            ev[t]["baseline"] = True
        shots[k] = ev
    trials = [queue.challenge(shots,c,step) for c in checks if c["programme"]==n]
    require(all(c["passed"] for c in trials),"lost known problem")
    before,after = queue.queues(n,shots,w)
    return before,after,shots,trials,sig["inputs"]


def read_shot(w,k,rows,work,source,stamp):
    n = w["scope"]["programme_id"]
    dest = work/n/k
    rd.verified(dest,dict(source=source,rules=rd.signature(),parent=stamp))
    recorded = table(dest/"alarms.csv")
    require(recorded==[{a:str(b) for a,b in r.items()} for r in rows],"changed alarms")
    reads = defaultdict(list)
    for q in table(dest/"readings.csv"):
        reads[int(q["seq"])].append(q)
    require(set(reads)==set(range(len(rows))),"missing measurement records")
    drift,pairs = {},[]
    if any(r["reason"]=="drift" or "/change_" in r["material"] for r in rows):
        f = audit.field(w)
        f.core.motion_projection_threads = 1
        folder = w["out"]/"automatic"
        item = read(folder/(k+".json"))
        c = audit.replace_camera(folder/item["selected"]/(k+".npz"))
        if any(r["reason"]=="drift" for r in rows):
            drift = sectors(w,k,c,f)
        pairs = [dict(programme=n,shot=k,**p) for p in image_pairs(w,f,c,rows,reads)]
    verdicts = []
    for i,r in enumerate(rows):
        require(rd.limits(w,r)==(float(reads[i][0]["limit"]),int(reads[i][0]["minimum"])),
                "different threshold")
        decision = decide(r,reads[i],w["step"],drift.get(int(r["peak_pts"])))
        fields = ("programme","shot","case_start","case_end","audit_source","source_row","reason",
                  "material","first_pts","last_pts","peak_pts","peak_px")
        verdicts.append(dict(seq=i,**{h:r[h] for h in fields},**decision))
    return verdicts,pairs,digest(dest/"done.json")


def outcome(r,alarms,protected):
    kind,question,material = classify(alarms,protected)
    counts = Counter(x["outcome"] for x in alarms)
    return dict(r,action=kind,question=question,pending_material=material,protected=int(protected),
                alarms=len(alarms),confirmed=counts["reject"],disproved=counts["false_alarm"],
                unresolved=sum(counts[h] for h in ("missing","border","conflict")),
                alarm_types="|".join(sorted(set(x["reason"] for x in alarms))))


def return_visit(case):
    return dict(case,kind="returned",material=case["pending_material"],urgent=case["exposures"],
                veto=0,prior_veto=case["veto"])


def existing_rows(rows,path):
    # Includes context, priority point, sampling tickets and evidence labels.
    columns = {k for r in rows for k in r}
    require([{k:"" if r.get(k) is None else str(r[k]) for k in columns} for r in rows]==table(path),
            "failed to reproduce "+str(path))


def run(args):
    cv2.setNumThreads(1)
    parent,root = rd.sources(args)
    arm = args.arm
    base,work = parent/arm,root/arm
    config = read(args.job)
    spec = Path(args.job).resolve().parent/config["benchmark"]
    control = read(root/"control/summary.json")
    orig = read(base/"results.json")
    stamp = digest(base/"results.json")
    require(not control["failed"] and control["manifest"]==digest(spec)
            and digest(root/"control/labels.csv")==read(parent/"rules.json")["labels"],
            "changed controls or regression")
    rules = dict(parent=digest(parent/"rules.json"),reader=rd.signature(),code=digest(__file__),
                 control=digest(root/"control/summary.json"),labels=digest(root/"control/labels.csv"))
    if arm=="fresh":
        require(read(root/"rules.json")==rules,"freeze the existing arm first")
        first = read(root/"existing/results.json")
        require(first["safety"] and first["rules"]==digest(root/"rules.json"),"unverified existing arm")
        require(not {r["source"] for r in first["programmes"].values()} &
                {r["source"] for r in orig["programmes"].values()},"reused source")
    cases,by_case = rd.selection(base)
    work.mkdir(parents=True,exist_ok=True)
    atoms = defaultdict(list)
    for key in cases:
        atoms[key[:2]].extend(dict(r,case_start=key[2],case_end=key[3]) for r in by_case[key])
    labels = table(root/"control/labels.csv")
    history = Path(read(spec)["job"]).parent.name
    output,checks,before,prior,after,detail,photos = [],[],[],[],[],[],[]
    programmes,sources,timeline = {},{},[]
    for job,w in audit.jobs(args.job,arm):
        n = w["scope"]["programme_id"]
        controls = labels if n==history else []
        a,b,shots,trials,source = replay(w,job,base,controls,config["challenges"])
        step = w["step"]
        checks.extend(trials)
        guards = {(c["shot"],t) for c in trials for t in queue.span(c,step)}
        guards.update((r["shot"],int(r["pts"])) for r in controls if r["positive"]=="True")
        per_visit = defaultdict(list)
        for k in shots:
            if (n,k) not in atoms:
                continue
            results,pairs,file = read_shot(w,k,atoms[n,k],work,source,stamp)
            sources[n+"/"+k+"/done.json"] = file
            photos.extend(pairs)
            detail.extend(results)
            for row in results:
                per_visit[n,k,row["case_start"],row["case_end"]].append(row)
        reviewed = list(b)
        current = []
        passed = set()
        for ticket in a:
            key = rd.address(ticket)
            if key not in cases:
                continue
            k = ticket["shot"]
            times = list(queue.span(ticket,step))
            protected = any((k,t) in guards or shots[k][t]["independent"] for t in times)
            result = outcome(ticket,per_visit[key],protected)
            if result["action"]=="review":
                reviewed.append(return_visit(result))
            if result["action"]=="false_alarm":
                passed.update((k,t) for t in times)
            current.append(result)
        reviewed.sort(key=lambda r:(r["first_pts"],r["shot"]))
        seen = {(r["shot"],t) for r in reviewed for t in queue.span(r,step)}
        require(len(seen)==sum(r["exposures"] for r in reviewed),"duplicate review core")
        require(not guards & passed and all((k,t) in seen or shots[k][t]["decision"]=="veto"
                                          for k,t in guards),"lost challenge")
        require(all((r["shot"],int(r["pts"])) in seen for r in controls
                    if r["positive"]=="True" and not r["detected"]),"unprotected historical case")
        for trial in trials:
            trial["review_frames"] = sum((trial["shot"],t) in seen for t in queue.span(trial,step))
        assigned = {(r["shot"],t):r for r in current for t in queue.span(r,step)}
        counts = Counter()
        for k,ev in shots.items():
            for t,state in ev.items():
                item = assigned.get((k,t))
                action = item["action"] if item else ""
                # The original rejection is withdrawn only for the identified trigger.
                # All other gaps, weak observations and historical concerns remain on file.
                final = {"false_alarm":"unknown","review":"review","reject":"veto"}.get(action,state["decision"])
                counts[final] += 1
                timeline.append(dict(programme=n,shot=k,pts=t,previous=state["decision"],case_action=action,
                                     verdict=final,queued=int((k,t) in seen),guard=int((k,t) in guards),
                                     case_start=item["first_pts"] if item else ""))
        output.extend(current)
        before.extend(a)
        prior.extend(b)
        after.extend(reviewed)
        ref = orig["programmes"][n]
        programmes[n] = dict(shots=ref["shots"],counts=ref["counts"],camera=ref["camera"],
                             source=ref["source"],field=ref["field"],held_out=ref["held_out"],
                             history=ref["history"],previous_verdicts=ref["verdicts"],verdicts=dict(counts),
                             efficiency=queue.compare(a,reviewed),actions=dict(Counter(r["action"] for r in current)))
        print(n,programmes[n]["actions"],len(a),len(reviewed),flush=True)
    existing_rows(before,base/"before.csv")
    existing_rows(prior,base/"after.csv")
    require(set(map(rd.address,output))==set(cases) and len(output)==len(cases) and
            len(detail)==sum(map(len,by_case.values())),"incomplete reread")
    tables = dict(before=before,after=after,cases=output,verdicts=detail,photographic=photos,evidence=timeline,
                  challenges=checks,returned=[r for r in after if r["kind"]=="returned"])
    if arm=="existing":
        require(len(checks)==len(config["challenges"]),"missing challenge")
        existing_rows(labels,base/"history.csv")
        tables.update(history=labels,historical_probe=history_probe(spec,labels))
    require(stamp==digest(base/"results.json") and rules["code"]==digest(__file__) and
            rules["reader"]==rd.signature(),"changed in flight")
    queue.freeze(root,rules)
    files = {}
    for name,rows in tables.items():
        path = work/(name+".csv")
        csv_file(path,rows)
        files[path.name] = digest(path)
    report = dict(rules=digest(root/"rules.json"),parent_name=args.parent,parent=stamp,
                  programmes=programmes,outputs=files,inputs=sources,
                  previous=queue.compare(before,prior),efficiency=queue.compare(before,after),
                  actions=dict(Counter(r["action"] for r in output)),
                  triggers=dict(Counter(r["outcome"] for r in detail)),
                  checks=checks,historical=control["totals"],safety=True)
    save_json(work/"results.json",report)
    print(arm,report["efficiency"],report["actions"])
    return 0
