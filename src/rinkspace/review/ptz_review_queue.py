"""Frozen PTZ audit. Keep source, propagated warnings and independent reads separate."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import ptz_review_audit as audit
from .ptz_acceptance import table
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_audit import save_json

MOTION = {"flow", "reversal", "drift"}
RING = {"ring_contour", "ring_tips", "ring_shift"}
DECISIONS = ("review", "veto", "unknown", "supported")


def groups(values, step):
    result = []
    for t in sorted(set(values)):
        if not result or t != result[-1][-1]+step:
            result.append([])
        result[-1].append(t)
    return result


def span(r, step):
    a,b = int(r["first_pts"]), int(r["last_pts"])
    require(a <= b and (b-a)%step == 0, "invalid native span")
    return range(a,b+1,step)


def reason_key(h, label):
    return ("ring_contour" if h in RING else "flow" if h in MOTION else h,
            "" if h in MOTION else label)


def support(values, limit):
    """Two like-signed threshold crossings, or a direct strong contradiction."""
    a,b,c = [float(v or "nan") for v in values]
    yes = (sum(x>=limit for x in (a,b,c))>=2 or sum(x<=-limit for x in (a,b,c))>=2)
    opposed = any(x >= limit for x in (a,b,c)) and any(x <= -limit for x in (a,b,c))
    quiet = isfinite(a) and abs(a)>=limit and max(abs(b),abs(c)) < limit/2 and isfinite(c)
    return yes, opposed or quiet


def corroborate(folder, step, evidence):
    """Index evidence by native address AND material. A second problem never explains the first."""
    hits, quiet, conflicts, samples = defaultdict(set), set(), defaultdict(set), Counter()
    for r in table(folder/"grids.csv"):
        t, reason, label = int(r["pts"]),r["reason"],r["material"]
        values = [r[k] for k in ("primary","first","second")]
        lim = float(r["limit"])
        yes, no = support(values,lim)
        if yes:
            hits[reason,label].add(t)
        if no:
            conflicts[reason,label].add(t)
        if all(abs(float(x or "nan")) < lim for x in values):
            quiet.add(t)
        elif any(abs(float(x or "nan")) >= lim for x in values):
            evidence[t]["doubt"].add("grid")
    for r in table(folder/"rings.csv"):
        t = int(r["pts"])
        for name, lim, fields in [("ring_contour",8,("original_dx","chord_dx","pair_dx")),
                                  ("ring_width",12,("original_width","pair_width","tip_width"))]:
            values = [r.get(k) for k in fields]
            yes, no = support(values,lim)
            if yes:
                hits[name,r["material"]].add(t)
            if no:
                conflicts[name,r["material"]].add(t)
            if all(abs(float(x or "nan")) < lim for x in values):
                quiet.add(t)
            if any(abs(float(x or "nan")) >= lim for x in values):
                evidence[t]["doubt"].add(name)
    for r in table(folder/"columns.csv"):
        if int(r["valid"]):
            t, label = int(r["pts"]), r["line"]+"/centre"
            a,b = float(r["ice_top"]),float(r["ice_ad"])
            if int(r["dual"]):
                hits["ice_vs_blue",label].add(t)
                evidence[t]["dual"].add((r["line"],r["panel"]))
            if a*b < 0 and min(abs(a),abs(b))>=4:
                conflicts["ice_vs_blue",label].add(t)
            if max(abs(a),abs(b))>=4:
                evidence[t]["doubt"].add("column")
            elif max(abs(float(r[h])) for h in ("ice","rail","print"))<4:
                quiet.add(t)
    for r in table(folder/"motion.csv"):
        states = [r[key] for key in ("preferred_state","texture_state","state")]
        ticks = [int(r["pts"]),int(r["next_pts"])]
        for t in ticks:
            ev = evidence[t]
            ev["motion"].append(states[0])
            if "repeat" in states or "mixed" in states:
                ev["doubt"].add("motion")
        if states[0] == "repeat":
            repeat = states.count("repeat")>=2 or int(r["alarm"])
            for t in ticks:
                ev = evidence[t]
                ev["independent"].add(("flow",""))
                if repeat:
                    hits["flow",""].add(t)
                else:
                    ev["question"].add("motion_conflict")
        samples[states[0]] += 1
    for (h, label), ticks in conflicts.items():
        for run in groups(ticks, step):
            if len(run) >= (3 if h.startswith("ring") else 5):
                for t in run:
                    evidence[t]["question"].add("opposed")
                    evidence[t]["disputed"].add((h,label))
    return hits, quiet, samples


def assess(folder, issues, extra, carried, controls, step):
    frames = table(folder/"exposures.csv")
    ev = {int(r["pts"]):dict(row=r, question=set(), direct=set(), independent=set(), doubt=set(),
                              dual=set(), supported=set(), disputed=set(), motion=[],
                              baseline=False, peak=0., weak=set()) for r in frames}
    require(len(ev)==len(frames) and len(groups(ev,step))==1,"non-native exposures")
    hits, quiet, samples = corroborate(folder,step,ev)
    for r in table(folder/"windows.csv"):
        for t in span(r,step):
            ev[t]["independent"].add((r["reason"],r["material"]))
    for t, x in ev.items():
        for line,panel in x["dual"]:
            x["independent"].add(("ice_vs_blue",line+"/centre"))
    for origin, rows in (("primary",issues),("alternate",extra)):
        for r in rows:
            h, label = r["reason"], r["material"]
            key = reason_key(h,label)
            part = span(r,step)
            if origin=="primary" and (r["evidence"]!="measured" or r["level"]!="check"):
                for t in part:
                    ev[t]["weak"].add(r["evidence"]+"/"+h)
                continue
            sev = float(r["severity"])
            # A consequential unresolved mismatch needs an actual source decision.
            # Require sustained spatial evidence, including for areas with few readouts.
            persistent = len(part)>=(3 if h.startswith("ring") else 5)
            severe = sev>=2. and (persistent or h in MOTION)
            support_pts = hits[key].intersection(part)
            threshold = 1 if h in MOTION else min(3,len(part))
            ambiguous = severe and len(support_pts)<threshold
            for t in part:
                x = ev[t]
                x["direct"].add((h,label))
                if t==int(r["peak_pts"]):
                    x["peak"] = max(x["peak"],sev)
                if ambiguous:
                    x["question"].add("unsupported_motion" if h in MOTION else "unsupported_geometry")
                    x["disputed"].add((h,label))
    for r in carried:
        for t in span(r,step):
            ev[t]["question"].add(r.get("change") or "identity")
            ev[t]["disputed"].add((r["reason"],r["material"]))
    # Historical positives are a safety net. Do not turn them into present-day detections.
    for r in controls:
        t = int(r["pts"])
        if r["positive"]!="True":
            continue
        x = ev[t]
        label = r["material"]
        r["primary"] = int(any(m==label and h in RING for h,m in x["direct"]))
        r["detected"] = int(r["primary"] or ("ring_contour",label) in x["independent"])
        if not r["detected"]:
            x["question"].add("historical_change")
            x["disputed"].add(("ring_contour",label))
    for run in groups([t for t,x in ev.items() if not int(x["row"]["observations"])],step):
        for t in run:
            ev[t]["question"].add("no_geometry")
    for t, x in ev.items():
        r = x["row"]
        for h,label in x["direct"] | x["independent"]:
            if t in hits[reason_key(h,label)]:
                x["supported"].add((h,label))
        checked = (r["status"]=="clear" and not (r["gaps"] or r["alarms"] or x["weak"] or x["doubt"])
                   and t in quiet and x["motion"] and all(s=="below" for s in x["motion"])
                   and r.get("dy4_cm") and int(r["observations"])>0)
        if x["question"]:
            x["decision"] = "review"
        elif x["direct"] or x["independent"]:
            # A measured gate failure alone vetoes release. Do not imply a confirmed physical cause.
            x["decision"] = "veto"
        elif checked:
            x["decision"] = "supported"
        else:
            x["decision"] = "unknown"
    return ev, samples


def coverage(rows,step):
    return {t for row in rows for t in span(row,step)}


def baseline(ev, step, visits=None, reference=None):
    direct = {t for t,r in ev.items() if r["direct"]}
    dual = {t for t,r in ev.items() if r["dual"]}
    if visits is not None:
        require(direct==coverage(visits,step) and len(groups(direct,step))==len(visits),
                "different expanded queue")
        return direct
    if reference is not None:
        require(set(ev)=={int(r["pts"]) for r in reference} and
                direct=={int(r["pts"]) for r in reference if int(r["direct"])} and
                dual=={int(r["pts"]) for r in reference if int(r["dual"])} and
                direct|dual=={int(r["pts"]) for r in reference if int(r["review"])},
                "different frozen dual queue")
    return direct|dual


def material_list(values):
    return "|".join(sorted(k+(" "+m if m else "") for k,m in values))


def record(n,k,t,x):
    return dict(programme=n, shot=k, pts=t, verdict=x["decision"], old=int(x["baseline"]),
                primary_or_alternate=material_list(x["direct"]), independent=material_list(x["independent"]),
                supported=material_list(x["supported"]), dual=material_list(x["dual"]),
                conflicts=material_list(x["disputed"]), concern="|".join(sorted(x["question"])),
                uncertain="|".join(sorted(x["weak"]|x["doubt"])), motion="|".join(x["motion"]),
                **{h:x["row"].get(h) for h in ("mount","status","gaps","alarms","observations",
                                               "midpoint_px","dx4_cm","dy4_cm")})


def ticket(n,k,ev,run,w,kind):
    step = w["step"]
    a,b = run[0],run[-1]
    pad = round(.5*w["tb"][1]/w["tb"][0]/step)
    start,end = max(min(ev),a-pad*step),min(max(ev),b+pad*step)
    urgent = [t for t in run if ev[t]["question"]]
    target = urgent or run
    t = max(target,key=lambda t:(ev[t]["peak"],-abs(t-.5*(target[0]+target[-1]))))
    reasons = {v for tick in run for v in ev[tick]["question"]}
    evidence = {v for tick in run for v in ev[tick]["direct"]|ev[tick]["independent"]}
    disputed = {v for tick in run for v in ev[tick]["disputed"]}
    return dict(programme=n, shot=k, mount=ev[t]["row"]["mount"], first_pts=a, last_pts=b,
                peak_pts=t, start_pts=start, end_pts=end, exposures=len(run),
                frames=1+(end-start)//step, step=step, tb_num=w["tb"][0],tb_den=w["tb"][1], kind=kind,
                question="|".join(sorted(reasons)), material=material_list(disputed or evidence),
                signals=material_list(evidence), urgent=len(urgent), support=sum(bool(ev[j]["supported"]) for j in run),
                veto=sum(ev[j]["decision"]=="veto" for j in run), dy4_cm=ev[t]["row"].get("dy4_cm"),
                source=w["source"])


def rank(r):
    # Blind sample within each stratum, independent of severity or duration.
    return sha256(str((r["programme"],r["shot"],r["first_pts"],r["last_pts"])).encode()).hexdigest()


def queues(n,shots,w):
    before, after, sample = [], [], defaultdict(list)
    step = w["step"]
    for k,ev in shots.items():
        original = {t for t,x in ev.items() if x["baseline"]}
        human = {t for t,x in ev.items() if x["question"]}
        for run in groups(original,step):
            r = ticket(n,k,ev,run,w,"original")
            before.append(r)
            if r["urgent"]:
                # Keep the whole original visit, including portions outside the conflict.
                after.append(dict(r,kind="decision"))
            else:
                key = "repeat" if r["support"] else "single"
                sample[r["mount"],key].append(r)
        for run in groups(human-original,step):
            after.append(ticket(n,k,ev,run,w,"additional"))
        for verdict in ("supported","unknown","veto"):
            for run in groups([t for t,x in ev.items() if t not in original and x["decision"]==verdict], step):
                if verdict=="veto":
                    r = ticket(n,k,ev,run,w,"extra_check")
                else:
                    r = ticket(n,k,ev,[run[len(run)//2]],w,"spot")
                sample["background",verdict].append(r)
    for (_,kind),choices in sample.items():
        after.append(dict(min(choices,key=rank), kind="sample_"+kind))
    after.sort(key=lambda r:(r["first_pts"],r["shot"]))
    for k,ev in shots.items():
        seen = coverage([r for r in after if r["shot"]==k],step)
        require(all(t in seen for t,x in ev.items() if x["question"]), "uncovered decision")
        require(sum(r["exposures"] for r in after if r["shot"]==k)==len(seen),"duplicate core")
    return before,after



def workload(rows):
    seconds = 0.
    unique = {}
    for r in rows:
        dt = r["step"] * r["tb_num"] / r["tb_den"]
        seconds += dt*r["frames"]
        for t in range(r["start_pts"],r["end_pts"]+1,r["step"]):
            unique[r["programme"],r["shot"],t] = dt
    return dict(visits=len(rows), exposures=sum(r["exposures"] for r in rows),
                playback=round(seconds,6), unique=round(sum(unique.values()),6))


def compare(before, after):
    a, b = workload(before), workload(after)
    rates = {k:round(1-b[k]/v,6) if v else None for k,v in a.items()}
    return dict(before=a, after=b, savings=rates, categories=dict(Counter(r["kind"] for r in after)),
                half_visits=bool(a["visits"] and 2*b["visits"]<=a["visits"]),
                half_playback=bool(a["playback"] and 2*b["playback"]<=a["playback"]),
                human_seconds=None)


def checked_table(path, files):
    files[str(path)] = digest(path)
    return table(path)


def inputs(job,w,files):
    n = w["scope"]["programme_id"]
    root = w["out"].parents[2]/"qa"
    extra, carried, visits, reference = [], [], None, None
    if "visits" in job:
        batch = root/"ptz_acceptance"/job["output"]
        def load(name):
            return [r for r in checked_table(batch/name,files) if r["programme"]==n]
        visits = load(job["visits"])
        extra = [r for name in job["supplement"] for r in load(name)]
        carried = load(job["history"])
        carried += [r for r in load(job["identity"]) if r["route"]=="identity_review"]
    if "reference" in job:
        ref = root/"ring_audit"/(n+"_"+job["output"])/job["reference"]
        reference = [r for r in checked_table(ref,files) if r["arm"]=="baseline"]
    return extra,carried,visits,reference


def challenge(shots,case,step):
    k = case["shot"]
    rows = [shots[k][t] for t in span(case,step)]
    key = case["reason"],case["material"]
    matches = sum(key in (r["independent"] if case.get("independent") else r["direct"]) for r in rows)
    dual = sum((case["material"].split("/")[0], case.get("panel")) in r["dual"] for r in rows)
    lost = sum(r["decision"] not in ("veto","review") for r in rows)
    return dict(case, expected=len(rows), hits=matches, dual=dual, released_or_unknown=lost,
                passed=matches==len(rows) and not lost and dual>=case.get("min_dual",0))


def audit_rows(n,shots,rows,origin,step):
    for i,r in enumerate(rows,1):
        require(r["programme"]==n, "foreign alarm")
        frames = [shots[r["shot"]][t] for t in span(r,step)]
        check = (r["reason"],r["material"])
        measured = origin=="alternate" or r.get("evidence")=="measured" and r.get("level")=="check"
        if measured:
            require(all(check in x["direct"] and x["decision"] in ("review","veto") for x in frames),
                    "dropped measured warning")
        else:
            require(all(x["decision"]!="supported" for x in frames),"cleared an unresolved source")
        yield dict(r, audit_source=origin, source_row=i, kept=len(frames),
                   same_support=sum(check in x["supported"] for x in frames),
                   veto=sum(x["decision"]=="veto" for x in frames),
                   decision=sum(x["decision"]=="review" for x in frames),
                   unknown=sum(x["decision"]=="unknown" for x in frames))


def sensitivity(before,after):
    kept = {(r["programme"],r["shot"],r["first_pts"],r["last_pts"]) for r in after}
    auto = [r for r in before if (r["programme"],r["shot"],r["first_pts"],r["last_pts"]) not in kept]
    single = [r for r in auto if not r["support"]]
    return dict(skipped=workload(auto), without_repeat=workload(single),
                return_all_single=compare(before,after+single))


def freeze(dest, policy):
    path = dest/"rules.json"
    if path.exists():
        require(read(path)==policy,"changed review policy, use a separate output")
    else:
        save_json(path,policy)


def run(args):
    path, arm = Path(args.job).resolve(),args.arm
    config = read(path)
    out = audit.root(path,args.output)
    work = out/arm
    spec = path.parent / config["benchmark"]
    control = read(out/"control"/"summary.json")
    require(control["manifest"]==digest(spec) and not control["failed"],"failed historical controls")
    policy = dict(job=digest(path), code=digest(__file__), acquisition=audit.signature(),
                  benchmark=digest(spec), control=digest(out/"control"/"summary.json"),
                  labels=digest(out/"control"/"labels.csv"))
    if arm=="fresh":
        require(read(out/"rules.json")==policy,"freeze the existing comparison first")
        first = read(out/"existing"/"results.json")
        require(first["safety"] and first["rules"]==digest(out/"rules.json"),"incomplete existing comparison")
    labels = table(out/"control"/"labels.csv")
    history = Path(read(spec)["job"]).parent.name
    sources, results, checks, timeline, before, after = {}, {}, [], [], [], []
    routes = []
    for job,w in audit.jobs(path,arm):
        n = w["scope"]["programme_id"]
        require(n not in results and (arm!="fresh" or n not in first["programmes"]), "reused evaluation")
        sig = dict(inputs=audit.verify(w), methods=audit.signature())
        evidence = read(work/n/"evidence.json")
        require(sig==evidence["signature"],"wrong audit inputs "+n)
        step = w["step"]
        extra, carried, visits, reference = inputs(job, w, sources)
        issues = checked_table(w["out"]/"automatic/issues.csv",sources)
        from ..session.ptz_autofit import issues as source_issues
        origin = source_issues(w,read(w["out"]/"automatic/summary.json")["shots"])
        require(Counter(tuple(str(r[k]) for k in sorted(r)) for r in origin)==
                Counter(tuple(str(r[k]) for k in sorted(r)) for r in issues), "incomplete original warnings "+n)
        shots, stats, motions = {}, Counter(), Counter()
        for k in w["shots"]:
            def take(rows):
                return None if rows is None else [r for r in rows if r["shot"]==k]
            folder = work/n/k
            part = audit.verified(folder,sig)
            require(part==evidence["shots"][k],"changed evidence stats")
            stats.update(part)
            ev,samples = assess(folder,take(issues),take(extra),take(carried),
                                take(labels) if n==history else [],step)
            require(list(ev)==list(w["shots"][k]["pts"][w["shots"][k]["live"]]),"incomplete live scope")
            motions.update(samples)
            old = baseline(ev,step,take(visits),take(reference))
            for t in old:
                ev[t]["baseline"]=True
            shots[k] = ev
        frames = [x for ev in shots.values() for x in ev.values()]
        require(all(r["shot"] in shots for r in issues+extra+carried+(visits or [])+(reference or [])),
                "unaddressed issue")
        require(len(frames)==stats["exposures"] and stats["intervals"]==sum(motions.values()),
                "incomplete audit")
        require(all(not (x["question"] or x["direct"] or x["independent"] or x["weak"])
                    for x in frames if x["decision"]=="supported"),"unsafe acceptance")
        checks.extend(challenge(shots,c,step) for c in config["challenges"] if c["programme"]==n)
        for tier,alarms in (("original",issues),("alternate",extra),("history",carried)):
            routes.extend(audit_rows(n,shots,alarms,tier,step))
        queue0,queue1 = queues(n,shots,w)
        before.extend(queue0)
        after.extend(queue1)
        timeline.extend(record(n,k,t,x) for k,ev in shots.items() for t,x in ev.items())
        outcomes = Counter(x["decision"] for x in frames)
        results[n] = dict(shots=len(shots), field=w["field"], camera=sig["inputs"]["camera"],
                          source=w["source_sha256"], held_out=sig["inputs"]["held_out"],
                          issues=len(issues), supplements=len(extra), history=len(carried), counts=dict(stats),
                          verdicts=dict(outcomes), motion=dict(motions), efficiency=compare(queue0,queue1),
                          repeat=sum(bool(x["supported"]) for x in frames),
                          expanded=sum(not x["baseline"] and bool(x["independent"]) for x in frames),
                          decisions=dict(Counter(v for x in frames for v in x["question"])),
                          blocked=outcomes["supported"]!=len(frames))
        print(n,results[n]["efficiency"],flush=True)
    require(results and all(h==digest(Path(p)) for p,h in sources.items()),"changed baseline")
    require(len(set(r["source"] for r in results.values()))==len(results),"duplicate source")
    if arm=="existing":
        require(len(checks)==len(config["challenges"]) and all("detected" in r for r in labels
                if r["positive"]=="True"),"unaddressed challenge")
    else:
        require(not {r["source"] for r in first["programmes"].values()} &
                {r["source"] for r in results.values()},"reused source footage")
    freeze(out,policy)
    csv_file(work/"before.csv",before)
    csv_file(work/"after.csv",after)
    csv_file(work/"evidence.csv",timeline)
    csv_file(work/"routes.csv",routes)
    csv_file(work/"challenges.csv",checks)
    if arm=="existing":
        csv_file(work/"history.csv",labels)
    files = {p.name:digest(p) for p in work.glob("*.csv") if p.name in
             ("before.csv","after.csv","evidence.csv","challenges.csv","history.csv","routes.csv")}
    report = dict(rules=digest(out/"rules.json"), programmes=results, inputs=sources, outputs=files,
                  efficiency=compare(before,after), stress=sensitivity(before,after), routes=len(routes),
                  checks=checks, safety=all(c["passed"] for c in checks),
                  historical=control["totals"], verdicts=dict(Counter(x["verdict"] for x in timeline)))
    save_json(work/"results.json",report)
    print(arm,report["efficiency"],report["verdicts"],"safety",report["safety"])
    return int(not report["safety"])
