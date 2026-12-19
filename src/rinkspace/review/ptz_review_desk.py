"""Offline A/B desk. Session measurements stay separate from nominal playback times."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

from . import ptz_review_audit as audit, ptz_review_guides as guides
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file


def key(r):
    # Trimming the playback shoulders preserves the original task identity.
    parts = (r["programme"], r["shot"], r.get("source_first") or r["first_pts"],
             r.get("source_last") or r["last_pts"])
    return sha256("|".join(map(str,parts)).encode()).hexdigest()


def sets(before, after):
    """Sample opposing ends of a shared random ranking, avoiding repeated full visits."""
    groups = defaultdict(lambda: [[],[]])
    for i,rows in enumerate((before,after)):
        for row in rows:
            groups[row["programme"]][i].append(row)
    pilot = []
    for a,b in groups.values():
        count = min(8,len(a)//2,len(b)//2)
        x,y = sorted(a,key=key)[:count],sorted(b,key=key,reverse=True)[:count]
        require(not {key(r) for r in x} & {key(r) for r in y},"pilot overlap")
        pilot.extend(x+y)
    pilot.sort(key=lambda r:sha256(("order/"+r["id"]).encode()).digest())
    return dict(after=after, before=before, pilot=pilot)


def ancestry(work,report):
    """Follow signed review inputs to the frozen visual guides."""
    visited = {work.resolve()}
    while "parent_name" in report:
        name = report["parent_name"]
        require(Path(name).name==name and name not in ("", ".", ".."),"invalid guide location")
        work = work.parents[1]/name/work.name
        require(work.resolve() not in visited and digest(work/"results.json")==report["parent"],
                "changed original comparison")
        visited.add(work.resolve())
        report = read(work/"results.json")
        require(report["safety"] and report["rules"]==digest(work.parent/"rules.json"),
                "invalid guide ancestor")
        yield work,report


def catalog(work):
    data = read(work/"results.json")
    require(data["rules"]==digest(work.parent/"rules.json") and data["safety"],"unvalidated queue")
    require(all(digest(work/k)==h for k,h in data["outputs"].items()),"queue modified")
    def load(name):
        rows = table(work/(name+".csv"))
        for r in rows:
            r.update(id=name+"-"+key(r), arm=name,
                     url=quote(os.path.relpath(r["source"],work).replace(os.sep,"/"),safe="/"))
            for k in ("start_pts","end_pts","first_pts","last_pts","peak_pts","step","tb_num","tb_den",
                      "exposures","support","frames","urgent"):
                r[k] = int(r[k])
        return rows
    before,after = load("before"),load("after")
    for folder,info in [(work,data),*ancestry(work,data)]:
        if "verdicts.csv" not in info["outputs"]:
            continue
        require(digest(folder/"verdicts.csv")==info["outputs"]["verdicts.csv"],"changed review cues")
        pending = defaultdict(list)
        for a in table(folder/"verdicts.csv"):
            if a["outcome"] in ("missing","border","conflict"):
                pending[a["programme"],a["shot"],int(a["case_start"]),int(a["case_end"])].append(a)
        for r in after:
            if r["kind"]!="returned":
                continue
            unresolved = pending[r["programme"],r["shot"],r["first_pts"],r["last_pts"]]
            if unresolved:
                point = max(unresolved,key=lambda a: abs(float(a["peak_px"]))/float(a["limit"]))
                r["focus_pts"] = int(point["peak_pts"])
                require(r["first_pts"]<=r["focus_pts"]<=r["last_pts"] and
                        (r["focus_pts"]-r["first_pts"])%r["step"]==0,"off-clock review cue")
        break
    cues = defaultdict(list)
    returned = {}
    if "return_cases.csv" in data["outputs"]:
        returned = {(x["programme"],x["shot"],int(x["first_pts"]),int(x["last_pts"])):x
                    for x in table(work/"return_cases.csv") if x["decision_now"]!="reject"}
    for filename in ("materials.csv","return_alarms.csv"):
        if filename not in data["outputs"]:
            continue
        for a in table(work/filename):
            if a["result"]=="confirmed":
                continue
            ident = (a["programme"],a["shot"],int(a["case_start"]),int(a["case_end"]))
            cues[ident].append(dict(lo=int(a["first_pts"]),hi=int(a["last_pts"]),
                                    peak=int(a["peak_pts"]),state=a["result"],
                                    label=(a["reason"]+" "+a["material"]).strip()))
    for r in after:
        if r.get("ring_question"):
            t = int(r["ring_focus"])
            require(r["first_pts"]<=t<=r["last_pts"] and (t-r["first_pts"])%r["step"]==0,
                    "off-clock tracking cue")
            r["focus_pts"] = t
        if r.get("review_focus"):
            t = int(r["review_focus"])
            require(r["first_pts"]<=t<=r["last_pts"] and (t-r["first_pts"])%r["step"]==0,
                    "off-clock material cue")
            r["focus_pts"] = t
        key0 = (r["programme"],r["shot"],r["first_pts"],r["last_pts"])
        if r.get("review_focus") or key0 in returned:
            ident = (r["programme"],r["shot"],int(r.get("source_first") or r["first_pts"]),
                     int(r.get("source_last") or r["last_pts"]))
            r["cues"] = sorted(cues.pop(ident,[]),key=lambda a:a["peak"])
            if key0 in returned:
                case = returned.pop(key0)
                r.update(return_state=case["decision_now"],return_open=case["open_now"],
                         return_material=case["remaining"],return_confirmed=case["confirmed_now"])
                require(len(r["cues"])==int(case["open_now"]),"wrong unresolved cue count")
                if r["cues"] and r.get("focus_pts") not in {a["peak"] for a in r["cues"]}:
                    r["focus_pts"] = r["cues"][0]["peak"]
            for a in r["cues"]:
                require(r["first_pts"]<=a["lo"]<=a["peak"]<=a["hi"]<=r["last_pts"] and
                        all((a[h]-r["first_pts"])%r["step"]==0 for h in ("lo","peak","hi")),
                        "outstanding material outside review")
    require(not cues and not returned,"unassigned open material")
    return sets(before,after),data


def guide_folder(work,report,rows):
    """Resolve and verify only the projections needed for this desk."""
    folder_root = work
    for ancestor,_ in ancestry(work,report):
        folder_root = ancestor
    seen = {}
    for r in rows:
        n,k = r["programme"],r["shot"]
        if (n,k) not in seen:
            ref = report["programmes"][n]
            folder = folder_root/"guides"/n
            stamp = read(folder/(k+".json"))
            require(stamp["meta"]==dict(camera=ref["camera"],source=ref["source"],field=ref["field"],
                                         method=digest(guides.__file__)) and
                    stamp["sha256"]==digest(folder/(k+".js")), "missing or changed visual guides")
            seen[n,k] = stamp["frames"]
    return folder_root/"guides"


def write_page(work,modes,study,**options):
    template = Path(__file__).with_suffix(".html")
    payload = dict(study=study, arm=work.name, modes=modes,**options)
    raw = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    (work/"desk.html").write_text(template.read_text(encoding="utf8").replace("__PAYLOAD__",raw),
                                  encoding="utf8",newline="\n")
    record = dict(study=payload["study"], desk=digest(work/"desk.html"),
                  tasks={k:[r["id"] for r in v] for k,v in modes.items()})
    if options.get("post"):
        record["detail"] = digest(work/"detail.json")
    save_json(work/"study.json",record)
    print(work/"desk.html",{k:len(v) for k,v in modes.items()})


def desk(work):
    modes,report = catalog(work)
    folder = guide_folder(work,report,modes["before"]+modes["after"])
    rel = os.path.relpath(folder,work).replace(os.sep,"/")
    write_page(work,modes,digest(work/"results.json"),guideBase=quote(rel,safe="/"))


PHASES = ("switch","start_seek","play","cue_seek","replay_seek","replay","end_seek",
          "step_seek","pause_seek","resume_seek","auto_seek",
          "inspect","decision","legacy")


def segments(event,row):
    """Foreground wall time. Old total-only logs keep their original meaning."""
    parts = event.get("segments")
    if parts is None:
        return []
    require(isinstance(parts,list) and parts,"invalid timing segments")
    total = 0.
    for s in parts:
        require(isinstance(s,dict) and s.get("phase") in PHASES and
                type(s.get("ms")) in (float,int) and isfinite(s["ms"]) and s["ms"]>=0,
                "invalid timing interval")
        t = s.get("pts")
        if t is not None:
            require(type(t) is int and row["start_pts"]<=t<=row["end_pts"] and
                    (t-row["start_pts"])%row["step"]==0,"wrong timing address")
        total += s["ms"]
    require(abs(total-event["elapsed_ms"])<=.501,"timing does not sum to foreground total")
    if not any(s["phase"]=="legacy" for s in parts):
        view = sum(s["ms"] for s in parts if s["phase"] in ("play","replay"))
        steps = event.get("stepCount",0)
        require(type(steps) is int and 0<=steps<=sum(s["phase"]=="step_seek" for s in parts),
                "invalid frame step count")
        visited = 0
        for s in parts:
            if s["phase"]=="decision":
                break
            visited += s["phase"]=="step_seek" and s.get("pts") is not None
        require(view+80>=(row["frames"]-min(visited,steps))*1000*row["step"]*row["tb_num"]/row["tb_den"]
                and any(s["phase"]=="decision" for s in parts),"missing playback or decision")
    return parts


def phase_summary(events):
    logged = [x["segments"] for x in events if x.get("segments") and
              not any(s["phase"]=="legacy" for s in x["segments"])]
    if not logged:
        return None
    result = {}
    for name in PHASES[:-1]:
        values = [s["ms"] for group in logged for s in group if s["phase"]==name]
        if not values:
            continue
        totals = [sum(s["ms"] for s in group if s["phase"]==name) for group in logged]
        result[name] = dict(actions=len(values),visits=sum(any(s["phase"]==name for s in group)
                            for group in logged),total_s=sum(values)/1000,median_action_ms=median(values),
                            mean_action_ms=sum(values)/len(values),median_visit_ms=median(totals),
                            mean_visit_ms=sum(totals)/len(totals))
    return dict(visits=len(logged),phases=result)


def summarize(modes,logs):
    sessions, estimates = defaultdict(dict),{}
    possible = {k:{r["id"]:r for r in rows} for k,rows in modes.items()}
    for event in logs:
        mode,uid = event["mode"],event["id"]
        require(mode in possible and uid in possible[mode],"unknown task")
        stored = sessions[mode]
        require(uid not in stored or stored[uid]==event,"conflicting responses")
        r = possible[mode][uid]
        segments(event,r)
        require(event["answer"] in ("match","mismatch","uncertain","identity"),"unknown answer")
        seconds = event["elapsed_ms"]/1000
        require(isfinite(seconds) and seconds>=r["frames"]*r["step"]*r["tb_num"]/r["tb_den"]-.0805
                and event["complete_view"] is True,"incomplete viewing time")
        stored[uid]=event
    for mode,rows in modes.items():
        cache = sessions[mode]
        result = dict(tasks=len(rows),done=len(cache),elapsed_s=sum(v["elapsed_ms"] for v in cache.values())/1000)
        result["foreground"] = phase_summary(cache.values())
        result["returned_foreground"] = phase_summary(v for uid,v in cache.items()
                                                     if possible[mode][uid].get("kind")=="returned")
        if rows and len(cache)==len(rows) and mode=="pilot":
            estimates = {}
            for arm in ("before","after"):
                selected = defaultdict(list)
                for r in rows:
                    if r["arm"]==arm:
                        selected[r["programme"]].append(cache[r["id"]]["elapsed_ms"]/1000)
                if all(r["programme"] in selected for r in modes[arm]):
                    estimates[arm]=sum(sum(selected[r["programme"]])/len(selected[r["programme"]])
                                       for r in modes[arm])
            if len(estimates)==2:
                result["projected_seconds"]=estimates
                result["projected_reduction"]=1-estimates["after"]/estimates["before"]
        sessions[mode]=result
    result = dict(modes=dict(sessions),measured_reduction=None,half_human_time=None)
    if all(sessions[k]["done"]==sessions[k]["tasks"]>0 for k in ("before","after")):
        ratio = sessions["after"]["elapsed_s"]/sessions["before"]["elapsed_s"]
        result.update(measured_reduction=1-ratio,half_human_time=ratio<=.5)
    return result


def timing(work,files):
    modes,_ = catalog(work)
    return collect(work,files,modes,digest(work/"results.json"))


def collect(work,files,modes,signature,*,sample_report=None):
    study = read(work/"study.json")
    require(study["study"]==signature and study["desk"]==digest(work/"desk.html")
            and study["tasks"]=={h:[r["id"] for r in v] for h,v in modes.items()}, "changed study")
    if "detail" in study:
        require(study["detail"] == digest(work/"detail.json"), "modified detail manifest")
        info = read(work/"detail.json")
        require(set(info) == set(study["tasks"]["after"]) and
                all(digest(work/r["file"]) == r["sha256"] for r in info.values()), "changed sample guides")
    events = []
    for file in files or ():
        log = read(file)
        require(log.get("study")==study["study"] and log["schema"]=="ptz-review-time/1","foreign session")
        events.extend(log["events"])
    result = summarize(modes,events)
    if sample_report:
        result["by_material"] = sample_report(modes["after"],events)
    file = work/("timing.json" if events else "timing_empty.json")
    save_json(file,result)
    if events:
        answers = {(r["mode"],r["id"]):r for r in events}
        detail,visits = [],[]
        for mode,items in modes.items():
            for r in items:
                answer = answers.get((mode,r["id"]))
                if not answer:
                    continue
                parts = segments(answer,r)
                visit = dict(r,**{k:v for k,v in answer.items() if k not in ("id","segments")})
                for i,s in enumerate(parts):
                    detail.append(dict(mode=mode,id=r["id"],programme=r["programme"],shot=r["shot"],
                                       kind=r["kind"],seq=i,phase=s["phase"],ms=s["ms"],pts=s.get("pts")))
                    key = s["phase"]+"_ms"
                    visit[key] = visit.get(key,0)+s["ms"]
                visits.append(visit)
        csv_file(work/"responses.csv",visits)
        if detail:
            csv_file(work/"timing_events.csv",detail)
    print(result)
    return events


def run(args):
    work = audit.root(args.job,args.output)/args.arm
    if args.stage=="desk":
        desk(work)
    else:
        timing(work,args.sessions)
    return 0
