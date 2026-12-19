"""Conservative counterevidence for unresolved ring centre alarms on frozen exports.

A non-reproduced run is only an address list. Every original exposure must
individually disprove a shift. No new accepted/supported state is generated.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_review_audit as audit, ptz_review_queue as queue
from . import ptz_review_decisions as decisions, ptz_review_reread as rd
from . import ptz_review_tracking as track, ptz_review_tracked as tracked
from . import ptz_ring_audit as chords, ptz_ring_check as ring
from .ptz_acceptance import table
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file
from .ptz_audit import save_json

QUIET = 2.
LIMIT = 8.
WIDTH = 12.
MIN_RATIO = 2.
address = rd.address


def column_pairs(pic, ellipse):
    """Subpixel opposite-polarity transitions on original columns, never a filled mask."""
    cx, cy, a, b, slope = ellipse
    step = max(1, int(a//100))
    ix = np.arange(int(np.ceil(cx-.83*a)), int(cx+.83*a)+1, step)
    ix = ix[(ix>=0) & (ix<pic.shape[1])]
    h = (ix-cx)/a
    y = pic[:, ix].T.astype(float)
    live = (y>105) & (y<244)
    w = np.arange(pic.shape[0])[None, :]-cy-slope*h[:, None]
    radius = b*np.sqrt(1.-h*h)
    grad = gaussian_filter1d(y, 1.25, axis=1, order=1, truncate=3.)
    edges = []
    ok = np.ones(len(h), bool)
    row = np.arange(len(h))
    for side in (-1, 1):
        strength = grad*side
        domain = (abs(w*side-radius[:, None])<=max(5., .24*b)) & (w*side>.34*b)
        idx = np.argmax(np.where(domain, strength, -np.inf), 1).clip(5, y.shape[1]-6)
        lo, top, hi = [strength[row, idx+j] for j in (-1, 0, 1)]
        # The Gaussian derivative uses four pixels each way, plus one for refinement.
        ok &= (top>1.) & (top>=lo) & (top>hi) & domain[row, idx]
        ok &= live[row[:, None], idx[:, None]+np.arange(-5, 6)].all(1)
        edges.append(w[row, idx]+.5*(hi-lo)/np.maximum(1.e-6, 2*top-lo-hi))
    return h[ok], edges[0][ok], edges[1][ok]


def profile(h, half_squared, a, b):
    """Fit the square of the half chord. No constraint on image diameter or height.

    For a concave quadratic A+B*h+C*h² the centre is -a*B/(2*C).
    A displacement >=L requires B+2*C*L/a >= 0. If the free optimum is
    inside, the best least-squares alternative is on that halfspace's
    boundary. The same argument holds for the negative alternative.
    """
    z = half_squared
    summary = dict(columns=len(h), profile="coverage")
    if (len(h)<60 or min((h<-.45).sum(), (h>.45).sum(), (abs(h)<.3).sum())<12
            or min(-h.min(), h.max())<.72 or not np.isfinite(z).all()):
        return summary
    block = np.floor(10*h).astype(int)
    matrix = np.c_[np.ones(len(h)), h, h*h]

    def fit(mask):
        q, _, rank, _ = np.linalg.lstsq(matrix[mask], z[mask], rcond=None)
        if rank!=3 or q[2]>=0:
            return
        centre = -.5*q[1]/q[2]
        height = np.sqrt(max(0., q[0]-q[2]*centre**2))
        pred = matrix@q
        if not .7*b<=height<=1.3*b or pred.min()<=0:
            return
        return a*centre, 2*a*(height/np.sqrt(-q[2])-1), pred

    whole = np.ones(len(h), bool)
    full = fit(whole)
    if full is None:
        return dict(summary, profile="shape")
    dx, width, pred = full
    rms = float(np.sqrt(np.mean((np.sqrt(pred)-np.sqrt(z))**2)))
    summary.update(column_dx=dx, column_width=width, rms=rms)
    if rms>.5 or abs(width)>=WIDTH:
        return dict(summary, profile="shape")
    if abs(dx)>QUIET:
        return dict(summary, profile="centre")
    # Drop each broad strip in turn. Adjacent pixels are not independent trials.
    drops = [fit(block!=k) for k in np.unique(block)]
    if any(r is None for r in drops):
        return dict(summary, profile="unstable")
    summary["drop_max"] = max(abs(r[0]) for r in drops)
    ratios = []
    for label, use in (("all", whole), ("even", block%2==0), ("odd", block%2!=0)):
        check = whole if label=="all" else ~use
        if min((use & (h<-.4)).sum(), (use & (h>.4)).sum())<5:
            return dict(summary, profile="coverage")
        model = fit(use)
        if model is None or abs(model[0])>=LIMIT:
            return dict(summary, profile="unstable")
        summary[label+"_dx"] = model[0]
        err = np.mean((z[check]-model[2][check])**2)
        for side, delta in (("left", -LIMIT), ("right", LIMIT)):
            design = np.c_[np.ones(len(h)), (h-delta/a)**2]
            coef = np.linalg.lstsq(design[use], z[use], rcond=None)[0]
            if coef[1]>=0:
                return dict(summary, profile="shape")
            ratio = np.mean((z[check]-design[check]@coef)**2)/max(1.e-9, err)
            summary[label+"_"+side] = ratio
            ratios.append(ratio)
    summary["min_ratio"] = min(ratios)
    if max(summary["drop_max"], abs(summary["even_dx"]), abs(summary["odd_dx"]))>QUIET:
        return dict(summary, profile="unstable")
    return dict(summary, profile="quiet" if min(ratios)>=MIN_RATIO else "ambiguous")


def read_columns(pic, cones):
    if pic is None or min(pic.shape)<12 or not np.isfinite(cones).all():
        return dict(columns=0, profile="missing")
    _, _, a, b, _ = cones[0]
    if not (60<a<1500 and 6<b<450):
        return dict(columns=0, profile="scale")
    h, y0, y1 = column_pairs(pic, cones[0])
    return profile(h, ((y1-y0)*.5)**2, a, b)


def ablate(pic, origin, cones, original):
    """Test interior interference on the retained band, excluding the centre in both fits."""
    x, y = origin
    full = np.zeros((1080, 1920), np.uint8)
    full[y:y+pic.shape[0], x:x+pic.shape[1]] = pic
    big, small = cones+np.array([x, y, 0., 0., 0.])
    stats = {}
    for key, omit in (("full", False), ("annulus", True)):
        values = ring.measure_band(full, [], False, small, big, rim_only=omit)
        r = dict(zip(ring.BAND_COLUMNS[2:], values))
        stats[key+"_status"] = ring.BAND_REASONS[r["reason"]]
        if r["reason"]:
            return dict(stats, mechanism="missing")
        stats[key+"_dx"] = r["dx"]
        stats[key+"_width"] = r["diameter_x"]
    reproduced = abs(stats["full_dx"]-original)<=1. and abs(stats["full_dx"])>=LIMIT
    vanished = abs(stats["annulus_dx"])<=LIMIT/2 and abs(stats["annulus_width"])<WIDTH
    return dict(stats, mechanism="interior" if reproduced and vanished else "unexplained")


def numbers(row, keys):
    return [float(row[k]) for k in keys if row.get(k) not in ("", None)]


def bounded(values, bound):
    return bool(values) and all(isfinite(x) and abs(x)<=bound for x in values)


def gates(row, shape, prior, earlier, reason, step):
    """Every reader has a veto. Incomplete or one-sided observations never vote to withdraw."""
    flags = []
    vals = tracked.point(row, reason, step)
    if vals is None:
        flags.append("unverified")
    elif not bounded(vals, QUIET):
        flags.append("shift")
    if reason not in ("ring_contour", "ring_tips"):
        flags.append("type")
    if (not int(row.get("clear") or 0) or not int(row.get("width_consistent") or 0)
            or not bounded(numbers(row, ("dy",)), QUIET)):
        flags.append("quality")
    widths = numbers(row, ("width", "check_width", "prior_width", "next_width"))
    if len(widths)!=4 or not all(abs(w)<WIDTH for w in widths+numbers(
            prior, ("original_width", "chord_width", "pair_width", "tip_width"))):
        flags.append("width")
    if not bounded(numbers(prior, ("chord_dx",)), QUIET) or shape["profile"]!="quiet":
        flags.append("columns")
    if reason=="ring_tips" and not bounded(numbers(prior, ("pair_dx",)), QUIET):
        flags.append("tips")
    if any(abs(v)>QUIET for v in numbers(prior, ("pair_dx", "tip_dx"))):
        flags.append("prior")
    # The two reflection halves only yield a centre as a pair. A lone
    # crossing still blocks a withdrawal, and is kept in the exported evidence.
    for old in earlier:
        values = numbers(old, ("x0", "x1"))
        both = numbers(old, ("arc", "area"))+(values if len(values)==2 else [])
        if any(not isfinite(x) or abs(x)>QUIET for x in both) or any(
                not isfinite(x) or abs(x)>=LIMIT for x in values):
            flags.append("prior")
    return list(dict.fromkeys(flags))


def ref_key(a):
    return a["programme"], a["shot"], int(a["case_start"]), int(a["case_end"])


def selected(work):
    tickets = {address(t):t for t in tracked.tickets(work/"ring_cases.csv")
               if t["action"]=="review" and t["ring_question"]=="threshold"}
    alerts = defaultdict(list)
    for a in table(work/"ring_alarms.csv"):
        key = ref_key(a)
        if key in tickets:
            alerts[key].append(a)
    require(tickets.keys()==alerts.keys(), "absent source alarm")
    for key,t in tickets.items():
        require(len(alerts[key])==int(t["triggers"]) and
                sum(a["outcome"]=="threshold" for a in alerts[key])==int(t["pending"]),
                "different pending count")
    return tickets, alerts

def images(folder, w, wanted, meta):
    """Match each archived crop to the decoded native exposure; verify temporal evidence too."""
    track.verify(folder, meta)
    step = w["step"]
    index = tracked.verified_rows(folder, step)
    records = {(int(r["pts"]), r["material"]):r for r in table(folder/"index.csv") if int(r["target"])}
    require(records.keys()==index.keys() and wanted<=index.keys(), "foreign crop request")
    clock = defaultdict(list)
    for t,m in sorted(wanted):
        clock[t].append(m)
    ticks = sorted(clock)
    with np.load(folder/"native.npz") as file:
        for run in np.split(ticks, np.flatnonzero(np.diff(ticks)>step*16)+1):
            for offset, planes, _ in frames(w, range(int(run[0]), int(run[-1])+1, step)):
                t = int(run[0])+offset*step
                for m in clock.get(t, []):
                    r, row = records[t,m], index[t,m]
                    if r["status"]!="native":
                        yield t, m, row, None, None, None
                        continue
                    x,y = int(r["x"]), int(r["y"])
                    pic, cones = file["i"+r["name"]], file["p"+r["name"]]
                    raw = planes[0][y:y+pic.shape[0], x:x+pic.shape[1]]
                    require(np.all((pic==0) | (pic==raw)), "mismatched source luma")
                    cones[:, :2] -= [x,y]
                    yield t, m, row, pic, cones, (x,y)


def controls(spec, parent, labels):
    """Check the preconditions for cancellation without consulting the supplied label."""
    w = track.archive_work(spec)
    rows = []
    for k in sorted({r["shot"] for r in labels}):
        selected_rows = {(int(r["pts"]), r["material"]):r for r in labels if r["shot"]==k}
        meta = dict(code=digest(track.__file__), control=digest(parent/"control/summary.json"),
                    packet=digest(w["out"]/(k+"_final_data.npz")), step=w["step"], tb=w["tb"])
        for t,m,row,pic,cones,_ in images(parent/"archive"/k, w, set(selected_rows), meta):
            geom = read_columns(pic, cones)
            prior = chords.chords(pic, [], cones[0]) if pic is not None else {}
            flags = gates(row, geom, prior, [], "ring_contour", w["step"])
            label = selected_rows[t,m]
            require(label["positive"]!="True" or flags, "known anomaly passes counterevidence")
            rows.append(dict(label, **geom, chord_replay=prior.get("chord_dx"), tracked_dx=row.get("dx"),
                             preconditions=int(not flags), blocked="|".join(flags)))
    require(len(rows)==len(labels), "missing historical case")
    return rows


def alarm_result(a, records, step):
    expected = list(queue.span(a, step))
    require(len(expected)==int(a["requested"]) and
            [(r["pts"], r["material"], r["reason"]) for r in records]==
            [(t,a["material"],a["reason"]) for t in expected], "wrong exposure or material")
    flags = {s for r in records for s in r["blocked"].split("|") if s}
    if a["outcome"]!="threshold" or int(a["opposite"]) or a["audit_source"]!="original":
        flags.add("confirmed")
    return dict(a, blocked="|".join(sorted(flags)), quiet=sum(not r["blocked"] for r in records),
                counter="review" if flags else "false_alarm")


def classify(visit, trials, locked):
    require(len(trials)==int(visit["triggers"])>0 and
            all(ref_key(r)==address(visit) for r in trials), "wrong ticket")
    flags = {s for r in trials for s in r["blocked"].split("|") if s}
    if (locked or int(visit["protected"]) or int(visit["confirmed"] or 0)
            or int(visit["reproduced"]) or int(visit["support"])
            or set(visit["question"].split("|"))-{"unsupported_geometry","reread_missing","reread_border"}):
        flags.add("protected")
    if any(a["counter"]!="false_alarm" for a in trials):
        require(flags, "unexplained decision")
    return dict(visit, counter="review" if flags else "false_alarm", blocked="|".join(sorted(flags)))


def examine(w, key, folder, original, second, source, report, entries):
    n,k = key
    step = w["step"]
    wanted = {(t,a["material"]) for a in entries for t in queue.span(a,step)}
    meta = dict(code=digest(track.__file__), parent=digest(second/"results.json"), source=source,
                step=step, tb=w["tb"])
    prior = {(int(r["pts"]),r["material"]):r for r in table(original/n/k/"rings.csv")}
    prev = defaultdict(list)
    dest = second/n/k
    if (dest/"done.json").is_file():
        rd.verified(dest, dict(source=source, rules=rd.signature(), parent=digest(original/"results.json")))
        for r in table(dest/"readings.csv"):
            prev[int(r["pts"]), r["material"], r["reason"]].append(r)
    data = {}
    require(report["inputs"][n+"/"+k+"/tracking/tracked.json"]==digest(folder/"tracking/tracked.json"),
            "changed tracking inputs")
    for t,m,row,pic,cones,origin in images(folder,w,wanted,meta):
        shape = read_columns(pic,cones)
        prior_row = prior.get((t,m), {})
        data[t,m] = (row, shape, prior_row, pic, cones, origin)
    require(set(data)==wanted, "missing raw frame")
    detail, trials = [], []
    for a in entries:
        h,m = a["reason"],a["material"]
        require((float(a["limit"]),int(a["minimum"]))==rd.limits(w,a)
                and float(a["limit"])==LIMIT, "changed threshold")
        name = "tip_dx" if h=="ring_tips" else "original_dx"
        reads = []
        for t in queue.span(a,step):
            row, shape, ref, pic, cones, origin = data[t,m]
            old = prev[t,m,h]
            flags = gates(row, shape, ref, old, h, step)
            if h=="ring_tips":
                # A contour cannot exonerate an independent endpoint measurement.
                flags.append("tips")
            orig = float(ref.get(name) or "nan")
            if not isfinite(orig) or abs(orig)<LIMIT or orig*float(a["peak_px"])<=0:
                flags.append("original")
            if t==int(a["peak_pts"]):
                require(isfinite(orig) and abs(orig-float(a["peak_px"]))<1.e-4,"unmatched source peak")
            diagnostic = {}
            if not flags:
                # Only an independently reproduced inner-band alarm is eligible here.
                if h=="ring_contour" and m.endswith(":inner"):
                    diagnostic = ablate(pic, origin, cones, orig)
                if diagnostic.get("mechanism")!="interior":
                    flags.append("unexplained")
            fields = ("dx","check_dx","prior_dx","next_dx","prior_source","next_source",
                      "width","check_width","prior_width","next_width","stage","status")
            old_values = [abs(x) for r in old for x in numbers(r, ("x0","x1","arc","area"))]
            item = dict(programme=n, shot=k, case_start=a["case_start"], case_end=a["case_end"], pts=t,
                        material=m, reason=h, source_row=a["source_row"], original=orig if isfinite(orig) else "",
                        chord=ref.get("chord_dx"), previous_max=max(old_values,default=None),
                        **{f:row.get(f) for f in fields}, **shape, **diagnostic,
                        blocked="|".join(sorted(set(flags))))
            reads.append(item)
        detail.extend(reads)
        trials.append(alarm_result(a,reads,step))
    return detail,trials


def locked(visit, trials, events, guarded):
    """Disprove only the exact original trigger, never a neighbouring decision or another material."""
    active = defaultdict(set)
    for r in trials:
        for t in queue.span(r, visit["step"]):
            active[t].add((r["reason"],r["material"]))
    for t in queue.span(visit, visit["step"]):
        state = events[t]
        if (t in guarded or not active[t] or state["direct"]!=active[t] or state["independent"]
                or state["supported"] or state["weak"] or state["question"]-{"unsupported_geometry"}
                or state["disputed"]-active[t] or state["row"]["gaps"] or not state["motion"]
                or any(s!="below" for s in state["motion"])):
            return True
    return False

def update(current, timeline, cases):
    retained, withdrawn = [], []
    for task in current:
        result = cases.get(address(task))
        if result is not None and result["counter"]=="false_alarm":
            withdrawn.append(task)
        else:
            retained.append(dict(task, counter_reasons=result["blocked"] if result else ""))
    seen, cut = tracked.keys(retained), tracked.keys(withdrawn)
    require(not seen & cut and seen|cut==tracked.keys(current) and
            len(seen)==sum(x["exposures"] for x in retained), "changed review span")
    for key,r in timeline.items():
        previous = r["verdict"]
        if key in cut:
            require(previous=="review" and int(r["queued"]) and not int(r["guard"]),
                    "attempted to remove protected evidence")
        r.update(parent_verdict=previous, parent_queued=r["queued"], withdrawn=int(key in cut),
                 queued=int(key in seen), verdict="unknown" if key in cut else previous)
        require((r["verdict"]!="review" or key in seen) and
                (not int(r["guard"]) or r["verdict"] in ("review","veto")), "lost decision")
    return retained,withdrawn


def policy(parent, root):
    return dict(parent=digest(parent/"rules.json"), code=digest(__file__),
                control=digest(root/"control/summary.json"), labels=digest(root/"control/labels.csv"),
                chords=digest(chords.__file__), band=digest(ring.__file__),
                quiet=QUIET, minimum_error_ratio=MIN_RATIO, centre=LIMIT, width=WIDTH)


def run(args):
    cv2.setNumThreads(1)
    arm = args.arm
    parent,root = (audit.root(args.job, name) for name in (args.parent, args.output))
    base,work = parent/arm, root/arm
    report = read(base/"results.json")
    stamp = digest(base/"results.json")
    first,second,_ = track.sources(SimpleNamespace(job=args.job, arm=arm, output=args.parent,
                                                   parent=report["parent_name"]))
    require(root.resolve() not in (first.resolve(),second.resolve(),parent.resolve()), "new output required")
    original, reread = first/arm, second/arm
    require(report["parent"]==digest(reread/"results.json") and report["safety"] and
            report["rules"]==digest(parent/"rules.json") and read(parent/"rules.json")==tracked.policy(second,parent)
            and all(digest(base/k)==v for k,v in {**report["inputs"],**report["outputs"]}.items()),
            "changed tracker or parent")
    config = read(args.job)
    spec = Path(args.job).resolve().parent/config["benchmark"]
    history = Path(read(spec)["job"]).parent.name
    rules = policy(parent,root)
    control = read(root/"control/summary.json")
    require(not control["failed"] and control["manifest"]==digest(spec)
            and rules["labels"]==digest(parent/"control/labels.csv"), "invalid historical controls")
    if arm=="fresh":
        existing = read(root/"existing/results.json")
        require(rules==read(root/"rules.json") and existing["safety"] and
                existing["rules"]==digest(root/"rules.json") and
                not {v["source"] for v in existing["programmes"].values()} &
                {v["source"] for v in report["programmes"].values()}, "changed rules or reused source")
    current = tracked.tickets(base/"after.csv")
    before = tracked.tickets(base/"before.csv")
    require(queue.compare(before,current)==report["efficiency"], "changed workloads")
    timeline = table(base/"evidence.csv")
    by_pts = {(r["programme"],r["shot"],int(r["pts"])):r for r in timeline}
    require(len(by_pts)==len(timeline) and tracked.keys(current)==
            {k for k,r in by_pts.items() if int(r["queued"])}, "changed previous review")
    scope,alerts = selected(base)
    require(scope.keys()=={address(t) for t in current if t["ring_question"]=="threshold"},
            "changed threshold selection")
    labels = table(root/"control/labels.csv")
    cases,raw,detail,checks,old,round_one = {},[],[],[],[],[]
    for job,w in audit.jobs(args.job,arm):
        n = w["scope"]["programme_id"]
        step = w["step"]
        require(digest(w["source"])==w["source_sha256"], "changed original media")
        history_rows = labels if n==history else []
        a,b,shots,trials,source = decisions.replay(w,job,original,history_rows,config["challenges"])
        require(all(report["programmes"][n][k]==source[k] for k in ("field","camera","source","held_out")),
                "changed scene or camera")
        old.extend(a)
        round_one.extend(b)
        checks.extend(trials)
        guards = {(c["shot"],t) for c in trials for t in queue.span(c,step)}
        guards.update((r["shot"],int(r["pts"])) for r in history_rows if r["positive"]=="True")
        for k,events in shots.items():
            for t,state in events.items():
                saved = by_pts[n,k,t]
                require(saved["previous"]==state["decision"] and int(saved["guard"])==int((k,t) in guards),
                        "changed exposure evidence")
            todo = [key for key in scope if key[:2]==(n,k)]
            if not todo:
                continue
            entries = [z for key in todo for z in alerts[key]]
            records,results = examine(w,(n,k),base/n/k,original,reread,source,report,entries)
            raw.extend(records)
            detail.extend(results)
            protected = {t for shot,t in guards if shot==k}
            for key in todo:
                items = [x for x in results if ref_key(x)==key]
                keep = locked(scope[key], items, events, protected)
                cases[key] = classify(scope[key], items, keep)
        require(audit.verify(w)==source, "changed inputs during replay")
        print(n,Counter(r["counter"] for r in cases.values() if r["programme"]==n),flush=True)
    decisions.existing_rows(old,base/"before.csv")
    decisions.existing_rows(round_one, original/"after.csv")
    require(cases.keys()==scope.keys() and len(raw)==sum(int(r["requested"]) for r in detail),
            "unprocessed exposure")
    after,withdrawn = update(current, by_pts, cases)
    seen = tracked.keys(after)
    for trial in checks:
        trial["review_frames"] = sum((trial["programme"],trial["shot"],t) in seen for t in queue.span(trial,step))
    require(checks==report["checks"], "changed challenge coverage")
    programmes = {}
    for n,prior in report["programmes"].items():
        def take(rows):
            return [r for r in rows if r["programme"]==n]
        programmes[n] = dict(prior, previous_verdicts=prior["verdicts"],
                             verdicts=dict(Counter(r["verdict"] for r in take(timeline))),
                             counter_actions=dict(Counter(r["counter"] for r in take(cases.values()))),
                             efficiency=queue.compare(take(before),take(after)))
    tables = dict(before=before, after=after, evidence=timeline, challenges=checks,
                  counter_cases=list(cases.values()), counter_alarms=detail,
                  readings=raw, withdrawn=withdrawn)
    stats = {}
    if arm=="existing":
        decisions.existing_rows(labels, reread/"history.csv")
        probes = controls(spec,parent,labels)
        tables["controls"] = probes
        for positive,name in (("True","positive"),("False","normal")):
            part = [r for r in probes if r["positive"]==positive]
            stats[name] = dict(total=len(part), quiet_columns=sum(r["profile"]=="quiet" for r in part),
                               eligible=sum(r["preconditions"] for r in part))
    require(stamp==digest(base/"results.json") and rules==policy(parent,root), "rules changed in flight")
    work.mkdir(exist_ok=True,parents=True)
    queue.freeze(root,rules)
    files = {}
    for name,data in tables.items():
        file = work/(name+".csv")
        csv_file(file, data, list(current[0]) if name=="withdrawn" and current else None)
        files[file.name] = digest(file)
    result = dict(parent_name=args.parent,parent=stamp,rules=digest(root/"rules.json"),outputs=files,
                  programmes=programmes, checks=checks, historical=control["totals"], control=stats,
                  cases=dict(Counter(r["counter"] for r in cases.values())),
                  alarms=dict(Counter(r["counter"] for r in detail)), exposures=len(raw),
                  efficiency=queue.compare(before,after), incremental=queue.compare(current,after),
                  previous=report["efficiency"], safety=True)
    save_json(work/"results.json",result)
    print(arm,result["cases"],result["control"],result["efficiency"])
    return 0
