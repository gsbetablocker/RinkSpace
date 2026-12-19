"""Independent replay of a print-driven PTZ candidate against the frozen input."""
from __future__ import annotations

from collections import defaultdict, Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import (ptz_print_groups as ink, ptz_visual_check as visual, ptz_pixels as pixels,
               ptz_replay as replay, ptz_ring_check as ring, ptz_ice as ice)
from .ptz_inputs import require, digest, read
from .ptz_report import csv_file
from ..session import ptz_print_repair as fit, ptz_candidate as policy
from ..session.ptz_experiment import save_arrays
from ..session.ptz_local_zoom import station_replay
from ..session.ptz_resection import lens_domain


def ranges(used, gap=1):
    ids = np.flatnonzero(used)
    if len(ids):
        for block in np.split(ids, np.flatnonzero(np.diff(ids)>gap)+1):
            yield int(block[0]), int(block[-1])


def local_camera(cam, lo, hi):
    return replace(cam, pts=cam.pts[lo:hi+1], time=cam.time[lo:hi+1])


def picture(w, k, f, cam, active):
    """Read all non-ink checks again on both sides, even if the new ink is perfect."""
    found = {}
    def add(reason, name, values, limit):
        for j in np.flatnonzero(np.isfinite(values)):
            found[reason, name, int(view.pts[j])] = (float(values[j]), limit)

    cfg = visual.policy(w)
    for lo,hi in ranges(active, 6):
        view = local_camera(cam, lo, hi)
        q, rail = visual.source_scan(w, k, f, view, cfg)
        n = len(view.pts)
        bars = visual.rails_by_frame(rail, n)
        for side in ("top","bottom"):
            add("rail_offset",side,bars[side],4.)
        for name,branch,_,bias,relative in visual.ice_by_frame(q,bars["top"],{})[-1]:
            add("ice_offset",name+"/"+branch,bias,4.)
            add("ice_vs_blue",name+"/"+branch,relative,4.)
        if "bands" in q:
            for name,dx in ring.contour_signals(q["bands"],q["band_labels"],n).items():
                add("ring_contour",name,dx,8.)
            for i,p,left,right,*_ in q["tip_pairs"]:
                found["ring_tips",q["band_labels"][int(p)],int(view.pts[int(i)])] = (float(left+right)*.5,8.)
        if int(q.get("stripes",0)) == 2 and len(q["flags"]):
            empty = dict(family=np.empty(0,int),frame=np.empty(0,int),uv=np.empty((0,2)))
            bands, decision = ice.select_columns(q,empty)
            if bands is not None:
                pairs = ice.stripe_pairs(bands,decision,n)
                if len(pairs):
                    s,t = pairs.T
                    error = bands["y"]-q["y"][bands["index"],0]
                    _,gap = visual.gr.grouped(bands["frame"][s],error[s]-error[t],n)
                    add("stripe_spacing","/".join(q["labels"][:2]),gap,4.)
    return found


def measure_words(w, k, cam, baseline, active):
    # Recompute the entry/exit handoff and the first exposure after motion.
    # Both the six-frame qualification horizon and the preceding frame matter.
    affected = active.copy()
    affected[1:] |= active[:-1]
    blocks = [baseline[~affected[baseline["frame"]]]]
    for lo,hi in ranges(affected,18):
        start = max(0,lo-8)
        reading = ink.scan(w,k,local_camera(cam,start,hi+7))
        reading = reading[reading["status"]=="ok"]
        reading["frame"] += start
        blocks.append(reading[(reading["frame"]>=lo)&(reading["frame"]<=hi)&affected[reading["frame"]]])
    combined = np.concatenate(blocks)
    return combined[np.argsort(combined["frame"],kind="stable")]


def other_signals(w, k, f, c, a, s, state):
    r = replay.motion(w,k,c,f)
    pose = pixels.model_samples(c,f)
    require(not pose["invalid"].any(), "invalid row-time projection")
    found = {}
    def add(h,m,x,lim):
        for i in np.flatnonzero(np.isfinite(x)):
            found[h,m,int(c.pts[i])] = (float(x[i]),lim)

    add("flow","",np.where(r["flow_n"]>=8,r["flow_median"],np.nan),1.5)
    add("drift","",np.fmax.reduce(np.linalg.norm(r["slow_drift"],axis=2),axis=1),1.)
    for i,sec in np.argwhere(np.isfinite(r["reversal_delta"])):
        name = ("left","middle","right")[sec//2]+"."+"xy"[sec%2]
        v = float(r["reversal_delta"][i,sec]) if r["reversal_alarm"][i,sec] else 0.
        found["reversal",name,int(c.pts[i])] = (v,.9)
    add("bend","",pose["midpoint_px"],2.)
    regions = ink.regions(f,a,s)
    for t in regions:
        for axis in ("dx","dy"):
            v = t[axis]
            if np.isfinite(v):
                found["stroke",str(t["label"])+"/"+str(t["zone"])+"/"+axis,int(c.pts[t["frame"]])] = (float(v),5.)
    # The order of zone support stays unchanged because the measured uv is fixed.
    groups = defaultdict(list)
    for t in regions:
        groups["strokes",t["label"],"",str(t["zone"])].append(t)
    look = max(1,round(.2*w["tb"][1]/w["step"]/w["tb"][0]))
    for row in ink.alarms(k,c.pts,w["step"],w["print_groups"],groups,look):
        if row["signal"].startswith("change_"):
            for t in range(int(row["first_pts"]),int(row["last_pts"])+1,w["step"]):
                found["stroke_jump","/".join([row["label"],row["part"],row["signal"]]),t] = (
                    float(row["peak"]),w["print_groups"]["jump_px"])
    ids = np.argsort(a["frame"],kind="stable")
    groups = np.split(ids, np.searchsorted(a["frame"][ids],np.arange(1,len(c.pts))))
    add("row_p95","",np.array([np.percentile(abs(s["err"][u]),95) if len(u) else np.nan for u in groups]),8.)
    found.update({("aux_"+h,m,t):x for (h,m,t),x in
                  policy.replay_supplement(w,f,c,state["supplement"]).items()})
    return found,r,pose


def risks(old,new):
    for addr,(v,lim) in old.items():
        h,m,t = addr
        if addr not in new:
            if h!="stroke_jump":
                yield "lost_"+h,m,t
            continue
        x = new[addr][0]
        if abs(v)<lim<=abs(x):
            yield "new_"+h,m,t
        elif abs(x)>=lim and abs(x)>abs(v)+(.25 if h in ("flow","reversal","drift","bend") else 1.):
            yield "worse_"+h,m,t
    for (h,m,t),(x,lim) in new.items():
        if (h,m,t) not in old and abs(x)>=lim:
            yield "extra_"+h,m,t


def print_changes(prior,current):
    gains, problems = [], []
    for addr in sorted(set(prior)|set(current)):
        name,t,origin = addr
        old = prior.get(addr)
        new = current.get(addr)
        if not new:
            problems.append(("lost_ink",name,t))
        elif not old:
            if abs(new[0]) > new[1]:
                problems.append(("extra_ink",name,t))
        else:
            x,lim = old
            y = new[0]
            if abs(x)<=lim<abs(y) or (origin<0 and abs(x)<4.<=abs(y)):
                problems.append(("new_ink",name,t))
            if abs(x)>lim and abs(y)>abs(x)+.25:
                problems.append(("worse_ink",name,t))
            if abs(x)>lim and abs(y)<lim:
                gains.append(addr)
    return gains,problems


def guard(w,k,f,a,c,old,new,state):
    v,cur,pose = other_signals(w,k,f,c,a,new,state)
    before,r0,p0 = state["values"]
    bad = list(risks(before,v))
    for j in np.flatnonzero(r0["flow_valid"] & ~cur["flow_valid"]):
        bad.append(("lost_flow","",int(c.pts[r0["flow_frame"][j]])))
    if len(c.rig) in (43,57):
        def margin(p):
            return lens_domain(c.rig,np.exp(p["ptz"][:,:,2]).ravel())[0].reshape(-1,4)
        for i in np.flatnonzero(((margin(p0)>=.35)&(margin(pose)<.35)).any(1)):
            bad.append(("lens","",int(c.pts[i])))
    for i in np.unique(a["frame"][(abs(old["err"])<4.)&(abs(new["err"])>=4.)]):
        bad.append(("observation","",int(c.pts[i])))
    for i in policy.guard_frames(state,c,f):
        if i not in state["prior_failed"]:
            bad.append(("upstream","",int(c.pts[i])))
    return bad,v

def select(pts, active, gains, bad, horizon):
    """Retain or undo a connected control span as a unit, including both ends of a jump."""
    use = np.zeros(len(active),bool)
    spans = []
    for lo,hi in ranges(active,2*horizon+1):
        left,right = int(pts[max(0,lo-horizon)]),int(pts[min(len(pts)-1,hi+horizon)])
        fixed = sum(left<=t<=right for _,t,_ in gains)
        rejects = Counter(h for h,_,t in bad if left<=t<=right)
        spans.append(dict(first=int(pts[lo]),last=int(pts[hi]),fixed=fixed,blocked=dict(rejects)))
        if fixed and not rejects:
            use[lo:hi+1] = True
    return use,spans


def validate(w,k,item,f,a,c,base,words,dest):
    from .ptz_batch import raw_values
    root = w["out"]/"automatic"
    state = raw_values(root,k,item["selected"],item["final"],w["print_groups"]["alarm_px"],restore=True)
    # Witnesses refer to pre-retry material, never to human answers.
    source = read(root/(k+".json"))
    policy.restore(w,k,f,c,state,source)
    state["prior_failed"] = set(policy.guard_frames(state,c,f))
    state["values"] = other_signals(w,k,f,c,a,base,state)
    p = replay.arrays(dest/"step.npz")
    active = p["active"]
    before = fit.addresses(w,words,c.pts)
    altered = replace(c,ctrl=c.ctrl+p["step"])
    new = station_replay(f,a,altered,base["station"])
    require(np.allclose(new["duv"][~active[a["frame"]]],base["duv"][~active[a["frame"]]],rtol=0,atol=1.e-7),
            "unsupported change outside active region")
    bad,_ = guard(w,k,f,a,altered,base,new,state)
    trial = measure_words(w,k,altered,words,active)
    after = fit.addresses(w,trial,c.pts)
    gains,ink_risk = print_changes(before,after)
    bad += ink_risk
    horizon = max(12, round(.2*w["tb"][1]/w["step"]/w["tb"][0])+2)
    use,_ = select(c.pts,active,gains,bad,horizon)
    direct_old,direct_new = {},{}
    if use.any():
        direct_old = picture(w,k,f,c,use)
        direct_new = picture(w,k,f,altered,use)
        bad.extend(risks(direct_old,direct_new))
    use,spans = select(c.pts,active,gains,bad,horizon)
    result = dict(status="blocked",spans=spans,proposed=len(gains),risks=dict(Counter(h for h,_,_ in bad)),
                  direct=len(direct_old),recovered=0)
    save_arrays(dest/"trial_words.npz",words=trial,pts=c.pts)
    if bad:
        csv_file(dest/"risks.csv",[dict(reason=h,material=m,pts=t) for h,m,t in bad])
    if direct_old:
        csv_file(dest/"pixels.csv",[dict(reason=h,material=m,pts=t,before=val[0],limit=val[1],
                    after=direct_new.get((h,m,t),(None,))[0]) for (h,m,t),val in direct_old.items()])
    if not use.any():
        return result
    indices = np.clip(np.rint((c.first+c.dt*np.arange(len(c.ctrl))-c.time[0])/
                              (c.time[1]-c.time[0])).astype(int),0,len(use)-1)
    selected = replace(c,ctrl=c.ctrl+use[indices,None]*p["step"])
    check = station_replay(f,a,selected,base["station"])
    take = use[a["frame"]]
    require(np.allclose(check["duv"],np.where(take[:,None],new["duv"],base["duv"]),atol=1.e-7,rtol=0.),
            "joined candidate changed the left or right shoulder")
    # The complete assembled shot is evaluated again. Never accept a partial alarm by omission.
    problems,_ = guard(w,k,f,a,selected,base,check,state)
    final = measure_words(w,k,selected,words,use)
    recovered,issues = print_changes(before,fit.addresses(w,final,c.pts))
    problems.extend(issues)
    if problems or not recovered:
        result.update(join_failed=dict(Counter(h for h,_,_ in problems)))
        return result
    delta = selected.ctrl-c.ctrl
    values = dict(base,**check,ctrl=selected.ctrl,print_update=delta,refit_pts=c.pts[use],
                  adjusted_indices=np.flatnonzero(np.any(delta!=0,axis=1)),parent_camera=item["final"]["camera"])
    save_arrays(dest/"candidate.npz",**values)
    save_arrays(dest/"words.npz",pts=c.pts,words=final)
    result.update(status="candidate",recovered=len(recovered),active=int(use.sum()),
                  camera=digest(dest/"candidate.npz"),words=digest(dest/"words.npz"))
    return result


def contours(f,w,materials):
    """Use physical vertices, including the named cut of a partly visible word."""
    from . import ptz_verification as check
    names = check.named_templates(f,w,[dict(material=m,reason="print") for m in materials])
    lookup = {key:(v[0],v[2],0.) for key,v in names.items()}
    requested = {m.rsplit("/",1)[0] for m in materials}
    templates, xyz = ink.templates(f,w["print_groups"])
    for tag,light,word,units in templates:
        for key in ("tail","last"):
            if key not in word:
                continue
            piece = word[key]
            name = "/".join([tag,word["name"],piece["name"]])
            if name in requested and name not in lookup:
                polys = [xyz[loop[3]] for loop in units[piece["unit"]]]
                lookup[name] = ((np.vstack(polys),np.cumsum(list(map(len,polys)))[:-1]),
                                light,float(np.mean(piece["cuts"])))
    require(requested <= lookup.keys(),"unknown stationary ink")
    return lookup


def clip_left(polygon,left):
    """Clip in the same image coordinate as the partial-word source measurement."""
    terms = []
    for a,b in zip(np.roll(polygon,1,axis=0),polygon):
        if (a[0]<left) != (b[0]<left):
            terms.append(a+(b-a)*((left-a[0])/(b[0]-a[0])))
        if b[0]>=left:
            terms.append(b)
    return np.asarray(terms)


def independent(w, f, c, addresses):
    """Read signed gradients at both ends and check temporal shifts directly on the pictures."""
    from . import ptz_review_shapes as shapes
    from .ptz_review_decisions import register
    from .ptz_inputs import frames
    if not addresses:
        return {}
    dictionary = contours(f,w,[a[0] for a in addresses])
    boxes, clock = pixels.people(w,c.pts)
    require(np.array_equal(clock,c.pts),"changed person masks")
    hud = list((visual.policy(w) or w)["hud"])
    todo,ends,keep = defaultdict(set),defaultdict(list),{}
    for name,t,ref in addresses:
        label = name.rsplit("/",1)[0]
        todo[t].add(label)
        ends[t].append((name,t,ref))
        if ref >= 0:
            todo[ref].add(label)
            keep[ref,label] = max(keep.get((ref,label),0),t)
    need = np.isin(clock,list(todo))
    require(int(need.sum())==len(todo),"off-clock ink")
    prior,measured,readings = {},{},{}
    for lo,hi in ranges(need,42):
        for j,planes,gate in frames(w,clock[lo:hi+1]):
            i = lo+j
            t = int(clock[i])
            if t not in todo:
                continue
            prior = {k:v for k,v in prior.items() if keep[k]>=t}
            hide = hud+boxes[i]+([gate["xy_bounds"]] if gate else [])
            current = {}
            for label in todo[t]:
                (xyz,split),light,cut = dictionary[label]
                p = c.project(f.core,np.full(len(xyz),i),xyz)
                if p["status"].any() or not boxes[i]:
                    continue
                uv = p["uv"]
                loops = np.split(uv,split)
                if cut:
                    left = uv[:,0].min()+cut*np.ptp(uv[:,0])
                    loops = [a for a in (clip_left(poly,left) for poly in loops) if len(a)>=3]
                raw = shapes.artwork(loops,planes[0],hide)
                if raw.get("polarity_conflict"):
                    raw = {}
                # Cut edges must not supply artificial evidence for motion blur.
                if not cut:
                    raw.update(shapes.ink_edges(loops,planes[0],hide,light))
                measured[t,label] = raw
                if not cut:
                    current[label] = (planes[0],uv,hide)
                    if (t,label) in keep:
                        prior[t,label] = (planes[0].copy(),uv,hide)
            for addr in ends[t]:
                name,_,start = addr
                label,axis = name.rsplit("/",1)
                sample = {}
                for prefix,reader in (("","split"),("b","blur")):
                    keys = [prefix+axis[-1]+str(g) for g in (0,1)]
                    endpoints = [measured.get((stamp,label),{}) for stamp in
                                 ([start,t] if start>=0 else [t])]
                    if all(all(key in part for key in keys) for part in endpoints):
                        sample[reader] = [float(endpoints[-1][h]-(endpoints[0][h] if start>=0 else 0.))
                                          for h in keys]
                if (start,label) in prior and label in current:
                    a,b = prior[start,label],current[label]
                    left,right = register(a,b),register(b,a)
                    if left and right and np.linalg.norm(np.add(left[:2],right[:2]))<=.55:
                        dim = "xy".index(axis[-1])
                        sample["photo"] = [float(left[dim]),-float(right[dim])]
                readings[addr] = sample
    return readings


def supported(before,after,limit,original):
    """Require a comparable pair, a real gain and no independent contradiction."""
    common = before.keys() & after.keys()
    if not common or any(abs(x)>=limit for pair in after.values() for x in pair):
        return False
    for h in common:
        a,b = before[h],after[h]
        if (np.sign(original)*min(a,key=abs)>0 and max(a)-min(a)<=1. and max(b)-min(b)<=1.
                and min(abs(x) for x in a)>=limit
                and max(abs(x) for x in b)<limit
                and all(abs(x)-abs(y)>=.25 for x,y in zip(a,b))):
            return True
    return False


def windows(w,k,word_rows,pts):
    grouped = defaultdict(list)
    for v in word_rows:
        grouped["template",v["label"],v["word"],v["part"]].append(v)
    look = max(1,round(.2*w["tb"][1]/w["step"]/w["tb"][0]))
    result = ink.alarms(k,pts,w["step"],w["print_groups"],grouped,look)
    for row in result:
        row["material"] = "/".join(row[h] for h in ("label","word","part","signal"))
    return result


def accepted_window(records):
    """Each tick needs two aligned post-fit checks. One threshold hit suffices for a print alarm."""
    return (bool(records) and all(r["primary_clear"] and r["second_clear"] for r in records)
            and any(r["confirmed"] for r in records))


def transitions(old, new, independent_old, independent_new):
    points = {}
    for addr,(value,limit) in old.items():
        if abs(value)<=limit:
            continue
        name,t,previous = addr
        after = new[addr][0]
        a,b = independent_old[addr],independent_new[addr]
        paired = a.keys() & b.keys()
        clear = (any(max(b[r])-min(b[r])<=1. for r in paired)
                 and all(abs(x)<limit for pair in b.values() for x in pair))
        row = dict(material=name,pts=t,origin_pts=previous,before=value,after=after,limit=limit,
                   primary_clear=abs(after)<limit,second_clear=clear,confirmed=supported(a,b,limit,value))
        for side,reads in (("before",a),("after",b)):
            for method,values in reads.items():
                for j,v in enumerate(values):
                    row[side+"_"+method+str(j)] = v
        points[name,t] = row
    return points


def audit_option(w,k,f,c,a,base,words,original,alerts,independent_old,folder,guarded):
    from .ptz_comparison import replace_camera
    info = read(folder/"validate.json")
    file = folder/"candidate.npz"
    require(digest(file)==info["camera"] and digest(folder/"words.npz")==info["words"],"changed candidate")
    selected = replace_camera(file)
    x = replay.arrays(file)
    require(str(x["parent_camera"])==info["signature"]["camera"] and
            np.array_equal(c.pts,selected.pts) and np.array_equal(c.time,selected.time)
            and np.array_equal(c.rig,selected.rig) and c.first==selected.first and c.dt==selected.dt
            and np.array_equal(x["station"],base["station"]), "uncontrolled camera changes")
    if set(map(int,x["refit_pts"])) & guarded:
        return None,"historical_guard"
    replay.reproject(f,a,selected,x)
    old,updated = np.abs(base["err"]),np.abs(x["err"])
    if np.any((old<4.) & (updated>=4.)):
        return None,"new_crossing"
    if fit.auto.material_guard(a,base["err"],x["err"],c.pts):
        return None,"material_guard"
    m = pixels.model_samples(selected,f)
    require(not m["invalid"].any(),"invalid candidate camera")
    times = (c.time[:-1,None]+np.diff(c.time)[:,None]*np.array([.25,.5,.75])).ravel()
    p,q = (cam.pose(f.core,times) for cam in (c,selected))
    require(not p["status"].any() and not q["status"].any(), "intermediate projection")
    shift = np.c_[(q["pan"]-p["pan"])*p["fx"],(q["tilt"]-p["tilt"])*p["fy"],
                  (q["log_f"]-p["log_f"])*960.]
    # Reread the whole shot, including the two shoulders of every transition.
    scanned = ink.scan(w,k,selected)
    following = scanned[scanned["status"]=="ok"]
    current = fit.addresses(w,following,c.pts)
    gain, harm = print_changes(original,current)
    if harm or not gain:
        return None,"full_ink"
    delta = set(int(t) for t in x["refit_pts"])
    required = [addr for addr in independent_old if addr[1] in delta or addr[2] in delta]
    check = dict(independent_old)
    check.update(independent(w,f,selected,required))
    for addr in required:
        limit = original[addr][1]
        for method,values in independent_old[addr].items():
            if max(abs(v) for v in values)<limit:
                follow = check[addr].get(method)
                if follow is None or max(abs(v) for v in follow)>=limit:
                    return None,"secondary_regression"
    result = transitions(original,current,independent_old,check)
    complete = 0
    for v in alerts:
        span = [result[v["material"],t] for t in range(v["first_pts"],v["last_pts"]+1,w["step"])]
        complete += accepted_window(span)
    metrics = dict(recovered=len(gain),confirmed=int(complete),camera=digest(file),
                   changed=len(delta),interval_peak=float(np.linalg.norm(shift,axis=1).max(initial=0.)),
                   improved_rows=int(np.sum((old>=4.)&(updated<4.))),
                   rms_before=float(np.sqrt(np.mean(old**2))),rms_after=float(np.sqrt(np.mean(updated**2))),
                   alarms_after=len(windows(w,k,following,c.pts)))
    return (metrics,result),"ok"


def compare_one(w,k,item,ref,options,out,guarded):
    import cv2
    from .ptz_audit import save_json
    cv2.setNumThreads(1)
    n = w["scope"]["programme_id"]
    meta = read(options[0]/n/k/"solve.json")
    f = fit.audit.field(w)
    f.core.motion_projection_threads=1
    a,base,c,words = fit.frozen(w,k,item,ref,options[0])
    require(meta["signature"]["camera"]==item["final"]["camera"] and
            meta["signature"]["ledger"]==item["final"]["ledger"] and
            meta["signature"]["raw"]==str(base["data_sha256"]) and
            meta["signature"]["mask"]==digest(w["mask"]),"unbound snapshot")
    original = fit.addresses(w,words,c.pts)
    alarms = windows(w,k,words,c.pts)
    ticks = [key for key,(x,limit) in original.items() if abs(x)>limit]
    require(len(ticks)==sum(int(v["count"])for v in alarms),"alarm accounting")
    previous = independent(w,f,c,ticks)
    points = transitions(original,original,previous,previous)
    trials,chosen,rank = {},None,(0,0)
    for option in options:
        folder = option/n/k
        info = read(folder/"validate.json")
        require(info["signature"]==meta["signature"],"unmatched experiment")
        if info["status"]!="candidate":
            trials[option.name]=info["status"]
            continue
        outcome,decision = audit_option(w,k,f,c,a,base,words,original,alarms,previous,folder,guarded)
        trials[option.name]=decision
        if outcome is not None:
            metrics,result = outcome
            score = metrics["confirmed"],metrics["recovered"]
            if score>rank:
                rank,points,chosen = score,result,option.name
                meta.update(metrics)
    if chosen is None:
        meta.update(recovered=0,confirmed=0,camera=meta["signature"]["camera"],
                    alarms_after=len(alarms),changed=0,improved_rows=0,interval_peak=0.)
    summary = dict(programme=n,shot=k,option=chosen or "baseline",trials=trials,
                   alarm_windows=len(alarms),guarded=len(guarded),**meta)
    physical = []
    for v in alarms:
        span = [points[v["material"],t] for t in range(v["first_pts"],v["last_pts"]+1,w["step"])]
        physical.append(dict(programme=n,shot=k,material=v["material"],first_pts=int(v["first_pts"]),
                             last_pts=int(v["last_pts"]),peak_pts=int(v["peak_pts"]),count=len(span),
                             before=max(abs(s["before"])for s in span),after=max(abs(s["after"])for s in span),
                             primary=all(s["primary_clear"] for s in span),verified=accepted_window(span)))
    if chosen is None:
        require(not any(r["verified"] for r in physical),"spurious cure")
    save_json(out/n/(k+".json"),dict(summary=summary,alarms=physical,points=list(points.values())))
    return n,k,summary["option"],summary["recovered"],summary["confirmed"]


def compare(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from .ptz_acceptance import table
    root = fit.audit.root(args.job,args.output)
    parent = fit.audit.root(args.job,args.parent)
    options = [root]
    if args.alternative:
        options.append(fit.audit.root(args.job,args.alternative))
    require(parent not in options and args.workers>0,"separate audited work directory")
    out = root/"comparison"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for arm in ("existing","fresh"):
            report = read(parent/arm/"results.json")
            require(report["safety"] and digest(parent/arm/"evidence.csv")==report["outputs"]["evidence.csv"],
                    "invalid comparison")
            exclusions = defaultdict(set)
            for row in table(parent/arm/"evidence.csv"):
                if int(row["guard"]):
                    exclusions[row["programme"],row["shot"]].add(int(row["pts"]))
            for _,w in fit.audit.jobs(args.job,arm):
                n = w["scope"]["programme_id"]
                (out/n).mkdir(exist_ok=True,parents=True)
                ref = report["programmes"][n]
                current = read(w["out"]/"automatic/summary.json")
                require(current["camera"]["sha256"]==ref["camera"],"changed frozen version")
                for k,item in current["shots"].items():
                    pending.append(pool.submit(compare_one,w,k,item,ref,options,out,exclusions[n,k]))
        for task in as_completed(pending):
            print(*task.result(),flush=True)
    return 0
