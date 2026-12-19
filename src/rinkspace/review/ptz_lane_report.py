"""Whole-shot, fixed-population replay and inspectable source evidence for long-line alerts."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import ptz_arc_report as arc, ptz_junction_report as junction
from .ptz_audit import save_json
from .ptz_geometry import residuals
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require
from .ptz_lanes import H, START
from .ptz_profiles import valid
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, grouped, source_time


def remote(shot,a,z,cams,groups):
    """Compare other native readings, removing overlaps between neighbouring windows."""
    chosen = z["action"] == "replace"
    j,h,k = np.nonzero(z["valid"] & (chosen[:,None] & z["trace"])[:,:,None])
    if not len(j):
        return
    step = k+START
    station = a["grid"][j,step]
    uv = a["base"][j,h,step]+a["normal"][j,h,step]*z["remote"][j,h,k,None]
    frame, path = a["times"][j,h],a["rival"][j]
    rows,times = np.nonzero(chosen[:,None] & z["trace"])
    pos = np.c_[a["times"][rows,times]*1.e4,a["base"][rows,times,0]]
    far = cKDTree(pos).query(np.c_[frame*1.e4,uv])[0]>=36.
    recent = {}
    picks = []
    for ix in np.flatnonzero(far):
        # Exposure and carrier identify the cluster. Compare only against retained neighbours.
        if not any(np.linalg.norm(uv[r]-uv[ix])<6.
                   for r in recent.setdefault((frame[ix],path[ix]),[])):
            recent[frame[ix],path[ix]].append(ix)
            picks.append(ix)
    ii = np.asarray(picks,int)
    if len(ii):
        v = dict(uv=uv[ii],path=path[ii],station=station[ii],frame=frame[ii],row=ii,
                 keep=np.ones(len(ii),bool),fixed=np.zeros(len(ii),bool),radius=np.full(len(ii),np.inf))
        values = np.stack([residuals(shot.f,v,c,init=v["station"])["err"] for c in cams],1)
        require(np.isfinite(values).all(), "lost remote sample")
        groups["remote"].append(values)


def ledger(common,w,shot,a,z,e,u,old,r,q,tables,groups):
    ix = a["index"]
    action = z["action"]
    selected = action=="replace"
    orig = np.c_[r["anchor_err"][ix,0],old["anchor_err"][ix,3:5],r["anchor_err"][ix,3:5]]
    raw = arc.raw_errors(a["uv"],e["uv"][ix],e["normal"][ix],orig)
    current = raw.copy()
    current[selected] = q["anchor_err"][ix[selected]]
    require(np.array_equal(e["row"][ix],a["row"]) and np.array_equal(a["pts"],e["pts"][a["frame"]])
            and np.allclose(a["error"],orig[:,[0,2]]) and np.isfinite(current).all(), "ledger mismatch")
    for key,sel in (("target",np.ones(len(ix),bool)),("changed",selected),("soft",action=="soft"),
                    ("kept",action=="keep"),("distinct",selected & ~z["duplicate"])):
        groups[key+"_old"].append(raw[sel])
        groups[key+"_new"].append(current[sel])
    rows = []
    for j,k in enumerate(a["ids"]):
        stamp,p,rival = (int(a[name][j]) for name in ("pts","pid","rival"))
        header = dict(common,pts=stamp,row=int(a["row"][j]),pid=p)
        marks = []
        for h,i in enumerate(a["times"][j]):
            if i<0:
                marks.append("/")
                continue
            code = "T" if z["trace"][j,h] else "L" if z["local"][j,h] else "." if a["safe"][j,h,0] else "X"
            marks.append(code)
            tables["trace"].append(dict(header,sample_pts=int(a["clock"][i]),delta=h-H,state=code,
                centre=finite(z["centre"][j,h]),width=finite(z["width"][j,h]),contrast=finite(z["contrast"][j,h]),
                tint=finite(z["colour"][j,h]),old_read=int(z["old_read"][j,h]),remote=int(z["count"][j,h]),
                old_rms=finite(z["old_rms"][j,h]),rms=finite(z["rms"][j,h]),
                extrapolation=finite(z["extrapolation"][j,h]),left=finite(z["ends"][j,h,0]),
                right=finite(z["ends"][j,h,1]),widening=finite(z["widening"][j,h]),
                separation=finite(z["separation"][j,h])))
        if action[j]!="keep":
            require(k>=0 and z["eligible"][j] and not z["null"][j] and marks[H]=="T" and marks.count("T")>=7
                    and u["action"][k]==action[j], "missing evidence for change")
        v = dict(header,time=source_time(stamp,w["tb"]),frame=int(a["frame"][j]),label=shot.names[p],rival=rival,
                 alternative=shot.names[rival] if a["family"][j] not in ("spot","unknown") else "",
                 family=a["family"][j],prior=a["prior_action"][j],prior_reason=a["prior_reason"][j],
                 action=action[j],verdict=z["verdict"][j],locked=int(a["locked"][j]),
                 minus=z["minus"][j],plus=z["plus"][j],veto=int(z["null"][j]),
                 source_packet=int(a["source_packet"][j]),source_row=int(a["source_row"][j]),
                 origin=int(a["origin_row"][j]),material=a["material"][j],admission=a["admission_reason"][j],
                 raw_u=float(a["uv"][j,0]),raw_v=float(a["uv"][j,1]),x_m=finite(a["xy"][j,0]),y_m=finite(a["xy"][j,1]),
                 before_weight=finite(a["scale"][j]),weight=finite(u["scale"][k]) if k>=0 else 1.,
                 duplicate=int(z["duplicate"][j]),timeline="".join(marks),tracked=marks.count("T"),
                 old_nearest=finite(a["old_gap"][j,1]),alt_nearest=finite(a["alt_gap"][j,1]),
                 centre=finite(z["centre"][j,H]),width=finite(z["width"][j,H]),
                 old_rms=finite(z["old_rms"][j,H]),rms=finite(z["rms"][j,H]),
                 input_anchor=finite(orig[j,2]),trial_anchor=finite(q["anchor_err"][ix[j],4]),
                 **{"old_"+key:finite(val) for key,val in zip(arc.ARMS,raw[j])},
                 **{"new_"+key:finite(val) for key,val in zip(arc.ARMS,current[j])})
        rows.append(v)
    tables["rows"].extend(rows)
    return rows


def history(e, old, revised, moved, prior, tables):
    if not prior:
        return
    ids = np.searchsorted(e["row"],[int(v["row"]) for v in prior])
    require(np.array_equal(e["row"][ids],[int(v["row"]) for v in prior])
            and not np.isin(ids,moved).any(),"historical membership")
    delta = revised["anchor_err"][ids,4]-old["anchor_err"][ids,4]
    for v,diff in zip(prior,delta):
        before = float(v["after"])
        after = before+diff
        tables["history"].append(dict(v,before=before,after=finite(after),severe=int(abs(after)>=8.),
                                      earlier=int(v["earlier"])|int(v["changed"]),changed=0))

def evaluate(task,tables,groups,manifest,prior):
    _,current,config,alerts = task
    prev,dest,key,_ = current
    item = prev[0]
    job,_,_,_,back = item
    w,source,*_ = job[0][0]
    tag = key["tag"]
    common = dict(programme=w["programme"],shot=w["shot"])
    if not alerts:
        arc.evaluate(current,dest,tables,groups,manifest)
        tables["history"].extend(dict(v,before=v["after"],earlier=int(v["earlier"])|int(v["changed"]),changed=0)
                                 for v in prior)
        return
    src = arc.control(current)
    before,old = (load_file(src/(k+".npz")) for k in ("change","replay"))
    a,z,u = (load_file(dest/(k+".npz")) for k in ("profiles","links","change"))
    active = bool((z["action"]!="keep").any())
    camera = dest/"limited.npz" if active else Path(key["previous"]["trial"])
    names = ["profiles","links","change"]
    r = old
    if active:
        require(valid(dest,"replay",arc.replay.replay_key(dest,["free","limited"])), "missing replay")
        names.extend(["free","limited","replay"])
        r = load_file(dest/"replay.npz")
    labels = read(source/"paths.json")
    tracks,border = load_file(job[0][1]/"tracks.npz"),load_file(job[1]/"border.npz")
    left,right = arc.replay.guard.tracks(tracks),arc.replay.guard.tracks(border)
    shot,e = arc.read_shot(job[0])
    pts = e["pts"]
    require(all(np.array_equal(e[k],p[k]) for p in (r,old) for k in ("row","pts"))
            and np.array_equal(r["faces"][:,0],old["faces"][:,0]),"different replay population")
    m,revised = arc.prior.observations(e,u,r)
    control = arc.prior.observations(e,before,old)[1] if active else revised
    q = arc.base.aligned(control,revised)
    moved = before["action"]!=u["action"]
    changed = u["index"][moved]
    require(np.array_equal(np.sort(changed),np.sort(a["index"][z["action"]!="keep"]))
            and not u["locked"][moved].any(),"change scope")
    for name in ("locked","target","scale","uv","station","reason"):
        require(np.array_equal(before[name][~moved],u[name][~moved]),"unrelated edit "+name)
    history(e,control,revised,changed,prior,tables)
    work = dict(e,**{k:e[k].copy() for k in ("kind","path","normal","uv")})
    arc.overlay(shot,work,u)
    if active:
        cams = arc.replay.cameras(job,src,shot,read(src/"replay.json")["arms"])[3:5]
        for col,c in enumerate(cams,1):
            arc.base.patch_control(shot,work,u["index"][moved & (u["action"]=="replace")],c,q,col)
        trial = arc.replay.cameras(job,dest,shot,["free","limited"])[3:5]
        remote(shot,a,z,[shot.c,*cams,*trial],groups)
    rows = ledger(common,w,shot,a,z,e,u,old,r,q,tables,groups)
    check = arc.verify(shot,work,u,camera,tracks,border)
    arc.base.collect(groups,e,m,q,r,old,left,right,u,before,labels)
    legacy = list(arc.prior.legacy(w,labels,e,left,right,r,job,back))
    compare = list(arc.prior.paired(w,labels,m,left,right,q,[(2,None),(4,None),(4,0),(4,2),(3,1)]))
    tables["legacy_alerts"].extend(dict(common,**v) for v in legacy)
    for v in compare:
        tables["matched_alerts"].append(dict(common,**v) | {k:arc.NAMES.get(v[k],v[k]) for k in ("candidate","against")})
    repeated = u["index"][u["reason"]=="stripe_duplicate"]
    unique = [v for v in compare if v["candidate"]=="limited" and v["rule"]=="absolute"]
    if len(repeated):
        view = dict(m,kind=m["kind"].copy())
        view["kind"][repeated] = 0
        unique = list(arc.prior.paired(w,labels,view,left,right,q,[(4,None)]))
    tables["distinct_alerts"].extend(dict(common,**v) for v in unique)
    flags = sorted({v["rule"] for v in legacy+compare+unique if v["candidate"]=="limited"})
    clean = (m["kind"]==1) | (m["kind"]==5)
    clean[u["index"][u["disputed"] & (u["action"]!="replace")]] = False
    clean[repeated] = False
    def count(frame):
        return np.bincount(frame,minlength=len(pts))
    horizontal = count(m["frame"][clean & (abs(m["normal"][:,0])>=.85)])+count(left["frame"])+count(right["frame"])
    missing = int((~np.isfinite(q["speed"][:-1,4])).sum())
    state = "blocked" if flags else "incomplete" if missing or not horizontal.all() else "screened"
    episodes = list(arc.windows(pts,legacy))
    alarm = np.zeros(len(pts),bool)
    for v in episodes:
        alarm |= (pts>=v["start"]) & (pts<=v["end"])
        tables["queue"].append(dict(common,**v))
    changes = count(e["frame"][changed])
    support = m["kind"]==1
    med = {name:grouped(m["frame"][support],abs(q["errors"][support,j]),len(pts))[0]
           for j,name in enumerate(arc.ARMS)}
    for i,t in enumerate(pts):
        tables["frames"].append(dict(common,pts=int(t),time=source_time(t,w["tb"]),alarm=int(alarm[i]),
             changes=int(changes[i]),horizontal=int(horizontal[i]),speed=finite(q["speed"][i,4]),
             midpoint=finite(q["midpoint"][i,4]),invalid=int(r["invalid"][i,:,4].sum()),
             **{name:finite(v[i]) for name,v in med.items()}))
    diff = abs(q["errors"][:,4])-abs(q["errors"][:,2])
    drift = []
    for j in np.flatnonzero(abs(diff)>=1.):
        drift.append(dict(common,pts=int(pts[e["frame"][j]]),row=int(e["row"][j]),kind=int(m["kind"][j]),
                          label=labels[m["path"][j]][1],delta=finite(diff[j]),
                          anchor_delta=finite(abs(q["anchor_err"][j,4])-abs(q["anchor_err"][j,2]))))
    if drift:
        unrelated = [v for v in drift if v["row"] not in set(u["row"][moved])]
        if unrelated:
            junction.recheck_drift(current,unrelated)
        tables["drift"].extend(drift)
    tables["shots"].append(dict(common,frames=len(pts),intermediate=len(pts)-1,rows=len(e["row"]),
             edges=len(left["row"]),border=len(right["row"]),windows=len(episodes),alarm_frames=int(alarm.sum()),
             changed=int(moved.sum()),correlated=len(repeated),missing_motion=missing,
             missing_x=int((horizontal==0).sum()),invalid=int(r["invalid"][...,4].sum()),refit=int(active),
             prior=key["previous"]["state"],state=state,flags=" ".join(flags),**check))
    hashes = {k:read(dest/(k+".json"))["sha256"] for k in names}
    manifest[tag] = dict(hashes=hashes,field=w["field"],packet=w["packet_sha256"],source=w["source_sha256"],
              camera=w["camera_sha256"],tb=w["tb"],pts=[int(pts[0]),int(pts[-1])],trial=str(camera),
              trial_sha256=digest(camera),reused=not active,state=state)
    gallery(w,shot,a,z,rows,dest.parents[1],tables)

def panel(frame,shot,a,z,ids):
    """Unmarked original, enhanced native reads, then projected alternatives for inspection."""
    centre = (a["uv"][ids].min(0)+a["uv"][ids].max(0))*.5
    x,y = np.clip(np.rint(centre).astype(int)-[200,96],0,[1520,888])
    raw = frame[y:y+192,x:x+400]
    reads = junction.contrast(raw)
    view = reads.copy()
    def uv(p):
        return tuple(np.rint(p-[x,y]).astype(int))
    def curve(pid,colour):
        key = shot.f.keys[pid]
        xyz = shot.f.at(key,np.linspace(0.,1.,513))[0]
        q = shot.c.project(shot.f.core,np.full(len(xyz),a["frame"][ids[0]]),xyz)
        ix = np.flatnonzero((q["status"]==0)&(abs(q["uv"])<1.e5).all(1))
        for part in np.split(ix,np.where(np.diff(ix)!=1)[0]+1):
            if len(part)>=2:
                cv2.polylines(view,[np.rint(q["uv"][part]-[x,y]).astype(np.int32)],False,colour,1,cv2.LINE_AA)
    curve(a["pid"][ids[0]],(0,144,255))
    for pid in {a["rival"][j] for j in ids if a["family"][j] not in ("spot","unknown")}:
        curve(pid,(255,206,40))
    for j in ids:
        fam = a["family"][j]
        support = z["blue" if fam=="area" else "ring" if fam=="house" else "valid"][j,H]
        if fam=="spot":
            lo,hi = z["ends"][j,H]
            support = (a["grid"][j,START:]>=lo)&(a["grid"][j,START:]<=hi)
            for ix in np.flatnonzero(support)[::max(1,int(support.sum())-1)]:
                cv2.drawMarker(view,uv(a["base"][j,H,START+ix]),(255,206,40),cv2.MARKER_CROSS,10,1)
        elif fam not in ("unknown","other","area"):
            for ix in np.flatnonzero(support):
                v = a["base"][j,H,START+ix]+z["remote"][j,H,ix]*a["normal"][j,H,START+ix]
                cv2.circle(reads,uv(v),1,(255,210,40),-1,cv2.LINE_AA)
        point = uv(a["uv"][j])
        colour = {"replace":(80,250,60),"soft":(20,225,255),"keep":(240,80,215)}[z["action"][j]]
        for target in (view,reads):
            cv2.circle(target,point,5,colour,1,cv2.LINE_AA)
    return np.hstack((raw,reads,view))


def gallery(w,shot,a,z,rows,out,tables):
    wanted = np.isin(a["clock"],a["pts"])
    for i,bgr in arc.pictures(w,a["clock"],wanted):
        for p in np.unique(a["pid"][a["frame"]==i]):
            js = np.flatnonzero((a["frame"]==i)&(a["pid"]==p))
            left = js[np.argsort(a["uv"][js,0])]
            while len(left):
                take = (abs(a["uv"][left]-a["uv"][left[0]])<=[330,72]).all(1)
                ids,left = left[take],left[~take]
                name = f'ice/{len(tables["images"])+1:04d}_{int(a["pts"][ids[0]])}_{p}.png'
                cv2.imencode(".png",panel(bgr,shot,a,z,ids))[1].tofile(out/name)
                for j in ids:
                    rows[j]["image"] = name
                tables["images"].append(dict(programme=w["programme"],shot=w["shot"],pts=int(a["clock"][i]),
                    pid=int(p),image=name,rows=" ".join(str(a["row"][j]) for j in ids)))
    require(all(v.get("image") for v in rows),"missing gallery exposure")

def episodes(targets,rows):
    """Group only successive native frame indices on one path. Never bridge an unobserved time."""
    by = defaultdict(list)
    for v in targets:
        by[(v["programme"],v["shot"],v["pid"])].append(v)
    data = defaultdict(list)
    for v in rows:
        data[(v["programme"],v["shot"],v["pid"],v["pts"])].append(v)
    result = []
    for key,members in sorted(by.items()):
        members.sort(key=lambda v:v["frame"])
        idx = np.array([v["frame"] for v in members])
        require((np.diff(idx)>0).all(), "duplicate frame/path group")
        for ids in np.split(np.arange(len(idx)),np.flatnonzero(np.diff(idx)!=1)+1):
            runs = [members[j] for j in ids]
            episode = len(result)+1
            batch = []
            for v in runs:
                v["episode"] = episode
                for item in data.pop((*key,v["pts"])):
                    item.update(episode=episode,status=v["status"])
                    if abs(item["trial_anchor"])>=8.:
                        batch.append(item)
            unresolved = [v for v in batch if v["weight"]>.05]
            worst = max(unresolved or batch,key=lambda x:abs(x["trial_anchor"]),default=None)
            result.append(dict(episode=episode,programme=key[0],shot=key[1],pid=key[2],label=runs[0]["label"],
                start=runs[0]["pts"],end=runs[-1]["pts"],first=runs[0]["time"],last=runs[-1]["time"],
                exposures=len(ids),alert=sum(v["status"]=="alert" for v in runs),
                residual=sum(v["status"]=="residual" for v in runs),quiet=sum(v["status"]=="quiet" for v in runs),
                severe=len(batch),attenuated=len(batch)-len(unresolved),above_soft_floor=len(unresolved),
                locked=sum(v["locked"] for v in batch),
                regions=" ".join(f"{k}={n}" for k,n in Counter(v["family"] for v in batch).most_common()),
                evidence=sum(v["verdict"] in ("blue_fill","finite_spot","ring_conflict") for v in batch),
                row=worst["row"] if worst else None,pts=worst["pts"] if worst else None,
                image=worst["image"] if worst else "",largest=abs(worst["trial_anchor"]) if worst else None))
    require(not data, "unassigned source points")
    return result


def summaries(tasks,tables,groups):
    src = Path(tasks[0][2]["crossview"])
    initial = read(src/"summary.json")
    before = arc.alarm_keys(read_rows(src/"matched_alerts.csv"),"trial")
    relabel = arc.alarm_keys(tables["matched_alerts"],"previous")
    after = arc.alarm_keys(tables["matched_alerts"],"trial")
    distinct = arc.alarm_keys(tables["distinct_alerts"])
    target = arc.alarm_keys([v for t in tasks for v in t[3]])
    require(len(before)==initial["absolute"]["trial"] and target<=before, "baseline alarms")
    for k in sorted((before^relabel)|(relabel^after)):
        tables["alarm_changes"].append(dict(programme=k[0],shot=k[1],pts=k[2],pid=k[3],evidence=k[4],
              original=int(k in before),relabelled=int(k in relabel),trial=int(k in after),
              state="added" if k in after-before else "dropped" if k in before-after else "intermediate"))
    rows,shots = tables["rows"],tables["shots"]
    def key(v):
        return v["programme"],v["shot"],int(v["pts"]),int(v["pid"]),"supported"
    by_key = defaultdict(list)
    for v in rows:
        by_key[key(v)].append(v)
    require(set(by_key)==target,"incomplete group ledger")
    for t in tasks:
        for seq in t[3]:
            k = key(seq)
            matches = by_key[k]
            pending = [v for v in matches if abs(v["trial_anchor"])>=8.]
            tables["targets"].append(dict(programme=k[0],shot=k[1],pts=k[2],time=matches[0]["time"],
                 pid=k[3],label=seq["label"],frame=matches[0]["frame"],rows=len(matches),original_flagged=int(seq["flagged"]),
                 peak_row=int(seq["row"]),peak=float(seq["peak"]),remaining=len(pending),
                 relabelled=int(k in relabel),trial=int(k in after),changed=sum(v["action"]=="replace" for v in matches),
                 softened=sum(v["action"]=="soft" for v in matches),previous_soft=sum(v["prior"]=="soft" for v in matches),
                 modes=" ".join(sorted({v["family"] for v in matches})),
                 status="alert" if k in after else "residual" if pending else "quiet"))
    tables["episodes"] = episodes(tables["targets"],rows)
    tables["review_queue"] = sorted((v for v in tables["episodes"] if v["severe"] or v["alert"]),
                              key=lambda v:(-v["above_soft_floor"],-v["severe"],v["episode"]))
    tables["pending"] = sorted((v for v in rows if abs(v["trial_anchor"])>=8.),key=lambda v:-abs(v["trial_anchor"]))
    totals = {k:sum(v[k] for v in shots) for k in ("frames","intermediate","rows","edges","border","tips","windows",
              "alarm_frames","invalid","protected","changed","refit","missing_motion","missing_x")}
    require(len(shots)==initial["shots"] and all(totals[k]==initial[k] for k in
            ("frames","intermediate","rows","edges","border","tips","invalid")) and
            totals["changed"]==sum(v["action"]!="keep" for v in rows)
            and len(tables["frames"])==totals["frames"], "incomplete replay")
    selected = {t[1][2]["tag"] for t in tasks if t[3]}
    def subset(tags):
        def included(v):
            return v["programme"]+"/"+v["shot"] in tags
        def count(keys):
            return sum("/".join(k[:2]) in tags for k in keys)
        data = [v for v in rows if included(v)]
        g = [v for v in tables["targets"] if included(v)]
        return dict(inputs=len(data),groups=len(g),absolute=[count(x) for x in (before,relabel,after)],
              action=Counter(v["action"] for v in data),previous=Counter(v["prior"] for v in data),
              locked=sum(v["locked"] for v in data),family=Counter(v["family"] for v in data),
              verdict=Counter(v["verdict"] for v in data),status=Counter(v["status"] for v in g),
              affected=len({(v["programme"],v["shot"],v["pts"]) for v in data if v["action"]!="keep"}),
              duplicate=sum(v["duplicate"] for v in data),null_tests=2*len(data),null_passes=sum(
                 v[k] in ("carrier","finite_spot","blue_fill","ring_conflict") for k in ("minus","plus") for v in data),
              severe_before=sum(v["original_flagged"] for v in g),severe_after=sum(v["remaining"] for v in g))
    focus = set(tasks[0][2]["focus"])
    names = dict(zip(arc.base.ARMS,arc.ARMS))
    metrics = {k:{names.get(label,label):v for label,v in m.items()} for k,m in arc.base.statistics(groups).items()}
    return dict(**totals,shots=len(shots),states=Counter(v["state"] for v in shots),
          min_weight=min(v["min_weight"] for v in shots),max_rise=max(v["max_rise"] for v in shots),
          max_step=max(v["max_step"] for v in shots),
          absolute=dict(previous=len(before),relabelled=len(relabel),trial=len(after),added=len(after-before),
                        dropped=len(before-after),camera_added=len(after-relabel),camera_dropped=len(relabel-after),
                        distinct_difference=len(after^distinct)),historical_severe=sum(int(v["severe"]) for v in tables["history"]),
          regressions=Counter(v["rule"] for v in tables["matched_alerts"] if v["against"]=="previous"),
          sampled=sum(read(t[1][1]/"profiles.json")["exposures"] for t in tasks if t[3]),
          episodes=len(tables["episodes"]),open_episodes=len(tables["review_queue"]),
          attenuated_severe=sum(v["attenuated"] for v in tables["episodes"]),
          all_inputs=subset(selected),focus=subset(focus),transfer=subset(selected-focus),
          by_shot={tag:subset({tag}) for tag in sorted(selected)},metrics=metrics)


def publish(tasks,out):
    cv2.setNumThreads(1)
    (out/"ice").mkdir(exist_ok=True)
    tables,groups,manifest = defaultdict(list),defaultdict(list),{}
    historical = defaultdict(list)
    for row in read_rows(Path(tasks[0][2]["crossview"])/"history.csv"):
        historical[row["programme"]+"/"+row["shot"]].append(row)
    for i,t in enumerate(tasks,1):
        evaluate(t,tables,groups,manifest,historical.pop(t[1][2]["tag"],[]))
        if i%10==0:
            print("replayed",i,flush=True)
    require(not historical and len(manifest)==len(tasks),"missing shots")
    stats = summaries(tasks,tables,groups)
    for key,rows in tables.items():
        csv_file(out/(key+".csv"),rows)
    save_json(out/"summary.json",stats)
    page(out,tables,stats,set(tasks[0][2]["focus"]))
    files = ["summary.json","index.html",*(k+".csv" for k in tables),*(v["image"] for v in tables["images"])]
    save_json(out/"manifest.json",dict(binding=digest(out/"bindings.json"),report_code=digest(Path(__file__)),
              shots=manifest,reports={k:digest(out/k) for k in files}))
    print(stats["all_inputs"],stats["absolute"],flush=True)

def page(out,tables,stats,focus):
    data,alarms = stats["all_inputs"],stats["absolute"]
    body = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>冰道长边的原始取点复核</title>
<style>body{background:#f0f4f6;color:#203345;font:16px/1.55 system-ui;margin:auto;max-width:1230px;padding:15px}
p{margin:7px 0}a{color:#026075}summary{cursor:pointer}details{background:white;padding:12px;border-radius:6px;margin:9px 0}
nav{position:sticky;top:0;background:#e0ebef;padding:9px}select,input{font:inherit;margin:4px;padding:5px}
img{max-width:100%;display:block}section{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font:14px monospace}
td,th{text-align:right;padding:5px;border-bottom:1px solid #dce4e8}b{color:#007659}strong{color:#954509}
</style><h1>冰道长边的原始取点复核</h1>""",
        f'<p>{data["groups"]} 条原报警 · {data["inputs"]} 行 · 复读 {stats["sampled"]} 次曝光。'
        f'试验改绑 {data["action"].get("replace",0)} 行，新增降权 {data["action"].get("soft",0)} 行。'
        f'全项目绝对报警从 {alarms["previous"]} 项到只改归属的 {alarms["relabelled"]} 项，重拟合后 {alarms["trial"]} 项。</p>',
        f'<p>原报警组中 {data["status"].get("alert",0)} 组仍报警，{data["status"].get("residual",0)} 组已无组报警但仍有 ≥8 px 的读点，'
        f'{data["status"].get("quiet",0)} 组清除大偏差。按同一路径连续曝光合并为 {stats["open_episodes"]} 段待查。</p>',
        '<p><a href="review_queue.csv">按连续曝光排序</a> · <a href="rows.csv">全部原点</a> · '
        '<a href="trace.csv">逐曝光复读</a> · <a href="targets.csv">报警组</a> · '
        '<a href="alarm_changes.csv">报警变动</a> · <a href="shots.csv">整镜回放</a> · <a href="summary.json">全部统计</a></p>',
        '<p>从左到右为原画、增强后的实测读数和登记投影。绿圈改绑，黄圈新增降权，紫圈沿用上次处理。'
        '橙线为原路径，青线为备选路径，青叉为有限色斑的实测范围。色斑和填色区只作冲突提示。</p>',
        '<p>时间序列第七位是本次。T 为通过，L 为局部读数，X 为屏蔽或出画，点号为证据不足，斜线为镜头外。'
        '表中三列像素偏差依次固定原材料与上轮相机、只改材料、再重拟合。沿用和降权行都继续按原材料计分。</p>',
        '<nav><input id="search" placeholder="节目、镜号、PTS 或原行号">'
        '<select id="state"><option value="">全部处理</option><option value="replace">有改绑</option>'
        '<option value="soft">有新增降权</option><option value="kept">全部沿用</option></select>'
        '<select id="status"><option value="">全部状态</option><option value="alert">仍有组报警</option>'
        '<option value="residual">只剩大残差</option><option value="quiet">大偏差清除</option></select>'
        '<select id="kind"><option value="">全部图案</option>']
    kinds = dict(spot="有限色斑",area="蓝区",house="靶圈",circle="圆弧",blue="蓝线",red="红线",
                 line="其他直线",unknown="无明确候选",other="其他轮廓")
    for k,v in kinds.items():
        body.append(f'<option value="{k}">{v}</option>')
    body.append('</select><span id="count"></span></nav>')
    by = defaultdict(list)
    for v in tables["rows"]:
        by[v["image"]].append(v)
    actions = dict(replace="改绑",soft="降权",keep="沿用",absent="未入上轮候选")
    def order(seq):
        v = seq[0]
        return (v["programme"]+"/"+v["shot"] not in focus,not any(r["action"]=="replace" for r in seq),
                not any(r["action"]=="soft" for r in seq),v["programme"],v["shot"],v["pts"])
    for rows in sorted(by.values(),key=order):
        v = rows[0]
        tag = escape(v["programme"]+"/"+v["shot"])
        url = escape(v["image"])
        mode = sorted({r["action"] for r in rows}-{"keep"}) or ["kept"]
        typ = sorted({r["family"] for r in rows})
        status = {"alert":"仍报警","residual":"仍有大残差","quiet":"大偏差清除"}[v["status"]]
        body.append(f'<details data-mode="{" ".join(mode)}" data-kind="{" ".join(typ)}" data-status="{v["status"]}">'
              f'<summary>段 {v["episode"]} · {status}　{tag}　{v["time"]}　PTS {v["pts"]}　{escape(v["label"])}　'
              f'{"、".join(kinds[k] for k in typ)}　<b>改绑 {sum(x["action"]=="replace" for x in rows)}</b>　'
              f'<strong>新增降权 {sum(x["action"]=="soft" for x in rows)}</strong></summary>'
              f'<a href="{url}"><img loading="lazy" src="{url}" alt="原片与实测证据"></a>'
              '<section><table><tr><th>原行</th><th>候选或区域</th><th>上轮</th><th>本轮</th><th>证据</th>'
              '<th>复读</th><th>原归属</th><th>只改归属</th><th>重拟合</th></tr>')
        for r in rows:
            decision = "保护" if r["locked"] else actions[r["action"]]
            body.append(f'<tr><td>{r["row"]}</td><td>{escape(r["alternative"] or kinds[r["family"]])}</td>'
                  f'<td>{actions[r["prior"]]}</td><td>{decision}</td><td>{escape(r["verdict"])}</td>'
                  f'<td>{r["timeline"]}</td><td>{r["old_previous"]:.2f}</td>'
                  f'<td>{r["new_previous"]:.2f}</td><td>{r["new_trial"]:.2f}</td></tr>')
        body.append('</table></section></details>')
    body.append("""<script>
const query=document.querySelector('#search'),mode=document.querySelector('#state'),kind=document.querySelector('#kind')
const outcome=document.querySelector('#status')
function refresh(){
 let n=0
 for(const el of document.querySelectorAll('details')){
   el.hidden=!!((mode.value&&!el.dataset.mode.split(' ').includes(mode.value))||
     (outcome.value&&el.dataset.status!==outcome.value)||
     (kind.value&&!el.dataset.kind.split(' ').includes(kind.value))||
     !el.textContent.toLowerCase().includes(query.value.trim().toLowerCase()))
   if(!el.hidden)n++
 }
 document.querySelector('#count').textContent=n+' 处裁切'
}
query.oninput=mode.onchange=kind.onchange=outcome.onchange=refresh
refresh()
</script></html>""")
    (out/"index.html").write_text("\n".join(body),encoding="utf-8")
