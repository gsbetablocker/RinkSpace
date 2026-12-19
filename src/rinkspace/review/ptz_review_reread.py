"""Replay only the unsupported machine vetoes, without altering either earlier queue."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import ptz_review_audit as audit, ptz_review_queue as queue
from . import ptz_review_motion as motion, ptz_review_shapes as shapes
from . import ptz_verification as verify, ptz_short_side as side
from .ptz_inputs import digest, frames, require, read
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_report import csv_file
from .ptz_pixels import people
from .ptz_visual_check import policy
from ..session import ptz_resection
from . import ptz_signals, ptz_replay
from .ptz_rail_profiles import paired_grid


def address(r):
    return r["programme"],r["shot"],int(r["first_pts"]),int(r["last_pts"])


def sources(args):
    require(args.parent and args.output!=args.parent,"two distinct review output names required")
    root=audit.root(args.job,args.parent)
    dest=audit.root(args.job,args.output)
    require(dest.resolve()!=root.resolve(),"cannot overwrite original review")
    frozen=read(root/"rules.json")
    require(frozen["job"]==digest(args.job) and frozen["code"]==digest(queue.__file__)
            and frozen["acquisition"]==audit.signature(),"changed first-stage rules")
    return root,dest


def selection(base):
    info=read(base/"results.json")
    require(info["safety"] and info["rules"]==digest(base.parent/"rules.json")
            and all(digest(base/p)==h for p,h in info["outputs"].items())
            and all(digest(Path(p))==h for p,h in info["inputs"].items()),"stale parent review")
    old=table(base/"before.csv")
    kept={address(r) for r in table(base/"after.csv")}
    cases={address(r):r for r in old if address(r) not in kept and not int(r["support"])}
    require(len(cases)==info["stress"]["without_repeat"]["visits"],"different stress population")
    owners={}
    triggers=defaultdict(list)
    for key,r in cases.items():
        require(int(r["veto"])==int(r["exposures"]),"not an original veto")
        for t in queue.span(r,int(r["step"])):
            require((*key[:2],t) not in owners,"overlapping input cases")
            owners[(*key[:2],t)]=key
    for x in table(base/"routes.csv"):
        if x["audit_source"]!="alternate" and not (x["level"]=="check" and x["evidence"]=="measured"):
            continue
        n,k,a,b=address(x)
        owner=owners.get((n,k,a))
        if owner is not None:
            require(b<=owner[-1] and not int(x["same_support"]),"cross-case alert")
            triggers[owner].append(x)
    require(set(cases)==set(triggers),"missing alarm provenance")
    return cases,triggers


def limits(w,r):
    h=r["reason"]
    if h=="print":
        key="jump_px" if "/change_" in r["material"] else "alarm_px"
        return w["print_groups"][key],1
    if h=="short_side":
        return w["short_side"]["alarm_px"],w["short_side"]["alarm_frames"]
    if h=="reversal":
        from .ptz_signals import RULES
        return RULES[h][0],1
    return {"flow":(1.5,1),"drift":(1.,1),"ring_contour":(8.,3),"ring_width":(12.,3),
            "ring_tips":(8.,1),"ice_offset":(4.,5),"ice_vs_blue":(4.,5),
            "stripe_spacing":(4.,5),"rail_offset":(4.,5)}[h]


def plan(w,c,pix,rows):
    request=defaultdict(set)
    origin={}
    links={}
    words=set()
    if any(r["reason"]=="print" for r in rows):
        for v in pix["words"]:
            if v["status"]=="ok":
                words.add((int(v["frame"]),"/".join((v["label"],v["word"],v["part"]))))
    look=max(1,round(.2*w["tb"][1]/(w["tb"][0]*w["step"])))
    for seq,r in enumerate(rows):
        h,m=r["reason"],r["material"]
        stamps=list(queue.span(r,w["step"])) if h not in queue.MOTION else [int(r["peak_pts"])]
        for t in stamps:
            i=int(np.searchsorted(c.pts,t))
            require(c.pts[i]==t,"non-native alert")
            if h=="print":
                name,ax=m.rsplit("/",1)
                first=i
                if ax.startswith("change_"):
                    while first>max(0,i-look) and (first-1,name) in words:
                        first-=1
                origin[seq,i]=first
                for j in range(first,i+1):
                    request[j].add((h,name))
            elif h in queue.MOTION:
                if h=="reversal":
                    a,b=max(0,i-2),min(len(c.pts)-1,i+2)
                else:
                    a,b=i,int(np.searchsorted(c.pts,int(r["last_pts"])))
                require(a<b<len(c.pts),"invalid transition")
                links[i,h,m]=range(a,b)
            else:
                request[i].add((h,m))
    return request,origin,links


def subtract(a,b):
    return {f"x{h}":a[f"x{h}"]-b[f"x{h}"] for h in (0,1) if f"x{h}" in a and f"x{h}" in b}


def motif(f,c,i,labels,y,hide):
    results={}
    anchors=[]
    for label in labels:
        xyz,split,_,_=side.motif(f,label)
        p=c.project(f.core,np.full(len(xyz),i),xyz)
        if p["status"].any():
            continue
        uv=p["uv"][:-1]
        if uv.min()<0 or (uv.max(0)>[1919,1079]).any():
            continue
        loops=np.split(uv,split)
        found=shapes.artwork(loops,y,hide)
        if found.get("polarity_conflict"):
            continue
        results[label]=found
        # Only use the original detector to recover the defining pair of logo
        # identities. Its offsets are never used for the new measurement.
        centre=.5*(uv.max(0)+uv.min(0))
        if shapes.footprint(centre[None],np.ptp(uv,axis=0)*.5+3,hide)[0]:
            continue
        locate=side.locate(y,uv,split,hide)
        if locate and locate[-1]:
            anchors.append((p["uv"][-1,0],label))
    return results,sorted(anchors)


def spatial(w,f,c,i,items,planes,hide,ctx):
    info={}
    y=planes[0]
    labels=set()
    needs_rail=False
    logos=False
    for h,m in items:
        needs_rail |= h in ("rail_offset","ice_vs_blue") or h=="short_side" and m.startswith("top_")
        logos |= h=="short_side" and not m.startswith("top_") and m!="near_ice_dy"
        if h in ("ice_vs_blue","ice_offset","stripe_spacing"):
            labels.update(m.split("/"))
    if labels:
        ice=shapes.ice(f,c,i,ctx["pix"],ctx["keys"],planes,hide,labels)
    if needs_rail:
        board=shapes.board(f,c,w["metres"],i,planes,hide,ctx["grid"],ctx["end"])
    if logos:
        ads,anchors=motif(f,c,i,w["short_side"]["motifs"],y,hide)
    for h,m in items:
        data={}
        if h.startswith("ring_"):
            data=shapes.circle(f,c,i,ctx["keys"][m],y,hide)
        elif h=="print":
            if m in ctx["letters"]:
                shape=ctx["letters"][m][0]
                loops=verify.visible_shapes(f,c,i,shape)
                data=shapes.artwork(loops,y,hide)
                data.update(shapes.ink_edges(loops,y,hide,ctx["letters"][m][2]))
        elif h=="short_side":
            if m=="near_ice_dy":
                data=shapes.close_ice(w,f,c,i,ctx["pose"],ctx["inv"],planes,hide)
            elif m.startswith("top_"):
                data=board.get(m,{})
            elif m=="motif_slope":
                if len(anchors)>=2:
                    left,right=anchors[0][1],anchors[-1][1]
                    data=dict(pair=left+"/"+right)
                    for z in (0,1):
                        if all(f"y{z}" in ads.get(p,{}) for p in (left,right)):
                            data[f"x{z}"]=ads[right][f"y{z}"]-ads[left][f"y{z}"]
            else:
                key,axis=m.rsplit("_",1)
                a=ads.get(key,{})
                data={f"x{z}":a[axis[-1]+str(z)] for z in (0,1) if axis[-1]+str(z) in a}
        elif h=="rail_offset":
            data=board.get(m,{})
        elif h=="ice_vs_blue":
            data=subtract(ice.get(m,{}),board.get("top",{}))
            data.update({"ice_"+a:b for a,b in ice.get(m,{}).items()})
            data.update({"top_"+a:b for a,b in board.get("top",{}).items()})
        else:
            data=ice.get(m,{})
        info[i,h,m]=data
    return info


def measurements(w,k,f,c,pix,rows):
    request,origin,links=plan(w,c,pix,rows)
    boxes,times=people(w,c.pts)
    require(np.array_equal(times,c.pts),"mask time mismatch")
    fixed=(policy(w) or w)["hud"]
    context=dict(keys={p["label"]:key for key,p in f.paths.items() if p["layer"]=="ice"},
                 pix=pix,letters=verify.named_templates(f,w,rows),end=(side.policy(w,k) or {}).get("end_sign"))
    if any(r["reason"] in ("rail_offset","ice_vs_blue") or r["material"].startswith("top_") for r in rows):
        context["grid"]=paired_grid(f,c,w["metres"],spacing=.037,cell=29)
    if any(r["material"]=="near_ice_dy" for r in rows):
        context.update(inv=verify.resample(f,w,.61)[0],pose=c.pose(f.core,c.time))
    motion_ids={i for values in links.values() for i in values}
    needed=sorted(set(request)|motion_ids|{i+1 for i in motion_ids})
    readings={}
    def decode():
        previous=None
        for run in np.split(needed,np.flatnonzero(np.diff(needed)>48)+1):
            first,last=run[0],run[-1]
            for j,planes,gate in frames(w,c.pts[first:last+1]):
                i=int(first+j)
                hide=list(fixed)+boxes[i]+([gate["xy_bounds"]] if gate else [])
                if i in request and boxes[i]:
                    readings.update(spatial(w,f,c,i,request[i],planes,hide,context))
                if i-1 in motion_ids and previous is not None and boxes[i]:
                    yield i-1,*previous,planes[0],hide
                previous=(planes[0].copy(),hide) if i in motion_ids and boxes[i] else None
    if links:
        tracks,deltas=motion.measure(w,f,c,k,decode(),links)
        readings.update(deltas)
    else:
        list(decode())
        tracks=[]
    result=[]
    for seq,r in enumerate(rows):
        h,m=r["reason"],r["material"]
        limit,minimum=limits(w,r)
        stamps=list(queue.span(r,w["step"])) if h not in queue.MOTION else [int(r["peak_pts"])]
        for t in stamps:
            i=int(np.searchsorted(c.pts,t))
            record=dict(seq=seq,pts=t,reason=h,material=m,limit=limit,minimum=minimum)
            if h=="print":
                key,axis=m.rsplit("/",1)
                a=origin[seq,i]
                record["start"]=int(c.pts[a])
                history=[readings.get((j,h,key),{}) for j in range(a,i+1)]
                for g in (0,1):
                    z=axis[-1]+str(g)
                    if all("b"+z in part for part in history):
                        if not axis.startswith("change_"):
                            record[f"blur{g}"]=history[-1]["b"+z]
                        elif i!=a:
                            record[f"blur{g}"]=history[-1]["b"+z]-history[0]["b"+z]
                    if any(z not in part or part.get("polarity_conflict") for part in history):
                        continue
                    if axis.startswith("change_"):
                        if a==i:
                            continue
                        measured=history[-1][z]-history[0][z]
                    else:
                        measured=history[-1][z]
                    record[f"x{g}"]=measured
            else:
                record.update(readings.get((i,h,m),{}))
            result.append(record)
    raw=[dict(pts=int(c.pts[i]),reason=h,material=m,**reading) for (i,h,m),reading in sorted(readings.items())]
    return result,raw,tracks


def signature():
    return {v.__name__:digest(v.__file__) for v in (shapes,motion,verify,side,
            shapes.gr,shapes.rail,shapes.obs,shapes.ring,ptz_signals,ptz_resection,ptz_replay)} | dict(reader=digest(__file__))


def task(w,k,rows,dest,meta):
    cv2.setNumThreads(1)
    f=audit.field(w)
    f.core.motion_projection_threads=1
    base=w["out"]/"automatic"
    item=read(base/(k+".json"))
    file=base/item["selected"]/(k+".npz")
    pix=file.with_suffix(".pixels.npz")
    require(digest(file)==item["final"]["camera"] and digest(pix)==item["final"]["ledger"],"changed shot")
    c=audit.replace_camera(file)
    with np.load(pix) as z:
        q={h:z[h] for h in ("labels","frame","pid","station","col","stripes","words") if h in z}
    result,raw,tracks=measurements(w,k,f,c,q,rows)
    dest.mkdir(parents=True,exist_ok=True)
    files={}
    for name,values in (("alarms",rows),("readings",result),("native",raw),("tracks",tracks)):
        file=dest/(name+".csv")
        csv_file(file,values)
        files[file.name]=digest(file)
    save_json(dest/"done.json",dict(meta=meta,files=files))
    return len(result)


def verified(dest,meta):
    lock=read(dest/"done.json")
    require(lock["meta"]==meta and all(digest(dest/name)==v for name,v in lock["files"].items()),
            "changed second reading "+str(dest))


def inventory(args):
    parent,root=sources(args)
    base=parent/args.arm
    cases,triggers=selection(base)
    for _,w in audit.jobs(args.job,args.arm):
        n=w["scope"]["programme_id"]
        evidence=read(base/n/"evidence.json")
        require(audit.verify(w)==evidence["signature"]["inputs"],"changed frozen source "+n)
        atoms=defaultdict(list)
        for key,case in cases.items():
            if key[0]==n:
                atoms[key[1]].extend(dict(r,case_start=key[2],case_end=key[3]) for r in triggers[key])
        meta=dict(source=evidence["signature"]["inputs"],rules=signature(),parent=digest(base/"results.json"))
        for k,rows in atoms.items():
            yield w,k,rows,root/args.arm/n/k,meta


def run(args):
    tasks={}
    with ProcessPoolExecutor(args.workers) as pool:
        for job in inventory(args):
            w,k,rows,dest,meta=job
            if (dest/"done.json").exists():
                verified(dest,meta)
                continue
            tasks[pool.submit(task,*job)]=(w["scope"]["programme_id"],k)
        for future in as_completed(tasks):
            print(*tasks[future],future.result(),"addresses",flush=True)
    return 0
