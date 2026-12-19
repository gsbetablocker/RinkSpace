"""Re-read complete print contours on the original luma plane.

The measured translation is attached to a real contour point. Both the
incumbent and the candidate are compared to that same point. No individual
stem, old correspondence or trial projection participates in peak choice.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ptz_circle_views as cv,ptz_line_native as nt,ptz_print_groups as pg
from .ptz_audit import save_json
from .ptz_inputs import frames,require,digest,read
from .ptz_pixels import people
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session.ptz_experiment import save_arrays


def definitions(w,extra,job):
    policy=pg.settings(dict(w,job=Path(job)))
    require(policy is not None and policy["sha256"]==extra["source"],"changed lettering definitions")
    plates=policy["plates"]+extra.get("plates",[])
    seen=set()
    for plate in plates:
        labels=plate["labels"]
        require(len(set(labels))==len(labels) and not seen.intersection(labels)
                and isinstance(plate["light"],bool),"ambiguous print region")
        seen.update(labels)
        paths=set()
        words=set()
        for word in plate["words"]:
            title=word["name"]
            units=word["units"]
            seq=[x for part in units.values() for x in part]
            require(title=="".join(units) and 1<=word["min_units"]<=len(units)
                    and 0<len(title)<=32 and title not in words and all(units.values())
                    and len(seq)==len(set(seq)) and paths.isdisjoint(seq),"invalid print group")
            paths.update(seq)
            words.add(title)
    return dict(policy,plates=plates)


def contours(f,policy):
    """Use the existing physical templates, including holes and short crops."""
    templates,xyz=pg.templates(f,policy)
    spans=[]
    for _,_,word,parts in templates:
        ids=[v for unit in parts.values() for v in unit]
        require(all(f.keys[pid].endswith("::"+name) for name,pid,*_ in ids),"different print path order")
        spans.append((ids[0][3].start,ids[-1][-1]+1))
    return templates,xyz,spans


def visibility(c,f,xyz,spans):
    """Conservative frustum test. The final crop test uses the rolling projection."""
    box=np.stack([np.stack([v.min(0),v.max(0)]) for start,end in spans for v in [xyz[start:end]]])
    pos=box.mean(1)
    radius=np.linalg.norm(box[:,1]-pos,axis=1)
    pose=c.pose(f.core,c.time)
    v=(pos[None]-pose["centre"][:,None])@pose["rotation"].transpose(0,2,1)
    xy=abs(v[:,:,:2])-radius[None,:,None]
    limit=(v[:,:,2]+radius[None])[:,:,None]*np.array([1470.,1020.])
    scale=np.c_[pose["fx"],pose["fy"]]
    return ((v[:,:,2]+radius[None]>0)&(xy*scale[:,None]<limit).all(2))


def capture(item,cfg,out,masks,path,extra,job):
    cv2.setNumThreads(1)
    w=nt.work_for(item,out,masks)
    f,c=item[5:7]
    policy=definitions(w,extra,job)
    boxes,clock=people(w,c.pts)
    require(np.array_equal(clock,c.pts),"different print mask clock")
    hud=list(w["hud"])+list(cfg["calibration"]["hud"])
    templates,xyz,spans=contours(f,policy)
    visible=visibility(c,f,xyz,spans)
    readings=[]
    previous=None
    indices=[np.arange(lo,hi) for lo,hi in spans]
    for i,planes,_ in frames(w,c.pts):
        use=np.flatnonzero(visible[i])
        if not len(use) or not boxes[i]:
            previous=None
            continue
        idx=np.concatenate([indices[j] for j in use])
        p=c.project(f.core,np.full(len(idx),i),xyz[idx])
        uv=np.full((len(xyz),2),np.nan)
        ok=p["status"]==0
        uv[idx[ok]]=p["uv"][ok]
        hide=list(boxes[i])+hud
        for j in use:
            readings.extend(pg.probe(i,planes[0],uv,hide,templates[j],previous))
        previous=uv
    a=pg.qualify(np.asarray(readings,dtype=pg.READING),policy["min_pitch_px"])
    save_arrays(path,clock=c.pts,tb=w["tb"],mask=digest(w["mask"]),camera=item[7],source=w["source_sha256"],
                field=w["field"],pts=c.pts[a["frame"]],readings=a,visible=visible,
                words=[t[0]+"/"+t[2]["name"] for t in templates],detected=np.array([bool(v) for v in boxes]))
    return digest(path)


def revised_words(f,policy,adjustment,metres):
    """One physical correction per word, including every loop and hole.

    Coordinates are rightwards and upwards in centimetres, then changes in
    width and height in percent. The original station clock is retained.
    """
    from copy import copy
    result=copy(f)
    result.paths=f.paths.copy()
    result.tables=f.tables.copy()
    require(metres>0 and len(adjustment)>0,"missing word chart")
    used=set()
    for rec in adjustment:
        labels=rec["labels"]
        word=rec["word"]
        delta=np.array(rec["delta"],dtype=float)
        require(len(labels)>0 and set(rec)=={"labels","word","delta"} and
                delta.shape==(4,) and np.isfinite(delta).all() and (delta[2:]>-100.).all(),"invalid word change")
        move=delta[:2]*np.array([-.01,.01])/metres
        scale=1.+delta[2:]*.01
        for label in labels:
            candidates=[w for plate in policy["plates"] if label in plate["labels"]
                        for w in plate["words"] if w["name"]==word]
            require(len(candidates)==1,"unmapped print group")
            names={name for v in candidates[0]["units"].values() for name in v}
            keys=[key for key,p in f.paths.items() if p["label"]==label and p["kind"]==8
                  and key.split("::",1)[-1] in names]
            require(keys and len(keys)==len(names) and used.isdisjoint(keys),"missing or reused print part")
            used.update(keys)
            xy=np.vstack([f.paths[k]["vertices"] for k in keys])
            centre=.5*(xy.min(0)+xy.max(0))
            for key in keys:
                p=f.paths[key]
                vertices=(np.array(p["vertices"])-centre)*scale+centre+move
                require((vertices[:,1]>=0).all() and (vertices[:,1]<=f.board[5]).all()
                        and vertices[:,0].min()>=0 and vertices[:,0].max()<=f.period,"word outside boards")
                result.paths[key]=dict(p,vertices=vertices.tolist())
                result.tables.pop(key,None)
    return result


def scan_root(out,reference):
    if reference is None:return out/"letters"
    if "adjustment" not in reference:return out/"letters"/"reference"
    import hashlib,json
    key=hashlib.sha256(json.dumps(reference,sort_keys=True).encode()).hexdigest()[:16]
    return out/"letters"/("layout_"+key)


def reference_field(w,job,provided,extra=None):
    """Construct a copy of the registered artwork for an original-image comparison."""
    from .ptz_geometry import Field,field
    if "adjustment" in provided:
        require(extra is not None and set(provided)=={"field","adjustment"} and w["field"]==provided["field"],
                "wrong artwork origin")
        return revised_words(field(w),definitions(w,extra,job),provided["adjustment"],w["metres"])
    root=Path(job).resolve().parent
    path=(root/provided["path"]).resolve()
    require(path.is_relative_to(root) and digest(path)==provided["sha256"],"different reference shapes")
    register=read(path)
    binding=register["geometry_binding"]
    require(register["base_geometry_id"]==w["geometry"]["version_id"],"different print registration")
    return Field(dict(binding,native_library=w["geometry"]["native_library"]),w["assets"])


def swap(item,field):
    if field is None:return item
    require(np.array_equal(field.board,item[5].board),"changed physical board")
    return (*item[:5],field,*item[6:])


def collect(ctx,job,cfg,out,masks,workers,extra,*,reference=None):
    dest=scan_root(out,reference)
    dest.mkdir(exist_ok=True,parents=True)
    bind=dict(schema="rinkspace.line-letters/1",inputs=digest(out/"scan"/"inputs.json"),
              sources=digest(out/"scan"/"sources.json"),masks=digest(out/"occlusion"/"files.json"),definitions=extra)
    ref=None
    if reference is not None:
        bind["reference"]=reference
        ref=reference_field(next(cv.items(ctx,job))[4],job,reference,extra)
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==bind,"different print regions")
    else:save_json(dest/"inputs.json",bind)
    file=dest/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    names=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            path=dest/name
            require(path.resolve().parent.parent==dest and name not in names,"invalid print location")
            names.add(name)
            path.parent.mkdir(exist_ok=True)
            if name in saved:
                require(digest(path)==saved[name],"changed lettering scan")
                definitions(item[4],extra,job)
            else:pending[name]=pool.submit(capture,swap(item,ref),cfg,out,masks,path,extra,job)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%10==0:print("word masks",len(saved),flush=True)
    require(names==set(saved),"missing print scan")
    return saved


def measured(item,a):
    """Bind a match to the original optical axis, without resampling after a fit."""
    w,f,c,sha=item[4:]
    r=a["readings"]
    require(str(a["source"])==w["source_sha256"] and str(a["camera"])==sha and str(a["field"])==w["field"]
            and np.array_equal(a["tb"],w["tb"]) and np.array_equal(a["clock"],c.pts)
            and np.array_equal(a["pts"],c.pts[r["frame"]]),"foreign lettering evidence")
    hit=r[r["selected"]]
    require((hit["status"]=="ok").all() and (hit["path"]>=0).all()
            and len(np.unique(hit[["label","word","frame"]]))==len(hit),"duplicate word translation")
    s=np.empty((len(hit),2))
    xyz=np.empty((len(hit),3))
    for k in np.unique(hit["path"]):
        i=hit["path"]==k
        p=f.paths[f.keys[k]]
        require(p["kind"]==8 and (hit["label"][i]==p["label"]).all(),"wrong print label")
        v=np.array(p["vertices"])
        # Preserve the tabulated anchor used to rasterise this contour, even
        # when a segment crosses a curved portion of the enclosure.
        xyz[i]=f.at(f.keys[k],hit["station"][i])[0]
        for j in (0,1):s[i,j]=np.interp(hit["station"][i],p["knots"],v[:,j])
    if not len(hit):return hit,s,np.empty((0,3)),np.empty((0,2))
    raw=c.project(f.core,hit["frame"],xyz)
    origin=np.c_[hit["x"],hit["y"]]
    require(not raw["status"].any() and np.allclose(raw["uv"],origin,rtol=0,atol=1.e-8),"changed print origin")
    return hit,s,xyz,origin+np.c_[hit["dx"],hit["dy"]]


def projected(f,c,r,s,xyz,uv,metres):
    """Image error and derivative of one cm rightwards and one cm upwards."""
    p=c.project(f.core,r["frame"],xyz,jac=True)
    require(not p["status"].any(),"word projection lost")
    ds=.005/metres
    plus=f.core.board_points(f.board,s[:,0]+ds,s[:,1])
    minus=f.core.board_points(f.board,s[:,0]-ds,s[:,1])
    J=p["jacobian_xyz"]
    right=np.einsum("nij,nj->ni",J,np.asarray(minus)-plus)
    G=np.stack([right,J[:,:,2]*(.01/metres)],axis=2)
    e=uv-p["uv"]
    reliable=(G[:,0,0]>.35)&(G[:,1,1]<-.35)&(np.linalg.cond(G)<6.)
    cm=np.full_like(e,np.nan)
    cm[reliable]=np.linalg.solve(G[reliable],e[reliable,:,None])[:,:,0]
    return e,cm,G


def word_paths(f,policy):
    groups={}
    for label,_,word,units in contours(f,policy)[0]:
        names=list(units)
        spans=[names[i:j] for i in range(len(names)) for j in range(i+1,len(names)+1)]
        parts={"".join(t):tuple(p[1] for h in t for p in units[h]) for t in spans}
        for h in ("tail","last"):
            if h in word:
                crop=word[h]
                parts[crop["name"]]=tuple(p[1] for p in units[crop["unit"]])
        for part,paths in parts.items():
            groups[label,word["name"],part]=paths
    return groups


def detail_source(folder,files):
    root=folder/"detail"
    meta=read(root/"inputs.json")
    info=read(root/"files.json")
    require(meta==dict(schema="rinkspace.print-windows/1",inputs=digest(folder/"inputs.json"),
                       source=digest(folder/"files.json"),edge_pads=[26,36],half=.46)
            and set(info)==set(files),"changed word window proofs")
    return info


def window_rows(folder,name,words,manifest):
    file=folder/"detail"/name
    require(digest(file)==manifest[name],"different detail record")
    d=arrays(file)
    selected=np.flatnonzero(words["readings"]["selected"])
    n=len(selected)
    require(str(d["parent"])==digest(folder/name)
            and np.array_equal(d["indices"],selected) and np.array_equal(d["pts"],words["pts"][selected])
            and d["cuts"].shape==(n,2,4) and d["halves"].shape==(n,2,5) and d["room"].shape==(n,2),
            "changed first-pass lettering or cropped exposure")
    return d


def edge_checks(r,d):
    """Keep a truncated match and both remeasurements. Replace only a clear double win."""
    cuts=d["cuts"]
    available=np.isfinite(cuts).all((1,2))
    old=np.c_[r["dx"],r["dy"]]
    new=cuts[:,:,:2].mean(1)
    distance=np.linalg.norm(old-new,axis=1)
    score=cuts[:,:,2].min(1)
    agree=np.linalg.norm(cuts[:,0,:2]-cuts[:,1,:2],axis=1)
    checked=available&(score>=.72)&(cuts[:,:,3].min(1)>=.105)&(agree<=.72)&(d["room"].min(1)<24.)
    clear=checked&(distance>2.)&(score>=r["ncc"]+.08)
    doubtful=checked&(distance>2.)&~clear
    return np.where(clear[:,None],new,old),checked,clear,doubtful


def validation_readings(r,d):
    """Keep every detection with its raw peak. Mark weak support for *new* pose anchors."""
    e,checked,clear,doubtful=edge_checks(r,d)
    score=np.where(clear,d["cuts"][:,:,2].min(1),r["ncc"])
    gap=np.where(clear,d["cuts"][:,:,3].min(1),r["gap"])
    mode=np.where(clear,"crop","first")
    old=e.copy()
    result=dict(original=old,checked=checked,cut=clear,doubtful=doubtful)
    conflict=doubtful.copy()
    blur=r["blur"].astype(float)
    if "trials" in d:
        v=motion_checks(r,d["velocity"],d["trials"],e,score)
        e=v["shift"]
        mode=np.where(v["use"],"motion",mode)
        score=np.where(v["use"],v["score"],score)
        gap=np.where(v["use"],v["gap"],gap)
        blur=np.where(v["use"],v["fraction"]*np.linalg.norm(d["velocity"],axis=1),blur)
        result["motion"]=v
        conflict=(doubtful&~v["use"])|v["conflict"]
    # A strongly smeared 10 px-high label can lock to a different line of
    # text with very high NCC. Avoid using that as an absolute camera anchor.
    resolved=(~conflict)&(score>=.78)&(gap>=.10)&(r["height"]>=14.)&(r["width"]>=40.)
    resolved&=(abs(e[:,1])<=.38*r["height"]+1.)&(blur<=.55*r["width"])
    return dict(**result,method=mode,value=e,score=score,gap=gap,stable=resolved)


def exposure_rows(root,name,manifest,d):
    path=root/"exposure"/name
    require(digest(path)==manifest[name],"changed exposure crop")
    x=arrays(path)
    require(str(d["parent"])==str(x["parent"]) and np.array_equal(d["indices"],x["indices"])
            and np.array_equal(d["pts"],x["pts"]),"different motion exposure")
    return dict(**d,velocity=x["velocity"],trials=x["trials"])


def bind_exposure(root,flow,manifest):
    info=read(root/"exposure"/"files.json")
    require(read(root/"exposure"/"inputs.json")==exposure_source(root,flow) and set(info)==set(manifest),
            "incomplete moving lettering")
    return info


def local_scale(item,cam,r,s,d):
    """Compare the translation difference of two non-overlapping pieces of ink.

    Invert the two horizontal coordinates at the anchor height in the initial
    camera. Reproject these very stations in the trial. The inversion only
    measures a camera-induced *change in width*. Neither it nor the window
    offsets redefine the printed geometry.
    """
    w,f,c=item[4:7]
    u=d["halves"]
    cols=("left_x","right_x","left_dx","right_dx","left_dy","right_dy",
          "half_ncc","half_gap","left_m","right_m","width_before_pct","width_after_pct",
          "slope_before_pct","slope_after_pct","left_after_px","right_after_px")
    result=np.full((len(r),len(cols)),np.nan)
    row=np.flatnonzero(np.isfinite(u).all((1,2)))
    if not len(row):return cols,result
    a=u[row]
    x,dx,dy=(a[:,:,j]for j in range(3))
    require((x[:,1]-x[:,0]>=36.).all(),"unsupported word scale")
    result[row,:8]=np.c_[x,dx,dy,a[:,:,3].min(1),a[:,:,4].min(1)]
    metres=w["metres"]
    ds=.005/metres
    frame=np.repeat(r["frame"][row],2)
    origin=np.repeat(s[row,0],2)
    param=origin.copy()
    z=np.repeat(s[row,1],2)
    valid=np.ones(len(param),bool)
    for _ in range(5):
        world=f.core.board_points(f.board,param,z)
        p=c.project(f.core,frame,world,jac=True)
        line=np.asarray(f.core.board_points(f.board,param+ds,z))-f.core.board_points(f.board,param-ds,z)
        slope=np.sum(line*p["jacobian_xyz"][:,0],axis=1)
        valid&=(p["status"]==0)&(slope<-.35)&np.isfinite(slope)
        diff=x.ravel()-p["uv"][:,0]
        step=np.divide(diff,slope,out=np.zeros_like(slope),where=valid)
        param+=np.clip(step,-400.,400.)*.01/metres
        valid&=np.isfinite(param)&(abs(param-origin)*metres<=7.)
        param[~valid]=origin[~valid]
    world=f.core.board_points(f.board,param,z)
    before=c.project(f.core,frame,world)
    after=cam.project(f.core,frame,world)
    valid&=(before["status"]==0)&(after["status"]==0)&(abs(x.ravel()-before["uv"][:,0])<1.e-4)
    select=valid.reshape(-1,2).all(1)
    delta=(after["uv"]-before["uv"]).reshape(-1,2,2)
    dif=lambda v:v[:,1]-v[:,0]
    span=dif(x)
    span2=span+dif(delta[:,:,0])
    select&=(span2>.8*span)&(span2<1.2*span)
    xt=dx-delta[:,:,0]
    yt=dy-delta[:,:,1]
    result[row[select],8:]=np.c_[param.reshape(-1,2)[select]*metres,
        100.*dif(dx)[select]/span[select],100.*dif(xt)[select]/span2[select],
        100.*dif(dy)[select]/span[select],100.*dif(yt)[select]/span2[select],xt[select]]
    return cols,result


def scale_scores(samples):
    """High-resolution full words only. Expose per-view support by programme."""
    from .ptz_line_report import change
    grouped=defaultdict(list)
    for r in samples:
        if not r["scale_clear"]:continue
        for pgid in ("all",r["programme"]):
            for m in ("all",r["mount"]):
                grouped[pgid,m,r["label"],r["word"]].append(r)
    for (pgid,m,h,k),v in sorted(grouped.items()):
        for name in ("width","slope"):
            values=np.array([[r[name+"_before_pct"],r[name+"_after_pct"]] for r in v])
            yield dict(programme=pgid,mount=m,label=h,word=k,measure=name,programmes=len({r["programme"]for r in v}),
                       shots=len({(r["programme"],r["shot"]) for r in v}),**change(values))


def records(item,a,cam,after,paths,*,speed=None,detail=None):
    pgid,k,m,_,w,f,c,_=item
    r,s,xyz,uv=measured(item,a)
    if not len(r):return []
    xyz2=np.empty_like(xyz)
    for pid in np.unique(r["path"]):
        i=r["path"]==pid
        xyz2[i]=after.at(after.keys[pid],r["station"][i])[0]
    require(np.allclose(xyz,xyz2,atol=1.e-11,rtol=0),"lettering moved without a new template")
    e=np.c_[r["dx"],r["dy"]]
    metadata=[{} for _ in r]
    if detail is not None:
        info=validation_readings(r,detail)
        correction,checked,clear,doubtful=(info[k] for k in ("value","checked","cut","doubtful"))
        cols,val=local_scale(item,cam,r,s,detail)
        for j in range(len(r)):
            a0=detail["cuts"][j].ravel()
            h=dict(zip(cols,val[j]))
            metadata[j]=dict(first_x=e[j,0],first_y=e[j,1],first_score=r["ncc"][j],
                room_left=detail["room"][j,0],room_right=detail["room"][j,1],
                cut_check=int(checked[j]),cut_used=int(clear[j]),cut_conflict=int(doubtful[j]),
                source_method=str(info["method"][j]),stable=int(info["stable"][j]),
                **dict(zip(("cut1_x","cut1_y","cut1_score","cut1_gap","cut2_x","cut2_y","cut2_score","cut2_gap"),a0)),
                **h,scale_clear=int(r["word"][j]==r["part"][j] and h["right_x"]-h["left_x"]>=75.
                                    and h["half_ncc"]>=.785 and not clear[j] and not doubtful[j]
                                    and np.isfinite(val[j]).all()))
            if "motion" in info:
                v=info["motion"]
                metadata[j].update(motion_check=int(v["checked"][j]),motion_used=int(v["use"][j]),
                     motion_conflict=int(v["conflict"][j]),motion_x=v["alternative"][j,0],
                     motion_y=v["alternative"][j,1],motion_score=v["score"][j],motion_gap=v["gap"][j],
                     motion_fraction=v["fraction"][j],motion_spread=v["spread"][j],
                     velocity_x=detail["velocity"][j,0],velocity_y=detail["velocity"][j,1])
        uv=uv+correction-e
        e=correction
    d,cm,G=projected(after,cam,r,s,xyz2,uv,w["metres"])
    out=[]
    for i,row in enumerate(r):
        label,word,part=map(str,(row["label"],row["word"],row["part"]))
        frame=int(row["frame"])
        paths_i=paths[label,word,part]
        require(row["path"] in paths_i,"unbound word station")
        out.append(dict(programme=pgid,shot=k,mount=m,frame=frame,pts=int(c.pts[frame]),label=label,
                        word=word,part=part,pid=int(row["path"]),pids="|".join(map(str,paths_i)),
                        x=uv[i,0],y=uv[i,1],course=s[i,0]*w["metres"],z=s[i,1]*w["metres"],
                        width=row["width"],height=row["height"],status=str(row["status"]),
                        score=(info["score"][i] if detail is not None else row["ncc"]),
                        gap=(info["gap"][i] if detail is not None else row["gap"]),blur=int(row["blur"]),alternative=int(row["blur2"]),
                        before_x=e[i,0],before_y=e[i,1],before=np.linalg.norm(e[i]),
                        after_x=d[i,0],after_y=d[i,1],after=np.linalg.norm(d[i]),
                        right_cm=cm[i,0],up_cm=cm[i,1],xx=G[i,0,0],yx=G[i,1,0],xz=G[i,0,1],yz=G[i,1,1],
                        previous_speed=speed[frame-1] if speed is not None and frame else np.nan,**metadata[i]))
    return out


def junctions(samples):
    """Use only adjacent presentations of the same visible contours. No gap filling."""
    prev={}
    for r in samples:
        key=r["programme"],r["shot"],r["label"],r["word"]
        v=prev.get(key)
        prev[key]=r
        if v is None or v["frame"]+1!=r["frame"] or v["part"]!=r["part"]:continue
        a={h:r[h] for h in ("programme","shot","mount","label","word","part","pts")}
        a["previous"]=v["pts"]
        for h in ("before","after"):
            a[h]=float(np.hypot(*(r[h+axis]-v[h+axis] for axis in ("_x","_y"))))
        # A disagreement between letter matches must not change which
        # intervals count as steady. Use the separate image-motion stream.
        a["motion"]=r.get("previous_speed",np.nan)
        a["same_anchor"]=int(r["pid"]==v["pid"])
        yield a


def scores(samples,jumps):
    from .ptz_line_report import change
    for measure,values in (("word",samples),("adjacent",jumps),("steady",[r for r in jumps if r["motion"]<=1.5])):
        groups=defaultdict(list)
        for row in values:
            for pgid in ("all",row["programme"]):
                groups[pgid,"all","all","all"].append(row)
                groups[pgid,row["label"],row["word"],"all"].append(row)
                groups[pgid,row["label"],row["word"],row["part"]].append(row)
        for (pgid,label,word,part),v in sorted(groups.items()):
            metrics=change(np.array([[r["before"],r["after"]] for r in v]))
            yield dict(programme=pgid,label=label,word=word,part=part,measure=measure,**metrics)


def audit(ctx,job,cfg,out,trial,dest,workers,extra,*,reference=None,windows=False,exposure=False):
    from .ptz_line_report import installed
    from collections import Counter
    root=scan_root(out,reference)
    prefix="" if reference is None else "reference_"
    manifest=read(root/"files.json")
    require(not exposure or windows,"exposure search requires independent crops")
    parts=detail_source(root,manifest) if windows else None
    movement=bind_exposure(root,out/"continuous"/"files.json",manifest) if exposure else None
    require(read(root/"inputs.json")["definitions"]==extra,"changed print policy")
    state=np.array(read(trial/"proposal.json")["state"])
    exemplar=next(cv.items(ctx,job))
    ref=reference_field(exemplar[4],job,reference,extra) if reference else None
    require(read(root/"inputs.json").get("reference")==reference,"wrong template registry")
    paths=word_paths(swap(exemplar,ref)[5],definitions(exemplar[4],extra,job))
    motion=out/"continuous"
    velocity=read(motion/"files.json") if (motion/"files.json").is_file() else {}
    def one(item):
        name=item[0]+"/"+item[1]+".npz"
        path=root/name
        require(digest(path)==manifest[name],"changed word reading")
        cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
        a=arrays(path)
        speed=None
        if velocity:
            require(digest(motion/name)==velocity[name],"changed background motion")
            with np.load(motion/name) as z:
                require(np.array_equal(z["pts"],cam.pts) and str(z["camera"])==item[7],"other motion clock")
                v=z["velocity"]
            speed=np.where((v[:,4]>=20)&(v[:,5]>=3),np.linalg.norm(v[:,:4],axis=1),np.nan)
        info=window_rows(root,name,a,parts) if windows else None
        if exposure:info=exposure_rows(root,name,movement,info)
        return records(swap(item,ref),a,cam,after if ref is None else ref,paths,speed=speed,detail=info),Counter(a["readings"]["status"].tolist())
    matches=[]
    counts=Counter()
    with ThreadPoolExecutor(workers) as pool:
        for batch,reasons in pool.map(one,cv.items(ctx,job)):
            matches.extend(batch)
            counts.update(reasons)
    require(matches,"no print regions in view")
    pairs=list(junctions(matches))
    metrics=list(scores(matches,pairs))
    csv_file(dest/(prefix+"lettering.csv"),matches)
    csv_file(dest/(prefix+"letter_changes.csv"),pairs)
    csv_file(dest/(prefix+"letter_scores.csv"),metrics)
    extra_info={}
    if windows:
        csv_file(dest/(prefix+"letter_scale.csv"),list(scale_scores(matches)))
        csv_file(dest/(prefix+"letter_windows.csv"),[v for v in matches if v["cut_check"]],list(matches[0]))
        raw=[]
        for v in matches:
            q=v.copy()
            for k in ("before","after"):
                for h in ("x","y"):
                    q[k+"_"+h]+=v["first_"+h]-v["before_"+h]
                q[k]=np.hypot(q[k+"_x"],q[k+"_y"])
            raw.append(q)
        csv_file(dest/(prefix+"letter_first_scores.csv"),list(scores(raw,list(junctions(raw)))))
        extra_info=dict(windows=digest(root/"detail"/"files.json"),window_inputs=digest(root/"detail"/"inputs.json"),
              counts={k:sum(v[k] for v in matches) for k in ("cut_check","cut_used","cut_conflict","scale_clear")})
        if exposure:
            changes=[r for r in matches if r["motion_used"] or r["motion_conflict"]]
            csv_file(dest/(prefix+"letter_motion.csv"),changes,list(matches[0]))
            extra_info.update(exposure=digest(root/"exposure"/"files.json"),
                              exposure_inputs=digest(root/"exposure"/"inputs.json"))
            extra_info["counts"].update({k:sum(v[k] for v in matches)
                                         for k in ("motion_check","motion_used","motion_conflict","stable")})
    return dict(matches=len(matches),pairs=len(pairs),status=dict(counts),**extra_info,
                manifest=digest(root/"files.json"),inputs=digest(root/"inputs.json"),
                scores=[r for r in metrics if r["programme"]==r["label"]=="all"])


def compare(dest):
    """Paired masks only. A cropped word is never compared to the whole word."""
    from .ptz_parallax import rows
    from .ptz_line_report import change
    key=("programme","shot","pts","label","word","part")
    def data(path):
        v=rows(path)
        group={tuple(r[h] for h in key):np.array([r["after"],r["score"],r["before"]],float) for r in v}
        require(len(v)==len(group),"duplicate lettering record")
        return group
    a=data(dest/"lettering.csv")
    b=data(dest/"reference_lettering.csv")
    common=sorted(set(a).intersection(b))
    require(common,"no paired print regions")
    groups=defaultdict(list)
    for k in common:
        pgid,_,_,label,word,_=k
        for name in (("all","all","all"),("all",label,word),(pgid,label,word)):
            groups[name].append(np.stack((a[k],b[k]),axis=1))
    summary=[]
    for (name,label,word),parts in sorted(groups.items()):
        x=np.array(parts)
        r=change(x[:,0,:])
        r.update(current_ncc=np.median(x[:,1,0]),reference_ncc=np.median(x[:,1,1]),
                 base_current=np.median(x[:,2,0]),base_reference=np.median(x[:,2,1]),
                 higher_ncc=int((x[:,1,1]-x[:,1,0]>.01).sum()),lower_ncc=int((x[:,1,1]-x[:,1,0]<-.01).sum()))
        summary.append(dict(programme=name,label=label,word=word,**r))
    csv_file(dest/"letter_reference_pairs.csv",summary)
    return dict(paired=len(common),original_only=len(a)-len(common),reference_only=len(b)-len(common),
                groups=[r for r in summary if r["programme"]=="all"])


def edge_registration(y,uv,split,hide,light,smear=1):
    """Recover the same ink in two safe crops when a search is truncated.

    A near-boundary match may have no chance to find the correct maximum.
    The visible intersections below are fixed *before* correlation. The
    left and right versions are mirror images with half-open mask boxes.
    """
    left=uv[:,0].min()
    right=y.shape[1]-1-uv[:,0].max()
    if min(left,right)>=24 or max(left,right)<40:return None
    reverse=right<left
    if reverse:
        w=y.shape[1]
        uv=uv.copy()
        uv[:,0]=w-1-uv[:,0]
        y=np.ascontiguousarray(y[:,::-1])
        hide=[(w-r,t,w-l,b) for l,t,r,b in hide]
    lo=uv[:,0].min()
    width=np.ptp(uv[:,0])
    if width<48. or uv[:,0].max()<81:return None
    checks=[]
    for pad in (26,36):
        result=pg.locate(y,uv,split,hide,radius=pad-1,light=light,
                         crop_left=float((pad-lo)/width),smear=max(1,smear))
        if result is None or not result[-1]:return None
        dx,dy,score,gap=result[:4]
        checks.append([-dx if reverse else dx,dy,score,gap])
    a=np.array(checks)
    if a[:,2].min()<.72 or a[:,3].min()<.105 or np.linalg.norm(a[0,:2]-a[1,:2])>.72:return None
    return a

def windows(y,uv,split,hide,light,dx,dy,smear=1):
    """Measure the two local translation peaks, without assuming a word width."""
    from .ptz_profiles import footprint
    lo=np.floor(uv.min(0)-3.).astype(int)
    hi=np.ceil(uv.max(0)+4.).astype(int)
    w,h=hi-lo
    if h<18 or w<75 or h*w>200000:return None
    pad=9
    shift=np.rint([dx,dy]).astype(int)
    if (lo+shift<pad).any() or (hi+shift+pad>y.shape[::-1]).any():return None
    if footprint(((lo+hi)*.5+shift)[None],(hi-lo)*.5+pad,hide)[0]:return None
    fill=np.zeros((h*3,w*3),np.uint8)
    v=np.rint((uv-lo)*3.+1.).astype(np.int32)
    cv2.fillPoly(fill,np.split(v,split),255)
    mask=cv2.resize(fill,(w,h),interpolation=cv2.INTER_AREA)
    mask=cv2.GaussianBlur(mask,(7,7),1.25)
    if smear>1:mask=cv2.blur(mask,(smear,1),borderType=cv2.BORDER_CONSTANT)
    if not light:mask=255-mask
    start,top=lo+shift
    grad=cv2.Sobel(mask,cv2.CV_32F,1,0,ksize=3)**2
    power=grad.sum(0)
    pieces=[]
    for l,r in ((0,int(w*.46)),(int(w*.54),w)):
        tpl=mask[:,l:r]
        if power[l:r].sum()<1 or tpl.std()<12:return None
        src=y[top-pad:top+h+pad,start+l-pad:start+r+pad]
        score=cv2.matchTemplate(src,tpl,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(i,j)=cv2.minMaxLoc(score)
        if peak<.72 or min(i,j,2*pad-i,2*pad-j)<1:return None
        def quad(low,high):return np.clip(.5*(high-low)/max(1.e-8,2*peak-high-low),-.5,.5)
        a=shift[0]+i-pad+quad(score[j,i-1],score[j,i+1])
        b=shift[1]+j-pad+quad(score[j-1,i],score[j+1,i])
        score[max(0,j-5):j+6,max(0,i-5):i+6]=-1.
        gap=peak-score.max()
        if gap<.07:return None
        x=np.average(np.arange(l,r),weights=power[l:r])+lo[0]
        pieces.append([x,a,b,peak,gap])
    a=np.array(pieces)
    if a[1,0]-a[0,0]<36 or abs(a[1,2]-a[0,2])>2.5:return None
    return a


def local_velocity(r,v):
    """Evaluate the independent background flow at the word, including zoom and roll."""
    if not len(v):return np.full((len(r),2),np.nan)
    f=r["frame"]
    prev=v[np.maximum(f-1,0)];foll=v[np.minimum(f,len(v)-1)]
    both=np.stack([prev,foll],axis=1)
    ok=(both[:,:,4]>=20)&(both[:,:,5]>=3)&np.isfinite(both[:,:,:4]).all(2)
    mu=np.where(ok[:,:,None],both[:,:,:4],0.).sum(1)/np.maximum(ok.sum(1),1)[:,None]
    linear=(mu[:,2]+1j*mu[:,3])/960.
    u=(mu[:,0]+1j*mu[:,1])+linear*(r['x']-959.5+1j*(r["y"]-539.5))
    return np.where(ok.any(1)[:,None],np.c_[u.real,u.imag],np.nan)

def linear_exposure(motion):
    """An even, centred, unit-mass PSF along a measured 2D background motion."""
    u,v=motion
    w,h=np.ceil(np.abs([u,v])*.5).astype(int)
    k=np.zeros((2*h+1,2*w+1),np.float32)
    t=np.linspace(-.5,.5,2*int(np.hypot(u,v)*3)+3)
    x=np.clip(u*t+w,0.,w*2)
    y=np.clip(v*t+h,0.,h*2)
    i=x.astype(int)
    j=y.astype(int)
    for dx in (0,1):
        for dy in (0,1):
            np.add.at(k,(np.minimum(j+dy,h*2),np.minimum(i+dx,w*2)),(1.-abs(i+dx-x))*(1.-abs(j+dy-y)))
    return k/k.sum()


def exposure_match(y,uv,split,hide,light,motion,*,pad=27):
    """Recheck a clipped or smeared template on a common image support."""
    from .ptz_profiles import footprint
    speed=np.linalg.norm(motion)
    if not np.isfinite(speed) or not 6.<=speed<=74.:return
    motion=np.asarray(motion)
    lo,hi=uv.min(0),uv.max(0)
    if min(hi-lo)<8 or np.prod(hi-lo)>250000:return
    shape=np.array(y.shape[::-1])
    # Keep the whole convolution support before trimming the fixed crop.
    guard=np.ceil(abs(motion)*.58).astype(int)+5
    origin=np.floor(lo).astype(int)-guard
    end=np.ceil(hi).astype(int)+guard+1
    l=np.maximum(np.floor(lo).astype(int)-4,pad)
    h=np.minimum(np.ceil(hi).astype(int)+5,shape-pad)
    size=h-l
    if size[0]<38 or size[1]<16 or size[0]<.5*(hi[0]-lo[0]):return
    if footprint((.5*(l+h))[None],.5*size,hide)[0]:return
    mask=np.zeros(tuple((3*(end-origin))[::-1]),np.uint8)
    cv2.fillPoly(mask,np.split(np.rint(3.*(uv-origin)+1.).astype(np.int32),split),255)
    mask=cv2.resize(mask,tuple(end-origin),interpolation=cv2.INTER_AREA)
    mask=cv2.GaussianBlur(mask,(7,7),1.25).astype(np.float32)
    begin,stop=l-origin,h-origin
    src=y[l[1]-pad:h[1]+pad,l[0]-pad:h[0]+pad].astype(np.float32)
    width,height=size
    records=[]
    for fraction in EXPOSURE_LEVELS:
        img=mask if fraction==0 else cv2.filter2D(mask,-1,linear_exposure(motion*fraction),borderType=cv2.BORDER_CONSTANT)
        patch=img[begin[1]:stop[1],begin[0]:stop[0]]
        if patch.std()<9.:continue
        score=cv2.matchTemplate(src,patch if light else -patch,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(i,j)=cv2.minMaxLoc(score)
        if min(i,j,pad*2-i,pad*2-j)<1:continue
        def quad(a,b):return np.clip(.5*(b-a)/max(1.e-8,2.*peak-a-b),-.5,.5)
        dx=i-pad+quad(score[j,i-1],score[j,i+1])
        dy=j-pad+quad(score[j-1,i],score[j+1,i])
        shoulder=max(6,int(abs(motion[0])*fraction/3))
        score[max(0,j-6):j+7,max(0,i-shoulder):i+shoulder+1]=-1.
        gap=peak-score.max()
        clear=not footprint((.5*(l+h)+[dx,dy])[None],.5*size,hide)[0]
        power=src[j:j+height,i:i+width].std()
        records.append([fraction,dx,dy,peak,gap,float(power),float(clear)])
    if records:return np.array(records)

EXPOSURE_LEVELS=(0.,.72,.84,.96,1.08)


def motion_checks(r,motion,trials,corrections,scores):
    """Require two neighbouring smear lengths with a stable, stronger peak.

    The initial and secondary scores at their original support are retained.
    No fitted error, shot identifier or future candidate enters this test.
    """
    require(trials.shape==(len(r),len(EXPOSURE_LEVELS),7) and motion.shape==(len(r),2),
            "invalid exposure readings")
    green=(np.isfinite(trials).all(2)&(trials[:,:,6]>0)&(trials[:,:,5]>=8.)
         &(trials[:,:,4]>=.09)&(trials[:,:,3]>=.78))
    values=trials[:,:,3]
    delta=trials[:,:,1:3]
    good=green[:,1:-1]&green[:,2:]&(np.linalg.norm(delta[:,1:-1]-delta[:,2:],axis=2)<=.7)
    quality=np.minimum(values[:,1:-1],values[:,2:])
    choice=np.where(good,quality,-1.).argmax(1)+1
    rows=np.arange(len(r))
    pair=trials[rows[:,None],choice[:,None]+np.arange(2)]
    check=good.any(1)
    best=pair[:,:,1:3].mean(1)
    ncc=pair[:,:,3].min(1)
    gap=pair[:,:,4].min(1)
    pre=np.where(green[:,0],values[:,0],-1.)
    usable=check&(ncc>=np.maximum(scores+.06,pre+.035))
    distance=np.linalg.norm(best-corrections,axis=1)
    conflict=check&~usable&(distance>2.)
    updated=np.where(usable[:,None],best,corrections)
    return dict(shift=updated,use=usable,conflict=conflict,checked=check,score=ncc,gap=gap,
                alternative=best,fraction=pair[:,:,0].mean(1),spread=distance)


def exposure_source(root,files):
    return dict(schema="rinkspace.print-exposure/1",inputs=digest(root/"inputs.json"),
                source=digest(root/"files.json"),motion=digest(files),
                levels=list(EXPOSURE_LEVELS),pad=27)

def regions(item,cfg,out,masks,path,extra,job,file,sha,motion_file=None,motion_sha=None):
    """Secondary crops at the identical PTS. The first pass remains immutable."""
    require(digest(file)==sha,"changed parent translation")
    a=arrays(file)
    w=nt.work_for(item,out,masks)
    f,c=item[5:7]
    policy=definitions(w,extra,job)
    boxes,clock=people(w,c.pts)
    require(np.array_equal(clock,c.pts) and digest(w["mask"])==str(a["mask"]),"different print masks")
    hud=list(w["hud"])+list(cfg["calibration"]["hud"])
    templates,xyz,_=contours(f,policy)
    loops={}
    for label,light,word,parts in templates:
        h=list(parts)
        for left in range(len(h)):
            for right in range(left+1,len(h)+1):
                span=h[left:right]
                groups=[q for key in span for q in parts[key]]
                ids=[np.arange(p[3].start,p[3].stop) for p in groups]
                loops[label,word["name"],"".join(span)]=light,np.concatenate(ids),np.cumsum(list(map(len,ids)))[:-1]
    selected=np.flatnonzero(a["readings"]["selected"])
    hits=a["readings"][selected]
    if motion_file is not None:
        require(digest(motion_file)==motion_sha,"changed exposure motion")
        with np.load(motion_file) as z:
            require(np.array_equal(z["pts"],c.pts) and str(z["camera"])==item[7] and
                    np.array_equal(z["tb"],w["tb"]) and str(z["mask"])==str(a["mask"]),"other moving image")
            motion=local_velocity(hits,z["velocity"])
        opt=np.full((len(hits),len(EXPOSURE_LEVELS),7),np.nan)
    require(np.array_equal(a["clock"],c.pts) and np.array_equal(a["pts"][selected],c.pts[hits["frame"]]),"different letter clock")
    bound=np.searchsorted(hits["frame"],np.arange(len(c.pts)+1))
    cut=np.full((len(hits),2,4),np.nan)
    test=np.full((len(hits),2,5),np.nan)
    room=np.full((len(hits),2),np.nan)
    if len(hits):
        for i,planes,_ in frames(w,c.pts):
            if bound[i]==bound[i+1]:continue
            hide=list(boxes[i])+hud
            for j in range(bound[i],bound[i+1]):
                z=hits[j]
                key=z["label"],z["word"],z["part"]
                if key not in loops:continue  # partial tail with its own cut test
                light,idx,split=loops[key]
                p=c.project(f.core,np.full(len(idx),i),xyz[idx])
                uv=p["uv"]
                require(not p["status"].any() and np.allclose(np.ptp(uv,axis=0),[z["width"],z["height"]],rtol=0,atol=.0001),
                        "changed print span")
                if motion_file is not None:
                    trials=exposure_match(planes[0],uv,split,hide,light,motion[j])
                    if trials is not None:
                        lookup=np.searchsorted(EXPOSURE_LEVELS,trials[:,0])
                        opt[j,lookup]=trials
                    continue
                room[j]=[uv[:,0].min(),1919.-uv[:,0].max()]
                if room[j].min()<24.:
                    v=edge_registration(planes[0],uv,split,hide,light,int(z["blur"]))
                    if v is not None:cut[j]=v
                t=windows(planes[0],uv,split,hide,light,z["dx"],z["dy"],int(z["blur"]))
                if t is not None:test[j]=t
    if motion_file is not None:
        save_arrays(path,indices=selected,pts=c.pts[hits["frame"]],parent=sha,original=motion_sha,
                    velocity=motion,trials=opt)
    else:save_arrays(path,indices=selected,pts=c.pts[hits["frame"]],parent=sha,cuts=cut,halves=test,room=room)
    return digest(path)


def detail(ctx,job,cfg,out,masks,workers,extra,*,reference=None,exposure=False):
    root=scan_root(out,reference)
    ref=reference_field(next(cv.items(ctx,job))[4],job,reference,extra) if reference else None
    target=root/("exposure" if exposure else "detail")
    target.mkdir(exist_ok=True)
    proof=read(root/"files.json")
    meta=read(root/"inputs.json")
    require(meta["definitions"]==extra and meta.get("reference")==reference,"different lettering sources")
    bind=dict(schema="rinkspace.print-windows/1",inputs=digest(root/"inputs.json"),source=digest(root/"files.json"),
              edge_pads=[26,36],half=.46)
    if exposure:
        bind=exposure_source(root,out/"continuous"/"files.json")
        motion=read(out/"continuous"/"files.json")
        require(set(motion)==set(proof),"missing background flow")
    if (target/"inputs.json").exists():require(read(target/"inputs.json")==bind,"different letter crops")
    else:save_json(target/"inputs.json",bind)
    file=target/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            path=target/name
            require(path.resolve().parent.parent==target,"invalid letter path")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed letter crop")
            else:
                args=(out/"continuous"/name,motion[name]) if exposure else ()
                pending[name]=pool.submit(regions,swap(item,ref),cfg,out,masks,path,extra,job,root/name,proof[name],*args)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%10==0:print("print windows",len(saved),flush=True)
    require(set(proof)==set(saved),"missing lettering crop")
    return saved

def local_pair(y0,y1,uv,width,height,v,hide0=(),hide1=()):
    """Two direct background comparisons centred on measured ink.

    Use independent flow only to centre the searches and compensate for
    local magnification and roll. No trajectory enters the peak selection.
    """
    from .ptz_profiles import footprint
    if v[4]<20 or v[5]<3 or not np.isfinite(v[:4]).all():return
    a,b=v[2:4]/960.
    R=np.array([[1.+a,-b],[b,1.+a]])
    shift=v[:2]+(R-np.eye(2))@(uv-[959.5,539.5])
    rows=[]
    pad=7
    for factor in (.78,1.6):
        size=np.clip(np.array([width,height])*factor,[46.,23.],[300.,92.])
        radius=size*.5
        lo=np.rint(uv-radius).astype(int)
        hi=np.rint(uv+radius).astype(int)
        p=uv+shift
        margin=np.minimum(np.minimum(p,uv),np.array(y0.shape[::-1])-1.-np.maximum(p,uv))-pad-3.
        lo=np.maximum(lo,np.ceil(uv-margin).astype(int))
        hi=np.minimum(hi,np.floor(uv+margin).astype(int))
        if min(hi-lo)<16 or hi[0]-lo[0]<30:return
        if footprint(uv[None],.5*(hi-lo)+2.,hide0)[0] or footprint(p[None],.5*(hi-lo)+2.,hide1)[0]:return
        y=y0[lo[1]:hi[1],lo[0]:hi[0]]
        if y.std()<6:return
        x=np.arange(lo[0]-pad,hi[0]+pad,dtype='f')[None]-float(uv[0])
        t=np.arange(lo[1]-pad,hi[1]+pad,dtype='f')[:,None]-float(uv[1])
        X=np.asarray(p[0]+R[0,0]*x+R[0,1]*t,dtype='f')
        Y=np.asarray(p[1]+R[1,0]*x+R[1,1]*t,dtype='f')
        if min(X.min(),Y.min())<1 or X.max()>=y1.shape[1]-1 or Y.max()>=y1.shape[0]-1:return
        z=cv2.remap(y1,X,Y,cv2.INTER_LINEAR)
        corr=cv2.matchTemplate(z,y,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(i,j)=cv2.minMaxLoc(corr)
        if min(i,j,2*pad-i,2*pad-j)<1:return
        def quad(l,r):return np.clip(.5*(r-l)/max(2.*peak-l-r,1.e-8),-.5,.5)
        dx=i-pad+quad(corr[j,i-1],corr[j,i+1])
        dy=j-pad+quad(corr[j-1,i],corr[j+1,i])
        sx=2.*peak-corr[j,i-1]-corr[j,i+1]
        sy=2.*peak-corr[j-1,i]-corr[j+1,i]
        corr[max(0,j-3):j+4,max(0,i-3):i+4]=-1.
        gap=peak-corr.max()
        delta=shift+R@np.array([dx,dy])
        rows.append([delta[0],delta[1],peak,gap,sx,sy])
    return np.array(rows)

def matched_words(r):
    """Return only adjacent presentations of the same fixed contour and ink."""
    prev={}
    pairs=[]
    for j,v in enumerate(r):
        key=v["label"],v["word"]
        if key in prev:
            i=prev[key]
            if (r["frame"][i]+1==v["frame"] and r["part"][i]==v["part"] and
                r["path"][i]==v["path"] and r["station"][i]==v["station"]):pairs.append((i,j))
        prev[key]=j
    return np.array(pairs,int).reshape(-1,2)


def pair_quality(measured):
    peak=measured[:,:,2].min(1)
    margin=measured[:,:,3].min(1)
    sharp=measured[:,:,4:].min((1,2))
    gap=np.linalg.norm(measured[:,0,:2]-measured[:,1,:2],axis=1)
    good=np.isfinite(measured).all((1,2))&(peak>=.90)&(margin>=.006)&(sharp>.0012)&(gap<=.8)
    mass=np.where(good,np.minimum(1.,sharp/.006)*np.minimum(1.,margin/.03)/(1.+(gap/.46)**2),0.)
    return good,mass


def reading_source(out):
    root=out/"letters"
    initial=read(root/"files.json")
    detail=detail_source(root,initial)
    exposure=bind_exposure(root,out/"continuous"/"files.json",initial)
    bind={str(p.relative_to(out).as_posix()):digest(p) for stage in (root,root/"detail",root/"exposure")
          for p in (stage/"files.json",stage/"inputs.json")}
    bind["continuous/files.json"]=digest(out/"continuous"/"files.json")
    return (initial,detail,exposure),bind


def observation(item,out,proof):
    root=out/"letters"
    n=item[0]+"/"+item[1]+".npz"
    initial,detail,exposure=proof
    require(digest(root/n)==initial[n],"changed word parent")
    a=arrays(root/n)
    d=window_rows(root,n,a,detail)
    d=exposure_rows(root,n,exposure,d)
    r,s,xyz,uv=measured(item,a)
    info=validation_readings(r,d)
    xy=uv-np.c_[r["dx"],r["dy"]]+info["value"]
    require(np.isfinite(xy).all() and np.isfinite(xyz).all(),"invalid print ray")
    return r,s,xyz,xy,info



def window_links(r,clock,tb,ms):
    """Exact integer-PTS intervals. Intermediate text may be obscured."""
    if not ms:return matched_words(r)
    require(isinstance(ms,int) and 0<ms<=250 and len(tb)==2 and min(tb)>0
            and (np.diff(clock)>0).all(),"invalid comparison window")
    duration,remainder=divmod(int(tb[1])*ms,1000*int(tb[0]))
    require(duration>0 and remainder==0,"window not representable at the original time base")
    seen={}
    result=[]
    for j,v in enumerate(r):
        t=int(clock[v["frame"]])
        key=v["label"],v["word"],v["part"],v["path"],v["station"]
        i=seen.get((key,t-duration))
        if i is not None:result.append((i,j))
        seen[key,t]=j
    return np.asarray(result,int).reshape(-1,2)


def composed_velocity(v):
    """Compose independent image similarities only to centre a fresh correlation."""
    require(len(v) and v.ndim==2 and v.shape[1]==6,"missing flow initialization")
    if len(v)==1:return v[0]
    offset=0j
    turn=1.+0j
    for row in v:
        a=1.+complex(row[2],row[3])/960.
        offset=offset*a+complex(row[0],row[1])
        turn*=a
    return np.r_[offset.real,offset.imag,(turn.real-1.)*960.,turn.imag*960.,v[:,4:].min(0)]


def track_folder(out,ms):
    return out/"letters"/("local" if not ms else "lag_%dms"%ms)


def track_meta(inputs,ms):
    result=dict(schema="rinkspace.print-tracks/1",sources=inputs)
    if ms:result["lag_ms"]=ms
    return result


def paired_motion(item,cfg,out,masks,path,proof,flow,ms=0):
    n=item[0]+"/"+item[1]+".npz"
    r,_,_,xy,_=observation(item,out,proof)
    w=nt.work_for(item,out,masks)
    c=item[6]
    masks_,clock=people(w,c.pts)
    require(np.array_equal(clock,c.pts) and digest(out/"continuous"/n)==flow[n],"changed source of local motion")
    with np.load(out/"continuous"/n)as z:
        require(np.array_equal(c.pts,z["pts"]) and str(z["mask"])==digest(w["mask"]) and
                str(z["camera"])==item[7] and np.array_equal(w["tb"],z["tb"]),"changed word motion clock")
        velocity=z["velocity"]
    hud=list(w["hud"])+list(cfg["calibration"]["hud"])
    links=window_links(r,c.pts,w['tb'],ms)
    i,j=links.T
    before=r["frame"][i]
    offsets=np.searchsorted(r["frame"][j],np.arange(len(c.pts)+1))
    measured=np.full((len(i),2,6),np.nan)
    speed=np.full(len(i),np.nan)
    if len(i):
        queue={}
        need=set(before)
        gap=int((r["frame"][j]-before).max())
        for t,pix,_ in frames(w,c.pts):
            if offsets[t]<offsets[t+1]:
                start=int(before[offsets[t]])
                require(start in queue and masks_[start] and masks_[t] and
                        (before[offsets[t]:offsets[t+1]]==start).all(),"unverified pair")
                interval=velocity[start:t]
                prior=composed_velocity(interval)
                for h in range(offsets[t],offsets[t+1]):
                    a=r[i[h]]
                    reply=local_pair(queue[start],pix[0],xy[i[h]],a["width"],a["height"],prior,
                                       list(masks_[start])+hud,list(masks_[t])+hud)
                    if reply is not None:measured[h]=reply
                    if ms:speed[h]=np.linalg.norm(interval[:,:4],axis=1).max()
            if t in need:queue[t]=pix[0].copy()
            queue.pop(t-gap,None)
    good,mass=pair_quality(measured)
    save_arrays(path,original=proof[0][n],flow=flow[n],links=links,pts=c.pts[before],
          following=c.pts[r["frame"][j]],measured=measured,good=good,mass=mass,clock=c.pts,tb=w["tb"],camera=item[7],
          **(dict(peak_speed=speed,ms=ms) if ms else {}))
    return digest(path)


def local_tracks(ctx,job,cfg,out,masks,workers,*,ms=0):
    proof,inputs=reading_source(out)
    root=track_folder(out,ms)
    root.mkdir(exist_ok=True)
    meta=track_meta(inputs,ms)
    if (root/"inputs.json").exists():require(meta==read(root/"inputs.json"),"changed local measurements")
    else:save_json(root/"inputs.json",meta)
    manifest=root/"files.json"
    saved=read(manifest) if manifest.exists() else {}
    flow=read(out/"continuous"/"files.json")
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            path=root/name
            require(path.resolve().parent.parent==root,"invalid local pair path")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed local tracks")
            else:pending[name]=pool.submit(paired_motion,item,cfg,out,masks,path,proof,flow,ms)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(manifest,saved)
            if len(saved)%10==0:print("independent word flow",len(saved),flush=True)
    require(set(proof[0])==set(saved),"missing local tracks")
    return saved


def local_source(out,ms=0):
    proof,bind=reading_source(out)
    root=track_folder(out,ms)
    manifest=read(root/"files.json")
    require(read(root/"inputs.json")==track_meta(bind,ms)
            and set(manifest)==set(proof[0]),"local pair input mismatch")
    bind.update({(root/key).relative_to(out).as_posix():digest(root/key) for key in ("inputs.json","files.json")})
    return (proof,read(out/"continuous"/"files.json"),manifest),bind


def local_data(item,out,source,ms=0):
    proof,flow,manifest=source
    n=item[0]+"/"+item[1]+".npz"
    r,s,xyz,xy,info=observation(item,out,proof)
    path=track_folder(out,ms)/n
    require(manifest[n]==digest(path),"changed local pair")
    a=arrays(path)
    c=item[6]
    i,j=a["links"].T
    require(str(a["original"])==proof[0][n] and str(a["flow"])==flow[n] and
            str(a["camera"])==item[7] and np.array_equal(a["tb"],item[4]["tb"]) and
            np.array_equal(a["clock"],c.pts) and int(a.get("ms",0))==ms and np.array_equal(a["links"],window_links(r,c.pts,item[4]["tb"],ms))
            and np.array_equal(a["pts"],c.pts[r["frame"][i]])
            and np.array_equal(a["following"],c.pts[r["frame"][j]]) and
            np.array_equal(xyz[i],xyz[j]),"different physical address for local pair")
    good,mass=pair_quality(a["measured"])
    require(np.array_equal(good,a["good"]) and np.allclose(mass,a["mass"],rtol=0.,atol=1.e-10),
            "altered motion support")
    return r,s,xyz,xy,info,a


def motion_errors(item,cam,out,source,ms=0,*,field=None):
    r,s,xyz,xy,info,a=local_data(item,out,source,ms)
    i,j=a["links"].T
    if not len(i):return []
    base=np.c_[r["x"],r["y"]]
    if field is not None:
        from ..session.ptz_installation import words
        xyz=words(field,r["label"],xyz)
    p=cam.project(item[5].core,r["frame"],xyz)
    require(not p["status"].any() and np.array_equal(cam.pts,item[6].pts),"missing local anchor")
    z=a["measured"]
    delta=z[...,:2].mean(1)
    crop_gap=np.linalg.norm(z[:,0,:2]-z[:,1,:2],axis=1)
    old=base[j]-base[i]-delta
    new=p["uv"][j]-p["uv"][i]-delta
    text=xy[j]-xy[i]-delta
    speed=np.linalg.norm(delta,axis=1)
    quality=z[:,:,2:].min(1)
    rate=a.get("peak_speed",speed)
    return [dict(programme=item[0],shot=item[1],mount=item[2],label=str(r["label"][k]),
                 word=str(r["word"][k]),part=str(r["part"][k]),previous=int(a["pts"][h]),pts=int(a["following"][h]),
                 stable=int(info["stable"][k] and info["stable"][j[h]]),
                 good=int(a["good"][h]),weight=a["mass"][h],ncc=quality[h,0],margin=quality[h,1],
                 sharp=min(quality[h,2:]),crop_difference=crop_gap[h],motion=speed[h],speed=rate[h],
                 dx=delta[h,0],dy=delta[h,1],word_disagreement=np.hypot(*text[h]),
                 before=np.hypot(*old[h]),after=np.hypot(*new[h]),
                 before_x=old[h,0],before_y=old[h,1],after_x=new[h,0],after_y=new[h,1])
            for h,k in enumerate(i)]


def local_audit(ctx,job,cfg,out,trial,dest,workers,*,ms=0):
    from .ptz_line_report import installed,change
    source,bind=local_source(out,ms)
    state=np.array(read(trial/"proposal.json")["state"])
    def one(item):
        name=item[0]+"/"+item[1]+".npz"
        cam,_=installed(ctx,cfg,item,trial/"fit"/name,state)
        return motion_errors(item,cam,out,source,ms)
    with ThreadPoolExecutor(workers) as pool:
        result=[row for batch in pool.map(one,cv.items(ctx,job)) for row in batch]
    groups=defaultdict(list)
    for row in result:
        if not row["good"]:continue
        measures=["local"]
        if row["speed"]<=1.5:measures.append("steady")
        if row["speed"]>=20.:measures.append("fast")
        for pgid in ("all",row["programme"]):
            for label in ("all",row["label"]):
                for measure in measures:groups[pgid,label,measure].append([row["before"],row["after"]])
    metrics=[dict(programme=pgid,label=label,measure=measure,**change(np.asarray(v)))
             for (pgid,label,measure),v in sorted(groups.items())]
    prefix=track_folder(out,ms).name
    csv_file(dest/(prefix+"_displacement.csv"),result)
    csv_file(dest/(prefix+"_scores.csv"),metrics)
    return dict(proof=bind,links=len(result),accepted=sum(r["good"] for r in result),
            scores=[r for r in metrics if r["programme"]==r["label"]=="all"])


def motion_landmarks(item,out,source,*,absolute=False):
    """Independent local displacements survive a constant artwork error.

    A crop is only a source of relative motion. Absolute data, when enabled,
    come from the separate alignment of the projected word with the image.
    Give all visible words at one exposure at most one vote per coordinate.
    """
    r,s,xyz,xy,info,a=local_data(item,out,source)
    def rows(ids,uv,base,mass,relative):
        frame=r["frame"][ids]
        total=np.bincount(frame,mass)
        for k,normal in enumerate(np.eye(2)):
            yield dict(frame=frame,xyz=xyz[ids],n=np.broadcast_to(normal,uv.shape),
                       uv=uv,base=base[:,k],mass=mass/np.maximum(1.,total[frame]),relative=relative)
    use=a["good"]
    if use.any():
        i,j=a["links"][use].T
        aim=np.c_[r["x"],r["y"]]
        d=a["measured"][use,:,:2].mean(1)
        for z in rows(i,d,aim[j]-aim[i]-d,a["mass"][use],True):
            yield "ink_motion",z
    if absolute:
        i=np.flatnonzero(info["stable"])
        if len(i):
            mass=np.clip((info["score"][i]-.68)/.25,.1,1.)*np.minimum(1.,info["gap"][i]/.25)
            yield from zip(("ink_x","ink_y"),rows(i,xy[i],-info["value"][i],mass,False))


def word_anchors(item,out,proof,observed=None):
    """Direct translations with scale-aware reliability at the original station.

    The conditioning of the original surface Jacobian is independent of the
    trial camera. In a grazing view a tiny radial error can mimic a large
    tangential displacement. Keep both measured coordinates and reduce the
    leverage of this patch on the common pose.
    """
    r,s,xyz,xy,info=observed if observed is not None else observation(item,out,proof)
    i=np.flatnonzero(info["stable"])
    if not len(i):return
    w,f,c=item[4:7]
    _,_,J=projected(f,c,r[i],s[i],xyz[i],xy[i],w["metres"])
    condition=np.linalg.cond(J)
    mass=np.clip((info["score"][i]-.68)/.25,.1,1.)*np.minimum(1.,info["gap"][i]/.25)
    mass*=np.clip((2./np.maximum(condition,1.))**2,.035,1.)
    frame=r["frame"][i]
    mass/=np.maximum(1.,np.bincount(frame,mass)[frame])
    return dict(frame=frame,xyz=xyz[i],uv=xy[i],reference=info["value"][i],mass=mass,
                index=i,label=r["label"][i],word=r["word"][i],condition=condition)


def separated_words(frame,xy,*,span=450.):
    """Farthest two print anchors in each exposure, at most one scale check."""
    require(xy.shape==(len(frame),2) and np.isfinite(xy).all() and span>0.,"invalid word span")
    order=np.lexsort((xy[:,0],frame))
    _,first,count=np.unique(frame[order],return_index=True,return_counts=True)
    i,j=order[first],order[first+count-1]
    active=xy[j,0]-xy[i,0]>=span
    return i[active],j[active]


def spatial_words(item,out,proof,category):
    anchors=word_anchors(item,out,proof)
    if anchors is None:return
    count=len(anchors["frame"])
    i=np.tile(np.arange(count),2)
    ink=np.arange(2*count)<count
    return dict(frame=anchors["frame"][i],xyz=anchors["xyz"][i],uv=anchors["uv"][i],
                n=np.eye(2)[(~ink).astype(int)],base=anchors["reference"].T.ravel(),
                mass=anchors["mass"][i],label=anchors["label"][i],kind=np.full(len(i),category),
                index=anchors["index"][i],ink=ink)


def word_separation(probe):
    """Sparse incidence rows for the horizontal difference of projected words."""
    from scipy import sparse
    n=len(probe["base"])
    ids=np.flatnonzero(probe["ink"])
    i,j=separated_words(probe["frame"][ids],probe["uv"][ids])
    i,j=ids[i],ids[j]
    m=len(i)
    idx=np.arange(m)
    mass=np.minimum(probe["mass"][i],probe["mass"][j])
    A=sparse.csr_matrix((np.r_[-np.ones(m),np.ones(m)]/np.sqrt(2.),(np.tile(idx,2),np.r_[i,j])),shape=(m,n))
    return A,mass
