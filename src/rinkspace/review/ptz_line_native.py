"""Native exposure scans for continuous PTZ, with the original audit addresses kept separately."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ptz_arc_review as ar, ptz_circle_metric as mt, ptz_circle_scale as cs, ptz_circle_views as cv
from . import ptz_line_controls as lc,ptz_line_replay as lr
from .ptz_audit import save_json
from .ptz_geometry import on_ice
from .ptz_inputs import digest,frames,read,require
from .ptz_observations import yellow_exit
from .ptz_pixels import people
from .ptz_profiles import STEPS,footprint
from .ptz_replay import arrays
from ..session import ptz_line_fit as lf
from ..session.ptz_experiment import save_arrays


def anchor_grid(f,c,b,ids,history):
    """Current addresses only. No selection by signed distance to the solution."""
    frame=b.a["frame"][ids]
    code=b.a["path"][ids]
    if not history:
        uv=b.a["uv"][ids]
        cell=frame*24+(uv[:,0].clip(0,1919)//80).astype(int)
        order=np.argsort(abs(uv[:,0]%80.-40.))
        pick=order[np.unique(cell[order],return_index=True)[1]]
        frame,code,ids=(a[pick] for a in (frame,code,ids))
    xyz=np.empty((len(ids),3))
    axis=np.empty_like(xyz)
    for pid in np.unique(code):
        j=np.flatnonzero(code==pid)
        xyz[j],axis[j]=f.at(f.keys[pid],b.station[ids[j]])
    p=c.project(f.core,frame,xyz,jac=True)
    require(not p["status"].any(),"anchor origin")
    labels=np.asarray([f.paths[k]["label"] for k in f.keys])
    q=dict(frame=frame,idx=ids,labels=labels[code],xyz=xyz)
    if not history:
        t=np.einsum("nij,nj->ni",p["jacobian_xyz"],axis)
        n=t[:,::-1]*[-1.,1.]
        n/=np.maximum(1.e-10,np.linalg.norm(n,axis=1)[:,None])
        n*=np.where(n[:,1:]>0,1.,-1.)
        return dict(**q,uv=p["uv"],norm=n,raw=np.zeros((len(ids),2,3,2,65),np.uint8),
                    flags=np.ones(len(ids),np.uint8))
    param=np.array([f.paths[f.keys[j]]["parameters"][:4] for j in code])
    uv=b.a["uv"][ids]
    origin,n,good,norm,error=ar.neighbours(f,c,frame,xyz,param,uv)
    delta=np.linalg.norm(uv-p["uv"]-error[:,None]*norm,axis=1)
    good &= ((delta<1.) & (abs(abs(error)-abs(b.base_error[ids]))<.02))[:,None,None]
    nearest,rival=cv.competitors(f,c,labels[code],frame,uv)
    return dict(**q,uv=uv,origin=origin,n=n,norm=norm,base=error,nearest=nearest,rival=rival,
                flags=np.where(good,0,1).astype(np.uint8),raw=np.zeros((*good.shape,3,STEPS.shape[1]),np.uint8))


def yellow(planes,origin,n,boxes):
    """Colour evidence independent of the input yellow-band detector."""
    delta=abs(n)*67.+abs(n[:,::-1])*9.+3.
    good=((origin-delta>=0)&(origin+delta<[1920,1080])).all(1) & (n[:,1]>.75)
    good &= ~footprint(origin,delta,boxes)
    m=n[good]
    raw=np.zeros((len(origin),2,3,2,65),np.uint8)
    if len(m):
        anchor=origin[good,None,None,None]+m[:,None,None,None]*np.array([-3.,3.])[None,:,None,None,None]
        uv=anchor+m[:,None,None,None,::-1]*[-1.,1.]*np.array([0.,-9.,9.])[None,None,:,None,None]
        grid=uv+m[:,None,None,None]*np.arange(-64,65,2)[None,None,None,:,None]
        grid=((grid.reshape(-1,65,2)-.5)*.5).astype("f")
        for j,v in enumerate(planes[1:]):
            raw[good,:,:,j]=cv2.remap(v,grid,None,cv2.INTER_LINEAR).reshape(-1,2,3,65)
    return raw,np.where(good,3,2)


def read_yellow(a):
    use=np.flatnonzero(a["flags"]==3)
    if not len(use):return use,np.empty(0),{}
    chroma=a["raw"][use,:,:,1].astype("f")-a["raw"][use,:,:,0]
    values,valid=yellow_exit(chroma.reshape(-1,65))
    values=values.reshape(-1,2,6)
    x=values[:,:,0]+[-3.,3.]
    good=valid.reshape(-1,2).all(1)&(np.ptp(x,axis=1)<=1.5)
    return use[good],x.mean(1)[good],dict(index=use,measurements=values,used=good)


def sample_history(a,planes,sl,boxes):
    centre=a["origin"][sl].reshape(-1,2)
    n=a["n"][sl].reshape(-1,2)
    span=abs(n)*24.+2.
    safe=((centre-span>0)&(centre+span<[1919,1079])).all(1)
    safe &= ~footprint(centre,span,boxes)
    flags=a["flags"][sl]
    flags |= np.where(safe,0,4).reshape(flags.shape).astype(np.uint8)
    valid=np.flatnonzero(flags.ravel()==0)
    if not len(valid):return
    grid=(centre[valid,None]+n[valid,None]*STEPS).astype("f")
    raw=a["raw"][sl].reshape(-1,3,STEPS.shape[1])
    for j,v in enumerate(planes):
        raw[valid,j]=cv2.remap(v,grid if not j else (grid-.5)*.5,None,cv2.INTER_LINEAR)


def windows(w,c,clock,grids,boxes,mask,it):
    """One decode for all materials. A missing native mask never becomes a clear reading."""
    slices={}
    for key,a in grids.items():
        require((np.diff(a["frame"])>=0).all(),"unordered capture")
        slices[key]=np.searchsorted(a["frame"],np.r_[clock,clock[-1]+1])
    for i,t in enumerate(clock):
        j,planes,_=next(it)
        require(t==j,"misaligned source clock")
        allowed=mask[t]==c.pts[t] and bool(boxes[t])
        for key,a in grids.items():
            start,end=slices[key][i:i+2]
            if start==end:continue
            sl=slice(start,end)
            if not allowed:
                if key=="history":a["flags"][sl]|=2
                else:a["flags"][sl]=1
                continue
            hide=boxes[t]+w["hud"]
            if key=="history":
                sample_history(a,planes,sl,hide)
            else:
                method=yellow if key=="yellow" else cv.window
                a["raw"][sl],a["flags"][sl]=method(planes,a["uv"][sl],a["norm"][sl],hide)



def other_marks(f,paths,labels):
    """Remaining line carriers and complete measured colour boundaries. No centre dots."""
    remaining=[v for v in f.paths.values() if v["layer"]=="ice" and v["label"] not in paths
               and v["label"] not in labels]
    lines={v["label"] for v in remaining if v["kind"]==0}
    arcs=[v["label"] for v in remaining if v["kind"]==1 and v["label"].endswith(
          (":centreline",":inner",":middle",":outer"))]
    require(lines and arcs,"empty neighbouring paint inventory")
    return lines,arcs


def original_stripes(f,b,ids):
    """Reread actual packet addresses, including every difficult or low-contrast line."""
    a=b.a
    code=a["path"][ids]
    normals=b.normal[ids]
    labels=np.asarray([f.paths[h]["label"] for h in f.keys])
    require(np.allclose(np.linalg.norm(normals,axis=1),1.,atol=1.e-5),"bad line normals")
    return dict(idx=ids,frame=a["frame"][ids],label=code,labels=labels,uv=a["uv"][ids],
                norm=normals,base=b.base_error[ids],station=b.station[ids],
                raw=np.zeros((len(ids),2,5,cv.pq.W),np.uint8),flags=np.zeros(len(ids),np.uint8))


def stripe_evidence(f,c,z):
    if not (z["flags"]==3).any():return dict(index=np.empty(0,int))
    q=cv.readout(z,all_lines=True)
    ix=q["index"][q["used"]]
    if not len(ix):return q
    frame=z["frame"][ix]
    xy=z["uv"][ix]+q["centre"][q["used"],None]*z["norm"][ix]
    ice,inv=on_ice(f.core,c,frame,xy)
    labels=z["labels"][z["label"][ix]]
    nearest,rival=cv.competitors(f,c,labels,frame,xy)
    centre=np.full(len(ix),"",dtype=z["labels"].dtype)
    depth=np.full(len(ix),np.inf)
    for v in f.paths.values():
        if v["layer"]!="ice" or v["kind"]!=1 or not v["label"].endswith(":outer"):continue
        x,y,_,r=v["parameters"][:4]
        d=np.linalg.norm(ice-[x,y],axis=1)-r
        inside=d<depth
        centre[inside]=v["label"]
        depth[inside]=d[inside]
    return dict(**q,xy=xy,ice=ice,nearest=nearest,rival=rival,house=centre,depth=depth,
                scale=np.linalg.norm(np.einsum("nij,nj->ni",inv,z["norm"][ix]),axis=1))

def grids_for(f,c,w,b,clock,paths,labels,arc_ids,foot_ids,stripe_ids=None):
    lines,segments,z=cs.line_grid(f,c,w["metres"],np.zeros(2),clock,reach=36.,labels=paths)
    params=cv.layout(f,labels)
    circles=cv.circle_grid(f,c,params,w["metres"],clock=clock)
    corner=mt.corner_grid(f,c,clock) if stripe_ids is None else None
    items={"arc":(labels,params,circles),"line":(lines,segments,z)}
    if corner is not None:items["corner"]=corner
    grids={}
    for k,(names,p,v) in items.items():
        if len(v["frame"]):
            grids[k]=dict(**v,labels=np.asarray(names),params=p,flags=np.zeros(len(v["frame"]),np.uint8),
                          raw=np.zeros((len(v["frame"]),2,5,cv.pq.W),np.uint8))
    for k,ids in (("history",arc_ids),("yellow",foot_ids)):
        i,j=np.searchsorted(b.a["frame"][ids],[clock[0],clock[-1]+1])
        if i!=j:grids[k]=anchor_grid(f,c,b,ids[i:j],k=="history")
    if stripe_ids is not None:
        i,j=np.searchsorted(b.a["frame"][stripe_ids],[clock[0],clock[-1]+1])
        if i!=j:grids["stripe"]=original_stripes(f,b,stripe_ids[i:j])
    return grids


def observations(f,c,w,grids,record):
    pieces=[]
    def add(kind,z,i,uv,n,xyz,y,label,ref,*,angle=False,confirmed=False,direct=True,shift=0.):
        count=len(i)
        if not count:return
        def arr(x,dtype):
            return np.broadcast_to(np.asarray(x,dtype=dtype),(count,))
        frame=z["frame"][i]
        pieces.append(dict(kind=arr(kind,np.uint8),frame=frame,pts=c.pts[frame],label=label,
                           uv=uv,n=n,xyz=xyz,base=y,id=ref,angle=arr(angle,bool),shift=arr(shift,float),
                           direct=arr(direct,bool),confirmed=arr(confirmed,bool)))
    for key,z in grids.items():
        flags=z["flags"]
        q={}
        if key=="line":
            q=cs.line_evidence(w,f,c,z)
            if "clean" in q:
                j,metric,far=lc.cuts(z,q)
                ix=metric|far
                i=j[ix]
                y=q["centre"][q["used"]][ix]
                s={k:z[k][i] for k in ("label","frame","uv","norm","pts","gain")}
                s.update(aligned=np.zeros(len(i),bool),px=y,metric=metric[ix],xy=q["ice"][ix]*w["metres"],
                         amp=q["measurements"][q["used"]][ix,:,1].mean(1),colour=q["colour"][q["used"]][ix],
                         spread=abs(np.diff(q["measurements"][q["used"]][ix,:,0],axis=1)).ravel(),
                         width=q["measurements"][q["used"]][ix,:,2].mean(1))
                list(lc.segments(z,s,dict(programme="",shot="",mount="",archive=False)))
                add(np.where(metric[ix],lr.LINE,lr.REMOTE),z,i,q["xy"][ix],s["norm"],z["world"][i],
                    y,z["labels"][s["label"]],i,angle=s["aligned"])
        elif key=="arc" and (flags==3).any():
            q=cv.readout(z)
            if q["used"].any():
                v=cv.clearance(f,c,z,q)
                j=v["index"]
                names=z["labels"][z["label"][j]]
                band=np.char.endswith(names,":centreline")
                width=q["measurements"][q["used"],:,2].mean(1)
                clean=(~v["inside"])&(v["nearest"]>=np.where(band,.5*width+4.,7.))
                ok=clean&np.isfinite(v["radius"])&(z["radial"][j]>=.16)
                i=j[ok]
                y=q["centre"][q["used"]][ok]
                normal=z["norm"][i]
                uv=z["uv"][i]+normal*y[:,None]
                p=z["params"][z["label"][i]]
                t=z["sector"][i]*2*np.pi/cv.ANGLES
                xyz=p[:,:3].copy()
                xyz[:,:2]+=np.c_[np.cos(t),np.sin(t)]*p[:,3,None]
                add(lr.ARC,z,i,uv,normal,xyz,y,names[ok],z["sector"][i])
                q.update(accepted=ok,nearest=v["nearest"],branch=v["branch_px"])
        elif key=="history":
            q=ar.photometry(z)
            i=np.arange(len(z["frame"]))
            add(lr.HISTORY,z,i,z["uv"],z["norm"],z["xyz"],z["base"],z["labels"],z["idx"],
                direct=q["clean"],confirmed=q["corroborated"],shift=q["shift"])
        elif key=="corner":
            pairs=mt.panel_corners(z)
            if pairs:
                j,delta=map(np.asarray,zip(*pairs))
                i=np.repeat(j,2)
                tag=z["label"][i]
                add(lr.CORNER,z,i,np.repeat(z["corner"][j]+delta,2,axis=0),np.tile(np.eye(2),(len(j),1)),
                    z["params"][tag,0],delta.ravel(),z["labels"][tag],tag)
                q.update(index=j,shift=delta)
        elif key=="stripe":
            q=stripe_evidence(f,c,z)
        elif key=="yellow":
            i,y,q=read_yellow(z)
            add(lr.BOARD,z,i,z["uv"][i]+z["norm"][i]*y[:,None],z["norm"][i],z["xyz"][i],
                y,z["labels"][i],z["idx"][i])
        # Retain every failed gate, pack only acquired profiles, and keep
        # addresses in unfiltered station order for inspection.
        mask=flags==0 if key=="history" else flags==3
        saved={h:v for h,v in z.items() if h not in ("origin","n","raw")}
        saved["samples"]=z["raw"][mask]
        record.update({key+"_"+h:v for h,v in saved.items()})
        record.update({key+"_read_"+h:v for h,v in q.items()})
    return pieces

def work_for(item,out,masks):
    pg,k,m,primary,w,f,c,sha=item
    if not primary:
        mask=out/"occlusion"/(pg+".npz")
        require(digest(mask)==masks[pg]["sha"] and w["source_sha256"]==masks[pg]["source"],"mask identity")
        w=dict(w,mask=str(mask))
    return w


def capture(base,cfg,item,out,masks,folder,*,extend=False):
    pg,k,m,primary,_,f,c,sha=item
    w=work_for(item,out,masks)
    labels=cfg["labels"]+cfg["control"][1:]
    paths=set().union(*(cfg[h] for h in ("focus","carriers","transverse","nearby")))
    b=lf.restore(base,cfg,item)[0].b
    names=np.array([f.paths[h]["label"] for h in f.keys])
    a=b.a
    n=b.n_current
    def ids_for(tags):
        j=np.flatnonzero(~a["fixed"][:n]&np.isin(names[a["path"][:n]],tags))
        return j[np.argsort(a["frame"][j],kind="stable")]
    stripe_ids=None
    if extend:
        paths,labels=other_marks(f,paths,labels)
        stripe_ids=ids_for([p["label"] for p in f.paths.values() if p["layer"]=="ice" and p["kind"]==0])
    arc_ids=ids_for(labels)
    foot_ids=ids_for(["board.bottom"]) if not extend else np.empty(0,int)
    dest=folder/pg/k
    require(dest.resolve().parent.parent==folder,"invalid native output")
    dest.mkdir(exist_ok=True,parents=True)
    pieces=[]
    receipts={}
    boxes,mask=people(w,c.pts)
    require(np.array_equal(c.pts,mask),"incomplete native mask clock")
    it=frames(w,c.pts)
    for start in range(0,len(c.pts),128):
        clock=np.arange(start,min(start+128,len(c.pts)))
        grids=grids_for(f,c,w,b,clock,paths,labels,arc_ids,foot_ids,stripe_ids)
        windows(w,c,clock,grids,boxes,mask,it)
        record=dict(pts=c.pts[clock],source=w["source_sha256"],camera=sha,tb=w["tb"])
        part=observations(f,c,w,grids,record)
        path=dest/(str(start)+".npz")
        save_arrays(path,**record)
        receipts[path.name]=digest(path)
        pieces.extend(part)
    it.close()
    header=dict(clock=c.pts,source=sha,source_sha256=w["source_sha256"],mask=digest(w["mask"]),tb=w["tb"])
    output=folder/pg/(k+".npz")
    if pieces:
        z={h:np.concatenate([v[h] for v in pieces]) for h in pieces[0]}
        j=np.flatnonzero(np.isin(z["kind"],[lr.ARC,lr.HISTORY]))
        z["branch"]=np.full(len(z["frame"]),np.inf)
        if len(j):
            ice,inv=on_ice(f.core,c,z["frame"][j],z["uv"][j])
            centre={p["label"]:p["parameters"][:2] for p in f.paths.values() if p["kind"]==1}
            z["branch"][j]=cv.branch_distance(ice,inv,np.asarray([centre[h] for h in z["label"][j]]),z["n"][j])
        require(np.array_equal(np.sort(z["id"][z["kind"]==lr.HISTORY]),np.sort(arc_ids)),"missing historic addresses")
        counts=np.bincount(z["kind"],minlength=6)
        save_arrays(output,**header,**z)
    else:
        require(not len(arc_ids),"missing historic scan")
        counts=np.zeros(6,int)
        save_arrays(output,**header,base=np.empty(0))
    return dict(files=receipts,sha=digest(output),count=counts.tolist(),frames=len(c.pts),missing=sum(not t for t in boxes))


def collect(ctx,job,base,cfg,out,masks,workers,*,extend=False):
    folder=out/("neighbours" if extend else "native")
    folder.mkdir(exist_ok=True)
    key=dict(schema="rinkspace.native-controls/1",profile=digest(out/"scan"/"inputs.json"),
             masks=digest(out/"occlusion"/"files.json"),labels=cfg["labels"],control=cfg["control"])
    if extend:key.update(schema="rinkspace.neighbouring-paint/1",reference=digest(out/"native"/"sources.json"))
    if (folder/"inputs.json").exists():
        require(read(folder/"inputs.json")==key,"native scan inputs changed")
    else:
        save_json(folder/"inputs.json",key)
    path=folder/"sources.json"
    seen=read(path) if path.exists() else {}
    pending={}
    planned=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            planned.add(name)
            if name in seen:
                info=seen[name]
                require(digest(folder/name)==info["sha"] and
                        all(digest(folder/pg/k/f)==s for f,s in info["files"].items()),"changed native captures")
            else:
                pending[name]=pool.submit(capture,base,cfg,item,out,masks,folder,extend=extend)
        for name,t in pending.items():
            info=t.result()
            seen[name]=info
            save_json(path,seen)
            print("native controls",len(seen),name,info["count"],flush=True)
    require(set(seen)==planned,"different native shot list")
    return seen


def raw_step(left,right,before,after):
    """Separate measured background displacement from curvature of the fitted spline."""
    def mask(boxes):
        a=np.full_like(left,255)
        # Score and timer graphics are not part of the moving scene.
        a[:275,:580]=0
        a[:146,1510:]=0
        a[900:,1510:]=0
        for box in boxes:
            x,y,r,b=np.rint(box).astype(int)
            a[max(0,y-15):b+15,max(0,x-15):r+15]=0
        return a
    points=cv2.goodFeaturesToTrack(left,620,.00035,11,mask=mask(before),blockSize=7)
    missing=np.r_[np.full(4,np.nan),0.,0.]
    if points is None:return missing,np.empty((0,9))
    p=points.reshape(-1,2)
    settings=dict(winSize=(35,35),maxLevel=4)
    q,one,_=cv2.calcOpticalFlowPyrLK(left,right,p,None,**settings)
    back,two,_=cv2.calcOpticalFlowPyrLK(right,left,q,None,**settings)
    fb=np.linalg.norm(p-back,axis=1)
    x,y=np.rint(q).astype(int).T
    ok=(one.ravel()>0)&(two.ravel()>0)&(fb<=1.)&(x>2)&(x<1917)&(y>2)&(y<1077)
    ok&=mask(after)[y.clip(0,1079),x.clip(0,1919)]>0
    record=np.c_[p,q,fb,one,two,ok,np.zeros(len(p))]
    if ok.sum()<12:return missing,record
    A,inlier=cv2.estimateAffinePartial2D(p[ok],q[ok],ransacReprojThreshold=2.25)
    if A is None:return missing,record
    use=np.flatnonzero(ok)[inlier.ravel()>0]
    record[use,8]=1
    cells=np.unique(p[use,0]//320+6*(p[use,1]//270))
    origin=np.array([959.5,539.5])
    return np.r_[A@np.r_[origin,1.]-origin,(A[:,0]-[1.,0.])*960.,len(use),len(cells)],record


def step_support(velocity,dt):
    """Contrast each measured displacement with adjacent, supported image motion."""
    n=len(velocity)
    valid=(velocity[:,4]>=20)&(velocity[:,5]>=3)&np.isfinite(velocity[:,:4]).all(1)
    x=velocity[:,:4]/dt[:,None]
    judge=np.zeros(n,bool)
    ref=np.full_like(x,np.nan)
    scatter=np.full(n,np.nan)
    for i in np.flatnonzero(valid):
        near=np.arange(max(i-4,0),min(i+5,n))
        near=near[valid[near]&(near!=i)]
        if len(near)<3:continue
        v=np.median(x[near],axis=0)
        ref[i]=v
        scatter[i]=np.median(np.linalg.norm(x[near]-v,axis=1))
        judge[i]=np.linalg.norm(x[i]-v)>max(2.75,.36*np.linalg.norm(v),3.*scatter[i])
    return judge,ref,scatter


def motion_capture(item,out,masks,path,*,full=False):
    from .ptz_pixels import model_samples
    from ..session.ptz_curve_repair import departures

    pg,k,m,primary,_,f,c,sha=item
    w=work_for(item,out,masks)
    boxes,mask=people(w,c.pts)
    require(np.array_equal(mask,c.pts),"motion mask timing")
    s=model_samples(c,f)
    stride=np.diff(c.time)/c.dt
    possible,d,amount,speed=departures(c)
    ids=np.flatnonzero(possible|(s["midpoint_px"][:-1]>1.25)|(stride>1.1))
    wanted=np.unique((ids[:,None]+np.arange(-4,5)).clip(0,len(c.pts)-2))
    if full:wanted=np.arange(len(stride))
    velocity=np.zeros((len(stride),6));velocity[:,:4]=np.nan
    tracks=[]
    for segment in np.split(wanted,np.flatnonzero(np.diff(wanted)>1)+1):
        if not len(segment):continue
        start=segment[0]
        previous=None
        for u,y,_ in frames(w,c.pts[start:segment[-1]+2]):
            if u:
                i=start+u-1
                a,z=raw_step(previous,y[0],boxes[i],boxes[i+1])
                velocity[i]=a
                tracks.append(np.column_stack((np.full(len(z),i),z)))
            previous=y[0].copy()
    judge,ref,scatter=step_support(velocity,stride)
    packet=dict(pts=c.pts,tb=w["tb"],source=w["source_sha256"],camera=sha,checked=wanted,
                capture=np.vstack(tracks) if tracks else np.empty((0,10)),stride=stride,
                velocity=velocity,ref=ref,scatter=scatter,observed=judge,possible=possible,
                base=s["midpoint_px"][:-1],amount=amount,speed=speed,mask=digest(w["mask"]))
    if full:
        # Preserve observed endpoints and all failed cycles. A shot without a
        # detected foreground in either frame has no usable independent vote.
        present=np.array([bool(h) for h in boxes])
        packet["visible"]=present[:-1]&present[1:]
        packet=interior(packet)
    save_arrays(path,**packet)
    return digest(path)


def check_motion(ctx,job,out,masks,workers,*,full=False):
    root=out/("continuous" if full else "transitions")
    root.mkdir(exist_ok=True)
    if full:
        proof=root/"inputs.json"
        bind=dict(schema="rinkspace.continuous-motion/1",scan=digest(out/"scan"/"sources.json"),
                  masks=digest(out/"occlusion"/"files.json"),border=80)
        if proof.exists():require(read(proof)==bind,"changed continuous motion inputs")
        else:save_json(proof,bind)
    key=root/"files.json"
    saved=read(key) if key.exists() else {}
    pending={}
    expected=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=root/name
            expected.add(name)
            require(path.resolve().parent.parent==root,"transition location")
            if name in saved:
                require(digest(path)==saved[name],"changed transition")
            else:
                path.parent.mkdir(exist_ok=True)
                pending[name]=pool.submit(motion_capture,item,out,masks,path,full=full)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(key,saved)
            if full or len(saved)%10==0:print("step audit",len(saved),name,flush=True)
    require(set(saved)==expected,"transition list")
    return saved


def stripe_flanks(samples):
    """Read both shoulders of an original line, including broad annuli.

    Each profile must contain the current address inside its dark band.
    The position of an expected ring never selects a peak.
    """
    n=len(samples)
    edges=[]
    success=[]
    for k,(bias,step) in enumerate(((-2.,1.),(2.,1.2))):
        v=cv.pq.blur(samples[:,k,:3].astype("f")).reshape(n*3,-1)
        pos=(np.arange(v.shape[1])-cv.pq.RADIUS)*step+bias
        centre=int(abs(pos).argmin())
        value=v[:,centre]
        middle=np.minimum(value,v[:,centre-1:centre+2].mean(1))
        offsets=[]
        ok=np.ones(len(v),bool)
        for d in (-1,1):
            profile=v[:,centre::d]
            # The first local half-rise on each side, never a later maximum.
            shoulder=np.maximum.accumulate(profile,axis=1)
            top=shoulder[:,-1]
            level=middle+(top-middle)*.5
            crossed=profile>=level[:,None]
            j=np.maximum(crossed.argmax(1),1)
            i=np.arange(len(v))
            low=profile[i,j-1]
            frac=(level-low)/np.maximum(.01,profile[i,j]-low)
            offsets.append(pos[centre]+d*step*(j-1+np.clip(frac,0.,1.)))
            ok&=(top-middle>=5.)&(j+1<profile.shape[1])&(value<level)&(profile[i,np.minimum(j+1,profile.shape[1]-1)]>=level-.5)
        pair=np.column_stack(offsets).reshape(n,3,2)
        mid=np.median(pair,axis=1)
        edges.append(mid)
        ok=ok.reshape(n,3)
        success.append(ok[:,0]&(ok.sum(1)>=2)&(np.max(abs(pair[:,0]-mid),axis=1)<=1.75)
                       &(np.abs(np.mean(mid,axis=1))<=2.5)&(np.diff(mid,axis=1)[:,0]>=3.5))
    edges=np.stack(edges,axis=1)
    agree=np.max(abs(edges[:,0]-edges[:,1]),axis=1)<=1.7
    return edges,success[0]&success[1]&agree


def band_test(f,c,metres,frame,uv,normal,edges,labels):
    """Compare a measured pair with two distinct contour radii in metric space."""
    n=len(frame)
    arm=np.zeros((n,2))
    result=np.full(n,-1,int)
    radial=np.full((n,3),np.nan)
    centre=np.full((n,2),np.nan)
    if not n:return result,radial,centre,arm
    loc=uv[:,None]+normal[:,None]*np.c_[edges[:,0],edges.mean(1),edges[:,1]][:,:,None]
    spot,_=on_ice(f.core,c,np.repeat(frame,3),loc.reshape(-1,2))
    spot=spot.reshape(n,3,2)*metres
    centre[:]=spot[:,1]
    table={f.paths[h]["label"]:np.asarray(f.paths[h]["parameters"][:4])*metres for h in f.keys}
    for j,key in enumerate(f.keys):
        v=f.paths[key]
        name=v["label"]
        if v["layer"]!="ice" or not name.endswith(":outer"):continue
        x,y,z,r=table[name]
        m=table[name[:-6]+":middle"][3]
        require(r>m>0,"invalid circular band")
        reach=np.linalg.norm(spot[:,1]-[x,y],axis=1)
        i=np.flatnonzero((reach>m+.08)&(reach<r-.08)&(labels!=name))
        if not len(i):continue
        a=np.linalg.norm(spot[i]-[x,y],axis=2)
        lo,hi=np.sort(a[:,::2],axis=1).T
        err=np.c_[lo-m,hi-r]
        width=r-m
        good=(abs(err).max(1)<=min(.16,.29*width))& (abs(hi-lo-width)<=.35*width)
        good&=abs(a[:,1]-.5*(r+m))<.28*width
        result[i[good]]=j
        radial[i]=a
        arm[i]=err
    return result,radial,centre,arm


def stripe_candidates(packet,f,c,metres,ridges):
    """Retain direct pairs, rejected profiles and any ambiguous assignments separately."""
    from .ptz_ice_marks import knots
    if "stripe_idx" not in packet:return None
    z={k[7:]:packet[k] for k in packet.files if k.startswith("stripe_") and not k.startswith("stripe_read_")}
    n=len(z["idx"])
    a=dict(index=z["idx"],frame=z["frame"],path=z["label"],uv=z["uv"],residual=z["base"],flags=z["flags"],
           paired=np.zeros(n,bool),width=np.full(n,np.nan),edges=np.full((n,2,2),np.nan),
           radial=np.full((n,3),np.nan),centre=np.full((n,2),np.nan),
           errors=np.full((n,2),np.nan),house=np.full(n,-1,int),ridge=np.zeros(n,bool))
    use=np.flatnonzero(z["flags"]==3)
    if not len(use):return a
    take=abs(z["base"][use])>=3.5
    i=use[take]
    if not len(i):return a
    a["edges"][i],paired=stripe_flanks(z["samples"][take])
    a["paired"][i]=paired
    j=i[paired]
    edges=a["edges"][j].mean(1)
    a["width"][j]=np.diff(edges,axis=1).ravel()
    names=z["labels"][z["label"][j]]
    r=band_test(f,c,metres,z["frame"][j],z["uv"][j],z["norm"][j],edges,names)
    for key,values in zip(("house","radial","centre","errors"),r):
        a[key][j]=values
    for label,series in ridges.items():
        q=j[(names==label)&(a["house"][j]<0)]
        for line in series:
            v=knots(line)
            axis=line[0]["axis"]
            x,y=a["centre"][q,axis],a["centre"][q,1-axis]
            ok=(x>=v[0,axis])&(x<=v[-1,axis])&(abs(y-np.interp(x,v[:,axis],v[:,1-axis]))<.11)
            a["ridge"][q[ok]]=True
    return a


def repeated(frame,path,xy,identity,count):
    """At least three separated readings per frame, in adjacent exposures of the same pair."""
    good=np.zeros(len(frame),bool)
    valid=np.flatnonzero(identity>=0)
    if not len(valid):return good
    span=int(max(identity.max(),path.max()))+1
    code=(path[valid].astype(np.int64)*span+identity[valid])*count+frame[valid]
    groups,ix,sizes=np.unique(code,return_inverse=True,return_counts=True)
    order=np.argsort(ix)
    start=np.r_[0,np.cumsum(sizes[:-1])]
    pts=xy[valid[order]]
    distance=np.linalg.norm(np.maximum.reduceat(pts,start)-np.minimum.reduceat(pts,start),axis=1)
    eligible=(sizes>=3)&(distance>=17.)
    strong=groups[eligible]
    adjacent=((groups%count>0)&np.isin(groups-1,strong))|((groups%count<count-1)&np.isin(groups+1,strong))
    good[valid]=(eligible&adjacent)[ix]
    return good


def prior_addresses(a,c,z):
    """Align by the immutable packet row, never an index in a filtered table."""
    require((np.diff(a["row"])>0).all() and len(np.unique(z["row"]))==len(z["row"]),"ambiguous packet rows")
    i=np.searchsorted(a["row"],z["row"])
    require((i<len(a["row"])).all() and all(np.array_equal(a[h][i],z[h]) for h in ("row","frame","path"))
            and np.array_equal(c.pts[z["frame"]],z["pts"]) and np.array_equal(a["uv"][i],z["original"])
            and np.isin(z["action"],["keep","soft","replace"]).all(),"misaligned historical identity evidence")
    return i


def identity_weights(b,c,audit,d,z):
    """Keep proposals and failures auditable. Weight only directly resolved conflicts."""
    a=b.a
    n=b.n_current
    locked=a["fixed"][:n]|np.isfinite(a["radius"][:n])
    for key in ("gate_row","protected"):
        if key in a:locked|=a[key][:n]
    locked[np.intersect1d(audit.get("reweighted",np.empty(0,int)),np.arange(n))]=True
    reason=np.zeros(n,np.uint8)
    if z is not None:
        require(n==len(a["row"]),"non-registered packet")
        p=prior_addresses(a,c,z)
        locked[p[z["locked"]]]=True
        reason[p[z["action"]=="soft"]]|=1
        # Keep the original normal at low weight. No extra vote for a
        # previously suggested substitute whose contour may already exist.
        reason[p[z["action"]=="replace"]]|=2
    data={}
    if d:
        idx=d["index"]
        require((idx>=0).all() and (idx<n).all() and len(idx)==len(np.unique(idx)) and
                all(np.array_equal(a[k][idx],d[k]) for k in ("frame","uv","path"))
                and np.array_equal(b.base_error[idx],d["residual"]),"historical stripe moved")
        wall=repeated(d["frame"],d["path"],d["uv"],d["house"],len(c.pts))
        mark=repeated(d["frame"],d["path"],d["uv"],np.where(d["ridge"],0,-1),len(c.pts))
        reason[idx[wall]]|=4
        reason[idx[mark]]|=8
        data={"test_"+k:v for k,v in d.items()}
        data.update(test_wall=wall,test_mark=mark,test_locked=locked[idx],test_pts=c.pts[d["frame"]])
    i=np.flatnonzero((reason!=0)&~locked)
    result={k:a[k][i] for k in ("frame","path","uv","row")}
    result.update(index=i,factor=np.where(reason[i]&13,.05,.15),before=a["weight"][i],clock=c.pts,
                  pts=c.pts[a["frame"][i]],reason=reason[i],blocked=np.flatnonzero(locked&(reason!=0)),
                  **data)
    lf.apply_identity(b,c,result)
    return result


def identify(base,cfg,item,out,proof,old,ridges,path):
    pg,k,m,primary,w,f,c,sha=item
    parent=out/"neighbours"/pg/k
    p,sc,audit=lf.restore(base,cfg,item)
    b=p.b
    evidence=[]
    require(set(proof["files"])=={str(i)+".npz" for i in range(0,len(c.pts),128)},"missing stripe capture")
    for name in sorted(proof["files"],key=lambda a:int(Path(a).stem)):
        src=parent/name
        require(digest(src)==proof["files"][name],"stripe acquisition changed")
        start=int(src.stem)
        with np.load(src) as z:
            require(str(z["source"])==w["source_sha256"] and str(z["camera"])==sha and
                    np.array_equal(z["tb"],w["tb"]) and np.array_equal(c.pts[start:start+128],z["pts"]),
                    "wrong stripe clock")
            packet=stripe_candidates(z,f,c,w["metres"],ridges)
            if packet:evidence.append(packet)
    d={h:np.concatenate([v[h] for v in evidence]) for h in evidence[0]} if evidence else {}
    isline=np.array([f.paths[h]["layer"]=="ice" and f.paths[h]["kind"]==0 for h in f.keys])
    expected=np.flatnonzero(~b.a["fixed"][:b.n_current]&isline[b.a["path"][:b.n_current]])
    require(np.array_equal(np.sort(d.get("index",[])),expected),"missing stripe addresses")
    history=None
    prior=""
    if not primary and old:
        folder,shots=old
        record=shots[pg+"/"+k]
        src=folder/pg/k/"change.npz"
        prior=digest(src)
        require(record["hashes"]["change"]==prior and record["keep_camera"]==sha and
                record["input"]["source"]==w["source_sha256"] and record["tb"]==w["tb"] and
                np.array_equal(record["pts"],c.pts[[0,-1]]),"previous evidence changed")
        history=arrays(src)
    result=identity_weights(b,c,audit,d,history)
    save_arrays(path,**result,source=sha,tb=w["tb"],old=prior,record=proof["sha"])
    return digest(path)


def identity(ctx,job,base,cfg,out,prior,oblique,workers):
    """Provenance of disputed ice readings, including every failed reread."""
    folder=out/"identity"
    folder.mkdir(exist_ok=True)
    ledger=out/"neighbours"/"sources.json"
    sources=read(ledger)
    ridges=oblique/"resolved"/"ridges.json"
    require(digest(ridges)==read(ridges.with_name("result.json"))["hashes"]["ridges.json"],"ridge inputs changed")
    bind=dict(schema="rinkspace.paint-conflicts/1",scan=digest(ledger),ridges=digest(ridges),
              prior=digest(prior/"manifest.json") if prior is not None else None)
    file=folder/"inputs.json"
    if file.exists():require(read(file)==bind,"changed material inputs")
    else:save_json(file,bind)
    old=(prior,read(prior/"manifest.json")["shots"]) if prior is not None else None
    features=read(ridges)
    file=folder/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder,"unsafe material path")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(saved[name]==digest(path),"changed material audit")
            else:pending[name]=pool.submit(identify,base,cfg,item,out,sources[name],old,features,path)
        for name,future in pending.items():
            saved[name]=future.result()
            save_json(file,saved)
            if len(saved)%10==0:print("material audit",len(saved),name,flush=True)
    require(set(saved)==set(sources),"partial material ledger")
    return saved


def interior(a,border=80):
    """Second motion estimate away from the open frame boundary.

    A small part of a moving object entering the raster can lie outside
    every complete person box. A separate interior estimate must still
    support a displacement jump. Store both decisions and every LK row.
    """
    z=a["capture"].copy()
    velocity=np.zeros_like(a["velocity"])
    velocity[:,:4]=np.nan
    z[:,9]=0
    # Original status, two-way cycle check and both endpoint masks.
    ok=(z[:,8]>0)&(z[:,1:5]>=border).all(1)&(z[:,1:5]<np.array([1920,1080]*2)-border).all(1)
    fraction=np.zeros(len(velocity))
    independent=np.zeros(len(z),bool)
    require((np.diff(z[:,0])>=0).all(),"unsorted background intervals")
    edges=np.searchsorted(z[:,0],np.arange(len(velocity)+1))
    for i in a["checked"]:
        if "visible" in a and not a["visible"][i]:continue
        ids=np.flatnonzero(ok[edges[i]:edges[i+1]])+edges[i]
        if len(ids)<12:continue
        p=z[ids,1:3]
        q=z[ids,3:5]
        A,inlier=cv2.estimateAffinePartial2D(p,q,ransacReprojThreshold=2.25)
        if A is None:continue
        use=np.flatnonzero(inlier.ravel()>0)
        fraction[i]=len(use)/len(ids)
        independent[ids[use]]=True
        u=p[use]
        ncells=len(np.unique(u[:,0]//320+6*(u[:,1]//270)))
        origin=np.array([959.5,539.5])
        velocity[i]=np.r_[A@np.r_[origin,1.]-origin,(A[:,0]-[1.,0.])*960.,len(use),ncells]
        # Retain the consensus at the *measured* coordinates. A fit
        # extrapolated from one corner alone must not steer the camera.
        if ncells>=3 and len(use)>=20 and fraction[i]>=.60:
            z[ids[use],9]=1.
    judge,ref,scatter=step_support(velocity,a["stride"])
    stable=judge&a["observed"]&(fraction>=.60)
    return dict(a,capture=z,velocity=velocity,ref=ref,scatter=scatter,
                original_velocity=a["velocity"],original_inlier=a["capture"][:,9],
                independent=independent,fraction=fraction,observed=stable,interior=judge,
                original_observed=a["observed"],border=border)


def background(out):
    """Keep the native, unculled tracks and a second, inset image consensus."""
    src=out/"transitions"
    folder=out/"background"
    folder.mkdir(exist_ok=True)
    key=folder/"files.json"
    saved=read(key) if key.exists() else {}
    seen=read(src/"files.json")
    for name,sha in seen.items():
        path=folder/name
        require(path.resolve().parent.parent==folder and digest(src/name)==sha,"raw motion changed")
        path.parent.mkdir(exist_ok=True)
        if name in saved:
            require(digest(path)==saved[name],"motion gate changed")
            with np.load(path) as z:require(str(z["parent"])==sha,"different motion parent")
        else:
            result=interior(arrays(src/name))
            save_arrays(path,**result,parent=sha)
            saved[name]=digest(path)
            save_json(key,saved)
    require(set(saved)==set(seen),"incomplete motion consensus")
    return saved


def chroma_crossings(raw,centre):
    """Independent colour half-height along the joint U,V shoulder contrast.

    Use the measured luma crossing to identify *which* step, never to set
    the colour position. Low chroma contrast is retained as missing.
    """
    shifts=[]
    strength=[]
    for k,(offset,size) in enumerate(((-2.,1.),(2.,1.2))):
        a=cv.pq.blur(raw[:,k,3:].astype("f"))
        centre_index=np.rint((centre-offset)/size+cv.pq.RADIUS).astype(int)
        grid=centre_index[:,None]+np.arange(-8,9)
        possible=(grid[:,0]>=0)&(grid[:,-1]<a.shape[-1])
        x=a[np.arange(len(a))[:,None],:,grid.clip(0,a.shape[-1]-1)]
        u=x[:,:3].mean(1)
        v=x[:,-3:].mean(1)
        axis=v-u
        magnitude=np.linalg.norm(axis,axis=1)
        y=np.einsum("nij,nj->ni",x-.5*(u+v)[:,None],axis)
        rises=(y[:,:-1]<0)&(y[:,1:]>=0)
        i=rises.argmax(1)
        rows=np.arange(len(a))
        dx=-y[rows,i]/np.maximum(.01,y[rows,i+1]-y[rows,i])
        shift=offset+size*(centre_index-8+i+dx-cv.pq.RADIUS)
        good=possible&(rises.sum(1)==1)&(magnitude>=3.)&(abs(shift-centre)<5.)
        shifts.append(np.where(good,shift,np.nan))
        strength.append(magnitude)
    a,b=shifts
    return np.where(abs(a-b)<1.25,(a+b)*.5,np.nan),np.min(strength,axis=0)


def band_edges(labels):
    return np.char.endswith(labels,":outer")|np.char.endswith(labels,":middle")


def flank_offsets(out,name,source,path):
    """Measure the colour band again on the same accepted source pixels."""
    records=[]
    for file,sha in source["files"].items():
        src=out/"native"/name[:-4]/file
        require(digest(src)==sha,"changed colour profiles")
        with np.load(src) as z:
            if "arc_read_accepted" not in z:continue
            take=np.flatnonzero(z["arc_read_used"])[z["arc_read_accepted"]]
            ii=z["arc_read_index"][take]
            labels=z["arc_labels"][z["arc_label"][ii]]
            sel=np.flatnonzero(band_edges(labels))
            if not len(sel):continue
            sign=np.where(np.char.endswith(labels[sel],":middle"),-1.,1.)
            raw=z["arc_samples"][take[sel]]
            y=cs.level_offsets(raw,sign)
            central=cs.level_offsets(np.repeat(raw[:,:,:1],3,axis=2),sign)[:,1]
            peak=cv.gradient_peak(raw,sign)
            nominal=z["arc_read_centre"][take[sel]]
            require(np.allclose(y[:,1],nominal,atol=2.e-4),"changed colour transition")
            colour,strength=chroma_crossings(raw,nominal)
            records.append(dict(pts=z["arc_pts"][ii[sel]],label=labels[sel],sector=z["arc_sector"][ii[sel]],
                              shift=np.c_[nominal,y[:,0],y[:,2],peak,central,colour]-nominal[:,None],
                              chroma=strength))
    with np.load(out/"native"/name) as z:
        idx=np.flatnonzero((z["kind"]==lr.ARC)&band_edges(z["label"])) if len(z["base"]) else np.empty(0,int)
        if records:
            a={h:np.concatenate([v[h] for v in records]) for h in records[0]}
            require(all(np.array_equal(z[h][idx],a[h]) for h in ("pts","label")) and
                    np.array_equal(z["id"][idx],a["sector"]),"different colour evidence")
        else:
            require(not len(idx),"missing colour profiles")
            a={}
    save_arrays(path,**a,index=idx,source=source["sha"],methods=["luma","dark35","light65","peak","centre","colour"])
    return digest(path)


def flanks(out,workers):
    folder=out/"flanks"
    folder.mkdir(exist_ok=True)
    key=folder/"files.json"
    saved=read(key) if key.exists() else {}
    sources=read(out/"native"/"sources.json")
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for name,r in sources.items():
            path=folder/name
            require(path.resolve().parent.parent==folder and digest(out/"native"/name)==r["sha"],"flank source")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(saved[name]==digest(path),"flank results changed")
            else:pending[name]=pool.submit(flank_offsets,out,name,r,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(key,saved)
            if len(saved)%20==0:print("colour check",len(saved),flush=True)
    require(set(saved)==set(sources),"missing colour shots")
    return saved


def uprights(z,metres):
    """Find both measured corners of a printed upright in the very same frame."""
    if not len(z["base"]):return np.empty((0,2),int)
    ix=np.flatnonzero(z["kind"]==lr.CORNER)
    if not len(ix):return np.empty((0,2),int)
    require(len(ix)%2==0 and (np.diff(ix.reshape(-1,2),axis=1)==1).all() and
            np.array_equal(z["id"][ix[::2]],z["id"][ix[1::2]]) and
            np.array_equal(z["uv"][ix[::2]],z["uv"][ix[1::2]]),"split corner")
    ix=ix[::2]
    ids,first=np.unique(z["id"][ix],return_index=True)
    xyz=z["xyz"][ix[first]]
    xy=np.linalg.norm(xyz[:,None,:2]-xyz[None,:,:2],axis=2)
    high=xyz[None,:,2]-xyz[:,None,2]
    name=z["label"][ix[first]]
    match=(xy*metres<.02)&(high*metres>.24)&(name[None]==name[:,None])
    require(match.sum(0).max()<=1 and match.sum(1).max()<=1,"ambiguous upright")
    pieces=[]
    for i,j in zip(*np.nonzero(match)):
        a,b=(ix[z["id"][ix]==ids[k]] for k in (i,j))
        _,lo,hi=np.intersect1d(z["frame"][a],z["frame"][b],assume_unique=True,return_indices=True)
        both=np.c_[a[lo],b[hi]]
        bottom,top=z["uv"][both].transpose(1,0,2)
        use=(bottom[:,1]-top[:,1])>40.
        pieces.append(both[use])
    return np.vstack(pieces) if pieces else np.empty((0,2),int)


def vertical_timing(z,pairs,c,f):
    from dataclasses import replace
    def slope(q):
        v=q.reshape(-1,2,2)
        d=v[:,0]-v[:,1]
        return d[:,0]/d[:,1]
    i=pairs.ravel()
    def measure(ms):
        rig=c.rig.copy()
        rig[37]+=.001*ms
        h=replace(c,rig=rig)
        p=h.project(f.core,z["frame"][i],z["xyz"][i])
        require(not p["status"].any(),"lost upright")
        return slope(p["uv"])
    v=slope(z["uv"][i])
    g=measure(1.)-measure(-1.)
    return .5*g,v-measure(0.)


def verticals(ctx,job,out):
    from .ptz_balance import timing_fit
    from .ptz_report import csv_file
    from collections import defaultdict
    groups=defaultdict(list)
    rows=[]
    src=read(out/"native"/"sources.json")
    folder=out/"verticals"
    folder.mkdir(exist_ok=True)
    index={}
    for item in cv.items(ctx,job):
        pg,k,m,primary,w,f,c,sha=item
        name=pg+"/"+k+".npz"
        path=folder/name
        require(path.resolve().parent.parent==folder and digest(out/"native"/name)==src[name]["sha"],
                "changed vertical input")
        path.parent.mkdir(exist_ok=True)
        z=arrays(out/"native"/name)
        pairs=uprights(z,w["metres"])
        if not len(pairs):continue
        ix=pairs[:,0]
        dt=c.rig[37]*1000
        x,y=vertical_timing(z,pairs,c,f)
        a=dict(x=x,y=y,id=z["id"][ix],pts=z["pts"][ix],frame=z["frame"][ix],origin=np.full(len(x),dt),
               height=z["uv"][ix,1]-z["uv"][pairs[:,1],1])
        save_arrays(path,**a,indices=pairs,camera=sha,clock=c.pts,tb=w["tb"],native=src[name]["sha"])
        index[name]=digest(path)
        for key in ((pg,k,m),(pg,"all",m),("all","all",m)):
            groups[key].append(a)
    for (pg,k,m),pieces in sorted(groups.items()):
        z={h:np.concatenate([p[h] for p in pieces]) for h in pieces[0]}
        x,y,origin=z["x"],z["y"],z["origin"]
        estimate,info=timing_fit(x,y+x*origin,z["id"])
        r=y-x*(estimate-origin)
        rows.append(dict(programme=pg,shot=k,mount=m,edges=len(x),strokes=len(np.unique(z["id"])),
                         first_ms=origin.min(),last_ms=origin.max(),ms=estimate,information=info,
                         left=int((x<-.0005).sum()),right=int((x>.0005).sum()),
                         before=np.median(abs(y*z["height"])),after=np.median(abs(r*z["height"]))))
    csv_file(folder/"readout.csv",rows)
    save_json(folder/"files.json",index)
    return rows


def tall_edges(item,out,masks,path,*,colour=False):
    """Independent wide-window check of the complete vertical stroke."""
    from . import ptz_balance as pb
    pg,k,m,primary,_,f,c,sha=item
    w=work_for(item,out,masks)
    boxes,mask=people(w,c.pts)
    require(np.array_equal(c.pts,mask),"missing vertical mask")
    # With no valid detection, keep the profile address but mark all
    # source pixels as unknown instead of silently assuming a clear frame.
    boxes=[q if q else [(0,0,1920,1080)] for q in boxes]
    a=pb.capture_profiles(w,c,f,boxes,colour=colour)
    if colour:
        save_arrays(path,**a,camera=sha,clock=c.pts,tb=w["tb"],source=w["source_sha256"],
                    mask=digest(w["mask"]))
        return digest(path)
    r=pb.summarise(a)
    x=pb.timing_samples(f,c,dict(a,**r))
    save_arrays(path,**a,**r,response=x,camera=sha,clock=c.pts,tb=w["tb"],source=w["source_sha256"],
                readout=c.rig[37]*1000.,mask=digest(w["mask"]))
    return digest(path)


def tall(ctx,job,out,masks,workers,*,colour=False):
    from .ptz_balance import timing_fit
    from .ptz_report import csv_file
    from collections import defaultdict
    groups=defaultdict(list)
    folder=out/("colour" if colour else "uprights")
    folder.mkdir(exist_ok=True)
    file=folder/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    index=read(out/"scan"/"sources.json")
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder,"vertical location")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(saved[name]==digest(path),"changed vertical rows")
            else:pending[name]=pool.submit(tall_edges,item,out,masks,path,colour=colour)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%10==0:print("full verticals",len(saved),name,flush=True)
    require(set(saved)=={n for n,v in index.items() if not v["archive"]},"incomplete vertical captures")
    if colour:return saved
    for name in saved:
        pg,k=name[:-4].split("/")
        m=index[name]["mount"]
        with np.load(folder/name) as z:
            ok=z["accepted"]
            require(str(z["camera"])==index[name]["camera"] and str(z["source"])==index[name]["source"]
                    and np.array_equal(z["tb"],index[name]["tb"]),"wrong vertical camera")
            if not ok.any():continue
            a=dict(x=z["response"],y=z["slope"][ok],id=z["path"][ok],origin=np.full(ok.sum(),float(z["readout"])),
                   height=z["height"][ok],noise=z["noise"][ok],blur=z["blur"][ok])
        for key in ((pg,k,m),(pg,"all",m),("all","all",m)):groups[key].append(a)
    rows=[]
    for (pg,k,m),pieces in sorted(groups.items()):
        z={h:np.concatenate([p[h] for p in pieces]) for h in pieces[0]}
        x,y,origin=z["x"],z["y"],z["origin"]
        estimate,info=timing_fit(x,y+x*origin,z["id"])
        r=y-x*(estimate-origin)
        rows.append(dict(programme=pg,shot=k,mount=m,edges=len(x),strokes=len(np.unique(z["id"])),
                         first_ms=origin.min(),last_ms=origin.max(),ms=estimate,information=info,
                         left=int((x<-.0005).sum()),right=int((x>.0005).sum()),
                         noise=np.median(z["noise"]),blur=np.median(z["blur"]),
                         before=np.median(abs(y*z["height"])),after=np.median(abs(r*z["height"]))))
    csv_file(folder/"readout.csv",rows)
    return rows


def repeats(w,c,rec):
    """Admit a repeated source exposure only on an isolated stop in moving video.

    A motionless board, a cut or a near-still camera cannot trigger this
    decision. All four original luma images must be present in the shot.
    """
    from ..session.ptz_curve_repair import plateaus
    import hashlib
    proof=[]
    hashes=[]
    accept=np.zeros(len(c.pts)-1,bool)
    require(np.array_equal(c.pts,rec["pts"]) and np.array_equal(w["tb"],rec["tb"]) and
            str(rec["source"])==w["source_sha256"],"repeat source changed")
    for i in np.flatnonzero(plateaus(rec)):
        if not 0<i<len(c.pts)-2:continue
        pts=c.pts[i-1:i+3]
        panel=[channels[0].copy() for _,channels,_ in frames(w,pts)]
        err=[cv2.absdiff(x,y) for x,y in zip(panel,panel[1:])]
        left,centre,right=[v.mean() for v in err]
        high=np.percentile(err[1],95)
        support,cells=rec["velocity"][i,4:6]
        accept[i]=(centre<1. and high<=3. and min(left,right)>max(2.,centre*4.) and support>=80 and cells>=6)
        proof.append((i,left,centre,right,high,support,cells,int(accept[i])))
        hashes.append([hashlib.sha256(v.tobytes()).hexdigest() for v in panel])
    return accept,np.array(proof,float).reshape(-1,8),np.asarray(hashes,dtype="U64").reshape(-1,4)


def chromatic(out,source,workers,*,phase=False,columns=False):
    """Repeatable multi-scale vertical diagnostics on original colour and luma samples."""
    from . import ptz_balance as pb
    require(not (phase and columns),"ambiguous vertical read")
    folder=out/("column_edges" if columns else "blur_edges" if phase else "colour_edges")
    folder.mkdir(exist_ok=True)
    previous=out/("colour_edges" if phase or columns else "uprights")
    prior=read(previous/"files.json")
    frames=read(out/"scan"/"sources.json")
    require(set(prior)==set(source),"colour coverage changed")
    key=folder/"files.json"
    index=read(key) if key.is_file() else {}
    def read_one(name,path):
        raw=out/"colour"/name
        original=previous/name
        require(digest(raw)==source[name] and digest(original)==prior[name],"changed vertical evidence")
        if columns:
            with np.load(original) as z:
                a=arrays(raw)
                require(str(z["profiles"])==source[name] and np.array_equal(a["path"],z["path"])
                        and np.array_equal(z["frame"],a["frame"]) and str(z["camera"])==frames[name]["camera"]
                        and np.array_equal(a["clock"],z["clock"]),"different column sample")
            result=pb.column_consensus(a)
            save_arrays(path,**result,profiles=source[name],readings=prior[name])
            return digest(path)
        if phase:
            z=arrays(original)
            with np.load(raw) as a:
                require(source[name]==str(z["profiles"]) and np.array_equal(z["frame"],a["frame"]) and
                        np.array_equal(a["path"],z["path"]),"changed colour sites")
                result=pb.blur_summary({"raw":a["raw"]},z)
            save_arrays(path,**result,profiles=source[name],readings=prior[name])
            return digest(path)
        with np.load(original) as z:
            ok=z["accepted"]
            legacy=np.c_[z["frame"][ok],z["path"][ok]]
        a=arrays(raw)
        require(str(a["camera"])==frames[name]["camera"] and str(a["source"])==frames[name]["source"]
                and np.array_equal(a["tb"],frames[name]["tb"]),"different colour exposure")
        r=pb.colour_summary(a)
        count=max(1,int(a["path"].max(initial=-1)+1),int(legacy[:,1].max(initial=-1)+1))
        code=a["frame"].astype(np.int64)*count+a["path"]
        require(len(np.unique(code))==len(code),"duplicate colour profile")
        same=np.isin(code,legacy[:,0].astype(np.int64)*count+legacy[:,1])
        data={k:v for k,v in a.items() if k not in ("raw","chroma")}
        save_arrays(path,**data,**r,legacy=same,profiles=source[name],verticals=prior[name])
        return digest(path)
    ref=dict(schema="rinkspace.colour-edge/1",raw=digest(out/"colour"/"files.json"),
             legacy=digest(previous/"files.json"))
    if phase:ref.update(schema="rinkspace.blur-edge/1")
    if columns:ref.update(schema="rinkspace.column-edge/1")
    meta=folder/"inputs.json"
    if meta.is_file():require(read(meta)==ref,"different edge windows")
    else:save_json(meta,ref)
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for name in source:
            path=folder/name
            require(path.resolve().parent.parent==folder,"invalid aperture path")
            path.parent.mkdir(exist_ok=True)
            if name in index:require(digest(path)==index[name],"changed colour read")
            else:pending[name]=pool.submit(read_one,name,path)
        for name,future in pending.items():
            index[name]=future.result()
            save_json(key,index)
            if len(index)%10==0:print("colour readings",len(index),name,flush=True)
    require(set(index)==set(source),"missing colour readings")
    return index
