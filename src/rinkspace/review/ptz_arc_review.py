"""Direct photometric corroboration at archived arc addresses, including large residuals."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ptz_circle_metric as mt,ptz_circle_views as cv
from .ptz_audit import save_json
from .ptz_geometry import residuals
from .ptz_inputs import digest, frames, read, require
from .ptz_pixels import people
from .ptz_profiles import STEPS, footprint
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session.ptz_experiment import save_arrays


def bind(parent,cfg):
    root = (parent/cfg["metric"]).resolve()
    require(root.is_relative_to(parent.resolve()), "metric location")
    old = read(root/"result.json")
    require(read(root/"inputs.json")["fit"]==digest(parent/"fit.json")
            and all(digest(root/n)==s for n,s in old["hashes"].items()),"metric receipts")
    return root


def neighbours(f,c,frame,xyz,param,uv,*,step=2,count=10):
    """Sample two disjoint sides along the actual curved arc, with native row time."""
    radius = param[:,3]
    radial = (xyz[:,:2]-param[:,:2])/radius[:,None]
    tangent = radial[:,::-1]*[-1.,1.]
    p = c.project(f.core,frame,xyz,jac=True)
    require(not p["status"].any(),"arc origin")
    J = p["jacobian_xyz"][:,:,:2]
    t = np.einsum("nij,nj->ni",J,tangent)
    speed = np.linalg.norm(t,axis=1)
    normal = t[:,::-1]*[1.,-1.]/speed[:,None]
    normal *= np.sign(np.einsum("ni,nij,nj->n",normal,J,radial))[:,None]
    error = np.einsum("ni,ni->n",uv-p["uv"],normal)
    along = step*np.arange(1,count+1)[None,None,:]*np.array([-1.,1.])[None,:,None]
    angle = along / (speed*radius)[:,None,None]
    direction = radial[:,None,None]*np.cos(angle)[...,None] + tangent[:,None,None]*np.sin(angle)[...,None]
    world = np.zeros((*angle.shape,3))
    world[...,:2] = param[:,None,None,:2] + radius[:,None,None,None]*direction
    v = c.project(f.core,np.repeat(frame,count*2),world.reshape(-1,3),jac=True)
    where = v["uv"].reshape(*angle.shape,2)
    tangent = direction[...,::-1]*[-1.,1.]
    local = np.einsum("nij,nj->ni",v["jacobian_xyz"][:,:,:2],tangent.reshape(-1,2)).reshape(*angle.shape,2)
    n = local[...,::-1]*[1.,-1.]/np.maximum(np.linalg.norm(local,axis=-1,keepdims=True),1.e-9)
    n *= np.sign(np.sum(n*normal[:,None,None],axis=-1,keepdims=True))
    # Extend a measured displacement along the arc without assuming the old
    # measurement is correct. The entire normal profile is searched afterwards.
    origin = where+error[:,None,None,None]*n
    shift = np.sum((origin-uv[:,None,None])*(t/speed[:,None])[:,None,None],axis=-1)
    ok = (v["status"].reshape(angle.shape)==0)&(abs(angle)<.25)&(abs(shift-along)<.30*abs(along))
    ok &= np.sum(n*normal[:,None,None],axis=-1)>.97
    return origin,n,ok,normal,error


def capture(ctx,item,archive,ix,dest):
    pg,k,m,primary,w,f,c,sha = item
    a = mt.archived(ctx,pg,k,primary,w,f,c)
    ids = archive["row"][ix]
    b = {h:a[h][ids] for h in ("frame","path","fixed","uv","keep","station","row","radius")}
    labels = np.array([f.paths[h]["label"] for h in f.keys])[b["path"]]
    fr,uv = b["frame"],b["uv"]
    require(np.array_equal(labels,archive["label"][ix]) and np.array_equal(c.pts[fr],archive["pts"][ix])
            and np.array_equal(uv,archive["uv"][ix]) and b["keep"].all() and not b["fixed"].any(),"changed arc rows")
    r = residuals(f,b,c)
    require(np.allclose(r["err"],archive["base"][ix],rtol=0,atol=1.e-5),"arc replay")
    param = np.array([f.paths[f.keys[h]]["parameters"][:4] for h in b["path"]])
    origin,n,good,norm,error = neighbours(f,c,fr,r["xyz"],param,uv)
    # The native historical replay uses a tabulated chord. A projection
    # confined to an endpoint need not be a perpendicular arc contact.
    delta = np.linalg.norm(r["duv"] - error[:,None]*norm,axis=1)
    good &= ((delta < 1.) & (abs(abs(error)-abs(r["err"])) < .02))[:,None,None]
    nearest,rival = cv.competitors(f,c,labels,fr,uv)
    boxes,mask = people(w,c.pts)
    flags = np.where(good,0,1).astype(np.uint8)
    raw = np.zeros((*good.shape,3,STEPS.shape[1]),np.uint8)
    order = np.argsort(fr)
    first = int(fr.min())
    for i,planes,_ in frames(w,c.pts[first:int(fr.max())+1]):
        j = i+first
        left,right = np.searchsorted(fr[order], [j,j+1])
        if left==right: continue
        pick = order[left:right]
        if mask[j]!=c.pts[j] or not boxes[j]:
            flags[pick] |= 2
            continue
        centre = origin[pick].reshape(-1,2)
        normal = n[pick].reshape(-1,2)
        span = abs(normal)*24.+2.
        clear = ((centre-span>0)&(centre+span<[1919,1079])).all(1)
        clear &= ~footprint(centre,span,boxes[j]+w["hud"])
        flags[pick] |= np.where(clear,0,4).reshape(len(pick),*good.shape[1:]).astype(np.uint8)
        active = np.flatnonzero(flags[pick].ravel()==0)
        if not len(active): continue
        grid = (centre[active,None]+normal[active,None]*STEPS).astype("f")
        addr = np.unravel_index(active,(len(pick),*good.shape[1:]))
        for h in range(3):
            raw[pick[addr[0]],addr[1],addr[2],h] = cv2.remap(
                planes[h],grid if h==0 else (grid-.5)*.5,None,cv2.INTER_LINEAR)
    save_arrays(dest,idx=ix,row=ids,frame=fr,pts=c.pts[fr],labels=labels,uv=uv,station=r["s"],
                xyz=r["xyz"],norm=norm,base=error,tangent_gap=delta,origin=origin,n=n,flags=flags,raw=raw,
                source_sha256=w["source_sha256"],camera=sha,tb=w["tb"],nearest=nearest,rival=rival)
    return digest(dest)


def collect(ctx,job,metric,out,workers):
    root = out/"arc_review"
    root.mkdir(exist_ok=True)
    key = dict(schema="rinkspace.arc-review/1",prior=digest(metric/"result.json"),lines=digest(out/"scan"/"controls.json"))
    if (root/"inputs.json").exists():
        require(read(root/"inputs.json")==key,"arc inputs changed")
    else:
        save_json(root/"inputs.json",key)
    index = root/"sources.json"
    seen = read(index) if index.is_file() else {}
    assignments = {}
    archive = arrays(metric/"archive.npz")
    for j,(pg,k) in enumerate(zip(archive["pg"],archive["shot"])):
        assignments.setdefault((pg,k),[]).append(j)
    pending = {}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k = item[:2]
            if (pg,k) not in assignments:continue
            path = root/pg/(k+".npz")
            require(path.resolve().parent.parent==root,"arc destination")
            name=path.relative_to(root).as_posix()
            ix = np.array(assignments.pop((pg,k)))
            if name in seen:
                require(digest(path)==seen[name],"archived profiles changed")
                continue
            path.parent.mkdir(exist_ok=True)
            pending[name]=pool.submit(capture,ctx,item,archive,ix,path)
        for name,t in pending.items():
            seen[name]=t.result()
            save_json(index,seen)
            if len(seen)%10==0:print("arc review",len(seen),flush=True)
    require(not assignments,"unvisited archive shots")
    return seen

def profile(signal,band):
    """Dark stripe centre or rising edge from a normal profile. No location prior."""
    from scipy.ndimage import gaussian_filter1d

    y = gaussian_filter1d(signal.astype(float),1.25,axis=1,mode="nearest")
    i = np.arange(11,38)
    if band:
        left,right = y[:,i-10],y[:,i+10]
        score = (left+right)*.5 - y[:,i]
    else:
        score = y[:,i+4]-y[:,i-4]
    arg = score.argmax(1)
    peak = arg.clip(1,len(i)-2)
    row = np.arange(len(y))
    s = score[row,peak]
    l,r = score[row,peak-1],score[row,peak+1]
    delta = (.5*(r-l)/np.maximum(2*s-r-l,1.e-6)).clip(-.5,.5)
    at = peak+11
    flank = y[row,at+9]-y[row,at-9]
    if band:
        flank = np.minimum(y[row,at+10],y[row,at-10])-y[row,at]
    other = np.max(np.where(abs(i-at[:,None])>=10,score,-np.inf),axis=1)
    peak_ok = (peak==arg)&(s>0)&(other<.83*s)
    return np.column_stack((at-24.+delta,s,flank,peak_ok,other))


def photometry(z):
    """Independent tangent halves. Colour contrast is retained as a separate diagnostic."""
    clear = z["flags"]==0
    count = clear.sum(2)
    u = np.einsum("rijkl,rij->rikl",z["raw"].astype("f"),clear) / np.maximum(1,count)[:,:,None,None]
    names = z["labels"]
    line = np.char.endswith(names,":centreline")
    sign = np.where(np.char.endswith(names,":middle"),-1.,1.)
    y = u[:,:,0]*sign[:,None,None]
    chroma = u[:,:,1:]
    low = chroma[:,:,:,11:17].mean(3)
    high = chroma[:,:,:,32:38].mean(3)
    centre = chroma[:,:,:,21:28].mean(3)
    diff = np.where(line[:,None,None],(low+high)*.5-centre,high-low)
    contrast = np.linalg.norm(diff,axis=2)
    colour = np.sum(chroma*diff[:,:,:,None],axis=2) / np.maximum(contrast,.01)[:,:,None]
    measurements = np.zeros((len(line),2,2,5))
    for b in (True,False):
        ix = line==b
        for j,signal in enumerate((y,colour)):
            if ix.any():
                measurements[ix,:,j] = profile(signal[ix].reshape(-1,49),b).reshape(-1,2,5)
    a = measurements[:,:,0]
    strong = np.where(line[:,None],(a[:,:,1]>=3.) & (a[:,:,2]>=2.5),
                      (a[:,:,1]>=4.) & (a[:,:,2]>=6.))
    supported = (count>=5).all(1)
    repeat = supported & (strong & (a[:,:,3]>0)).all(1) & (np.ptp(a[:,:,0],axis=1)<=2.)
    x = measurements[:,:,1]
    coloured = supported & (contrast.min(1)>=2.) & (x[:,:,3]>0).all(1) & (np.ptp(x[:,:,0],axis=1)<=2.)
    shift = a[:,:,0].mean(1)
    clean = repeat & (z["nearest"]>=np.where(line,12.,9.)+abs(shift))
    return dict(idx=z["idx"],count=count,measurements=measurements,contrast=contrast,supported=supported,
                repeat=repeat,clean=clean,shift=shift,corroborated=clean&(abs(shift)<=2.),
                colour_shift=x[:,:,0].mean(1),coloured=coloured)


def score(root,seen):
    path = root/"checks.json"
    key = digest(root/"sources.json")
    if path.exists():
        index = read(path)
        require(index["sources"]==key and all(digest(root/p)==s for p,s in index["hashes"].items()),"arc review changed")
        return
    stats,hashes,items = [],{},[]
    for name in seen:
        z = arrays(root/name)
        q = photometry(z)
        items.append(z["idx"])
        dest = root/"checks"/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        save_arrays(dest,**q)
        hashes[dest.relative_to(root).as_posix()]=digest(dest)
        for label in np.unique(z["labels"]):
            for tail in (False,True):
                i = (z["labels"]==label)&((abs(z["base"])>=6.)==tail)
                if not i.any():continue
                s = i&q["corroborated"]
                t = s&q["coloured"]
                stats.append(dict(source=name,label=label,tail=int(tail),total=int(i.sum()),
                                  **{h:int(q[h][i].sum()) for h in ("supported","repeat","clean","corroborated")},
                                  p50=float(np.median(abs(z["base"][s]+q["shift"][s]))) if s.any() else "",
                                  colour=int(t.sum()),colour_minus_y=float(np.median(q["colour_shift"][t]-q["shift"][t])) if t.any() else ""))
    ids = np.sort(np.concatenate(items))
    require(np.array_equal(ids,np.arange(len(ids))),"missing or duplicate arc rows")
    csv_file(root/"summary.csv",stats)
    hashes["summary.csv"]=digest(root/"summary.csv")
    save_json(path,dict(sources=key,hashes=hashes,rows=len(ids)))
