"""Paired, original-address checks of a physical shared scene and continuous PTZ."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np

from . import ptz_circle_metric as mt, ptz_circle_views as cv, ptz_line_controls as lc, ptz_line_replay as lr
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_parallax import rows
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_line_fit as lf
from ..session.ptz_experiment import save_arrays


def change(x):
    """Both columns always use the same addresses. Missing flow is explicit."""
    a=np.asarray(x).reshape(-1,2)
    v=a[np.isfinite(a).all(1)]
    rec=dict(n=len(v),missing=len(a)-len(v))
    for i,k in enumerate(("before","after")):
        u=abs(v[:,i])
        if not len(u):continue
        p=np.percentile(u,[50,95,99])
        rec.update({k+"_p50":p[0],k+"_p95":p[1],k+"_p99":p[2],k+"_signed":np.median(v[:,i]),
                    k+"_max":np.max(u),k+"_gt6":int((u>6.).sum()),k+"_gt10":int((u>10.).sum()),
                    k+"_gt20":int((u>20.).sum())})
    return rec


def targets(cfg):
    return cfg["labels"][0],cfg["labels"][1],cfg["control"][1]


def arc_index(metric,index):
    z=arrays(metric/"predictions.npz")
    inp=read(metric/"inputs.json")
    lut={h:i for labels in (inp["labels"],inp["control"]) for i,h in enumerate(labels)}
    mount=np.array([index[pg+"/"+k+".npz"]["mount"] for pg,k in zip(z["pg"],z["shot"])])
    a=mt.stacked([dict(**{h:z[h] for h in ("pg","shot","pts","sector","label")},
                       ring=np.array([lut[h] for h in z["label"]]),mount=mount)])
    require(list(z["modes"])==["base",*mt.MODES] and np.isfinite(z["px"][:,0]).all(),"arc modes")
    return a,z


def contrast_table(a,cm,paired,*,second="end",diameter=True):
    # Compare both the previous common support and the full set of fixed
    # addresses. The camera can never enlarge the matched set by losing rays.
    require(np.isfinite(cm).all(),"incomplete radial replay")
    e=np.c_[cm,np.where(paired[:,None],cm,np.nan)]
    groups=mt.contrasts(a,e,diameter,other=second,scopes=[("all",[0,1]),("paired",[2,3])])
    for row in groups:
        k=("base","shift") if row["scope"]=="all" else ("uniform","axes")
        row["before"]=row.pop(k[0])
        row["after"]=row.pop(k[1])
        row["view"]=second
        row["repeats"]=row.pop(second)
        row["method"]="diameter" if diameter and not row["label"].endswith(":centreline") else "single"
    return groups


def triple_table(a,z,cm,px,labels):
    permitted=np.isfinite(z["px"][:,3])
    def columns(k,t):
        return np.c_[z[k][:,[0,1,3]],np.where(permitted,t,np.nan)]
    triple,pairs=mt.coincident(a,columns("cm",cm),columns("px",px),labels)
    def rename(row,fields):
        for k in fields:
            row[k+"_before"]=row.pop(k+"_base")
            row[k+"_linear_shift"]=row.pop(k+"_shift")
            row[k+"_linear_axes"]=row.pop(k+"_uniform")
            row[k+"_after"]=row.pop(k+"_axes")
    for row in triple:
        rename(row,labels)
        for key in ("linear_axes","after"):
            d=np.array([row[k+"_"+key]-row[k+"_before"] for k in labels])
            row["conflict_"+key]=int(min(d)<-.5 and max(d)>.5)
            row["better_"+key]=int(max(d)<0.)
    for row in pairs:rename(row,("first","second","difference"))
    return triple,pairs


def same_angles(matched,labels):
    data=defaultdict(dict)
    for r in matched:
        if r["label"] in labels[1:] and r["method"]=="diameter":
            data[r["programme"],r["view"],r["degrees"],r["scope"]][r["label"]]=r
    for (pg,view,t,s),group in sorted(data.items()):
        if len(group)<2:continue
        x=np.array([[group[h][k] for k in ("before","after")] for h in labels[1:]])
        yield dict(programme=pg,view=view,degrees=t,scope=s,
                   first_before=x[0,0],first_after=x[0,1],second_before=x[1,0],second_after=x[1,1],
                   improved=int(np.sum(abs(x[:,1])<abs(x[:,0]))))


def breakdown(records,key,fields=("before","after")):
    groups=defaultdict(list)
    for row in records:
        for pg in (row["programme"],"all"):
            groups[(pg,*(row[h] for h in key))].append(row)
    for k,items in sorted(groups.items()):
        samples=[[float(r[h]) for h in fields] for r in items]
        yield dict(programme=k[0],**dict(zip(key,k[1:])),programmes=len({v["programme"] for v in items}),
                   **change(samples))


def paired(metric,index,dest,cfg,cm,px):
    a,z=arc_index(metric,index)
    require(len(a)==len(px)==len(cm) and np.isfinite(px).all(),"missing angular addresses")
    angles=[]
    supported=np.isfinite(z["cm"][:,:4]).all(1)
    for view in ("end","secondary"):
        for diameter in (True,False):
            r=contrast_table(a,np.c_[z["cm"][:,0],cm],supported,second=view,diameter=diameter)
            angles.extend(s for s in r if diameter or s["label"]!=cfg["labels"][0])
    csv_file(dest/"directions.csv",angles)
    group=list(breakdown(angles,("scope","method","label","view")))
    csv_file(dest/"angles.csv",group)
    same=list(same_angles(angles,targets(cfg)))
    csv_file(dest/"same_angles.csv",same)
    triple,coincident=triple_table(a,z,cm,px,targets(cfg))
    prior=rows(metric/"triples.csv")
    require([(r["programme"],r["shot"],int(r["pts"])) for r in prior]==
            [(r["programme"],r["shot"],r["pts"]) for r in triple] and
            all(np.isclose(float(u[k+"_base"]),r[k+"_before"]) and
                np.isclose(float(u[k+"_axes"]),r[k+"_linear_axes"])
                for u,r in zip(prior,triple) for k in targets(cfg)),"triple addresses changed")
    csv_file(dest/"triples.csv",triple)
    csv_file(dest/"coincident.csv",coincident)
    return triple,group


def sites(out,trial,index):
    """Join independent YUV profiles by their immutable shot and row ids."""
    parts=[]
    for j,(name,meta) in enumerate(index.items()):
        if meta["archive"]:continue
        with np.load(out/"responses"/name) as z,np.load(trial/"fit"/name.replace(".npz","_check.npz")) as y:
            n=len(z["base"])
            require(n==len(y["error"]),"lost probe")
            if not n:continue
            require(np.array_equal(z["clock"][z["frame"]],z["pts"]),"probe PTS")
            parts.append(dict(source=np.full(n,j,np.int32),**{k:z[k] for k in
                            ("id","pts","kind","base","label","confirmed","direct","branch","shift")},
                           err=y["error"],cm=y["cm"],linear=y["linear"]))
    return mt.stacked(parts)


def arc_order(v):
    i=np.flatnonzero(v.kind==lr.ARC)
    order=i[np.argsort(v.id[i])]
    require(np.array_equal(v.id[order],np.arange(len(order))),"duplicate or missing circle address")
    return v.cm[order],v.err[order]


def subsets(d):
    yield "all","all"
    if d["programme"]!="all":yield d["programme"],"all"
    if d["mount"]!="all":yield "all",d["mount"]
    if d["programme"]!="all" and d["mount"]!="all":yield d["programme"],d["mount"]


def by_view(v,index):
    reg=defaultdict(list)
    source=list(index.values())
    i=np.r_[0,np.flatnonzero(np.diff(v.source))+1,len(v)]
    for lo,hi in zip(i,i[1:]):
        for k in subsets(source[v.source[lo]]):reg[k].append(slice(lo,hi))
    for (pg,m),pieces in sorted(reg.items()):
        yield pg,m,np.concatenate([v[p] for p in pieces]).view(np.recarray)


def diagnostics(v,index,cfg):
    for pg,m,d in by_view(v,index):
        line=(d.kind==lr.LINE)
        hist=d.kind==lr.HISTORY
        fresh=d.kind==lr.ARC
        confirmed=hist & d.confirmed
        tail=confirmed & (abs(d["base"])>=6.)
        raw=np.c_[d["base"],d.err]
        for h,mask in (("line",line),("focus",line & np.isin(d.label,cfg["focus"])),("far",d.kind==lr.REMOTE),
                       ("arc",fresh),("history",hist),("confirmed",confirmed),("tail",tail),
                       ("ambiguous",(hist|fresh)&(d.branch<=1.25)),("corner",d.kind==lr.CORNER)):
            if not mask.any():continue
            for label in ["all",*np.unique(d.label[mask])]:
                i=mask if label=="all" else mask&(d.label==label)
                y=raw[i]
                entry=dict(programme=pg,mount=m,group=h,label=label)
                if h=="corner":
                    require(np.array_equal(d.id[i][::2],d.id[i][1::2]) and
                            np.array_equal(d.pts[i][::2],d.pts[i][1::2]),"unpaired corner")
                    y=np.linalg.norm(y.reshape(-1,2,2),axis=1)
                yield dict(**entry,reading="source",**change(y))
                if h in ("confirmed","tail"):
                    yield dict(**entry,reading="reread",**change(y+d.shift[i,None]))


def installed(ctx,cfg,item,path,state):
    """Recover the actual output spline and common scene including all timing refinements."""
    pg,k,m,primary,w,f,c,sha=item
    b,sc,delta=lr.chart(ctx,cfg,item)
    from ..session.ptz_curve_repair import exposure_times
    with np.load(path) as z:
        registered=z.get("parent_time",z["time"])
        repeats=z.get("repeats",np.zeros(len(c.pts)-1,bool))
        require(np.array_equal(registered,c.time) and np.array_equal(z["time"],exposure_times(c.time,repeats)),
                "unverified change of exposure clock")
        if repeats.any():
            proof=z["repeat_evidence"]
            require(np.array_equal(proof[proof[:,-1]==1,0],np.flatnonzero(repeats)) and
                    z["repeat_luma"].shape==(len(proof),4),"missing repeat evidence")
        require(str(z["origin"])==sha and str(z["source"])==w["source_sha256"]
                and np.array_equal(z["pts"],c.pts) and np.array_equal(z["tb"],w["tb"])
                and np.allclose(z["delta"][-len(state):],state,atol=1.e-10,rtol=0)
                and np.allclose(sc.values+sc.directions@state,z["scene_values"],atol=1.e-11,rtol=0),
                "wrong camera reconstruction")
        plane=sc.plane(state)
        require((plane is None and "marking_plane" not in z) or
                (plane is not None and np.array_equal(plane,z.get("marking_plane"))),"wrong optical height")
        cam=replace(c,rig=z["rig"],ctrl=z["ctrl"],time=z["time"],first=float(z["first"]),dt=float(z["dt"]))
    return cam,sc.shifted(b,state)


def reread(ctx,cfg,item,out,trial,state,inputs,path):
    pg,k,m,primary,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
    result=dict(clock=c.pts,source=sha,tb=w["tb"])
    for folder,sources in inputs.items():
        record=sources[name]
        packet=out/folder/name
        require(digest(packet)==record["sha"],"native audit changed")
        z=arrays(packet)
        require(str(z["source_sha256"])==w["source_sha256"] and str(z["source"])==sha and
                np.array_equal(z["clock"],c.pts) and np.array_equal(z["tb"],w["tb"]),"other native clock")
        before=lr.check_sites(z,c,f,f,w["metres"],None)
        final=lr.check_sites(z,cam,f,after,w["metres"],None)
        require(np.allclose(before["error"],z["base"],rtol=0,atol=.0001) and
                len(final["error"])==len(z["base"])==sum(record["count"]),"incomplete original-image check")
        result.update({folder+"_error":final["error"],folder+"_cm0":before["cm"],
                       folder+"_cm":final["cm"],folder+"_proof":record["sha"]})
    save_arrays(path,**result)
    return digest(path)


def dense(ctx,job,cfg,out,trial,workers):
    """Audit the actual candidate at every original sample, including the extra neighbouring paint."""
    dest=trial/"direct"
    dest.mkdir(exist_ok=True)
    state=np.array(read(trial/"proposal.json")["state"])
    replay=read(trial/"replay.json")
    require(digest(trial/"proposal.json")==replay["proposal"],"different replay")
    inputs={h:read(out/h/"sources.json") for h in ("native","neighbours")}
    ref=dict(schema="rinkspace.native-replay/1",replay=digest(trial/"replay.json"),
             inputs={h:digest(out/h/"sources.json") for h in inputs})
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==ref,"changed direct check")
    else:save_json(dest/"inputs.json",ref)
    file=dest/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    seen=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=dest/name
            require(name not in seen and path.resolve().parent.parent==dest and
                    digest(trial/"fit"/name)==replay["files"][name],"dense replay camera changed")
            seen.add(name)
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"direct check changed")
            else:pending[name]=pool.submit(reread,ctx,cfg,item,out,trial,state,inputs,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%20==0:print("reprojected",len(saved),name,flush=True)
    require(seen==set(saved) and all(set(v)==seen for v in inputs.values()),"incomplete dense replay")
    return saved


def sector_pairs(frame,label,sector,stripe):
    """Pair two sides of a diameter only within one exposure of the same contour."""
    require(cv.ANGLES%2==0 and ((sector>=0)&(sector<cv.ANGLES)).all(),"circle sector")
    if not len(frame):return np.empty(0,int),np.empty(0,int)
    half=cv.ANGLES//2
    code=(frame.astype(np.int64)*(int(label.max())+1)+label)*cv.ANGLES+sector
    order=np.argsort(code)
    require((np.diff(code[order])>0).all(),"repeated arc sample")
    i=np.flatnonzero(stripe|(sector<half))
    j=order[np.searchsorted(code[order],code[i]+half).clip(0,len(order)-1)]
    j[stripe[i]]=i[stripe[i]]
    valid=stripe[i]|(code[j]==code[i]+half)
    return i[valid],j[valid]


def temporal_support(old,uv,sector,frame,points,reading,count):
    """Map an old sector to the very same PTS and raw pixels in a dense scan.

    Codes use the original frame index, never a rounded time nor the new fit.
    """
    parent=old["frame"].astype(np.int64)*count+old["code"]
    src=parent*cv.ANGLES+old["sector"]
    current=(frame.astype(np.int64)*count+points)*cv.ANGLES+sector
    require(len(np.unique(src))==len(src) and len(np.unique(current))==len(current),
            "non-unique native address")
    _,i,j=np.intersect1d(src,current,assume_unique=True,return_indices=True)
    discrepancy=np.linalg.norm(uv[j]-old["uv"][i],axis=1)
    require(np.max(discrepancy,initial=0.)<1.e-6 and
            np.allclose(reading[j],old["reading"][i],rtol=0.,atol=1.e-6),
            "same address has different measurements")
    pair=np.zeros(len(frame),bool)
    pair[j]=True
    support=np.zeros(len(frame),bool)
    support[j]=old["eligible"][i]
    return pair,support,np.setdiff1d(np.arange(len(src)),i,assume_unique=True),dict(sparse=len(src),common=len(i),missing=len(src)-len(i),
            native=len(current),eligible=int(support.sum()),max_pixel=float(np.max(discrepancy,initial=0.)))


def missing_directions(out,name,old,absent,pg,k,mount):
    """Retain the native window state even for an unobservable earlier direction."""
    if not len(absent):return []
    pending={(int(old["frame"][i]),str(old["label"][i]),int(old["sector"][i])):i for i in absent}
    require(len(pending)==len(absent),"non-unique missing direction")
    result=[]
    for src,sha in read(out/"native"/"sources.json")[name]["files"].items():
        path=out/"native"/name[:-4]/src
        require(digest(path)==sha,"changed angular capture")
        with np.load(path) as z:
            if "arc_frame" not in z:continue
            t=z["arc_frame"]
            keys=list(pending)
            hits=np.flatnonzero(np.isin(t,[s[0] for s in keys]))
            if not len(hits):continue
            labels=z["arc_labels"][z["arc_label"][hits]]
            flags=z["arc_flags"][hits]
            sector=z["arc_sector"][hits]
            for j,h,f,s in zip(t[hits],labels,flags,sector):
                key=int(j),str(h),int(s)
                if key not in pending:continue
                i=pending.pop(key)
                why={0:"not_sampled",1:"no_mask",2:"clipped_or_hidden",3:"profile_failed"}[int(f)]
                result.append(dict(programme=pg,shot=k,mount=mount,pts=int(old["pts"][i]),label=str(h),
                                   sector=int(s),u=old["uv"][i,0],v=old["uv"][i,1],
                                   eligible=int(old["eligible"][i]),reason=why))
        if not pending:break
    require(not pending,"lost sparse sector on the original sensor")
    return result


def support_contrasts(a):
    """Separate a previous local-scale solvability mask from denser timing.

    Condition only on common (programme, view, physical angle, material)
    groups. Within each group report every count available to each head.
    """
    resolved=a.branch>1.25
    modes=[("eligible",a.eligible),("same_pixels",a.matched),
           ("same_resolved",a.matched&resolved),("dense_resolved",resolved)]
    levels={s:{} for s,_ in modes}
    for row in compare_views(a,modes=modes):
        key=tuple(row[h] for h in ("programme","view","label","degrees"))
        levels[row["scope"]][key]=row
    common=sorted(set.intersection(*(set(v) for v in levels.values())))
    return [group[k] for k in common for group in levels.values()]


def direct_pairs(out,trial,index,cfg,*,original=None):
    """Native direction groups and two flanks of the same annulus on fixed support."""
    tags=cfg["labels"]+cfg["control"][1:]
    parts=[]
    for name,sha in read(trial/"direct"/"files.json").items():
        require(digest(trial/"direct"/name)==sha,"dense check changed")
        pg,k=name[:-4].split("/")
        with np.load(out/"native"/name) as z,np.load(trial/"direct"/name) as a:
            require(str(a["native_proof"])==digest(out/"native"/name),"changed acquisition")
            if not len(z["base"]):continue
            take=np.flatnonzero(z["kind"]==lr.ARC)
            if not len(take):continue
            tags_,code=np.unique(z["label"][take],return_inverse=True)
            lab=np.array([tags.index(h) for h in tags_])[code]
            t=z["frame"][take]
            s=z["id"][take]
            i,j=sector_pairs(t,lab,s,lab==0)
            k1,k2=take[i],take[j]
            n=len(i)
            cm=np.c_[a["native_cm0"],a["native_cm"]]
            v=cm[k1]+(k1!=k2)[:,None]*cm[k2]
            info={}
            if original is not None:
                circles,eligible,measurements,counts,missing=original
                selected=np.flatnonzero((circles.pg==pg)&(circles.shot==k))
                with np.load(out/"responses"/name) as previous:
                    p=np.flatnonzero(previous["kind"]==lr.ARC)
                    src=previous["id"][p]
                    require(np.array_equal(np.sort(src),selected)
                            and np.array_equal(previous["pts"][p],circles.pts[src])
                            and np.array_equal(previous["label"][p],circles.label[src])
                            and np.array_equal(z["clock"],previous["clock"]),"sparse circle address")
                    old=dict(frame=previous["frame"][p],uv=previous["uv"][p],sector=circles.sector[src],
                             label=circles.label[src],pts=circles.pts[src],
                             code=np.array([tags.index(h) for h in circles.label[src]],int),
                             eligible=eligible[src],reading=measurements[src])
                    mask,valid,absent,census=temporal_support(old,z["uv"][take],s,t,lab,cm[take],len(tags))
                    counts.append(dict(programme=pg,shot=k,mount=index[name]["mount"],**census))
                    missing.extend(missing_directions(out,name,old,absent,pg,k,index[name]["mount"]))
                    info=dict(matched=mask[i]&mask[j],eligible=valid[i]&valid[j])
            parts.append(dict(**info,pg=np.full(n,pg),shot=np.full(n,k),mount=np.full(n,index[name]["mount"]),
                              pts=z["pts"][k1],label=np.array(tags)[lab[i]],sector=s[i],
                              branch=np.minimum(z["branch"][k1],z["branch"][k2]),
                              before=v[:,0],after=v[:,1]))
    return mt.stacked(parts)


def compare_views(a,*,min_count=2,modes=None):
    """No dependence on fitted error or changed projections for pairing."""
    if modes is None:modes=[("native",np.ones(len(a),bool)),("resolved",a.branch>1.25)]
    for scope,take in modes:
        ids=np.flatnonzero(take)
        by=defaultdict(dict)
        for part in sorted(set(zip(a.pg[ids],a.mount[ids]))):
            pg,m=part
            pick=ids[(a.pg[ids]==pg)&(a.mount[ids]==m)]
            labels,idx=np.unique(a.label[pick],return_inverse=True)
            val=idx*cv.ANGLES+a.sector[pick]
            order=np.argsort(val)
            for g in np.split(order,np.flatnonzero(np.diff(val[order]))+1):
                if len(g)<min_count:continue
                v=pick[g]
                h=int(val[g[0]])
                by[pg,labels[h//cv.ANGLES],h%cv.ANGLES][m]=(len(v),np.median(np.c_[a.before[v],a.after[v]],0))
        for (pg,label,s),views in sorted(by.items()):
            if "main" not in views:continue
            n,x=views["main"]
            for view,(count,y) in sorted(views.items()):
                if view=="main":continue
                yield dict(programme=pg,scope=scope,label=label,view=view,main=n,repeats=count,
                           method="single" if label.endswith(":centreline") else "diameter",
                           degrees=s*360./cv.ANGLES,before=y[0]-x[0],after=y[1]-x[1],
                           first_before=x[0],first_after=x[1],second_before=y[0],second_after=y[1])


def vertical_stats(a,c,f):
    from .ptz_balance import trace
    sel=np.flatnonzero(a["accepted"])
    if not len(sel):return np.empty((0,3))
    v=trace(c,f,a["frame"][sel],a["path"][sel])
    dx,dy=np.moveaxis(np.gradient(v,axis=1),2,0)
    p=a["uv"][sel]
    diff=p[:,:,0]+a["centre"][sel]-v[:,:,0]-(p[:,:,1]-v[:,:,1])*dx/dy
    w=a["valid"][sel]
    require(np.isfinite(diff[w]).all(),"lost vertical sample")
    def mean(x):return np.where(w,x,0.).sum(1)/w.sum(1)
    y=p[:,:,1]
    h=y-mean(y)[:,None]
    tilt=mean(diff*h)/mean(h*h)
    return np.c_[mean(diff),tilt,tilt*a["height"][sel]]


def compared_verticals(item,base,cfg,out,trial,path):
    """Keep original horizontal readings and the whole upright at fixed measured rows."""
    pg,k,m,primary,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    data=out/"uprights"/name
    with np.load(data) as z:a={h:z[h] for h in z if h not in ("raw","mid","contrast","width")}
    require(np.array_equal(c.pts,a["clock"]) and str(a["camera"])==sha and str(a["source"])==w["source_sha256"],
            "different vertical reading")
    x=np.flatnonzero(a["accepted"])
    q=dict(clock=c.pts,tb=w["tb"],source=sha,native=digest(data),frame=a["frame"][x],path=a["path"][x],
           response=a["response"],pts=c.pts[a["frame"][x]],before=vertical_stats(a,c,f))
    if trial is not None:
        state=np.array(read(trial/"proposal.json")["state"])
        cam,after=installed(base,cfg,item,trial/"fit"/name,state)
        q["after"]=vertical_stats(a,cam,after)
    elif len(x):
        # Original print measurements are compared at their own image y.
        # Two neighbouring rows must both have passed the wide profile gate.
        b=lf.restore(base,cfg,item)[0].b
        n=b.n_current
        pack=b.a
        group=lambda fr,pid:fr.astype(np.int64)*len(f.keys)+pid
        code=group(a["frame"][x],a["path"][x])
        require((np.diff(code)>0).all(),"duplicate vertical")
        query=group(pack["frame"][:n],pack["path"][:n])
        j=np.searchsorted(code,query).clip(max=len(code)-1)
        ids=np.flatnonzero(query==code[j])
        left=j[ids]
        grid=x[left]
        pts=a["uv"][grid]
        yy=pts[:,:,1]
        obs=pack["uv"][ids]
        down=np.where(yy[:,-1]>yy[:,0],1.,-1.)
        col=np.sum((yy-obs[:,1,None])*down[:,None]<0,axis=1)
        top=np.clip(col,1,yy.shape[1]-1)
        idx=np.arange(len(col))
        def spans(k):
            return a[k][grid,top-1],a[k][grid,top]
        p,r=spans("valid")
        ok=p&r&(col>0)&(col<yy.shape[1])
        x0,x1=spans("uv")
        d0,d1=spans("centre")
        dx=x1[:,0]-x0[:,0]
        t=(obs[:,1]-x0[:,1])/(x1[:,1]-x0[:,1])
        base_x=x0[:,0]+dx*t
        read_x=base_x+d0+(d1-d0)*t
        q.update(ids=ids[ok],index=left[ok],uv=obs[ok],actual=read_x[ok],reference=base_x[ok],
                 protected=(pack["fixed"][ids]|pack.get("protected",pack["fixed"])[ids])[ok])
    save_arrays(path,**q)
    return digest(path)


def compare_verticals(ctx,job,base,cfg,out,workers,trial=None):
    folder=(trial or out)/"strokes"
    folder.mkdir(exist_ok=True)
    file=folder/"files.json"
    saved=read(file) if file.exists() else {}
    src=read(out/"uprights"/"files.json")
    if trial:sol=read(trial/"replay.json")
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder and digest(out/"uprights"/name)==src[name],
                    "upright scan changed")
            if trial:require(digest(trial/"fit"/name)==sol["files"][name],"upright replay changed")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"upright check changed")
            else:pending[name]=pool.submit(compared_verticals,item,ctx if trial else base,cfg,out,trial,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
    require(set(saved)==set(src),"partial upright comparison")
    return saved


def upright_levels(z):
    """Difference between two luma estimators on the identical valid scan rows."""
    ix=np.flatnonzero(z["accepted"])
    valid=z["valid"][ix]
    def mean(x):return np.where(valid,x,0.).sum(1)/valid.sum(1)
    h=z["uv"][ix,:,1]
    h=h-mean(h)[:,None]
    d=z["mid"][ix]-z["centre"][ix]
    bias=mean(d)
    tilt=mean(d*h)/mean(h*h)
    return np.c_[bias,tilt,tilt*z["height"][ix]]


def upright_evidence(out,trial,index):
    """Original readings are never relabelled as the independent vertical observation."""
    all_edges=[]
    original=[]
    manifests={k:read(p/"files.json") for k,p in (("base",out/"strokes"),("fit",trial/"strokes"),
                                                  ("proof",out/"uprights"))}
    require(set(manifests["fit"])==set(manifests["base"])==set(manifests["proof"]),"vertical source list")
    for name,sha in manifests["proof"].items():
        before,after,raw=out/"strokes"/name,trial/"strokes"/name,out/"uprights"/name
        require(sha==digest(raw) and manifests["base"][name]==digest(before)
                and manifests["fit"][name]==digest(after),"changed stroke check")
        b,a=arrays(before),arrays(after)
        require(str(a["native"])==str(b["native"])==sha and all(np.array_equal(b[h],a[h]) for h in
                ("tb","source","clock","frame","path","pts","before","response")),"different vertical station")
        if not len(b["frame"]):continue
        with np.load(raw) as z:
            delta=upright_levels(z)
            dt=float(z["readout"])
        def columns(n):
            return {k:np.full(n,index[name][k]) for k in ("programme","mount","shot")}
        all_edges.append(dict(**columns(len(delta)),pts=b["pts"],path=b["path"],x=b["response"],
                              ms=np.full(len(delta),dt),before=b["before"],after=a["after"],difference=delta))
        if len(b["ids"]):
            original.append(dict(**columns(len(b["ids"])),pts=b["pts"][b["index"]],x=b["response"][b["index"]],
                                 old=b["uv"][:,0]-b["actual"],camera=b["reference"]-b["actual"],
                                 protected=b["protected"]))
    return mt.stacked(all_edges),mt.stacked(original)


def upright_tables(edges,original):
    """Report speed strata for both shoulder midpoints and half-luma crossings."""
    from .ptz_balance import timing_fit
    result=[]
    timing=[]
    for pg in ["all",*np.unique(edges.programme)]:
        for m in ["all",*np.unique(edges.mount)]:
            def select(a):
                ok=np.ones(len(a),bool)
                if pg!="all":ok&=a.programme==pg
                if m!="all":ok&=a.mount==m
                return a[ok]
            z=select(edges)
            r=select(original)
            if not len(z):continue
            for estimator,diff in (("shoulders",np.zeros_like(z.difference)),("half",z.difference)):
                a=z.before+diff
                b=z.after+diff
                ms,info=timing_fit(z.x,a[:,1]+z.ms*z.x,z.path)
                timing.append(dict(programme=pg,mount=m,estimator=estimator,n=len(z),ms=ms,information=info,
                                   left=int((z.x<-.0005).sum()),right=int((z.x>.0005).sum())))
                for speed,gate in (("all",lambda v:np.isfinite(v)),("slow",lambda v:abs(v)<.0002),
                                   ("fast",lambda v:abs(v)>=.0008),("very_fast",lambda v:abs(v)>=.0016)):
                    ok=gate(z.x)
                    if not ok.any():continue
                    key=dict(programme=pg,mount=m,speed=speed,estimator=estimator)
                    for j,measure in ((0,"offset"),(2,"tilt_height")):
                        result.append(dict(**key,measure=measure,**change(np.c_[a[ok,j],b[ok,j]])))
                    match=gate(r.x)
                    if estimator=="shoulders" and match.any():
                        # These two columns are distances to the same re-read
                        # pixel. They compare the old address and old model.
                        result.append(dict(**key,measure="old_point_vs_old_projection",
                                           **change(np.c_[r.old[match],r.camera[match]])))
    return result,timing


def band_groups(frame,label,sector):
    """Two concentric colours, their opposites and their shared direction, in one exposure."""
    require(np.isin(label,[1,2,4,5]).all(),"not the outer/middle band")
    i,j=sector_pairs(frame,label,sector,np.zeros(len(frame),bool))
    lab=label[i]
    code=(frame[i].astype(np.int64)*cv.ANGLES+sector[i])*2+(lab>=4)
    outer=(lab==1)|(lab==4)
    _,p,q=np.intersect1d(code[outer],code[~outer],assume_unique=True,return_indices=True)
    p,q=np.flatnonzero(outer)[p],np.flatnonzero(~outer)[q]
    return np.c_[i[p],j[p],i[q],j[q]]


def band_evidence(ctx,job,cfg,out,trial,workers):
    """Hold angle, exposure, and all four physical edge addresses fixed as thresholds change."""
    from .ptz_geometry import on_ice

    tags=cfg["labels"]+cfg["control"][1:]
    state=np.array(read(trial/"proposal.json")["state"])
    files=read(out/"flanks"/"files.json")
    methods=tuple(arrays(out/"flanks"/next(iter(files)))["methods"])
    def one(item):
        pg,k,m,primary,w,f,c,sha=item
        name=pg+"/"+k+".npz"
        require(files[name]==digest(out/"flanks"/name),"colour profiles changed")
        z=arrays(out/"flanks"/name)
        ids=z["index"]
        require(tuple(z["methods"])==methods and digest(out/"native"/name)==str(z["source"]),"changed colour source")
        if not len(ids):return
        with np.load(out/"native"/name) as s:
            branch=s["branch"][ids]
            i=np.flatnonzero(branch>1.25)
            uv,frame,no=(s[h][ids[i]]for h in ("uv","frame","n"))
        names,code=np.unique(z["label"][i],return_inverse=True)
        lab=np.array([tags.index(x) for x in names],int)[code]
        indices=band_groups(frame,lab,z["sector"][i])
        if not len(indices):return
        select,inverse=np.unique(indices.ravel(),return_inverse=True)
        rows_=i[select]
        cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
        table=np.full((len(select),len(methods),2),np.nan)
        for h,(camera,scene) in enumerate(((c,f),(cam,after))):
            centre={p["label"]:np.array(p["parameters"][:4])for p in scene.paths.values() if p["kind"]==1}
            ctr=np.array([centre[n] for n in names])[code[select]]
            for j,x in enumerate(z["shift"][rows_].T):
                use=np.isfinite(x)
                if not use.any():continue
                u=select[use]
                pos,_=on_ice(f.core,camera,frame[u],uv[u]+no[u]*x[use,None],plane=getattr(scene,"marking_plane",None))
                table[use,j,h]=(np.linalg.norm(pos-ctr[use,:2],axis=1)-ctr[use,3])*w["metres"]*100.
        with np.load(trial/"direct"/name) as result:
            require(all(np.allclose(table[:,0,h],result[q][ids[rows_]],atol=1.e-7,rtol=0)
                    for h,q in enumerate(("native_cm0","native_cm"))),"different diameter")
        O,R=table[inverse.reshape(-1,4)].reshape(-1,2,2,len(methods),2).sum(2).transpose(1,0,2,3)
        j=indices[:,0]
        return dict(pts=z["pts"][i[j]],pg=np.full(len(j),pg),shot=np.full(len(j),k),mount=np.full(len(j),m),
                    label=np.array(tags)[lab[j]],sector=z["sector"][i[j]],addresses=ids[i[indices]],
                    data=np.stack([O,R,.5*(O+R),.5*(O-R)],axis=1))
    with ThreadPoolExecutor(workers) as pool:
        pieces=[p for p in pool.map(one,cv.items(ctx,job)) if p is not None]
    require(pieces,"no complete colour bands")
    return mt.stacked(pieces),methods


def band_statistics(a,methods):
    """On complete four-edge readings, separate diameter of mid-band and radial band width."""
    records=[]
    support=[]
    for name,channels in (("luminance",list(range(5))),("colour",[0,5])):
        take=np.isfinite(a["data"][:,:,channels,:]).all((1,2,3))
        groups=defaultdict(lambda:defaultdict(list))
        for i in np.flatnonzero(take):groups[a.pg[i],a.label[i],a.sector[i]][a.mount[i]].append(i)
        for view in ("end","secondary"):
            hits=defaultdict(list)
            for (pg,label,s),v in sorted(groups.items()):
                if min(len(v["main"]),len(v[view]))<2:continue
                hits[label].append(pg)
                def stats(m):return np.median(a["data"][v[m]][:,:,channels,:],axis=0)
                result=stats(view)-stats("main")
                for j,g in enumerate(("outer","middle","diameter","width")):
                    for b,h in enumerate(channels):
                        u,w=result[j,b]
                        records.append(dict(programme=pg,label=label,scope=name,view=view,degrees=s*360./cv.ANGLES,
                                            main=len(v["main"]),repeats=len(v[view]),measure=g,method=methods[h],
                                            before=u,after=w))
            for label in np.unique(a.label):
                v=hits[label]
                support.append(dict(scope=name,label=label,view=view,units=len(v),programmes=len(set(v)),
                                    complete=int(np.sum(take&(a.label==label)&np.isin(a.mount,["main",view])))))
    return records,support


def archive_checks(ctx,job,cfg,out,trial,index):
    """Frozen calibration poses. No changes to registrations, even on the full replay."""
    from ..storage import AssetStore
    from .ptz_geometry import field

    cal=AssetStore(Path.cwd()).data/cfg["calibration"]["root"]
    state=np.array(read(trial/"proposal.json")["state"])
    b,sc,_=lr.chart(ctx,cfg,next(iter(cv.items(ctx,job))))
    w=next(iter(ctx[0].values()))
    f=field(w)
    after=sc.shifted(b,state)
    lines=read(out/"scan"/"controls.json")["hashes"]
    curves=read(out/"reference"/"arcs.json")["files"]
    parts=[]
    cameras=[]
    path={v["label"]:np.asarray(v["parameters"][:4]) for v in f.paths.values() if v["kind"]==1}
    for fid,row,c,m,z in lc.archive(cal,cfg["calibration"]):
        meta=index["archive/"+fid+".npz"]
        require(row["programme"]==meta["binding"] and m==meta["mount"] and
                row["source_video_sha256"]==meta["source"] and np.allclose(z["scene_values"],sc.values,
                atol=1.e-10,rtol=0),"different frozen calibration")
        size=0
        def append(x):
            n=len(x["base"])
            if not n:return
            require(np.all(x["pts"]==c.pts[0]),"wrong calibration clock")
            q=dict(x,frame=np.zeros(n,int))
            a=lr.check_sites(q,c,f,f,w["metres"],None)
            v=lr.check_sites(q,c,f,after,w["metres"],None)
            require(np.allclose(a["error"],x["base"],rtol=0,atol=2.e-5),"different calibration reading")
            parts.append(dict(pg=np.full(n,row["programme"]),frame=np.full(n,fid),mount=np.full(n,m),
                              **{k:x[k] for k in ("kind","label","pts","uv","n","base","xyz")},
                              err=v["error"],cm0=a["cm"],cm=v["cm"]))
        rel="clean/archive/"+fid+".npz"
        if rel in lines:
            src=out/"scan"/rel
            require(digest(src)==lines[rel],"different calibration lines")
            v=arrays(src)
            size+=len(v["px"])
            append(dict(label=v["labels"][v["label"]],kind=np.where(v["metric"],lr.LINE,lr.REMOTE),
                        pts=v["pts"],xyz=v["world"],n=v["norm"],uv=v["obs"],base=v["px"]))
        rel=fid+"_check.npz"
        if rel in curves:
            src=out/"reference"/rel
            require(digest(src)==curves[rel],"different calibration arcs")
            v=arrays(src)
            ok=v["clean"]
            if ok.any():
                label=v["label"][ok]
                p=np.array([path[h] for h in label])
                angle=v["sector"][ok]*2.*np.pi/cv.ANGLES
                xyz=p[:,:3].copy()
                xyz[:,:2]+=p[:,3,None]*np.c_[np.cos(angle),np.sin(angle)]
                y=v["px"][ok]
                n=v["norm"][ok]
                append(dict(pts=v["pts"][ok],xyz=xyz,kind=np.full(len(y),lr.ARC),n=n,
                            label=label,uv=v["uv"][ok]+y[:,None]*n,base=y))
                size+=len(y)
        cameras.append(dict(frame=fid,programme=row["programme"],mount=m,pts=row["pts"],tb=row["time_base"],
                            readings=size,raw=row["decoded_bgr_sha256"]))
    require(len(cameras)==sum(d["archive"] for d in index.values()),"partial calibration")
    return mt.stacked(parts),cameras


def archive_table(a,cfg):
    for pg in ("all",*np.unique(a.pg)):
        for m in ("all",*np.unique(a.mount)):
            mask=np.ones(len(a),bool)
            if pg!="all":mask&=a.pg==pg
            if m!="all":mask&=a.mount==m
            d=a[mask]
            for key,ok in (("arc",d.kind==lr.ARC),("line",d.kind==lr.LINE),
                           ("focus",(d.kind==lr.LINE)&np.isin(d.label,cfg["focus"])),
                           ("angle_only",d.kind==lr.REMOTE)):
                if not ok.any():continue
                for h in ("all",*np.unique(d.label[ok])):
                    take=ok if h=="all" else ok&(d.label==h)
                    yield dict(programme=pg,mount=m,group=key,label=h,frames=len(np.unique(d.frame[take])),
                               **change(np.c_[d["base"][take],d.err[take]]))


def geometry_checks(ctx,job,cfg,out,trial,dest,index,workers,*,resection=False):
    """Fixed-support directional tests alongside all-exposure measurements."""
    v=sites(out,trial,index)
    cm,px=arc_order(v)
    triples,angles=paired(ctx[-1]/cfg["metric"],index,dest,cfg,cm,px)
    csv_file(dest/"profiles.csv",list(diagnostics(v,index,cfg)))
    del v
    old,z=arc_index(ctx[-1]/cfg["metric"],index)
    census=[]
    missing=[]
    reference=(old,np.isfinite(z["cm"][:,:4]).all(1),np.c_[z["cm"][:,0],cm],census,missing)
    direct=direct_pairs(out,trial,index,cfg,original=reference)
    require(sum(r["sparse"] for r in census)==len(cm),"unaccounted original arcs")
    csv_file(dest/"direction_matches.csv",census)
    csv_file(dest/"direction_gaps.csv",missing,["programme","shot","mount","pts","label","sector","u","v",
                                                "eligible","reason"])
    matched=support_contrasts(direct)
    csv_file(dest/"direction_support.csv",matched)
    csv_file(dest/"direction_sensitivity.csv",list(breakdown(matched,("scope","method","label","view"))))
    records=list(compare_views(direct))
    native=list(breakdown(records,("scope","method","label","view")))
    csv_file(dest/"native_directions.csv",records)
    csv_file(dest/"native_angles.csv",native)
    bearings=bearing_checks(ctx,job,cfg,out,trial,dest,workers)
    a,b=band_evidence(ctx,job,cfg,out,trial,workers)
    records,support=band_statistics(a,b)
    csv_file(dest/"bands.csv",records)
    csv_file(dest/"band_support.csv",support)
    csv_file(dest/"band_scores.csv",list(breakdown(records,("label","scope","view","measure","method"))))
    u,old=upright_evidence(out,trial,index)
    results,times=upright_tables(u,old)
    csv_file(dest/"upright_scores.csv",results)
    csv_file(dest/"upright_times.csv",times)
    v,cameras=archive_checks(ctx,job,cfg,out,trial,index)
    csv_file(dest/"archive_frames.csv",cameras)
    csv_file(dest/"archive_scores.csv",list(archive_table(v,cfg)))
    extra={}
    if resection:
        from ..session import ptz_reference_fit
        extra["archive_refit"]=ptz_reference_fit.audit(ctx,job,cfg,trial,dest,v,cameras)
    groups=[]
    for pg in ("all",*sorted({r["programme"] for r in triples})):
        t=[r for r in triples if pg=="all" or r["programme"]==pg]
        groups.append(dict(programme=pg,n=len(t),**{h+"_"+mode:sum(r[h+"_"+mode] for r in t)
                            for h in ("better","conflict") for mode in ("linear_axes","after")}))
    csv_file(dest/"triple_scores.csv",groups)
    return dict(triples=groups,archive=len(cameras),archive_sites=len(v),directions=len(direct),bearings=bearings,**extra,
                angular=[r for r in angles if r["programme"]=="all" and r["scope"]=="paired"],
                native=[r for r in native if r["programme"]=="all" and r["scope"]=="native"])


def report(ctx,job,base,cfg,out,trial,dest,index,recipe,workers):
    """Material, scene and motion reports refer to one physical replay."""
    from collections import Counter
    from . import ptz_line_audit as la, ptz_line_gallery as gallery
    print("Auditing native measurements and every time interval",flush=True)
    shots,scores,spans,transitions=la.acceptance(ctx,job,cfg,out,trial,dest,index)
    alerts,_,_,_=la.evidence(ctx,job,cfg,out,trial,dest)
    require(len(alerts)==len(spans),"lost sustained alert")
    counts={h:sum(r[h] for r in shots) for h in ("exposures","sensor_exposures","repeats","intervals","missing_frames","primary",
            "admitted","prior_rejected","examined","blocked","edited","ring","graphic","plate","prior")}
    result=dict(schema="rinkspace.line-results/1",name=recipe["name"],origin=recipe["origin"],
                programmes=len({r["programme"] for r in shots}),shots=len(shots),**counts,
                spans=dict(Counter(r["flag"] for r in alerts)),support=dict(Counter(r["category"] for r in alerts)),
                scores=[r for r in scores if r["mount"]==r["programme"]=="all"])
    if recipe.get("continuous") or (recipe.get("timing") or {}).get("continuous") is not None:
        print("Evaluating continuous background motion",flush=True)
        flow,metrics=la.continuous(ctx,job,cfg,out,trial,dest,workers)
        require(len(flow)==counts["intervals"],"missing exposure interval")
        result.update(flow=[r for r in metrics if r["mount"]==r["programme"]=="all"],
                      tracks=sum(r["support"] for r in flow),observed=sum(r["observed"] for r in flow))
    print("Checking diameter pairs, band widths, corners and calibration frames",flush=True)
    result.update(geometry_checks(ctx,job,cfg,out,trial,dest,index,workers,resection=recipe.get("resection",False)))
    if recipe.get("stripes"):
        print("Verifying straight-line alerts against both raw profile windows",flush=True)
        result["stripes"]=la.stripe_review(ctx,job,cfg,out,trial,dest,workers)
    if recipe.get("colour"):
        from . import ptz_panel_rows
        print("Measuring signed print widths at fixed image rows",flush=True)
        result["colour"]=ptz_panel_rows.colour_audit(ctx,job,cfg,out,trial,dest,workers)
        if recipe.get("columns"):
            result["columns"]=ptz_panel_rows.column_audit(ctx,job,cfg,out,trial,dest,workers)
    if recipe.get("rails"):
        from . import ptz_rail_profiles
        print("Comparing visible band edges and the physical ice boundary",flush=True)
        result["rails"]=ptz_rail_profiles.audit_rails(ctx,job,cfg,out,trial,dest,workers)
    if recipe.get("height_profiles"):
        from . import ptz_marking_plane
        print("Separating local XY shifts from apparent paint height",flush=True)
        result["height_profiles"]=ptz_marking_plane.audit(ctx,job,cfg,out,trial,dest,workers)
    if recipe.get("lettering"):
        from . import ptz_print_audit
        print("Checking whole words against original luma",flush=True)
        windows=recipe.get("letter_windows",False)
        exposure=recipe.get("letter_motion",False)
        result["lettering"]=ptz_print_audit.audit(ctx,job,cfg,out,trial,dest,workers,recipe["lettering"],
                                                   windows=windows,exposure=exposure)
        if recipe.get("letter_pairs"):
            result["local_tracking"]=ptz_print_audit.local_audit(ctx,job,cfg,out,trial,dest,workers)
            if recipe.get("letter_lag_ms"):
                result["window_tracking"]=ptz_print_audit.local_audit(ctx,job,cfg,out,trial,dest,workers,ms=recipe["letter_lag_ms"])
        if recipe.get("print_reference"):
            result["print_reference"]=ptz_print_audit.audit(ctx,job,cfg,out,trial,dest,workers,
                                                            recipe["lettering"],reference=recipe["print_reference"],
                                                            windows=windows,exposure=exposure)
            result["print_paired"]=ptz_print_audit.compare(dest)
    alerts,result["alert_review"]=la.alert_report(alerts,dest,recipe)
    save_json(dest/"recipe.json",recipe)
    print("Reading original pixels for the local viewer",flush=True)
    result["views"]=gallery.build(ctx,job,base,cfg,out,trial,dest,recipe,result,shots,alerts)
    refs=[trial/p for p in ("proposal.json","replay.json","direct/files.json","strokes/files.json")]
    refs+=[dest/p for p in ("inputs.json","recipe.json","parameters/cameras.json","gallery/photos.json","index.html")]
    refs+=sorted(dest.glob("*.csv"))
    if "rails" in result:refs.append(dest/"visible_rails.npz")
    if "archive_refit" in result:refs+=sorted((dest/"reference").glob("*.npz"))
    result["hashes"]={p.relative_to(dest).as_posix():digest(p) for p in refs}
    save_json(dest/"report.json",result)
    print("Verified",result["programmes"],"programmes",counts["exposures"],"exposures",dest/"index.html",flush=True)
    return result


def radial_offsets(f,cam,frame,uv,tags,code,sector,metres,cm):
    """Orientation around the current circle centre at each measured pixel."""
    from .ptz_geometry import on_ice
    definitions={p["label"]:p["parameters"][:4] for p in f.paths.values() if p["kind"]==1}
    world,_=on_ice(f.core,cam,frame,uv,plane=getattr(f,"marking_plane",None))
    shape=np.array([definitions[t] for t in tags])[code]
    delta=world-shape[:,:2]
    radius=np.linalg.norm(delta,axis=1)
    require((radius>0.).all() and np.allclose(cm,100.*metres*(radius-shape[:,3]),rtol=0.,atol=1.e-6),
            "inconsistent measured radius")
    degrees=np.degrees(np.arctan2(delta[:,1],delta[:,0]))-sector*(360./cv.ANGLES)
    return (degrees+180.)%360.-180.


def interpolated_controls(frame,code,sector,offset,cm,tags):
    """Two evaluations of the *same* bracketing pixels, including one-sided stripes."""
    i,j,w,angle=cv.bearing_samples(frame,code,sector,offset)
    v=(1.-w[:,None])*cm[i]+w[:,None]*cm[j]
    label=code[i]
    t=frame[i]
    l,r=sector_pairs(t,label,angle,label==0)
    diameter=dict(frame=t[l],label=label[l],sector=angle[l],error=v[l]+(l!=r)[:,None]*v[r])
    # One width compares two different radii on one side. The odd part of
    # that width cancels a common radius correction in this very exposure.
    outer=[]
    middle=[]
    for a,name in enumerate(tags):
        if not name.endswith(":outer"):continue
        other=name[:-len(":outer")]+":middle"
        if other not in tags:continue
        left=np.flatnonzero(label==a)
        right=np.flatnonzero(label==tags.index(other))
        key=t.astype(np.int64)*cv.ANGLES+angle
        _,p,q=np.intersect1d(key[left],key[right],assume_unique=True,return_indices=True)
        outer.extend(left[p])
        middle.extend(right[q])
    l,r=np.asarray(outer,int),np.asarray(middle,int)
    width=dict(frame=t[l],label=label[l],sector=angle[l],error=v[l]-v[r])
    u,h=sector_pairs(t[l],label[l],angle[l],np.zeros(len(l),bool))
    odd=dict(frame=t[l[u]],label=label[l[u]],sector=angle[l[u]],error=.5*(width["error"][u]-width["error"][h]))
    return diameter,width,odd


def bearing_checks(ctx,job,cfg,out,trial,dest,workers):
    """Retain nominal directions and contrast both choices of angular bracket.

    Neither pose can select the better fit. At a fixed choice of grid each
    before/after column uses the same interpolation weights, match and PTS.
    Also compare the intersection of valid addresses on both grids.
    """
    tags=cfg["labels"]+cfg["control"][1:]
    state=np.array(read(trial/"proposal.json")["state"])
    direct=read(trial/"direct"/"files.json")
    def one(item):
        pg,k,m,_,w,f,c,sha=item
        name=pg+"/"+k+".npz"
        source=out/"native"/name
        path=trial/"direct"/name
        require(digest(path)==direct[name],"changed physical angle measurements")
        with np.load(source) as z,np.load(path) as d:
            require(str(d["native_proof"])==digest(source) and np.array_equal(z["clock"],c.pts)
                    and str(z["source"])==sha,"other angle data")
            if not len(z["base"]):return []
            q=np.flatnonzero((z["kind"]==lr.ARC)&(z["branch"]>1.25))
            if not len(q):return []
            t,uv,s=z["frame"][q],z["uv"][q],z["id"][q]
            labs,rev=np.unique(z["label"][q],return_inverse=True)
            code=np.array([tags.index(h) for h in labs])[rev]
            cm=np.c_[d["native_cm0"][q],d["native_cm"][q]]
        cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
        estimates=[]
        for h,(g,a) in enumerate(((f,c),(after,cam))):
            da=radial_offsets(g,a,t,uv,tags,code,s,w["metres"],cm[:,h])
            estimates.append(interpolated_controls(t,code,s,da,cm,tags))
        result=[]
        for quantity,(old,new) in zip(("diameter","width","odd"),zip(*estimates)):
            def keys(z):
                return (z["frame"].astype(np.int64)*len(tags)+z["label"])*cv.ANGLES+z["sector"]
            first,second=keys(old),keys(new)
            common=np.intersect1d(first,second,assume_unique=True)
            for use,grid,a in ((first,0,old),(second,1,new)):
                n=len(use)
                if not n:continue
                result.append((quantity,dict(pg=np.full(n,pg),shot=np.full(n,k),mount=np.full(n,m),
                     pts=c.pts[a["frame"]],label=np.array(tags)[a["label"]],sector=a["sector"],
                     before=a["error"][:,0],after=a["error"][:,1],
                     grid=np.full(n,grid,np.uint8),common=np.isin(use,common,assume_unique=True))))
        return result
    groups=defaultdict(list)
    with ThreadPoolExecutor(workers) as pool:
        for batch in pool.map(one,cv.items(ctx,job)):
            for h,values in batch:groups[h].append(values)
    pairs=[]
    widths=[]
    counts={}
    for kind,parts in groups.items():
        a=mt.stacked(parts)
        counts[kind]=[int((a.grid==g).sum()) for g in range(2)]
        counts[kind+"_common"]=int((a.common&(a.grid==0)).sum())
        if kind=="diameter":
            modes=[]
            for g,h in enumerate(("initial","trial")):
                modes.extend([(h,a.grid==g),(h+"_common",(a.grid==g)&a.common)])
            pairs.extend(compare_views(a,modes=modes))
            continue
        # Signed residuals are reported by absolute rink direction, with
        # both a pooled row and one row per programme and mount.
        by=defaultdict(list)
        for j,(pg,m,l,g,s) in enumerate(zip(a.pg,a.mount,a.label,a.grid,a.sector)):
            sector=int(s*12//cv.ANGLES)*30
            for program in ("all",pg):
                by[program,m,l,g,sector].append(j)
                by[program,m,l,g,-1].append(j)
        for (pg,m,l,g,s),v in sorted(by.items()):
            widths.append(dict(measure=kind,programme=pg,mount=m,label=l,
                    bracket="trial" if g else "initial",degrees=s,
                    **change(np.c_[a.before[v],a.after[v]])))
    require(pairs and widths,"missing physical direction controls")
    csv_file(dest/"bearing_directions.csv",pairs)
    csv_file(dest/"bearing_scores.csv",list(breakdown(pairs,("scope","method","label","view"))))
    csv_file(dest/"bearing_widths.csv",widths)
    return counts
