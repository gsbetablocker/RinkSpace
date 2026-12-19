"""Resect individual, already identified reference exposures on a common field.

The registration provides a surveyed station, image position and positive
weight for every row. The signed residual direction is frozen once at that
station, including end points. No nearest-curve search, temporal propagation
or new image classification takes place during this comparison.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import lsq_linear

from . import ptz_bundle as ba,ptz_parallax as pa,ptz_resection as rs
from ..review.ptz_inputs import require


def stations(f,changed,z):
    """The reference solver stores unwrapped material coordinates for rings."""
    raw=z["raw_native"]
    rows=z["path_codes"]
    norm=np.linalg.norm(raw[:,9:11],axis=1)
    ok=(z["status"]==0)&(z["weights"]>0.)&(norm>1.e-10)
    require(ok.all() and np.isfinite(raw).all() and np.allclose(raw[:,3:5]-z["obs"],raw[:,9:11],atol=1.e-8,rtol=0)
            and np.allclose(norm,z["errors"],atol=1.e-8,rtol=0),"reference residuals")
    require(np.array_equal(f.board,changed.board) and len(z["frame_index"])==len(raw)
            and np.array_equal(z["controls"],np.repeat(z["poses"],6,axis=0)),"reference support")
    normal=raw[:,9:11]/norm[:,None]
    xyz=np.empty((len(rows),3))
    layer=np.empty(len(rows),"U6")
    require(rows.min()>=0 and rows.max()<len(z["paths"]),"unknown reference material")
    for j,key in enumerate(z["paths"]):
        i=np.flatnonzero(rows==j)
        if not len(i):continue
        p=f.paths[key]
        s=z["stations"][i]
        if p["kind"]==1:s=s%1.
        if p["kind"]==7:s=s%f.period
        before=f.exact(key,s)
        require(np.allclose(before,raw[i,:3],rtol=0,atol=1.e-9),"changed archive path "+key)
        xyz[i]=changed.exact(key,s)
        layer[i]="ice" if p["layer"]=="ice" else "print" if p["kind"]==8 else "board"
    return normal,xyz,layer


def pose_values(core,rig,poses):
    # Every set of four knots is constant. These blocks only batch unrelated
    # archive photos. No exposure is ever interpolated between two clips.
    a=core.evaluate_motion_camera(rig,np.repeat(poses,4,axis=0),0.,1.,4.*np.arange(len(poses))+1.5)
    require(not a["status"].any(),"invalid calibration pose")
    return a["values"][:,4:]


def static_response(pose,q,index,xyz,normal):
    """Contract the native XYZ Jacobian through the static camera rotation."""
    m=pose[index]
    R=m[:,:9].reshape(-1,3,3)
    delta=xyz-m[:,9:12]
    v=np.einsum("nij,nj->ni",R,delta)
    require((v[:,2]>0.).all() and not q["status"].any(),"reference projection failed")
    x,y=(v[:,:2]/v[:,2,None]).T
    d=np.einsum("ni,nij->nj",normal,q["jacobian_xyz"])
    grad=np.einsum("nij,nj->ni",R,d)
    dR=(grad[:,:,None]*delta[:,None,:]).reshape(-1,9)
    focal=m[:,12:14]
    direct=(q["uv"]-m[:,14:16])/focal
    u,w=(normal*focal).T
    r=x*x+y*y
    k=(u*x+w*y)*r
    return np.c_[dR,-d,normal*direct,normal,k,k*r,2*u*x*y+w*(r+2*y*y),u*(r+2*x*x)+2*w*x*y]


def tangent(core,rig,poses,free,units,x,scale):
    """Only the low-dimensional installation chart needs numerical differentiation."""
    eps=1.e-4
    chart=ba.mount(rig,units*x)
    columns=[]
    for j in range(3):
        h=scale*(np.eye(3)[j]*1.e-3)
        columns.append((pose_values(core,chart,poses+h)-pose_values(core,chart,poses-h))/.002)
    for j in free:
        e=np.zeros_like(x)
        e[j]=eps
        a=pose_values(core,ba.mount(rig,units*(x+e)),poses)
        b=pose_values(core,ba.mount(rig,units*(x-e)),poses)
        columns.append((a-b)/(.0002))
    return np.stack(columns,axis=2)


def step(H,g,local,head,free,prior,box):
    """Eliminate each exposure independently. Bounds refer to the original head."""
    H[:,:3,:3]+=np.eye(3)*prior[0]
    g[:,:3]+=local*prior[0]
    conditional=np.linalg.solve(H[:,:3,:3],np.concatenate([g[:,:3,None],H[:,:3,3:]],axis=2))
    delta=np.zeros_like(head)
    if len(free):
        A=H[:,3:,:3]@conditional
        M=np.sum(H[:,3:,3:]-A[:,:,1:],axis=0)+np.eye(len(free))*prior[1]
        rhs=np.sum(g[:,3:]-A[:,:,0],axis=0)+prior[1]*head[free]
        R=np.linalg.cholesky(.5*(M+M.T)).T
        b=lsq_linear(R,np.linalg.solve(R.T,-rhs),bounds=(-box-head[free],box-head[free]),method="bvls")
        require(b.success,"archive head fit")
        delta[free]=b.x
    update=-conditional[:,:,0]-conditional[:,:,1:]@delta[free]
    return update,delta


def fit_mount(core,rig,poses,index,xyz,uv,normal,weight,metres,*,shared,steps=12,
              prior=(.035,180.),box=2.5,width=2.5):
    """Common robust scaling, priors and exposure chart for both scenarios."""
    cuts=np.searchsorted(index,np.arange(len(poses)+1))
    require(len(index)==len(uv) and (np.diff(index)>=0).all() and cuts[0]==0 and cuts[-1]==len(index)
            and (np.diff(cuts)>0).all() and np.all(weight>0) and min(*prior,width,box)>0,"bad reference chart")
    scale=np.exp(-poses[:,2:3])*np.array([1.,1.,6.])
    units=ba.lateral_scales(metres)
    free=np.flatnonzero(np.array([p!="readout" and shared for p in pa.CAMERA]))
    x=np.zeros(len(units))
    local=np.zeros_like(poses)
    log=[]

    def evaluate(y,h):
        current=ba.mount(rig,units*h)
        d=poses+scale*y
        z=rs.instant(core,current,d,index,xyz)
        require(not z["status"].any(),"reference projection outside camera")
        e=np.sum((z["uv"]-uv)*normal,axis=1)
        loss=width**2*(weight@(np.sqrt(1.+(e/width)**2)-1.))
        cost=loss+.5*(prior[0]*np.sum(y*y)+prior[1]*np.sum(h*h))
        return cost,e,z,d,current

    cost,e,z,d,current=evaluate(local,x)
    log.append(cost)
    for _ in range(steps):
        v=pose_values(core,current,d)
        J=static_response(v,z,index,xyz,normal)
        basis=tangent(core,rig,d,free,units,x,scale)
        w=weight/np.sqrt(1.+(e/width)**2)
        n=basis.shape[2]
        H=np.empty((len(poses),n,n))
        g=np.empty((len(poses),n))
        for j,(l,r) in enumerate(zip(cuts,cuts[1:])):
            A=J[l:r]@basis[j]
            W=A.T*w[l:r]
            H[j]=W@A
            g[j]=W@e[l:r]
        a,b=step(H,g,local,x,free,prior,box)
        alpha=1.
        while alpha>1.e-5:
            y=local+alpha*a
            h=x+alpha*b
            candidate=evaluate(y,h)
            if candidate[0]<=cost:break
            alpha*=.5
        if alpha<=1.e-5:break
        cost,e,z,d,current=candidate
        log.append(cost)
        local,x=y,h
        if abs(log[-1]-log[-2])<max(1.,log[-1])*1.e-8:break
    require(np.isfinite(e).all() and np.all(np.diff(log)<=1.e-6)
            and np.allclose(current[37],rig[37]),"archive fit diverged")
    return dict(poses=d,rig=current,head=x,local=local,log=log,normal=e,
                distance=np.linalg.norm(z["uv"]-uv,axis=1))


def fit(f,z,xyz,normals,metres,*,shared=True,**settings):
    """One physical head per previously identified mount, one PTZ per source PTS."""
    poses=np.zeros_like(z["poses"])
    result=dict(poses=poses,rigs=np.zeros_like(z["rigs"]),normal=np.full(len(xyz),np.nan),
                distance=np.full(len(xyz),np.nan),head=np.zeros((len(z["rigs"]),len(pa.CAMERA))))
    assigned=np.zeros(len(poses),int)
    for m,base in enumerate(z["rigs"]):
        i=np.flatnonzero(z["camera_index"]==m)
        ids,t=np.unique(z["frame_index"][i],return_inverse=True)
        require(not assigned[ids].any() and len(ids),"ambiguous archive mount")
        assigned[ids]+=1
        r=fit_mount(f.core,base,z["poses"][ids],t,xyz[i],z["obs"][i],normals[i],z["weights"][i],
                    metres,shared=shared,**settings)
        poses[ids]=r["poses"]
        result["rigs"][m]=r["rig"]
        result["head"][m]=r["head"]
        result["loss_"+str(m)]=np.array(r["log"])
        result["normal"][i]=r["normal"]
        result["distance"][i]=r["distance"]
    require((assigned==1).all() and np.isfinite(result["normal"]).all(),"incomplete reference fit")
    for k in ("frame_ids","pts","time_base","video_hashes"):result[k]=z[k]
    return result


def exposure(c,m,j,fit):
    require(c.pts[0]==fit["pts"][j],"changed archive exposure")
    return replace(c,rig=fit["rigs"][m],ctrl=np.repeat(fit["poses"][j:j+1],len(c.ctrl),axis=0))


def refocus(f,z,result,layer):
    """Independent geometric check at the same measured ice and board branches.

    Reprofile line and circle arclengths locally. Do not change any print
    station, including measured corners. Report both distances separately.
    """
    from ..review.ptz_geometry import residuals
    from ..review.ptz_inputs import Camera
    out=result["distance"].copy()
    ids=np.asarray([f.ids[h] for h in z["paths"]])
    is_circle=np.asarray([f.paths[h]["kind"]==1 for h in z["paths"]])
    for m,rig in enumerate(result["rigs"]):
        i=np.flatnonzero((z["camera_index"]==m)&(layer!="print"))
        if not len(i):continue
        frames=z["frame_index"][i]
        code=z["path_codes"][i]
        t=z["stations"][i]
        circle=is_circle[code]
        t=np.where(circle,t%1.,t)
        cam=Camera(z["pts"],rig,np.repeat(result["poses"],6,axis=0),np.arange(len(z["pts"]))*6.,-2.,1.)
        a=dict(row=i,path=ids[code],station=t,uv=z["obs"][i],frame=frames,fixed=np.zeros(len(i),bool),keep=np.ones(len(i),bool),
               radius=np.where(circle,.065,.035))
        v=residuals(f,a,cam,init=t,guard_ring=True)
        d=np.linalg.norm(v["duv"],axis=1)
        require(np.isfinite(d).all(),"archive reprofile lost a reading")
        out[i]=np.minimum(out[i],d)
    return out


def independent(f,changed,z,fit,sites,metres):
    """Measure new exposures at fixed photographed pixels and frozen normals."""
    from ..review import ptz_line_replay as lr
    loc={t:i for i,t in enumerate(z["frame_ids"])}
    frame=np.array([loc[h] for h in sites["frame"]])
    mount=np.empty(len(loc),int)
    mount[z["frame_index"]]=z["camera_index"]
    require(np.array_equal(z["pts"][frame],sites["pts"]),"wrong calibration sample PTS")
    xyz=lr.changed_locations(sites,f,changed)
    out=np.full(len(frame),np.nan)
    for m,rig in enumerate(fit["rigs"]):
        use=mount[frame]==m
        if not use.any():continue
        p=rs.instant(f.core,rig,fit["poses"],frame[use],xyz[use])
        require(not p["status"].any(),"invalid survey sample")
        out[use]=np.sum((sites["uv"][use]-p["uv"])*sites["n"][use],axis=1)
    require(np.isfinite(out).all(),"missing calibration reading")
    return out


def comparison(f,changed,z,metres,sites,frames,cfg,folder,*,modes=(False,True)):
    """Use all reference rows for both geometries. Report fresh reads separately."""
    from .ptz_experiment import save_arrays
    from ..review.ptz_line_report import change
    from ..review import ptz_line_replay as lr
    require(len(frames)==len(z["pts"]) and all(t["frame"]==z["frame_ids"][i] and
            t["pts"]==z["pts"][i] and t["tb"]==z["time_base"][i] for i,t in enumerate(frames)),
            "wrong reference film")
    pg=np.array([t["programme"] for t in frames])
    rig=np.array([t["mount"] for t in frames])
    n,xyz,layer=stations(f,changed,z)
    origin=z["raw_native"][:,:3]
    folder.mkdir(parents=True,exist_ok=True)
    summary=[]
    rows=[]
    surveyed=independent(f,f,z,z,sites,metres)
    require(np.allclose(surveyed,sites["base"],rtol=0,atol=2.e-5),"reference reprojection failed")
    for common in modes:
        method="shared" if common else "pose"
        checks=[]
        fitted=[]
        for scene,samples,tag in ((f,origin,"before"),(changed,xyz,"after")):
            r=fit(f,z,samples,n,metres,shared=common,steps=18)
            r["profile"]=refocus(scene,z,r,layer)
            r["read"]=independent(f,scene,z,r,sites,metres)
            checks.append(r["read"])
            fitted.append(r)
            save_arrays(folder/(method+"_"+tag+".npz"),**r)
        focus=(sites["kind"]==lr.LINE)&np.isin(sites["label"],cfg["focus"])
        measures={"original_normal":(None,"normal"),"station":(None,"distance"),"profile":(None,"profile"),
                  "line":(sites["kind"]==lr.LINE,"read"),"arc":(sites["kind"]==lr.ARC,"read"),
                  "focus":(focus,"read"),"angle_only":(sites["kind"]==lr.REMOTE,"read")}
        for lay in np.unique(layer):measures[lay]=(layer==lay,"profile")
        for label,(mask,column) in measures.items():
            chart=column=="read"
            v=np.column_stack([r[column] for r in fitted])
            if mask is None:mask=np.ones(len(v),bool)
            subpg=sites["pg"] if chart else pg[z["frame_index"]]
            camera=sites["mount"] if chart else rig[z["frame_index"]]
            for group,pick in (("all",mask),*[("mount/"+s,mask&(camera==s)) for s in np.unique(rig)],
                               *[("programme/"+s,mask&(subpg==s)) for s in np.unique(pg)]):
                if not pick.any():continue
                summary.append(dict(method=method,group=group,measure=label,**change(v[pick])))
        for j,rec in enumerate(frames):
            i=z["frame_index"]==j
            v=sites["frame"]==rec["frame"]
            rows.append(dict(method=method,**rec,inputs=int(i.sum()),
                             before=np.median(fitted[0]["profile"][i]),after=np.median(fitted[1]["profile"][i]),
                             read_before=np.median(abs(checks[0][v])) if v.any() else None,
                             read_after=np.median(abs(checks[1][v])) if v.any() else None))
    return rows,summary


def audit(ctx,job,cfg,trial,dest,sites,frames):
    from pathlib import Path
    from ..storage import AssetStore
    from ..review.ptz_inputs import digest,read
    from ..review.ptz_replay import arrays
    from ..review.ptz_report import csv_file
    from ..review.ptz_geometry import field
    from ..review import ptz_line_replay as lr,ptz_circle_views as cv
    a=cfg["calibration"]
    source=AssetStore(Path.cwd()).data/a["root"]/a["solution"]["path"]
    require(digest(source)==a["solution"]["sha256"],"changed archive parameters")
    w=next(iter(ctx[0].values()))
    f=field(w)
    b,sc,_=lr.chart(ctx,cfg,next(iter(cv.items(ctx,job))))
    after=sc.shifted(b,np.asarray(read(trial/"proposal.json")["state"]))
    z=arrays(source)
    frames_,groups=comparison(f,after,z,w["metres"],sites,frames,cfg,dest/"reference")
    csv_file(dest/"reference_frames.csv",frames_)
    csv_file(dest/"reference_scores.csv",groups)
    return dict(source=a["solution"]["sha256"],admitted=len(z["obs"]),frames=len(frames),
                sensors=len(z["rigs"]),supplementary=len(sites),groups=[r for r in groups if r["group"]=="all"])
